#!/bin/bash
# Shared IFB runtime. Resolve the checkout from the calling script, not this file.

ifb_die() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 1
}

ifb_cleanup() {
  local rc=$? i
  trap - EXIT
  if [[ -n ${serve_tmp:-} ]]; then rm -f -- "${serve_tmp}"; fi
  if [[ -n ${parse_out:-} ]]; then rm -f -- "${parse_out}"; fi
  trap '' INT TERM
  if [[ -n ${server_pid:-} ]]; then
    if ! kill -TERM -- "-${server_pid}" 2>/dev/null; then
      kill -TERM "${server_pid}" 2>/dev/null || true
    fi
    for ((i=0; i<60; i++)); do
      kill -0 -- "-${server_pid}" 2>/dev/null || break
      sleep 1
    done
    kill -KILL -- "-${server_pid}" 2>/dev/null || true
    wait "${server_pid}" 2>/dev/null || true
  fi
  exit "${rc}"
}

# 从脚本位置推导本任务的双仓源码和运行目录，不读外部路径变量。
ifb_init() {
  local dir task run_root root
  script_path=$(realpath "$1")
  run_mode=$2
  dir=$(dirname "${script_path}")
  while [[ ${dir} != / && ${dir##*/} != workspace ]]; do
    dir=$(dirname "${dir}")
  done
  [[ ${dir} != / && ${script_path} == "${dir}/ifb/"* ]] ||
    ifb_die '请把模板复制到任务的 workspace/ifb 下（含上一层的 runtime.sh）。'
  task=$(dirname "${dir}")
  adapter_root="${task}/adapter-das"
  plugin_root="${task}/vllm-hcu"
  plugin_src="${plugin_root}/adapter_extension/src"
  [[ $(realpath -e "${adapter_root}") == "${adapter_root}" &&
     $(realpath -e "${plugin_src}") == "${plugin_src}" &&
     -f ${adapter_root}/hcu_adapter/__init__.py &&
     -f ${plugin_src}/hcu_vllm_das/__init__.py ]] ||
    ifb_die '任务目录需要同级 adapter-das 和 vllm-hcu 源码。'
  [[ $(git -C "${adapter_root}" rev-parse --show-toplevel) == "${adapter_root}" &&
     $(git -C "${plugin_root}" rev-parse --show-toplevel) == "${plugin_root}" ]] ||
    ifb_die 'Adapter 和插件目录必须分别是本任务的 Git 工作区。'
  # Lane 可声明共享 rsibox；显式环境变量优先。
  if [[ -z ${RSIPOD_ROOT:-} && -r ${task}/workspace/rsibox.path ]]; then
    RSIPOD_ROOT=$(<"${task}/workspace/rsibox.path")
  fi
  case "$task" in
    */feat/*) root=${task%/feat/*} ;;
    *) root=${task%/*} ;;
  esac
  if [[ -z ${RSIPOD_ROOT:-} && -d ${root}/rsi/tools/rsibox ]]; then
    RSIPOD_ROOT="${root}/rsi/tools/rsibox"
  fi
  export RSIPOD_ROOT="${RSIPOD_ROOT:-${task}/rsibox}"
  RSIPOD_ROOT=$(realpath -m -- "${RSIPOD_ROOT}")
  export RSIPOD_LIVELAB="${RSIPOD_ROOT}/core/livelab"
  if [[ ${script_path} == "${dir}/ifb/p/"* ]]; then
    unset RSIPOD_DP_LIVE RSIPOD_DP_GRAPH_SMOKE
  elif [[ ${script_path} == "${dir}/ifb/d/"* ]]; then
    case "${run_mode}" in
      rsipod_live|rsipod_d|rsipod_graph_d) ifb_require_dp ;;
      bench_d|prof_d|test_prof_d) if [[ ${IFB_RSIPOD:-0} == 1 ]]; then ifb_require_dp; fi ;;
    esac
  fi
  run_root="${dir}/verification/ifb/${run_mode}"
  [[ $(realpath -m "${run_root}") == "${run_root}" ]] || ifb_die "运行目录指向其他位置: ${run_root}"
  mkdir -p -- "${run_root}"
  run_dir=$(mktemp -d "${run_root}/$(date +%Y%m%d_%H%M%S)_XXXXXX")
  if [[ -n ${IFB_RUN_OWNER:-} ]]; then chown -- "${IFB_RUN_OWNER}" "${run_dir}"; fi
  chmod 750 -- "${run_dir}"
  umask 027
  service_log="${run_dir}/vllm_server.log"
  printf 'Run directory: %s\n' "${run_dir}"
  cd "${dir}"

  # serve() 在子 shell 里执行，run 目录要对子进程可见。
  export run_dir
  export PYTHONPATH="${plugin_root}:${adapter_root}:${plugin_src}"
  export PYTHONNOUSERSITE=1
  export PYTHONDONTWRITEBYTECODE=1
  export VLLM_PLUGINS=hcu_adapter
  export HCU_ADAPTER_HOST=vllm
  trap ifb_cleanup EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
}

ifb_require_dp() {
  local adapter="${RSIPOD_ROOT}/repos/vllm/livelab/adapter"
  [[ -r "${adapter}/dp.py" && -r "${adapter}/dp_graph_probe.py" ]] &&
    grep -q 'dp.enabled(' "${adapter}/host.py" &&
    grep -q 'dp_graph_probe' "${adapter}/worker_ext.py" ||
    ifb_die "Decode DP8 热更新需要完整的 DP 适配（dp.py、dp_graph_probe.py、host.py、worker_ext.py）。请检查 RSIPOD_ROOT=${RSIPOD_ROOT}。"
}

ifb_use_plugin_metadata() {
  local plugin_site="${run_dir}/plugin-site"
  python3 - "${plugin_root}/adapter_extension/pyproject.toml" "${plugin_site}" <<'PY_METADATA'
from pathlib import Path
import sys
import tomllib

project = tomllib.loads(Path(sys.argv[1]).read_text())['project']
name, version = project['name'], project['version']
info = Path(sys.argv[2]) / f"{name.replace('-', '_')}-{version}.dist-info"
info.mkdir(parents=True)
(info / 'METADATA').write_text(f'Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n')
entries = project['entry-points']['hcu_adapter.extensions']
(info / 'entry_points.txt').write_text('[hcu_adapter.extensions]\n' + ''.join(
    f'{key} = {value}\n' for key, value in entries.items()))
PY_METADATA
  export PYTHONPATH="${PYTHONPATH}:${plugin_site}"
}

# 读取本机网卡和 RDMA 设备。P、D 可分别指定 Gloo 优先网段。
# 预热权重页缓存：DP/PCP 下每个 rank 都会读整份权重，冷缓存时重复盘读很慢。
# 各入口在 serve() 里调用 ifb_preload_weights "<模型目录>"；PRELOAD_WEIGHTS=0 关闭。
ifb_preload_weights() {
  local dir=${1:?需要模型目录}
  [[ ${PRELOAD_WEIGHTS:-1} == 1 ]] || return 0
  [[ -d ${dir} ]] || { printf 'PRELOAD: 目录不存在 %s\n' "${dir}" >&2; return 1; }
  # 用 -e 判断逐个收集，避免 glob 无匹配时把通配符当成文件名。
  local -a shards=() f
  for f in "${dir%/}"/*.safetensors; do
    [[ -e ${f} ]] && shards+=("${f}")
  done
  (( ${#shards[@]} )) || return 0
  printf 'Preloading %d shards from %s\n' "${#shards[@]}" "${dir}"
  cat -- "${shards[@]}" > /dev/null
}

ifb_configure_rdma() {
  local network_config
  network_config=$(
    { LC_ALL=C ibdev2netdev && LC_ALL=C ifconfig; } | awk -v gloo_subnet="$1" '
      $2 == "port" && $4 == "==>" && $6 == "(Up)" {
        hca[$5] = $1
        port[$5] = $3
        next
      }
      /^[^[:space:]]/ { iface = $1; sub(/:$/, "", iface) }
      $1 == "inet" && (iface in hca) { ipv4[iface] = $2 }
      END {
        count = split("12.12.12 13.13.3 13.13.4 13.13.1 13.13.2 13.13.7 13.13.8 13.13.5 13.13.6", subnets)
        for (i = 1; i <= count; i++) {
          for (iface in ipv4) {
            if (index(ipv4[iface], subnets[i] ".") != 1) continue
            nccl_ifaces = nccl_ifaces (nccl_ifaces ? "," : "") iface
            if (!seen_hca[hca[iface]]++)
              nccl_hcas = nccl_hcas (nccl_hcas ? "," : "") hca[iface]
            if (!ucx) ucx = hca[iface] ":" port[iface]
            if (!gloo || subnets[i] == gloo_subnet) gloo = iface
          }
        }
        if (!gloo) exit 1
        print gloo, ipv4[gloo], nccl_ifaces, nccl_hcas, ucx
      }
    '
  ) || ifb_die '无法通过 ibdev2netdev 和 ifconfig 找到通信网段内带 IPv4 的活动 RDMA 端口'
  read -r GLOO_SOCKET_IFNAME VLLM_HOST_IP NCCL_SOCKET_IFNAME NCCL_IB_HCA UCX_NET_DEVICES <<< "${network_config}"
  export GLOO_SOCKET_IFNAME VLLM_HOST_IP NCCL_SOCKET_IFNAME NCCL_IB_HCA UCX_NET_DEVICES
}

# 起服务并等待就绪：cookbook 里用 serve() 写命令，这里留档原文、做检查、再启动。
ifb_start() {
  local host port model ready_url
  local -a parsed
  [[ ${HIP_VISIBLE_DEVICES:-} != TODO:* ]] || ifb_die '请填写 HIP_VISIBLE_DEVICES'
  serve_tmp=$(mktemp -t ifb_serve.XXXXXX)
  parse_out=$(mktemp -t ifb_parse.XXXXXX)
  declare -f serve > "${serve_tmp}" 2>/dev/null ||
    ifb_die 'cookbook 里需要用 serve() { vllm serve ... } 定义服务命令。'

  python3 - "${serve_tmp}" "${adapter_root}" "${plugin_src}" > "${parse_out}" <<'PY' || exit 1
import importlib.metadata as metadata
import importlib.util
import shlex
import site
import socket
import sys
from pathlib import Path

serve_text, adapter, plugin = sys.argv[1:]
text = Path(serve_text).read_text()
tokens = shlex.split(text.replace('\\\n', ' '))
placeholders = [token for token in tokens if 'TODO:' in token]
if placeholders:
    sys.exit('ERROR: 服务命令里还有未填写的占位: %s' % ', '.join(placeholders))
try:
    start = next(i for i, token in enumerate(tokens) if token == 'vllm' and tokens[i + 1] == 'serve')
except (StopIteration, IndexError):
    sys.exit('ERROR: serve() 里没找到 vllm serve 命令。')

args = tokens[start + 2:]
model = args[0] if args else ''
host, port = '127.0.0.1', None
i = 0
while i < len(args):
    token = args[i]
    if token == '--host' and i + 1 < len(args):
        host, i = args[i + 1], i + 2
        continue
    if token == '--port' and i + 1 < len(args):
        port, i = args[i + 1], i + 2
        continue
    if token.startswith('--host='):
        host = token.split('=', 1)[1]
    elif token.startswith('--port='):
        port = token.split('=', 1)[1]
    i += 1
if not port:
    sys.exit('ERROR: 服务命令需要 --port。')
if not port.isdigit():
    sys.exit('ERROR: --port 解析为 %r，检查服务命令里续行反斜杠是否写全。' % port)
try:
    family = socket.AF_INET6 if ':' in host else socket.AF_INET
    with socket.socket(family) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind((host, int(port)))
except (OSError, ValueError, OverflowError) as error:
    sys.exit('ERROR: 服务地址 %s:%s 无法绑定: %s' % (host, port, error))
# 导入路径必须落在本任务源码和当前 Python 的安装包里，防止跨任务误绑。
for package, root in (('hcu_adapter', adapter), ('hcu_vllm_das', plugin)):
    spec = importlib.util.find_spec(package)
    expected = Path(root, package, '__init__.py').resolve()
    if not spec or not spec.origin or Path(spec.origin).resolve() != expected:
        sys.exit('ERROR: %s 未解析到本任务源码: %s' % (package, spec.origin if spec else None))
core = importlib.util.find_spec('vllm')
if not core or not core.origin or not any(Path(path).resolve() in Path(core.origin).resolve().parents
                                         for path in site.getsitepackages()):
    sys.exit('ERROR: vLLM 未解析到当前 Python 的已安装包: %s'
             % (core.origin if core else None))
version = metadata.version('vllm')
if not version.startswith('0.33.'):
    sys.exit('ERROR: 模板需要 vLLM 0.33，当前为 %s' % version)
print(host)
print(port)
print(model)
PY

  mapfile -t parsed < "${parse_out}"
  rm -f -- "${serve_tmp}" "${parse_out}"
  host=${parsed[0]} port=${parsed[1]} model=${parsed[2]:-}
  if [[ -n ${model} && -f ${model%/}/config.json ]]; then
    cp -- "${model%/}/config.json" "${run_dir}/model_config.json"
  fi

  setsid bash -c "$(declare -f ifb_preload_weights serve); serve" > "${service_log}" 2>&1 &
  server_pid=$!
  [[ ${host} != 0.0.0.0 ]] || host=127.0.0.1
  [[ ${host} != :: ]] || host=::1
  [[ ${host} != *:* ]] || host="[${host}]"
  ready_url="http://${host}:${port}/v1/models"
  local i
  for ((i=0; i<3000; i++)); do
    if ! kill -0 "${server_pid}" 2>/dev/null; then
      tail -n 100 "${service_log}" >&2
      ifb_die 'vLLM 在就绪前退出。'
    fi
    if curl --noproxy '*' --max-time 2 -fsS "${ready_url}" >/dev/null 2>&1; then
      printf 'Server ready: %s\n' "${ready_url}"
      return
    fi
    sleep 2
  done
  tail -n 100 "${service_log}" >&2
  ifb_die '等待 vLLM 就绪超时。'
}

# 跑客户端并把退出码同时写进 run 目录，失败不让 set -e 跳过留档。
ifb_run_client() {
  local name=$1 rc
  local -a status
  shift
  if "$@" 2>&1 | tee "${run_dir}/${name}.log"; then
    rc=0
  else
    status=("${PIPESTATUS[@]}")
    rc=${status[0]}
    if ((rc == 0)); then rc=${status[1]}; fi
  fi
  printf '%s\n' "${rc}" > "${run_dir}/${name}.exit"
  return "${rc}"
}

# vLLM bench can write a result and exit zero even when HTTP requests failed.
ifb_verify_benchmark_smoke() {
  python3 - "$1" <<'PY_CHECK'
import json
import sys
from pathlib import Path

try:
    result = json.loads(Path(sys.argv[1]).read_text())
    completed, failed = result["completed"], result["failed"]
except (OSError, ValueError, KeyError, TypeError) as error:
    sys.exit(f"无法读取冒烟结果: {error}")
if type(completed) is not int or type(failed) is not int or completed < 1 or failed != 0:
    sys.exit(f"冒烟未通过: completed={completed!r}, failed={failed!r}")
print(f"冒烟请求通过: completed={completed}, failed={failed}")
PY_CHECK
}
