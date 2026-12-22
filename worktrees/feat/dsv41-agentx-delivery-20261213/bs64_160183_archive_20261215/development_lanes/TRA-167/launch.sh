set -euo pipefail
umask 077
[[ "$(hostname)" == bw1100-5 ]]
root=/nfs/laibao/decode-agentx-rsi-20261213
kit=/nfs/zhiyu/wph/recipe_1203/dsv41_int4
lane=$root/workspace/issue/development/_lanes/TRA-139
source "$root/workspace/issue/development/_lanes/TRA-151/context.env"
probe=$root/workspace/issue/development/_lanes/TRA-159/dsv41_forward_pool.py
if [[ ${AX_TRACE:-0} == 1 ]]; then
  probe=$root/workspace/issue/development/_lanes/TRA-140/pool_diagnostic.py
fi
pool=vllm-hcu/adapter_extension/src/hcu_vllm_das/moe/dsv41_forward_pool.py
cd "$root"
echo "cbd817e82dc6d36d6d075754eb095bb2e4a33ba90d631d73c211cd575935e459  $pool" | sha256sum -c -
sha256sum -c workspace/issue/baseline/so.sha256 >/dev/null
cd "$kit/server/dsv41_pd_vllm_160183"
bash run_160183.sh check-prefill | tail -5
source config.env
name=dsv41-int4-pd-prefill
[[ "$1" == tra167_p090_p01 && "$2" == 0.90 && "$3" == 32768 && "${AX_TRACE:-0}" == 0 && -z ${AX_ALLOC:-} ]]
dir=$root/workspace/issue/verification/$1
mkdir "$dir"
[[ $(/opt/hyhal/bin/hy-smi | awk '$1~/^[0-7]$/ && $6~/%/ && $6+0<=5 {num++} END {print num+0}') == 8 ]]
devices=(--device /dev/kfd --device /dev/dri)
[[ ! -e /dev/mkfd ]] || devices+=(--device /dev/mkfd)
mega=deepgemm/mega/_C.cpython-312-x86_64-linux-gnu.so
echo "ea47ab963a40675c335f8b4e547cc75c73413a8a20af15c7eb65545837051453  $lane/mega/$mega" | sha256sum -c -
extra=(-v "$lane/mega/$mega:/rsi/build/deepgemm/lib/$mega:ro")
if [[ -n ${AX_ALLOC:-} ]]; then extra+=(-e "PYTORCH_ALLOC_CONF=$AX_ALLOC"); fi
if [[ -n ${AX_P_KEEPALIVE:-} ]]; then
  [[ "$AX_P_KEEPALIVE" =~ ^(5|60)$ ]]
  extra+=(-e "VLLM_HTTP_TIMEOUT_KEEP_ALIVE=$AX_P_KEEPALIVE")
fi
if [[ ${AX_EAGER_SCRATCH:-0} == 1 ]]; then
  scratch=adapter-das/hcu_adapter/kernels/mhc_mega.py
  echo "5956fa9e235ad6e87e977048d1bb05be9611bd65e9f5db82ac2b3dc9e8bd5bb1  $root/$scratch" |sha256sum -c -
  patch=$root/workspace/issue/development/_lanes/TRA-140/$scratch
  python3 -B -c 'import ast,sys; ast.parse(open(sys.argv[1]).read())' "$patch"
  sha256sum "$patch" | tee "$dir/mhc.sha256"
  extra+=(-v "$patch:/rsi/$scratch:ro")
fi
entry=/rsi/workspace/issue/development/_lanes/TRA-139/serve_p.sh
if [[ ${AX_P_CAP:-0} == 1 ]]; then
  [[ "${AX_RETENTION:-0}" =~ ^(0|4096|8192|16384)$ ]]
  extra+=(-e "AX_RETENTION=${AX_RETENTION:-0}")
  entry=/rsi/workspace/issue/development/_lanes/TRA-157/serve_p.sh
  if [[ $1 == tra164_w11_prof_p01 ]]; then
    entry=/rsi/workspace/issue/development/_lanes/TRA-159/serve_p.sh
  fi
  bash -n "$root/${entry#/rsi/}"
fi
if [[ -n ${AX_PREFIX_MODE:-} ]]; then
  [[ "$AX_PREFIX_MODE" =~ ^(probe|refresh)$ ]]
  scheduler=vllm-hcu/adapter_extension/src/hcu_vllm_das/dsa_cache_scheduler.py
  prefix_dir=$root/workspace/issue/development/_lanes/TRA-158
  extra+=(-e AX_TRA155_SPF=1 -e AX_TRA158_WAIT_S=90)
  [[ "${AX_P_ORDER_BOUND:-0}" =~ ^(0|3|6|8|9|10|12|14|15|16|18|20)$ ]]
  extra+=(-e "AX_P_ORDER_BOUND=${AX_P_ORDER_BOUND:-0}" -e AX_PREFIX_HISTORY=1)
  sha256sum "$prefix_dir/dsa_cache_scheduler.py" >"$dir/scheduler.sha256"
  printf 'AX_P_ORDER_BOUND=%s\n' "${AX_P_ORDER_BOUND:-0}" >"$dir/order.env"
  echo "b384149c6c8f9a09af9432186968782ceb46d062a70071a20dac563861c4c155  $root/$scheduler" | sha256sum -c -
  extra+=(-v "$prefix_dir/dsa_cache_scheduler.py:/rsi/$scheduler:ro" -e "AX_PREFIX_MODE=$AX_PREFIX_MODE")
fi
lane157=$root/workspace/issue/development/_lanes/TRA-157
sha256sum -c "$lane157/ready.sha256"
sha256sum -c "$lane157/ready_fair.sha256"
echo "26af1b201eea321c8d63e2f4d631180dff533abaf4dfde62fe88d953f26b6512  $root/vllm-hcu/adapter_extension/src/hcu_vllm_das/mooncake_layer_split.py" | sha256sum -c -
extra+=(-v "$lane157/mooncake_layer_split.py:/rsi/vllm-hcu/adapter_extension/src/hcu_vllm_das/mooncake_layer_split.py:ro")
sha256sum "$lane157/mooncake_layer_split.py" "$root/${entry#/rsi/}" > "$dir/connector.sha256"
lane160=$root/workspace/issue/development/_lanes/TRA-160
test -f "$lane160/gpu_pass"
sha256sum -c "$lane160/ready.sha256"
sha256sum "$lane160/adapter-das/hcu_adapter/kernels/pcp_fork.py" "$lane160/vllm-hcu/adapter_extension/src/hcu_vllm_das/pcp_q_rope.py" "$probe" >"$dir/mixed.sha256"
extra+=(-e AX_TRA160_EXACT_ROPE=1)
for part in adapter-das/hcu_adapter/kernels/pcp_fork.py vllm-hcu/adapter_extension/src/hcu_vllm_das/pcp_q_rope.py; do
    extra+=(-v "$lane160/$part:/rsi/$part:ro")
done
docker run --rm -d --name "$name" --label "agentx.rsi=$1" --network host --ipc host --shm-size "$SHM_SIZE" --privileged "${devices[@]}" --group-add video --group-add render --cap-add SYS_PTRACE --ulimit memlock=-1 --ulimit stack=67108864 --security-opt seccomp=unconfined --security-opt label=disable \
  -v "$HOST_HYHAL:/opt/hyhal:ro" -v "$HOST_MODEL:$CONTAINER_MODEL:ro" \
  -v "$kit/server:/workspace:ro" -v "$root:/rsi:ro" -v "$probe:/rsi/$pool:ro" -v "$dir:/axlog" -w /workspace -u root \
  -v "$kit/server/assets/dpsk-v41-dp8ep8-lib:/opt/rocblas/dpsk-v41-dp8ep8-lib:ro" \
  -e ROCBLAS_TENSILE_LIBPATH=/opt/rocblas/dpsk-v41-dp8ep8-lib -e EXPERT_MAP_SRC=/workspace/dsv41_pd_vllm_160183/P_static64.agentx.vllm.json \
  -e PD_PREFILL_IP=1.1.1.5 -e PD_DECODE_IP=1.1.1.8 -e PD_DECODE_IB_DEVICE=mlx5_0 -e "PD_MAX_MODEL_LEN=$PD_MAX_MODEL_LEN" \
  -e "PD_PREFILL_MEM=${2:-0.87}" -e "PD_MAX_BATCHED_TOKENS=${3:-32768}" -e PD_DEEPEP_BUFFER_MB=512 \
  -e SERVER_LOG_RUN=/axlog -e VLLM_HCU_DSV41_MEGAMOE_FORWARD_POOL=1 -e PYTHONDONTWRITEBYTECODE=1 \
  "${extra[@]}" "$PD_IMAGE" bash "$entry"
docker inspect --format '{{.Id}} {{.State.Status}}' "$name"
echo "log=$dir/startup.log"
