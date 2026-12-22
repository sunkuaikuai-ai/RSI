set -euo pipefail
[[ $(hostname) == bw1100-5 ]]
export TRA137_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd /nfs/zhiyu/wph/recipe_1203/dsv41_int4/server/dsv41_pd_vllm_160183
export PD_PREFILL_MEM=0.87 PD_MAX_BATCHED_TOKENS=32768
test -f "$TRA137_DIR/serve.sh"
[[ $(/opt/hyhal/bin/hy-smi | awk '$1~/^[0-7]$/ && $6~/%/ && $6+0<=5 {count++} END{print count+0}') == 8 ]]
docker() {
  if [[ $1 == run ]]; then
    [[ $2 == --rm && $3 == --name && $4 == dsv41-int4-pd-prefill && ${!#} == dsv41_pd_vllm_160183/run_prefill.sh ]] || return 23
    command docker run -e VLLM_HCU_DSV41_MEGAMOE_FORWARD_POOL=1 -v "$TRA137_DIR:/tra137:ro" "${@:2:$#-2}" /tra137/serve.sh
  else
    command docker "$@"
  fi
}
export -f docker
bash -c 'type -t docker | grep -qx function'
bash run_160183.sh check-prefill | tail -7
file=$(mktemp "$TRA137_DIR/launch-$(date +%Y%m%d-%H%M%S)-XXXXXX.log")
nohup setsid bash run_160183.sh prefill >"$file" 2>&1 </dev/null &
echo "pid=$! launch=$file"
sleep 5
tail -4 "$file" | cut -c1-240
docker inspect -f '{{.Id}} {{.Config.Cmd}} {{range .Config.Env}}{{println .}}{{end}}' dsv41-int4-pd-prefill | grep -E 'serve.sh|^SERVER_LOG_RUN=|^PD_PREFILL_MEM=|^PD_MAX_BATCHED_TOKENS=|^VLLM_HCU_DSV41_MEGAMOE_FORWARD_POOL='
