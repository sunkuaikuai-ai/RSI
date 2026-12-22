set -euo pipefail
vllm() {
    source /tra137/overlay.sh
    printf 'TRA-137 prefill overlay: %s\n' "$overlay"
    command vllm "$@"
}
source /workspace/dsv41_pd_vllm_160183/run_prefill.sh
