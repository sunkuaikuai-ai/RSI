set -euo pipefail
umask 077
[[ $(hostname) == bw1100-5 ]]
root=/nfs/laibao/decode-agentx-rsi-20261213
lane=$root/workspace/issue/development/_lanes/TRA-160
cd "$lane"
image=sha256:4ffe765f03d3a1c39f2bbc4a50ac5b570a9502c679af1f52ec48491c6af0c97f
[[ $(/opt/hyhal/bin/hy-smi | awk '$1~/^[0-7]$/ && $6~/%/ && $6+0<=5 {num++} END {print num+0}') == 8 ]]
adapter=adapter-das/hcu_adapter/kernels/pcp_fork.py
plugin=vllm-hcu/adapter_extension/src/hcu_vllm_das/pcp_q_rope.py
echo "55e8a56dd5a81c27d1bdb96970db9f8fcff044c2add3cac18681d704e962c986  $root/$adapter" | sha256sum -c -
echo "7a6d2283e621a58a7477cb1121720a3d8df564dd1ca62e23cdb16041ed9d9850  $root/$plugin" | sha256sum -c -
sha256sum "$adapter" "$plugin"
options=(--rm --network none --shm-size 12g --ulimit memlock=-1 --cap-drop ALL -v /opt/hyhal:/opt/hyhal:ro
    -v "$root:/rsi:ro" -v "$lane/$adapter:/rsi/$adapter:ro" -v "$lane/$plugin:/rsi/$plugin:ro"
    -v "$lane:/candidate:ro" -w /tmp
    -e PYTHONPATH=/rsi/build/DeepEP/lib:/rsi/build/deepgemm/lib:/rsi/build/flashmla/lib:/rsi/build/lightop/lib:/rsi/vllm-hcu:/rsi/adapter-das:/rsi/vllm-hcu/adapter_extension/src
    -e PYTHONDONTWRITEBYTECODE=1 -e AX_TRA160_EXACT_ROPE=1 -e HCU_ADAPTER_HOST=vllm
    -e OMP_NUM_THREADS=1 -e PYTORCH_ROCM_ARCH=gfx938 -e VLLM_PLUGINS=hcu_adapter)

docker run "${options[@]}" --device /dev/kfd --device /dev/dri --device /dev/mkfd \
    -e HSA_USERPTR_FOR_PAGED_MEM=0 -e HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
    -e NCCL_SOCKET_IFNAME=lo -e NCCL_IB_DISABLE=1 -e MAX_JOBS=3 \
    "$image" timeout -k 12 300 torchrun --master-addr=127.0.0.1 --master-port=29671 --nproc-per-node=8 /candidate/check_rank.py
