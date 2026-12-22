set -euo pipefail
umask 077
[[ $(hostname) == bw1100-5 ]]
root=/nfs/laibao/decode-agentx-rsi-20261213
lane=$root/workspace/issue/development/_lanes/TRA-160
cd "$lane"
name=dsv41-int4-pd-prefill
image=$(docker inspect -f '{{.Image}}' "$name")
[[ "$image" == sha256:4ffe765f03d3a1c39f2bbc4a50ac5b570a9502c679af1f52ec48491c6af0c97f ]]
adapter=adapter-das/hcu_adapter/kernels/pcp_fork.py
plugin=vllm-hcu/adapter_extension/src/hcu_vllm_das/pcp_q_rope.py
echo "55e8a56dd5a81c27d1bdb96970db9f8fcff044c2add3cac18681d704e962c986  $root/$adapter" | sha256sum -c -
echo "7a6d2283e621a58a7477cb1121720a3d8df564dd1ca62e23cdb16041ed9d9850  $root/$plugin" | sha256sum -c -
sha256sum "$adapter" "$plugin"
options=(--rm --network none --shm-size 2g --cap-drop ALL -v /opt/hyhal:/opt/hyhal:ro
    -v "$root:/rsi:ro" -v "$lane/$adapter:/rsi/$adapter:ro" -v "$lane/$plugin:/rsi/$plugin:ro"
    -v "$lane:/candidate:ro" -w /tmp
    -e PYTHONPATH=/rsi/build/DeepEP/lib:/rsi/build/deepgemm/lib:/rsi/build/flashmla/lib:/rsi/build/lightop/lib:/rsi/vllm-hcu:/rsi/adapter-das:/rsi/vllm-hcu/adapter_extension/src
    -e PYTHONDONTWRITEBYTECODE=1 -e AX_TRA160_EXACT_ROPE=1 -e HCU_ADAPTER_HOST=vllm
    -e OMP_NUM_THREADS=1 -e PYTORCH_ROCM_ARCH=gfx938 -e VLLM_PLUGINS=hcu_adapter)
[[ "$1" == probe || "$1" == route ]]
coproc GUARD { ssh -T -o BatchMode=yes -o ConnectTimeout=6 -o StrictHostKeyChecking=yes root@10.41.102.183 'set -eu; exec 9<>/data2/laibao/agentx-bs64.lock; flock -n 9; test "$(docker inspect -f "{{.Id}}" dsv41-decode-opt-rsi)" = cdb63c5578247d2e93a424796e82122f58bd22e8fc41646951d7cfb58aa690d2; echo EXCLUSIVE; read -r -t 480 release'; }
read -r -t 15 -u "${GUARD[0]}" state
[[ "$state" == EXCLUSIVE ]]
[[ "$(docker inspect -f '{{.Id}} {{index .Config.Labels "agentx.rsi"}} {{.State.Status}}' "$name")" == "e02ae2a173baf906f2eefc89284b1a7aeb32bcce4bd3eb9bfa562170e7068dcf tra159_p32k_fair90_01 running" ]]
for url in 1.1.1.5:1659 1.1.1.8:8020; do
    curl --noproxy '*' -fsSm 5 "http://$url/metrics" | awk '/^vllm:num_requests_(running|waiting)\{/{count++;total+=$NF} END{if(count<2 || total)exit 1}'
done
owned=$(docker top "$name" -eo pid | tail -n +2 | awk '{print $1}')
pids=$(/opt/hyhal/bin/hy-smi --showpids | awk '/^PID:/{print $2}')
[[ -n "$pids" ]]
for pid in $pids; do grep -qx "$pid" <<< "$owned"; done
[[ $(/opt/hyhal/bin/hy-smi | awk '$1~/^[0-7]$/ && $6~/%/ && $6+0<=95 && $7+0==0 {num++} END{print num+0}') == 8 ]]
options+=(--device /dev/kfd --device /dev/dri --device /dev/mkfd -e HSA_USERPTR_FOR_PAGED_MEM=0)
kill -0 "$GUARD_PID"
if [[ "$1" == probe ]]; then
    docker run "${options[@]}" -e HIP_VISIBLE_DEVICES=7 "$image" timeout 160 python3 -u -B /candidate/probe.py
else
    docker run "${options[@]}" -e HIP_VISIBLE_DEVICES=7 "$image" timeout 150 python3 -B -m pytest --noconftest --tb=short -p no:cacheprovider -q --disable-warnings /rsi/vllm-hcu/tests/vllm033/test_pcp_q_rope.py /candidate/test_short.py
fi
echo release >&"${GUARD[1]}"
