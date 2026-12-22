set -euo pipefail
umask 077
root=/nfs/laibao/decode-agentx-rsi-20261213
lanes=$root/workspace/issue/development/_lanes
cd "$lanes"/TRA-162
[[ "$1" =~ ^[a-z0-9_]+$ && ! -e "$1.log" ]]
base=/rsi/vllm-hcu
kit=/rsi/workspace/issue/development/_lanes
plugin=vllm-hcu/adapter_extension/src/hcu_vllm_das/dsa_cache_scheduler.py
image=sha256:4ffe765f03d3a1c39f2bbc4a50ac5b570a9502c679af1f52ec48491c6af0c97f
echo "cd82125dd945477e34467fbd3e02936f39ddbcba1aabf5f44b8ac50bf8ed5daf  $lanes/TRA-158/dsa_cache_scheduler.py"|sha256sum -c -
sha256sum pressure.py dsa_cache_scheduler.py offline.sh >"$1.sha256"
opts=(--rm --network none --cap-drop ALL --security-opt no-new-privileges --pids-limit 160 --cpus 2 --memory 7g
    -e PYTHONDONTWRITEBYTECODE=1 -e VLLM_PLUGINS="" -e HCU_ADAPTER_HOST=vllm -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e HIP_VISIBLE_DEVICES="" -e ROCR_VISIBLE_DEVICES=""
    -e PYTHONPATH="$kit/TRA-155:$kit/TRA-158:$base/tests/vllm033:$base:$base/adapter_extension/src:/rsi/adapter-das:/rsi/build/DeepEP/lib:/rsi/build/deepgemm/lib:/rsi/build/flashmla/lib:/rsi/build/lightop/lib"
    -v /opt/hyhal:/opt/hyhal:ro -v "$root:/rsi:ro" -v "$PWD/dsa_cache_scheduler.py:/rsi/$plugin:ro" -w /tmp --entrypoint python3)
trap 'echo "$?" > "$1.exit"' EXIT
if [[ "$2" == route ]];then
    timeout 160 docker run "${opts[@]}" "$image" -B -m pytest --noconftest --tb=short -p no:cacheprovider -q --disable-warnings "$kit/TRA-155/test_spf.py" "$kit/TRA-158/test_fair.py" "$kit/TRA-162/test_fit.py" >"$1.log" 2>&1
else
    case "$2" in
        baseline) log=/rsi/workspace/issue/verification/tra157_fair_kv160_512k_p01/startup.log;;
        current) log=/rsi/workspace/issue/verification/ax64_tra161_formal_bs64_1800s/prefill_delta.log;;
        *) exit 3;;
    esac
    timeout 360 docker run "${opts[@]}" "$image" -B "$kit/TRA-162/pressure.py" "$log" 40000 43000 46000 >"$1.log" 2>&1
fi
tail -8 "$1.log"
