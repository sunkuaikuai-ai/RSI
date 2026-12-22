set -euo pipefail
umask 077
[[ $(hostname) == bw1100-8 ]]
kit=/nfs/laibao/decode-agentx-rsi-20261213/workspace/issue/development/_lanes/TRA-163/live04
client=/nfs/zhiyu/wph/recipe_1203/dsv41_int4/client
cd "$kit"
base=$(realpath ../live02)
(cd "$base"; sha256sum -c ready.sha256)
test ! -e plan
mkdir plan
docker run --rm --network none --cap-drop ALL --security-opt no-new-privileges --pids-limit 160 --memory 5g --cpus 4 --entrypoint /usr/bin/timeout \
   -v "$client:/trace:ro" -v "$base:/kit:ro" -v "$kit/replay.py:/driver.py:ro" -v "$base/manifest.json:/manifest.json:ro" -v "$kit/plan:/out" -w /tmp \
   sha256:56ede5614e5677d1af6579147492602072cfec7cc40fb165a400505490d4de0c \
   -k 5 120 /opt/agentx/python/cpython-3.12-linux-x86_64-gnu/bin/python3.12 -B /driver.py plan
wc -l plan/plan.jsonl
cmp "$base/plan/plan.jsonl" plan/plan.jsonl
sha256sum "$base/manifest.json" "$base/sample_pd.py" "$base/plan/plan.jsonl" replay.py start.sh plan/plan.jsonl >ready.sha256
sha256sum -c ready.sha256
