set -euo pipefail
umask 077
export TZ=Asia/Shanghai
kit=/nfs/laibao/decode-agentx-rsi-20261213/workspace/issue/development/_lanes/TRA-164
source_dir=$kit/../TRA-159
prefill=$kit/../../../verification/tra164_w11_prof_p01
out=$kit/../../../verification/tra164_w11_live04_profile01
cd "$kit"
test ! -e parsed
trap 'echo "$?" > parse.exit' EXIT
for attempt in $(seq 1 400); do
    if [[ -s "$out/capture.exit" ]]; then break; fi
    if [[ -s controller.exit ]]; then exit 11; fi
    sleep 4
done
test "$(cat "$out/capture.exit")" = 0
profiles=$prefill/profiles
test "$(find "$profiles" -type f -name '*.pt.trace.json.gz' -size +0 |wc -l)" = 8
sha256sum "$profiles"/*.pt.trace.json.gz > traces.sha256
date -Is
python3 -B "$source_dir/trace.py" "$profiles" "$kit/parsed" > parsed.log
python3 -B "$kit/summary.py" "$kit/parsed" > rows.csv
python3 -B "$source_dir/overlap.py" "$profiles" "$kit/parsed" > overlap.jsonl
python3 -B "$kit/aggregate.py" "$kit" "$prefill/startup.log" > analysis.json
sha256sum -c traces.sha256
date -Is
