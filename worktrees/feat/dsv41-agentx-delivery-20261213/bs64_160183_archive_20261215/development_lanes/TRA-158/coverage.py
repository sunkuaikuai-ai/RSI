import collections
import json
import pathlib
import re
import sys

base = pathlib.Path("/nfs/zhiyu/wph/recipe_1203/dsv41_int4/client")
old = base/"artifacts/ax64_t150_order12_r8k_01_bs64_1800s/conc64"
current = base/"artifacts"/sys.argv[1]/"conc128"
full = "--full" in sys.argv
before = set()
seen = set()
accepted = set()
codes = collections.Counter()
duplicates = 0
lengths = []
generated = 0
skipped = 0
cancelled = 0
incomplete = 0
by_session = collections.defaultdict(set)
outputs = {}
good_long = 0
old_recovered = 0


def key(record):
    meta = record['metadata']
    return meta['conversation_id'], meta['turn_index']


for record in map(json.loads,(old/"profile_export.jsonl").open()):
    if record.get("error"):
        before.add(key(record))
for line in (current/"profile_export.jsonl").open():
    if not line.endswith("\n"):
        incomplete += 1
        continue
    row = json.loads(line)
    sid, turn = item = key(row)
    if item in seen:
        duplicates += 1
    seen.add(item)
    by_session[sid].add(turn)
    skipped += bool(row['metadata'].get('context_overflow_skip'))
    cancelled += bool(row['metadata'].get('was_cancelled'))
    if row.get("error"):
        codes[str(row["error"].get("code"))] += 1
        continue
    values = row["metrics"]
    length = int(values.get("usage_prompt_tokens",{}).get("value",0))
    output = int(values.get("usage_completion_tokens",{}).get("value",0))
    if min(length,output) < 1 or any(metric not in values for metric in ("time_to_first_token","inter_token_latency")):
        incomplete += 1
        continue
    accepted.add(item)
    lengths.append(length)
    outputs[item] = output
    generated += output
    if length>262144:
        good_long += 1
        old_recovered += item in before
terminal = ""
log = current/"console.log"
if log.exists():
    for line in log.open(errors="replace"):
        if "Phase profiling (profiling) complete" in line:
            terminal = line
result = re.search(r"completed=([\d,]+), cancelled=([\d,]+), errors=([\d,]+)",terminal)
gaps = sum(max(turns)+1-len(turns) for turns in by_session.values())
stats = dict(sent_records=len(seen)+duplicates, good=len(accepted), errors=dict(codes),
             duplicate_turns=duplicates, sessions=len(by_session), gaps=gaps,
             skipped=skipped, cancelled_rows=cancelled, incomplete=incomplete,
             max_prompt=max(lengths,default=0), completion_tokens=generated,
             above256K=good_long, prior_failed_seen=len(before&seen),
             prior_failed_ok=len(before&accepted),prior_failed_above256K_ok=old_recovered)
if result:
    stats["runner_completed"],stats["runner_cancelled"],stats["runner_errors"] = [int(value.replace(",","")) for value in result.groups()]
if full:
    sequence = collections.Counter()
    expected = {}
    for line in (base/"dataset/train_512k_v3.jsonl").open():
        record = json.loads(line)
        sid = record["session_id"]
        expected[sid,sequence[sid]] = int(record["output_length"])
        sequence[sid] += 1
    stats.update(dataset=len(expected),outside_dataset=len(seen-expected.keys()),
                 missing=len(expected.keys()-seen),not_successful=len(expected.keys()-accepted),
                 output_mismatch=sum(outputs[item]!=expected[item] for item in outputs.keys()&expected.keys()),
                 pending_after_old_failures=sum(sequence[sid]-1-turn for sid,turn in before),
                 recovered_later=sum((sid,index) in accepted for sid,turn in before for index in range(turn+1,sequence[sid])))
print(json.dumps(stats,sort_keys=True))
