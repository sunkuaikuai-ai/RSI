import json
import re
import sys
from pathlib import Path

run = Path(sys.argv[1])
art = Path((run / "path").read_text().strip())
assert art.name == "conc32"
coverage = json.loads((run / "coverage.json").read_text())
console = (art / "console.log").read_text(errors="replace")
sent = re.findall(r"Phase profiling .*sending complete .*?sent=([\d,]+)", console)
assert len(sent) == 1
total = int(sent[0].replace(",", ""))
slo = (art / "WINDOW_SLO.md").read_text()
validation = (art / "VALIDATION.md").read_text()
windows = next(line for line in slo.splitlines() if line.startswith("| **"))
capacity = next(line for line in validation.splitlines() if "满载率" in line)
slopass = "PASS" in windows
full = "✅" in capacity and bool(re.search(r"配置并发\s*\|\s*32\s*\|", validation))
complete = (total > 0 and total == coverage["runner_completed"] == coverage["good"]
            and not coverage["errors"] and not any(coverage[key] for key in
            ("runner_cancelled", "runner_errors", "duplicate_turns", "skipped", "cancelled_rows",
             "incomplete", "outside_dataset", "output_mismatch", "gaps")))
print(json.dumps(dict(sent=total, valid=coverage["good"], cancelled=coverage["runner_cancelled"],
                      errors=coverage["runner_errors"], window_slo=slopass, concurrency=full,
                      all_sent_ok=complete, passed=slopass and full and complete,
                      verdict_row=windows, capacity_row=capacity), ensure_ascii=False, indent=2))
