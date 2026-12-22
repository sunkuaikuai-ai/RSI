import json
import re
import sys
from pathlib import Path


def require(value, message):
    if not value:
        raise SystemExit(message)


def check_results(run):
    require((run / "driver.status").read_text().strip() == "REPORT_READY", "driver incomplete")
    require((run / "driver.exit").read_text().strip() == "0", "driver failed")
    report = Path((run / "path").read_text().strip())
    require(report.name == "conc64" and report.parent.name == run.name, "wrong BS64 artifacts")
    slo = (report / "WINDOW_SLO.md").read_text()
    require(re.search(r"^\| \*\*✅ PASS\*\* \|", slo, re.M), "no official PASS")
    validation = (report / "VALIDATION.md").read_text()
    require("| 配置并发 | 64 |" in validation and "| 峰值并发（全程） | 64 |" in validation,
            "no 64-way overlap")
    require(re.search(r"^\| 满载率（>=64） .*✅ 满载", validation, re.M), "inadequate steady state")
    require(re.search(r"^\s*duration:\s*1800\s*$", (report / "effective_config.yaml").read_text(), re.M),
            "not the 30-minute run")
    audit = json.loads((run / "coverage.json").read_text())
    require(audit["sent_records"] == audit["good"] == audit["runner_completed"] > 0, "incomplete responses")
    for name in ("errors", "runner_errors", "runner_cancelled", "cancelled_rows", "skipped", "incomplete",
                 "outside_dataset", "output_mismatch", "duplicate_turns", "gaps"):
        require(not audit[name], f"{name}={audit[name]}")
    print("Verified BS64 window report and completion count:", audit["good"])


def check_accuracy(directory):
    require((directory / "exit").read_text().strip() == "0", "accuracy run failed")
    summary = json.loads((directory / "reviews.jsonl").read_text().splitlines()[-1])
    require(summary["total"] == 164 and summary["passed"] >= 155, "HumanEval below 155/164")
    print("Verified 160/183 HumanEval:", summary["passed"], "/164")


if __name__ == "__main__":
    check_results(Path(sys.argv[1]))
    if len(sys.argv) == 3:
        check_accuracy(Path(sys.argv[2]))
