from pathlib import Path
from statistics import mean, median
import sys

lanes = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(lanes / "TRA-159"))
from cadence import read_steps

verification = lanes.parent.parent / "verification"
runs = [verification / f"ax64_tra161_{mode}_bs64_180s" for mode in ("control", "warm")]
samples = [read_steps(run / "prefill_delta.log") for run in runs]
assert all(len(group) >= 8 for group in samples)
elapsed = min(group[-1]["ts"] - group[0]["ts"] for group in samples)
print("common_logged_s", round(elapsed, 3))
for low, high in ((1, 64), (1, 4), (5, 8), (9, 64)):
    for mode, rows in zip(("control", "warm"), samples):
        periods = [(second["ts"] - first["ts"]) * 1000
                   for index, (first, second) in enumerate(zip(rows, rows[1:]))
                   if index >= 6 and second["ts"] - rows[0]["ts"] <= elapsed
                   and first["rows"] == 32768 and low <= first["reqs"] <= high]
        if periods:
            print(low, high, mode, "steps", len(periods), "median_ms", round(median(periods), 2),
                  "mean_ms", round(mean(periods), 2))
