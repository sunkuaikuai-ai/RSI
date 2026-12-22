# SPDX-License-Identifier: Apache-2.0
"""Which test files run in the PR CPU job and which wait for the GPU lane.

``tests/manifests/cpu_contracts.json`` classifies every ``tests/**/test_*.py`` exactly once:

* ``cpu`` -- the PR CPU job runs the file (``.github/workflows/adapter-cpu.yml``: ubuntu, CPU torch, no host
  package, no card). A file belongs here only if it passes there.
* ``gpu`` -- only the GPU lane runs it; the entry carries the reason (needs a card, a host package, a JIT
  toolchain, ...).

``ci/l0_gate.py`` fails when a test file is unclassified, when an entry no longer exists on disk or when a
``gpu`` entry has no reason. A new test therefore cannot land GPU-only unnoticed: four of the five nightly
reds of 2026-12-01 were CPU-runnable tests that only the GPU lane executed.

    python -m tools.cpu_contracts files              # the cpu list, one path per line
    python -m tools.cpu_contracts run [--junit XML]  # the PR CPU job: every cpu file, one process each
    python -m tools.cpu_contracts check              # what l0_gate runs; exit 1 on any finding
    python -m tools.cpu_contracts probe --out FILE   # run test files on this machine without a card and
                                                     # record the evidence a classification is based on

``run`` gives every file its own interpreter. In one pytest session the files leak process state into
each other (``sys.meta_path`` finders, patched modules, cached imports): ``test_platform_seam_ar_hw_truth``
passes alone and fails after its neighbours on the 2026-12-01 tree. One process per file is also what the
``probe`` measures, so a classification and the job that enforces it see the same thing.

``probe`` mirrors the CPU job's environment (``HCU_ADAPTER_HOST=none``, every device variable emptied, no
pytest plugins). Its result is evidence for a classification, not the classification itself: a file that
passes the probe on a developer box still has to pass the CPU job before it is trusted.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "tests" / "manifests" / "cpu_contracts.json"
COUNTS = re.compile(r"(\d+) (passed|failed|errors?|skipped|deselected|xfailed|xpassed|warnings?)\b")
SUMMARY_LINE = re.compile(r" in [\d.]+s(?: \(.*\))?$")
PROBE_ENV = {
    "HCU_ADAPTER_HOST": "none",
    "HIP_VISIBLE_DEVICES": "",
    "CUDA_VISIBLE_DEVICES": "",
    "ROCR_VISIBLE_DEVICES": "",
    "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
    "PYTHONUTF8": "1",
}


def test_files():
    """Every test file the manifest must classify, relative to the repository root, sorted."""
    files = []
    for path in sorted((ROOT / "tests").rglob("test_*.py")):
        parts = path.relative_to(ROOT / "tests").parts
        if path.is_file() and not any(p.startswith(".") or p == "__pycache__" for p in parts[:-1]):
            files.append(path.relative_to(ROOT).as_posix())
    return files


def parse_summary(line):
    """Counts from pytest's last line, whatever their order ("2 failed, 1 passed, 3 errors in 0.5s")."""
    plural = {"error": "errors", "warning": "warnings"}
    counts = {plural.get(kind, kind): int(n) for n, kind in COUNTS.findall(line)}
    if counts or "no tests ran" in line:
        return counts
    return None


def load():
    document = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if document.get("schema_version") != 1:
        raise SystemExit(f"{MANIFEST.relative_to(ROOT)}: unsupported schema_version {document.get('schema_version')!r}")
    cpu, gpu = document.get("cpu"), document.get("gpu")
    if not isinstance(cpu, list) or not all(isinstance(x, str) for x in cpu):
        raise SystemExit(f"{MANIFEST.relative_to(ROOT)}: 'cpu' must be a list of paths")
    if not isinstance(gpu, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in gpu.items()):
        raise SystemExit(f"{MANIFEST.relative_to(ROOT)}: 'gpu' must map paths to reason strings")
    return document


def findings(document=None):
    """Human-readable problems with the manifest; empty when it is consistent with the tree."""
    document = document or load()
    cpu, gpu = document["cpu"], document["gpu"]
    problems = []
    on_disk = set(test_files())
    seen = {}
    for path in cpu:
        seen.setdefault(path, []).append("cpu")
    for path in gpu:
        seen.setdefault(path, []).append("gpu")
    for path, where in sorted(seen.items()):
        if len(where) > 1:
            problems.append(f"tests/manifests/cpu_contracts.json: {path} classified twice "
                            f"({' + '.join(dict.fromkeys(where))})")
        if path not in on_disk:
            problems.append(f"tests/manifests/cpu_contracts.json: {path} does not exist")
    for path in sorted(on_disk - set(seen)):
        problems.append(f"{path}: not classified in tests/manifests/cpu_contracts.json "
                        "(add it to 'cpu' if it passes the CPU job, else to 'gpu' with the reason)")
    for path, reason in sorted(gpu.items()):
        if not reason.strip():
            problems.append(f"tests/manifests/cpu_contracts.json: {path} is 'gpu' without a reason")
    if len(set(cpu)) != len(cpu):
        problems.append("tests/manifests/cpu_contracts.json: duplicate entries in 'cpu'")
    return problems


def run_one(path, timeout, junit=None):
    """Run one test file the way the CPU job does -- its own interpreter, no device, no plugins
    -- and summarize pytest's own last line. ``rc`` is None when the time box ran out."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTEST_ADDOPTS")}
    env.update(PROBE_ENV)
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--tb=line",
               "-rfE", "--color=no"]
    if junit:
        command.append(f"--junitxml={junit}")
    started = time.time()
    try:
        proc = subprocess.run(command + [path], cwd=ROOT, env=env, capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=timeout)
        out, rc, timed_out = proc.stdout + proc.stderr, proc.returncode, False
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout or ""
        out = out.decode("utf-8", "replace") if isinstance(out, bytes) else out
        rc, timed_out = None, True
    record = {"path": path, "rc": rc, "timed_out": timed_out, "seconds": round(time.time() - started, 1)}
    counts, summary = None, ""
    for line in out.splitlines():
        if SUMMARY_LINE.search(line.strip()):
            counts, summary = parse_summary(line.strip()), line.strip()
    record.update(counts or {})
    record["summary"] = summary or (out.strip().splitlines() or [""])[-1][:200]
    errors = [l.strip() for l in out.splitlines() if re.match(r"^(FAILED|ERROR) ", l)]
    record["red"] = [e[:200] for e in errors[:5]]
    return record


def verdict(record):
    """'red' unless the file ran tests and pytest exited 0. A cpu file that collects nothing
    (rc 5) is red too: it proves nothing about the code it was added for."""
    if record.get("timed_out"):
        return "red: timed out"
    if record.get("rc") != 0:
        return f"red: rc={record.get('rc')} {record.get('summary', '')}".rstrip()
    return "green"


def merge_junit(parts, target):
    """One xunit document out of per-file ones; a file whose run produced no XML (killed before
    pytest could write) becomes a failing testcase, so the report never undercounts."""
    root = ET.Element("testsuites", name="cpu-contracts")
    totals = Counter()
    for path, xml in parts:
        if xml is not None and xml.exists():
            for suite in ET.parse(xml).getroot().iter("testsuite"):
                suite.set("name", path)
                root.append(suite)
                for key in ("tests", "failures", "errors", "skipped"):
                    totals[key] += int(suite.get(key, 0))
            continue
        suite = ET.SubElement(root, "testsuite", name=path, tests="1", failures="0", errors="1", skipped="0")
        case = ET.SubElement(suite, "testcase", classname=path, name="run")
        ET.SubElement(case, "error", message="no junit output: the process died before pytest could write")
        totals["tests"] += 1
        totals["errors"] += 1
    root.attrib.update({k: str(v) for k, v in totals.items()})
    ET.ElementTree(root).write(target, encoding="utf-8", xml_declaration=True)
    return dict(totals)


def run(timeout, workers, junit):
    """The PR CPU job: every 'cpu' file in its own process, ``workers`` at a time."""
    paths = load()["cpu"]
    work = Path(tempfile.mkdtemp(prefix="cpu-contracts-"))

    def one(index_path):
        index, path = index_path
        xml = work / f"{index}.xml"
        return path, run_one(path, timeout, xml), xml

    reds = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for path, record, xml in pool.map(one, enumerate(paths)):
            state = verdict(record)
            print(f"{'FAIL' if state != 'green' else 'ok  '} {path}: {record.get('summary', '')}"
                  f" ({record['seconds']}s)" + ("" if state == "green" else f"  [{state}]"), flush=True)
            for line in record.get("red", []):
                print(f"       {line}")
            if state != "green":
                reds.append(path)
    if junit:
        totals = merge_junit([(p, work / f"{i}.xml") for i, p in enumerate(paths)], Path(junit))
        print(f"junit: {junit} {totals}")
    print(f"cpu contracts: {len(paths)} file(s), {len(reds)} red" + (f": {' '.join(reds)}" if reds else ""))
    return 1 if reds else 0


def suggest(record):
    """A reason string for a 'gpu' entry, derived from one probe record."""
    if record.get("timed_out"):
        return "no card: CPU probe exceeded the time box"
    red = record.get("failed", 0) + record.get("errors", 0)
    if record.get("passed", 0) == 0 and red == 0 and record.get("skipped", 0) > 0:
        return "no card: every test skips without a device"
    for line in record.get("red", []):
        m = re.search(r"No module named '([\w.]+)'", line) or re.search(r"No module named '([\w.]+)'", record.get("summary", ""))
        if m:
            return f"needs the host package '{m.group(1)}' (absent from the CPU job)"
    if red:
        return "no card: CPU probe red -- " + (record["red"][0] if record.get("red") else record.get("summary", ""))[:160]
    return "no card: not runnable in the CPU job"


def probe(paths, timeout, workers):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda p: run_one(p, timeout), paths))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=("files", "run", "check", "probe"))
    ap.add_argument("--out", help="probe: write the evidence JSON here")
    ap.add_argument("--junit", help="run: merged xunit report of every file")
    ap.add_argument("--timeout", type=int, default=600, help="run/probe: per-file seconds (default 600)")
    ap.add_argument("--workers", type=int, default=4, help="run/probe: files in flight (default 4)")
    ap.add_argument("--all", action="store_true", help="probe: every test file, not only the unclassified ones")
    args = ap.parse_args(argv)
    if args.command == "files":
        sys.stdout.write("\n".join(load()["cpu"]) + "\n")
        return 0
    if args.command == "run":
        return run(args.timeout, args.workers, args.junit)
    if args.command == "check":
        problems = findings()
        for problem in problems:
            print("FAIL [cpu-contracts] " + problem)
        if not problems:
            cpu, gpu = load()["cpu"], load()["gpu"]
            print(f"cpu contracts: {len(cpu)} cpu / {len(gpu)} gpu test files classified")
        return 1 if problems else 0
    document = load() if MANIFEST.exists() else {"cpu": [], "gpu": {}}
    known = set(document["cpu"]) | set(document["gpu"])
    paths = test_files() if args.all else [p for p in test_files() if p not in known]
    records = probe(paths, args.timeout, args.workers)
    for record in records:
        print(f"{record['path']}: rc={record['rc']} {record.get('summary', '')}", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(records, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {len(records)} records to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
