# SPDX-License-Identifier: Apache-2.0
"""Public runtime bootstrap and telemetry; preserve upstream test outcomes."""
import json
from pathlib import Path
import sys


def combine_phase(previous, current):
    order = {None: -1, "PASS": 0, "SKIP": 1, "XFAIL": 2, "FAIL": 3}
    return max((previous, current), key=order.__getitem__)


def pytest_addoption(parser):
    parser.addoption("--hcu-report", required=True)
    parser.addoption("--hcu-core-origin", default="")


def pytest_configure(config):
    config._hcu_gate_report = {"collected": [], "results": {}, "errors": []}
    if config.getoption("--hcu-core-origin"):
        # Direct component tests do not enter EngineArgs/Worker, which normally
        # invoke this public hook before any VllmConfig construction.
        from vllm.plugins import load_general_plugins

        load_general_plugins()


def pytest_collection_finish(session):
    session.config._hcu_gate_report["collected"] = [item.nodeid for item in session.items]


def pytest_collectreport(report):
    if report.failed:
        _collection_errors.append(str(report.longrepr))


_collection_errors = []
_results = {}


def pytest_runtest_logreport(report):
    if report.failed:
        outcome = "FAIL"
    elif hasattr(report, "wasxfail"):
        outcome = "XFAIL"
    elif report.skipped:
        outcome = "SKIP"
    elif report.when == "call":
        outcome = "PASS"
    else:
        return
    _results[report.nodeid] = combine_phase(_results.get(report.nodeid), outcome)


def pytest_sessionfinish(session, exitstatus):
    value = session.config._hcu_gate_report
    value.update(results=_results, errors=list(_collection_errors))
    core = sys.modules.get("vllm")
    actual = str(Path(core.__file__).resolve()) if core and core.__file__ else None
    expected = session.config.getoption("--hcu-core-origin")
    value["core_origin"] = actual
    if expected and actual != expected:
        value["errors"].append(f"Core origin mismatch: {actual!r} != {expected!r}")
        session.exitstatus = 1
    value["exitstatus"] = int(session.exitstatus)
    path = Path(session.config.getoption("--hcu-report"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
