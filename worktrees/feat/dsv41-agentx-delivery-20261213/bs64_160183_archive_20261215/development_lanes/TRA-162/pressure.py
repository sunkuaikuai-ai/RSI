import collections
import contextlib
import io
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

lanes = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(lanes / "TRA-154"))
sys.path.insert(0, str(lanes / "TRA-155"))
from fast_case import native_scheduler, request, sched, RequestStatus
from report import pct


def read_trace(log_path):
    events = []
    for line in log_path.open(errors="replace"):
        if "AXPREFIX mode=" not in line:
            continue
        info = dict(re.findall(r"(\w+)=([\d.]+)", line))
        prompt = int(info["prompt"])
        if prompt == 40 and not events:
            continue
        arrived = int(info["wall_ns"]) / 1e9 - float(info["queue_ms"]) / 1000
        events.append((arrived, max(1, prompt - int(info["admit"])), max(1, prompt - int(info["arrival"]))))
    events.sort()
    return [(stamp - events[0][0], length, estimate) for stamp, length, estimate in events]


def check(engine, events, rate, allow):
    available = engine.kv_cache_manager.block_pool.get_num_free_blocks()
    engine._spf = True
    engine._spf_max_wait = 90
    entered = 0
    total = 0
    seen = collections.Counter()
    latency = {}
    now = 0
    steps = 0
    changed = 0
    original_fit = sched._fit_before_oldest

    def fit(*args):
        nonlocal changed
        if not allow:
            return args[2]
        result = original_fit(*args)
        changed += result != args[2]
        return result

    clock = SimpleNamespace(monotonic=lambda: now, time_ns=lambda: 0)
    with patch.object(sched, "time", clock), patch.object(sched, "_fit_before_oldest", fit):
        while entered < len(events) or engine.requests:
            if not engine.requests:
                now = max(now, events[entered][0])
            while entered < len(events) and events[entered][0] <= now:
                stamp, size, estimate = events[entered]
                ident = str(entered)
                engine.add_request(request(ident, size))
                engine._ax_arrivals[ident] = (estimate, 0, 0, stamp, 0, 0, "probe", 0, 0)
                entered += 1
            output = engine.schedule()
            counts = output.num_scheduled_tokens
            used = sum(counts.values())
            assert 0 < used <= 32768 and not output.preempted_req_ids
            total += used
            steps += 1
            now += used / rate
            finished = []
            for ident, count in counts.items():
                seen[ident] += count
                stamp, size, _ = events[int(ident)]
                assert 0 < count and seen[ident] <= size
                if seen[ident] == size:
                    assert ident not in latency
                    latency[ident] = now - stamp
                    finished.append(ident)
            if finished:
                engine.finish_requests(finished, RequestStatus.FINISHED_STOPPED)
    assert len(latency) == len(events) and total == sum(row[1] for row in events)
    assert engine.kv_cache_manager.block_pool.get_num_free_blocks() == available
    assert not engine.running and not engine.waiting and not engine.requests
    result = dict(rate=rate, fit=allow, promoted=changed, n=entered, work=total, steps=steps,
                  end_s=round(now, 4), over20=sum(delay > 20 for delay in latency.values()))
    for label, low, high in (("short", 0, 4096), ("mid", 16384, 32768), ("long", 98304, 524288)):
        values = [latency[str(index)] for index, (_, size, _) in enumerate(events) if low < size <= high]
        result[label] = [len(values), sum(delay > 20 for delay in values), pct(values), round(max(values), 3)]
    return result


if __name__ == "__main__":
    path = Path(sys.argv[1])
    events = read_trace(path)
    assert 1000 < len(events) < 6200
    for rate in map(int, sys.argv[2:]):
        for allow in (False, True):
            with contextlib.redirect_stdout(io.StringIO()):
                result = check(native_scheduler(), events, rate, allow)
            print(json.dumps(result), flush=True)
