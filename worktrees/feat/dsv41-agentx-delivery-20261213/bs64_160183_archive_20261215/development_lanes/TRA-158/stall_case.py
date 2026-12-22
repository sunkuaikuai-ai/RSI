import contextlib
import io
import json
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "TRA-154"))
from fast_case import native_scheduler, request, sched, RequestStatus


def run(limit, concurrency):
    engine = native_scheduler()
    engine._spf = True
    engine._spf_max_wait = limit
    sizes = {"3621": 301881, "3636": 380139, "3659": 326127}
    arrived = {"3621": -115.0, "3636": -105.0, "3659": -92.5}
    for index in range(concurrency - 3):
        ident = f"mix-{index}"
        sizes[ident] = (1024, 3072, 16384, 65536)[index % 4]
        arrived[ident] = -1.0
    clock = SimpleNamespace(monotonic=lambda: elapsed, time_ns=lambda: 0)
    elapsed = 0.0
    first = {}
    done = {}
    totals = {ident: 0 for ident in sizes}
    initial = engine.kv_cache_manager.block_pool.get_num_free_blocks()
    with patch.object(sched, "time", clock):
        for ident, size in sizes.items():
            engine.add_request(request(ident, size))
            engine._ax_arrivals[ident] = (size, 0, 0, arrived[ident], 0, 0, "probe", 0, 0)
        for step in range(1, 320):
            output = engine.schedule()
            counts = output.num_scheduled_tokens
            assert not output.preempted_req_ids and 0 < sum(counts.values()) <= 32768
            elapsed += sum(counts.values()) / 40000
            finished = []
            for ident, count in counts.items():
                first.setdefault(ident, step)
                totals[ident] += count
                assert 0 < count and totals[ident] <= sizes[ident]
                if totals[ident] == sizes[ident]:
                    done[ident] = step
                    finished.append(ident)
            if finished:
                engine.finish_requests(finished, RequestStatus.FINISHED_STOPPED)
            if not engine.requests:
                break
    assert totals == sizes and len(done) == concurrency and not engine.waiting and not engine.running
    assert engine.kv_cache_manager.block_pool.get_num_free_blocks() == initial
    short = [done[ident] for ident, size in sizes.items() if size <= 4096]
    return dict(c=concurrency, guard=limit, count=len(done), tokens=sum(totals.values()),
                first=[first[ident] for ident in ("3621","3636","3659")],
                last=[done[ident] for ident in ("3621","3636","3659")],
                short90=statistics.quantiles(short, n=10, method="inclusive")[8], steps=step)


for width in (64, 128):
    for guard in (0, 90):
        with contextlib.redirect_stdout(io.StringIO()):
            stats = run(guard, width)
        print(json.dumps(stats), flush=True)
