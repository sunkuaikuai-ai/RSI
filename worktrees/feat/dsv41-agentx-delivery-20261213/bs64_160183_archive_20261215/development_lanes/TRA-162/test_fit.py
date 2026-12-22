import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from hcu_vllm_das import dsa_cache_scheduler as sched
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "TRA-154"))
from fast_case import native_scheduler, request, RequestStatus


@pytest.mark.parametrize("wait,age,available,charge,expect", [
    (90, 2, 32768, 20000, True),
    (134, 12, 32768, 20000, True),
    (135, 12, 32768, 20000, False),
    (91, 1.99, 32768, 20000, False),
    (91, 16, 32768, 20000, False),
    (91, 5, 25248, 20000, True),
    (91, 5, 25247, 20000, False),
    (91, 5, 32768, 16384, False),
    (91, 5, 32768, 30900, False),
])
def test_fit_boundary(wait, age, available, charge, expect):
    jobs = [(1024, 1152, SimpleNamespace(request_id="hot")),
            (charge, charge, SimpleNamespace(request_id="mid")),
            (100000, 100160, SimpleNamespace(request_id="old"))]
    arrivals = {key: (None, None, None, -seconds)
                for key, seconds in (("hot", 0), ("mid", age), ("old", wait))}
    sched._protect_oldest(jobs, arrivals, available, 32768, 90, 0)
    order = [job[2].request_id for job in jobs]
    assert order == (["hot", "mid", "old"] if expect else ["hot", "old", "mid"])


def test_real_schedule_and_release():
    engine = native_scheduler()
    engine._spf = True
    engine._spf_max_wait = 90
    pool = engine.kv_cache_manager.block_pool
    initial = pool.get_num_free_blocks()
    sizes = {"old": 99000, "mid": 20000, "hot": 1024}
    for name, delay in [("old", 97), ("mid", 6), ("hot", 1)]:
        size = sizes[name]
        engine.add_request(request(name, size))
        engine._ax_arrivals[name] = (size, 0, 0, -delay, 0, 0, "probe", 0, 0)
    clock = SimpleNamespace(monotonic=lambda: 0, time_ns=lambda: 0)
    with patch.object(sched, "time", clock):
        first = engine.schedule().num_scheduled_tokens
        assert list(first) == ["hot", "mid", "old"]
        assert first["hot"] == 1024 and first["mid"] == 20000 and first["old"] >= 4096
        assert sum(first.values()) <= 32768
        engine.finish_requests(["hot", "mid"], RequestStatus.FINISHED_STOPPED)
        total = first["old"]
        for _ in range(4):
            if total == sizes["old"]:
                break
            total += engine.schedule().num_scheduled_tokens["old"]
        assert total == sizes["old"]
        engine.finish_requests(["old"], RequestStatus.FINISHED_STOPPED)
    assert pool.get_num_free_blocks() == initial and not engine.requests
