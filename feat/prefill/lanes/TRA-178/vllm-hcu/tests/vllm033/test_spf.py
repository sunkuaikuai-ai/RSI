from unittest.mock import patch

import pytest

from hcu_vllm_das import dsa_cache_scheduler as sched
from test_dsa_cache_pools import scheduler_for, request
from vllm.v1.core.sched.request_queue import FCFSRequestQueue
from vllm.v1.request import RequestStatus


def test_non_producer_ignores_prefill_environment(monkeypatch):
    monkeypatch.setenv("AX_TRA155_SPF", "1")
    monkeypatch.setenv("AX_TRA158_WAIT_S", "90")
    monkeypatch.setenv("AX_PREFIX_MODE", "probe")
    engine = scheduler_for(False, False)
    assert not engine._spf
    assert engine._spf_max_wait == 0


def test_arrival_uses_cached_prefix_and_is_removed_on_admission(monkeypatch):
    engine = scheduler_for(False, False, caching=True)
    engine._spf = True
    manager = engine.kv_cache_manager
    req = request("cached", 1024)
    req.block_hashes = [bytes([index]) for index in range(16)]
    monkeypatch.setattr(manager, "prefix_cache_lookup_enabled", lambda req: True)
    with patch.object(manager.coordinator, "find_longest_cache_hit",
                      return_value=(None, 768, 0)) as lookup:
        engine.add_request(req)
        lookup.assert_called_once_with(req.block_hashes, 1023)
    assert engine._spf_arrivals["cached"][:2] == (1024, 768)
    engine.schedule()
    assert "cached" not in engine._spf_arrivals


def fixture():
    obj = scheduler_for(False, False)
    obj._spf = True
    return obj


def submit(obj, ident, size):
    req = request(ident, size)
    obj.add_request(req)
    obj._spf_arrivals[ident] = (size, 0, 0)
    return req


def test_ongoing_chunk_leaves_room_for_short():
    obj = fixture()
    config = obj.scheduler_config
    submit(obj, "long", 15872)
    assert obj.schedule().num_scheduled_tokens == {"long": 8192}
    submit(obj, "short", 761)
    second = obj.schedule()
    assert second.num_scheduled_tokens == {"long": 7424, "short": 761}
    assert obj.scheduler_config is config
    assert config.long_prefill_token_threshold == 0
    obj.finish_requests(["short"], RequestStatus.FINISHED_STOPPED)
    assert obj.schedule().num_scheduled_tokens == {"long": 256}


def test_sorted_and_stable():
    obj = fixture()
    submit(obj, "long", 15040)
    submit(obj, "one", 700)
    submit(obj, "two", 700)
    output = obj.schedule()
    assert list(output.num_scheduled_tokens.items()) == [("one", 700), ("two", 700), ("long", 6792)]


def test_legacy_path():
    obj = fixture()
    obj._spf = False
    submit(obj, "long", 15040)
    submit(obj, "small", 700)
    assert obj.schedule().num_scheduled_tokens == {"long": 8192}


def test_hot_range_and_replay_cost():
    large = request("large", 15872)
    hot = request("hot", 15200)
    active = request("active", 15872)
    active.status = RequestStatus.RUNNING
    active.num_computed_tokens = 4096
    plan = sched._spf_plan(FCFSRequestQueue([large, hot]), [active],
                           {"large": (15872, 0), "hot": (15200, 14976)}, 8192, 5, 128, 64)
    assert plan == ([hot, large], 7744, 389)


@pytest.mark.parametrize("guard", ["priority", "preempted", "unknown", "computed", "deferred", "blocked"])
def test_no_overtaking_special_work(guard):
    obj = fixture()
    old = submit(obj, "head", 14080)
    submit(obj, "new", 64)
    if guard == "priority":
        old.priority = 1
    elif guard == "preempted":
        old.status = RequestStatus.PREEMPTED
    elif guard == "unknown":
        obj._spf_arrivals.pop("head")
    elif guard == "computed":
        old.num_computed_tokens = 64
    elif guard == "deferred":
        obj.deferred_waiting.add("deferred")
    else:
        obj.kv_holding_waiting.add_request(request("hold", 64))
    with patch.object(sched.Scheduler, "schedule", lambda self, flag: list(self.waiting)):
        assert obj.schedule()[0] is old


def test_restoration_on_failure():
    obj = fixture()
    config = obj.scheduler_config
    first = submit(obj, "large", 14336)
    second = submit(obj, "short", 384)
    with patch.object(sched.Scheduler, "schedule", side_effect=RuntimeError("interruption")):
        with pytest.raises(RuntimeError, match="interruption"):
            obj.schedule()
    assert list(obj.waiting) == [first, second]
    assert obj.scheduler_config is config


def test_reserve_is_bounded():
    obj = fixture()
    active = submit(obj, "active", 16320)
    assert obj.schedule().num_scheduled_tokens == {"active": 8192}
    for index in range(10):
        submit(obj, f"short-{index}", 1024)
    output = obj.schedule()
    assert output.num_scheduled_tokens["active"] == 4096
    assert sum(output.num_scheduled_tokens.values()) == 8192
    assert active.num_computed_tokens == 12288
