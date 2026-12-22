import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from hcu_vllm_das import mooncake_layer_split as connector
from test_mooncake_layer_split import bare_worker


def transfer(role, slots):
    return SimpleNamespace(kv_role=role, get_from_extra_config=lambda key, default: slots)


@pytest.mark.parametrize("slots", [False, -1, 0, 513, 3.5, "64"])
def test_invalid_slot_count(slots):
    with pytest.raises(ValueError):
        connector._sender_wait_slots(transfer("kv_producer", slots))


def test_default_and_consumers_unchanged():
    assert connector._sender_wait_slots(transfer("kv_producer", None)) is None
    assert connector._sender_wait_slots(transfer("kv_consumer", 160)) is None


@pytest.mark.parametrize("concurrency", [64, 128])
@pytest.mark.parametrize("slots", [None, 160])
def test_ready_message_behind_blocked_pulls(concurrency, slots):
    async def exercise():
        worker = bare_worker()
        worker.opaque_packed_storages = set()
        worker._producer_cache_is_replicated = lambda: False
        worker.sender_worker_queue = asyncio.Queue()
        worker.transfer_topo = SimpleNamespace(handshake_target_ranks=lambda width: [0])
        worker._xfer_meta_decoder = SimpleNamespace(decode=lambda metadata: metadata)
        worker._encoder = SimpleNamespace(encode=lambda response: response)
        worker._prepare_transfer_regions = lambda metadata: ([], [], None)
        worker._build_transfer_params = AsyncMock(return_value=([], [], [], [], None))
        worker.reqs_need_send = {}
        worker.finished_sending_reqs = set()
        acked = set()
        short_ack = asyncio.Event()
        async def acknowledge(message):
            ident, response = message
            assert not response.err_reqs and list(response.ok_reqs) == [ident]
            assert ident not in acked
            acked.add(ident)
            if ident == "short":
                short_ack.set()
        sock = SimpleNamespace(send_multipart=acknowledge)
        ready = {}
        for index in range(concurrency):
            ident = "short" if index == concurrency - 1 else f"long{index}"
            ready[ident] = asyncio.Event()
            worker.reqs_need_send[ident] = SimpleNamespace(
                p_req_id=ident, transfer_id=ident, ready=ready[ident],
                need_send=1, sent=0, sending=0, local_block_ids=[])
            meta = SimpleNamespace(remote_tp_size=1, remote_tp_rank=0, remote_pp_size=1,
                                   registered_row_offsets=[], kv_block_lens=[], block_lens=[],
                                   layout_id=0, req_blocks={ident: (ident, [])})
            worker.sender_worker_queue.put_nowait((ident, meta))
        ready["short"].set()
        count = connector._sender_wait_slots(transfer("kv_producer", slots)) or 20
        tasks = [asyncio.create_task(worker._sender_worker(sock)) for _ in range(count)]
        try:
            for _ in range(30):
                await asyncio.sleep(0)
            print("HOL", concurrency, count, "queued", worker.sender_worker_queue.qsize(),
                  "short_before_long", short_ack.is_set())
            assert worker.sender_worker_queue.qsize() == max(0, concurrency - count)
            assert short_ack.is_set() == (count >= concurrency)
            for event in ready.values():
                event.set()
            await asyncio.wait_for(worker.sender_worker_queue.join(), timeout=5)
            assert acked == set(ready) == worker.finished_sending_reqs
            assert not worker.reqs_need_send
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
    with patch.object(connector.core, "_validate_asymmetric_region_lengths", return_value=None):
        asyncio.run(exercise())
