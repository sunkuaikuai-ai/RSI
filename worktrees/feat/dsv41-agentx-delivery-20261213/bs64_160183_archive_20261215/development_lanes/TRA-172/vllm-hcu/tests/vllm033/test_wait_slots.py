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


@pytest.mark.parametrize("workers,configured,want_tasks,role", [
    (10, None, 20, "kv_producer"),
    (10, 1, 20, "kv_producer"),
    (10, 20, 20, "kv_producer"),
    (10, 160, 160, "kv_producer"),
    (100, 160, 200, "kv_producer"),
    (10, 512, 512, "kv_producer"),
    (10, 160, 20, "kv_consumer"),
])
def test_owner_worker_init_and_sender_listener_slot_matrix(workers, configured, want_tasks, role):
    import threading
    from unittest.mock import MagicMock

    extra = {} if configured is None else {"hcu_sender_wait_slots": configured}

    class FakeTransferConfig:
        def __init__(self, kv_role, extra_cfg):
            self.kv_role = kv_role
            self.kv_connector_extra_config = extra_cfg

        def get_from_extra_config(self, key, default=None):
            return self.kv_connector_extra_config.get(key, default)

    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1),
        kv_transfer_config=FakeTransferConfig(role, dict(extra)),
    )
    kv_cache_config = SimpleNamespace(transfer_groups=())

    def fake_core_init(self, cfg, engine_id, cache_cfg):
        assert cfg is not vllm_config
        self.is_kv_producer = cfg.kv_transfer_config.kv_role == "kv_producer"
        self.is_kv_consumer = cfg.kv_transfer_config.kv_role == "kv_consumer"
        self.num_sender_workers = workers
        self.num_sender_tasks = 2 * workers
        self._physical_blocks_per_logical_kv_block = 1
        self.hostname = "127.0.0.1"
        self.sender_worker_queue = asyncio.Queue()
        self._sender_executor = SimpleNamespace(shutdown=lambda wait=False: None)
        self.sender_loop = SimpleNamespace(is_running=lambda: False)
        self.async_zmq_ctx = SimpleNamespace(term=lambda: None)

    with (
        patch.object(connector, "validate_config", return_value=()),
        patch.object(connector, "draft_context_enabled", return_value=False),
        patch.object(connector, "draft_transfer_groups", return_value=()),
        patch.object(connector, "layer_split_enabled", return_value=True),
        patch.object(connector.core, "get_mooncake_bootstrap_addr", return_value=("127.0.0.1", 8999)),
        patch.object(connector.core.MooncakeConnectorWorker, "__init__", fake_core_init),
        patch.object(connector, "OwnerBootstrap", return_value=MagicMock()),
    ):
        worker = connector.OwnerWorker(vllm_config, "engine-0", kv_cache_config)

    assert worker.num_sender_workers == workers
    assert worker.num_sender_tasks == want_tasks
    assert "bootstrap_server_address" not in vllm_config.kv_transfer_config.kv_connector_extra_config
    if role == "kv_consumer":
        return

    class FakeSocket:
        def bind_to_random_port(self, _):
            return 12345

        async def recv_multipart(self):
            raise connector.core.zmq.ContextTerminated()

        def close(self):
            pass

    spawned = []
    real_create_task = asyncio.create_task

    async def exercise():
        worker.sender_worker_queue = asyncio.Queue()
        worker.async_zmq_ctx = SimpleNamespace(
            socket=lambda kind: FakeSocket(), term=lambda: None)
        worker.register_worker_with_bootstrap = AsyncMock(return_value=None)
        worker._sender_worker = lambda sock: asyncio.sleep(10)

        def capture_task(coro):
            task = real_create_task(coro)
            spawned.append(task)
            return task

        ready = threading.Event()
        with patch.object(asyncio, "create_task", side_effect=capture_task):
            await worker._mooncake_sender_listener(ready)
        assert ready.is_set()
        assert len(spawned) == want_tasks

    asyncio.run(exercise())


def test_wait_slot_error_and_cancellation_lifecycle():
    worker = bare_worker()
    worker.num_sender_tasks = 4
    worker._encoder = SimpleNamespace(encode=lambda response: response)
    worker._xfer_meta_decoder = SimpleNamespace(decode=lambda payload: payload.decode())
    sent = []

    class RecordingSocket:
        async def send_multipart(self, frame):
            sent.append(frame)

    sock = RecordingSocket()

    async def exercise():
        worker.sender_worker_queue = asyncio.Queue()
        started = {}
        events = {}
        ok = []

        async def fake_send_kv(identity, _sock, req_id):
            if req_id == "slow":
                started[req_id] = asyncio.Event()
                started[req_id].set()
                await events.setdefault(req_id, asyncio.Event()).wait()
                return
            if req_id == "boom":
                raise TimeoutError("decode wait timed out")
            ok.append(req_id)

        worker.send_kv_to_decode = fake_send_kv
        tasks = [asyncio.create_task(worker._sender_worker(sock)) for _ in range(worker.num_sender_tasks)]
        try:
            await worker.sender_worker_queue.put((b"peer-slow", b"slow"))
            await worker.sender_worker_queue.put((b"peer-boom", b"boom"))
            await worker.sender_worker_queue.put((b"peer-fast", b"fast"))
            while "fast" not in ok or len(sent) < 1:
                await asyncio.sleep(0)
            assert any(ident == b"peer-boom" and resp.status == connector.core.MooncakeXferResponseStatus.ERROR
                       for ident, resp in sent)
            events.setdefault("slow", asyncio.Event()).set()
            await asyncio.wait_for(worker.sender_worker_queue.join(), timeout=5)
            assert ok == ["fast"]
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    asyncio.run(exercise())
