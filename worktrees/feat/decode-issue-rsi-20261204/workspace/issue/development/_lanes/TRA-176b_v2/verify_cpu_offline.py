"""Dependency-free CPU checks using pinned Core/Delivery source and local rsibox."""
import argparse
import importlib.util
import logging
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent
PLUGIN = "adapter_extension/src/hcu_vllm_das"
DELIVERY = "0f5b844bd82e8701312a5f7b42b96d094ef88a9c"
CORE = "c440c089fe9621c5b03e1618cf86a13e95de8bf1"
SWAP = runpy.run_path(str(ROOT / "vllm-hcu/tests/vllm033/test_tra176b_swap_cpu.py"))
CALLS = []


def source(repo, commit, path):
    return subprocess.check_output(["git", "-C", repo, "show", f"{commit}:{path}"], text=True)


def register(name, **attrs):
    module = ModuleType(name)
    vars(module).update(attrs)
    sys.modules[name] = module
    parent, _, child = name.rpartition(".")
    if parent in sys.modules:
        setattr(sys.modules[parent], child, module)
    return module


def load(name, text):
    module = register(name)
    exec(compile(text, name, "exec", dont_inherit=True), vars(module))
    return module


class Ids:
    device = "cuda"
    is_cuda = True

    def __init__(self, values, dtype, contiguous=True):
        self.values, self.dtype, self.contiguous = values, dtype, contiguous

    def numel(self):
        return len(self.values)

    def is_contiguous(self):
        return self.contiguous

    def __getitem__(self, item):
        return Ids(self.values[item], self.dtype, self.contiguous)

    def to(self, dtype):
        assert self.dtype == "int32" and dtype == "int64"
        CALLS.append("cast")
        return Ids(self.values, dtype)


class Bytes:
    def __init__(self, storage=None, device="cuda"):
        self.storage = storage
        self.device = device
        self.is_cuda = device == "cuda"

    def untyped_storage(self):
        return self.storage

    def set_(self, storage, offset, shape, strides):
        self.storage, self.offset = storage, offset
        self.rows, self.width = shape
        self.stride, inner = strides
        assert inner == 1 and offset + (self.rows - 1) * self.stride + self.width <= len(storage)

    def __getitem__(self, item):
        rows, cols = item
        assert rows == slice(None)
        region = Bytes(device=self.device)
        region.set_(self.storage, self.offset + cols.start,
                    (self.rows, cols.stop - cols.start), (self.stride, 1))
        return region

    def storage_offset(self):
        return self.offset

    data_ptr = storage_offset

    def view(self, dtype):
        if dtype == -1:
            assert self.width == self.stride
            return memoryview(self.storage)[self.offset:self.offset + self.rows * self.width]
        assert dtype == "int64" and self.offset % 8 == self.width % 8 == self.stride % 8 == 0
        return self

    def row(self, index):
        assert 0 <= index < self.rows
        start = self.offset + self.stride * index
        return memoryview(self.storage)[start:start + self.width]

    def index_copy_(self, dim, ids, wire):
        assert dim == 0 and ids.dtype == "int64"
        CALLS.append("scatter")
        for row, block in enumerate(ids.values):
            self.row(block)[:] = wire.row(row)


def select(region, dim, ids, *, out):
    assert dim == 0 and ids.dtype == "int64"
    CALLS.append("gather")
    for row, block in enumerate(ids.values):
        out.row(row)[:] = region.row(block)


def launch(grid, src, dst, ids, rows, cols, src_stride, dst_stride, gather, scatter, **options):
    assert (gather, scatter) in ((1, 0), (0, 1))
    assert grid == (rows, (cols + 511) // 512) and rows == ids.numel()
    assert options == dict(BLOCK_COLS=512, num_warps=4, num_stages=1)
    assert src.stride == src_stride * 8 and dst.stride == dst_stride * 8
    assert src.width == dst.width == cols * 8
    CALLS.append(("pack" if gather else "unpack", ids.dtype, cols * 8))
    for row, block in enumerate(ids.values):
        dst.row(block if scatter else row)[:] = src.row(block if gather else row)


def parity(broadcast, ids, width, stride, capacity, fast_widths, device="cuda"):
    blocks, offset = 8, 64
    wire = offset + blocks * stride + 128
    owner = bytearray((bytes(range(251)) * ((wire + capacity) // 251 + 2)))
    peer = bytearray([173]) * len(owner)
    expected = peer.copy()
    original = owner.copy()
    for block in ids.values:
        start = offset + block * stride
        expected[start:start + width] = owner[start:start + width]
    queue = []
    CALLS.clear()
    for rank, storage in enumerate((owner, peer)):
        def transfer(payload, src):
            assert src == 0 and 0 < len(payload) <= capacity
            if rank == 0:
                queue.append(bytes(payload))
            else:
                payload[:] = queue.pop(0)

        pcp = SimpleNamespace(rank_in_group=rank, broadcast=transfer)
        broadcast(Bytes(storage, device), pcp, 0, ids, blocks, offset, stride, width, wire, capacity)
    assert not queue and owner[:wire] == original[:wire] and peer[:wire] == expected[:wire]
    assert peer[wire + capacity:] == expected[wire + capacity:]
    assert owner[wire + capacity:] == original[wire + capacity:]
    expected_calls = []
    reference = broadcast.__name__ == "_run_reference_broadcast"
    for fast, slow in (("pack", "gather"), ("unpack", "scatter")):
        if reference and ids.numel() and ids.dtype == "int32":
            expected_calls.append("cast")
        for column in range(0, width, capacity):
            size = min(capacity, width - column)
            for start in range(0, ids.numel(), capacity // size):
                if size in fast_widths:
                    expected_calls.append((fast, ids.dtype, size))
                else:
                    if not reference and ids.dtype == "int32":
                        expected_calls.append("cast")
                    expected_calls.append(slow)
    assert CALLS == expected_calls, (CALLS, expected_calls)


def exercise(module, rank):
    pcp = SimpleNamespace(rank_in_group=rank, broadcast=lambda wire, src: None)
    for owner in (0, 4):
        module._broadcast_pages(Bytes(bytearray(1024)), pcp, owner, Ids([1, 2], "int64"),
                                4, 0, 64, 64, 512, 512)


def check_launch_failure(module):
    for rank in (0, 1):
        CALLS.clear()
        pcp = SimpleNamespace(rank_in_group=rank, broadcast=lambda wire, src: CALLS.append("broadcast"))
        with patch.object(module._copy_pages_u64_kernel, "launch", side_effect=RuntimeError("launch")):
            try:
                module._broadcast_pages(Bytes(bytearray(1024)), pcp, 0, Ids([1], "int32"),
                                        4, 0, 64, 64, 512, 512)
            except RuntimeError as error:
                assert str(error) == "launch"
            else:
                raise AssertionError("launch failure was swallowed")
        assert CALLS == (["broadcast"] if rank else [])
    print("PASS owner/peer launch failures propagate without retry")


def check_plan_lifetime(module):
    from hcu_vllm_das import dsa_prefill_pages as pages

    group = pages.PageGroup(0, 128, 8, ("first", "second"))
    output = SimpleNamespace(num_scheduled_tokens={"left": 256, "right": 256})
    requests = {
        "left": pages.PrefillRequest("left", 0, 256, ([5, 1],), False),
        "right": pages.PrefillRequest("right", 0, 256, ([1, 7],), False),
    }
    planned = pages.fresh_prefill_page_ids(output, [group], requests=requests)
    assert planned == {0: (1, 5, 7)}
    for invalid in (-1, 0, 8):
        requests["left"].block_ids[0][0] = invalid
        assert pages.fresh_prefill_page_ids(output, [group], requests=requests) is None

    ids = Ids(planned[0], "int64")
    plan = pages.PrefillPages({"first": ids, "second": ids}, {"first": (0, False), "second": (0, False)})
    cache = SimpleNamespace(
        shape=(8, 64), ndim=2, stride=lambda *axis: 64 if axis else (64, 1),
        numel=lambda: 512, element_size=lambda: 1, storage_offset=lambda: 0,
        untyped_storage=lambda: SimpleNamespace(nbytes=lambda: 4096),
    )
    context = SimpleNamespace(attn_metadata=plan.by_prefix)
    transfers = []

    def send(*args):
        assert args[3] is ids
        transfers.append(args[3].values)

    with pages.prefill_pages_scope(plan), patch.multiple(
        module, get_forward_context=lambda: context, get_pcp_group=lambda: None, _broadcast_pages=send,
    ), patch.object(module.torch, "cuda", SimpleNamespace(is_current_stream_capturing=lambda: False), create=True):
        for prefix in ("first", "first"):
            module.broadcast_kv_source_cache(prefix, 0, cache)
        assert len(transfers) == 1 and plan.ready("first")
        plan.prepared_kv_source = SimpleNamespace(prefix="first")
        with patch.object(module, "_broadcast_pages", side_effect=RuntimeError("interrupted")):
            try:
                module.broadcast_kv_source_cache("second", 0, cache)
            except RuntimeError as error:
                assert str(error) == "interrupted"
            else:
                raise AssertionError("interrupted transfer marked ready")
        assert not plan.ready("second")
        module.broadcast_kv_source_cache("second", 0, cache)
        assert len(transfers) == 2 and plan.ready("second") and not plan.ready("first")
        assert plan.prepared_kv_source is None
    assert pages.active_prefill_pages() is None
    print("PASS shared page deduplication, invalid IDs, interrupted transfer, receive-slot reuse")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delivery", required=True, type=Path, help="Delivery vllm-hcu checkout")
    parser.add_argument("--core", required=True, type=Path, help="vllm checkout")
    args = parser.parse_args()
    assert __debug__, "Assertions must be enabled"
    candidate = SWAP["MODULE_PATH"].read_text(encoding="utf-8")
    assert SWAP["delivery_source"](candidate) == source(args.delivery, DELIVERY, f"{PLUGIN}/dsa_cache_layer_split.py")
    print("PASS exact Delivery fixture", DELIVERY, SWAP["BASE_SHA256"])
    register("torch", uint8="uint8", int32="int32", int64="int64", index_select=select,
             empty=lambda count, dtype, device: Bytes(device=device))
    register("torch.distributed")
    register("vllm")
    register("vllm.logger", init_logger=logging.getLogger)
    register("vllm.distributed", get_pcp_group=None)
    register("vllm.forward_context", get_forward_context=None)
    register("vllm.platforms", current_platform=None, vllm_version_matches_substr=None)
    register("vllm.utils.math_utils", cdiv=None)
    register("vllm.envs", VLLM_TRITON_FORCE_FIRST_CONFIG=False)
    register("vllm.v1.core.kv_cache_planning", DefaultKVCacheConfigBuilder=object, _get_layer_block_stride=None)
    register("vllm.v1.kv_cache_interface", KVCacheConfig=None, KVCacheTensor=None, MLAAttentionSpec=None,
             SlidingWindowMLASpec=None, UniformTypeKVCacheSpecs=None, compute_layout_strides=None)
    register("hcu_vllm_das", __path__=[])
    for name in ("adapter_api", "layer_split_config", "dsa_prefill_pages"):
        load(f"hcu_vllm_das.{name}", source(args.delivery, DELIVERY, f"{PLUGIN}/{name}.py"))
    register("hcu_vllm_das.mooncake_layer_split", draft_context_enabled=lambda config: True,
             validate_config=lambda config: None)
    sys.modules["triton"] = None
    core_files = {name: source(args.core, CORE, f"vllm/triton_utils/{name}.py")
                  for name in ("importing", "tensor_descriptor", "__init__")}
    for present in (False, True):
        with patch("importlib.util.find_spec", return_value=object() if present else None):
            load("vllm.triton_utils.importing", core_files["importing"])
        load("vllm.triton_utils.tensor_descriptor", core_files["tensor_descriptor"])
        utils = load("vllm.triton_utils", core_files["__init__"])
        module = load("hcu_vllm_das.dsa_cache_layer_split", candidate)
        assert not module.HAS_TRITON
        layout = load("hcu_vllm_das.dsa_cache_layout", source(args.delivery, DELIVERY, f"{PLUGIN}/dsa_cache_layout.py"))
        config = SimpleNamespace(kv_transfer_config=None)
        assert layout.builder_for_config(config) is None
        config.additional_config = {"hcu_layer_split": {"enabled": False}}
        config.kv_transfer_config = SimpleNamespace(kv_role="kv_consumer", kv_connector="HcuLayerSplitMooncakeConnector")
        assert layout.builder_for_config(config) == "hcu_vllm_das.dsa_cache_pools.DSparkConsumerCacheBuilder"
        for dtype in ("int32", "int64"):
            parity(module._broadcast_pages, Ids([5, 1, 7], dtype), 4608, 63360, 9216, set())
        print("PASS Core placeholder, disabled layout, consumer selection, aligned fallback; spec present:", present)

    utils.HAS_TRITON = True
    utils.triton = SimpleNamespace(jit=lambda fn: SWAP["SimulatedJit"](fn, launch))
    module = load("hcu_vllm_das.dsa_cache_layer_split", candidate)
    reference = runpy.run_path(str(ROOT / "verify_gpu_parity.py"))["_run_reference_broadcast"]
    check_launch_failure(module)
    check_plan_lifetime(module)
    for dtype in ("int32", "int64"):
        ids = Ids([5, 1, 7], dtype)
        for width in (19008, 2304, 37440, 4608):
            stride = 114048 if width == 19008 else 63360
            for capacity in (4 * width, 4608):
                parity(module._broadcast_pages, ids, width, stride, capacity, {width, 4608, 576})
                parity(reference, ids, width, stride, capacity, set())
        for case_ids, width, stride, capacity, fast in (
            (ids, 19012, 19016, 65536, set()), (ids, 4612, 63360, 4608, {4608}),
            (Ids(ids.values, dtype, False), 4608, 63360, 65536, set()),
            (ids, 52, 128, 28, set()), (ids, 128, 132, 512, set()),
            (Ids([], dtype), 128, 128, 512, set()),
        ):
            parity(module._broadcast_pages, case_ids, width, stride, capacity, fast)
            parity(reference, case_ids, width, stride, capacity, set())
        parity(module._broadcast_pages, ids, 4608, 63360, 65536, set(), device="cpu")
        print("PASS byte parity, guards, launch/cast trace, reference:", dtype, "19008/2304/37440/4608, split, mixed, empty")
    with tempfile.TemporaryDirectory(dir=ROOT) as work, \
         patch("subprocess.run", side_effect=AssertionError("lifecycle must not consult Git")):
        counts, undone = SWAP["check_swap"](Path(work), exercise)
        print("PASS isolated rsibox stage/apply, 8 simulated ranks, equal witnesses, undo:", undone, counts["rank0"])


if __name__ == "__main__":
    main()
