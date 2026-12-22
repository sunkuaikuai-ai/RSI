# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU contract and rsibox hot-swap tests for TRA-176b unified Triton page copy."""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path
import sys
import types
from unittest.mock import patch

import pytest
import torch
import triton

from hcu_vllm_das import dsa_cache_layer_split as runtime

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = (
    REPO_ROOT / "adapter_extension" / "src" / "hcu_vllm_das" / "dsa_cache_layer_split.py"
)
RSIBOX_LIVELAB = REPO_ROOT.parent / "rsibox" / "core" / "livelab"
REAL_WIDTHS = (19008, 2304, 37440, 4608)


class _FakeTritonCompiledKernel:
    """CPU simulator matching _copy_pages_u64_kernel's exact int64 row copy semantics."""

    function = None
    packed_metadata = None

    def launch_metadata(self, grid, stream, *args):
        return None

    def run(self, grid_0, grid_1, grid_2, stream, function, packed_metadata,
            launch_metadata, enter_hook, exit_hook, *args, **kwargs):
        (
            src_ptr,
            dst_ptr,
            ids_ptr,
            num_rows,
            cols_i64,
            src_row_stride_i64,
            dst_row_stride_i64,
            src_indexed,
            dst_indexed,
        ) = args[:9]
        ids_t = ids_ptr._inner if isinstance(ids_ptr, _FakeCudaTensorProxy) else ids_ptr
        assert isinstance(src_ptr, torch.Tensor) and src_ptr.dtype == torch.int64
        assert isinstance(dst_ptr, torch.Tensor) and dst_ptr.dtype == torch.int64
        assert isinstance(ids_t, torch.Tensor) and ids_t.dtype in (torch.int32, torch.int64)
        assert src_ptr.stride(0) == src_row_stride_i64 and src_ptr.stride(1) == 1
        assert dst_ptr.stride(0) == dst_row_stride_i64 and dst_ptr.stride(1) == 1
        assert grid_0 == num_rows
        assert grid_1 == (cols_i64 + 511) // 512
        for row_idx in range(num_rows):
            src_row = int(ids_t[row_idx].item()) if src_indexed != 0 else row_idx
            dst_row = int(ids_t[row_idx].item()) if dst_indexed != 0 else row_idx
            dst_ptr[dst_row, :cols_i64].copy_(src_ptr[src_row, :cols_i64])


class _FakeCudaModule:
    """Wrap torch module only for runtime.torch inside _broadcast_pages."""

    def __init__(self, real_torch):
        self._real = real_torch

    def __getattr__(self, name):
        return getattr(self._real, name)

    def empty(self, *args, **kwargs):
        kwargs.pop("device", None)
        t = self._real.empty(*args, **kwargs)
        return _FakeCudaTensorProxy(t)


class _FakeCudaTensorProxy:
    """Minimal proxy over a real CPU tensor presenting is_cuda=True for guard tests."""

    def __init__(self, inner: torch.Tensor):
        self._inner = inner

    @property
    def is_cuda(self):
        return True

    @property
    def device(self):
        return types.SimpleNamespace(type="cuda", index=0)

    def set_(self, storage, offset, size, stride):
        self._inner.set_(storage, offset, size, stride)

    def view(self, dtype):
        return self._inner.view(dtype)

    def storage_offset(self):
        return self._inner.storage_offset()

    def data_ptr(self):
        return self._inner.data_ptr()

    def index_copy_(self, dim, index, source):
        idx = index._inner if isinstance(index, _FakeCudaTensorProxy) else index
        src = source._inner if isinstance(source, _FakeCudaTensorProxy) else source
        return self._inner.index_copy_(dim, idx, src)

    def __getitem__(self, item):
        res = self._inner[item]
        return _FakeCudaTensorProxy(res) if isinstance(res, torch.Tensor) else res

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _install_cpu_triton_harness(kernel_fn):
    from triton.backends.compiler import GPUTarget

    fake_kernel = _FakeTritonCompiledKernel()
    orig_active = triton.runtime.driver._active
    orig_do_compile = kernel_fn._do_compile
    triton.runtime.driver._active = types.SimpleNamespace(
        get_current_device=lambda: 0,
        get_current_stream=lambda _dev: 0,
        get_current_target=lambda: GPUTarget("hip", "gfx938", 64),
    )
    kernel_fn._do_compile = lambda *args, **kwargs: fake_kernel
    kernel_fn.function = None
    return orig_active, orig_do_compile


def _restore_cpu_triton_harness(kernel_fn, orig_active, orig_do_compile):
    triton.runtime.driver._active = orig_active
    kernel_fn._do_compile = orig_do_compile


def test_ast_single_kernel_and_no_nested_closures():
    source = MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    bcast_nodes = [
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_broadcast_pages"
    ]
    assert len(bcast_nodes) == 1
    nested = [
        type(child).__name__
        for child in ast.walk(bcast_nodes[0])
        if child is not bcast_nodes[0]
        and isinstance(
            child,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.Lambda,
                ast.GeneratorExp,
                ast.ListComp,
                ast.SetComp,
                ast.DictComp,
            ),
        )
    ]
    assert nested == []

    kernel_nodes = [
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_copy_pages_u64_kernel"
    ]
    assert len(kernel_nodes) == 1
    assert any(
        isinstance(d, ast.Attribute) and d.attr == "jit"
        for d in kernel_nodes[0].decorator_list
    )


def test_cpu_tensors_fall_back_without_cuda_init():
    num_blocks, page_bytes, byte_stride = 6, 128, 192
    total_bytes = num_blocks * byte_stride + 4096
    owner_buf = torch.zeros(total_bytes, dtype=torch.uint8)
    peer_buf = torch.zeros(total_bytes, dtype=torch.uint8)
    owner_cache = owner_buf[:num_blocks * byte_stride].as_strided((num_blocks, page_bytes), (byte_stride, 1))
    peer_cache = peer_buf[:num_blocks * byte_stride].as_strided((num_blocks, page_bytes), (byte_stride, 1))
    owner_cache[1].fill_(37)
    owner_cache[4].fill_(91)
    peer_cache[0].fill_(255)
    peer_cache[2].fill_(177)

    ids = torch.tensor([1, 4], dtype=torch.int64)
    wire_offset = num_blocks * byte_stride + 256
    wire_box = {}

    def owner_bcast(wire, src):
        wire_box["data"] = wire.clone()

    def peer_bcast(wire, src):
        wire.copy_(wire_box["data"])

    with patch.object(runtime, "_copy_pages_u64_kernel", side_effect=AssertionError("CPU must fall back")):
        runtime._broadcast_pages(
            owner_cache, types.SimpleNamespace(rank_in_group=0, broadcast=owner_bcast),
            0, ids, num_blocks, 0, byte_stride, page_bytes, wire_offset, 1024,
        )
        runtime._broadcast_pages(
            peer_cache, types.SimpleNamespace(rank_in_group=1, broadcast=peer_bcast),
            0, ids, num_blocks, 0, byte_stride, page_bytes, wire_offset, 1024,
        )
    assert torch.equal(peer_cache[1], owner_cache[1])
    assert torch.equal(peer_cache[4], owner_cache[4])
    assert torch.all(peer_cache[0] == 255)
    assert torch.all(peer_cache[2] == 177)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("width", REAL_WIDTHS)
@pytest.mark.parametrize("ids_dtype", [torch.int64, torch.int32])
def test_triton_gather_and_scatter_parity_real_widths(width, ids_dtype):
    num_blocks = 12
    byte_stride = width + 64
    byte_offset = 64
    wire_offset = byte_offset + num_blocks * byte_stride + 256
    capacity = 4608  # Exercise column != 0 for 19008 and 37440, single column for 2304/4608.
    total_bytes = wire_offset + capacity + 256

    owner_buf = torch.zeros(total_bytes, dtype=torch.uint8)
    peer_buf = torch.zeros(total_bytes, dtype=torch.uint8)
    owner_pages = torch.empty(0, dtype=torch.uint8)
    owner_pages.set_(owner_buf.untyped_storage(), byte_offset, (num_blocks, width), (byte_stride, 1))
    peer_pages = torch.empty(0, dtype=torch.uint8)
    peer_pages.set_(peer_buf.untyped_storage(), byte_offset, (num_blocks, width), (byte_stride, 1))

    # Populate distinct deterministic pattern on selected and unselected rows.
    gen = torch.Generator().manual_seed(176 + width)
    pattern = torch.randint(0, 256, (num_blocks, width), dtype=torch.uint8, generator=gen)
    owner_pages.copy_(pattern)
    peer_pages.fill_(203)
    peer_buf[:byte_offset] = 77
    for b in range(num_blocks):
        s = byte_offset + b * byte_stride + width
        peer_buf[s:byte_offset + (b + 1) * byte_stride] = 88

    selected = [1, 3, 7, 10]
    ids_cpu = torch.tensor(selected, dtype=ids_dtype)
    ids_proxy = _FakeCudaTensorProxy(ids_cpu)
    owner_proxy = _FakeCudaTensorProxy(owner_pages)
    peer_proxy = _FakeCudaTensorProxy(peer_pages)

    orig_active, orig_compile = _install_cpu_triton_harness(runtime._copy_pages_u64_kernel)
    launch_calls = []
    orig_getitem = type(runtime._copy_pages_u64_kernel).__getitem__

    def tracked_getitem(self, grid):
        runner = orig_getitem(self, grid)
        def wrapped(*args, **kwargs):
            launch_calls.append((grid, args[7], args[8], args[4]))
            return runner(*args, **kwargs)
        return wrapped

    wire_queue = []
    def owner_bcast(wire, src):
        wire_queue.append(wire._inner.clone() if isinstance(wire, _FakeCudaTensorProxy) else wire.clone())

    def peer_bcast(wire, src):
        dst = wire._inner if isinstance(wire, _FakeCudaTensorProxy) else wire
        dst.copy_(wire_queue.pop(0))

    try:
        with patch.object(type(runtime._copy_pages_u64_kernel), "__getitem__", tracked_getitem), \
             patch.object(runtime, "torch", _FakeCudaModule(torch)):
            runtime._broadcast_pages(
                owner_proxy, types.SimpleNamespace(rank_in_group=0, broadcast=owner_bcast),
                0, ids_proxy, num_blocks, byte_offset, byte_stride, width, wire_offset, capacity,
            )
            runtime._broadcast_pages(
                peer_proxy, types.SimpleNamespace(rank_in_group=1, broadcast=peer_bcast),
                0, ids_proxy, num_blocks, byte_offset, byte_stride, width, wire_offset, capacity,
            )
    finally:
        _restore_cpu_triton_harness(runtime._copy_pages_u64_kernel, orig_active, orig_compile)

    assert len(launch_calls) > 0
    assert any(c[1] == 1 and c[2] == 0 for c in launch_calls)
    assert any(c[1] == 0 and c[2] == 1 for c in launch_calls)
    for b in range(num_blocks):
        if b in selected:
            assert torch.equal(peer_pages[b], owner_pages[b])
        else:
            assert torch.all(peer_pages[b] == 203)
    assert torch.all(peer_buf[:byte_offset] == 77)
    for b in range(num_blocks):
        s = byte_offset + b * byte_stride + width
        assert torch.all(peer_buf[s:byte_offset + (b + 1) * byte_stride] == 88)


@pytest.mark.parametrize(
    "case_name,byte_offset,byte_stride,page_bytes,wire_offset,capacity,ids_dtype,contig_ids",
    [
        ("width_not_div8", 64, 128, 100, 1024, 512, torch.int64, True),
        ("stride_not_div8", 64, 132, 128, 1024, 512, torch.int64, True),
        ("region_offset_not_div8", 68, 128, 128, 1024, 512, torch.int64, True),
        ("wire_offset_not_div8", 64, 128, 128, 1028, 512, torch.int64, True),
        ("column_not_div8", 64, 128, 52, 1024, 28, torch.int64, True),
        ("ids_non_contiguous", 64, 128, 128, 1024, 512, torch.int64, False),
    ],
)
def test_alignment_stride_and_dtype_guards_fall_back_safely(
    case_name, byte_offset, byte_stride, page_bytes, wire_offset, capacity, ids_dtype, contig_ids
):
    num_blocks = 5
    total_bytes = wire_offset + capacity + 512
    owner_buf = torch.zeros(total_bytes, dtype=torch.uint8)
    peer_buf = torch.zeros(total_bytes, dtype=torch.uint8)
    owner_pages = torch.empty(0, dtype=torch.uint8)
    owner_pages.set_(owner_buf.untyped_storage(), byte_offset, (num_blocks, page_bytes), (byte_stride, 1))
    peer_pages = torch.empty(0, dtype=torch.uint8)
    peer_pages.set_(peer_buf.untyped_storage(), byte_offset, (num_blocks, page_bytes), (byte_stride, 1))

    owner_pages[1].fill_(55)
    owner_pages[3].fill_(66)
    peer_pages.fill_(9)

    ids_base = torch.tensor([1, 4, 3, 4], dtype=ids_dtype)
    ids_cpu = torch.tensor([1, 3], dtype=ids_dtype) if contig_ids else ids_base[::2]
    ids_proxy = _FakeCudaTensorProxy(ids_cpu)

    owner_proxy = _FakeCudaTensorProxy(owner_pages)
    peer_proxy = _FakeCudaTensorProxy(peer_pages)

    triton_calls = []
    orig_active, orig_compile = _install_cpu_triton_harness(runtime._copy_pages_u64_kernel)
    orig_getitem = type(runtime._copy_pages_u64_kernel).__getitem__

    def tracked_getitem(self, grid):
        runner = orig_getitem(self, grid)
        def wrapped(*args, **kwargs):
            triton_calls.append(args[4])
            return runner(*args, **kwargs)
        return wrapped

    wire_queue = []
    def owner_bcast(wire, src):
        wire_queue.append(wire._inner.clone() if isinstance(wire, _FakeCudaTensorProxy) else wire.clone())

    def peer_bcast(wire, src):
        dst = wire._inner if isinstance(wire, _FakeCudaTensorProxy) else wire
        dst.copy_(wire_queue.pop(0))

    real_select = torch.index_select
    def patched_select(inp, dim, idx, *, out=None):
        inp_r = inp._inner if isinstance(inp, _FakeCudaTensorProxy) else inp
        idx_r = idx._inner if isinstance(idx, _FakeCudaTensorProxy) else idx
        out_r = out._inner if isinstance(out, _FakeCudaTensorProxy) else out
        return real_select(inp_r, dim, idx_r, out=out_r)

    fake_torch = _FakeCudaModule(torch)
    fake_torch.index_select = patched_select

    try:
        with patch.object(type(runtime._copy_pages_u64_kernel), "__getitem__", tracked_getitem), \
             patch.object(runtime, "torch", fake_torch):
            runtime._broadcast_pages(
                owner_proxy, types.SimpleNamespace(rank_in_group=0, broadcast=owner_bcast),
                0, ids_proxy,
                num_blocks, byte_offset, byte_stride, page_bytes, wire_offset, capacity,
            )
            runtime._broadcast_pages(
                peer_proxy, types.SimpleNamespace(rank_in_group=1, broadcast=peer_bcast),
                0, ids_proxy,
                num_blocks, byte_offset, byte_stride, page_bytes, wire_offset, capacity,
            )
    finally:
        _restore_cpu_triton_harness(runtime._copy_pages_u64_kernel, orig_active, orig_compile)

    assert triton_calls == [], f"{case_name} unexpectedly hit Triton: {triton_calls}"
    assert torch.all(peer_pages[1] == 55)
    assert torch.all(peer_pages[3] == 66)
    assert torch.all(peer_pages[[0, 2, 4]] == 9)


def test_unsupported_ids_dtype_skips_triton_and_falls_back():
    num_blocks, byte_stride, page_bytes, wire_offset, capacity = 4, 128, 128, 1024, 512
    buf = torch.zeros(wire_offset + capacity + 256, dtype=torch.uint8)
    pages = torch.empty(0, dtype=torch.uint8)
    pages.set_(buf.untyped_storage(), 64, (num_blocks, page_bytes), (byte_stride, 1))
    ids_proxy = _FakeCudaTensorProxy(torch.tensor([1, 2], dtype=torch.int16))
    pages_proxy = _FakeCudaTensorProxy(pages)
    triton_calls = []
    orig_getitem = type(runtime._copy_pages_u64_kernel).__getitem__

    def tracked_getitem(self, grid):
        triton_calls.append(grid)
        return orig_getitem(self, grid)

    fake_torch = _FakeCudaModule(torch)
    fallback_calls = []
    fake_torch.index_select = lambda *a, **k: fallback_calls.append("index_select")

    with patch.object(type(runtime._copy_pages_u64_kernel), "__getitem__", tracked_getitem), \
         patch.object(runtime, "torch", fake_torch):
        runtime._broadcast_pages(
            pages_proxy, types.SimpleNamespace(rank_in_group=0, broadcast=lambda _w, src: None),
            0, ids_proxy, num_blocks, 64, byte_stride, page_bytes, wire_offset, capacity,
        )
    assert triton_calls == []
    assert fallback_calls == ["index_select"]


def test_triton_compiles_gfx938_with_int64_indexing():
    from triton.backends.compiler import GPUTarget

    target = GPUTarget("hip", "gfx938", 64)
    for ids_ty in ("*i64", "*i32"):
        src = triton.compiler.ASTSource(
            fn=runtime._copy_pages_u64_kernel,
            signature={
                "src_ptr": "*i64",
                "dst_ptr": "*i64",
                "ids_ptr": ids_ty,
                "num_rows": "i32",
                "cols_i64": "i64",
                "src_row_stride_i64": "i64",
                "dst_row_stride_i64": "i64",
                "src_indexed": "i32",
                "dst_indexed": "i32",
                "BLOCK_COLS": "constexpr",
            },
            constexprs={"BLOCK_COLS": 512},
        )
        compiled = triton.compile(src, target=target, options={"num_warps": 4, "num_stages": 1})
        assert "hsaco" in compiled.asm
        ttir = compiled.asm["ttir"]
        assert "arith.muli" in ttir and ": i64" in ttir
        # Verify >2GiB stride arithmetic stays 64-bit in TTIR.
        assert "!tt.ptr<i64>, i64" in ttir


def test_rsibox_swap_lifecycle_and_zero_uneven_witness(tmp_path):
    if not RSIBOX_LIVELAB.is_dir():
        pytest.skip("rsibox not present next to vllm-hcu")
    if str(RSIBOX_LIVELAB) not in sys.path:
        sys.path.insert(0, str(RSIBOX_LIVELAB))

    from kernel import coordinator as C
    from kernel import journal as J
    from kernel import swap as S
    from kernel import witness as W

    # Create a pristine base copy under tmp_path and load it as an isolated module.
    new_src = MODULE_PATH.read_text(encoding="utf-8")
    import subprocess
    proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "show",
         "HEAD:adapter_extension/src/hcu_vllm_das/dsa_cache_layer_split.py"],
        capture_output=True, text=True, check=False,
    )
    if proc.returncode == 0:
        base_src = proc.stdout
    else:
        # Reconstruct exact baseline when running in an isolated copy without .git object store.
        base_src = new_src.replace(
            "import torch\nimport torch.distributed as dist\nimport triton\nimport triton.language as tl\n",
            "import torch\nimport torch.distributed as dist\n",
            1,
        )
        bcast_start = base_src.index("def _broadcast_pages(")
        base_src = base_src[:bcast_start] + (
            "def _broadcast_pages(local_cache, pcp, owner_rank, device_ids, num_blocks,\n"
            "                     byte_offset, byte_stride, page_bytes, wire_offset, capacity):\n"
            "    \"\"\"Send exact physical pages without touching local holes or the null page.\"\"\"\n"
            "    pages = device_ids.numel()\n"
            "    if not pages:\n"
            "        return\n"
            "    storage = local_cache.untyped_storage()\n"
            "    raw_pages = torch.empty(0, dtype=torch.uint8, device=local_cache.device)\n"
            "    raw_pages.set_(storage, byte_offset, (num_blocks, page_bytes), (byte_stride, 1))\n"
            "    # Very small pools may have less than one page of wire capacity.\n"
            "    # Split the byte columns too, so a one-block cache remains valid.\n"
            "    for column in range(0, page_bytes, capacity):\n"
            "        width = min(page_bytes - column, capacity)\n"
            "        rows_per_chunk = max(1, capacity // width)\n"
            "        for start in range(0, pages, rows_per_chunk):\n"
            "            rows = min(rows_per_chunk, pages - start)\n"
            "            wire = torch.empty(0, dtype=torch.uint8, device=local_cache.device)\n"
            "            wire.set_(storage, wire_offset, (rows, width), (width, 1))\n"
            "            region = raw_pages[:, column:column + width]\n"
            "            selected_ids = device_ids[start:start + rows]\n"
            "            if pcp.rank_in_group == owner_rank:\n"
            "                torch.index_select(region, 0, selected_ids, out=wire)\n"
            "            pcp.broadcast(wire.view(-1), src=owner_rank)\n"
            "            if pcp.rank_in_group != owner_rank:\n"
            "                region.index_copy_(0, selected_ids, wire)"
        )

    # 1. analyze() check
    changed = S.changed_targets(base_src, new_src)
    assert changed == [["_broadcast_pages", 547]]
    a = S.analyze(
        base_src,
        new_src,
        targets=changed,
        filename=str(MODULE_PATH),
        key_module="hcu_vllm_das.dsa_cache_layer_split",
        live={("_broadcast_pages", 547): True},
    )
    assert a["outside_changes"] is False
    assert a["new_error"] is None
    assert a["new_fields"] == []
    assert a["removed"] == []
    assert a["resolved"] == [["_broadcast_pages", 547]]
    assert [(x["q"], x["line"]) for x in a["added"]] == [("_copy_pages_u64_kernel", 631)]

    # 2. stage_and_apply + witness + undo_to on isolated module copy
    pkg_dir = tmp_path / "hcu_vllm_das"
    pkg_dir.mkdir()
    src_dir = MODULE_PATH.parent
    for py in src_dir.glob("*.py"):
        (pkg_dir / py.name).write_text(py.read_text(encoding="utf-8"), encoding="utf-8")
    (pkg_dir / "dsa_cache_layer_split.py").write_text(base_src, encoding="utf-8")

    mod_name = "_test_tra176b_swap_pkg.dsa_cache_layer_split"
    pkg_mod = types.ModuleType("_test_tra176b_swap_pkg")
    pkg_mod.__path__ = [str(pkg_dir)]
    sys.modules["_test_tra176b_swap_pkg"] = pkg_mod
    import importlib.util
    spec = importlib.util.spec_from_file_location(mod_name, pkg_dir / "dsa_cache_layer_split.py")
    live_mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = live_mod
    spec.loader.exec_module(live_mod)

    j = J.Journal("tra176b")
    w = W.Witness()
    mark = j.mark()
    res = S.stage_and_apply(
        mod_name,
        new_src,
        j,
        w,
        targets=[["_broadcast_pages", 547]],
        base_hash=hashlib.sha256(base_src.encode()).hexdigest()[:16],
    )
    assert res["ok"] is True, res
    assert res["findings"] == [] or all(f.get("advisory") for f in res["findings"])

    kf = live_mod._copy_pages_u64_kernel
    orig_active, orig_compile = _install_cpu_triton_harness(kf)
    try:
        # Simulate 8 ranks across 2 layers (rank 0 owns layer A, rank 4 owns layer B).
        per_rank_counts = {}
        for rank in range(8):
            for k in w.counts:
                w.counts[k] = 0
            pages = torch.zeros((4, 64), dtype=torch.uint8)
            wire = torch.zeros(1024, dtype=torch.uint8)
            pages.set_(wire.untyped_storage(), 0, (4, 64), (64, 1))
            ids = _FakeCudaTensorProxy(torch.tensor([1, 2], dtype=torch.int64))
            p_proxy = _FakeCudaTensorProxy(pages)
            pcp = types.SimpleNamespace(rank_in_group=rank, broadcast=lambda _w, src: None)
            with patch.object(live_mod, "torch", _FakeCudaModule(torch)):
                live_mod._broadcast_pages(p_proxy, pcp, 0, ids, 4, 0, 64, 64, 512, 512)
                live_mod._broadcast_pages(p_proxy, pcp, 4, ids, 4, 0, 64, 64, 512, 512)
            per_rank_counts[f"rank{rank}"] = dict(w.counts)
        for rank_name, counts in per_rank_counts.items():
            assert len(counts) == 3, (rank_name, counts)
            assert all(v > 0 for v in counts.values()), (rank_name, counts)
        uneven = C.witness_uneven("worker", per_rank_counts)
        assert uneven == [], uneven
    finally:
        _restore_cpu_triton_harness(kf, orig_active, orig_compile)

    j.undo_to(mark)
    assert not hasattr(live_mod, "_copy_pages_u64_kernel")
    assert not hasattr(live_mod, "triton")
    assert not hasattr(live_mod, "tl")
    sys.modules.pop(mod_name, None)
    sys.modules.pop("_test_tra176b_swap_pkg", None)
