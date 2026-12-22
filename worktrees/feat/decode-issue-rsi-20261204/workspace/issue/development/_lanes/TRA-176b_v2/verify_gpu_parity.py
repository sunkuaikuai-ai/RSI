#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Real-GPU parity, kernel-audit, >2GiB safety, zero-VRAM, and speedup verification for TRA-176b.

Intended to run inside the 160 gfx938 container:
    python3 verify_gpu_parity.py --json-out tra176b_v2_gpu_report.json
"""
from __future__ import annotations

import argparse
import gc
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import types

import torch


LANE_DIR = Path(__file__).resolve().parent
LANE_MODULE_PATH = (
    LANE_DIR
    / "vllm-hcu"
    / "adapter_extension"
    / "src"
    / "hcu_vllm_das"
    / "dsa_cache_layer_split.py"
)

REAL_WIDTHS = (19008, 2304, 37440, 4608)


def _bind_submodule(full_name: str, mod: types.ModuleType) -> None:
    sys.modules[full_name] = mod
    if "." in full_name:
        parent_name, attr = full_name.rsplit(".", 1)
        parent = sys.modules.get(parent_name)
        if parent is not None:
            setattr(parent, attr, mod)


def _load_layer_split_module(use_installed: bool):
    name = "hcu_vllm_das.dsa_cache_layer_split"
    if use_installed:
        return importlib.import_module(name)
    if not LANE_MODULE_PATH.is_file():
        raise FileNotFoundError(f"Lane module missing: {LANE_MODULE_PATH}")
    importlib.import_module("hcu_vllm_das")
    spec = importlib.util.spec_from_file_location(name, LANE_MODULE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "hcu_vllm_das"
    _bind_submodule(name, mod)
    spec.loader.exec_module(mod)
    return mod


def _require_gfx938():
    if not torch.cuda.is_available() or torch.version.hip is None:
        raise RuntimeError("HIP/ROCm CUDA device is required for GPU verification")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    arch = getattr(props, "gcnArchName", "").split(":", 1)[0]
    if arch != "gfx938":
        raise RuntimeError(f"Expected gfx938 device, got {props.gcnArchName!r}")
    return props


def _profile_kernels(fn):
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities) as prof:
        fn()
        torch.cuda.synchronize()
    events = []
    for evt in prof.key_averages():
        dev_time = getattr(evt, "self_device_time_total", 0) or getattr(
            evt, "self_cuda_time_total", 0
        )
        if dev_time > 0 or getattr(evt, "device_type", None) == torch.profiler.DeviceType.CUDA:
            events.append((evt.key, int(evt.count), float(dev_time)))
    return events


def _bench_ms(fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return float(start.elapsed_time(end)) / iters


def _run_reference_broadcast(
    local_cache: torch.Tensor,
    pcp,
    owner_rank: int,
    device_ids: torch.Tensor,
    num_blocks: int,
    byte_offset: int,
    byte_stride: int,
    page_bytes: int,
    wire_offset: int,
    capacity: int,
) -> None:
    pages = device_ids.numel()
    if not pages:
        return
    if device_ids.dtype == torch.int32:
        device_ids = device_ids.to(torch.int64)
    storage = local_cache.untyped_storage()
    raw_pages = torch.empty(0, dtype=torch.uint8, device=local_cache.device)
    raw_pages.set_(storage, byte_offset, (num_blocks, page_bytes), (byte_stride, 1))
    for column in range(0, page_bytes, capacity):
        width = min(page_bytes - column, capacity)
        rows_per_chunk = max(1, capacity // width)
        for start in range(0, pages, rows_per_chunk):
            rows = min(rows_per_chunk, pages - start)
            wire = torch.empty(0, dtype=torch.uint8, device=local_cache.device)
            wire.set_(storage, wire_offset, (rows, width), (width, 1))
            region = raw_pages[:, column:column + width]
            selected_ids = device_ids[start:start + rows]
            if pcp.rank_in_group == owner_rank:
                torch.index_select(region, 0, selected_ids, out=wire)
            pcp.broadcast(wire.view(-1), src=owner_rank)
            if pcp.rank_in_group != owner_rank:
                region.index_copy_(0, selected_ids, wire)


def _check_parity_case(
    mod,
    *,
    name: str,
    width: int,
    byte_stride: int,
    byte_offset: int,
    num_blocks: int,
    capacity: int,
    ids: list[int],
    ids_dtype: torch.dtype,
    expect_triton: bool,
    noncontiguous: bool = False,
    mixed: bool = False,
) -> dict:
    wire_offset = ((byte_offset + num_blocks * byte_stride + 255) // 64) * 64
    total_bytes = wire_offset + capacity + 256
    gen = torch.Generator(device="cuda").manual_seed(1760 + width)

    owner_buf = torch.randint(0, 256, (total_bytes,), dtype=torch.uint8, device="cuda", generator=gen)
    original = owner_buf[:wire_offset].clone()
    peer_buf = torch.full((total_bytes,), 173, dtype=torch.uint8, device="cuda")
    ref_buf = peer_buf.clone()

    owner_view = torch.empty(0, dtype=torch.uint8, device="cuda")
    owner_view.set_(owner_buf.untyped_storage(), byte_offset, (num_blocks, width), (byte_stride, 1))
    peer_view = torch.empty(0, dtype=torch.uint8, device="cuda")
    peer_view.set_(peer_buf.untyped_storage(), byte_offset, (num_blocks, width), (byte_stride, 1))
    ref_view = torch.empty(0, dtype=torch.uint8, device="cuda")
    ref_view.set_(ref_buf.untyped_storage(), byte_offset, (num_blocks, width), (byte_stride, 1))

    ids_dev = torch.tensor(ids, dtype=ids_dtype, device="cuda")
    if noncontiguous:
        ids_dev = ids_dev.repeat_interleave(2)[::2]
        assert not ids_dev.is_contiguous()
    wire_queue: list[torch.Tensor] = []

    def owner_bcast(wire, src):
        wire_queue.append(wire.clone())

    def peer_bcast(wire, src):
        wire.copy_(wire_queue.pop(0))

    owner_pcp = types.SimpleNamespace(rank_in_group=0, broadcast=owner_bcast)
    peer_pcp = types.SimpleNamespace(rank_in_group=1, broadcast=peer_bcast)

    mod._broadcast_pages(
        owner_view, owner_pcp, 0, ids_dev, num_blocks, byte_offset, byte_stride, width, wire_offset, capacity
    )
    mod._broadcast_pages(
        peer_view, peer_pcp, 0, ids_dev, num_blocks, byte_offset, byte_stride, width, wire_offset, capacity
    )

    ref_wire_queue: list[torch.Tensor] = []

    def ref_owner_bcast(wire, src):
        ref_wire_queue.append(wire.clone())

    def ref_peer_bcast(wire, src):
        wire.copy_(ref_wire_queue.pop(0))

    _run_reference_broadcast(
        owner_view,
        types.SimpleNamespace(rank_in_group=0, broadcast=ref_owner_bcast),
        0,
        ids_dev,
        num_blocks,
        byte_offset,
        byte_stride,
        width,
        wire_offset,
        capacity,
    )
    _run_reference_broadcast(
        ref_view,
        types.SimpleNamespace(rank_in_group=1, broadcast=ref_peer_bcast),
        0,
        ids_dev,
        num_blocks,
        byte_offset,
        byte_stride,
        width,
        wire_offset,
        capacity,
    )

    parity_ok = (not wire_queue and not ref_wire_queue
                 and torch.equal(owner_buf[:wire_offset], original)
                 and torch.equal(peer_buf, ref_buf))
    selected_ok = all(bool(torch.equal(peer_view[b], owner_view[b])) for b in ids)

    noop_pcp_owner = types.SimpleNamespace(rank_in_group=0, broadcast=lambda _w, src: None)
    noop_pcp_peer = types.SimpleNamespace(rank_in_group=1, broadcast=lambda _w, src: None)
    evts_owner = _profile_kernels(
        lambda: mod._broadcast_pages(
            owner_view, noop_pcp_owner, 0, ids_dev, num_blocks,
            byte_offset, byte_stride, width, wire_offset, capacity
        )
    )
    evts_peer = _profile_kernels(
        lambda: mod._broadcast_pages(
            peer_view, noop_pcp_peer, 0, ids_dev, num_blocks,
            byte_offset, byte_stride, width, wire_offset, capacity
        )
    )
    owner_names = [k for k, _, _ in evts_owner]
    peer_names = [k for k, _, _ in evts_peer]
    triton_owner_hits = sum("_copy_pages_u64_kernel" in k for k in owner_names)
    triton_peer_hits = sum("_copy_pages_u64_kernel" in k for k in peer_names)
    index_copy_hits = sum("index_copy" in k for k in peer_names)
    index_select_hits = sum("indexSelect" in key or "index_select" in key for key in owner_names)
    if mixed:
        kernel_ok = min(triton_owner_hits, triton_peer_hits, index_copy_hits, index_select_hits) > 0
    elif expect_triton:
        kernel_ok = (
            triton_owner_hits >= 1
            and triton_peer_hits >= 1
            and index_copy_hits == 0
            and index_select_hits == 0
        )
    else:
        kernel_ok = (triton_owner_hits == triton_peer_hits == 0
                     and index_copy_hits > 0 and index_select_hits > 0)

    ok = parity_ok and selected_ok and kernel_ok
    del owner_buf, peer_buf, ref_buf, owner_view, peer_view, ref_view, ids_dev, wire_queue, ref_wire_queue
    return {
        "case": name,
        "width": width,
        "byte_stride": byte_stride,
        "byte_offset": byte_offset,
        "capacity": capacity,
        "ids_dtype": str(ids_dtype),
        "expect_triton": expect_triton,
        "noncontiguous": noncontiguous,
        "mixed": mixed,
        "parity_ok": parity_ok,
        "selected_ok": selected_ok,
        "triton_owner_hits": triton_owner_hits,
        "triton_peer_hits": triton_peer_hits,
        "index_copy_hits": index_copy_hits,
        "index_select_hits": index_select_hits,
        "owner_kernels": owner_names,
        "peer_kernels": peer_names,
        "ok": ok,
    }


def _check_over_2gib(mod, *, high_row: bool) -> dict:
    byte_offset = 4096 if high_row else 2 * 1024**3 + 128 * 1024**2
    selected = [1, 7, 15, 40000 if high_row else 29]
    num_blocks = selected[-1] + 3
    width = 19008
    byte_stride = 63360
    wire_offset = byte_offset + num_blocks * byte_stride + 4096
    capacity = 4 * 1024 * 1024
    total_bytes = wire_offset + capacity + 4096

    owner_buf = torch.zeros(total_bytes, dtype=torch.uint8, device="cuda")
    peer_buf = torch.zeros(total_bytes, dtype=torch.uint8, device="cuda")
    owner_view = torch.empty(0, dtype=torch.uint8, device="cuda")
    owner_view.set_(owner_buf.untyped_storage(), byte_offset, (num_blocks, width), (byte_stride, 1))
    peer_view = torch.empty(0, dtype=torch.uint8, device="cuda")
    peer_view.set_(peer_buf.untyped_storage(), byte_offset, (num_blocks, width), (byte_stride, 1))

    gen = torch.Generator(device="cuda").manual_seed(2048)
    owner_view.copy_(torch.randint(0, 256, (num_blocks, width), dtype=torch.uint8, device="cuda", generator=gen))
    peer_view.fill_(211)
    ids_dev = torch.tensor(selected, dtype=torch.int64, device="cuda")
    wire_queue: list[torch.Tensor] = []

    mod._broadcast_pages(
        owner_view,
        types.SimpleNamespace(rank_in_group=0, broadcast=lambda w, src: wire_queue.append(w.clone())),
        0, ids_dev, num_blocks, byte_offset, byte_stride, width, wire_offset, capacity,
    )
    mod._broadcast_pages(
        peer_view,
        types.SimpleNamespace(rank_in_group=1, broadcast=lambda w, src: w.copy_(wire_queue.pop(0))),
        0, ids_dev, num_blocks, byte_offset, byte_stride, width, wire_offset, capacity,
    )

    ok = not wire_queue and bool(torch.all(peer_buf[:4096] == 0))
    for block in selected:
        ok = ok and torch.equal(peer_view[block], owner_view[block])
        peer_view[block].fill_(211)
    ok = ok and bool(torch.all(peer_view == 211))

    del owner_buf, peer_buf, owner_view, peer_view, ids_dev, wire_queue
    torch.cuda.empty_cache()
    return {"case": "over_2gib_row_stride" if high_row else "over_2gib_pool_offset",
            "byte_offset": byte_offset, "row_offset": selected[-1] * byte_stride, "wire_offset": wire_offset, "ok": ok}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--use-installed", action="store_true")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--json-out", type=str, default="")
    args = parser.parse_args()

    props = _require_gfx938()
    mod = _load_layer_split_module(args.use_installed)
    print(f"[INFO] device={props.name} arch={props.gcnArchName} module={mod.__file__}")

    all_ok = True
    parity_rows = []

    with torch.no_grad():
        # Warm up Triton compilation outside steady-state VRAM baseline.
        w_buf = torch.zeros(8 * 19008, dtype=torch.uint8, device="cuda")
        w_view = torch.empty(0, dtype=torch.uint8, device="cuda")
        w_view.set_(w_buf.untyped_storage(), 0, (4, 19008), (19008, 1))
        w_ids = torch.tensor([1, 2], dtype=torch.int64, device="cuda")
        mod._broadcast_pages(
            w_view, types.SimpleNamespace(rank_in_group=0, broadcast=lambda _w, src: None),
            0, w_ids, 4, 0, 19008, 19008, 4 * 19008, 4 * 19008,
        )
        mod._broadcast_pages(
            w_view, types.SimpleNamespace(rank_in_group=1, broadcast=lambda _w, src: None),
            0, w_ids, 4, 0, 19008, 19008, 4 * 19008, 4 * 19008,
        )
        del w_buf, w_view, w_ids
        torch.cuda.synchronize()
        gc.collect()
        steady_mem_base = torch.cuda.memory_allocated()

        # 1. All 4 real widths + multi-column slice (column != 0) + int32 ids + odd fallback
        cases = [
            ("real_width_19008_i64", 19008, 114048, 4096, 64, 4 * 1024 * 1024, [1, 5, 17, 33, 62], torch.int64, True),
            ("real_width_2304_i64", 2304, 63360, 4096, 64, 4 * 1024 * 1024, [2, 8, 19, 44], torch.int64, True),
            ("real_width_37440_i64", 37440, 63360, 4096, 64, 4 * 1024 * 1024, [1, 3, 21, 55], torch.int64, True),
            ("real_width_4608_i64", 4608, 63360, 4096, 64, 4 * 1024 * 1024, [4, 11, 29, 60], torch.int64, True),
            ("real_width_19008_col_split", 19008, 19008, 4096, 16, 4608, [1, 4, 9, 14], torch.int64, True),
            ("real_width_4608_i32", 4608, 63360, 4096, 32, 4 * 1024 * 1024, [1, 7, 18, 30], torch.int32, True),
            ("odd_width_fallback", 19012, 19016, 4096, 16, 4 * 1024 * 1024, [1, 5, 11], torch.int64, False),
            ("odd_column_fallback", 52, 128, 4096, 16, 28, [1, 5, 11], torch.int64, False),
            ("odd_width_i32", 19012, 19016, 4096, 16, 65536, [1, 5, 11], torch.int32, False),
            ("strided_ids_i32", 4608, 63360, 4096, 16, 65536, [1, 5, 11], torch.int32, False),
            ("mixed_tail_i32", 4612, 63360, 4096, 16, 4608, [1, 5, 11], torch.int32, True),
        ]
        for cname, w, stride, off, nb, cap, ids, dt, exp_triton in cases:
            row = _check_parity_case(
                mod, name=cname, width=w, byte_stride=stride, byte_offset=off,
                num_blocks=nb, capacity=cap, ids=ids, ids_dtype=dt, expect_triton=exp_triton,
                noncontiguous=cname == "strided_ids_i32", mixed=cname == "mixed_tail_i32",
            )
            all_ok = all_ok and row["ok"]
            parity_rows.append(row)
            print(
                f"[PARITY] {cname:28s} parity={row['parity_ok']} sel={row['selected_ok']} "
                f"triton=({row['triton_owner_hits']},{row['triton_peer_hits']}) "
                f"ic={row['index_copy_hits']} is={row['index_select_hits']} -> {'PASS' if row['ok'] else 'FAIL'}"
            )

        # 2. >2GiB pool offset check
        over2g = [_check_over_2gib(mod, high_row=high_row) for high_row in (False, True)]
        for report in over2g:
            all_ok = all_ok and report["ok"]
            print(f"[>2GiB] {report}")

        # 3. Latency benchmark vs baseline across real widths (scatter + gather)
        bench_rows = []
        noop_owner = types.SimpleNamespace(rank_in_group=0, broadcast=lambda _w, src: None)
        noop_peer = types.SimpleNamespace(rank_in_group=1, broadcast=lambda _w, src: None)
        for width, stride, pages_cnt in [(19008, 114048, 128), (2304, 63360, 128), (37440, 63360, 128), (4608, 63360, 128)]:
            nb = 256
            wire_off = nb * stride + 4096
            cap = pages_cnt * width + 4096
            buf = torch.zeros(wire_off + cap, dtype=torch.uint8, device="cuda")
            view = torch.empty(0, dtype=torch.uint8, device="cuda")
            view.set_(buf.untyped_storage(), 0, (nb, width), (stride, 1))
            ids_dev = torch.arange(1, pages_cnt + 1, dtype=torch.int64, device="cuda")

            base_scatter_ms = _bench_ms(
                lambda: _run_reference_broadcast(view, noop_peer, 0, ids_dev, nb, 0, stride, width, wire_off, cap),
                args.warmup, args.iters,
            )
            triton_scatter_ms = _bench_ms(
                lambda: mod._broadcast_pages(view, noop_peer, 0, ids_dev, nb, 0, stride, width, wire_off, cap),
                args.warmup, args.iters,
            )
            base_gather_ms = _bench_ms(
                lambda: _run_reference_broadcast(view, noop_owner, 0, ids_dev, nb, 0, stride, width, wire_off, cap),
                args.warmup, args.iters,
            )
            triton_gather_ms = _bench_ms(
                lambda: mod._broadcast_pages(view, noop_owner, 0, ids_dev, nb, 0, stride, width, wire_off, cap),
                args.warmup, args.iters,
            )
            brow = {
                "width": width,
                "pages": pages_cnt,
                "base_scatter_ms": base_scatter_ms,
                "triton_scatter_ms": triton_scatter_ms,
                "scatter_speedup": base_scatter_ms / triton_scatter_ms if triton_scatter_ms > 0 else 0.0,
                "base_gather_ms": base_gather_ms,
                "triton_gather_ms": triton_gather_ms,
                "gather_speedup": base_gather_ms / triton_gather_ms if triton_gather_ms > 0 else 0.0,
            }
            bench_rows.append(brow)
            print(
                f"[BENCH]  width={width:5d} pages={pages_cnt} | "
                f"scatter {base_scatter_ms:.4f}ms -> {triton_scatter_ms:.4f}ms ({brow['scatter_speedup']:.2f}x) | "
                f"gather {base_gather_ms:.4f}ms -> {triton_gather_ms:.4f}ms ({brow['gather_speedup']:.2f}x)"
            )
            del buf, view, ids_dev

    gc.collect()
    torch.cuda.synchronize()
    persistent_delta_bytes = int(torch.cuda.memory_allocated() - steady_mem_base)
    vram_ok = persistent_delta_bytes == 0
    all_ok = all_ok and vram_ok
    print(f"[VRAM]   persistent_delta_bytes={persistent_delta_bytes} -> {'PASS' if vram_ok else 'FAIL'}")

    summary = {
        "ticket": "TRA-176b_v2",
        "device": props.name,
        "arch": props.gcnArchName,
        "module": mod.__file__,
        "persistent_delta_bytes": persistent_delta_bytes,
        "all_ok": all_ok,
        "parity_cases": parity_rows,
        "over_2gib": over2g,
        "benchmark": bench_rows,
    }
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[REPORT] wrote {out_path}")

    print(f"[TRA-176b] OVERALL={'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
