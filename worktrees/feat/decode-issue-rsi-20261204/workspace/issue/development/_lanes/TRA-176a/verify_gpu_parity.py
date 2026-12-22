#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Real-GPU parity, profiler kernel-reduction, and 0-VRAM check for TRA-176a.

Reproduces Step-7 multi-chunk/multi-layer compressed KV gather scales:
  - Scenario A (layers 2..7, compress_ratio=2, 6 seqs, max_gather_len=165000, ~1.06 GiB > 768 MiB)
  - Scenario B (layers 20..39, compress_ratio=1, 5 seqs, max_gather_len=330000, ~1.77 GiB > 768 MiB)
  - Bit-exact parity (torch.equal) vs baseline 768 MiB budget
  - Profiler audit of _dequantize_and_gather_k_one_pass_kernel call counts (6->1, 20->1)
  - Multi-source switch + scope exit persistent_delta_bytes == 0
  - Optional HCU_DSV41_PREFILL_KV_BUDGET_MB=0 kill-switch & cached _native_reader() code swap check

Intended to run inside the 160 gfx938 container:
    python3 /nfs/laibao/decode-agentx-rsi-20261213/workspace/issue/development/_lanes/TRA-176a/verify_gpu_parity.py \
        --json-out /tmp/tra176a_gpu_report.json
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import torch
from torch.profiler import ProfilerActivity, profile


LANE_DIR = Path(__file__).resolve().parent
LANE_ADAPTER_SRC = LANE_DIR / "vllm-hcu" / "adapter_extension" / "src"
LANE_WORKSPACE_PATH = LANE_ADAPTER_SRC / "hcu_vllm_das" / "dsv41" / "prefill_workspace.py"
KERNEL_NAME = "_dequantize_and_gather_k_one_pass_kernel"
V4_BYTES_PER_TOKEN = 584


@contextmanager
def _env_override(name: str, value: str | None):
    prev = os.environ.get(name)
    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = value
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = prev


def _load_lane_workspace():
    src_str = str(LANE_ADAPTER_SRC)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)
    from hcu_vllm_das.dsa_prefill_pages import PrefillPages, prefill_pages_scope
    from hcu_vllm_das.dsv41 import prefill_workspace as workspace
    from vllm.models.deepseek_v41.amd import rocm

    loaded_path = Path(workspace.__file__).resolve()
    assert loaded_path == LANE_WORKSPACE_PATH.resolve(), (
        f"Expected {LANE_WORKSPACE_PATH}, got {loaded_path}"
    )
    return workspace, rocm, PrefillPages, prefill_pages_scope


def _make_v4_cache(num_blocks: int, block_size: int, seed: int, device: torch.device) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    # Use safe non-NaN FP8 E4M3 data [0..111] in data bytes and moderate UE8M0 scales [120..132].
    cache = torch.empty((num_blocks, block_size, V4_BYTES_PER_TOKEN), dtype=torch.uint8)
    cache[..., :448].copy_(torch.randint(0, 112, (num_blocks, block_size, 448), generator=gen, dtype=torch.uint8))
    # BF16 RoPE bytes
    rope = (torch.randn((num_blocks, block_size, 64), generator=gen, dtype=torch.bfloat16) * 0.25)
    cache[..., 448:576].copy_(rope.view(torch.uint8))
    # 7 UE8M0 scales + 1 pad byte
    cache[..., 576:583].copy_(torch.randint(120, 132, (num_blocks, block_size, 7), generator=gen, dtype=torch.uint8))
    cache[..., 583].zero_()
    return cache.to(device)


def _profile_kernel_counts(fn) -> tuple[dict[str, int], list[tuple[str, int]]]:
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
        fn()
        torch.cuda.synchronize()
    total = 0
    per_event: list[tuple[str, int]] = []
    for evt in prof.key_averages():
        if KERNEL_NAME in evt.key:
            total += int(evt.count)
            per_event.append((evt.key, int(evt.count)))
    return {KERNEL_NAME: total}, per_event


def _run_scenario(
    workspace,
    rocm,
    PrefillPages,
    prefill_pages_scope,
    *,
    name: str,
    prefix: str,
    num_layers: int,
    num_seqs: int,
    seq_len: int,
    compress_ratio: int,
    swa_window: int,
    block_size: int,
    budget_mb_override: str | None,
    device: torch.device,
) -> dict:
    gather_len = (seq_len + compress_ratio - 1) // compress_ratio
    chunk_N = gather_len
    chunk_M = chunk_N + swa_window
    num_blocks = 256
    comp_block_size = block_size // compress_ratio
    comp_cache = _make_v4_cache(num_blocks, comp_block_size, 42 + compress_ratio, device)
    swa_cache = _make_v4_cache(num_blocks, block_size, 99 + compress_ratio, device)

    blocks_needed = (gather_len + comp_block_size - 1) // comp_block_size
    bt = torch.arange(num_seqs * blocks_needed, device=device, dtype=torch.int32).view(num_seqs, blocks_needed) % num_blocks
    swa_blocks_needed = (seq_len + block_size - 1) // block_size
    swa_bt = (torch.arange(num_seqs * swa_blocks_needed, device=device, dtype=torch.int32).view(num_seqs, swa_blocks_needed) * 3) % num_blocks

    seq_lens_cpu = torch.full((num_seqs,), seq_len, dtype=torch.int32)
    seq_lens_gpu = seq_lens_cpu.to(device)
    comp_seq_lens_gpu = torch.full((num_seqs,), gather_len, device=device, dtype=torch.int32)
    gather_lens_gpu = torch.full((num_seqs,), swa_window, device=device, dtype=torch.int32)
    q_starts_cpu = torch.arange(num_seqs + 1, dtype=torch.int32) * 8
    q = torch.ones((num_seqs * 8, 1, 576), device=device, dtype=torch.bfloat16)
    output = torch.zeros_like(q)

    captured = {"comp_ref": None, "swa_ref": None, "equal_comp": True, "equal_swa": True, "used": 0}
    kv_workspace = torch.zeros((num_seqs, chunk_M, 576), device=device, dtype=torch.bfloat16)

    def _capture_attn(*, q, kv, **kwargs):
        view = kv.view(num_seqs, chunk_M, 576)
        comp_slice = view[:, :chunk_N, :512]
        swa_slice = view[:, chunk_N : chunk_N + swa_window, :512]
        if captured["comp_ref"] is None:
            captured["comp_ref"] = comp_slice.clone()
            captured["swa_ref"] = swa_slice.clone()
        else:
            captured["equal_comp"] = captured["equal_comp"] and bool(torch.equal(comp_slice, captured["comp_ref"]))
            captured["equal_swa"] = captured["equal_swa"] and bool(torch.equal(swa_slice, captured["swa_ref"]))

    def _synthetic_forward(self, q, positions, compressed, swa, output, metadata, swa_metadata,
                           mxfp8_out=None):
        chunks = swa_metadata.get_prefill_chunk_plan(seq_lens=swa_metadata.prefill_seq_lens_cpu)
        for chunk_start, chunk_end, _, _ in chunks:
            kv = kv_workspace[chunk_start:chunk_end]
            kv.zero_()
            dequantize_and_gather_k_cache(
                kv,
                compressed,
                seq_lens=comp_seq_lens_gpu[chunk_start:chunk_end],
                gather_lens=None,
                block_table=bt[chunk_start:chunk_end],
                block_size=comp_block_size,
                offset=0,
                use_fnuz=False,
                max_gather_len=gather_len,
            )
            dequantize_and_gather_k_cache(
                kv,
                swa,
                seq_lens=seq_lens_gpu[chunk_start:chunk_end],
                gather_lens=gather_lens_gpu[chunk_start:chunk_end],
                block_table=swa_bt[chunk_start:chunk_end],
                block_size=block_size,
                offset=chunk_N,
                use_fnuz=False,
            )
            rocm_sparse_attn_prefill(q=q, kv=kv.view(-1, 1, 576), output=output)

    # Bind real rocm functions in globals for _native_reader() specialization.
    orig_forward = rocm.DeepseekV41ROCMAiterMLAAttention._forward_prefill
    orig_attn = rocm.rocm_sparse_attn_prefill
    orig_get_ctx = workspace.get_forward_context
    globals()["get_prefill_chunk_plan"] = lambda **kw: None
    globals()["dequantize_and_gather_k_cache"] = rocm.dequantize_and_gather_k_cache
    globals()["rocm_sparse_attn_prefill"] = rocm.rocm_sparse_attn_prefill
    rocm.DeepseekV41ROCMAiterMLAAttention._forward_prefill = _synthetic_forward
    rocm.rocm_sparse_attn_prefill = _capture_attn
    workspace.get_forward_context = lambda: NS(attn_metadata="verify-ctx")
    workspace._native_reader.cache_clear()

    swa_meta = NS(
        num_prefill_tokens=num_seqs * 8,
        num_decodes=0,
        prefill_seq_lens=seq_lens_gpu,
        prefill_seq_lens_cpu=seq_lens_cpu,
        query_start_loc_cpu=q_starts_cpu,
        get_prefill_chunk_plan=lambda **kw: [(0, num_seqs, chunk_N, chunk_M)],
    )

    def _exec_layers():
        pages = PrefillPages({}, {prefix: (0, False)}, has_cached_prefix=True)
        pages.finish_transfer(prefix)
        with prefill_pages_scope(pages):
            for idx in range(num_layers):
                layer = NS(
                    compressed_cache_prefix=prefix,
                    _use_aiter_sparse_mla=False,
                    is_kv_source=(idx == 0),
                    compress_ratio=compress_ratio,
                )
                ok = workspace.try_prepared_prefill(
                    layer, q, None, comp_cache, swa_cache, output, {"step": name}, swa_meta, None
                )
                assert ok
            captured["used"] = int(pages.prepared_kv_source.used if pages.prepared_kv_source else 0)

    try:
        with _env_override("HCU_DSV41_PREFILL_KV_BUDGET_MB", budget_mb_override):
            counts, events = _profile_kernel_counts(_exec_layers)
    finally:
        workspace._native_reader.cache_clear()
        rocm.DeepseekV41ROCMAiterMLAAttention._forward_prefill = orig_forward
        rocm.rocm_sparse_attn_prefill = orig_attn
        workspace.get_forward_context = orig_get_ctx

    out_bytes = int(kv_workspace.numel() * kv_workspace.element_size())
    comp_ref = captured["comp_ref"].cpu()
    swa_ref = captured["swa_ref"].cpu()
    del comp_cache, swa_cache, kv_workspace, captured["comp_ref"], captured["swa_ref"]
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "scenario": name,
        "compress_ratio": compress_ratio,
        "num_layers": num_layers,
        "num_seqs": num_seqs,
        "gather_len": gather_len,
        "out_shape": [num_seqs, chunk_M, 576],
        "out_bytes": out_bytes,
        "out_mib": round(out_bytes / 1024**2, 2),
        "budget_env": budget_mb_override,
        "source_used_bytes": captured["used"],
        "kernel_calls": counts[KERNEL_NAME],
        "expected_min_calls": num_layers + 1 if budget_mb_override != "768" and budget_mb_override != "0" else 2 * num_layers,
        "internal_layer_equal_comp": captured["equal_comp"],
        "internal_layer_equal_swa": captured["equal_swa"],
        "events": events,
        "comp_ref": comp_ref,
        "swa_ref": swa_ref,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="TRA-176a real GPU parity and profiler check")
    parser.add_argument("--json-out", default="/tmp/tra176a_gpu_report.json")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA/ROCm GPU required"
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    workspace, rocm, PrefillPages, prefill_pages_scope = _load_lane_workspace()
    new_sha = hashlib.sha256(LANE_WORKSPACE_PATH.read_bytes()).hexdigest()

    # Warm CUDA context before steady_mem_base baseline.
    _ = torch.empty(1, device=device)
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    steady_mem_base = int(torch.cuda.memory_allocated(device))

    results = []
    all_ok = True
    scenarios = [
        ("step7_ratio2_6L", "L2", 6, 6, 329_788, 2),
        ("step7_ratio1_20L", "L20", 20, 5, 329_788, 1),
    ]
    for name, prefix, layers, seqs, slen, ratio in scenarios:
        base = _run_scenario(
            workspace, rocm, PrefillPages, prefill_pages_scope,
            name=f"{name}_base768", prefix=prefix, num_layers=layers, num_seqs=seqs,
            seq_len=slen, compress_ratio=ratio, swa_window=128, block_size=64,
            budget_mb_override="768", device=device,
        )
        cand = _run_scenario(
            workspace, rocm, PrefillPages, prefill_pages_scope,
            name=f"{name}_cand", prefix=prefix, num_layers=layers, num_seqs=seqs,
            seq_len=slen, compress_ratio=ratio, swa_window=128, block_size=64,
            budget_mb_override=None, device=device,
        )
        parity_comp = bool(torch.equal(cand["comp_ref"], base["comp_ref"]))
        parity_swa = bool(torch.equal(cand["swa_ref"], base["swa_ref"]))
        # Baseline does num_layers compressed + num_layers SWA = 2*num_layers kernel calls.
        # Candidate does 1 compressed + num_layers SWA = num_layers + 1 kernel calls.
        calls_reduced = (base["kernel_calls"] == 2 * layers and cand["kernel_calls"] == layers + 1)
        ok = (
            parity_comp
            and parity_swa
            and cand["internal_layer_equal_comp"]
            and cand["internal_layer_equal_swa"]
            and calls_reduced
            and base["source_used_bytes"] == 0
            and cand["source_used_bytes"] == cand["out_bytes"]
        )
        all_ok = all_ok and ok
        for d in (base, cand):
            d.pop("comp_ref", None)
            d.pop("swa_ref", None)
        row = {
            "name": name,
            "base": base,
            "cand": cand,
            "bit_exact_comp": parity_comp,
            "bit_exact_swa": parity_swa,
            "calls_reduced": calls_reduced,
            "ok": ok,
        }
        results.append(row)
        print(
            f"[GPU] {name}: base_calls={base['kernel_calls']} -> cand_calls={cand['kernel_calls']} "
            f"(out={cand['out_mib']} MiB) bit_exact={parity_comp and parity_swa} -> {'PASS' if ok else 'FAIL'}"
        )

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    persistent_delta_bytes = int(torch.cuda.memory_allocated(device) - steady_mem_base)
    vram_ok = persistent_delta_bytes == 0
    all_ok = all_ok and vram_ok
    print(f"[VRAM] persistent_delta_bytes={persistent_delta_bytes} -> {'PASS' if vram_ok else 'FAIL'}")

    report = {
        "ticket": "TRA-176a",
        "device": props.name,
        "arch": getattr(props, "gcnArchName", ""),
        "workspace_file": str(LANE_WORKSPACE_PATH),
        "workspace_sha256": new_sha,
        "persistent_delta_bytes": persistent_delta_bytes,
        "vram_ok": vram_ok,
        "all_ok": all_ok,
        "scenarios": results,
    }
    out_path = Path(args.json_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[REPORT] wrote {out_path}")
    print(f"[TRA-176a] OVERALL={'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
