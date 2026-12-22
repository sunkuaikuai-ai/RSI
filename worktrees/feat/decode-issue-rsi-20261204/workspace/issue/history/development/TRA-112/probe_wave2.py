#!/usr/bin/env python3
"""Run against an isolated in-place FlashMLA build on the Wave 2 device."""

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import re
import sys


SWITCH = "FLASH_MLA_MODEL1_WAVE_COMBINE"
NO_SPLIT = "FLASH_MLA_SPARSE_DECODE_DISABLE_SPLITKV"


@dataclass(frozen=True)
class Case:
    name: str
    rows: int
    extra_k: int
    heads: int = 64
    sq: int = 1
    no_split: bool = False


CASES = (
    Case("k512_rows24", 24, 512),
    Case("k512_rows30", 30, 512),
    Case("k2048_rows1", 1, 2048),
    Case("k2048_rows36", 36, 2048),
    Case("swa_only", 30, 0),
    Case("h128_fallback", 24, 512, heads=128),
    Case("sq2_fallback", 24, 512, sq=2),
    Case("no_split_fallback", 24, 512, no_split=True),
)


def activate(enabled, case):
    os.environ[SWITCH] = str(int(enabled))
    os.environ[NO_SPLIT] = str(int(case.no_split))


def build_case(torch, quant, case, device="cuda"):
    layout = quant.FP8KVCacheLayout.MODEL1_FP8Sparse

    def pack(page, count, shift, dense_pitch=False):
        tiles = torch.randn(count // page, page, 1, 512, device=device).mul_(0.25).add_(shift)
        packed = quant.quantize_k_cache(tiles.bfloat16(), layout).view(torch.uint8)
        return packed.contiguous() if dense_pitch else packed

    def selectors(width, capacity):
        grid = torch.arange(case.rows * case.sq * width, device=device, dtype=torch.int32)
        return ((17 * grid + 11) % capacity).view(case.rows, case.sq, width)

    q = torch.randn(case.rows, case.sq, case.heads, 512, device=device, dtype=torch.bfloat16)
    sink = torch.linspace(-3, 12, case.heads, device=device)
    sink[:2] = torch.tensor([float("-inf"), float("inf")], device=device)
    rows = torch.arange(case.rows, device=device, dtype=torch.int32)
    main_ids = selectors(128, 256)
    main = torch.empty_like(rows)
    extra_ids = selectors(case.extra_k, 4096) if case.extra_k else None
    extra = torch.empty_like(rows) if case.extra_k else None
    swa_page, extra_page = (64, 32) if case.extra_k == 2048 else (32, 64)
    args = dict(q=q, k_cache=pack(swa_page, 256, -0.125, dense_pitch=True), block_table=None,
                cache_seqlens=None, head_dim_v=512, softmax_scale=512 ** -0.5,
                is_fp8_kvcache=True, indices=main_ids, topk_length=main,
                attn_sink=sink, extra_k_cache=pack(extra_page, 4096, 0.125) if case.extra_k else None,
                extra_indices_in_kvcache=extra_ids, extra_topk_length=extra)

    def fill(phase):
        main.copy_(torch.full_like(main, 128) if phase == 0 else (rows * 65) % 129)
        if extra is not None:
            extra.copy_(torch.full_like(extra, case.extra_k) if phase == 0
                        else (case.extra_k - rows * 127 - 1) % (case.extra_k + 1))
            if phase == 1 and case.rows > 1:
                extra[0] = 0
        if phase == 1:
            # Exercise an invalid slot in a live row without changing its declared length.
            main_ids[-1, :, -1] = -1
            if extra_ids is not None:
                extra_ids[-1, :, 0] = -1

    return args, fill


def assert_same(torch, actual, expected, label):
    for name, got, ref in zip(("BF16 output", "FP32 LSE", "split prefix"), actual, expected):
        if not torch.equal(got.contiguous().view(torch.uint8), ref.contiguous().view(torch.uint8)):
            raise AssertionError(f"{label}: {name} differs bitwise")


def capture(torch, run):
    warmup = torch.cuda.Stream()
    warmup.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup):
        run()
    torch.cuda.current_stream().wait_stream(warmup)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = run()
    return graph, outputs


def verify_launch(torch, replay, path, expected_combine, expected_plan):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA]) as prof:
        replay()
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(path))
    events = json.loads(path.read_text())["traceEvents"]
    names = [e["name"] for e in events if e.get("cat") == "kernel"]
    producers = [n for n in names if "flash_fwd_splitkv_mla_fp8_sparse_kernel" in n]
    combines = [n for n in names if "flash_fwd_mla_combine_kernel" in n]
    plans = [n for n in names if any(k in n for k in (
        "_fresh_native_plan", "balanced_native_plan", "get_mla_metadata"))]
    assert len(producers) == 1 and len(plans) == 1, (path, producers, plans)
    assert expected_plan in plans[0], (path, plans)
    if expected_combine == "none":
        assert not combines, (path, combines)
    else:
        assert len(combines) == 1, (path, combines)
        wave = re.search(r",\s*(?:false|0)\s*,\s*(?:true|1)\s*>\s*\(", combines[0])
        assert bool(wave) == (expected_combine == "wave"), (path, combines)


def run_case(torch, native, quant, case, adapter_plan, balanced_plan, use_wave, profile_dir):
    args, fill = build_case(torch, quant, case)
    fill(0)
    external_plan = adapter_plan is not None and not case.no_split and case.heads == 64 and case.sq == 1
    use_balanced = external_plan and balanced_plan is not None and case.extra_k in (512, 2048)
    plan_name = "get_mla_metadata"
    if external_plan:
        plan_name = "balanced_native_plan" if use_balanced else "_fresh_native_plan"

    def run():
        meta = native.get_mla_metadata()[0]
        if external_plan:
            main, extra = args["topk_length"], args["extra_topk_length"]
            plan = torch.empty((64, 8), device="cuda", dtype=torch.int32)
            splits = torch.empty(case.rows + 1, device="cuda", dtype=torch.int32)
            lanes = adapter_plan._plan_lanes(case.rows)
            if use_balanced:
                balanced_plan[(1,)](main, extra, plan, splits, case.rows, case.extra_k, *lanes, num_warps=1)
            else:
                adapter_plan._fresh_native_plan[(1,)](
                    main, extra, plan, splits, case.rows, extra is not None, *lanes, num_warps=1)
            meta.tile_scheduler_metadata, meta.num_splits = plan, splits
        out, lse = native.flash_mla_with_kvcache(tile_scheduler_metadata=meta, **args)
        return out, lse, meta.num_splits

    captured = []
    for enabled in (False, True):
        activate(enabled, case)
        graph, outputs = capture(torch, run)
        if profile_dir is not None:
            expected = "none" if case.no_split else "wave" if enabled and use_wave else "stock"
            verify_launch(torch, graph.replay, profile_dir / f"{case.name}-{int(enabled)}.json", expected, plan_name)
        captured.append((graph, outputs))

    observed_splits = []
    for phase in (0, 1):
        fill(phase)
        activate(False, case)
        expected = run()
        activate(True, case)
        assert_same(torch, run(), expected, f"{case.name}/phase={phase}/eager")
        for enabled, (graph, outputs) in enumerate(captured):
            graph.replay()
            assert_same(torch, outputs, expected, f"{case.name}/phase={phase}/replay-mode={enabled}")
        output, lse, prefix = expected
        main, extra = args["topk_length"], args["extra_topk_length"]
        empty = main == 0 if extra is None else (main + extra) == 0
        assert torch.isfinite(output).all() and torch.isfinite(lse[~empty]).all(), case.name
        assert torch.isposinf(lse[empty]).all() and (output[empty] == 0).all(), case.name
        assert (output[:, :, 1] == 0).all() and (output[~empty, :, 0] != 0).any(), case.name
        histogram = Counter((prefix[1:] - prefix[:-1]).tolist())
        observed_splits.append(dict(sorted(histogram.items())))
        if use_wave and case.name == "k2048_rows1" and phase == 0:
            assert histogram == {34: 1}, histogram
        if case.no_split:
            assert histogram == {1: case.rows}, histogram
    if use_wave and case.name.startswith("k512"):
        covered = set().union(*observed_splits)
        assert 1 in covered and max(covered) > 1, observed_splits
    print(f"PASS {case.name} split_counts={observed_splits} plan={plan_name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flashmla-root", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--arch", choices=("gfx938", "gfx936"), default="gfx938")
    parser.add_argument("--adapter-root", type=Path, help="Reuse the existing external native planner")
    parser.add_argument("--balanced-plan", type=Path, help="Use the archived TRA-110 balanced planner source")
    parser.add_argument("--profile-dir", type=Path, help="Export kernel traces and assert the launch path")
    cli = parser.parse_args()
    if cli.balanced_plan is not None and cli.adapter_root is None:
        parser.error("--balanced-plan requires --adapter-root")

    sys.dont_write_bytecode = True
    root = cli.flashmla_root.resolve()
    sys.path[:0] = [str(root), str(root / "tests")]
    import torch
    import quant
    from flash_mla import flash_mla_interface as native

    extension = Path(native.flash_mla_cuda.__file__).resolve()
    if extension.parent != root / "flash_mla" or quant.__file__ != str(root / "tests/quant.py"):
        raise RuntimeError(f"Expected an in-place build and tests in {root}, found {extension}, {quant.__file__}")
    torch.cuda.set_device(cli.device)
    props = torch.cuda.get_device_properties(cli.device)
    arch = props.gcnArchName.split(":")[0]
    if not torch.version.hip or arch != cli.arch or (arch == "gfx938" and props.multi_processor_count != 64):
        raise RuntimeError(f"Unexpected device for this probe {props}")
    print(f"extension={extension} sha256={sha256(extension.read_bytes()).hexdigest()} "
          f"torch={torch.__version__} hip={torch.version.hip} device={props}", flush=True)

    adapter_plan = None
    balanced_plan = None
    if cli.adapter_root is not None:
        if arch != "gfx938":
            parser.error("--adapter-root requires the gfx938 TRA-110 target")
        sys.path.insert(0, str(cli.adapter_root.resolve()))
        from hcu_adapter.kernels import mla_native_plan_triton as adapter_plan
        print(f"planner={adapter_plan.__file__}", flush=True)
    if cli.balanced_plan is not None:
        source = cli.balanced_plan.resolve()
        spec = spec_from_file_location(source.stem, source)
        module = module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        balanced_plan = module.balanced_native_plan
        print(f"balanced={source} sha256={sha256(source.read_bytes()).hexdigest()}", flush=True)
    if cli.profile_dir is not None:
        cli.profile_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(112)
    with torch.inference_mode():
        for case in CASES:
            use_wave = arch == "gfx938" and case.heads == 64 and case.sq == 1 and not case.no_split
            run_case(torch, native, quant, case, adapter_plan, balanced_plan, use_wave, cli.profile_dir)


if __name__ == "__main__":
    main()
