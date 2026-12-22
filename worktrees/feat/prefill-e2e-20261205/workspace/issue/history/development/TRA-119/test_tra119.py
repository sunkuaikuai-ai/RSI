#!/usr/bin/env python3
"""Run from the shared checkout with python3 test_tra119.py [--build-only]."""
import ast
import os
import json
import random
from pathlib import Path
import re
import shlex
import shutil
import statistics
import subprocess
import sys

OUT = Path(__file__).resolve().parent
LANE = OUT.parent / "_lanes_20261210" / "TRA-119"
BUILD = OUT / "build"
MODULE = "_fp4_prefill_topk"
CONTAINER = "vllm_033_1126_laibao"


def remote():
    smi = subprocess.check_output(
        ["ssh", "nmz30", "/opt/hyhal/bin/hy-smi --showpids"], text=True)
    if "PIDs for KFD processes:" not in smi or "End of SMI Log" not in smi:
        raise RuntimeError("Unrecognized hy-smi output: " + smi)
    for pid, record in re.findall(r"^PID:\s*(\d+)(.*?)(?=^PID:|\Z)", smi, re.M | re.S):
        match = re.search(r"^\s*HCU Index:[ \t]*(.*)$", record, re.M)
        if not match:
            raise RuntimeError("Missing HCU Index for PID " + pid)
        indices = ast.literal_eval(match[1].strip() or "[]")
        if 1 in map(int, indices):
            raise SystemExit(f"BLOCKED: nmz30 HCU Index 1 occupied by KFD PID {pid}")
    print("PREFLIGHT nmz30 HCU Index 1 clear", flush=True)
    (BUILD / "tmp").mkdir(exist_ok=True, parents=True)
    env = dict(HIP_VISIBLE_DEVICES="1", TORCH_EXTENSIONS_DIR=OUT / "torch_ext",
               PYTHONDONTWRITEBYTECODE="1", TRITON_CACHE_DIR=BUILD / "triton",
               PYTORCH_ROCM_ARCH="gfx938", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
               TMPDIR=BUILD / "tmp", MAX_JOBS="2")
    args = ["docker", "exec", "-w", str(BUILD)]
    for k, v in env.items():
        args.extend(["-e", f"{k}={v}"])
    # Preserve installed providers for baseline measurements. Overlay only the
    # new binary and the plugin checkout. Python will find the same module
    # layout here as in a wheel containing the new extension.
    args.extend([CONTAINER, "bash", "-c",
                 'export PYTHONPATH="$1:$2:$3:${PYTHONPATH:-}"; shift 3; exec "$@"',
                 "tra119", str(BUILD), str(LANE / "vllm-hcu/adapter_extension/src"),
                 str(OUT.parents[4] / "adapter-das"), "python3", "-u", str(OUT / "test_tra119.py"), "--worker", *sys.argv[1:]])
    subprocess.run(["ssh", "nmz30", shlex.join(args)], check=True)


def build():
    import torch
    from torch.utils.cpp_extension import load
    assert os.environ["HIP_VISIBLE_DEVICES"] == "1" and torch.cuda.device_count() == 1
    assert "gfx938" in torch.cuda.get_device_properties(0).gcnArchName
    root = LANE / "lightop/csrc"
    for name in ("fp4_indexer/prefill_topk.cu", "kernels/topk/adaptive_topk.h"):
        dest = BUILD / "csrc" / name
        dest.parent.mkdir(exist_ok=True, parents=True)
        if not dest.exists() or dest.read_bytes() != (root / name).read_bytes():
            shutil.copyfile(root / name, dest)
    # A private package overlay reuses the unmodified installed LightOp
    # modules (including op.so) without writing into site-packages.
    pkg = BUILD / "lightop"
    pkg.mkdir(exist_ok=True)
    import importlib.metadata
    installed = importlib.metadata.distribution("lightop").locate_file("lightop")
    if not (installed / "__init__.py").is_file():
        raise RuntimeError(f"Cannot find installed LightOp at {installed}")
    # Let the dynamic loader open op.so at its installed path, preserving
    # its wheel-relative RPATH to the bundled rocBLAS libraries.
    init = pkg / "__init__.py"
    if init.is_symlink():
        raise RuntimeError("Refusing to write through an existing package symlink")
    init.write_text(f"__path__.append({str(installed)!r})\n"
                    f"__file__ = {str(installed / '__init__.py')!r}\n"
                    "exec(compile(open(__file__, 'rb').read(), __file__, 'exec'))\n")
    ext = load(name=MODULE, sources=[str(BUILD / "csrc/fp4_indexer/prefill_topk.cu")],
               extra_cuda_cflags=["-O3"], build_directory=str(BUILD), verbose=True)
    so = pkg / (MODULE + ".so")
    if not so.exists():
        so.symlink_to(Path(ext.__file__))
    print("BUILT", ext.__file__, torch.cuda.get_device_properties(0), flush=True)


def check_routes(plugin):
    from unittest.mock import patch
    import torch
    x = torch.ones((2, 4096), device="cuda")
    lens = torch.tensor([4, 1000], dtype=torch.int32, device="cuda")
    out = torch.empty((2, 512), dtype=torch.int32, device="cuda")
    bank = torch.zeros((2, 8), dtype=torch.int32, device="cuda")
    calls = []

    def fallback(x, starts, lengths, output, b, size, write, *, bounded):
        assert torch.count_nonzero(starts) == 0
        calls.append((b is bank, write, bounded))

    def run(b=None, write=False):
        return plugin._select_prefill(x, lens, out, b, 8, write, b is not None,
                                      False, fallback)

    with patch.dict(os.environ, {"VLLM_HCU_FP4_PREFILL_TOPK": "0"}):
        run()
    with patch.object(plugin, "optional_adapter_module", return_value=None):
        plugin._native_prefill_topk.cache_clear()
        run()
    plugin._native_prefill_topk.cache_clear()
    run(bank, True)
    run()
    assert torch.equal(out[1].cpu(), torch.arange(512, dtype=torch.int32))
    run(bank)
    assert torch.equal(out[1, :8].cpu(), torch.arange(8, dtype=torch.int32))
    assert (out[1, 8:] == -1).all()
    assert calls == [(False, False, False), (False, False, False), (True, True, True)]
    print("PASS plugin default, masked reader, pending writer, disabled and missing symbol")


def full_reference(x, lengths, k, bank, out):
    import torch
    width = x.shape[1]
    cols = torch.arange(width, device=x.device)
    rejected = torch.zeros((), device=x.device, dtype=torch.int32)
    sampled_rows = 0
    for lo in range(0, len(x), 32):
        scores = x[lo:lo + 32]
        n = lengths[lo:lo + 32, None]
        valid = (cols < n) & (scores != -float("inf"))
        if bank is not None:
            b = bank[lo:lo + 32].long()
            slots = (width + 7) // 8
            flags = torch.zeros((len(b), slots + 2), device=x.device, dtype=torch.bool)
            flags.scatter_(1, (b + 1).clamp(0, slots + 1), True)
            valid &= flags[:, cols // 8 + 1] | ((cols == width - 1) & flags[:, -1:])
        clean = scores.masked_fill(~valid, -float("inf"))
        # Replay the native proposal outside the timed region to count rows
        # requiring an exact rescan. Benchmark lengths are uniform per call.
        length = int(n[0, 0])
        if length > 2 * k:
            sample_ids = torch.arange(1024, device=x.device) * length // 1024
            samples = clean[:, sample_ids]
            rank = min(1023, (k + k // 2) * 1024 // length)
            order = torch.argsort(samples, dim=1, descending=True, stable=True)
            boundary_id = sample_ids[order[:, rank:rank + 1]]
            pivot = clean.gather(1, boundary_id)
            accepted = (valid & ((clean > pivot) | ((clean == pivot) &
                        (cols <= boundary_id)) | (pivot == -float("inf")))).sum(1)
            rejected += ((accepted > 2 * k) |
                         ((pivot[:, 0] != -float("inf")) & (accepted < k))).sum()
            sampled_rows += len(scores)
        idx = torch.argsort(clean, dim=1, descending=True, stable=True)[:, :k]
        idx = idx.masked_fill(~valid.gather(1, idx), width)
        idx = torch.where(n <= k, idx.sort(dim=1).values, idx)
        expected = idx.masked_fill(idx == width, -1).int()
        torch.testing.assert_close(out[lo:lo + 32], expected, rtol=0, atol=0)
    return sampled_rows, int(rejected)


def measure(methods):
    import torch
    times = {key: [] for key in methods}
    peaks = {}
    for key, fn in methods.items():
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        fn()
        torch.cuda.synchronize()
        peaks[key] = torch.cuda.max_memory_allocated() - base
    order = list(methods)
    rng = random.Random(119)
    for _ in range(5):
        rng.shuffle(order)
        for key in order:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(8):
                methods[key]()
            end.record()
            end.synchronize()
            times[key].append(round(start.elapsed_time(end) / 8, 5))
    return {key: dict(rounds_ms=ts, median_ms=statistics.median(ts),
                      extra_bytes=peaks[key]) for key, ts in times.items()}


def bench():
    import torch
    import lightop._fp4_prefill_topk as native
    from lightop.fuse_topk_transform import topk_transform_ragged_v2
    from hcu_adapter.kernels.indexer_prefill_wide_topk_triton import select_wide_prefill_topk
    from hcu_vllm_das import fp4_indexer_lightop as plugin
    from hcu_vllm_das.v41_indexer import _select
    import importlib.metadata
    assert Path(native.__file__).resolve().parent == BUILD
    assert Path(plugin.__file__).resolve().is_relative_to(LANE)
    print("PROVIDERS", native.__file__, plugin.__file__, importlib.metadata.version("lightop"),
          select_wide_prefill_topk.__code__.co_filename, torch.__version__)
    check_routes(plugin)
    torch.manual_seed(119)
    cases = [(4096, w, k, False) for w in (4096, 32768, 65536) for k in (512, 1024, 2048)]
    cases += [(1024, 65536, 512, False), (4096, 65536, 512, True)]
    all_faster = True
    for rows, width, k, masked in cases:
        length = width // 2 if width == 4096 else width
        x = torch.randn((rows, width), device="cuda").clamp_min_(0)
        x[:, length:] = -float("inf")
        lens = torch.full((rows,), length, device="cuda", dtype=torch.int32)
        starts = torch.zeros_like(lens)
        out = torch.empty((rows, k), device="cuda", dtype=torch.int32)
        bank = (torch.randint(-1, width // 8 + 2, (rows, 2048),
                              device="cuda", dtype=torch.int32) if masked else None)

        def unexpected(*args, **kwargs):
            raise AssertionError("unexpected native fallback")

        def candidate():
            plugin._select_prefill(x, lens, out, bank, 8, False, masked, width > 32768,
                                   unexpected)

        candidate()
        sampled_rows, rejected = full_reference(x, lens, k, bank, out)
        print("FULL_PARITY", rows, width, length, k, masked, flush=True)
        baseline_logits = x.clone() if masked else x

        def bounded():
            _select(baseline_logits, starts, lens, out, bank, 8, False, bounded=True)

        def current():
            _select(x, starts, lens, out, None, 8, False)

        def wide():
            assert select_wide_prefill_topk(x, starts, lens, out)

        methods = {"native": candidate, "bounded": bounded}
        if not masked:
            methods.update(adaptive=lambda: topk_transform_ragged_v2(
                x, lens, out_offsets=starts, out_indices=out),
                torch=lambda: torch.topk(x, k, dim=-1), unbounded=current)
        wide_supported = not masked and width > 32768 and k == 512
        if wide_supported:
            methods["wide"] = wide
        baseline = "bounded" if masked else "wide" if wide_supported else "unbounded"
        result = measure(methods)
        assert result["native"]["extra_bytes"] == 0
        speedup = result[baseline]["median_ms"] / result["native"]["median_ms"]
        faster = [a < b for a, b in zip(result["native"]["rounds_ms"],
                                        result[baseline]["rounds_ms"])]
        all_faster &= all(faster)
        print("RESULT " + json.dumps(dict(rows=rows, width=width, length=length, k=k,
                                         speedup=speedup, winning_rounds=sum(faster),
                                         sampled_rows=sampled_rows, rejected_rows=rejected,
                                         masked=masked, baseline=baseline, methods=result)),
              flush=True)
        del x, lens, starts, out, bank, baseline_logits
    print("STATUS: READY_FOR_8GPU" if all_faster else "STATUS: DROP")
    print("TRA119_SUITE_COMPLETE", flush=True)


if __name__ == "__main__":
    if "--worker" not in sys.argv:
        remote()
    else:
        build()
        if "--build-only" not in sys.argv:
            import pytest
            import torch
            torch.set_num_threads(2)
            status = pytest.main(["-q", "-p", "no:cacheprovider", "--noconftest",
                                 str(LANE / "lightop/test/ci_tests/test_fp4_prefill_topk.py")])
            if status:
                raise SystemExit(status)
            if "--unit" not in sys.argv:
                bench()
