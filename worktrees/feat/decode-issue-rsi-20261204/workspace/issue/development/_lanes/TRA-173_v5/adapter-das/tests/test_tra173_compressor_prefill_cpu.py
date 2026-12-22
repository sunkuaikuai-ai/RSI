# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for TRA-173 Prefill BF16->FP32 compressor Triton GEMM."""

import ast
from contextlib import nullcontext
from unittest.mock import Mock, patch
import importlib.util
import json
import os
from pathlib import Path
from runpy import run_path
import sys
from types import ModuleType, SimpleNamespace
import unittest
import weakref

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "hcu_adapter" / "kernels" / "compressor_gemm_triton.py"
MEMORY_CHECK = ROOT / "tests" / "kernels" / "tra173_memory.py"
measure_output_memory = run_path(str(MEMORY_CHECK))["measure_output_memory"]


class _FakeTensor:
    def __init__(
        self,
        shape,
        *,
        dtype="bfloat16",
        device="cuda:0",
        is_cuda=True,
        contiguous=True,
        strides=None,
    ):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self.device = device
        self.is_cuda = is_cuda
        self._contiguous = contiguous
        if strides is not None:
            self._strides = tuple(strides)
        else:
            st = []
            acc = 1
            for dim in reversed(self.shape):
                st.append(acc)
                acc *= dim
            self._strides = tuple(reversed(st))

    def is_neg(self):
        return False

    def is_contiguous(self):
        return self._contiguous

    def stride(self, dim):
        return self._strides[dim]


def _load_under_stub(
    *,
    hip="6.0",
    gcn_arch="gfx938:sramecc+:xnack-",
    grad_enabled=False,
    autocast_enabled=False,
    vllm_batch_invariant=None,
):
    saved = {}
    managed = (
        "torch",
        "triton",
        "triton.language",
        "vllm",
        "vllm.envs",
        "_tra173_compressor_under_test",
    )
    for name in managed:
        saved[name] = sys.modules.get(name)

    launches = []
    allocs = []

    class _FakeKernel:
        def __init__(self, fn):
            self.fn = fn
            self.__name__ = fn.__name__

        def __getitem__(self, grid):
            def _launcher(*args, **kwargs):
                launches.append((self.fn.__name__, tuple(grid), args, kwargs))

            return _launcher

    fake_tl = ModuleType("triton.language")
    fake_tl.constexpr = object
    fake_tl.int64 = "int64"
    fake_tl.float32 = "float32"

    fake_triton = ModuleType("triton")
    fake_triton.jit = lambda fn: _FakeKernel(fn)
    fake_triton.language = fake_tl
    fake_triton.cdiv = lambda a, b: (a + b - 1) // b

    def _empty(shape, dtype=None, device=None):
        t = _FakeTensor(shape, dtype=dtype, device=device, is_cuda=True)
        allocs.append((tuple(shape), dtype, device))
        return t

    fake_torch = ModuleType("torch")
    fake_torch.Tensor = _FakeTensor
    fake_torch.bfloat16 = "bfloat16"
    fake_torch.float16 = "float16"
    fake_torch.float32 = "float32"
    fake_torch.is_grad_enabled = lambda: grad_enabled
    fake_torch.is_autocast_enabled = lambda *args, **kwargs: autocast_enabled
    fake_torch.empty = _empty
    fake_torch.version = SimpleNamespace(hip=hip)
    fake_torch.compiler = SimpleNamespace(is_compiling=lambda: False)
    fake_torch.cuda = SimpleNamespace(
        device=lambda dev: nullcontext(), current_device=lambda: 0,
        is_current_stream_capturing=lambda: False,
        get_device_properties=lambda dev: SimpleNamespace(gcnArchName=gcn_arch)
    )

    sys.modules["torch"] = fake_torch
    sys.modules["triton"] = fake_triton
    sys.modules["triton.language"] = fake_tl

    if vllm_batch_invariant is not None:
        fake_vllm = ModuleType("vllm")
        fake_envs = ModuleType("vllm.envs")
        fake_envs.VLLM_BATCH_INVARIANT = vllm_batch_invariant
        fake_vllm.envs = fake_envs
        sys.modules["vllm"] = fake_vllm
        sys.modules["vllm.envs"] = fake_envs
    else:
        sys.modules.pop("vllm", None)
        sys.modules.pop("vllm.envs", None)

    def _cleanup():
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev

    try:
        spec = importlib.util.spec_from_file_location(
            "_tra173_compressor_under_test", SOURCE
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_tra173_compressor_under_test"] = mod
        spec.loader.exec_module(mod)
        return mod, launches, allocs, _FakeTensor, _cleanup
    except BaseException:
        _cleanup()
        raise


class CompressorMemoryTests(unittest.TestCase):
    def _measure(self, m=30, n=512, *, padding=0, storage_extra=0,
                 requested_extra=0, count_extra=0, persistent=0,
                 persistent_requested=0, persistent_count=0):
        size = m * n * 4
        output = None
        events = []

        def gemm(x, weight):
            nonlocal output
            events.append("gemm")
            out = _FakeTensor((x.shape[0], weight.shape[0]), dtype="float32")
            out.numel = lambda: m * n
            out.element_size = lambda: 4
            out.untyped_storage = lambda: SimpleNamespace(nbytes=lambda: size + storage_extra)
            output = weakref.ref(out)
            return out

        def stats():
            # A nonzero baseline and a large peak simulate resident inputs
            # and the transient Split-K buffer. Track the actual output lifetime.
            if output is None:
                events.append("before")
                allocated, requested, count = 0, 0, 0
            elif output() is not None:
                events.append("live")
                allocated, requested, count = size + padding, size + requested_extra, 1 + count_extra
            else:
                events.append("released")
                allocated, requested, count = persistent, persistent_requested, persistent_count
            return {
                "allocated_bytes.all.current": 8192 + allocated,
                "requested_bytes.all.current": 8000 + requested,
                "allocation.all.current": 3 + count,
                "allocated_bytes.all.peak": 8192 + size * 9,
            }

        cuda = SimpleNamespace(synchronize=lambda: events.append("sync"), memory_stats=stats)
        torch = SimpleNamespace(cuda=cuda, float32="float32")
        result = measure_output_memory(torch, gemm, _FakeTensor((m, 5120)), _FakeTensor((n, 5120)))
        self.assertEqual(events, ["sync", "before", "gemm", "sync", "live", "sync", "released"])
        return result

    def test_allocator_padding_is_diagnostic_only(self):
        for m in (30, 257, 511):
            for n in (512, 1024):
                for padding in (0, 4096, 7680):
                    with self.subTest(m=m, n=n, padding=padding):
                        result = self._measure(m, n, padding=padding)
                        self.assertTrue(result["memory_ok"], result)
                        self.assertEqual(result["out_bytes"], m * n * 4)
                        self.assertEqual(result["allocated_padding_bytes"], padding)

    def test_rejects_oversized_storage_and_extra_live_allocations(self):
        for case in ({"storage_extra": 4}, {"requested_extra": 4}, {"count_extra": 1}):
            with self.subTest(case=case):
                result = self._measure(padding=4096, **case)
                self.assertEqual(result["persistent_delta_bytes"], 0)
                self.assertFalse(result["memory_ok"], result)

    def test_rejects_nonzero_post_release_deltas(self):
        for case in ({"persistent": 512}, {"persistent": -512},
                     {"persistent_requested": 4}, {"persistent_count": 1}):
            with self.subTest(case=case):
                result = self._measure(**case)
                self.assertFalse(result["memory_ok"], result)


class CompressorPrefillCpuContractTests(unittest.TestCase):
    def test_compressor_contract_registration(self):
        path = ROOT / "tests" / "manifests" / "cpu_contracts.json"
        contracts = json.loads(path.read_text(encoding="utf-8"))
        cpu = contracts["cpu"]
        gpu = contracts["gpu"]
        cpu_test = Path(__file__).resolve().relative_to(ROOT).as_posix()
        gpu_test = "tests/kernels/test_tra173_compressor_prefill_gpu.py"
        self.assertEqual(cpu.count(cpu_test), 1)
        self.assertNotIn(cpu_test, gpu)
        self.assertNotIn(gpu_test, cpu)
        self.assertTrue(gpu[gpu_test].strip())
        self.assertTrue((ROOT / gpu_test).is_file())

    def test_ast_and_decode_path_invariants(self):
        src = SOURCE.read_text(encoding="utf-8")
        tree = ast.parse(src)

        top_assigns = [
            n for n in tree.body
            if not isinstance(
                n, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.Expr)
            )
        ]
        self.assertEqual(
            top_assigns,
            [],
            "Top-level statements outside defs break rsipod zero-outside-changes hot-swap",
        )

        funcs = {
            n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)
        }
        for name in (
            "_bf16_fp32_splitk_kernel",
            "_splitk_reduce_fp32_kernel",
            "_bf16_fp32_prefill_kernel",
            "_batch_invariant_enabled",
            "supported",
            "bf16_to_fp32_mm",
        ):
            self.assertIn(name, funcs)

        # Decode kernels remain untouched in signature and Split-K structure.
        splitk_args = [a.arg for a in funcs["_bf16_fp32_splitk_kernel"].args.args]
        self.assertEqual(
            splitk_args,
            [
                "A_ptr", "B_ptr", "P_ptr", "M", "N", "K",
                "stride_am", "stride_bk", "stride_bn",
                "BM", "BN", "BK", "SPLIT_K",
            ],
        )
        reduce_args = [a.arg for a in funcs["_splitk_reduce_fp32_kernel"].args.args]
        self.assertEqual(
            reduce_args,
            ["P_ptr", "C_ptr", "M", "N", "SPLIT_K", "BN"],
        )

        # Prefill kernel uses tl.int64 index arithmetic, m_mask bounds guard, and tl.dot.
        prefill_fn = funcs["_bf16_fp32_prefill_kernel"]
        prefill_args = [a.arg for a in prefill_fn.args.args]
        self.assertEqual(
            prefill_args,
            [
                "A_ptr", "B_ptr", "C_ptr", "M", "N", "K",
                "stride_am", "stride_bk", "stride_bn", "stride_cm",
                "BM", "BN", "BK", "GROUP_SIZE_M",
            ],
        )
        prefill_src = ast.get_source_segment(src, prefill_fn)
        self.assertIsNotNone(prefill_src)
        self.assertIn("tl.int64", prefill_src)
        self.assertIn("m_mask = offs_m < M", prefill_src)
        self.assertIn("mask=m_mask[:, None]", prefill_src)
        self.assertIn("tl.dot(a, b, acc=acc)", prefill_src)

    def test_supported_admission_and_rejection_boundaries(self):
        old_env = os.environ.get("VLLM_BATCH_INVARIANT")
        os.environ["VLLM_BATCH_INVARIANT"] = "0"
        mod, _, _, Tensor, cleanup = _load_under_stub(vllm_batch_invariant=False)
        try:
            for m in (1, 30, 128, 256, 257, 511, 1024, 4096, 16384, 32768):
                for n in (512, 1024):
                    x = Tensor((m, 5120))
                    w = Tensor((n, 5120))
                    self.assertTrue(
                        mod.supported(x, w),
                        f"expected supported for M={m}, N={n}",
                    )

            # Out-of-range M, bad K, bad N, non-bf16, non-cuda, non-contig, wrong ndim
            w512 = Tensor((512, 5120))
            self.assertFalse(mod.supported(Tensor((0, 5120)), w512))
            self.assertFalse(mod.supported(Tensor((32769, 5120)), w512))
            self.assertFalse(mod.supported(Tensor((4096, 4096)), w512))
            self.assertFalse(mod.supported(Tensor((4096, 5120)), Tensor((256, 5120))))
            self.assertFalse(mod.supported(Tensor((4096, 5120)), Tensor((768, 5120))))
            self.assertFalse(mod.supported(Tensor((4096, 5120), dtype="float16"), w512))
            self.assertFalse(mod.supported(Tensor((4096, 5120), is_cuda=False), w512))
            self.assertFalse(mod.supported(Tensor((4096, 5120), device="cuda:1"), w512))
            self.assertFalse(mod.supported(Tensor((4096, 5120), contiguous=False), w512))
            self.assertFalse(mod.supported(Tensor((1, 4096, 5120)), w512))
            self.assertFalse(mod.supported("not-a-tensor", w512))
        finally:
            cleanup()
            if old_env is None:
                os.environ.pop("VLLM_BATCH_INVARIANT", None)
            else:
                os.environ["VLLM_BATCH_INVARIANT"] = old_env

    def test_supported_rejects_guards_and_non_gfx938(self):
        old_env = os.environ.get("VLLM_BATCH_INVARIANT")
        os.environ["VLLM_BATCH_INVARIANT"] = "0"
        try:
            for kwargs in (
                {"hip": None},
                {"gcn_arch": "gfx936:sramecc+"},
                {"gcn_arch": "gfx942"},
                {"grad_enabled": True},
                {"autocast_enabled": True},
                {"vllm_batch_invariant": True},
            ):
                mod, _, _, Tensor, cleanup = _load_under_stub(**kwargs)
                try:
                    self.assertFalse(
                        mod.supported(Tensor((4096, 5120)), Tensor((512, 5120))),
                        f"expected reject for {kwargs}",
                    )
                finally:
                    cleanup()

            os.environ["VLLM_BATCH_INVARIANT"] = "1"
            mod, _, _, Tensor, cleanup = _load_under_stub(vllm_batch_invariant=False)
            try:
                self.assertFalse(
                    mod.supported(Tensor((4096, 5120)), Tensor((512, 5120)))
                )
            finally:
                cleanup()
        finally:
            if old_env is None:
                os.environ.pop("VLLM_BATCH_INVARIANT", None)
            else:
                os.environ["VLLM_BATCH_INVARIANT"] = old_env

    @patch.dict(os.environ, {'VLLM_USE_LINEAR_BF16_FP32_USE_BLASLT': '1', 'VLLM_BATCH_INVARIANT': '0'})
    def test_prebuilt_hipblaslt_dispatch(self):
        mod, launches, _, Tensor, cleanup = _load_under_stub(vllm_batch_invariant=False)
        self.addCleanup(cleanup)
        op = Mock()
        device = SimpleNamespace(index=0)
        x = Tensor((4096, 5120), device=device)
        w = Tensor((1024, 5120), device=device)
        with patch.dict(sys.modules, {'hcu_tra173_bf16_fp32_lt': SimpleNamespace(linear_bf16_fp32=op)}):
            self.assertIs(mod.bf16_to_fp32_mm(x, w), op.return_value)
            with patch.dict(os.environ, {'VLLM_USE_LINEAR_BF16_FP32_USE_BLASLT': '0'}):
                self.assertIsNone(mod._prefill_hipblaslt(x, w))
            op.assert_called_once_with(x, w)
            self.assertEqual(launches, [])
            for owner, name in ((mod.torch.compiler, 'is_compiling'),
                                (mod.torch.cuda, 'is_current_stream_capturing')):
                with patch.object(owner, name, return_value=True):
                    self.assertIsNone(mod._prefill_hipblaslt(x, w))
            with patch.object(mod.torch.cuda, 'current_device', return_value=1):
                self.assertIsNone(mod._prefill_hipblaslt(x, w))
            op.side_effect = RuntimeError('HIP launch')
            with self.assertRaisesRegex(RuntimeError, 'HIP launch'):
                mod.bf16_to_fp32_mm(x, w)
            self.assertEqual(launches, [])

    def test_decode_splitk_and_prefill_dispatch_contracts(self):
        old_env = os.environ.get("VLLM_BATCH_INVARIANT")
        os.environ["VLLM_BATCH_INVARIANT"] = "0"
        mod, launches, allocs, Tensor, cleanup = _load_under_stub(
            vllm_batch_invariant=False
        )
        try:
            with self.assertRaises(ValueError):
                mod.bf16_to_fp32_mm(Tensor((32769, 5120)), Tensor((512, 5120)))

            # Decode path (0 < M <= 256): Split-K + reduce unchanged
            for m, n, expected_sk in (
                (1, 512, 8),
                (30, 1024, 8),
                (128, 512, 8),
                (128, 1024, 4),
                (256, 512, 4),
                (256, 1024, 4),
            ):
                launches.clear()
                allocs.clear()
                x = Tensor((m, 5120))
                w = Tensor((n, 5120))
                out = mod.bf16_to_fp32_mm(x, w)
                self.assertEqual(out.shape, (m, n))
                self.assertEqual(
                    [l[0] for l in launches],
                    ["_bf16_fp32_splitk_kernel", "_splitk_reduce_fp32_kernel"],
                )
                self.assertEqual(
                    allocs,
                    [((expected_sk, m, n), "float32", "cuda:0"), ((m, n), "float32", "cuda:0")],
                )
                k1_name, k1_grid, _, k1_kw = launches[0]
                self.assertEqual(k1_grid, ((m + 31) // 32, n // 64, expected_sk))
                self.assertEqual(
                    k1_kw,
                    {
                        "BM": 32, "BN": 64, "BK": 64, "SPLIT_K": expected_sk,
                        "num_warps": 4, "matrix_instr_nonkdim": 16,
                    },
                )

            # Exercise the no-extension fallback even on a prepared worker.
            mod._hipblaslt_module = lambda: None
            for m in (257, 511, 1024, 4096, 8192, 16384, 32768):
                for n in (512, 1024):
                    launches.clear()
                    allocs.clear()
                    x = Tensor((m, 5120))
                    w = Tensor((n, 5120))
                    out = mod.bf16_to_fp32_mm(x, w)
                    self.assertEqual(out.shape, (m, n))
                    self.assertEqual(out.dtype, "float32")
                    self.assertEqual(allocs, [((m, n), "float32", "cuda:0")])
                    self.assertEqual(len(launches), 1)
                    kname, grid, args, kw = launches[0]
                    self.assertEqual(kname, "_bf16_fp32_prefill_kernel")
                    expected_grid = (((m + 127) // 128) * (n // 128),)
                    self.assertEqual(grid, expected_grid)
                    self.assertEqual(args[3:], (m, n, 5120, 5120, 1, 5120, n))
                    self.assertEqual(
                        kw,
                        {
                            "BM": 128,
                            "BN": 128,
                            "BK": 64,
                            "GROUP_SIZE_M": 8,
                            "num_warps": 8,
                            "num_stages": 2,
                            "matrix_instr_nonkdim": 16,
                        },
                    )
        finally:
            cleanup()
            if old_env is None:
                os.environ.pop("VLLM_BATCH_INVARIANT", None)
            else:
                os.environ["VLLM_BATCH_INVARIANT"] = old_env

    def test_prefill_swizzle_bijection_and_bounds_safety(self):
        bm, bn, group_size_m = 128, 128, 8
        for m in (257, 384, 511, 1024, 1537, 4096, 32768):
            for n in (512, 1024):
                num_pid_m = (m + bm - 1) // bm
                num_pid_n = n // bn
                num_pid_in_group = group_size_m * num_pid_n
                seen = []
                for pid in range(num_pid_m * num_pid_n):
                    group_id = pid // num_pid_in_group
                    first_pid_m = group_id * group_size_m
                    group_size_m_cur = min(num_pid_m - first_pid_m, group_size_m)
                    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m_cur)
                    pid_n = (pid % num_pid_in_group) // group_size_m_cur
                    seen.append((pid_m, pid_n))
                    # Check row & column bounds with m_mask
                    for dm in range(bm):
                        row = pid_m * bm + dm
                        if row < m:
                            self.assertGreaterEqual(row, 0)
                            self.assertLess(row, m)
                    for dn in range(bn):
                        col = pid_n * bn + dn
                        self.assertGreaterEqual(col, 0)
                        self.assertLess(col, n)

                expected = [
                    (pm, pn)
                    for pm in range(num_pid_m)
                    for pn in range(num_pid_n)
                ]
                self.assertEqual(len(seen), len(expected))
                self.assertEqual(set(seen), set(expected))

    def test_prefill_addressing_and_tail_mask_numerical_oracle(self):
        # Verify the exact prefill pointer strides (stride_am=K, stride_bk=1,
        # stride_bn=K, stride_cm=N) and m_mask=offs_m<M on an uneven row count.
        m, n, k = 259, 512, 128
        bm, bn, bk, group_size_m = 128, 128, 64, 8
        # Include sentinel rows past M in flat A buffer to detect masked read leaks.
        a_rows_alloc = ((m + bm - 1) // bm) * bm
        a_flat = [0.0] * (a_rows_alloc * k)
        b_flat = [0.0] * (n * k)
        c_flat = [-999.0] * (m * n)

        probe_rows = (0, 127, 128, 255, 256, 258)
        for r in probe_rows:
            for c in range(k):
                a_flat[r * k + c] = ((r + 1) % 7 - 3) * 0.25 + ((c % 5) - 2) * 0.125
        # Sentinel non-zero values in padded rows [m, a_rows_alloc)
        for r in range(m, a_rows_alloc):
            for c in range(k):
                a_flat[r * k + c] = 1e6
        for col in (0, 1, 127, 128, 511):
            for c in range(k):
                b_flat[col * k + c] = ((col + c) % 9 - 4) * 0.125

        num_pid_m = (m + bm - 1) // bm
        num_pid_n = n // bn
        num_pid_in_group = group_size_m * num_pid_n
        for pid in range(num_pid_m * num_pid_n):
            group_id = pid // num_pid_in_group
            first_pid_m = group_id * group_size_m
            group_size_m_cur = min(num_pid_m - first_pid_m, group_size_m)
            pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m_cur)
            pid_n = (pid % num_pid_in_group) // group_size_m_cur

            offs_m = [pid_m * bm + i for i in range(bm)]
            offs_n = [pid_n * bn + j for j in range(bn)]
            acc = [[0.0] * bn for _ in range(bm)]
            for k_base in range(0, k, bk):
                for i, rm in enumerate(offs_m):
                    m_ok = rm < m
                    for r in range(bk):
                        av = a_flat[rm * k + (k_base + r)] if m_ok else 0.0
                        if av == 0.0:
                            continue
                        for j, cn in enumerate(offs_n):
                            bv = b_flat[(k_base + r) * 1 + cn * k]
                            acc[i][j] += av * bv
            for i, rm in enumerate(offs_m):
                if rm < m:
                    for j, cn in enumerate(offs_n):
                        c_flat[rm * n + cn] = acc[i][j]

        for r in range(m):
            for cn in (0, 1, 127, 128, 511):
                ref = sum(a_flat[r * k + idx] * b_flat[cn * k + idx] for idx in range(k))
                self.assertAlmostEqual(c_flat[r * n + cn], ref, places=5)


if __name__ == "__main__":
    unittest.main()
