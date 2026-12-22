# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests for TRA-174 Prefill WO-A Grouped INT8 optimization."""
from __future__ import annotations

import ast
from contextlib import contextmanager
import importlib
import math
import os
from pathlib import Path
import sys
import types
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
TARGET_FILE = REPO_ROOT / "hcu_adapter" / "kernels" / "dsv41_grouped_int8_triton.py"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class _FakeKernel:
    """Minimal @triton.jit kernel wrapper recording launches on CPU."""

    def __init__(self, fn, launches):
        self.fn = fn
        self.__name__ = fn.__name__
        self._launches = launches

    def __getitem__(self, grid):
        def launcher(*args, **kwargs):
            self._launches.append((self.__name__, tuple(grid), args, dict(kwargs)))
            return None

        return launcher


def _build_triton_stub(launches):
    triton_mod = types.ModuleType("triton")
    tl_mod = types.ModuleType("triton.language")
    extra_mod = types.ModuleType("triton.language.extra")
    libdevice_mod = types.ModuleType("triton.language.extra.libdevice")
    runtime_mod = types.ModuleType("triton.runtime")

    class _FakeJITFunction:
        pass

    runtime_mod.JITFunction = _FakeJITFunction
    tl_mod.constexpr = object
    tl_mod.int32 = "int32"
    tl_mod.int64 = "int64"
    tl_mod.float32 = "float32"
    tl_mod.int8 = "int8"
    libdevice_mod.nearbyint = lambda x: x
    extra_mod.libdevice = libdevice_mod
    tl_mod.extra = extra_mod

    triton_mod.jit = lambda fn: _FakeKernel(fn, launches)
    triton_mod.cdiv = lambda a, b: (a + b - 1) // b
    triton_mod.language = tl_mod
    triton_mod.runtime = runtime_mod
    return {
        "triton": triton_mod,
        "triton.language": tl_mod,
        "triton.language.extra": extra_mod,
        "triton.language.extra.libdevice": libdevice_mod,
        "triton.runtime": runtime_mod,
    }


def _build_fake_torch():
    """Fallback torch stub used only when CPU PyTorch is absent (e.g. minimal build hosts)."""
    torch_mod = types.ModuleType("torch")
    torch_mod.bfloat16 = "bfloat16"
    torch_mod.float32 = "float32"
    torch_mod.int8 = "int8"
    torch_mod.int32 = "int32"

    class _FakeDevice:
        def __init__(self, dev_type="cuda", index=0):
            self.type = dev_type
            self.index = index

        def __eq__(self, other):
            return (
                isinstance(other, _FakeDevice)
                and self.type == other.type
                and self.index == other.index
            )

    class _FakeTensor:
        def __init__(self, shape, dtype, device, contiguous=True, is_cuda=None, offset=0):
            self.shape = (shape,) if isinstance(shape, int) else tuple(shape)
            self.dtype = dtype
            self.device = device
            self._contiguous = contiguous
            self.is_cuda = (device.type == "cuda") if is_cuda is None else is_cuda
            self.ndim = len(self.shape)
            self.offset = offset

        def is_contiguous(self):
            return self._contiguous

        def new_empty(self, shape, dtype=None):
            return _FakeTensor(shape, self.dtype if dtype is None else dtype, self.device)

        def __getitem__(self, key):
            if isinstance(key, int) and self.ndim >= 1:
                stride = 1
                for dim in self.shape[1:]:
                    stride *= dim
                return _FakeTensor(
                    self.shape[1:],
                    self.dtype,
                    self.device,
                    contiguous=self._contiguous,
                    is_cuda=self.is_cuda,
                    offset=self.offset + key * stride,
                )
            if isinstance(key, slice) and self.ndim >= 1:
                start, stop, step = key.indices(self.shape[0])
                assert step == 1
                stride = 1
                for dim in self.shape[1:]:
                    stride *= dim
                return _FakeTensor(
                    (max(0, stop - start),) + self.shape[1:],
                    self.dtype,
                    self.device,
                    contiguous=self._contiguous,
                    is_cuda=self.is_cuda,
                    offset=self.offset + start * stride,
                )
            raise TypeError(f"Unsupported slice {key!r}")

    def _empty(shape, *, dtype=None, device=None):
        if isinstance(shape, int):
            shape = (shape,)
        dev = device if isinstance(device, _FakeDevice) else _FakeDevice("cpu", None)
        return _FakeTensor(shape, dtype, dev)

    cuda_mod = types.SimpleNamespace(
        get_device_properties=lambda index: types.SimpleNamespace(gcnArchName="gfx938:sramecc+:xnack-")
    )
    torch_mod.device = _FakeDevice
    torch_mod.empty = _empty
    torch_mod.cuda = cuda_mod
    torch_mod._FakeTensor = _FakeTensor
    return torch_mod


class _FakeCudaProxy:
    """Lightweight tensor proxy mimicking CUDA device metadata on CPU-only torch hosts."""

    def __init__(self, shape, dtype, *, dev_index=0, contiguous=True, is_cuda=True, offset=0):
        self.shape = (shape,) if isinstance(shape, int) else tuple(shape)
        self.dtype = dtype
        self.device = types.SimpleNamespace(type="cuda" if is_cuda else "cpu", index=dev_index)
        self.is_cuda = is_cuda
        self._contiguous = contiguous
        self.ndim = len(self.shape)
        self.offset = offset

    def is_contiguous(self):
        return self._contiguous

    def new_empty(self, shape, dtype=None):
        return _FakeCudaProxy(shape, self.dtype if dtype is None else dtype, dev_index=self.device.index)

    def __getitem__(self, key):
        if isinstance(key, int) and self.ndim >= 1:
            stride = 1
            for dim in self.shape[1:]:
                stride *= dim
            return _FakeCudaProxy(
                self.shape[1:],
                self.dtype,
                dev_index=self.device.index,
                contiguous=self._contiguous,
                is_cuda=self.is_cuda,
                offset=self.offset + key * stride,
            )
        if isinstance(key, slice) and self.ndim >= 1:
            start, stop, step = key.indices(self.shape[0])
            assert step == 1
            stride = 1
            for dim in self.shape[1:]:
                stride *= dim
            return _FakeCudaProxy(
                (max(0, stop - start),) + self.shape[1:],
                self.dtype,
                dev_index=self.device.index,
                contiguous=self._contiguous,
                is_cuda=self.is_cuda,
                offset=self.offset + start * stride,
            )
        raise TypeError(f"Unsupported slice {key!r}")


@contextmanager
def _load_target_module():
    launches = []
    saved = {}
    injected = _build_triton_stub(launches)
    real_torch = True
    try:
        import torch  # noqa: F401
    except ImportError:
        real_torch = False
        injected["torch"] = _build_fake_torch()

    mod_names = list(injected.keys()) + [
        "hcu_adapter.kernels.dsv41_grouped_int8_triton",
        "hcu_adapter.kernels.indexer_topk_post_triton",
        "hcu_adapter.kernels.int8_scaled_mm_cpp",
    ]
    for name in mod_names:
        if name in sys.modules:
            saved[name] = sys.modules[name]
    sys.modules.update(injected)
    sys.modules.pop("hcu_adapter.kernels.dsv41_grouped_int8_triton", None)
    sys.modules.pop("hcu_adapter.kernels.indexer_topk_post_triton", None)
    try:
        mod = importlib.import_module("hcu_adapter.kernels.dsv41_grouped_int8_triton")
        yield mod, sys.modules["torch"], launches, real_torch
    finally:
        for name in mod_names:
            sys.modules.pop(name, None)
        sys.modules.update(saved)


@contextmanager
def _patched_attrs(obj, **updates):
    old = {}
    missing = object()
    for key, val in updates.items():
        old[key] = getattr(obj, key, missing)
        setattr(obj, key, val)
    try:
        yield
    finally:
        for key, val in old.items():
            if val is missing:
                delattr(obj, key)
            else:
                setattr(obj, key, val)


@contextmanager
def _patched_env(**updates):
    old = {k: os.environ.get(k) for k in updates}
    for k, v in updates.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _simulate_l2_swizzle(rows, bm, bn, group_size_m):
    num_pid_m = (rows + bm - 1) // bm
    num_pid_n = (1024 + bn - 1) // bn
    total = num_pid_m * num_pid_n
    num_pid_in_group = group_size_m * num_pid_n
    visited = []
    for pid_mn in range(total):
        group_id = pid_mn // num_pid_in_group
        first_pid_m = group_id * group_size_m
        group_size = min(num_pid_m - first_pid_m, group_size_m)
        pid_m = first_pid_m + ((pid_mn % num_pid_in_group) % group_size)
        pid_n = (pid_mn % num_pid_in_group) // group_size
        visited.append((pid_m, pid_n))
    return visited, num_pid_m, num_pid_n


def _round_even(val):
    return int(round(val))


def _quant_group_major_ref(x_rows):
    """Exact float32/int8 Python reference for _quant_group_major_int8."""
    rows = len(x_rows)
    codes = [[[0] * 4096 for _ in range(rows)] for _ in range(8)]
    scales = [[0.0] * rows for _ in range(8)]
    for m in range(rows):
        for g in range(8):
            vec = x_rows[m][g]
            absmax = max(max(abs(v) for v in vec), 1e-10)
            scale = absmax / 127.0
            inv = 127.0 / absmax
            scales[g][m] = scale
            codes[g][m] = [max(-128, min(127, _round_even(v * inv))) for v in vec]
    return codes, scales


def _quant_dynamic_8192_ref(y_rows):
    """Exact float32/int8 Python reference for WO-B dynamic per-token quant."""
    q_rows = []
    s_rows = []
    for row in y_rows:
        absmax = max((abs(v) for v in row), default=0.0)
        scale = absmax / 127.0
        inv = 0.0 if absmax == 0.0 else 127.0 / absmax
        q_rows.append([max(-128, min(127, _round_even(v * inv))) for v in row])
        s_rows.append(scale)
    return q_rows, s_rows


class TestTra174GroupedInt8PrefillCpu(unittest.TestCase):
    def test_ast_decode_preserved_and_zero_module_state(self):
        src = TARGET_FILE.read_text(encoding="utf-8")
        tree = ast.parse(src)

        top_assigns = [
            node
            for node in tree.body
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign))
        ]
        self.assertEqual(top_assigns, [], "Module-level assignments violate rsibox.swap hot-reload rules")

        defs = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
        expected_decode = {
            "_fast_in_quant_int8": ["x_ptr", "xq_ptr", "scale_ptr", "N", "BLOCK"],
            "_grouped_int8_decode_sk1": [
                "codes", "weight", "row_scale", "channel_scale", "out",
                "rows", "groups", "rank", "width", "bm", "bn", "bk",
            ],
            "_grouped_int8_splitk_s1": [
                "codes", "weight", "partial",
                "rows", "groups", "rank", "width", "bm", "bn", "bk", "split_k",
            ],
            "_grouped_int8_splitk_s2_bf16": [
                "partial", "row_scale", "channel_scale", "out",
                "rows", "groups", "rank", "split_k", "block_n",
            ],
            "_grouped_int8_splitk_s2_quant": [
                "partial", "row_scale", "channel_scale", "z_q", "z_s",
                "rows", "groups", "rank", "split_k",
            ],
            "_decode_wo_a_eligible": ["x", "weight", "scale"],
            "grouped_projection_quantized": ["x", "weight", "scale"],
            "grouped_projection": ["x", "weight", "scale"],
        }
        for name, args in expected_decode.items():
            self.assertIn(name, defs)
            self.assertEqual([a.arg for a in defs[name].args.args], args)

        expected_prefill = {
            "_grouped_int8": [
                "codes", "weight", "row_scale", "channel_scale", "out", "rows",
                "pitch", "groups", "rank", "width", "bm", "bn", "bk",
            ],
            "_quant_group_major_int8": [
                "x_ptr", "codes_ptr", "scales_ptr", "rows", "GROUPS", "WIDTH",
            ],
            "_grouped_int8_prefill": [
                "codes_ptr", "weight_ptr", "row_scale_ptr", "channel_scale_ptr",
                "out_ptr", "rows", "EVEN_M", "GROUPS", "RANK", "WIDTH",
                "BM", "BN", "BK", "GROUP_SIZE_M",
            ],
            "_interleave_8_groups_bf16": [
                "y0_ptr", "y1_ptr", "y2_ptr", "y3_ptr",
                "y4_ptr", "y5_ptr", "y6_ptr", "y7_ptr",
                "out_ptr", "RANK",
            ],
            "_interleave_quant_8_groups_int8": [
                "y0_ptr", "y1_ptr", "y2_ptr", "y3_ptr",
                "y4_ptr", "y5_ptr", "y6_ptr", "y7_ptr",
                "q_ptr", "s_ptr", "RANK",
            ],
            "_quant_bf16_8192_int8": ["x_ptr", "q_ptr", "s_ptr", "WIDTH"],
            "try_grouped_projection": ["x", "weight", "scale"],
            "try_grouped_projection_quantized": ["x", "weight", "scale"],
        }
        for name, args in expected_prefill.items():
            self.assertIn(name, defs)
            self.assertEqual([a.arg for a in defs[name].args.args], args)
        self.assertEqual([a.arg for a in defs["try_grouped_projection_quantized"].args.kwonlyargs], ["impl"])

        # Confirm _grouped_int8_prefill and _quant_group_major_int8 never call scalar.to() on runtime rows.
        for kernel_name in ("_quant_group_major_int8", "_grouped_int8_prefill"):
            for call in ast.walk(defs[kernel_name]):
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute):
                    if isinstance(call.func.value, ast.Name) and call.func.value.id == "rows":
                        self.fail(f"{kernel_name} must not call .{call.func.attr}() on scalar rows")

    def test_l2_swizzle_bijection_across_prefill_shapes(self):
        for rows in (128, 129, 256, 257, 512, 1024, 2048, 2049, 4096, 8192, 16384):
            for bm, bn, group_m in (
                (128, 128, 1),
                (128, 128, 4),
                (128, 128, 8),
                (128, 256, 4),
                (256, 64, 4),
                (64, 128, 8),
            ):
                visited, num_pid_m, num_pid_n = _simulate_l2_swizzle(rows, bm, bn, group_m)
                expected = {(m, n) for m in range(num_pid_m) for n in range(num_pid_n)}
                self.assertEqual(len(visited), len(expected))
                self.assertEqual(set(visited), expected)

    def test_quantize_reference_edge_cases(self):
        zero_row = [[0.0] * 4096 for _ in range(8)]
        tiny_row = [[1e-13] + [0.0] * 4095 for _ in range(8)]
        floor_row = [[1e-12] + [0.0] * 4095 for _ in range(8)]
        mixed_row = [[float((g + 1) * ((i % 17) - 8)) * 0.25 for i in range(4096)] for g in range(8)]
        codes, scales = _quant_group_major_ref([zero_row, tiny_row, floor_row, mixed_row])
        self.assertTrue(math.isclose(scales[0][0], 1e-10 / 127.0, rel_tol=1e-12))
        self.assertEqual(codes[0][0], [0] * 4096)
        self.assertTrue(math.isclose(scales[3][1], 1e-10 / 127.0, rel_tol=1e-12))
        self.assertEqual(codes[3][1], [0] * 4096)
        # 1e-12 * (127.0 / 1e-10) = 1.27 -> round_even = 1
        self.assertEqual(codes[3][2][0], 1)
        # g=7 -> max abs = 8 * 8 * 0.25 = 16.0 -> scale = 16/127
        self.assertTrue(math.isclose(scales[7][3], 16.0 / 127.0, rel_tol=1e-12))
        self.assertEqual(max(abs(v) for v in codes[7][3]), 127)

        q_rows, s_rows = _quant_dynamic_8192_ref([[0.0] * 8192, [float((i % 255) - 127) for i in range(8192)]])
        self.assertEqual(s_rows[0], 0.0)
        self.assertEqual(q_rows[0], [0] * 8192)
        self.assertTrue(math.isclose(s_rows[1], 1.0, rel_tol=1e-12))
        self.assertEqual(max(q_rows[1]), 127)
        self.assertEqual(min(q_rows[1]), -127)

    def test_preflight_validation_rejects_invalid_and_cpu(self):
        with _load_target_module() as (mod, torch_mod, launches, real_torch):
            with _patched_attrs(mod, _supported_device=lambda idx: idx == 0):
                if real_torch:
                    cpu_x = torch_mod.zeros((128, 8, 4096), dtype=torch_mod.bfloat16)
                    cpu_w = torch_mod.zeros((8192, 4096), dtype=torch_mod.int8)
                    cpu_s = torch_mod.ones((8192, 1), dtype=torch_mod.float32)
                    self.assertIsNone(mod.try_grouped_projection(cpu_x, cpu_w, cpu_s))
                    self.assertIsNone(mod.try_grouped_projection_quantized(cpu_x, cpu_w, cpu_s))

                w_ok = _FakeCudaProxy((8192, 4096), torch_mod.int8)
                s_ok = _FakeCudaProxy((8192, 1), torch_mod.float32)
                bad_cases = [
                    (_FakeCudaProxy((48, 8, 4096), torch_mod.bfloat16), w_ok, s_ok),
                    (_FakeCudaProxy((127, 8, 4096), torch_mod.bfloat16), w_ok, s_ok),
                    (_FakeCudaProxy((16385, 8, 4096), torch_mod.bfloat16), w_ok, s_ok),
                    (_FakeCudaProxy((128, 4, 4096), torch_mod.bfloat16), w_ok, s_ok),
                    (_FakeCudaProxy((128, 8, 4096), torch_mod.bfloat16, contiguous=False), w_ok, s_ok),
                    (_FakeCudaProxy((128, 8, 4096), torch_mod.float32), w_ok, s_ok),
                    (_FakeCudaProxy((128, 8, 4096), torch_mod.bfloat16), _FakeCudaProxy((4096, 4096), torch_mod.int8), s_ok),
                    (_FakeCudaProxy((128, 8, 4096), torch_mod.bfloat16), w_ok, _FakeCudaProxy((8192,), torch_mod.float32)),
                    (_FakeCudaProxy((128, 8, 4096), torch_mod.bfloat16, dev_index=1), w_ok, s_ok),
                ]
                for x, w, s in bad_cases:
                    self.assertIsNone(mod.try_grouped_projection(x, w, s))
                    self.assertIsNone(mod.try_grouped_projection_quantized(x, w, s))
                self.assertEqual(launches, [])

    def test_scheme_b_dispatch_grids_and_tiles(self):
        with _load_target_module() as (mod, torch_mod, launches, _):
            def fake_empty(shape, *, dtype=None, device=None):
                return _FakeCudaProxy(shape, dtype, dev_index=getattr(device, "index", 0))

            with _patched_attrs(mod, _supported_device=lambda idx: True), _patched_attrs(
                torch_mod, empty=fake_empty
            ), _patched_env(HCU_DSV41_WOA_PREFILL_IMPL=None):
                w = _FakeCudaProxy((8192, 4096), torch_mod.int8)
                s = _FakeCudaProxy((8192, 1), torch_mod.float32)

                for rows, exp_grid, exp_even, exp_bk, exp_gm, exp_stages in (
                    (128, (8, 8), True, 128, 1, 1),
                    (257, (24, 8), False, 64, 4, 2),
                    (2049, (136, 8), False, 64, 4, 2),
                    (4096, (256, 8), True, 64, 4, 2),
                ):
                    launches.clear()
                    x = _FakeCudaProxy((rows, 8, 4096), torch_mod.bfloat16)
                    out = mod.try_grouped_projection(x, w, s)
                    self.assertIsNotNone(out)
                    self.assertEqual(out.shape, (rows, 8, 1024))
                    self.assertEqual(len(launches), 2)

                    q_name, q_grid, q_args, q_kw = launches[0]
                    self.assertEqual(q_name, "_quant_group_major_int8")
                    self.assertEqual(q_grid, (rows * 8,))
                    self.assertEqual(q_args[1].shape, (8, rows, 4096))
                    self.assertEqual(q_args[2].shape, (8, rows))
                    self.assertEqual(q_args[3:], (rows, 8, 4096))
                    self.assertEqual(q_kw, {"num_warps": 4, "num_stages": 1})

                    g_name, g_grid, g_args, g_kw = launches[1]
                    self.assertEqual(g_name, "_grouped_int8_prefill")
                    self.assertEqual(g_grid, exp_grid)
                    self.assertEqual(g_args[5:], (rows, exp_even, 8, 1024, 4096, 128, 128, exp_bk, exp_gm))
                    self.assertEqual(
                        g_kw,
                        {"num_warps": 8, "num_stages": exp_stages, "matrix_instr_nonkdim": 16},
                    )

    def test_scheme_a_group_mm_abi_and_fallback(self):
        with _load_target_module() as (mod, torch_mod, launches, _):
            def fake_empty(shape, *, dtype=None, device=None):
                return _FakeCudaProxy(shape, dtype, dev_index=getattr(device, "index", 0))

            recorded_mm = []

            def ok_scaled_mm(a, w, sa, sw):
                recorded_mm.append((a.shape, a.offset, w.shape, w.offset, sa.shape, sa.offset, sw.shape, sw.offset))
                return _FakeCudaProxy((a.shape[0], w.shape[0]), torch_mod.bfloat16)

            fake_mm_mod = types.ModuleType("hcu_adapter.kernels.int8_scaled_mm_cpp")
            fake_mm_mod.try_scaled_mm = ok_scaled_mm
            sys.modules["hcu_adapter.kernels.int8_scaled_mm_cpp"] = fake_mm_mod

            w = _FakeCudaProxy((8192, 4096), torch_mod.int8)
            s = _FakeCudaProxy((8192, 1), torch_mod.float32)
            x = _FakeCudaProxy((4096, 8, 4096), torch_mod.bfloat16)

            with _patched_attrs(mod, _supported_device=lambda idx: True), _patched_attrs(
                torch_mod, empty=fake_empty
            ), _patched_env(HCU_DSV41_WOA_PREFILL_IMPL="scheme_a"):
                out = mod.try_grouped_projection(x, w, s)
                self.assertIsNotNone(out)
                self.assertEqual(out.shape, (4096, 8, 1024))
                self.assertEqual(len(recorded_mm), 8)
                for g, call in enumerate(recorded_mm):
                    self.assertEqual(
                        call,
                        (
                            (4096, 4096), g * 4096 * 4096,
                            (1024, 4096), g * 1024 * 4096,
                            (4096,), g * 4096,
                            (1024, 1), g * 1024,
                        ),
                    )
                self.assertEqual([item[0] for item in launches], ["_quant_group_major_int8", "_interleave_8_groups_bf16"])
                self.assertEqual(launches[1][1], (4096,))
                self.assertEqual(launches[1][2][9], 1024)

                # Partial failure on group 3 must cleanly fall back to _grouped_int8_prefill.
                launches.clear()
                calls = {"n": 0}

                def partial_fail_mm(a, w_g, sa, sw_g):
                    calls["n"] += 1
                    return None if calls["n"] == 4 else _FakeCudaProxy((a.shape[0], 1024), torch_mod.bfloat16)

                fake_mm_mod.try_scaled_mm = partial_fail_mm
                out_fb = mod.try_grouped_projection(x, w, s)
                self.assertEqual(out_fb.shape, (4096, 8, 1024))
                self.assertEqual(
                    [item[0] for item in launches],
                    ["_quant_group_major_int8", "_grouped_int8_prefill"],
                )

    def test_baseline_mode_and_quantized_fusion_paths(self):
        with _load_target_module() as (mod, torch_mod, launches, _):
            def fake_empty(shape, *, dtype=None, device=None):
                return _FakeCudaProxy(shape, dtype, dev_index=getattr(device, "index", 0))

            fake_quant = _FakeKernel(lambda *a, **kw: None, launches)
            fake_quant.__name__ = "_per_token_quant_int8"
            fake_mm_mod = types.ModuleType("hcu_adapter.kernels.int8_scaled_mm_cpp")
            fake_mm_mod.try_scaled_mm = lambda a, w_g, sa, sw_g: _FakeCudaProxy(
                (a.shape[0], w_g.shape[0]), torch_mod.bfloat16
            )
            sys.modules["hcu_adapter.kernels.int8_scaled_mm_cpp"] = fake_mm_mod

            w = _FakeCudaProxy((8192, 4096), torch_mod.int8)
            s = _FakeCudaProxy((8192, 1), torch_mod.float32)

            with _patched_attrs(
                mod, _supported_device=lambda idx: True, _quantizer=lambda: fake_quant
            ), _patched_attrs(torch_mod, empty=fake_empty):
                with _patched_env(HCU_DSV41_WOA_PREFILL_IMPL="baseline"):
                    x_4k = _FakeCudaProxy((4096, 8, 4096), torch_mod.bfloat16)
                    out = mod.try_grouped_projection(x_4k, w, s)
                    self.assertEqual(out.shape, (4096, 8, 1024))
                    self.assertEqual([item[0] for item in launches], ["_per_token_quant_int8", "_grouped_int8"])
                    self.assertEqual(launches[0][2][4], 4160)
                    self.assertEqual(launches[1][2][6:], (4160, 8, 1024, 4096, 128, 256, 64))

                    launches.clear()
                    q_base, s_base = mod.try_grouped_projection_quantized(x_4k, w, s)
                    self.assertEqual(q_base.shape, (4096, 8192))
                    self.assertEqual(q_base.dtype, torch_mod.int8)
                    self.assertEqual(s_base.shape, (4096, 1))
                    self.assertEqual(s_base.dtype, torch_mod.float32)
                    self.assertEqual(
                        [item[0] for item in launches],
                        ["_per_token_quant_int8", "_grouped_int8", "_quant_bf16_8192_int8"],
                    )

                launches.clear()
                q_a, s_a = mod.try_grouped_projection_quantized(
                    _FakeCudaProxy((512, 8, 4096), torch_mod.bfloat16), w, s, impl="scheme_a"
                )
                self.assertEqual(q_a.shape, (512, 8192))
                self.assertEqual(s_a.shape, (512, 1))
                self.assertEqual(
                    [item[0] for item in launches],
                    ["_quant_group_major_int8", "_interleave_quant_8_groups_int8"],
                )

                launches.clear()
                q_b, s_b = mod.try_grouped_projection_quantized(
                    _FakeCudaProxy((512, 8, 4096), torch_mod.bfloat16), w, s, impl="scheme_b"
                )
                self.assertEqual(q_b.shape, (512, 8192))
                self.assertEqual(s_b.shape, (512, 1))
                self.assertEqual(
                    [item[0] for item in launches],
                    ["_quant_group_major_int8", "_grouped_int8_prefill", "_quant_bf16_8192_int8"],
                )


if __name__ == "__main__":
    unittest.main()
