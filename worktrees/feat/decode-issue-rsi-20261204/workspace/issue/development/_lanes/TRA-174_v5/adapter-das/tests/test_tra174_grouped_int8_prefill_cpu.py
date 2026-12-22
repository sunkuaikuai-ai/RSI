# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for TRA-174 grouped WO-A prefill and Decode routing."""
from __future__ import annotations

import ast
from contextlib import contextmanager
import importlib.util
import math
import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch


REPO_ROOT = Path(__file__).resolve().parents[1]
TARGET_FILE = REPO_ROOT / "hcu_adapter" / "kernels" / "dsv41_grouped_int8_triton.py"


class _FakeKernel:
    """Minimal @triton.jit wrapper recording launches on CPU."""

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
    """Fallback torch stub when CPU PyTorch is absent on minimal build hosts."""
    torch_mod = types.ModuleType("torch")
    torch_mod.version = types.SimpleNamespace(hip=None)
    torch_mod.compiler = types.SimpleNamespace(is_compiling=lambda: False)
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
        dev = device if isinstance(device, _FakeDevice) else _FakeDevice("cpu", None)
        return _FakeTensor(shape, dtype, dev)

    cuda_mod = types.SimpleNamespace(
        get_device_properties=lambda index: types.SimpleNamespace(gcnArchName="gfx938:sramecc+:xnack-")
    )
    torch_mod.device = _FakeDevice
    torch_mod.empty = _empty
    torch_mod.cuda = cuda_mod
    return torch_mod


class _FakeCudaProxy:
    """Lightweight CUDA-like tensor proxy for CPU-only execution."""

    def __init__(self, shape, dtype, *, dev_index=0, contiguous=True, is_cuda=True, offset=0):
        self.shape = (shape,) if isinstance(shape, int) else tuple(shape)
        self.dtype = dtype
        self.device = types.SimpleNamespace(type="cuda" if is_cuda else "cpu", index=dev_index)
        self.is_cuda = is_cuda
        self._contiguous = contiguous
        self.ndim = len(self.shape)
        self.offset = offset

    def is_neg(self):
        return False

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
    injected = _build_triton_stub(launches)
    real_torch = True
    try:
        import torch  # noqa: F401
    except ImportError:
        real_torch = False
        injected["torch"] = _build_fake_torch()

    # Always execute this checkout's source, even with a different installed Adapter.
    package = types.ModuleType("_tra174_kernels")
    package.__path__ = [str(TARGET_FILE.parent)]
    injected[package.__name__] = package
    if not TARGET_FILE.with_name("indexer_topk_post_triton.py").is_file():
        injected["_tra174_kernels.indexer_topk_post_triton"] = types.SimpleNamespace(
            _supported_device=lambda index: False
        )
    spec = importlib.util.spec_from_file_location("_tra174_kernels.grouped", TARGET_FILE)
    with patch.dict(sys.modules, injected):
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        yield mod, sys.modules["torch"], launches, real_torch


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


def _quant_group_major_ref(x_rows):
    rows = len(x_rows)
    codes = [[[0] * 4096 for _ in range(rows)] for _ in range(8)]
    scales = [[0.0] * rows for _ in range(8)]
    for m in range(rows):
        for g in range(8):
            vec = x_rows[m][g]
            absmax = max(max(abs(v) for v in vec), 1e-10)
            scales[g][m] = absmax / 127.0
            inv = 127.0 / absmax
            codes[g][m] = [max(-128, min(127, int(round(v * inv)))) for v in vec]
    return codes, scales


def _quant_dynamic_8192_ref(y_rows):
    q_rows = []
    s_rows = []
    for row in y_rows:
        absmax = max((abs(v) for v in row), default=0.0)
        scale = absmax / 127.0
        inv = 0.0 if absmax == 0.0 else 127.0 / absmax
        q_rows.append([max(-128, min(127, int(round(v * inv)))) for v in row])
        s_rows.append(scale)
    return q_rows, s_rows


class TestTra174GroupedInt8PrefillCpu(unittest.TestCase):
    def test_ast_projection_and_threshold_helpers(self):
        src = TARGET_FILE.read_text(encoding="utf-8")
        tree = ast.parse(src)

        top_assigns = [
            node
            for node in tree.body
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign))
        ]
        self.assertEqual(top_assigns, [])

        defs = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
        def_names = [node.name for node in defs]
        self.assertEqual(
            def_names,
            [
                "_fast_in_quant_int8",
                "_grouped_int8_decode_sk1",
                "_grouped_int8_splitk_s1",
                "_grouped_int8_splitk_s2_bf16",
                "_grouped_int8_splitk_s2_quant",
                "_grouped_int8",
                "_quantizer",
                "supports_grouped_projection",
                "try_grouped_projection",
                "_decode_wo_a_eligible",
                "_quant_group_major_int8",
                "_interleave_quant_8_groups_int8",
                "_batched_prefill_quantized",
                "_prefill_scheme_a_quantized",
                "_prefill_min_rows",
                "grouped_projection_quantized",
                "grouped_projection",
            ],
        )

        # Avoid nested code objects (lambdas/genexps/comprehensions) so witness counts stay 1:1.
        nested_code_types = (
            ast.FunctionDef,
            ast.AsyncFunctionDef,
            ast.Lambda,
            ast.GeneratorExp,
            ast.ListComp,
            ast.SetComp,
            ast.DictComp,
        )
        by_name = {node.name: node for node in defs}
        for fn_name in ("_prefill_scheme_a_quantized", "_prefill_min_rows", "grouped_projection_quantized"):
            fn_node = by_name[fn_name]
            inner = [n for n in ast.walk(fn_node) if n is not fn_node and isinstance(n, nested_code_types)]
            self.assertEqual(inner, [], f"Unexpected nested code objects in {fn_name}: {inner}")

        for call in ast.walk(by_name["_quant_group_major_int8"]):
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute):
                if isinstance(call.func.value, ast.Name) and call.func.value.id == "rows":
                    self.fail("_quant_group_major_int8 must not call method on scalar rows")

    def test_decode_path_m1_to_48_unchanged(self):
        with _load_target_module() as (mod, torch_mod, launches, _):
            def fake_empty(shape, *, dtype=None, device=None):
                return _FakeCudaProxy(shape, dtype, dev_index=getattr(device, "index", 0))

            mm_called = []
            fake_mm_mod = types.ModuleType("hcu_adapter.kernels.int8_scaled_mm_cpp")
            fake_mm_mod.try_scaled_mm = lambda *a, **kw: mm_called.append(a)
            sys.modules["hcu_adapter.kernels.int8_scaled_mm_cpp"] = fake_mm_mod

            w = _FakeCudaProxy((8192, 4096), torch_mod.int8)
            s = _FakeCudaProxy((8192, 1), torch_mod.float32)

            with _patched_attrs(mod, _supported_device=lambda idx: True), _patched_attrs(
                torch_mod, empty=fake_empty
            ), _patched_env(HCU_DSV41_WOA_PREFILL_MIN_ROWS=None):
                for m in range(1, 49):
                    exp_bm = 16 if m <= 16 else 32 if m <= 32 else 64
                    launches.clear()
                    res = mod.grouped_projection_quantized(
                        _FakeCudaProxy((m, 8, 4096), torch_mod.bfloat16), w, s
                    )
                    self.assertIsNotNone(res)
                    zq, zs = res
                    self.assertEqual(zq.shape, (m, 8192))
                    self.assertEqual(zs.shape, (m, 1))
                    self.assertEqual(
                        [item[0] for item in launches],
                        ["_fast_in_quant_int8", "_grouped_int8_splitk_s1", "_grouped_int8_splitk_s2_quant"],
                    )
                    self.assertEqual(launches[1][2][7], exp_bm)
                    self.assertEqual(launches[1][2][8:], (128, 256, 2))
                    self.assertEqual(mod._prefill_min_rows.cache_info().misses, 0)
                    self.assertEqual(mm_called, [])

    def test_small_prefill_below_threshold_returns_none(self):
        with _load_target_module() as (mod, torch_mod, launches, _):
            w = _FakeCudaProxy((8192, 4096), torch_mod.int8)
            s = _FakeCudaProxy((8192, 1), torch_mod.float32)
            with _patched_attrs(mod, _supported_device=lambda idx: True), _patched_env(
                HCU_DSV41_WOA_PREFILL_MIN_ROWS=None
            ):
                for m in (0, 49, 127, 128, 256, 257, 1024, 2047):
                    self.assertIsNone(
                        mod.grouped_projection_quantized(
                            _FakeCudaProxy((m, 8, 4096), torch_mod.bfloat16), w, s
                        )
                    )
                self.assertEqual(launches, [])

    def test_batched_hip_uses_one_token_major_gemm_and_existing_epilogue(self):
        from contextlib import nullcontext
        from unittest.mock import Mock
        with _load_target_module() as (mod, _, launches, _):
            torch = _build_fake_torch()
            torch.version.hip = '7'
            torch.cuda.device = lambda device: nullcontext()
            torch.cuda.is_current_stream_capturing = lambda: False
            mod.torch = torch
            mod._supported_device = lambda idx: True
            gemm = Mock()
            provider = types.SimpleNamespace(_native_ops=Mock(return_value=(None, gemm, None)))
            sys.modules['_tra174_kernels.dsv41_int8_cpp'] = provider
            with _patched_env(HCU_DSV41_WOA_PREFILL_MIN_ROWS=None):
                w = _FakeCudaProxy((8192, 4096), torch.int8)
                scale = _FakeCudaProxy((8192, 1), torch.float32)
                for m in (2048, 2049, 4096, 8192):
                    x = _FakeCudaProxy((m, 8, 4096), torch.bfloat16)
                    gemm.reset_mock()
                    launches.clear()
                    q, s = mod.grouped_projection_quantized(x, w, scale)
                    self.assertEqual((q.shape, s.shape), ((m, 8192), (m, 1)))
                    gemm.assert_called_once()
                    codes, weight, acc, *layout = gemm.call_args.args
                    self.assertIs(weight, w)
                    self.assertEqual(layout, [8, 0, False, 0])
                    self.assertEqual((codes.shape, acc.shape), ((m, 8, 4096), (m, 8, 1024)))
                    self.assertEqual([op[0] for op in launches],
                                     ['_fast_in_quant_int8', '_grouped_int8_splitk_s2_quant'])
                    self.assertIs(launches[0][2][1], codes)
                    self.assertIs(launches[1][2][0], acc)
                    self.assertIs(launches[1][2][1], launches[0][2][2])
                    self.assertEqual(launches[1][2][5:], (m, 8, 1024, 1))
                gemm.side_effect = RuntimeError('launch failed')
                with self.assertRaisesRegex(RuntimeError, 'launch failed'):
                    mod.grouped_projection_quantized(x, w, scale)
                provider._native_ops.reset_mock()
                torch.cuda.is_current_stream_capturing = lambda: True
                self.assertIsNone(mod._batched_prefill_quantized(x, w, scale))
                provider._native_ops.assert_not_called()
                torch.cuda.is_current_stream_capturing = lambda: False
                provider._native_ops.return_value = None
                self.assertIsNone(mod._batched_prefill_quantized(x, w, scale))

    def test_large_prefill_calls_scheme_a_quantized(self):
        with _load_target_module() as (mod, torch_mod, launches, _):
            def fake_empty(shape, *, dtype=None, device=None):
                return _FakeCudaProxy(shape, dtype, dev_index=getattr(device, "index", 0))

            recorded = []

            def fake_scaled_mm(a, w_g, sa, sw_g):
                recorded.append((a.shape, a.offset, w_g.shape, w_g.offset, sa.shape, sa.offset, sw_g.shape, sw_g.offset))
                return _FakeCudaProxy((a.shape[0], w_g.shape[0]), torch_mod.bfloat16)

            fake_mm_mod = types.ModuleType("hcu_adapter.kernels.int8_scaled_mm_cpp")
            fake_mm_mod.try_scaled_mm = fake_scaled_mm
            sys.modules["hcu_adapter.kernels.int8_scaled_mm_cpp"] = fake_mm_mod

            w = _FakeCudaProxy((8192, 4096), torch_mod.int8)
            with _patched_attrs(mod, _supported_device=lambda idx: True), _patched_attrs(
                torch_mod, empty=fake_empty
            ), _patched_env(HCU_DSV41_WOA_PREFILL_MIN_ROWS=None):
                for m in (2048, 2049, 4096, 8192):
                    for s_shape in ((8192, 1), (8192,)):
                        launches.clear()
                        recorded.clear()
                        x = _FakeCudaProxy((m, 8, 4096), torch_mod.bfloat16)
                        s = _FakeCudaProxy(s_shape, torch_mod.float32)
                        res = mod.grouped_projection_quantized(x, w, s)
                        self.assertIsNotNone(res)
                        zq, zs = res
                        self.assertEqual(zq.shape, (m, 8192))
                        self.assertEqual(zq.dtype, torch_mod.int8)
                        self.assertEqual(zs.shape, (m, 1))
                        self.assertEqual(zs.dtype, torch_mod.float32)
                        self.assertEqual(
                            [item[0] for item in launches],
                            ["_quant_group_major_int8", "_interleave_quant_8_groups_int8"],
                        )
                        self.assertEqual(launches[0][1], (m * 8,))
                        self.assertEqual(launches[0][2][3:], (m, 8, 4096))
                        self.assertEqual(launches[0][3], {"num_warps": 4, "num_stages": 1})
                        self.assertEqual(launches[1][1], (m,))
                        self.assertEqual(launches[1][2][10], 1024)
                        self.assertEqual(launches[1][3], {"num_warps": 4, "num_stages": 1})
                        self.assertEqual(len(recorded), 8)
                        sw_expected_shape = (1024, 1) if len(s_shape) == 2 else (1024,)
                        for g, call in enumerate(recorded):
                            self.assertEqual(
                                call,
                                (
                                    (m, 4096), g * m * 4096,
                                    (1024, 4096), g * 1024 * 4096,
                                    (m,), g * m,
                                    sw_expected_shape, g * 1024,
                                ),
                            )

    def test_env_override_threshold(self):
        with _load_target_module() as (mod, torch_mod, launches, _):
            def fake_empty(shape, *, dtype=None, device=None):
                return _FakeCudaProxy(shape, dtype, dev_index=getattr(device, "index", 0))

            fake_mm_mod = types.ModuleType("hcu_adapter.kernels.int8_scaled_mm_cpp")
            fake_mm_mod.try_scaled_mm = lambda a, w_g, sa, sw_g: _FakeCudaProxy(
                (a.shape[0], w_g.shape[0]), torch_mod.bfloat16
            )
            sys.modules["hcu_adapter.kernels.int8_scaled_mm_cpp"] = fake_mm_mod

            w = _FakeCudaProxy((8192, 4096), torch_mod.int8)
            s = _FakeCudaProxy((8192, 1), torch_mod.float32)

            with _patched_attrs(mod, _supported_device=lambda idx: True), _patched_attrs(
                torch_mod, empty=fake_empty
            ):
                with _patched_env(HCU_DSV41_WOA_PREFILL_MIN_ROWS="1024"):
                    self.assertIsNone(mod.grouped_projection_quantized(_FakeCudaProxy((512, 8, 4096), torch_mod.bfloat16), w, s))
                    self.assertIsNotNone(mod.grouped_projection_quantized(_FakeCudaProxy((1024, 8, 4096), torch_mod.bfloat16), w, s))
                    self.assertEqual(launches[0][0], "_quant_group_major_int8")
                    # Decode remains Decode even if min_rows < 48.
                    launches.clear()
                    with _patched_env(HCU_DSV41_WOA_PREFILL_MIN_ROWS="16"):
                        self.assertIsNotNone(mod.grouped_projection_quantized(_FakeCudaProxy((32, 8, 4096), torch_mod.bfloat16), w, s))
                        self.assertEqual(launches[0][0], "_fast_in_quant_int8")

                with _patched_env(HCU_DSV41_WOA_PREFILL_MIN_ROWS="8192"):
                    launches.clear()
                    self.assertIsNone(mod.grouped_projection_quantized(_FakeCudaProxy((4096, 8, 4096), torch_mod.bfloat16), w, s))
                    self.assertEqual(launches, [])

    def test_threshold_default_invalid_and_disabled_routes(self):
        with _load_target_module() as (mod, torch_mod, launches, _):
            w = _FakeCudaProxy((8192, 4096), torch_mod.int8)
            s = _FakeCudaProxy((8192, 1), torch_mod.float32)

            def project(m):
                x = _FakeCudaProxy((m, 8, 4096), torch_mod.bfloat16)
                return mod.grouped_projection_quantized(x, w, s)

            with patch.object(mod, '_prefill_scheme_a_quantized', return_value='prefill'), \
                    patch.object(mod, '_supported_device', return_value=True), \
                    patch.object(torch_mod, 'empty', side_effect=lambda shape, **kw: _FakeCudaProxy(shape, kw['dtype'])):
                for raw in (None, '', '2048', ' 2048 '):
                    with _patched_env(HCU_DSV41_WOA_PREFILL_MIN_ROWS=raw):
                        self.assertIsNone(project(2047))
                        self.assertEqual(project(2048), 'prefill')
                for raw in (' ', '2048.0', 'bad', '-1', '2147483648', '9' * 5000):
                    with _patched_env(HCU_DSV41_WOA_PREFILL_MIN_ROWS=raw), self.assertLogs(mod.__name__) as logs:
                        self.assertIsNone(project(49))
                        self.assertIsNone(project(2047))
                        self.assertEqual(project(2048), 'prefill')
                        self.assertEqual(len(logs.records), 1)
                for raw in ('0', 'off', ' FALSE '):
                    with _patched_env(HCU_DSV41_WOA_PREFILL_MIN_ROWS=raw):
                        self.assertIsNone(project(8192))
                        launches.clear()
                        self.assertIsNotNone(project(48))
                        self.assertEqual(launches[-1][0], '_grouped_int8_splitk_s2_quant')
                with _patched_env(HCU_DSV41_WOA_PREFILL_MIN_ROWS='16'):
                    self.assertEqual(project(49), 'prefill')
                    with patch.object(mod, '_supported_device', return_value=False):
                        self.assertIsNone(project(32))

    def test_contract_rejection_and_scaled_mm_fallback(self):
        with _load_target_module() as (mod, torch_mod, launches, real_torch):
            def fake_empty(shape, *, dtype=None, device=None):
                return _FakeCudaProxy(shape, dtype, dev_index=getattr(device, "index", 0))

            w_ok = _FakeCudaProxy((8192, 4096), torch_mod.int8)
            s_ok = _FakeCudaProxy((8192, 1), torch_mod.float32)
            with _patched_attrs(mod, _supported_device=lambda idx: idx == 0), _patched_attrs(
                torch_mod, empty=fake_empty
            ), _patched_env(HCU_DSV41_WOA_PREFILL_MIN_ROWS=None):
                if real_torch:
                    cpu_x = torch_mod.zeros((2048, 8, 4096), dtype=torch_mod.bfloat16)
                    cpu_w = torch_mod.zeros((8192, 4096), dtype=torch_mod.int8)
                    cpu_s = torch_mod.ones((8192, 1), dtype=torch_mod.float32)
                    self.assertIsNone(mod.grouped_projection_quantized(cpu_x, cpu_w, cpu_s))

                bad_inputs = [
                    (_FakeCudaProxy((2048, 8, 4096), torch_mod.bfloat16, is_cuda=False), w_ok, s_ok),
                    (_FakeCudaProxy((2048, 4, 4096), torch_mod.bfloat16), w_ok, s_ok),
                    (_FakeCudaProxy((2048, 8, 4096), torch_mod.bfloat16, contiguous=False), w_ok, s_ok),
                    (_FakeCudaProxy((2048, 8, 4096), torch_mod.float32), w_ok, s_ok),
                    (_FakeCudaProxy((2048, 8, 4096), torch_mod.bfloat16), _FakeCudaProxy((4096, 4096), torch_mod.int8), s_ok),
                    (_FakeCudaProxy((2048, 8, 4096), torch_mod.bfloat16), w_ok, _FakeCudaProxy((8192, 2), torch_mod.float32)),
                    (_FakeCudaProxy((2048, 8, 4096), torch_mod.bfloat16, dev_index=1), w_ok, s_ok),
                ]
                for bx, bw, bs in bad_inputs:
                    self.assertIsNone(mod.grouped_projection_quantized(bx, bw, bs))
                self.assertEqual(launches, [])

                # Missing try_scaled_mm returns None without launching _quant_group_major_int8.
                x_ok = _FakeCudaProxy((4096, 8, 4096), torch_mod.bfloat16)
                broken_mm = types.ModuleType("hcu_adapter.kernels.int8_scaled_mm_cpp")
                broken_mm.try_scaled_mm = None
                sys.modules["hcu_adapter.kernels.int8_scaled_mm_cpp"] = broken_mm
                self.assertIsNone(mod.grouped_projection_quantized(x_ok, w_ok, s_ok))
                self.assertEqual(launches, [])

                # Partial try_scaled_mm returning None on group 4 returns None before interleave.
                calls = {"n": 0}

                def partial_none(a, w_g, sa, sw_g):
                    calls["n"] += 1
                    return None if calls["n"] == 5 else _FakeCudaProxy((a.shape[0], w_g.shape[0]), torch_mod.bfloat16)

                broken_mm.try_scaled_mm = partial_none
                self.assertIsNone(mod.grouped_projection_quantized(x_ok, w_ok, s_ok))
                self.assertEqual(calls['n'], 5)
                self.assertEqual([item[0] for item in launches], ["_quant_group_major_int8"])
                launches.clear()
                broken_mm.try_scaled_mm = lambda *args: None
                self.assertIsNone(mod.grouped_projection_quantized(x_ok, w_ok, s_ok))
                self.assertEqual([item[0] for item in launches], ["_quant_group_major_int8"])
                with patch.object(broken_mm, 'try_scaled_mm', side_effect=RuntimeError('vendor ABI')):
                    with self.assertRaisesRegex(RuntimeError, 'vendor ABI'):
                        mod.grouped_projection_quantized(x_ok, w_ok, s_ok)

    def test_quantize_reference_edge_cases(self):
        zero_row = [[0.0] * 4096 for _ in range(8)]
        floor_row = [[1e-12] + [0.0] * 4095 for _ in range(8)]
        codes, scales = _quant_group_major_ref([zero_row, floor_row])
        self.assertTrue(math.isclose(scales[0][0], 1e-10 / 127.0, rel_tol=1e-12))
        self.assertEqual(codes[0][0], [0] * 4096)
        self.assertEqual(codes[3][1][0], 1)

        q_rows, s_rows = _quant_dynamic_8192_ref([[0.0] * 8192, [float((i % 255) - 127) for i in range(8192)]])
        self.assertEqual(s_rows[0], 0.0)
        self.assertEqual(q_rows[0], [0] * 8192)
        self.assertTrue(math.isclose(s_rows[1], 1.0, rel_tol=1e-12))
        q, scales = _quant_dynamic_8192_ref([[1e-12, -1e-12], [127, 0.5, 1.5, 2.5, -1.5]])
        self.assertEqual(q, [[127, -127], [127, 0, 2, 2, -2]])
        self.assertEqual(scales, [1e-12 / 127, 1.0])


if __name__ == "__main__":
    unittest.main()
