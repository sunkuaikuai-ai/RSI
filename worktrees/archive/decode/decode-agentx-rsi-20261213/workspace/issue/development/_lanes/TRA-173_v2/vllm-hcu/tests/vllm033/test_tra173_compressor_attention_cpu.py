# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU contract tests for DeepSeek-V4 PCP prefill compressor routing (TRA-173 v2)."""

from __future__ import annotations

import ast
from contextlib import contextmanager
import importlib.util
from pathlib import Path
import sys
import types
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
PATCH_PATH = (
    REPO_ROOT
    / "vllm_hcu"
    / "patch"
    / "worker"
    / "core_fix"
    / "patch_deepseek_v4_attention.py"
)


class _FakeTensor:
    def __init__(self, shape, dtype="bf16", device="cuda", contiguous=True):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = types.SimpleNamespace(type=device, index=0)
        self.is_cuda = device == "cuda"
        self._contiguous = contiguous

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def T(self) -> "_FakeTensor":
        return _FakeTensor(
            (self.shape[1], self.shape[0]),
            dtype=self.dtype,
            device=self.device.type,
            contiguous=False,
        )

    def is_contiguous(self) -> bool:
        return self._contiguous

    def stride(self, dim: int | None = None):
        s = (self.shape[1], 1) if self.ndim == 2 else (1,)
        return s if dim is None else s[dim]


class _NoOpGrad:
    def __call__(self, fn):
        return fn

    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False


def _pkg(name: str) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__path__ = []
    return mod


def _load_patch_with_stubs(triton_mod_impl=None, *, fail_triton_import: bool = False):
    saved_modules = sys.modules.copy()
    calls: list[tuple] = []

    torch_mod = types.ModuleType("torch")
    torch_mod.Tensor = _FakeTensor
    torch_mod.bfloat16 = "bf16"
    torch_mod.float32 = "fp32"
    torch_mod.uint8 = "uint8"
    torch_mod.int32 = "int32"
    torch_mod.int64 = "int64"
    torch_mod.version = types.SimpleNamespace(hip="6.2.0")
    torch_mod.no_grad = lambda: _NoOpGrad()
    torch_mod.nn = types.SimpleNamespace(Module=object, Parameter=object)
    torch_mod.is_grad_enabled = lambda: False
    torch_mod.is_autocast_enabled = lambda *args: False
    torch_mod.empty = lambda shape, **kw: _FakeTensor(
        shape, dtype=kw.get("dtype", "fp32")
    )

    def _fake_mm(x, rhs, out_dtype=None):
        calls.append(("torch.mm", x.shape, rhs.shape, out_dtype))
        return _FakeTensor((x.shape[0], rhs.shape[1]), dtype="fp32")

    def _fake_hcu_linear(x, nt):
        calls.append(("hcu_linear_bf16_fp32", x.shape, nt.shape))
        return _FakeTensor((x.shape[0], nt.shape[0]), dtype="fp32")

    torch_mod.mm = _fake_mm
    torch_mod.cuda = types.SimpleNamespace(
        get_device_properties=lambda _idx: types.SimpleNamespace(
            gcnArchName="gfx938:sramecc+:xnack-"
        )
    )
    torch_mod.ops = types.SimpleNamespace(
        vllm=types.SimpleNamespace(hcu_linear_bf16_fp32=_fake_hcu_linear)
    )

    class _DeepseekV4Attention:
        def __init__(
            self,
            vllm_config,
            prefix,
            topk_indices_buffer=None,
            aux_stream_list=None,
        ):
            pass

        def forward(self, positions, hidden_states, llama_4_scaling=None):
            pass

        def _run_parallel_input_projections(self, hidden_states):
            raise NotImplementedError

        def _fused_qnorm_rope_kv_insert(self, q, kv, positions, attn_metadata):
            pass

    def _execute_in_parallel(primary_fn, aux_fns, *args, **kwargs):
        primary = primary_fn()
        aux = [fn() if fn is not None else None for fn in aux_fns]
        return primary, aux

    fake_attention_mod = types.ModuleType("vllm.models.deepseek_v4.attention")
    fake_attention_mod.DeepseekV4Attention = _DeepseekV4Attention
    fake_attention_mod.execute_in_parallel = _execute_in_parallel
    fake_attention_mod.envs = types.SimpleNamespace(
        VLLM_MULTI_STREAM_GEMM_TOKEN_THRESHOLD=256
    )

    common_mod = types.ModuleType("vllm_hcu.patch.worker.core_fix._common")

    class PatchCompatibilityError(RuntimeError):
        pass

    common_mod.PatchCompatibilityError = PatchCompatibilityError
    common_mod.load_exact_module = lambda *args, **kwargs: fake_attention_mod
    common_mod.require_callable = lambda obj, attr, sym: getattr(obj, attr)
    common_mod.require_class = lambda mod, name, sym: getattr(mod, name)
    common_mod.require_exact_signature = lambda *args, **kwargs: None

    stubs = {
        "torch": torch_mod,
        "vllm_hcu": _pkg("vllm_hcu"),
        "vllm_hcu.platforms": _pkg("vllm_hcu.platforms"),
        "vllm_hcu.platforms.envs": types.SimpleNamespace(
            VLLM_MULTI_STREAM_GEMM_TOKEN_THRESHOLD=256,
            custom_ops_enabled=lambda: True,
            VLLM_HCU_COMPRESSOR_GEMM_BACKEND="blaslt",
        ),
        "vllm_hcu.platforms.hcu": types.SimpleNamespace(on_gfx938=lambda: True),
        "vllm_hcu.utils": _pkg("vllm_hcu.utils"),
        "vllm_hcu.utils.bf16_fp32_gemm": types.ModuleType(
            "vllm_hcu.utils.bf16_fp32_gemm"
        ),
        "vllm_hcu.patch": _pkg("vllm_hcu.patch"),
        "vllm_hcu.patch.worker": _pkg("vllm_hcu.patch.worker"),
        "vllm_hcu.patch.worker.core_fix": _pkg("vllm_hcu.patch.worker.core_fix"),
        "vllm_hcu.patch.worker.core_fix._common": common_mod,
    }

    if fail_triton_import:
        hcu_adapter_pkg = _pkg("hcu_adapter")
        hcu_kernels_pkg = _pkg("hcu_adapter.kernels")
        stubs["hcu_adapter"] = hcu_adapter_pkg
        stubs["hcu_adapter.kernels"] = hcu_kernels_pkg
    else:
        hcu_adapter_pkg = _pkg("hcu_adapter")
        hcu_kernels_pkg = _pkg("hcu_adapter.kernels")
        if triton_mod_impl is None:
            triton_mod_impl = types.ModuleType(
                "hcu_adapter.kernels.compressor_gemm_triton"
            )

            def _supported(x, w):
                ok = (
                    0 < x.shape[0] <= 32768
                    and x.shape[1] == 5120
                    and w.shape[1] == 5120
                    and w.shape[0] in (512, 1024)
                    and x.is_contiguous()
                    and w.is_contiguous()
                )
                calls.append(("triton.supported", x.shape, w.shape, ok))
                return ok

            def _mm(x, w):
                calls.append(("triton.bf16_to_fp32_mm", x.shape, w.shape))
                return _FakeTensor((x.shape[0], w.shape[0]), dtype="fp32")

            triton_mod_impl.supported = _supported
            triton_mod_impl.bf16_to_fp32_mm = _mm
        hcu_kernels_pkg.compressor_gemm_triton = triton_mod_impl
        stubs["hcu_adapter"] = hcu_adapter_pkg
        stubs["hcu_adapter.kernels"] = hcu_kernels_pkg
        stubs["hcu_adapter.kernels.compressor_gemm_triton"] = triton_mod_impl

    @contextmanager
    def _ctx():
        # Block real sys.path lookup for hcu_adapter when simulating ImportError.
        saved_meta = list(sys.meta_path)
        try:
            for k in list(sys.modules):
                if k == "hcu_adapter" or k.startswith("hcu_adapter."):
                    sys.modules.pop(k, None)
            sys.modules.update(stubs)
            if fail_triton_import:
                sys.modules["hcu_adapter.kernels.compressor_gemm_triton"] = None  # type: ignore[assignment]
            spec = importlib.util.spec_from_file_location(
                "vllm_hcu.patch.worker.core_fix.patch_deepseek_v4_attention",
                str(PATCH_PATH),
            )
            assert spec is not None and spec.loader is not None
            patch_mod = importlib.util.module_from_spec(spec)
            sys.modules[
                "vllm_hcu.patch.worker.core_fix.patch_deepseek_v4_attention"
            ] = patch_mod
            spec.loader.exec_module(patch_mod)
            yield patch_mod, fake_attention_mod, calls, torch_mod
        finally:
            sys.meta_path[:] = saved_meta
            sys.modules.clear()
            sys.modules.update(saved_modules)

    return _ctx()


class TestTra173CompressorAttentionCpu(unittest.TestCase):
    def test_compressor_mm_nt_routes_to_compressor_gemm_triton(self):
        with _load_patch_with_stubs() as (patch_mod, _attn_mod, calls, _torch):
            for m, n in ((4096, 1024), (4096, 512), (64, 1024), (32768, 1024)):
                calls.clear()
                x = _FakeTensor((m, 5120))
                linear = types.SimpleNamespace(weight=_FakeTensor((n, 5120)))
                out = patch_mod._compressor_mm(x, linear)
                self.assertEqual(out.shape, (m, n))
                self.assertEqual(
                    calls,
                    [
                        ("triton.supported", (m, 5120), (n, 5120), True),
                        ("triton.bf16_to_fp32_mm", (m, 5120), (n, 5120)),
                    ],
                )

    def test_compressor_mm_nn_layout_uses_torch_mm(self):
        with _load_patch_with_stubs() as (patch_mod, _attn_mod, calls, torch_mod):
            x = _FakeTensor((4096, 5120))
            linear = types.SimpleNamespace(weight=_FakeTensor((5120, 1024)))
            out = patch_mod._compressor_mm(x, linear)
            self.assertEqual(out.shape, (4096, 1024))
            self.assertEqual(
                calls,
                [("torch.mm", (4096, 5120), (5120, 1024), torch_mod.float32)],
            )

    def test_compressor_mm_nt_buffer_uses_hcu_linear(self):
        with _load_patch_with_stubs() as (patch_mod, _attn_mod, calls, _torch):
            x = _FakeTensor((4096, 5120))
            linear = types.SimpleNamespace(
                weight=_FakeTensor((5120, 1024)),
                _vllm_hcu_compressor_nt_weight=_FakeTensor((1024, 5120)),
            )
            out = patch_mod._compressor_mm(x, linear)
            self.assertEqual(out.shape, (4096, 1024))
            self.assertEqual(
                calls,
                [("hcu_linear_bf16_fp32", (4096, 5120), (1024, 5120))],
            )

    def test_compressor_mm_fallbacks_import_error_and_unsupported(self):
        with _load_patch_with_stubs(fail_triton_import=True) as (
            patch_mod,
            _attn_mod,
            calls,
            torch_mod,
        ):
            x = _FakeTensor((4096, 5120))
            linear = types.SimpleNamespace(weight=_FakeTensor((1024, 5120)))
            out = patch_mod._compressor_mm(x, linear)
            self.assertEqual(out.shape, (4096, 1024))
            self.assertEqual(
                calls,
                [("torch.mm", (4096, 5120), (5120, 1024), torch_mod.float32)],
            )

        with _load_patch_with_stubs() as (patch_mod, _attn_mod, calls, torch_mod):
            for x_shape, w_shape, contig in (
                ((32769, 5120), (1024, 5120), True),
                ((4096, 5120), (768, 5120), True),
                ((4096, 5120), (1024, 5120), False),
            ):
                calls.clear()
                x = _FakeTensor(x_shape, contiguous=contig)
                linear = types.SimpleNamespace(weight=_FakeTensor(w_shape))
                out = patch_mod._compressor_mm(x, linear)
                self.assertEqual(out.shape, (x_shape[0], w_shape[0]))
                self.assertEqual(
                    calls,
                    [
                        ("triton.supported", x_shape, w_shape, False),
                        (
                            "torch.mm",
                            x_shape,
                            (w_shape[1], w_shape[0]),
                            torch_mod.float32,
                        ),
                    ],
                )

    def test_hcu_run_parallel_input_projections_dispatches_both_compressors(self):
        with _load_patch_with_stubs() as (patch_mod, attn_mod, calls, _torch):
            self.assertTrue(patch_mod.apply_to_module(attn_mod))
            cls = attn_mod.DeepseekV4Attention
            attn = cls.__new__(cls)
            attn.aux_stream_list = None
            attn.ln_events = [None, None, None, None]
            attn._fused_wqa_wkv_gemm = lambda h: (
                calls.append(("fused_wqa_wkv", h.shape)),
                "QR_KV",
            )[1]
            attn.compressor = types.SimpleNamespace(
                fused_wkv_wgate=types.SimpleNamespace(weight=_FakeTensor((1024, 5120)))
            )
            attn.indexer = types.SimpleNamespace(
                weights_proj=lambda h: (
                    calls.append(("weights_proj", h.shape)),
                    ("W_PROJ", None),
                )[1],
                compressor=types.SimpleNamespace(
                    fused_wkv_wgate=types.SimpleNamespace(weight=_FakeTensor((512, 5120)))
                ),
            )

            qr_kv, kv_score, idx_kv_score, idx_w = attn._run_parallel_input_projections(
                _FakeTensor((4096, 5120))
            )
            self.assertEqual(qr_kv, "QR_KV")
            self.assertEqual(kv_score.shape, (4096, 1024))
            self.assertEqual(idx_kv_score.shape, (4096, 512))
            self.assertEqual(idx_w, "W_PROJ")
            self.assertFalse(any(c[0] == "torch.mm" for c in calls))
            self.assertEqual(
                [c for c in calls if c[0] == "triton.bf16_to_fp32_mm"],
                [
                    ("triton.bf16_to_fp32_mm", (4096, 5120), (1024, 5120)),
                    ("triton.bf16_to_fp32_mm", (4096, 5120), (512, 5120)),
                ],
            )

    def test_hot_swap_prebound_method_and_ast_single_function_scope(self):
        tree = ast.parse(PATCH_PATH.read_text(encoding="utf-8"))
        compressor_mm_nodes = [
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "_compressor_mm"
        ]
        self.assertEqual(len(compressor_mm_nodes), 1)
        fn_node = compressor_mm_nodes[0]
        nested = [
            type(child).__name__
            for child in ast.walk(fn_node)
            if child is not fn_node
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
        self.assertEqual(nested, [])

        with _load_patch_with_stubs() as (patch_mod, attn_mod, calls, torch_mod):
            self.assertTrue(patch_mod.apply_to_module(attn_mod))
            cls = attn_mod.DeepseekV4Attention
            prebound = cls.__dict__["_run_parallel_input_projections"]
            attn = cls.__new__(cls)
            attn.aux_stream_list = None
            attn.ln_events = [None, None, None, None]
            attn._fused_wqa_wkv_gemm = lambda _h: "QR_KV"
            attn.compressor = types.SimpleNamespace(
                fused_wkv_wgate=types.SimpleNamespace(weight=_FakeTensor((1024, 5120)))
            )
            attn.indexer = None

            # Emulate pre-swap baseline behavior with 0 free vars (global lookup).
            legacy_src = (
                "def _legacy_compressor_mm(hidden_states, linear):\n"
                "    weight = linear.weight\n"
                "    nt = getattr(linear, _COMPRESSOR_NT_BUFFER, None)\n"
                "    if nt is not None:\n"
                "        return torch.ops.vllm.hcu_linear_bf16_fp32(hidden_states, nt)\n"
                "    nn_layout = weight.shape[0] == hidden_states.shape[-1]\n"
                "    rhs = weight if nn_layout else weight.T\n"
                "    return torch.mm(hidden_states, rhs, out_dtype=torch.float32)\n"
            )
            legacy_ns: dict[str, object] = {}
            exec(compile(legacy_src, "<legacy>", "exec"), legacy_ns)
            legacy_fn = legacy_ns["_legacy_compressor_mm"]
            assert isinstance(legacy_fn, types.FunctionType)

            new_code = patch_mod._compressor_mm.__code__
            try:
                patch_mod._compressor_mm.__code__ = legacy_fn.__code__
                prebound(attn, _FakeTensor((4096, 5120)))
                self.assertEqual([c[0] for c in calls], ["torch.mm"])

                # Hot-swap _compressor_mm.__code__ in place; prebound method must switch immediately.
                calls.clear()
                patch_mod._compressor_mm.__code__ = new_code
                prebound(attn, _FakeTensor((4096, 5120)))
                self.assertEqual(
                    [c[0] for c in calls],
                    ["triton.supported", "triton.bf16_to_fp32_mm"],
                )
            finally:
                patch_mod._compressor_mm.__code__ = new_code


if __name__ == "__main__":
    unittest.main()
