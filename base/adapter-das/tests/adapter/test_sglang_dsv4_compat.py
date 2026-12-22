# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import sys
from pathlib import Path
from textwrap import indent
from types import ModuleType
from unittest.mock import Mock

import pytest

from hcu_adapter.bridges import sglang_dsv4_quant, sglang_swiglu_clamp
from hcu_adapter.features.dsv4 import dsv4_rope_fp_fusion

ROOT = Path(__file__).resolve().parents[2]
MOE = "sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe"
LEGACY_CLAMP = "sglang.kernels.ops.moe.dsv4"
ACTIVATION_CLAMP = "sglang.kernels.ops.activation.silu_and_mul_clamp"
ROPE = "sglang.kernels.ops.attention.dsv4"
MOE_SOURCE = """\
def _fused_moe_kernel_sequence(intermediate_cache1, intermediate_cache2, limit):
    N = 8
    swiglu_limit_for_silu_and_mul_clamp = swiglu_limit_for_triton = limit
    use_fp8_w8a8, block_shape, hooks, a2_scale = True, (128, 128), None, None
    if limit:
        if limit:
            assert _is_cuda or _is_xpu, ("CUDA/XPU only")
            if limit:
                if swiglu_limit_for_silu_and_mul_clamp is not None:
{clamp_import}

                    silu_and_mul_clamp(
                        intermediate_cache1.view(-1, N),
                        intermediate_cache2,
                        swiglu_limit_for_silu_and_mul_clamp,
                    )
                else:
                    silu_and_mul(intermediate_cache1.view(-1, N), intermediate_cache2)
            else:
                act_and_mul_triton(
                    intermediate_cache1.view(-1, N),
                    intermediate_cache2,
                    config,
                    topk_ids,
                    expert_ids,
                    down_moe_use_tma,
                    activation,
                    swiglu_limit=swiglu_limit_for_triton,
                )
    return intermediate_cache2, a2_scale
"""


@pytest.fixture
def fake_module(monkeypatch):
    modules = {}

    def create(name):
        if name not in modules:
            module = ModuleType(name)
            module.__path__ = []
            modules[name] = module
            monkeypatch.setitem(sys.modules, name, module)
            parent, _, child = name.rpartition(".")
            if parent:
                setattr(create(parent), child, module)
        return modules[name]

    return create


@pytest.mark.parametrize("clamp_path", (LEGACY_CLAMP, ACTIVATION_CLAMP))
def test_fusion_keeps_the_host_clamp_import_on_a_route_miss(
    fake_module, monkeypatch, tmp_path, clamp_path
):
    fake_module("torch")
    fake_module("triton").jit = lambda fn: fn
    fake_module("triton.language")
    spec = importlib.util.spec_from_file_location(
        "_test_dsv4_silu_fused_quant",
        ROOT / "hcu_adapter/features/dsv4/dsv4_silu_fused_quant.py",
    )
    feature = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(feature)
    monkeypatch.delenv("HCU_SILU_FUSED_QUANT", raising=False)
    provider = fake_module(clamp_path)
    provider.silu_and_mul_clamp = Mock()

    if clamp_path == ACTIVATION_CLAMP:
        clause = f"from {clamp_path} import (\n    silu_and_mul_clamp,\n)"
    else:
        clause = f"from {clamp_path} import silu_and_mul_clamp"
    source = MOE_SOURCE.format(clamp_import=indent(clause, " " * 20))
    file = tmp_path / "fused_moe.py"
    file.write_text(source, encoding="utf-8")
    moe = fake_module(MOE)
    moe.__file__ = str(file)
    moe._is_cuda, moe._is_xpu, moe._is_hip = False, False, True
    exec(compile(source, moe.__file__, "exec"), vars(moe))

    route = Mock(return_value=None)
    monkeypatch.setattr(feature, "_hcu_silu_fused_quant", route)
    feature.install()
    source_tensor, dest = Mock(), object()
    assert moe._fused_moe_kernel_sequence(source_tensor, dest, 10) == (dest, None)
    provider.silu_and_mul_clamp.assert_called_once_with(source_tensor.view.return_value, dest, 10)

    fused = (object(), object())
    route.return_value = fused
    assert moe._fused_moe_kernel_sequence(source_tensor, dest, 10) == fused
    provider.silu_and_mul_clamp.assert_called_once()

    file.write_text(source.replace(clause.splitlines()[0], "import other"), encoding="utf-8")
    with pytest.raises(RuntimeError, match="activation anchors not found exactly once"):
        feature.install()


def test_swiglu_bridge_binds_the_moved_clamp_with_the_host_keyword(
    fake_module, monkeypatch, tmp_path
):
    monkeypatch.delenv("HCU_SWIGLU_CLAMP", raising=False)
    legacy = fake_module(LEGACY_CLAMP)
    current = fake_module(ACTIVATION_CLAMP)
    deep_gemm = fake_module("sglang.srt.layers.moe.moe_runner.deep_gemm")
    current.silu_and_mul_clamp = deep_gemm.silu_and_mul_clamp = Mock()
    implementation = Mock()
    fake_module("sgl_kernel.elementwise").silu_and_mul_clamp = implementation
    moe = fake_module(MOE)
    source = (
        "def _fused_moe_kernel_sequence():\n"
        "    assert _is_cuda or _is_xpu, ('CUDA/XPU only')\n"
    )
    file = tmp_path / "fused_moe.py"
    file.write_text(source, encoding="utf-8")
    moe.__file__ = str(file)
    moe._is_cuda, moe._is_xpu, moe._is_hip = False, False, True
    exec(compile(source, moe.__file__, "exec"), vars(moe))

    sglang_swiglu_clamp.install()
    assert legacy.silu_and_mul_clamp is implementation
    assert deep_gemm.silu_and_mul_clamp is current.silu_and_mul_clamp
    moe._fused_moe_kernel_sequence()
    src, dst = object(), object()
    current.silu_and_mul_clamp(src, dst, swiglu_limit=10)
    implementation.assert_called_once_with(src, dst, 10)


@pytest.mark.parametrize("module", ("norm_rope", "elementwise"))
def test_norm_rope_bridge_routes_the_host_module(fake_module, monkeypatch, module):
    dsv4_features = fake_module("hcu_adapter.features.dsv4")
    for name in ("dsv4_silu_fused_quant", "dsv4_mhc_stats", "dsv4_sparse_triton_gates",
                 "dsv4_rope_fp_fusion"):
        setattr(dsv4_features, name, Mock())
    fake_module("sglang.srt.utils.common")
    if module == "elementwise":
        # When running against sglang v0.5.23/v1.0.0, real norm_rope is already
        # in sys.modules; remove it so the legacy elementwise fallback executes.
        monkeypatch.delitem(sys.modules, f"{ROPE}.norm_rope", raising=False)
    owner = fake_module(f"{ROPE}.{module}")
    owner._is_hip, owner._is_xpu = False, True

    sglang_dsv4_quant.install()

    assert owner._is_hip is True
    assert owner._is_xpu is False
    dsv4_features.dsv4_rope_fp_fusion.install.assert_called_once_with()


ROPE_MODULE = f"{ROPE}.rope"  # v0.5.23 / v1.0.0
ROPE_MODULE_V0522 = "sglang.kernels.ops.attention.deepseek_v4_rope"
ROPE_KERNELS = dsv4_rope_fp_fusion.ROPE_KERNELS
FLAT, BATCHED, CONTIG = ROPE_KERNELS


class FakeKernel:
    """Stand-in for a Triton JITFunction: records every launch's kwargs."""

    def __init__(self):
        self.launches = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.launches.append((grid, args, kwargs))

        return launch


def rope_host(names=ROPE_KERNELS):
    host = ModuleType("host")
    for name in names:
        setattr(host, name, FakeKernel())
    return host


def test_rope_pin_launches_every_kernel_with_fp_fusion_off_and_keeps_the_stock_options():
    host = rope_host()
    kernels = {name: getattr(host, name) for name in (FLAT, BATCHED, CONTIG)}

    assert dsv4_rope_fp_fusion.pin(host) == (FLAT, BATCHED, CONTIG)
    assert getattr(host, dsv4_rope_fp_fusion.FLAG) is True

    getattr(host, FLAT)[(3,)](1, 2, RD=64, num_warps=1)
    # a caller that asks for fusion is overridden: the pin is the contract
    getattr(host, FLAT)[(3,)](1, 2, RD=64, enable_fp_fusion=True)
    getattr(host, CONTIG)[(5,)](0)
    assert kernels[FLAT].launches == [
        ((3,), (1, 2), {"RD": 64, "num_warps": 1, "enable_fp_fusion": False}),
        ((3,), (1, 2), {"RD": 64, "enable_fp_fusion": False}),
    ]
    assert kernels[CONTIG].launches == [((5,), (0,), {"enable_fp_fusion": False})]
    assert kernels[BATCHED].launches == []


def test_rope_pin_is_idempotent_and_pins_only_the_kernels_a_module_has():
    host = rope_host((FLAT, CONTIG))
    assert dsv4_rope_fp_fusion.pin(host) == (FLAT, CONTIG)
    wrappers = (host.apply_rotary_emb_flat_kernel, host.apply_rotary_emb_triton_kernel)

    assert dsv4_rope_fp_fusion.pin(host) == ()
    assert (host.apply_rotary_emb_flat_kernel, host.apply_rotary_emb_triton_kernel) == wrappers
    assert dsv4_rope_fp_fusion.pin(ModuleType("bare")) == ()
    assert getattr(ModuleType("bare"), dsv4_rope_fp_fusion.FLAG, None) is None


@pytest.mark.parametrize("layout", ("v0.5.22", "v0.5.23"))
def test_rope_pin_installs_on_the_module_the_host_version_uses(fake_module, monkeypatch, layout):
    if layout == "v0.5.22":
        # absent module: sys.modules holds None, so import_module names it missing
        monkeypatch.setitem(sys.modules, ROPE_MODULE, None)
        host = fake_module(ROPE_MODULE_V0522)
    else:
        host = fake_module(ROPE_MODULE)
        monkeypatch.setitem(sys.modules, ROPE_MODULE_V0522, None)
    for name in (FLAT, BATCHED, CONTIG):
        setattr(host, name, FakeKernel())

    dsv4_rope_fp_fusion.install()

    for name in (FLAT, BATCHED, CONTIG):
        assert isinstance(getattr(host, name), dsv4_rope_fp_fusion.NoFusionLaunch)
    host.apply_rotary_emb_triton_kernel_batched[(1,)](0)
    assert host.apply_rotary_emb_triton_kernel_batched._kernel.launches == [
        ((1,), (0,), {"enable_fp_fusion": False})
    ]


def test_rope_pin_gate_and_a_broken_host(fake_module, monkeypatch):
    host = fake_module(ROPE_MODULE)
    host.apply_rotary_emb_flat_kernel = kernel = FakeKernel()
    monkeypatch.setitem(sys.modules, ROPE_MODULE_V0522, None)

    monkeypatch.setenv("HCU_DSV4_ROPE_NO_FUSION", "0")
    dsv4_rope_fp_fusion.install()
    assert host.apply_rotary_emb_flat_kernel is kernel

    # gate back on, but the host module's own dependency is broken: do not swallow it
    monkeypatch.delenv("HCU_DSV4_ROPE_NO_FUSION")

    def broken(name):
        raise ModuleNotFoundError("dependency missing", name=f"{name}.dependency")

    monkeypatch.setattr(dsv4_rope_fp_fusion, "import_module", broken)
    with pytest.raises(ModuleNotFoundError):
        dsv4_rope_fp_fusion.install()
