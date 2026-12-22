# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""The GDN prefill bridge hands ``chunk_offsets`` through to the aiter kernel.

sglang v1.0.0 added a caller-built ``chunk_offsets`` to
``chunk_gated_delta_rule_fwd`` (the static per-sequence chunk table of a
CUDA-graph captured prefill). The bridge's replacement for
``chunk_gated_delta_rule_fwd_h`` used to stop at ``track_chunk_idx``, so the
v1.0.0 consumer raised ``TypeError`` before any kernel ran (L1.6 ``hybrid``
on the v1.0.0 tree, 2026-12-03). CPU only; no sglang or aiter import.
"""
import sys
import types
from unittest import mock

import pytest


K = V = 128          # the aiter production shape (K=V=128, BT=64)
H = 4


def _shape(*dims):
    return types.SimpleNamespace(shape=tuple(dims))


def _install(tmp_path, monkeypatch):
    """Install the bridge against fake upstream fla modules and a fake aiter.

    Returns (upstream_calls, aiter_calls, wrapper). The upstream fwd_h keeps
    the real parameter list of all three releases, including the trailing
    ``chunk_offsets``.
    """
    upstream_calls, aiter_calls = [], []

    def upstream_fwd_h(k, w, u, g=None, gk=None, initial_state=None,
                       initial_state_indices=None, save_new_value=True,
                       cu_seqlens=None, chunk_indices=None, use_exp2=False,
                       inplace_update=True, track_state=None,
                       track_chunk_idx=None, chunk_offsets=None):
        upstream_calls.append(dict(locals()))
        return "upstream", None

    def prepare_chunk_indices(cu_seqlens, chunk_size):
        return "chunk_indices(%d)" % chunk_size

    index_mod = types.ModuleType("sglang.kernels.ops.attention.fla.index")
    index_mod.prepare_chunk_indices = prepare_chunk_indices
    chunk_delta_h = types.ModuleType(
        "sglang.kernels.ops.attention.fla.chunk_delta_h")
    chunk_delta_h.chunk_gated_delta_rule_fwd_h = upstream_fwd_h
    chunk_mod = types.ModuleType("sglang.kernels.ops.attention.fla.chunk")

    def aiter_fwd_h(**kwargs):
        aiter_calls.append(kwargs)
        return "aiter", None

    aiter_fla = types.ModuleType("aiter.ops.fla")
    aiter_fla.chunk_gated_delta_rule_fwd_sglang_hip_blockdim64 = aiter_fwd_h

    # "from sglang.kernels.ops.attention.fla import chunk_delta_h" resolves
    # every parent package first; give each one a namespace module.
    packages = [
        "sglang", "sglang.kernels", "sglang.kernels.ops",
        "sglang.kernels.ops.attention", "sglang.kernels.ops.attention.fla",
        "aiter", "aiter.ops",
    ]
    for name in packages:
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    for name, mod in [
        ("sglang.kernels.ops.attention.fla.index", index_mod),
        ("sglang.kernels.ops.attention.fla.chunk_delta_h", chunk_delta_h),
        ("sglang.kernels.ops.attention.fla.chunk", chunk_mod),
        ("aiter.ops.fla", aiter_fla),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)

    from hcu_adapter.features.gdn import gdn_aiter

    registry = types.SimpleNamespace(
        register=mock.Mock(), MECH_REBIND="rebind")
    gdn_aiter._install_fwd_h_aiter(registry)
    return upstream_calls, aiter_calls, chunk_delta_h.chunk_gated_delta_rule_fwd_h


def _inputs(**overrides):
    base = dict(
        k=_shape(2, 128, H, K), w=_shape(2, 128, H, K), u=_shape(2, 128, H, V),
        g=_shape(2, 128, H), cu_seqlens="cu", chunk_indices="indices",
        initial_state=None, initial_state_indices=None,
    )
    base.update(overrides)
    return base


def test_chunk_offsets_reaches_the_aiter_kernel(tmp_path, monkeypatch):
    # A captured prefill passes its static table; dropping it makes the
    # kernel rebuild one from cu_seqlens and replay capture-time values.
    _, aiter_calls, fwd_h = _install(tmp_path, monkeypatch)
    out = fwd_h(**_inputs(chunk_offsets="offsets"))
    assert out == ("aiter", None)
    assert len(aiter_calls) == 1
    assert aiter_calls[0]["chunk_offsets"] == "offsets"


def test_eager_call_still_leaves_chunk_offsets_unset(tmp_path, monkeypatch):
    # An eager caller passes nothing; the kernel then derives the table
    # exactly as upstream does. Behaviour is unchanged on every release.
    _, aiter_calls, fwd_h = _install(tmp_path, monkeypatch)
    fwd_h(**_inputs())
    assert aiter_calls[0]["chunk_offsets"] is None


@pytest.mark.parametrize("gate", [
    {"gk": _shape(2, 128, H, K)},                       # per-channel decay
    {"track_state": "state", "track_chunk_idx": "idx"},  # state snapshots
    {"use_exp2": True},                                 # exp2 scalar decay
    {"k": _shape(2, 128, H, 64), "w": _shape(2, 128, H, 64)},  # off-shape
])
def test_fallbacks_keep_chunk_offsets(tmp_path, monkeypatch, gate):
    # The upstream triton kernel has the parameter on every release; a
    # fallback that dropped it would fail the same way the bridge did.
    upstream_calls, aiter_calls, fwd_h = _install(tmp_path, monkeypatch)
    out = fwd_h(**_inputs(chunk_offsets="offsets", **gate))
    assert out == ("upstream", None)
    assert aiter_calls == []
    assert len(upstream_calls) == 1
    assert upstream_calls[0]["chunk_offsets"] == "offsets"
    # The rest of the call is forwarded intact, by keyword.
    call = upstream_calls[0]
    assert call["cu_seqlens"] == "cu" and call["chunk_indices"] == "indices"
    assert call["g"] is not None and call["inplace_update"] is True
    for key, value in gate.items():
        assert call[key] is value


def test_bridge_is_bound_in_both_fl_modules(tmp_path, monkeypatch):
    # chunk.py binds fwd_h at import time; the bridge rebinds it there too.
    _, _, fwd_h = _install(tmp_path, monkeypatch)
    import sglang.kernels.ops.attention.fla.chunk as chunk_mod
    assert chunk_mod.chunk_gated_delta_rule_fwd_h is fwd_h
