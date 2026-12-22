# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks for eager PCP KV prefetch and the query projection join."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hcu_adapter.kernels import pcp_fork

torch = pytest.importorskip("torch")


class Stream:
    def __init__(self, name, calls):
        self.name = name
        self.calls = calls

    def wait_stream(self, other):
        self.calls.append((self.name, "wait", other.name))


def mock_streams(monkeypatch, calls):
    compute = Stream("compute", calls)
    comm = Stream("comm", calls)

    @contextmanager
    def on_stream(stream):
        calls.append(("enter", stream.name))
        yield

    monkeypatch.setattr(torch.cuda, "current_stream", lambda *args: compute)
    monkeypatch.setattr(torch.cuda, "stream", on_stream)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    return comm


@pytest.mark.parametrize("use_q_rope", [False, True])
@pytest.mark.parametrize("use_pynccl", [False, True])
def test_pcp_gather_joins_after_q_projection(monkeypatch, use_q_rope, use_pynccl):
    calls = []
    comm = mock_streams(monkeypatch, calls)
    # Platform discovery reads the arch even though this test uses CPU doubles.
    with patch.object(torch.cuda, "get_device_properties",
                      return_value=SimpleNamespace(gcnArchName="gfx938")):
        attention = pytest.importorskip("vllm.models.deepseek_v41.attention")
        distributed = pytest.importorskip("vllm.distributed")
        cls = pcp_fork.build_classes()["attention"]
    layer = cls.__new__(cls)
    torch.nn.Module.__init__(layer)
    layer.use_pcp = True
    layer._initialize_q_rope = None
    layer._prepare_q_rope = (
        (lambda *args: lambda: calls.append("q_rope")) if use_q_rope else None
    )
    layer._pcp_kv_allgather_stream = lambda: comm
    layer.kv_mxfp8 = False
    layer.kv_cache_torch_dtype = torch.uint8
    layer.n_local_heads = layer.padded_heads = 2
    layer.rope_head_dim, layer.eps = 64, 1e-6
    layer.rotary_emb = SimpleNamespace(cos_sin_cache=object(), is_neox_style=False)
    swa = SimpleNamespace(
        cache_slot_mapping=object(), cache_positions=object(), block_size=32,
        slot_mapping=torch.arange(2), num_prefill_tokens=2, num_decode_tokens=0,
    )
    metadata = {"swa": swa}
    cache = torch.zeros((2, 32, 584), dtype=torch.uint8)
    layer.swa_cache_layer = SimpleNamespace(prefix="swa", kv_cache=cache)
    source = SimpleNamespace(is_cuda=True, device="cuda",
                             record_stream=lambda stream: None)
    source.contiguous = lambda: source
    source.shape = (2, 512)
    gathered = SimpleNamespace(record_stream=lambda stream: calls.append(("record", stream.name)))

    def allocate(shape):
        assert shape == (16, 512)
        return gathered

    source.new_empty = allocate

    def gather_direct(out, kv, *, stream):
        assert out is gathered and kv is source and stream is comm
        calls.append("pynccl_allgather")

    def gather(kv, *, dim):
        assert kv is source and dim == 0
        calls.append("allgather")
        return gathered

    def native_prepare(self, states, qr, kv, scale, score, weights, pos, out):
        calls.append("wq_b")
        self._fused_qnorm_rope_kv_insert(object(), kv, pos, metadata)

    def insert(rows, destination, slots, positions, *args):
        assert rows is gathered and destination is cache
        assert slots is swa.cache_slot_mapping and positions is swa.cache_positions
        calls.append("insert")

    def prepare_query(q, kv, destination, slots, *args):
        assert kv is source and slots.numel() == 0
        assert destination.data_ptr() == cache.data_ptr()
        calls.append("query")
        return q

    communicator = SimpleNamespace(pynccl_comm=SimpleNamespace(
        disabled=False, all_gather=gather_direct,
    )) if use_pynccl else None
    group = SimpleNamespace(all_gather=gather, world_size=8, device_communicator=communicator)
    monkeypatch.setattr(distributed, "get_pcp_group", lambda: group)
    monkeypatch.setattr(pcp_fork, "_forward_context", lambda: SimpleNamespace(attn_metadata=metadata))
    monkeypatch.setattr(attention.DeepseekV4Attention, "_prepare_and_attn", native_prepare)
    monkeypatch.setattr(torch.ops._C, "fused_deepseek_v4_kv_rope_insert", insert, raising=False)
    monkeypatch.setattr(torch.ops._C, "fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert",
                        prepare_query, raising=False)
    layer._prepare_and_attn(None, None, source, None, None, None, None, None)
    assert calls == [
        ("comm", "wait", "compute"), ("enter", "comm"),
        "pynccl_allgather" if use_pynccl else "allgather",
        "wq_b", ("compute", "wait", "comm"), ("record", "compute"), "insert",
        "q_rope" if use_q_rope else "query",
    ]
    assert pcp_fork._pending_pcp_kv.get() is None


def test_fused_qnorm_rope_kv_insert_rejects_copied_non_owner_metadata(monkeypatch):
    import copy

    with patch.object(
        torch.cuda, "get_device_properties",
        return_value=SimpleNamespace(gcnArchName="gfx938"),
    ):
        cls = pcp_fork.build_classes()["attention"]

    layer = cls.__new__(cls)
    torch.nn.Module.__init__(layer)
    layer.swa_cache_layer = SimpleNamespace(
        prefix="layer.swa", kv_cache=torch.zeros(1, 64, 584, dtype=torch.uint8))
    layer.rotary_emb = SimpleNamespace(is_neox_style=False, cos_sin_cache=torch.ones(257, 64))
    layer.use_pcp = True
    layer.kv_mxfp8 = False
    layer.kv_cache_torch_dtype = torch.uint8
    layer.n_local_heads = layer.padded_heads = 64
    layer.rope_head_dim = 64
    layer._initialize_q_rope = None

    calls = []
    short_extend_calls = []

    def fake_prepare(q, positions, cos_sin):
        return lambda *a, **kw: calls.append("rotate")

    fake_prepare.short_extend = lambda q, positions, cos_sin: short_extend_calls.append(q.shape[0])
    layer._prepare_q_rope = fake_prepare
    layer._pcp_short_extends_are_prefill = lambda meta: True
    layer._packed_query = lambda tensor, *args: calls.append(("tile", tensor.shape[0])) or tensor

    from vllm import distributed
    monkeypatch.setattr(cls, "accepts_unnormed_unroped_query", property(lambda self: False))
    monkeypatch.setattr(distributed, "get_pcp_group", lambda: SimpleNamespace(
        all_gather=lambda tensor, dim: calls.append("gather") or tensor))
    monkeypatch.setattr(torch.ops._C, "fused_deepseek_v4_kv_rope_insert",
                        lambda *args: calls.append("insert"), raising=False)
    monkeypatch.setattr(
        cls.__mro__[1],
        "_fused_qnorm_rope_kv_insert",
        lambda self, q, kv, positions, meta: (calls.append("native"), q)[1],
    )

    pos = torch.arange(257)
    swa = SimpleNamespace(
        num_prefill_tokens=200,
        num_decode_tokens=6,
        cache_slot_mapping=pos,
        cache_positions=pos,
        block_size=64,
    )
    active_meta = {"layer.swa": swa}
    copied_meta = copy.copy(active_meta)
    copied_meta["layer.swa"] = copy.copy(swa)
    monkeypatch.setattr(
        pcp_fork, "_forward_context_resolver",
        lambda: SimpleNamespace(attn_metadata=active_meta),
    )

    q = torch.zeros(257, 64, 512, dtype=torch.bfloat16)
    kv = torch.zeros(257, 512, dtype=torch.bfloat16)

    assert layer._fused_qnorm_rope_kv_insert(q, kv, pos, copied_meta) is q
    assert calls == ["native"]
    assert short_extend_calls == []

    calls.clear()
    assert layer._fused_qnorm_rope_kv_insert(q, kv, pos, active_meta) is q
    assert calls == ["gather", "insert"]
    assert short_extend_calls == [257]
