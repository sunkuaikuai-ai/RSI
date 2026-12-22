from types import SimpleNamespace

import pytest
import torch
from hcu_adapter.kernels import pcp_fork
from hcu_vllm_das import pcp_q_rope
from vllm import distributed
from vllm.models.deepseek_v41.amd.rocm import DeepseekV41ROCMAiterMLAAttention


@pytest.mark.parametrize("route", [
    "mixed", "no_provider", "true_decode", "no_plan", "boundary", "padding",
    "unsupported", "replay", "plain", "too_many_rows", "bad_extent",
])
def test_short_extend(monkeypatch, route):
    cls = pcp_fork.build_classes()["attention"]
    layer = cls.__new__(cls)
    torch.nn.Module.__init__(layer)
    count = 256 if route == "boundary" else 257
    query = torch.zeros(count, 64, 512, dtype=torch.bfloat16)
    latent = torch.zeros(count, 512, dtype=query.dtype)
    positions = torch.arange(count)
    calls = []
    layer.swa_cache_layer = SimpleNamespace(prefix="swa", kv_cache=torch.zeros(1, 64, 584, dtype=torch.uint8))
    layer.rotary_emb = SimpleNamespace(is_neox_style=False, cos_sin_cache=torch.ones(count, 64))
    layer.use_pcp = True
    layer.kv_mxfp8 = False
    layer.kv_cache_torch_dtype = torch.uint8
    layer.n_local_heads = layer.padded_heads = 64
    layer.rope_head_dim = 64
    layer._initialize_q_rope = None
    layer._pcp_short_extends_are_prefill = lambda _: route not in ("no_plan", "replay")
    monkeypatch.setattr(cls, "accepts_unnormed_unroped_query", property(lambda instance: False))
    monkeypatch.setattr(DeepseekV41ROCMAiterMLAAttention, "_fused_qnorm_rope_kv_insert",
                        lambda *args: calls.append("native"))
    monkeypatch.setattr(distributed, "get_pcp_group", lambda: SimpleNamespace(
        all_gather=lambda tensor, dim: calls.append("gather") or tensor))
    monkeypatch.setattr(torch.ops._C, "fused_deepseek_v4_kv_rope_insert",
                        lambda *args: calls.append("insert"), raising=False)

    def prepare(*args):
        return None if route == "unsupported" else lambda: calls.append("plain")

    def mixed(tensor, pos, table):
        assert tensor is query and pos is positions and table is layer.rotary_emb.cos_sin_cache
        calls.append("mixed")

    if route != "no_provider":
        prepare.short_extend = mixed
    layer._prepare_q_rope = prepare
    layer._packed_query = lambda tensor, *args: calls.append(tensor.shape[0]) or tensor
    prefill = {"true_decode": 0, "plain": count, "padding": 247,
               "bad_extent": count}.get(route, count - 6)
    decode = 0 if route == "plain" else 6
    swa = SimpleNamespace(num_prefill_tokens=prefill, num_decode_tokens=decode,
                          cache_slot_mapping=positions, cache_positions=positions, block_size=64)
    if route == "too_many_rows":
        query = query[:1].expand(32769, -1, -1)
        latent = latent[:1].expand(32769, -1)
        positions = torch.arange(32769)
    result = layer._fused_qnorm_rope_kv_insert(query, latent, positions, {"swa": swa})
    if route in ("true_decode", "no_plan", "replay", "boundary", "unsupported"):
        assert calls == ["native"]
        return
    assert result is query
    assert calls[:2] == ["gather", "insert"]
    if route in ("no_provider", "bad_extent", "too_many_rows"):
        assert calls[2:] == [256] * (query.shape[0] // 256) + [1]
    else:
        assert calls[2:] == ["plain" if route == "plain" else "mixed"]
    assert (swa.num_prefill_tokens, swa.num_decode_tokens) == (prefill, decode)
