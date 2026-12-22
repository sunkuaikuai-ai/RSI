"""Real Core consumer binding; numerical kernels are tested separately."""
import inspect
from types import SimpleNamespace as NS,MethodType
import pytest
import torch
from vllm.models.deepseek_v32.attention import DeepseekV32Attention
from vllm.model_executor.layers import sparse_attn_indexer as native
from hcu_adapter.bridges import vllm_dsa_indexer as bridge
from hcu_adapter.bridges import vllm as host
from hcu_adapter.features.dsa import hy4_sparse_indexer as provider


def layer():
    value=object.__new__(DeepseekV32Attention)
    torch.nn.Module.__init__(value)
    value.indexer=NS(head_dim=128,n_head=32,k_cache=NS(uses_shuffled_layout=False))
    value.skip_topk=False
    value.use_pcp=False
    return value


def config():
    return NS(parallel_config=NS(prefill_context_parallel_size=1,decode_context_parallel_size=1))


def test_binding_preserves_core_body_and_original_alias(monkeypatch):
    monkeypatch.setattr(host,'detect_hcu',lambda:NS(detected=True,architecture='gfx938'))
    calls=[]
    def operator(*args,**kwargs):pass
    monkeypatch.setattr(provider,'get_operator',lambda cfg:calls.append(cfg) or operator)
    item=layer();cfg=config()
    original=DeepseekV32Attention._sparse_indexer_and_attn
    body=inspect.unwrap(original)
    alias=body.__globals__['sparse_attn_indexer']
    assert bridge.bind_attention_indexer(item,cfg)
    owned=inspect.unwrap(item._sparse_indexer_and_attn)
    assert owned.__code__ is body.__code__
    assert owned.__defaults__ is body.__defaults__
    assert owned.__globals__ is not body.__globals__
    assert owned.__globals__['sparse_attn_indexer'] is operator
    assert body.__globals__['sparse_attn_indexer'] is alias is native.sparse_attn_indexer
    assert DeepseekV32Attention._sparse_indexer_and_attn is original
    assert item._sparse_indexer_and_attn.__self__ is item
    assert bridge.bind_attention_indexer(item,cfg) is False
    assert calls==[cfg]


@pytest.mark.parametrize('reason',['shuffled','dcp','heads','foreign'])
def test_invalid_consumer_never_publishes(monkeypatch,reason):
    monkeypatch.setattr(host,'detect_hcu',lambda:NS(detected=True,architecture='gfx938'))
    monkeypatch.setattr(provider,'get_operator',lambda cfg:pytest.fail('publication'))
    item=layer();cfg=config()
    if reason=='shuffled':item.indexer.k_cache.uses_shuffled_layout=True
    if reason=='dcp':cfg.parallel_config.decode_context_parallel_size=2
    if reason=='heads':item.indexer.n_head=16
    if reason=='foreign':item._sparse_indexer_and_attn=MethodType(lambda self:None,item)
    with pytest.raises((ValueError,RuntimeError)):
        bridge.bind_attention_indexer(item,cfg)


def test_shared_indexer_keeps_original_route():
    item=layer();item.skip_topk=True
    original=item._sparse_indexer_and_attn
    assert bridge.bind_attention_indexer(item,config()) is False
    assert item._sparse_indexer_and_attn==original


def test_official_paged_signature_receives_no_vendor_only_keyword():
    calls=[]
    def official(q_fp8,kv_cache_fp8,weights,context_lens,block_tables,max_model_len):
        calls.append((q_fp8,max_model_len))
        return "official"
    route=provider.make_paged(official)
    q=torch.zeros(2,1,32,128)
    result=route((q,None),None,torch.zeros(2,32),None,None,None,16)
    assert result=="official" and calls==[(q,16)]


def test_unknown_paged_provider_signature_is_rejected():
    with pytest.raises(RuntimeError,match="ABI"):
        provider.make_paged(lambda q,cache:None)

def test_successful_bindings_log_once_per_process(monkeypatch, caplog):
    import logging
    from vllm.logger import init_logger, _print_info_once
    _print_info_once.cache_clear()
    monkeypatch.setattr(host, 'detect_hcu', lambda: NS(detected=True, architecture='gfx938'))
    monkeypatch.setattr(provider, 'get_operator', lambda cfg: lambda *a, **kw: None)
    logger = init_logger('vllm.hcu.dsa')
    with caplog.at_level(logging.INFO, logger='vllm.hcu.dsa'):
        with monkeypatch.context() as scoped:
            scoped.setattr(logger, 'propagate', True)
            assert bridge.bind_attention_indexer(layer(), config())
            assert bridge.bind_attention_indexer(layer(), config())
    messages = [r for r in caplog.records if r.name == 'vllm.hcu.dsa' and 'HCU DSA indexer:' in r.message]
    assert len(messages) == 1
    _print_info_once.cache_clear()
