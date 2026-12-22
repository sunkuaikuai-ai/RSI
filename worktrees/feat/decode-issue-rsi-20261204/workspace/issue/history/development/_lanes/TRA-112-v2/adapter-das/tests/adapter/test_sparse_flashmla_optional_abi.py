"""Sparse provider signature contracts; no device qualification."""
import inspect
import pytest
from hcu_adapter.bridges.vllm_sparse_flashmla import _validate_sparse_prefill_abi

OLD = 'q, kv, indices, sm_scale, d_v=512, attn_sink=None, topk_length=None'
EXTRA = (', v=None, *, q_scale=None, k_scale=None, v_scale=None, p_scale=None, '
         'kv_block_indexes=None, block_size=128, causal=False, qo_offset=None, '
         'seqused_k=None, page_table=None, kv_indices=None, cu_seqlens_q=None, cu_seqlens_k=None')


def provider(signature):
    namespace = {}
    exec(f'def forward({signature}):\n    return q, kv, indices, sm_scale, d_v, attn_sink, topk_length\n', namespace)
    return namespace['forward']


@pytest.mark.parametrize('signature', [OLD, OLD + EXTRA])
def test_audited_signatures_keep_original_sparse_call(signature):
    fn = provider(signature)
    _validate_sparse_prefill_abi(fn)
    assert fn(1, 2, 3, .5) == (1, 2, 3, .5, 512, None, None)
    assert fn(1, 2, 3, .5, 512, 'sink', 'length')[-2:] == ('sink', 'length')


@pytest.mark.parametrize('signature', [
    OLD.replace('d_v=512', 'd_v=256'),
    OLD.replace('sm_scale', 'scale'),
    OLD.replace('q, kv', 'q, /, kv'),
    OLD + ', unknown=None',
    OLD + ', **kwargs',
    (OLD + EXTRA).replace('block_size=128', 'block_size=64'),
    (OLD + EXTRA).replace('causal=False', 'causal=True'),
    (OLD + EXTRA).replace('v=None', 'v=1', 1),
    (OLD + EXTRA).replace('q_scale=None', 'q_scale'),
])
def test_drift_is_rejected(signature):
    fn = provider(signature)
    with pytest.raises(ValueError, match='ABI'):
        _validate_sparse_prefill_abi(fn)
