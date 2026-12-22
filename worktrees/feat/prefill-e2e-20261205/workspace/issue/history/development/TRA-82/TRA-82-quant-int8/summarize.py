"""Verify the correlated call sites and summarize one archived nmz30 run."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys


TRITON = '_per_token_quant_int8'
NATIVE = 'per_token_dynamic_quant_int8_kernel'
EXPECTED = {
    'wo_a': 40, 'ht_sender': 40, 'fused_wqa_wkv': 40, 'replay_seed_wqa_wkv': 1,
    'main_wq_b': 40, 'indexer_wq_b': 8, 'wo_b': 40, 'shared_gate_up': 40,
    'shared_down': 40, 'engram_wkv': 2,
}


def classify(call, stack):
    frames = stack['frames']

    def has(text):
        return any(text in frame for frame in frames)

    if call['kernel'] == TRITON:
        assert call['api'] == 'hipModuleLaunchKernel', call
        if has('dsv41_grouped_int8_triton.py(84): grouped_projection'):
            assert has('lightop/_lmslim_native/layers/gemm/int8_utils.py(47): per_token_quant_int8'), frames
            return 'wo_a'
        if has('dsv41_grouped_int8_triton.py(55): try_grouped_projection'):
            return 'wo_a'
        assert has('ct_w4a8_prepare.py(174): _dispatch_fixed'), frames
        assert has('vllm/model_executor/layers/quantization/utils/int8_utils.py(61): per_token_quant_int8'), frames
        return 'ht_sender'

    assert NATIVE in call['kernel'] and call['api'] == 'hipLaunchKernel', call
    assert has('vllm_input_quant_int8_lightop.py(324): scaled_int8_quant'), frames
    assert has('<built-in method per_token_dynamic_quant_int8 of pybind11_builtins.'), frames
    assert has('kernels/linear/scaled_mm/triton.py(123): apply_weights'), frames
    if has('_fused_wqa_wkv_gemm'):
        return 'replay_seed_wqa_wkv' if has(': forward_kv') else 'fused_wqa_wkv'
    if has('attention.py(972): _wq_b_proj'):
        return 'main_wq_b'
    if has('attention.py(1591): _wq_b_proj'):
        return 'indexer_wq_b'
    if has('_wo_b_after_wo_a'):
        return 'wo_b'
    if has('_maybe_apply_shared_experts'):
        if has('layers/linear.py(616): forward'):
            return 'shared_gate_up'
        assert has('layers/linear.py(1799): forward'), frames
        return 'shared_down'
    if has('common/engram.py(1750): forward'):
        return 'engram_wkv'
    if has(': _get_logits'):
        return 'lm_head'
    assert has(': precompute_and_store_context_kv'), frames
    return 'ae_quant_excluded'


def metrics(calls):
    return {'launches': len(calls),
            'ms': round(sum(call['duration_us'] for call in calls) / 1000, 6)}


def full_step(rank, step, ordinal):
    calls_by_site = defaultdict(list)
    for call in step['calls']:
        stack = rank['stacks'][call['stack']]
        role = classify(call, stack)
        if role == 'wo_a':
            assert any('dsv41_grouped_int8_triton.py(84): grouped_projection' in frame
                       for frame in stack['frames']), stack
        calls_by_site[role].append(call)
    assert {role: len(calls) for role, calls in calls_by_site.items()} == EXPECTED
    streams = sorted({call['stream'] for call in step['calls']})
    assert len(streams) == 1, streams
    ordered = sorted(step['calls'], key=lambda call: call['gpu_offset_us'])
    assert all(a['gpu_offset_us'] + a['duration_us'] <= b['gpu_offset_us'] + 0.002
               for a, b in zip(ordered, ordered[1:])), step['annotation']
    triton = calls_by_site['wo_a'] + calls_by_site['ht_sender']
    native = [call for call in step['calls'] if NATIVE in call['kernel']]
    assert len(triton) == 80 and len(native) == 211
    # Hypothetically delete one whole MoE input quant and the indexer quant.
    # The measured contracts still have to be proven interchangeable.
    duplicate_ceiling = metrics(calls_by_site['indexer_wq_b'])['ms'] + max(
        metrics(calls_by_site[role])['ms'] for role in ('ht_sender', 'shared_gate_up'))
    return {
        'rank': rank['rank'], 'step_ordinal': ordinal, 'annotation': step['annotation'],
        'stream': streams[0], 'total': metrics(step['calls']),
        'triton': metrics(triton), 'lightop_native': metrics(native),
        'duplicate_elimination_ceiling_ms': round(duplicate_ceiling, 6),
        'sites': {
            role: {**metrics(calls), 'grid_x': dict(sorted(Counter(call['grid'][0] for call in calls).items())),
                   'block_x': sorted({call['block'][0] for call in calls})}
            for role, calls in sorted(calls_by_site.items())
        },
    }


def main():
    data = json.loads(Path(sys.argv[1]).read_text())
    assert [rank['rank'] for rank in data['ranks']] == list(range(8))
    full_steps = []
    outside = []
    for rank in data['ranks']:
        all_calls = []
        assert len(rank['steps']) == 5 and '(6656)' in rank['steps'][0]['annotation']
        for ordinal, step in enumerate(rank['steps'], start=1):
            assert len(step['calls']) == 291
            all_calls.extend(step['calls'])
            if '(32768)' in step['annotation']:
                full_steps.append(full_step(rank, step, ordinal))
        other_calls = defaultdict(list)
        for call in rank['outside_step_calls_relative_to_first_step']:
            all_calls.append(call)
            other_calls[classify(call, rank['stacks'][call['stack']])].append(call)
        assert {role: len(calls) for role, calls in other_calls.items()} == {
            'lm_head': 5, 'ae_quant_excluded': 15}
        assert len({call['correlation'] for call in all_calls}) == len(all_calls) == 1475
        outside.append({'rank': rank['rank'], **{role: metrics(calls) for role, calls in other_calls.items()}})
    assert len(full_steps) == 32
    print(json.dumps({'full_steps': full_steps, 'outside_step': outside}, indent=2))


if __name__ == '__main__':
    main()
