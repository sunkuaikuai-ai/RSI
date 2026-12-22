"""Replay the exact RSI edit with real scope and mock projection/insert ops."""

from collections import Counter
from pathlib import Path
from types import SimpleNamespace as NS
import json
import sys


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'TRA-78'))
import check_candidate as fixture
from kernel.locate import text_hash


MODULE = fixture.MODULE
TARGET = 'HcuDSparkDeepseekV41ForCausalLM.precompute_and_store_context_kv'
WITNESS = f'{MODULE}:_draft_context_quant_used'


def main():
    f = fixture.Fixture('ae-shared-quant')
    stub = fixture.module_stub
    torch = f.torch
    torch.int8, torch.float32, torch.float8_e4m3fn = 'int8', 'float32', 'fp8'
    torch.compiler = NS(is_compiling=lambda: False)
    path = fixture.PLUGIN.parent / 'adapter-das/hcu_adapter/rms_int8_scope.py'
    scope = stub('hcu_adapter.rms_int8_scope')
    exec(compile(path.read_text(), str(path), 'exec'), vars(scope))
    counts = Counter()
    writes = []

    class Value(fixture.Tensor):
        ndim = 2
        is_cuda = True

    def quantize(states, scale, azp, *, symmetric):
        assert scale is azp is None and symmetric
        counts['quant'] += 1
        if counts['quant'] == fail_quant_at:
            raise torch.OutOfMemoryError('first extra allocation refused')
        payload = Value(f, states.shape, states.values, dtype=torch.int8)
        scales = Value(f, (states.shape[0], 1), ((1.0,),), dtype=torch.float32)
        return payload, scales, None

    stub('vllm._custom_ops', scaled_int8_quant=quantize)

    class HcuDSV41Int8LinearMethod:
        def _paired_input_supported(self, projection, states, bias):
            return projection.valid and bias is None

        def apply(self, projection, states, bias):
            candidates = scope.lookup(states)
            if candidates is None or not self._paired_input_supported(projection, states, bias):
                candidates = quantize(states, None, None, symmetric=True)[:2]
            payload, scale = candidates
            return fixture.Tensor(f, (states.shape[0], 3),
                                  ((sum(payload.values[0]), scale.values[0][0], projection.tag),))

    class MergedColumnParallelLinear:
        __call__ = fixture.source_method(fixture.CORE / 'model_executor/layers/linear.py',
                                         'ColumnParallelLinear', 'forward')

        def __init__(self, tag):
            self.quant_method = HcuDSV41Int8LinearMethod()
            self.gather_output = self.skip_bias_add = False
            self.return_bias = self.valid = True
            self.bias = None
            self._forward_pre_hooks = self._forward_hooks = {}
            self.tag = tag

    stub('hcu_adapter.features.dsv41.dsv41_int8_linear',
         HcuDSV41Int8LinearMethod=HcuDSV41Int8LinearMethod)
    stub('vllm.model_executor.layers.linear', MergedColumnParallelLinear=MergedColumnParallelLinear)

    class FoldedOutput:
        def __init__(self, value):
            self.value = value

        def __getitem__(self, key):
            assert key == (Ellipsis, slice(1, None))
            return self.value.values[0][1:]

    projections = [MergedColumnParallelLinear(tag) for tag in (0, 1, 2)]
    for proj in projections:
        apply = proj.quant_method.apply
        proj.quant_method.apply = lambda target, states, bias, op=apply: FoldedOutput(op(target, states, bias))
    f.live.model.layers = [NS(attn=NS(
        fused_wqa_wkv=proj, q_lora_rank=1,
        kv_norm=lambda kv: NS(contiguous=lambda: kv),
        swa_cache_layer=NS(kv_cache=NS(dtype='u8', tag=proj.tag), block_size=32),
        rotary_emb=NS(cos_sin_cache='rope'), kv_mxfp8=False)) for proj in projections]

    def insert(kv, cache, slots, positions, rope, block_size, scale, mxfp8):
        if fail_after_quant:
            raise RuntimeError('insert failed')
        writes.append((kv, cache.tag, slots, positions, rope, block_size, scale, mxfp8))

    torch.ops = NS(_C=NS(fused_deepseek_v4_kv_rope_insert=insert))
    fail_quant_at = -1
    fail_after_quant = False
    value = Value(f, (1024, 5120), ((1, 2, 3),))
    entry = f.live.precompute_and_store_context_kv

    def execute(slots=(0, 1, 2)):
        counts.clear()
        writes.clear()
        entry(value, 'positions', slots)
        assert scope.lookup(value) is None
        return counts['quant'], writes.copy()

    count, stock_writes = execute()
    assert count == 3
    edit = {'on': ['worker'], 'base_hash': text_hash((HERE / 'base.py').read_text()),
            'targets': [[TARGET, entry.__func__.__code__.co_firstlineno]]}
    plan = {'id': 'ae-shared-quant', 'modules': {MODULE: {
        **edit, 'source': (HERE / 'candidate.py').read_text()}}}
    fingerprint = f.worker.dispatch('fingerprint', [MODULE])['code']
    ready = f.worker.prepare(plan)
    assert ready['ok'] and not ready['findings'], ready
    commit = f.worker.local('commit', plan['id'])
    assert commit['ok'], commit
    try:
        assert execute() == (1, stock_writes)
        counts.clear()
        writes.clear()
        with scope.attention_norm_scope():
            payload, scales, _ = quantize(value, None, None, symmetric=True)
            scope.publish(value, payload, scales)
            entry(value, 'positions', (0, 1, 2))
            assert scope.lookup(value) == (payload, scales)
        assert writes == stock_writes and counts['quant'] == 1
        projections[1].valid = False
        assert execute() == (3, stock_writes)
        projections[1].valid = True
        fail_quant_at = 1
        assert execute() == (4, stock_writes)
        fail_quant_at = -1
        fail_after_quant = True
        try:
            execute()
        except RuntimeError as err:
            assert str(err) == 'insert failed' and scope.lookup(value) is None
        else:
            raise AssertionError('The original write failure was suppressed')
        proof = f.worker.local('proof', plan['id'])
        assert any(key.startswith(WITNESS + ':') and hits == 2 for key, hits in proof['witness'].items())
    finally:
        assert f.worker.local('undo', plan['id'])['ok'] and f.worker.lp.at_base()['ok']
        assert f.worker.dispatch('fingerprint', [MODULE])['code'] == fingerprint
    fail_after_quant = False
    assert execute() == (3, stock_writes)

    manifest = {'accepted_txns': [], 'phase2_deadline_s': 20, 'modules': {MODULE: {
        'base': str(HERE / 'base.py'), 'candidate': str(HERE / 'candidate.py'),
        'on': edit['on'], 'rsi': {k: edit[k] for k in ('targets', 'base_hash')},
    }}, 'witness': [WITNESS]}
    (HERE / 'candidate.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'result': 'pass', 'before_quant_calls': 3, 'candidate_quant_calls': 1,
                      'same_kv_insert_args_and_values': True, 'unsupported_and_oom_fallback': True,
                      'existing_scope_preserved': True,
                      'scope_cleared_on_error': True, 'original_fingerprint_restored': True}))


if __name__ == '__main__':
    main()
