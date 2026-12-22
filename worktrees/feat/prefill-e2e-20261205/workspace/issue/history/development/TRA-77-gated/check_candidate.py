"""Test the length guard, byte parity, and install/undo on a local mock worker."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import triton
from livelab.kernel import findings, journal, swap, witness

from freeze_candidate import HERE, freeze, verify_frozen

# Reuse the historical CPU cache plane fixtures without running its entry point.
sys.path.insert(0, str(HERE.parent / 'P'))
from verify_p import KERNEL, NAME, compare_pair, inputs, load, reference, stub


def run(info):
    module = load(Path(info['base']))
    helper = module._gather_prefill_chunk
    original, execute = helper.__code__, module.execute.__code__
    data = Path(info['candidate']).read_text()
    staged = swap.stage(NAME, data, **info['rsi'])
    assert staged['ok'] and not staged['findings'], staged
    stale = swap.stage(NAME, data, targets=info['rsi']['targets'], base_hash='0' * 16)
    assert any(f['check'] == 'base_mismatch' for f in stale['findings'])
    assert not findings.decide(stale['findings'], ())['proceed']
    log, counts = journal.Journal(), witness.Witness()
    mark = log.mark('TRA-77-gated')
    applied = swap.apply(staged['staged'], log, counts)
    assert applied['ok'], applied
    assert helper is module._gather_prefill_chunk and module.execute.__code__ is execute
    kernel = getattr(module, KERNEL)
    assert len(kernel.pre_run_hooks) == 1
    native = []

    def gather(flat, slots, records):
        native.append(records)
        return reference(flat, slots, records)

    def launch_cpu(flat, table, owners, starts, keys, scales, total, pitch,
                   cache_words, shift, *, grid, warmup, num_warps):
        assert (pitch, cache_words) == (table.stride(0), flat.stride(0) // 4)
        assert grid == (triton.cdiv(total, 16),) and not warmup and num_warps == 4
        for hook in kernel.pre_run_hooks:
            hook(flat, table, owners, starts, keys, scales, total, pitch, cache_words, shift, grid=grid)
        records = 1 << shift
        row = torch.arange(total)
        local = row - starts[owners.long()]
        slots = table[owners.long(), local // records].long() * records + local % records
        k, s = reference(flat, slots, records)
        keys.copy_(k)
        scales.copy_(s)

    module._providers = module.Providers(gather, None, None, None)
    capability = stub('hcu_adapter.kernels.fp4_staging_triton', supports_staging_device=lambda _: True)
    cases = [
        ('4K ratio 1', [4096], 32, 2304, False, False),
        ('4K ratio 2, c16', [2048] * 16, 32, 2304, False, False),
        ('variable short c16', [4096, 4097] * 8, 64, 4608, False, False),
        ('threshold minus 1', [8191, 31], 64, 4608, False, False),
        ('threshold', [8192, 0, 17], 32, 2304, True, False),
        ('warm 64K ratio 2', [32768, 53], 32, 2304, True, False),
        ('warm 64K ratio 1', [65536], 64, 4608, True, False),
        ('mixed short and long', [2048, 32768, 2049], 64, 4608, True, False),
        ('capture', [32768], 32, 2304, False, True),
        ('unsupported page records', [8192], 128, 8960, False, False),
    ]
    results = []
    with (patch.object(torch.Tensor, 'is_cuda', property(lambda _: True)),
          patch.object(torch.cuda, 'current_device', return_value=None),
          patch.object(torch.cuda, 'is_current_stream_capturing') as capturing,
          patch.object(kernel, 'run', side_effect=launch_cpu) as launch):
        for label, lengths, records, pitch, fast, capture in cases:
            _, flat, chunk = inputs(lengths, records, pitch, table_width=16384)
            chunk.max_seqlen_k = max(lengths)
            capturing.return_value = capture
            expected = helper_with_code(original, helper, flat, chunk, records, reference)
            launch_before, native_before = launch.call_count, len(native)
            compare_pair(helper(flat, chunk, records, gather), expected)
            assert launch.call_count - launch_before == int(fast)
            assert len(native) - native_before == int(not fast)
            results.append({'case': label, 'max_seqlen_k': max(lengths),
                            'total_rows': sum(lengths), 'merged_launch': fast, 'byte_equal': True})
        assert capability.supports_staging_device(None)
    kernel_keys = {key: count for key, count in counts.counts.items() if f':{KERNEL}:' in key}
    assert {count for count in kernel_keys.values()} == {4}, counts.counts
    receipt = log.undo_to(mark)
    assert receipt['ok'], receipt
    assert helper.__code__ is original and module.execute.__code__ is execute
    assert not hasattr(module, KERNEL) and not kernel.pre_run_hooks
    assert not any(key in counts.counts for key in kernel_keys)
    compare_pair(helper(flat, chunk, records, gather), expected)
    return {'cpu_only': True, 'cases': results, 'mock_rsi': {'targets': info['rsi']['targets'],
            'witness': kernel_keys, 'stale_hash_rejected': True, 'undo_and_replay_equal': True}}


def helper_with_code(code, helper, *args):
    from types import FunctionType

    return FunctionType(code, helper.__globals__)(*args)


if __name__ == '__main__':
    assert all(os.environ.get(k) == '' for k in
               ('CUDA_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES'))
    assert torch.version.cuda is None and torch.version.hip is None
    torch.set_num_threads(1)
    if sys.argv[1:] == ['--freeze']:
        freeze(NAME, '_gather_prefill_chunk', ['_gather_prefill_chunk'], KERNEL)
    else:
        assert not sys.argv[1:]
    info = verify_frozen(NAME)
    print(json.dumps(run(info), indent=2))
