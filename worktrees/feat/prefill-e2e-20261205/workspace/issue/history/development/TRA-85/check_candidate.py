"""Replay LayerSplit page planning on a local mock RSI worker and time CPU work."""
import importlib.util
import json
import os
from pathlib import Path
from random import Random
from statistics import median
import sys
from time import perf_counter_ns
from types import SimpleNamespace as NS

from livelab.kernel import findings, journal, swap, witness

from freeze_candidate import freeze, verify_frozen

MODULE = 'hcu_vllm_das.dsa_prefill_pages'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def workload(module, lengths, starts, counts, *, continuation=False, keep=frozenset()):
    main = (module.PageGroup(0, 64, 20000, ('main',)),
            module.PageGroup(1, 128, 20000, ('index',)))
    swa = (module.PageGroup(2, 128, 20000, ('swa',), 128),)
    order = Random(1543).sample(range(1, 20000), 19999)
    requests, scheduled = [], {}
    for i, (length, start, count) in enumerate(zip(lengths, starts, counts, strict=True)):
        rid = f'request-{i}'
        ids = tuple(tuple(order[i * 256 + g.slot * 2048 + j]
                          for j in range((length + g.block_size - 1) // g.block_size))
                    for g in (*main, *swa))
        requests.append(module.PrefillRequest(rid, start, length, ids, i in keep))
        scheduled[rid] = count
    new = () if continuation else [NS(req_id=req.req_id, replay_start=False,
            prompt_token_ids=range(req.prompt_len), mm_features=(),
            num_computed_tokens=req.num_computed_tokens, block_ids=req.block_ids,
            sampling_params=NS(prompt_logprobs=1 if req.keep_prompt_rows else None,
                               prompt_logprob_token_ids=None)) for req in requests]
    output = NS(num_scheduled_tokens=scheduled, scheduled_new_reqs=new,
                scheduled_cached_reqs=NS(req_ids=list(scheduled) if continuation else []),
                hcu_prefill_continuations=requests if continuation else (),
                scheduled_spec_decode_tokens={}, scheduled_encoder_inputs={})
    return output, main, swa


def plan(module, output, main, swa):
    requests = module.prefill_requests(output)
    return (module.fresh_prefill_page_ids(output, main, requests=requests),
            module.fresh_swa_prefill_page_ids(output, swa, requests=requests, replay_window=128))


def benchmark(before, after, output, main, swa):
    # Alternate order to reduce drift and use the same host input for both runs.
    samples = {before: [], after: []}
    trials, repeats = 11, 75
    for idx in range(trials):
        for module in ((before, after) if idx % 2 == 0 else (after, before)):
            start = perf_counter_ns()
            for _ in range(repeats):
                plan(module, output, main, swa)
            samples[module].append((perf_counter_ns() - start) / (repeats * 1000))
    a, b = [round(median(samples[module]), 3) for module in (before, after)]
    return {'median_us_base': a, 'median_us_candidate': b,
            'delta_us': round(a - b, 3), 'trials': trials, 'calls_per_trial': repeats}


def prove(info):
    original = load(Path(info['base']), 'baseline_page_planner')
    active = load(Path(info['base']), MODULE)
    callback = active._request_pages
    original_code = callback.__code__
    args = [
        ('4K cold', [4096], [0], [4096], False, frozenset()),
        ('4K cold c16', [4096]*16, [0]*16, [4096]*16, False, frozenset()),
        ('64K cold', [65536], [0], [65536], False, frozenset()),
        ('64K warm c6', [65536]*6, [60032]*6, [5504]*6, False, frozenset({1})),
        ('mixed prefixes', [4096, 65536, 8192], [0, 59968, 256], [4096, 5568, 7936], False, frozenset()),
        ('chunked continuation', [65536, 4096, 8192], [60035, 0, 369], [1017, 1024, 257], True, frozenset()),
    ]
    source = Path(info['candidate']).read_text()
    staged = swap.stage(MODULE, source, **info['rsi'])
    assert staged['ok'] and not staged['findings'], staged
    stale = swap.stage(MODULE, source, targets=info['rsi']['targets'], base_hash='0' * 16)
    assert any(f['check'] == 'base_mismatch' for f in stale['findings'])
    assert not findings.decide(stale['findings'], ())['proceed']
    logs, counts = journal.Journal(), witness.Witness()
    mark = logs.mark('TRA-85')
    applied = swap.apply(staged['staged'], logs, counts)
    assert applied['ok'], applied
    assert active._request_pages is callback and callback.__code__ is not original_code
    results = []
    for label, lengths, starts, sizes, continuing, keep in args:
        kwargs = dict(continuation=continuing, keep=keep)
        output, main, swa = workload(active, lengths, starts, sizes, **kwargs)
        expected = plan(original, output, main, swa)
        assert all(expected) and plan(active, output, main, swa) == expected, label
        reqs = active.prefill_requests(output)
        # The consumer uses the plan's native fallback for invalid active pages.
        rid = next(iter(reqs))
        req = reqs[rid]
        broken = (req.block_ids[0][:-1], *req.block_ids[1:])
        if req.num_computed_tokens + sizes[0] == req.prompt_len:
            reqs[rid] = active.PrefillRequest(rid, req.num_computed_tokens, req.prompt_len,
                                               broken, req.keep_prompt_rows)
            assert active.fresh_prefill_page_ids(output, main, requests=reqs) is None
        results.append({'case': label, 'equal': True, 'main_page_counts':
                        {slot: len(ids) for slot, ids in expected[0].items()}})
    g = active.PageGroup(0, 1, 800, ('main',))
    class IntSubtype(int):
        pass

    invalid = [True, IntSubtype(321), 0, -1, 800, 801, '4', 2.0, None]
    edges = []
    for n in (0, 1, 63, 64, 65, 1024):
        values = [i % 511 + 1 for i in range(n)]
        for value in [None, *invalid] if n else [None]:
            ids = values.copy()
            if value is not None:
                ids[n//2] = value
            for kind in (list, tuple, range) if value is None else (list, tuple):
                data = kind(ids) if kind is not range else range(1, n + 1)
                req = active.PrefillRequest('edge', 0, n, (data,), False)
                expected = original._request_pages(req, g, 0, n)
                assert callback(req, g, 0, n) == expected
                edges.append((n, kind.__name__, repr(value)))
        if n:
            req = active.PrefillRequest('edge', 0, n, ([*values[:-1], None],), False)
            assert callback(req, g, 0, n) is None
    key, = (key for key in counts.counts if ':_request_pages:' in key)
    call_count = counts.counts[key]
    assert call_count > len(edges)
    receipt = logs.undo_to(mark)
    assert receipt['ok'], receipt
    assert callback.__code__ is original_code and key not in counts.counts
    assert plan(active, output, main, swa) == plan(original, output, main, swa)

    # Time uninstrumented source, without witness bookkeeping in either arm.
    candidate = load(Path(info['candidate']), 'candidate_page_planner')
    perf = {}
    for label, lengths, starts, sizes, continuing, keep in args:
        output, main, swa = workload(active, lengths, starts, sizes,
                                     continuation=continuing, keep=keep)
        assert plan(candidate, output, main, swa) == plan(original, output, main, swa)
        perf[label] = benchmark(original, candidate, output, main, swa)
    return {'cpu_only': True, 'page_plans': results, 'page_slice_edge_cases': len(edges),
            'benchmark_plan_only': perf, 'mock_rsi': {'targets': info['rsi']['targets'],
            'witness': {key: call_count}, 'stale_hash_rejected': True, 'undo_and_replay_equal': True}}


if __name__ == '__main__':
    assert all(os.environ.get(k) == '' for k in
               ('CUDA_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES'))
    if sys.argv[1:] == ['--freeze']:
        freeze(MODULE, '_request_pages', ['_request_pages'])
    else:
        assert not sys.argv[1:]
    info = verify_frozen(MODULE)
    print(json.dumps(prove(info), indent=2))
