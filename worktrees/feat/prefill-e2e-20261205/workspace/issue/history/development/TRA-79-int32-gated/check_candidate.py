#!/usr/bin/env python3
"""Exercise the frozen Core RSI edit and the original Worker wire protocol on CPU."""

from array import array
from copy import copy
import json
import os
from pathlib import Path
import pickle
from random import Random
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

from check_gated_witness import check

HERE = Path(__file__).resolve().parent
PRIOR = HERE.with_name('TRA-79-int32')
sys.dont_write_bytecode = True
sys.path.insert(0, str(PRIOR))
import check_candidate as wire

MODULE = wire.MODULE
SPEC = json.loads((HERE / 'candidate.json').read_text())
EDIT = SPEC['modules'][MODULE]
WITNESS, = SPEC['core_witness']


def plan(txn):
    candidate = Path(EDIT['candidate']).read_bytes()
    assert wire.sha(candidate) == EDIT['candidate_sha256']
    return {'id': txn, 'modules': {MODULE: {**EDIT['rsi'], 'on': EDIT['on'],
                                           'source': candidate.decode()}}}


def install(endpoint, txn):
    return {step: wire.checked(endpoint.dispatch(step, payload)) for step, payload in (
        ('prepare', plan(txn)), ('validate', txn), ('commit', txn))}


def snapshot(endpoint, txn):
    proof = wire.checked(endpoint.local('proof', txn))
    return {'receipt': {'witness': {'core': proof['witness']}}}


def hits(before, after):
    return wire.deltas(before, after, WITNESS)


def main():
    assert all(os.environ.get(key) == '' for key in
               ('CUDA_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES'))
    base = Path(EDIT['base']).read_bytes()
    assert wire.sha(base) == EDIT['base_sha256']
    assert base == Path(wire.WIRE['base']).read_bytes()
    fixtures = ('v1.core.sched.output', 'distributed.device_communicators.shm_broadcast',
                'v1.core.sched.scheduler', 'v1.worker.gpu.model_runner')
    assert all((PRIOR / f'fixture.{name}.py').is_file() for name in fixtures)
    output, core, queue, scheduler, runner = wire.setup()
    core.__file__ = EDIT['base']
    sender = wire.Sender(core)
    original = sender.bound.__func__.__code__
    identity = json.loads((wire.RETAINED.parent / 'service-identity.json').read_text())
    name, line = EDIT['rsi']['targets'][0]
    key = f'{MODULE}:{name}:{line}'
    assert line == original.co_firstlineno
    assert wire.content_hash(original) == identity['fingerprints'][MODULE]['core']['code'][key][0]

    random = Random(42)
    ids = [random.randrange(129280) for _ in range(65536)]
    new_request = lambda name, length, **kwargs: wire.fixture(output, name, ids[:length], **kwargs)
    prefix = new_request('prefix', 65536, computed=58880)
    payloads = {
        '4K': (wire.batch(output, new_request('short', 4096)), []),
        '8191': (wire.batch(output, new_request('below', 8191)), []),
        '8192': (wire.batch(output, new_request('threshold', 8192)), [0]),
        '64K first chunk': (wire.batch(output, new_request('long', 65536), lengths=[1024]), [0]),
        '64K prefix hit': (wire.batch(output, prefix, lengths=[6656]), [0]),
        'mixed': (wire.batch(output, new_request('short', 4096), new_request('threshold', 8192),
                             new_request('below', 8191), prefix, lengths=[4096, 1024, 2048, 6656]), [1, 3]),
        'positive int32 bounds': (wire.batch(output, wire.fixture(
            output, 'bounds', [-(2**31), 2**31 - 1] + ids[:8190])), [0]),
        'aliased fields': (wire.batch(output, wire.fixture(output, 'alias', ids, prefill=ids)), []),
        'resumed token suffix': (wire.batch(output, wire.fixture(output, 'resume', ids, prefill=ids + [42])), []),
        'multimodal': (wire.batch(output, new_request('mm', 65536, mm_features=[1])), []),
        'embeds': (wire.batch(output, new_request('embeds', 65536, prompt_embeds=(1,))), []),
        'int32 overflow': (wire.batch(output, wire.fixture(output, 'overflow', [2**31] + ids)), []),
    }
    cached = wire.batch(output)
    cached.num_scheduled_tokens = {'prefix': 1024}
    cached.total_num_scheduled_tokens = 1024
    scheduler_instance = scheduler.Scheduler()
    scheduler_instance.use_pp = False
    scheduler_instance.use_v2_model_runner = True
    scheduler_instance.scheduler_config = NS(async_scheduling=False)
    cached.scheduled_cached_reqs = scheduler_instance._make_cached_request_data(
        [NS(request_id='prefix', num_computed_tokens=65536, num_output_tokens=1,
            num_output_placeholders=0)], [], cached.num_scheduled_tokens, {},
        {'prefix': NS(get_block_ids=lambda **_: ([19], [910]))})
    assert not cached.scheduled_cached_reqs.new_token_ids and not cached.scheduled_cached_reqs.all_token_ids
    payloads['cached continuation'] = (cached, [])

    stock_wire = {label: pickle.dumps(sender.execute(payload), protocol=5)
                  for label, (payload, _) in payloads.items()}
    workers = [wire.RoleEndpoint('worker', rank=rank) for rank in range(8)]
    endpoint = wire.RoleEndpoint('core', rank=0)
    fingerprint = wire.checked(endpoint.dispatch('fingerprint', [MODULE]))['code']
    txn = 'tra79-int32-gated-offline'
    for worker in workers:
        assert all(receipt['abstain'] for receipt in install(worker, txn).values())
    committed = [wire.checked(worker.local('status', txn)) for worker in workers]
    assert all(reply['abstain'] and reply['state'] == 'committed' for reply in committed)
    receipts = install(endpoint, txn)
    assert sender.bound.__func__.__code__ is not original

    try:
        cases = {}
        for label, (payload, packed_rows) in payloads.items():
            before = snapshot(endpoint, txn)
            with patch.object(core, 'array', wraps=array) as arrays, patch.object(core, 'copy', wraps=copy) as copies:
                rpc = sender.execute(payload)
                expected_array_calls = 1 if label == 'int32 overflow' else len(packed_rows)
                assert arrays.call_count == expected_array_calls, label
                assert copies.call_count == len(packed_rows) + bool(packed_rows), label
            sent = rpc[1][0]
            encoded = pickle.dumps(rpc, protocol=5)
            assert hits(before, snapshot(endpoint, txn)) == len(packed_rows), label
            assert pickle.loads(encoded) == pickle.loads(stock_wire[label]), label
            if packed_rows:
                assert sent is not payload and len(encoded) < len(stock_wire[label]), label
            else:
                assert sent is payload and encoded == stock_wire[label], label
            for index, (base_row, wire_row) in enumerate(zip(payload.scheduled_new_reqs,
                                                            sent.scheduled_new_reqs, strict=True)):
                if index in packed_rows:
                    assert wire_row is not base_row and type(base_row.prompt_token_ids) is list
                    prompt, prefill = wire_row.prompt_token_ids, wire_row.prefill_token_ids
                    assert prompt is not prefill and prompt.ids is prefill.ids and prompt.ids.itemsize == 4
                else:
                    assert wire_row is base_row
            cases[label] = {'packed_row_indices': packed_rows, 'stock_bytes': len(stock_wire[label]),
                            'candidate_bytes': len(encoded), 'stock_payload_identity': sent is payload,
                            'array_calls': arrays.call_count, 'copy_calls': copies.call_count}

        mock_workers = [wire.runner_state(runner) for _ in range(8)]
        replay = {label: wire.replay(core, queue, runner, sender, payloads[label][0], workers=mock_workers)
                  for label in ('4K', '64K first chunk', 'mixed', '64K prefix hit', 'cached continuation')}
        assert all(state['prefix']['all_token_ids'] == ids and state['prefix']['num_computed_tokens'] == 58880
                   for _, state in mock_workers)
        replay['MQ overflow'] = wire.replay(core, queue, runner, sender, payloads['64K prefix hit'][0], chunk=65536)
        assert replay['MQ overflow']['transport'] == 'overflow'

        timed = {}
        for label, case in (('4k', '4K'), ('64k', '64K prefix hit')):
            before = snapshot(endpoint, txn)
            for batch_number in range(8):
                row = payloads[case][0].scheduled_new_reqs[0]
                payload = wire.batch(output, *(wire.fixture(output, str(batch_number * 8 + i),
                    row.prompt_token_ids, computed=row.num_computed_tokens) for i in range(8)),
                    lengths=[payloads[case][0].total_num_scheduled_tokens] * 8)
                sender.execute(payload)
            timed[label] = (before, snapshot(endpoint, txn))
        workload = check(SPEC, timed)
        assert workload['ok']
        assert not check(SPEC, {**timed, '4k': timed['64k']})['ok']
        assert not check(SPEC, {**timed, '64k': timed['4k']})['ok']
        inflight = pickle.dumps(sender.execute(payloads['64K prefix hit'][0]), protocol=5)
        receipts['proof'] = wire.checked(endpoint.local('proof', txn))
    finally:
        receipts['undo'] = wire.checked(endpoint.local('undo', txn))
        for worker in workers:
            assert wire.checked(worker.local('undo', txn))['abstain']

    undone = [wire.checked(worker.local('status', txn)) for worker in workers]
    assert all(reply['abstain'] and reply['state'] == 'undone' for reply in undone)
    receipts['at_base'] = wire.checked(endpoint.lp.at_base())
    assert wire.checked(endpoint.dispatch('fingerprint', [MODULE]))['code'] == fingerprint
    assert sender.bound.__func__.__code__ is original and not hasattr(core, '_Int32PromptList')
    assert pickle.loads(inflight) == pickle.loads(stock_wire['64K prefix hit'])
    for label, (payload, _) in payloads.items():
        assert pickle.dumps(sender.execute(payload), protocol=5) == stock_wire[label], label
    retry = txn + '-reinstall'
    receipts['reinstall'] = install(endpoint, retry)
    try:
        assert pickle.dumps(sender.execute(payloads['64K prefix hit'][0]), protocol=5) == inflight
    finally:
        receipts['reinstall']['undo'] = wire.checked(endpoint.local('undo', retry))
    assert wire.checked(endpoint.dispatch('fingerprint', [MODULE]))['code'] == fingerprint
    print(json.dumps({'outcome': 'pass', 'python': sys.version, 'candidate_sha256': EDIT['candidate_sha256'],
                      'base_fingerprint': fingerprint[key], 'cases': cases, 'worker_replay': replay,
                      'workload_witness': workload, 'raw_mock_workload_proof': timed,
                      'restored_stock_wire_and_inflight_compatible': True, 'rsi': receipts,
                      'worker_roles': {'committed': committed, 'undone': undone}}, indent=2))


if __name__ == '__main__':
    main()
