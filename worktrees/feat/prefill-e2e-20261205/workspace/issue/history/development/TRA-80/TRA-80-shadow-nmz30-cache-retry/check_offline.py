#!/usr/bin/env python3
"""Check the retry plan and admission decisions without importing Torch."""

import ast
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from shadow_tra80 import (BINDING, FIRST_IDENTITY, HERE, PCP, PHASES, PLUGIN,
                         RUNNER, plan_for, run, shadow, summarize, validate_service)

MIB = 1024**2


def check_headroom(source):
    body = ast.parse(source).body
    headroom = next(node for node in body if getattr(node, 'name', '') == '_tra80_headroom')
    cuda = Mock()
    namespace = {'torch': SimpleNamespace(cuda=cuda)}
    exec(compile(ast.Module(body=[headroom], type_ignores=[]), RUNNER, 'exec'), namespace)
    check = namespace['_tra80_headroom']
    cuda.memory_allocated.return_value = 110 * 1024 * MIB
    cuda.memory_reserved.return_value = 130 * 1024 * MIB
    cuda.get_allocator_backend.return_value = 'native'
    cuda.is_current_stream_capturing.return_value = False

    def gate(phase, *free, estimate=40 * MIB):
        cuda.mem_get_info.side_effect = [(amount * MIB, 144 * 1024 * MIB) for amount in free]
        record = {}
        allowed = check('mock-device', phase, estimate, record)
        return allowed, record['memory']

    assert gate('4k', 512)[0]
    cuda.empty_cache.assert_not_called()
    reserved = cuda.memory_reserved.return_value
    cuda.memory_reserved.side_effect = [reserved, reserved - 512 * MIB]
    allowed, memory = gate('4k', 0, 512)
    cuda.memory_reserved.side_effect = None
    assert allowed and memory['cache_release'] == 'completed'
    assert memory['free_before'] == 0 and memory['free_at_gate'] == 512 * MIB
    assert memory['allocated_after_release'] == memory['allocated_before']
    assert memory['reserved_before'] - memory['reserved_after_release'] == 512 * MIB
    assert not gate('4k', 0)[0]
    cuda.empty_cache.assert_called_once_with()

    allowed, memory = gate('64k', 0, 575, estimate=320 * MIB)
    assert not allowed and memory['required_free'] == 576 * MIB
    assert memory['free_after_release'] == 575 * MIB
    assert not gate('64k', 0)[0]
    assert gate('64k', 576, estimate=320 * MIB)[0]
    assert cuda.empty_cache.call_count == 2

    check.attempted_phases.clear()
    cuda.memory_reserved.return_value = cuda.memory_allocated.return_value
    assert gate('4k', 0)[1]['cache_release'] == 'cached-gap-too-small'
    cuda.memory_reserved.return_value += 20 * 1024 * MIB
    cuda.is_current_stream_capturing.return_value = True
    assert gate('4k', 0)[1]['cache_release'] == 'unsupported-allocator-or-capture'
    cuda.is_current_stream_capturing.return_value = False
    cuda.get_allocator_backend.return_value = 'cudaMallocAsync'
    assert gate('4k', 0)[1]['cache_release'] == 'unsupported-allocator-or-capture'
    assert cuda.empty_cache.call_count == 2

    cuda.get_allocator_backend.return_value = 'native'
    cuda.empty_cache.side_effect = RuntimeError('injected cache release failure')
    try:
        gate('4k', 0)
    except RuntimeError as error:
        assert str(error) == 'injected cache release failure'
    else:
        raise AssertionError('cache release failure must reach the diagnostic error handler')
    assert gate('4k', 0)[1]['cache_release'] == 'already-attempted'
    assert cuda.empty_cache.call_count == 3


def check_admission(identity):
    first = json.loads(FIRST_IDENTITY.with_name('shadow-result.json').read_text())
    pids = [worker['pid'] for worker in identity['workers']]
    records = first['records']
    assert first['service_restored'] and len(records) == 48
    fallback = summarize(records, pids)
    assert not fallback['passed'] and not fallback['errors']
    assert all(fallback['logits_only'][phase] for phase in PHASES)

    # Exercise the actual reducer using recorded geometry and synthetic equal context.
    for row in records:
        geometry = row['geometry']
        owned = sum(offset // geometry['local_padded'] == row['rank']
                    for offset in row['context_source'])
        row['context'] = dict(stock_sha256='stock', owner_stock_sha256='same',
                              owner_candidate_sha256='same', rows=owned,
                              elements=owned * geometry['width'], finite=True, changed=0)
        row['status'] = 'compared'
    assert summarize(records, pids)['passed']
    assert not summarize([row for row in records if row['phase'] == '4k'], pids)['passed']
    assert not summarize([row for row in records if row['rank'] != 7], pids)['passed']
    for key, bad in (('changed', 1), ('finite', False), ('owner_candidate_sha256', 'different')):
        mismatch = deepcopy(records)
        mismatch[0]['context'][key] = bad
        assert not summarize(mismatch, pids)['passed']


def check_rollback(directory, identity):
    run.save(directory / 'service-identity.json', identity)
    ranks = [dict(rank=rank, pid=worker['pid'], ok=True, poisoned=False)
             for rank, worker in enumerate(identity['workers'])]
    replies = [dict(ok=True, outcome='committed', txn='offline'),
               dict(participants=dict(workers=dict(ok=True, ranks=ranks)))]
    with (patch.object(run, 'SERVICE_IDENTITY'),
          patch.object(run, 'identity', return_value=[]),
          patch.object(run, 'fingerprint', return_value='stock'),
          patch.object(run, 'rpc', side_effect=replies),
          patch.object(run, 'verify_worker_state'),
          patch.object(run, 'smoke', side_effect=RuntimeError('offline client failure')),
          patch.object(run, 'restore') as restore):
        try:
            shadow(directory)
        except RuntimeError as error:
            assert str(error) == 'offline client failure'
        else:
            raise AssertionError('Supervisor swallowed the client failure')
        restore.assert_called_once()
        assert restore.call_args.args[2:] == ('stock', [], 'offline')
    report = json.loads((directory / 'shadow-result.json').read_text())
    assert report['service_restored'] and report['txn'] == 'offline'
    assert (directory / 'workload.phase').read_text() == 'idle\n'


def main():
    directory = BINDING / 'offline-plan-check'
    plan = plan_for(directory)['modules']
    first = json.loads(FIRST_IDENTITY.with_name('shadow-plan.json').read_text())['modules']
    assert plan[PCP] == first[PCP] and plan[PLUGIN] == first[PLUGIN]
    old = ast.parse(first[RUNNER]['source']).body
    new = ast.parse(plan[RUNNER]['source']).body
    exclusions = {'_tra80_directory', '_tra80_headroom', '_tra80_start'}
    assert ([ast.dump(node) for node in old if getattr(node, 'name', '') not in exclusions]
            == [ast.dump(node) for node in new if getattr(node, 'name', '') not in exclusions])
    check_headroom(plan[RUNNER]['source'])
    identity = json.loads(FIRST_IDENTITY.read_text())
    frozen = json.loads((HERE / 'candidate.json').read_text())
    validate_service(identity, frozen)
    for process in ('api', 'core', 'workers'):
        other = deepcopy(identity)
        entry = other[process][0] if process == 'workers' else other[process]
        entry['start_ticks'] += 1
        try:
            validate_service(other, frozen)
        except ValueError:
            continue
        raise AssertionError(f'Accepted different {process} start ticks')
    check_admission(identity)
    with TemporaryDirectory(prefix='offline-', dir=BINDING) as temporary:
        check_rollback(Path(temporary), identity)
    print('PASS: generated modules, frozen path, pinned identity, mock cache admission, fail-closed reducer')
    print('PASS: supervisor called rollback and recorded restoration after a mocked client failure')


if __name__ == '__main__':
    main()
