#!/usr/bin/env python3
"""Check the bounded stock-output shadow on the exact-source CPU fixture."""
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import check_candidate as fixture
from build import build
from summarize import summarize


pcp_name = fixture.PCP
TXN, = fixture.MANIFEST['accepted_txns']


def replay_factory():
    # The exact methods come from the shared fixture. Its replay uses one full
    # SWA builder. Add the second full SWA call seen in the target trace.
    source = inspect.getsource(fixture.replay)
    call = '        built_ring = ring.build(0, common_ring)'
    assert source.count(call) == 1
    source = source.replace(call, '        duplicate_swa = swab.build(0, common)\n'
                            '        exact(duplicate_swa.cache_positions, built_swa.cache_positions)\n' + call)
    expected = "['swa_positions', 'ring_keys']"
    assert source.count(expected) == 1
    source = source.replace(expected, "['swa_positions', 'swa_positions', 'ring_keys']")
    local_scope = dict(vars(fixture))
    original = fixture.global_input

    def real_prompt_extent(pcp, shape):
        batch = original(pcp, shape)
        return fixture.replace(batch, prefill_len_np=batch.prefill_len_np - 1)

    local_scope['global_input'] = real_prompt_extent
    exec(compile(source, '<TRA-81 two full SWA calls>', 'exec'), local_scope)
    return local_scope['replay']


def main():
    fixture.torch.set_num_threads(1)
    retained = json.loads((fixture.TRA80 / 'candidate.json').read_text())['modules'][pcp_name]
    modules = fixture.setup(Path(retained['base']))
    pcp, _, swa, _ = modules
    worker = fixture.RoleEndpoint('worker', rank=0)
    core = fixture.RoleEndpoint('core')
    fixture.activate(worker, TXN, {pcp_name: fixture.payload(retained)})
    baseline = fixture.checked(worker.dispatch('fingerprint', list(fixture.MODULES)))['code']
    restore = pcp.PCPManager.restore_sampled_hidden_states.__code__
    before_hash = fixture.sha(worker.lp._live_source(pcp_name).encode())
    assert before_hash == fixture.MODULES[pcp_name]['base_sha256']
    shape4 = fixture.Shape('4K x8', [4096] * 8, [0] * 8, compact=True)
    shape64 = fixture.Shape('64K warm suffix', [6656], [58880], compact=True)
    replay = replay_factory()
    before = {phase: replay(modules, shape, False) for phase, shape in (('4k', shape4), ('64k', shape64))}
    workers = [{'pid': 1000 + rank} for rank in range(8)]
    with TemporaryDirectory(dir=HERE) as tmp:
        run_dir = Path(tmp)
        phase_path = run_dir / 'workload.phase'
        spec = build(run_dir, phase_path)
        frozen = json.loads((HERE / 'generated/candidate.json').read_text())
        for name, item in spec['modules'].items():
            source = Path(item['candidate']).read_text()
            normalized = source.replace(str(phase_path), frozen['phase_file'])
            assert sha256(normalized.encode()).hexdigest() == frozen['modules'][name]['candidate_sha256']
        payload = {name: fixture.payload(item) for name, item in spec['modules'].items()}
        bad_plan = {pcp_name: {**payload[pcp_name], 'base_hash': retained['rsi']['base_hash']}}
        bad = worker.prepare({'id': 'stock-hash-is-stale', 'modules': bad_plan})
        assert not bad['ok'] and any(f['check'] == 'base_mismatch' for f in bad['findings'])
        for verb in ('prepare', 'validate', 'commit', 'proof'):
            value = {'id': 'shadow-local', 'modules': payload} if verb == 'prepare' else 'shadow-local'
            assert fixture.checked(core.dispatch(verb, value))['abstain']
        runtime = fixture.activate(worker, 'shadow-local', payload)
        assert pcp.PCPManager.restore_sampled_hidden_states.__code__ is restore
        begin = pcp._tra81_shadow_begin
        rank_shots = {}
        rank = 0

        def simulated_worker(manager, batch):
            nonlocal rank
            rank = manager.pcp_rank
            simulated_worker.shots = rank_shots.setdefault(rank, {})
            return begin(manager, batch)

        pcp._tra81_shadow_begin = simulated_worker
        with patch.object(os, 'getpid', side_effect=lambda: workers[rank]['pid']):
            phase_path.write_text('idle\n')
            assert replay(modules, shape4, False) == before['4k']
            assert not list(run_dir.glob('shadow-rank*.jsonl'))
            for phase, shape in (('4k', shape4), ('64k', shape64)):
                phase_path.write_text(phase + '\n')
                for _ in range(3):
                    assert replay(modules, shape, False) == before[phase]
            summary = summarize(run_dir, workers)
            assert summary['full_rank_shots'] == {'4k': 2, '64k': 2} and summary['passed']
            proof = fixture.checked(worker.local('proof', 'shadow-local'))['witness']
            witness = spec['witness'][0]
            assert any(key.startswith(witness + ':') and count == 96 for key, count in proof.items())
            for path in run_dir.glob('shadow-rank*.jsonl'):
                path.unlink()
            rank_shots.clear()
            phase_path.write_text('4k\n')
            proper = swa._local_pcp_cache_positions
            with patch.object(swa, '_local_pcp_cache_positions', lambda layout: proper(layout) + 1):
                assert replay(modules, shape4, False) == before['4k']
            try:
                summarize(run_dir, workers)
            except ValueError as failure:
                assert 'tensor' in str(failure), failure
            else:
                raise AssertionError('Reducer accepted a changed candidate tensor')
        pcp._tra81_shadow_begin = begin
        fixture.checked(worker.local('undo', 'shadow-local'))
        assert fixture.checked(core.dispatch('undo', 'shadow-local'))['abstain']
        assert fixture.checked(worker.local('status', TXN))['state'] == 'committed'
        assert baseline == fixture.checked(worker.dispatch('fingerprint', list(fixture.MODULES)))['code']
        assert pcp.PCPManager.restore_sampled_hidden_states.__code__ is restore
        assert not hasattr(pcp, '_tra81_shadow_compare')
        assert replay(modules, shape64, False) == before['64k']
    print(json.dumps({'outcome': 'pass', 'scope': 'stock Python builders, simulated CPU tensors and collectives',
                      'tra80_txn': TXN, 'committed_pcp_sha256': before_hash, 'disk_hash_rejected': True,
                      'shadow_prepare_line_map': runtime['prepare']['timings'][pcp_name].get('line_map_aliases'),
                      'shadow': summary, 'witness': proof, 'injected_mismatch_stock_output_kept': True,
                      'core_abstained': True, 'worker_fingerprint_restored': True}, indent=2))


if __name__ == '__main__':
    main()
