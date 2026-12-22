#!/usr/bin/env python3
"""Replay the generated TRA-80 stock runner and shadow evidence on CPU."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import torch

from check_candidate import RoleEndpoint, checked, load_modules, prove_packet_and_calls
from shadow_tra80 import HERE, PHASES, plan_for, run, shadow, summarize


def replay(directory):
    pcp, plugin, _, runner, _ = modules = load_modules()
    payload = plan_for(directory)['modules']
    endpoint = RoleEndpoint('worker', rank=0)
    txn = 'tra80-shadow-offline'
    baseline = checked(endpoint.dispatch('fingerprint', list(payload)))['code']
    shape = ('stock replay', [8, 16], [0, 0], [1, 1])
    stock = prove_packet_and_calls(modules, shape, False)
    checked(endpoint.prepare({'id': txn, 'modules': payload}))
    checked(endpoint.local('validate', txn))
    checked(endpoint.local('commit', txn))
    try:
        assert prove_packet_and_calls(modules, shape, False) == stock
        with (patch.object(torch.Tensor, 'is_cuda', True),
              patch.object(torch.cuda, 'mem_get_info', return_value=(2**30, 96 * 2**30)),
              patch.object(torch.cuda, 'memory_allocated', return_value=0),
              patch.object(torch.cuda, 'memory_reserved', return_value=0)):
            for phase in PHASES:
                sample_workers(directory, phase, pcp, plugin, runner)
            pids = [100 + rank for rank in range(8)]
            records = [json.loads(line) for path in directory.glob('worker-*.jsonl')
                       for line in path.read_text().splitlines()]
            result = summarize(records, pids)
            assert result['passed'], result
            assert result['comparison_records_by_rank'] == [2] * 8
            assert sum(row['logits']['rows'] for row in records if row['phase'] == '4k') == 3
            assert any(row['context']['rows'] > 0 for row in records)
            assert not summarize(records[1:], pids)['passed']
            records[0]['context']['changed'] = 1
            assert not summarize(records, pids)['passed']
            records[0]['context']['changed'] = 0

            next_record = sample_workers(directory, '64k', pcp, plugin, runner, low=True)
            assert next_record['status'] == 'logits-only' and next_record['logits']['changed'] == 0
            records[0].pop('context')
            records[0]['status'] = 'logits-only'
            fallback = summarize(records, pids)
            assert not fallback['passed'] and not fallback['errors']
            assert fallback['logits_only'][records[0]['phase']]
        proof = checked(endpoint.local('proof', txn))
        assert any(key.split(':')[1] == '_tra80_shadow_compared' and count == 17
                   for key, count in proof['witness'].items()), proof
    finally:
        checked(endpoint.local('undo', txn))
    checked(endpoint.lp.at_base())
    assert checked(endpoint.dispatch('fingerprint', list(payload)))['code'] == baseline
    assert prove_packet_and_calls(modules, shape, False) == stock
    return result


def sample_workers(directory, phase, pcp, plugin, runner, low=False):
    width = 5120
    padded = 3 if low else 2
    count = padded * 8 - 1
    hidden = ((torch.arange(count * width).view(count, width) % 13) - 6).to(torch.bfloat16)
    # Reverse global ordering and leave one padding row unused.
    restore = torch.arange(count - 1, -1, -1)
    local = torch.empty((padded * 8, width), dtype=torch.bfloat16)
    local[restore] = hidden
    local[-1].zero_()
    logits_rows = torch.tensor([0, 3, 7])
    length = 4096 if phase == '4k' else 65536
    computed = 0 if phase == '4k' else 58880
    batch = NS(num_tokens=count, num_reqs=1, req_ids=['request'], num_draft_tokens=0,
               prefill_len_np=np.array([length]), num_computed_prefill_tokens_np=np.array([computed]),
               num_scheduled_tokens=np.array([count]), logits_indices=logits_rows,
               is_prefilling_np=np.array([True]), idx_mapping_np=np.array([0]))
    model = plugin.HcuDSparkDeepseekV41ForCausalLM()
    model.combine_hidden_states = lambda concatenated: concatenated[:, :width] * 2
    model.get_pcp_context_projector = lambda _: model._project_pcp_context
    model.model = NS(main_proj=NS(weight=torch.zeros((2, 3), dtype=torch.bfloat16), bias=None,
                                   quant_method=object()), main_norm=NS(weight=torch.ones(2)))
    draft = NS(model=model, hidden_states=hidden * 2, context_positions=torch.arange(count),
               _context_slot_mappings=torch.arange(count)[None, :], _layer_group_idx=None)
    (directory / 'workload.phase').write_text(phase + '\n')
    for rank in range(1 if low else 8):
        manager = pcp.PCPManager()
        manager._global_batch = batch
        manager._hidden_restore_idx = restore
        manager.pcp_world_size, manager.pcp_rank = 8, rank
        live = NS(pcp_manager=manager, speculator=draft, pp_handler=None, batch_sharder=None,
                  _draft_workspace_lane=0, vllm_config=None,
                  prompt_logprobs_worker=NS(uses_prompt_logprobs=np.array([False]), token_id_scores={}))
        activations = local[rank * padded:(rank + 1) * padded]
        runner._tra80_start.attempts = {}
        abi = runner._tra80_weight_abi(model.model)
        assert abi['tensors']['projection']['shape'] == [2, 3]
        abi = {**abi, 'tensors': {**abi['tensors'], 'projection': {
            **abi['tensors']['projection'], 'shape': [5120, 15360]}}}
        with (patch('os.getpid', return_value=100 + rank),
              patch.object(torch.cuda, 'mem_get_info', return_value=((0 if low else 2**30), 96 * 2**30)),
              patch.object(runner, '_tra80_weight_abi', return_value=abi)):
            shadow = runner._tra80_start(live, 0, activations, [activations] * 3)
            assert shadow is not None
            assert runner._tra80_start(live, 0, activations, [activations] * 3) is None
            assert runner._tra80_start(live, 1, activations, [activations] * 3) is None
            shadow = runner._tra80_stock_logits(shadow, hidden)
            runner._tra80_finish(shadow, draft)
    return json.loads((directory / 'worker-100.jsonl').read_text().splitlines()[-1])


def check_supervisor_rollback(directory):
    pids = list(range(100, 108))
    service = dict(node='nmz16', head=['8f64168', '6a1648f'],
                   workers=[dict(pid=pid) for pid in pids])
    run.save(directory / 'service-identity.json', service)
    ranks = [dict(rank=rank, pid=pid, ok=True, poisoned=False) for rank, pid in enumerate(pids)]
    replies = [dict(ok=True, outcome='committed', txn='trial'),
               dict(participants=dict(workers=dict(ok=True, ranks=ranks)))]
    with (patch.object(run, 'SERVICE_IDENTITY'),
          patch.object(run, 'identity', return_value=[]),
          patch.object(run, 'fingerprint', return_value='stock'),
          patch.object(run, 'rpc', side_effect=replies),
          patch.object(run, 'verify_worker_state'),
          patch.object(run, 'smoke', side_effect=RuntimeError('client aborted')) as smoke,
          patch.object(run, 'restore') as restore):
        try:
            shadow(directory)
        except RuntimeError as error:
            assert str(error) == 'client aborted'
        else:
            raise AssertionError('smoke failure was swallowed')
        restore.assert_called_once()
        assert restore.call_args.args[2:] == ('stock', [], 'trial')
        assert Path(smoke.call_args.args[1][0]).name == 'shadow_client.py'
    report = json.loads((directory / 'shadow-result.json').read_text())
    assert report['service_restored'] and report['txn'] == 'trial'
    assert (directory / 'workload.phase').read_text() == 'idle\n'


if __name__ == '__main__':
    torch.set_num_threads(1)
    with TemporaryDirectory(prefix='shadow-offline-', dir=HERE) as temporary:
        result = replay(Path(temporary))
        check_supervisor_rollback(Path(temporary))
    print(json.dumps({'outcome': 'pass', 'scope': 'CPU, mock GPU allocator and workers, local RSI',
                      'stock_replay': 'unchanged before, during and after install',
                      'supervisor_rollback': 'verified with injected client failure',
                      'evidence': result}, indent=2))
