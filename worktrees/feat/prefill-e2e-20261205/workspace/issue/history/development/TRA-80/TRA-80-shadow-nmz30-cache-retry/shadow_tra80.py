#!/usr/bin/env python3
"""Build and supervise the nmz30 TRA-80 allocator-cache retry."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
from textwrap import dedent, indent

BINDING = Path(__file__).resolve().parent
HERE = BINDING.parent
NODE = 'nmz30'
PROFILE = HERE.parents[3] / 'ifb/p/test_prof_p/20261206_134918_9FHgbQ'
CTL = '/tmp/ifb-rsipod.TdhR8dkP/ctl'
FIRST_IDENTITY = (HERE / 'TRA-80-shadow-nmz30-20261206_134918_9FHgbQ'
                  / 'shadow-nmz30-TRA-80-20261206_141222-q3xWSGik' / 'service-identity.json')
sys.path.insert(0, str(HERE.parents[1] / 'rps-tools'))
import run
from kernel.locate import text_hash

RUNNER = 'vllm.v1.worker.gpu.model_runner'
PCP = 'vllm.v1.worker.gpu.pcp_manager'
PLUGIN = 'hcu_vllm_das.models.dsv41_dspark'
DEADLINE = {'phase2_deadline_s': 20}
RANKS = set(range(8))
PHASES = ('4k', '64k')


def insert(source, anchor, addition):
    if source.count(anchor) != 1:
        raise ValueError(f'Unexpected frozen source anchor {anchor!r}')
    return source.replace(anchor, addition + anchor)


def between(source, start, end):
    if source.count(start) != 1 or source.count(end) != 1:
        raise ValueError(f'Unexpected frozen source range {start!r} to {end!r}')
    return source.split(start, 1)[1].split(end, 1)[0]


def plan_for(directory):
    frozen = json.loads((HERE / 'candidate.json').read_text())
    base, candidate, modules = {}, {}, {}
    for name, edit in frozen['modules'].items():
        base[name] = Path(edit['base']).read_text()
        raw = Path(edit['candidate']).read_bytes()
        if (text_hash(base[name]) != edit['rsi']['base_hash']
                or hashlib.sha256(raw).hexdigest() != edit['candidate_sha256']):
            raise ValueError(f'Frozen TRA-80 source changed for {name}')
        candidate[name] = raw.decode()
        modules[name] = {'on': edit['on'], **edit['rsi']}

    gate = between(candidate[RUNNER], '\n        if self.pcp_manager is not None:\n'
                   '            input_batch = self.pcp_manager.global_batch\n',
                   '            if project_pcp_context is None:\n                hidden_states,')
    helpers = ('def _tra80_projector(self, num_spec_tokens, aux_hidden_states, input_batch):\n'
               '    project_pcp_context = None\n' + indent(dedent(gate), '    ')
               + '    return project_pcp_context\n\n\n'
               + f'def _tra80_directory():\n    return {str(directory)!r}\n\n\n'
               + (BINDING / 'shadow_worker.py').read_text().split('\n\n', 1)[1].lstrip('\n') + '\n\n')
    runner = insert(base[RUNNER], 'class GPUModelRunner(LoRAModelRunnerMixin):', helpers)
    runner = insert(runner, '        if self.pcp_manager is not None:\n'
                    '            hidden_states, aux_hidden_states, input_batch = (\n',
                    '        shadow = None\n'
                    '        if self.pcp_manager is not None:\n'
                    '            shadow = _tra80_start(self, num_spec_tokens, hidden_states, aux_hidden_states)\n')
    runner = insert(runner, '        sampler_output, num_sampled, num_rejected = self.sample(\n'
                    '            hidden_states, input_batch, grammar_output\n',
                    '        if shadow is not None:\n'
                    '            shadow = _tra80_stock_logits(shadow, hidden_states)\n\n')
    runner = insert(runner, '            if num_spec_tokens < self.num_speculative_steps:\n',
                    '            if shadow is not None:\n'
                    '                _tra80_finish(shadow, self.speculator)\n')

    packet = between(candidate[PCP], '    def restore_sampled_hidden_states(\n',
                     '        gathered = get_pcp_group().all_gather(local, dim=0)\n')
    pcp = insert(base[PCP], '    def get_draft_input_buffers(\n',
                 '    def _tra80_local_sample_packet(\n' + packet + '        return local\n\n')
    for name, source in ((RUNNER, runner), (PCP, pcp), (PLUGIN, candidate[PLUGIN])):
        compile(source, name, 'exec', dont_inherit=True)
        modules[name]['source'] = source
    return {'modules': modules}


def summarize(records, pids):
    batches = {}
    errors = []
    for row in records:
        rank, phase = row['rank'], row['phase']
        if rank not in RANKS or row['pid'] != pids[rank] or phase not in PHASES:
            raise ValueError(f'Unexpected worker record {row}')
        if row['status'] == 'error':
            errors.append({'phase': phase, 'rank': rank, 'error': row['error']})
        if row['status'] not in ('compared', 'logits-only'):
            continue
        batch = batches.setdefault((phase, row['batch']), {})
        if rank in batch:
            raise ValueError(f'Duplicate evidence for {phase} {row["batch"]} rank {rank}')
        batch[rank] = row
        for key in ('logits', 'context'):
            data = row.get(key)
            if data is None:
                continue
            if data['changed'] or not data['finite'] or data['owner_stock_sha256'] != data['owner_candidate_sha256']:
                errors.append(dict(phase=phase, rank=rank, batch=row['batch'],
                                   reason=f'{key} BF16 mismatch or nonfinite', **data))

    complete = {phase: [] for phase in PHASES}
    logits_only = {phase: [] for phase in PHASES}
    weights = set()
    for (phase, step), batch in batches.items():
        if set(batch) != RANKS:
            continue
        prototype = batch[0]
        shared = ('geometry', 'logits_rows', 'logits_source', 'context_rows', 'context_source',
                  'restore_sha256', 'weight_abi')
        if any(row[key] != prototype[key] for row in batch.values() for key in shared):
            errors.append(dict(phase=phase, batch=step, reason='inconsistent geometry, restore map or weights'))
            continue
        geometry = prototype['geometry']
        weight = prototype['weight_abi']['tensors']['projection']
        if weight['shape'] != [5120, 15360] or weight['dtype'] != 'torch.bfloat16':
            errors.append(dict(phase=phase, batch=step, reason='unexpected projection weight ABI'))
            continue
        weights.add(json.dumps(prototype['weight_abi'], sort_keys=True))
        valid = True
        keys = ('logits', 'context') if all('context' in row for row in batch.values()) else ('logits',)
        for key in keys:
            source = prototype[f'{key}_source']
            hashes = {row[key]['stock_sha256'] for row in batch.values()}
            for rank, row in batch.items():
                owner_rows = sum(offset // geometry['local_padded'] == rank for offset in source)
                if row[key]['rows'] != owner_rows or row[key]['elements'] != owner_rows * geometry['width']:
                    valid = False
            if len(hashes) != 1:
                valid = False
        if not valid:
            errors.append(dict(phase=phase, batch=step, reason='inconsistent stock rows or owner coverage'))
            continue
        target = complete if 'context' in keys else logits_only
        target[phase].append(dict(batch=step, **geometry, logits_rows=len(prototype['logits_rows']),
                                  context_rows=len(prototype['context_rows']) if 'context' in keys else 0,
                                  projection_skipped_ranks=[r for r, row in batch.items() if 'context' not in row]))
    if len(weights) > 1:
        errors.append({'reason': 'weights differ across compared batches'})
    counts = [sum(row['rank'] == rank and row['status'] in ('compared', 'logits-only') for row in records)
              for rank in range(8)]
    return dict(passed=not errors and all(complete.values()), complete=complete,
                logits_only=logits_only, errors=errors,
                comparison_records_by_rank=counts)


def validate_service(service, frozen):
    if (service['node'] != NODE or service['ctl'] != CTL
            or service['profile_run'] != str(PROFILE)):
        raise ValueError(f'Pinned identity must describe {NODE}:1659 with profile {PROFILE} and ctl {CTL}')
    if (len(service['head']) != 2
            or any(len(head) < 7 or not frozen['bases'][repo].startswith(head)
                   for repo, head in zip(('vllm-hcu', 'adapter-das'), service['head']))):
        raise ValueError('Pinned identity must match the frozen plugin and adapter heads')
    first = json.loads(FIRST_IDENTITY.read_text())
    if any(service[key] != first[key] for key in ('api', 'core', 'workers')):
        raise ValueError('Retry requires the first attempt API 26056, Core 26713 and worker incarnations')


def shadow(directory):
    run.SERVICE_IDENTITY = directory / 'service-identity.json'
    service = json.loads(run.SERVICE_IDENTITY.read_text())
    frozen = json.loads((HERE / 'candidate.json').read_text())
    validate_service(service, frozen)
    plan = plan_for(directory)
    run.save(directory / 'shadow-plan.json', plan)
    modules = list(plan['modules'])
    before = run.identity(directory / 'before', frozen['accepted_txns'])
    baseline = run.fingerprint(directory, modules, 'baseline-fingerprint')
    installed = None
    pids = [row['pid'] for row in service['workers']]
    report = {'outcome': 'error', 'service_restored': False}
    try:
        reply = run.rpc(directory, 'txn', 'install', check=False, plan=plan, **DEADLINE)
        installed = reply.get('txn') if reply.get('outcome') == 'committed' else None
        if not reply['ok'] or not installed:
            raise RuntimeError('RSI rejected the TRA-80 shadow plan')
        report['txn'] = installed
        run.identity(directory / 'after-install', before + [installed])
        run.verify_worker_state(directory, installed, 'installed-workers', 'committed')
        hook = HERE.parent / 'TRA-78' / 'shadow_client.py'
        run.smoke(directory / 'diagnostic', (str(hook), str(directory / 'workload.phase')))
        records = []
        for path in sorted(directory.glob('worker-*.jsonl')):
            records.extend(json.loads(line) for line in path.read_text().splitlines())
        result = summarize(records, pids)
        report.update(evidence=result, records=records)
        proof = run.rpc(directory, 'prove', check=False, txn=installed)
        witnesses = proof['receipt']['witness']
        counts = [sum(count for key, count in witnesses.get(f'workers/rank{rank}', {}).items()
                      if key.startswith(f'{RUNNER}:_tra80_shadow_compared:')) for rank in range(8)]
        report['rsi_comparisons_by_rank'] = counts
        if not result['passed'] or counts != result['comparison_records_by_rank']:
            report['outcome'] = 'shadow evidence incomplete or mismatched'
            raise RuntimeError('TRA-80 shadow evidence incomplete or mismatched')
        report['outcome'] = 'sampled mechanism matched'
    except BaseException as error:
        report['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        try:
            (directory / 'workload.phase').write_text('idle\n')
        finally:
            try:
                run.restore(directory, modules, baseline, before, installed, phase2=DEADLINE)
                run.identity(directory / 'end', before)
                restored = run.rpc(directory, 'at_base', 'restored-at-base')['participants']['workers']
                ranks = sorted(restored['ranks'], key=lambda row: row['rank'])
                if (not restored['ok'] or [row['rank'] for row in ranks] != list(range(8))
                        or [row['pid'] for row in ranks] != pids
                        or any(not row['ok'] or row['poisoned'] for row in ranks)):
                    raise RuntimeError('Eight-rank at_base restoration unverified')
                report['service_restored'] = True
            except Exception:
                report['outcome'] = 'service restoration unverified'
                raise
            finally:
                run.save(directory / 'shadow-result.json', report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--execute', action='store_true', help='Run through the owner launcher on nmz30')
    args = parser.parse_args()
    directory = args.directory.resolve()
    if directory.parent != BINDING or not directory.is_dir():
        parser.error(f'Use an existing run directory directly under {BINDING.name}')
    if args.execute:
        if os.environ.get('TRA80_SHADOW_OWNER_RUN') != '1':
            parser.error('The owner launcher must hold both existing node locks')
        os.environ.update(NO_PROXY='127.0.0.1,localhost', no_proxy='127.0.0.1,localhost')
        signal.signal(signal.SIGTERM, lambda *_: sys.exit('Received SIGTERM'))
        shadow(directory)
    else:
        run.save(directory / 'shadow-plan.json', plan_for(directory))


if __name__ == '__main__':
    main()
