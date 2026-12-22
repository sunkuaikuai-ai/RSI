"""Exercise the frozen TRA-79 modules with CPU doubles and real RSI."""

import ast
from concurrent.futures import Future
from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path
import pickle
import sys
from types import CodeType, FunctionType, ModuleType, SimpleNamespace as NS
from collections.abc import Callable
import time
from typing import Any

from kernel.locate import content_hash, text_hash
from rsipod.lab import RoleEndpoint

HERE = Path(__file__).resolve().parent

CORE = 'vllm.v1.executor.multiproc_executor'
WORKER = 'hcu_adapter.bridges.vllm_worker'
VLLM = HERE.parents[8] / 'vllm/vllm'


def stub(name, **bindings):
    if name not in sys.modules:
        module = ModuleType(name)
        module.__path__ = []
        sys.modules[name] = module
        parent, _, attr = name.rpartition('.')
        if parent:
            setattr(stub(parent), attr, module)
    module = sys.modules[name]
    vars(module).update(bindings)
    return module


def load(name, path):
    parent, _, attr = name.rpartition('.')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    setattr(stub(parent), attr, module)
    spec.loader.exec_module(module)
    return module


@dataclass
class DraftTokenIds:
    req_ids: list
    draft_token_ids: list


@dataclass
class ModelRunnerOutput:
    req_ids: list
    sampled_token_ids: list


class AsyncOutput:
    def __init__(self, output):
        self.model_runner_output = output


class OfficialWorker:
    def sample_tokens(self, grammar_output):
        if self.failure:
            raise ValueError('sampling failed')
        self.model_runner.execute_model_state = None
        self.model_runner.draft_tokens_handler = self.handler
        return self.result


class FutureWrapper(Future):
    def __init__(self, _, get_response, aggregate):
        super().__init__()
        self.receive = lambda: aggregate(get_response())

    def result(self):
        return self.receive()


def source_method(path, class_name, name):
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == class_name)
    method = next(node for node in cls.body
                  if isinstance(node, ast.FunctionDef) and node.name == name)
    module = ast.Module(body=[ast.parse('from __future__ import annotations').body[0],
                              method], type_ignores=[])
    scope = {'DraftTokenIds': DraftTokenIds}
    exec(compile(ast.fix_missing_locations(module), str(path), 'exec'), scope)
    return scope[name]


def load_modules():
    importlib.import_module(CORE)
    stub('torch')
    stub('vllm.config', set_current_vllm_config=None)
    stub('vllm.v1.worker.gpu_worker', Worker=OfficialWorker)
    stub('vllm.v1.worker.gpu.async_utils', AsyncOutput=AsyncOutput)
    stub('hcu_adapter.bridges.vllm_mhc', check_graph_providers=lambda: None,
         prepare_weight_mutation=None)
    stub('hcu_adapter.bridges.vllm_model_load', dispatch_model_mutation=None,
         dispatch_post_model_load=None)
    stub('hcu_adapter.features.dsv41.v41_fp8_indexer', check_graph_fp4_provider=lambda: None)
    path = HERE / 'core.base.py'
    core = stub(CORE, __file__=str(path), Executor=object, Callable=Callable,
                Any=Any, KVOutputAggregator=object, ECOutputAggregator=object,
                FutureWrapper=FutureWrapper, time=time,
                WorkerProc=NS(ResponseStatus=NS(SUCCESS='success', FAILURE_WITH_KV_OUTPUT='kv-error')),
                ModelRunnerOutput=ModelRunnerOutput, DraftTokenIds=DraftTokenIds)
    compiled = compile(path.read_text(), str(path), 'exec', dont_inherit=True)
    cls = next(x for x in compiled.co_consts
               if isinstance(x, CodeType) and x.co_name == 'MultiprocExecutor')
    method = next(x for x in cls.co_consts
                  if isinstance(x, CodeType) and x.co_name == 'collective_rpc')
    rpc = FunctionType(method, vars(core), argdefs=(None, (), None, False, None, None, None))
    core.MultiprocExecutor = type('MultiprocExecutor', (), {'collective_rpc': rpc, '__module__': CORE})
    return core, load(WORKER, HERE / 'worker.base.py')


def main():
    executor_module, worker_module = load_modules()
    with open(HERE / 'core.base.py') as f:
        core_line = next(n for n, line in enumerate(f, 1) if '    def collective_rpc(' in line)
    with open(HERE / 'worker.base.py') as f:
        worker_line = next(n for n, line in enumerate(f, 1) if '    def sample_tokens(' in line)
    plan = {'id': 'tra-79-local', 'modules': {}}
    for role, module, target, line in (
        ('core', CORE, 'MultiprocExecutor.collective_rpc', core_line),
        ('worker', WORKER, 'Worker.sample_tokens', worker_line),
    ):
        plan['modules'][module] = {
            'on': [role], 'base_hash': text_hash((HERE / f'{role}.base.py').read_text()),
            'targets': [[target, line]], 'source': (HERE / f'{role}.candidate.py').read_text(),
        }

    get_drafts = source_method(VLLM / 'v1/worker/gpu/spec_decode/utils.py',
                               'DraftTokensHandler', 'get_draft_tokens')
    update_drafts = source_method(VLLM / 'v1/core/sched/scheduler.py',
                                  'Scheduler', 'update_draft_token_ids')
    executor = executor_module.MultiprocExecutor()
    snap = HERE.parents[2] / 'recovery-nmz16-20261205_210655_E8jK7e/service-identity.json'
    live = json.loads(snap.read_text())['fingerprints']
    key = f'{CORE}:MultiprocExecutor.collective_rpc:{core_line}'
    assert content_hash(executor.collective_rpc.__code__) == live[CORE]['core']['code'][key][0]
    workers = [worker_module.Worker() for _ in range(8)]
    for worker in workers:
        worker.vllm_config = NS(
            use_v2_model_runner=True, kv_transfer_config=None, ec_transfer_config=None,
            model_config=NS(enforce_eager=True, quantization='hcu_dsv41_ct_w4a8'),
            scheduler_config=NS(async_scheduling=False),
            speculative_config=NS(use_dspark=lambda: True),
            parallel_config=NS(data_parallel_size=1, pipeline_parallel_size=1,
                               prefill_context_parallel_size=8),
        )
        worker.model_runner = NS()
        worker.failure = False
    sample = [worker.sample_tokens for worker in workers]
    rpc = executor.collective_rpc
    original = (rpc.__func__.__code__, sample[0].__func__.__code__)
    broadcasts = []
    replies = []

    def enqueue(message):
        method, args, kwargs, rank = message
        broadcasts.append(method)
        if method == 'sample_tokens':
            out = [fn(*args, **kwargs).model_runner_output for fn in sample][rank]
        elif method == 'take_draft_token_ids':
            out = [get_drafts(w.model_runner.draft_tokens_handler) for w in workers][rank]
        else:
            out = None
        replies.append(pickle.dumps(out, protocol=pickle.HIGHEST_PROTOCOL))

    executor.rpc_broadcast_mq = NS(enqueue=enqueue)
    executor.response_mqs = [NS(dequeue=lambda **_: ('success', pickle.loads(replies.pop(0))))]
    executor.output_rank = 0
    executor.is_failed = False
    executor.futures_queue = None

    def prime(k=0, mismatch=False, structured=False):
        for worker in workers:
            req_ids = ['live', 'finished', 'gone', 'decode']
            worker.result = AsyncOutput(ModelRunnerOutput(req_ids, [[], [21], [], [34]]))
            worker.model_runner.execute_model_state = NS(num_spec_tokens_to_schedule=k)
            worker.handler = NS(
                req_ids=list(req_ids) if mismatch else req_ids,
                num_draft_tokens=k,
                draft_tokens_np=NS(tolist=lambda: [[31] for _ in req_ids]) if structured else None,
                copy_event=NS(synchronize=lambda: None),
            )

    def run_drafts(*, k=0, mismatch=False, structured=False, interrupt=False,
                   async_rpc=False, grammar=None):
        prime(k, mismatch, structured)
        out = rpc('sample_tokens', args=(grammar,), unique_reply_rank=0,
                  non_block=async_rpc)
        if async_rpc:
            out = out.result()
        if interrupt:
            rpc('execute_model', unique_reply_rank=0)
        reply = rpc('take_draft_token_ids', unique_reply_rank=0)
        validations = []
        requests = {
            name: NS(is_finished=lambda name=name: name == 'finished',
                     is_prefill_chunk=name == 'live', spec_token_ids=[12])
            for name in ('live', 'finished', 'decode')
        }

        def validate(req, ids):
            validations.append(list(ids))
            return ids

        update_drafts(NS(requests=requests, structured_output_manager=NS(validate_tokens=validate)),
                      reply)
        out.__dict__.pop('_hcu_empty_drafts', None)
        return out, reply, [r.spec_token_ids for r in requests.values()], validations

    baseline = run_drafts()
    assert broadcasts == ['sample_tokens', 'take_draft_token_ids']
    assert baseline[2:] == ([[], [12], []], [[]])
    participants = [RoleEndpoint('core'), RoleEndpoint('worker', rank=0)]
    roles = list(zip(participants, plan['modules']))
    fingerprints = [p.dispatch('fingerprint', [module])['code'] for p, module in roles]
    for participant in participants:
        ready = participant.prepare(plan)
        assert ready['ok'] and not ready['findings'], ready
        result = participant.local('commit', plan['id'])
        assert result['ok'] and not result['findings'], result
    assert rpc.__func__.__code__ is not original[0]
    assert sample[0].__func__.__code__ is not original[1]

    broadcasts.clear()
    assert run_drafts() == baseline
    assert broadcasts == ['sample_tokens']
    for options in ({'k': 5}, {'mismatch': True}, {'structured': True},
                    {'interrupt': True}, {'async_rpc': True}, {'grammar': object()}):
        broadcasts.clear()
        result = run_drafts(**options)
        assert broadcasts[0] == 'sample_tokens' and broadcasts[-1] == 'take_draft_token_ids'
        assert len(broadcasts) == (3 if options.get('interrupt') else 2)
        assert result[0].sampled_token_ids == baseline[0].sampled_token_ids
    executor.is_failed = True
    try:
        rpc('take_draft_token_ids', unique_reply_rank=0)
    except RuntimeError as error:
        assert 'Executor failed' in str(error)
    else:
        raise AssertionError('Executor failure was bypassed')
    executor.is_failed = False

    proofs = [p.local('proof', plan['id']) for p in participants]
    assert any('_empty_draft_reply' in key and n == 1
               for key, n in proofs[0]['witness'].items()), proofs[0]
    assert any('_mark_empty_drafts' in key and n >= 8
               for key, n in proofs[1]['witness'].items()), proofs[1]
    for (participant, module), expected in zip(reversed(roles), reversed(fingerprints)):
        assert participant.local('undo', plan['id'])['ok']
        assert participant.lp.at_base()['ok']
        assert participant.dispatch('fingerprint', [module])['code'] == expected
    assert (rpc.__func__.__code__, sample[0].__func__.__code__) == original
    assert '_hcu_empty_draft_req_ids' not in vars(executor)
    broadcasts.clear()
    assert run_drafts() == baseline and broadcasts == ['sample_tokens', 'take_draft_token_ids']

    live_plan = {'accepted_txns': [], 'phase2_deadline_s': 20, 'modules': {},
                 'witness': [WORKER + ':_mark_empty_drafts'],
                 'core_witness': [CORE + ':_empty_draft_reply']}
    for module, spec in plan['modules'].items():
        role = spec['on'][0]
        live_plan['modules'][module] = {
            'base': str(HERE / f'{role}.base.py'), 'candidate': str(HERE / f'{role}.candidate.py'),
            'on': spec['on'], 'rsi': {key: spec[key] for key in ('targets', 'base_hash')},
        }
    (HERE / 'candidate.json').write_text(json.dumps(live_plan, indent=2) + '\n')
    print(json.dumps({'candidate_ipc': ['sample_tokens'], 'stock_ipc': broadcasts,
                      'cpu_mock_worker_invocations': 8, 'fallback_cases': 6,
                      'scheduler_state_equal': True, 'code_and_fingerprints_restored': True,
                      'core_witness': proofs[0]['witness'], 'worker_witness': proofs[1]['witness']}))


if __name__ == '__main__':
    main()
