#!/usr/bin/env python3
"""Verify unchanged Worker ABI and measure full SchedulerOutput MQ pickle cost."""
import ast
from contextlib import contextmanager
import copyreg
from importlib import import_module
import io
import json
import os
import pickle
from random import Random
from statistics import median
import sys
from time import perf_counter_ns
from types import ModuleType, SimpleNamespace as NS
from typing import Any

from check_workload_witness import deltas
from freeze_candidate import HERE, MODULE, PROJECT, RETAINED, SOURCE_CORE, git, sha

assert all(os.environ.get(key) == '' for key in
           ('CUDA_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES'))
sys.path.insert(0, str(PROJECT / 'data/frameworks/rsibox/core/livelab'))
from kernel.locate import content_hash
from rsipod.lab import RoleEndpoint

MANIFEST = json.loads((HERE / 'candidate.json').read_text())
WIRE = MANIFEST['modules'][MODULE]


def stub(name, **values):
    if name not in sys.modules:
        package, _, leaf = name.rpartition('.')
        mod = sys.modules[name] = ModuleType(name)
        mod.__package__ = package
        mod.__path__ = []
        if package:
            setattr(stub(package), leaf, mod)
    mod = sys.modules[name]
    vars(mod).update(values)
    return mod


def load(path, module, selected=None):
    source = path.read_bytes()
    body = ast.parse(source)
    if selected is not None:
        for node in body.body:
            if isinstance(node, ast.ClassDef) and node.name in selected:
                methods = selected[node.name]
                if methods is not None:
                    node.body = [entry for entry in node.body if getattr(entry, 'name', '') in methods]
        body.body = [node for node in body.body if getattr(node, 'name', '') in selected
                     or isinstance(node, ast.ImportFrom) and node.module == '__future__']
    module.__file__ = str(path)
    exec(compile(body, str(path), 'exec', dont_inherit=True), vars(module))


def read_core(relative):
    source = git('vllm', 'show', f'{SOURCE_CORE}:vllm/{relative}')
    path = HERE / ('fixture.' + relative.replace('/', '.'))
    if path.exists():
        assert path.read_bytes() == source
    else:
        path.write_bytes(source)
    return path


def checked(reply):
    assert reply['ok'] and not reply.get('findings'), reply
    return reply


def setup():
    stub('vllm.config.ec_manager_config', EncoderCacheManagerMetadata=object)
    stub('vllm.multimodal.utils', strip_covered_mm_data=lambda items, *args, **kwargs: items)
    stub('vllm.utils.tensor_schema', TensorSchema=object)
    output = stub('vllm.v1.core.sched.output')
    load(read_core('v1/core/sched/output.py'), output)
    base = HERE / (MODULE + '.base.py')
    # RSI must stage imports from the full replacement source. Supply all
    # unrelated vLLM/runtime bindings while keeping real stdlib imports.
    core = stub(MODULE, Executor=object)
    for node in ast.parse(base.read_bytes()).body:
        if isinstance(node, ast.ImportFrom) and node.module != '__future__' and node.module.startswith('vllm'):
            owner = stub(node.module)
            for item in node.names:
                value = getattr(owner, item.name, object)
                setattr(owner, item.name, value)
                setattr(core, item.asname or item.name, value)
        elif isinstance(node, ast.Import):
            for item in node.names:
                try:
                    import_module(item.name)
                except ModuleNotFoundError:
                    stub(item.name)
    stub('vllm.envs', VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=60)
    from concurrent.futures import Future
    core.Future = Future
    core.Any = Any
    core.Executor = object
    core.envs = sys.modules['vllm.envs']
    core.logger = NS(exception=lambda *a: None)
    core.get_watch_dog = lambda: NS(feed=lambda: None)
    load(base, core, {'MultiprocExecutor': {'execute_model'},
                      'WorkerProc': {'_execute_worker_rpc'}})
    queue = stub('vllm.distributed.device_communicators.shm_broadcast',
                 pickle=pickle, PickleBuffer=pickle.PickleBuffer, SizedBuffer=object,
                 io=io, copyreg=copyreg, torch=NS(Tensor=type('CPUFakeTensor', (), {})),
                 _reduce_tensor=object, Any=Any, zmq=NS(Socket=object),
                 to_bytes_big=lambda n, width: n.to_bytes(width, 'big'),
                 from_bytes_big=lambda buf: int.from_bytes(buf, 'big'))
    load(read_core('distributed/device_communicators/shm_broadcast.py'), queue,
         {'MessageQueue': {'enqueue', 'dequeue', 'recv'}})
    scheduler = stub('vllm.v1.core.sched.scheduler', itertools=__import__('itertools'),
                     Request=object, SchedulerInterface=object, KVCacheBlocks=object, CachedRequestData=output.CachedRequestData)
    load(read_core('v1/core/sched/scheduler.py'), scheduler,
         {'Scheduler': {'_make_cached_request_data'}})
    runner = stub('vllm.v1.worker.gpu.model_runner', SchedulerOutput=output.SchedulerOutput,
                  LoRAModelRunnerMixin=object)
    # Only the method is used. Replace the otherwise unrelated base class.
    path = read_core('v1/worker/gpu/model_runner.py')
    node, = (n for n in ast.parse(path.read_bytes()).body if getattr(n, 'name', '') == 'GPUModelRunner')
    node.bases = []
    node.body = [n for n in node.body if getattr(n, 'name', '') == 'add_requests']
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec', dont_inherit=True), vars(runner))
    return output, core, queue, scheduler, runner


class Ring:
    def __init__(self, max_chunk):
        self.buf = bytearray(max_chunk)
        self.max_chunk_bytes = max_chunk

    @contextmanager
    def access(self, *args):
        yield memoryview(self.buf)


class Socket:
    def send_multipart(self, buffers, copy):
        self.buffers = [bytes(buf) for buf in buffers]

    def recv_multipart(self, copy):
        return self.buffers

    def poll(self, timeout):
        return True


def mq(klass, max_chunk=16 * 1024 * 1024):
    ring, socket = Ring(max_chunk), Socket()
    return klass.__new__(klass), dict(_is_writer=True, _is_local_reader=True,
        _is_remote_reader=False, n_local_reader=8, n_remote_reader=0,
        tensor_arena=None, buffer=ring, acquire_read=ring.access, acquire_write=ring.access,
        local_socket=socket, _spin_condition=NS(notify=lambda: None))


def fixture(output, name, tokens, *, computed=0, prefill=None, **kwargs):
    if prefill is None:
        prefill = tokens.copy() if tokens is not None else [0, 0]
    row = NS(request_id=name, prompt_token_ids=tokens, prompt_is_token_ids=None,
             prompt_embeds=None, num_computed_tokens=computed, mm_features=[],
             sampling_params=NS(max_tokens=1), pooling_params=None, lora_request=None,
             replay_start=0)
    vars(row).update(kwargs)
    return output.NewRequestData.from_request(row, ([17, 18], [910]), prefill)


def batch(output, *rows, lengths=None):
    o = output.SchedulerOutput.make_empty()
    o.scheduled_new_reqs = list(rows)
    o.num_scheduled_tokens = dict(zip((r.req_id for r in rows),
                                     lengths or [32] * len(rows), strict=True))
    o.total_num_scheduled_tokens = sum(o.num_scheduled_tokens.values())
    return o


def config(**changes):
    settings = NS(use_v2_model_runner=True, kv_transfer_config=None, ec_transfer_config=None,
                  scheduler_config=NS(async_scheduling=False), speculative_config=NS(method='dspark'),
                  model_config=NS(enforce_eager=True, quantization='hcu_dsv41_ct_w4a8'),
                  parallel_config=NS(prefill_context_parallel_size=8, data_parallel_size=1,
                      pipeline_parallel_size=1, tensor_parallel_size=1, decode_context_parallel_size=1))
    for path, value in changes.items():
        owner, _, attr = path.rpartition('.')
        setattr(getattr(settings, owner) if owner else settings, attr, value)
    return settings


def runner_state(module):
    runner = module.GPUModelRunner()
    installed = {}
    tokens = {}
    def add_request(**kw):
        assert type(kw['all_token_ids']) is list
        tokens[kw['req_id']] = kw
        installed[kw['req_id']] = len(installed)
    runner._remove_request = lambda req: tokens.pop(req, None)
    runner.req_states = NS(add_request=add_request, req_id_to_index=installed,
                           apply_staged_writes=lambda: None)
    runner.adaptive_verification = runner.pooling_runner = runner.encoder_cache = runner.sampler = None
    runner.is_last_pp_rank = False
    runner.model_state = NS(add_request=lambda *_: None, apply_staged_writes=lambda: None)
    runner.block_tables = NS(append_block_ids=lambda *a, **kw: None)
    runner.lora_state = NS(add_request=lambda *_: None)
    return runner, tokens


def replay(core, queue_mod, runner_mod, rpc, scheduler_output, *, chunk=16 * 1024 * 1024,
           workers=None):
    queue, settings = mq(queue_mod.MessageQueue, chunk)
    vars(queue).update(settings)
    workers = workers or [runner_state(runner_mod) for _ in range(8)]
    rpc.clear()
    for worker_rank, (runner, state) in enumerate(workers):
        proc = core.WorkerProc.__new__(core.WorkerProc)
        proc.rank = worker_rank
        def execute_model(packet):
            assert packet == scheduler_output
            for original, row in zip(scheduler_output.scheduled_new_reqs, packet.scheduled_new_reqs, strict=True):
                assert type(original.prompt_token_ids) is type(row.prompt_token_ids)
                assert type(original.prefill_token_ids) is type(row.prefill_token_ids)
                assert (original.prompt_token_ids is original.prefill_token_ids) == (
                    row.prompt_token_ids is row.prefill_token_ids)
            runner.add_requests(packet)
            return (packet.total_num_scheduled_tokens, sorted(state))
        proc.worker = NS(execute_model=execute_model)
        responses = []
        proc.handle_output = responses.append
        if worker_rank == 0:
            request = rpc.execute(scheduler_output)
            queue.enqueue(request)
        proc._execute_worker_rpc(queue.dequeue())
        if worker_rank == 0:
            assert responses == [(scheduler_output.total_num_scheduled_tokens, sorted(state))], responses
        else:
            assert not responses
        for row in scheduler_output.scheduled_new_reqs:
            assert state[row.req_id]['all_token_ids'] == row.prefill_token_ids
            assert state[row.req_id]['num_computed_tokens'] == row.num_computed_tokens
    return {'wire_bytes': (int.from_bytes(queue.buffer.buf[3:7], 'big') if not queue.buffer.buf[0]
                          else len(queue.local_socket.buffers[0])), 'transport': 'overflow' if queue.buffer.buf[0] else 'shm'}


class Sender:
    def __init__(self, core):
        self.executor = core.MultiprocExecutor()
        self.executor.vllm_config = config()
        self.executor.output_rank = 0
        self.executor.kv_output_aggregator = self.executor.ec_output_aggregator = None
        self.bound = self.executor.execute_model
        self.executor.collective_rpc = self.save
        self.clear()

    def clear(self):
        self.message = None

    def save(self, method, args, **kwargs):
        assert method == 'execute_model' and kwargs['unique_reply_rank'] == 0
        self.message = (method, args, {}, kwargs['unique_reply_rank'])
        return self.message

    def execute(self, output, non_block=False):
        return self.bound(output, non_block=non_block)


def benchmark(senders, output, inputs):
    rows = []
    for nreq, ntokens in ((8, 4096), (1, 65536), (4, 65536), (8, 65536)):
        payload = batch(output, *(fixture(output, str(i), inputs[i][:ntokens]) for i in range(nreq)))
        stock = senders[0](payload)
        packed = senders[1](payload)
        for case in ('stock', 'int32_single_wire_list_abi'):
            is_stock = case == 'stock'
            sender = senders[0] if is_stock else senders[1]
            prepared = stock if is_stock else packed
            wire = pickle.dumps(prepared, protocol=5)
            assert pickle.loads(wire) == stock
            samples = []
            for i in range(100):
                t0 = perf_counter_ns()
                p = sender(payload)
                t1 = perf_counter_ns()
                extra = pickle.dumps(p, protocol=5)
                t2 = perf_counter_ns()
                encoded = pickle.dumps(prepared, protocol=5)
                t3 = perf_counter_ns()
                recv = pickle.loads(wire)
                t4 = perf_counter_ns()
                if i >= 10:
                    samples.append((t1-t0, t2-t1, t3-t2, t4-t3, t2-t0+t4-t3))
                del p, extra, encoded, recv
            med = {label: round(median(values) / 1000, 3) for label, values in zip(
                ('pack', 'dumps', 'dumps_prepacked', 'loads_stock_list_abi', 'total'), zip(*samples), strict=True)}
            rows.append({'reqs': nreq, 'tokens_per_request': ntokens, 'case': case,
                         'wire_bytes': len(wire), 'median_us': med, 'n': len(samples)})
    return rows


def main():
    assert sha(open(WIRE['base'], 'rb').read()) == WIRE['base_sha256']
    assert sha(open(WIRE['candidate'], 'rb').read()) == WIRE['candidate_sha256']
    output, core, queue, scheduler, runner = setup()
    sender = Sender(core)
    original = sender.bound.__func__.__code__
    service = json.loads((RETAINED.parent / 'service-identity.json').read_text())
    fingerprint = service['fingerprints'][MODULE]['core']['code']
    key = f'{MODULE}:{WIRE["rsi"]["targets"][0][0]}:{original.co_firstlineno}'
    assert content_hash(original) == fingerprint[key][0], (key, content_hash(original), fingerprint.get(key))
    random = Random(42)
    inputs = [[random.randrange(129280) for _ in range(65536)] for _ in range(8)]
    payloads = {
        '64K prefix hit 58880': batch(output, fixture(output, 'prefix', inputs[0], computed=58880), lengths=[6656]),
        'first chunk and independent requests': batch(output, fixture(output, 'chunk', inputs[1]),
                                                      fixture(output, 'other', inputs[2]), lengths=[1024, 32]),
        'minimum 4K': batch(output, fixture(output, '4k', inputs[4][:4096])),
        'mixed wire and int32 bounds': batch(output, fixture(output, 'int32-ends',
            [-(2**31), 2**31 - 1] + inputs[5][:4094]), fixture(output, 'short-unmodified', [3, 7])),
    }
    cached = batch(output)
    cached.num_scheduled_tokens = {'chunk': 1024}
    cached.total_num_scheduled_tokens = 1024
    scheduler_instance = scheduler.Scheduler()
    scheduler_instance.use_pp = False
    scheduler_instance.use_v2_model_runner = True
    scheduler_instance.scheduler_config = NS(async_scheduling=False)
    cached.scheduled_cached_reqs = scheduler_instance._make_cached_request_data(
        [NS(request_id='chunk', num_computed_tokens=1024, num_output_tokens=0,
            num_output_placeholders=0)], [], cached.num_scheduled_tokens, {},
        {'chunk': NS(get_block_ids=lambda **_: ([19], [910]))})
    assert not cached.scheduled_cached_reqs.new_token_ids and not cached.scheduled_cached_reqs.all_token_ids
    baselines = {name: replay(core, queue, runner, sender, payload) for name, payload in payloads.items()}
    stock_sender = lambda payload: ('execute_model', (payload,), {}, 0)
    endpoint = RoleEndpoint('core', rank=0)
    txn = 'tra79-int32-offline'
    before = checked(endpoint.dispatch('fingerprint', [MODULE]))
    plan = {'id': txn, 'modules': {MODULE: {
        **WIRE['rsi'], 'on': WIRE['on'], 'source': open(WIRE['candidate']).read()}}}
    worker_endpoints = [RoleEndpoint('worker', rank=i) for i in range(8)]
    for worker in worker_endpoints:
        assert checked(worker.prepare(plan))['abstain']
        assert checked(worker.local('validate', txn))['abstain']
        assert checked(worker.local('commit', txn))['abstain']
    workers_committed = [checked(worker.local('status', txn)) for worker in worker_endpoints]
    assert all(receipt['abstain'] and receipt['state'] == 'committed' for receipt in workers_committed)
    rsi = {'prepare': checked(endpoint.prepare(plan)),
           'validate': checked(endpoint.local('validate', txn)), 'commit': checked(endpoint.local('commit', txn))}
    try:
        assert sender.bound.__func__.__code__ is not original
        checks = {}
        workers = [runner_state(runner) for _ in range(8)]
        for name, payload in payloads.items():
            wire = replay(core, queue, runner, sender, payload, workers=workers)
            assert wire['wire_bytes'] < baselines[name]['wire_bytes']
            checks[name] = wire
        checks['ZMQ overflow mock'] = replay(core, queue, runner, sender,
                                             payloads['64K prefix hit 58880'], chunk=65536)
        checks['cached continuation'] = replay(core, queue, runner, sender, cached, workers=workers)
        for _, state in workers:
            assert state['chunk']['all_token_ids'] == inputs[1]
        for name, payload in {
            'same-object token fields': batch(output, fixture(output, 'alias', inputs[3], prefill=inputs[3])),
            'empty': batch(output), 'short': batch(output, fixture(output, 'short', [1, 2])),
            'resumed with generated suffix': batch(output, fixture(output, 'resumed', inputs[0],
                                                                   prefill=inputs[0]+[42])),
            'unequal equal-length lists': batch(output, fixture(output, 'unequal', inputs[0],
                                                                prefill=[-1]+inputs[0][1:])),
            'int32 overflow': batch(output, fixture(output, 'overflow', [2**31] + inputs[1])),
            'embeds': batch(output, fixture(output, 'embeds', inputs[0], prompt_embeds=(1,))),
            'mixed token/embeds mask': batch(output, fixture(output, 'mask', inputs[0], prompt_is_token_ids=[True])),
            'multimodal': batch(output, fixture(output, 'mm', inputs[0], mm_features=[1])),
        }.items():
            assert sender.execute(payload)[1][0] is payload, name
            checks[name] = 'stock'
        for changes in ({'use_v2_model_runner': False}, {'scheduler_config.async_scheduling': True},
                        {'kv_transfer_config': object()}, {'ec_transfer_config': object()},
                        {'model_config.enforce_eager': False}, {'speculative_config.method': 'mtp'},
                        {'parallel_config.pipeline_parallel_size': 2},
                        {'parallel_config.prefill_context_parallel_size': 4}):
            sender.executor.vllm_config = config(**changes)
            payload = payloads['64K prefix hit 58880']
            assert sender.execute(payload)[1][0] is payload, changes
            checks[next(iter(changes))] = 'stock'
        sender.executor.vllm_config = config()
        ready_wire = pickle.dumps(sender.execute(payloads['64K prefix hit 58880']), protocol=5)
        rsi['proof'] = checked(endpoint.local('proof', txn))
        witness, = (count for name, count in rsi['proof']['witness'].items()
                    if name.startswith(MANIFEST['core_witness'][0] + ':'))
        assert witness == 7, witness
        witness_target = MANIFEST['core_witness'][0]
        worker_only = {'receipt': {'witness': {'workers/rank0': rsi['proof']['witness']}}}
        core_hits = {'receipt': {'witness': {'core': rsi['proof']['witness']}}}
        assert deltas(worker_only, core_hits, witness_target) == witness
        assert deltas(core_hits, core_hits, witness_target) == 0
        assert deltas(core_hits, worker_only, witness_target) == -witness
        measurements = benchmark([stock_sender, sender.execute], output, inputs)
    finally:
        rsi['undo'] = checked(endpoint.local('undo', txn))
        for worker in worker_endpoints:
            assert checked(worker.local('undo', txn))['abstain']
    workers_undone = [checked(worker.local('status', txn)) for worker in worker_endpoints]
    assert all(receipt['abstain'] and receipt['state'] == 'undone' for receipt in workers_undone)
    rsi['at_base'] = checked(endpoint.lp.at_base())
    assert checked(endpoint.dispatch('fingerprint', [MODULE]))['code'] == before['code']
    assert sender.bound.__func__.__code__ is original
    assert not hasattr(core, '_Int32PromptList')
    assert pickle.loads(ready_wire) == stock_sender(payloads['64K prefix hit 58880'])
    after = {name: replay(core, queue, runner, sender, payload) for name, payload in payloads.items()}
    assert after == baselines
    retry = txn + '-reinstall'
    rsi['reinstall'] = {
        'prepare': checked(endpoint.prepare({'id': retry, 'modules': {MODULE: {
            **WIRE['rsi'], 'on': WIRE['on'], 'source': open(WIRE['candidate']).read()}}})),
        'validate': checked(endpoint.local('validate', retry)),
        'commit': checked(endpoint.local('commit', retry)),
    }
    try:
        assert pickle.dumps(sender.execute(payloads['64K prefix hit 58880']), protocol=5) == ready_wire
        rsi['reinstall']['proof'] = checked(endpoint.local('proof', retry))
    finally:
        rsi['reinstall']['undo'] = checked(endpoint.local('undo', retry))
    assert checked(endpoint.dispatch('fingerprint', [MODULE]))['code'] == before['code']
    print(json.dumps({'outcome': 'pass', 'stock': baselines, 'candidate': checks,
                      'stock_replay_after_undo': after, 'base_function_fingerprinted': key,
                      'has_inflight_rollback_compatibility': True, 'rsi': rsi, 'worker_roles': {'committed': workers_committed, 'undone': workers_undone},
                      'workload_witness_parser': 'pass', 'microbench': measurements,
                      'python': sys.version}, indent=2))


if __name__ == '__main__':
    main()
