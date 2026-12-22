"""CPU-only checks of the actual RSI patch with a modeled provider and routes."""
from base64 import urlsafe_b64encode
from collections import Counter
from hashlib import sha256
import importlib.util
import inspect
import json
from pathlib import Path
from random import Random
from subprocess import check_output
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace

from kernel.coordinator import LocalParticipant
from kernel.locate import text_hash


HERE = Path(__file__).resolve().parent
MODULE = 'hcu_vllm_das.moe.ct_w4a8_prepare'
REL = 'adapter_extension/src/hcu_vllm_das/moe/ct_w4a8_prepare.py'
TARGET = 'HcuCTHTPrepareAndFinalize._dispatch_fixed'
CONVERTER = '_fixed_ht_native_counts_int32'
VERSION = '1.1.1+dtk2610.torch2130.2611211621.g70d2b2'
BASE = 'ae9f97e0e40bfeb7abc396e7251279845790b976'
E = HERE.parents[1] / 'rps-E-20261205_024137-tqaqlhoh'
CAPACITY = 6656
CTX = SimpleNamespace(attn_metadata={}, additional_kwargs={})
CONFIG = SimpleNamespace(quant_dtype='int8', per_act_token_quant=True, block_shape=None)
WAIT = []
SCANS = []


def stub(name, **attrs):
    module = ModuleType(name)
    vars(module).update(attrs)
    sys.modules[name] = module
    return module


class Tensor:
    def __init__(self, shape, dtype, device, data=None, *, contiguous=True, event=None):
        self.shape, self.dtype, self.device, self.data = shape, dtype, device, data
        self.ndim = len(shape)
        self._contiguous, self.event = contiguous, event

    def size(self, dim):
        return self.shape[dim]

    def contiguous(self):
        return self

    def is_contiguous(self):
        return self._contiguous

    def to(self, *, dtype):
        assert dtype == 'int32' and self.dtype == 'int64' and self.event.waited
        return Tensor(self.shape, dtype, self.device, self.data)

    def __eq__(self, other):
        return self if isinstance(other, int) and other == -1 else self is other

    def all(self, **_kwargs):
        return self

    def masked_fill_(self, *_args):
        return self


class Event:
    def __init__(self):
        self.event, self.waited = object(), False

    def current_stream_wait(self):
        self.waited = True
        WAIT.append(self)


class Config:
    def __init__(self, *args):
        self.args = args

    def get_nvl_buffer_size_hint(self, hidden, ranks):
        assert (hidden, ranks) == (10240, 8)
        return 579211008


class NativeRuntime:
    pass


class TestBuffer:
    group_size, num_sms, num_nvl_bytes, _fused_scatter = 8, 24, 2 << 30, None

    def __init__(self, senders, rank):
        self.senders, self.rank = senders, rank
        self.runtime = NativeRuntime()
        self.bad = None

    def get_dispatch_layout(self, *, topk_idx, num_experts, async_finish):
        assert not async_finish and topk_idx.data == self.senders[self.rank]
        ndst = num_experts // self.group_size
        counts = [Counter(expert for row in src for expert in row) for src in self.senders]
        per_expert = [sum(src[self.rank * ndst + loc] for src in counts) for loc in range(ndst)]
        return object(), None, per_expert, object(), None

    def dispatch(self, *, x, num_tokens_per_rank, num_tokens_per_rdma_rank, is_token_in_rank,
                 num_tokens_per_expert, topk_idx, topk_weights, expert_alignment,
                 num_worst_tokens, config, previous_event, async_finish,
                 num_recv_tokens_per_expert_as_cuda=False):
        assert expert_alignment == 1 and not async_finish and previous_event is None
        assert num_tokens_per_rdma_rank is None and is_token_in_rank is not None
        assert num_tokens_per_rank is not None and topk_weights.dtype == 'fp32'
        self.last = (num_recv_tokens_per_expert_as_cuda, num_worst_tokens, config.args)
        event = Event()
        device = x[0].device if isinstance(x, tuple) else x.device
        capacity, width = num_worst_tokens, topk_idx.size(1)
        hidden = x[0].size(1) if isinstance(x, tuple) else x.size(1)
        counts = num_tokens_per_expert
        begin, end = self.rank * len(counts), (self.rank + 1) * len(counts)
        rows = [[v - begin if begin <= v < end else -1 for v in row]
                for src in self.senders for row in src
                if any(begin <= v < end for v in row)]
        assert len(rows) <= capacity, 'hard receive capacity, no truncation'
        rows.extend([[-1] * width] * (capacity - len(rows)))
        routes = Tensor((capacity, width), 'int64', device, rows, event=event)
        weights = Tensor(routes.shape, 'fp32', device)
        if isinstance(x, tuple):
            assert x[0].dtype == 'int8' and x[1].dtype == 'fp32'
            payload = (Tensor((capacity, hidden), 'int8', device), Tensor((capacity, 1), 'fp32', device))
        else:
            payload = Tensor((capacity, hidden), 'bf16', device)
        prefix = Tensor((8, config.args[0] // 2), 'int32', device)
        handle = (None, None, prefix, None, None, None)
        native = []
        if num_recv_tokens_per_expert_as_cuda:
            metadata = {'shape': (len(counts),), 'dtype': 'int64', 'device': device,
                        'contiguous': True}
            metadata.update(self.bad or {})
            native = Tensor(data=counts, event=event, **metadata)
        return payload, routes, weights, native, handle, event


class ParentHT:
    def __init__(self, buffer, ranks=8):
        self.buffer, self.ranks, self.handles = buffer, ranks, [None]

    def num_dispatchers(self):
        return self.ranks

    def _get_dispatch_config(self):
        return Config(24, 6, 256, 6, 128)

    def _get_combine_config(self):
        return Config(24, 4, 256, 6, 128)

    def prepare_async(self, x, weights, ids, *_args, **_kwargs):
        return lambda: (x, None, None, ids, weights)


def scan(ids, n, expert_map):
    assert ids.event.waited and expert_map is None
    SCANS.append(ids)
    counts = Counter(expert for row in ids.data for expert in row if expert >= 0)
    return Tensor((n,), 'int32', ids.device, [counts[expert] for expert in range(n)])


def quantize(x, *_args, **_kwargs):
    return Tensor(x.shape, 'int8', x.device), Tensor((x.size(0), 1), 'fp32', x.device)


def install_fixture(path):
    py = path / 'buffer.py'
    so = path / 'deep_ep_cpp.so'
    py.write_text(inspect.getsource(TestBuffer))
    so.write_bytes(b'CPU-only fixture for the small provider ABI')
    info = path / f'deep_ep-{VERSION}.dist-info'
    info.mkdir()
    (info / 'METADATA').write_text(f'Name: deep_ep\nVersion: {VERSION}\n')
    with (info / 'RECORD').open('w') as out:
        for f in (py, so):
            content = f.read_bytes()
            digest = urlsafe_b64encode(sha256(content).digest()).decode().rstrip('=')
            out.write(f'{f.name},sha256={digest},{len(content)}\n')
    namespace = dict(globals())
    exec(compile(py.read_text(), str(py), 'exec'), namespace)
    wrapper = stub('deep_ep', Buffer=namespace['TestBuffer'], Config=Config,
                   deep_ep_cpp=SimpleNamespace(Buffer=NativeRuntime, __file__=str(so)))
    sys.path.insert(0, str(path))
    return wrapper, so


def load(path):
    stub('torch', Tensor=Tensor, int8='int8', int64='int64', int32='int32', float32='fp32',
         cuda=SimpleNamespace(get_device_properties=lambda _idx: SimpleNamespace(
             gcnArchName='gfx938', multi_processor_count=64)))
    stub('vllm.forward_context', get_forward_context=lambda: CTX,
         is_forward_context_available=lambda: True)
    moe = 'vllm.model_executor.layers.fused_moe'
    metadata = type('Metadata', (), {'__init__': lambda self, counts, _cpu:
                                      setattr(self, 'expert_num_tokens', counts)})
    stub(moe, modular_kernel=SimpleNamespace(ExpertTokensMetadata=metadata))
    stub(moe + '.prepare_finalize.deepep_ht', DeepEPHTPrepareAndFinalize=ParentHT)
    stub(moe + '.prepare_finalize.deepep_ll', DeepEPLLPrepareAndFinalize=object)
    stub(moe + '.utils', count_expert_num_tokens=scan, moe_kernel_quantize_input=quantize,
         normalize_batched_scales_shape=None)
    stub('vllm.v1.worker.ubatching', dbo_current_ubatch_id=lambda: 0, dbo_enabled=lambda: False)
    spec = importlib.util.spec_from_file_location(MODULE, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[MODULE] = mod
    spec.loader.exec_module(mod)
    return mod


def ok(receipt):
    assert receipt['ok'] and not receipt.get('findings'), receipt
    return receipt


def exercise(mod, worker, device, capacity=CAPACITY, experts=416, hidden=5120):
    buffer = worker.buffer
    rows = buffer.senders[buffer.rank]
    x = Tensor((len(rows), hidden), 'bf16', device)
    ids = Tensor((len(rows), 6), 'int64', device, rows)
    weights = Tensor(ids.shape, 'fp32', device)
    with mod.fixed_ht_batch_capacity(capacity):
        return worker.prepare_async(x, weights, ids, experts, None, False, CONFIG)


def check_values(receive, *, fallback=True, capacity=CAPACITY):
    scans, waits = len(SCANS), len(WAIT)
    x, scale, meta, ids, _weights = receive()
    assert x.shape[0] == capacity and scale.shape == (capacity, 1)
    assert meta.expert_num_tokens.dtype == 'int32' and meta.expert_num_tokens.device is ids.device
    assert len(WAIT) == waits + 1 and len(SCANS) == scans + fallback
    expected = Counter(item for row in ids.data for item in row)
    assert meta.expert_num_tokens.data == [expected[i] for i in range(meta.expert_num_tokens.shape[0])]
    return ids


def main(mock_provider, binary):
    before_e = E / f'{MODULE}.base.py'
    base = check_output(['git', '-C', str(HERE / 'vllm-hcu'), 'show', f'{BASE}:{REL}'], text=True)
    assert base == (E / f'{MODULE}.candidate.py').read_text()
    candidate = (HERE / 'vllm-hcu' / REL).read_text()
    mod = load(before_e)
    part = LocalParticipant('workers/rank0')
    original_class = mod.HcuCTHTPrepareAndFinalize
    rng = Random(26)
    senders = [[tuple(rng.choices(range(-1, 416), k=6)) for _ in range(19)] for _ in range(8)]
    senders[2].extend([(52, 52, 57, 58, 415, -1), (52, 52, 52, 52, 52, 52), (-1,) * 6])
    workers = [original_class(mock_provider.Buffer(senders, rank), fixed_sender_int8=True,
                               fixed_receive_tokens=32768) for rank in range(8)]
    devices = [SimpleNamespace(type='cuda', index=rank) for rank in range(8)]
    plan = {'modules': {MODULE: {'source': candidate, 'base_hash': text_hash(base),
                                 'targets': [[TARGET, 174]]}}}
    assert json.loads((HERE / 'rsi-plan.json').read_text()) == plan

    def install(txn, recipe):
        stage = ok(part.prepare({'id': txn, **recipe}))
        ok(part.validate(txn))
        return {'stage': stage, 'commit': ok(part.commit(txn))}

    install('O-base-E', {'modules': {MODULE: {'source': base, 'base_hash': text_hash(before_e.read_text())}}})
    base_fingerprint = ok(part.fingerprint([MODULE]))['code']
    bound = workers[0]._dispatch_fixed
    original_code = bound.__code__
    pending_base = exercise(mod, workers[0], devices[0])
    original_handle = workers[0].handles[0]
    receipts = install('local-O', plan)
    assert bound.__code__ is not original_code and isinstance(workers[0], original_class)
    check_values(pending_base)
    assert workers[0].handles[0] is original_handle
    assert workers[0]._get_combine_config().args == (48, 4, 256, 6, 128)

    for worker, device in zip(workers, devices):
        check_values(exercise(mod, worker, device), fallback=False)
        assert worker.buffer.last == (True, CAPACITY, (48, 6, 256, 6, 128))
        assert worker._get_combine_config().args == (48, 4, 256, 6, 128)
    receipt = ok(part.witness_check('local-O'))
    key = next(key for key in receipt['counts'] if key.startswith(f'{MODULE}:{CONVERTER}:'))
    assert receipt['counts'][key] == 8, receipt
    receipts['positive'] = receipt['counts']

    device, worker = devices[0], workers[0]
    buffer = worker.buffer
    for bad in ({'dtype': 'int32'}, {'device': devices[1]}, {'shape': (1, 52)}, {'contiguous': False}):
        buffer.bad = bad
        check_values(exercise(mod, worker, device))
        assert buffer.last[0]
    buffer.bad = None
    for kwargs in ({'hidden': 4096}, {'experts': 384}, {'capacity': 4095}):
        check_values(exercise(mod, worker, device, **kwargs), capacity=kwargs.get('capacity', CAPACITY))
        assert not buffer.last[0]
    CTX.additional_kwargs['hcu_fixed_ht_replay_capacity'] = 4096
    check_values(exercise(mod, worker, device), capacity=4096)
    assert buffer.last == (False, 4096, (24, 6, 256, 6, 128))
    CTX.additional_kwargs.clear()
    with mod.fixed_ht_batch_capacity(None):
        data = Tensor((1, 5120), 'bf16', device)
        assert worker.prepare_async(data, None, None, 416, None, False, CONFIG)()[2] is None
    worker.fixed_sender_int8 = False
    check_values(exercise(mod, worker, device))
    assert not buffer.last[0]
    worker.fixed_sender_int8 = True
    buffer._fused_scatter = ()
    check_values(exercise(mod, worker, device))
    assert not buffer.last[0]
    buffer._fused_scatter = None
    provider = mod._pcp8_native_count_provider
    initial_binary = binary.read_bytes()
    binary.write_bytes(initial_binary + b' replaced in place')
    provider.cache_clear()
    check_values(exercise(mod, worker, device))
    assert not buffer.last[0]
    binary.write_bytes(initial_binary)
    provider.cache_clear()
    original_dispatch = mock_provider.Buffer.dispatch
    mock_provider.Buffer.dispatch = TestBuffer.dispatch
    check_values(exercise(mod, worker, device))
    assert not buffer.last[0]

    def legacy_dispatch(self, **kwargs):
        assert 'num_recv_tokens_per_expert_as_cuda' not in kwargs
        return original_dispatch(self, **kwargs)

    mock_provider.Buffer.dispatch = legacy_dispatch
    check_values(exercise(mod, worker, device))
    assert not buffer.last[0]
    mock_provider.Buffer.dispatch = original_dispatch
    assert ok(part.witness_check('local-O'))['counts'][key] == 8

    # One receive row holds every duplicate slot. Fill the capacity exactly,
    # then confirm an additional source row trips the modeled hard bound.
    saturated = [[(0,) * 6] * 512 for _ in range(8)]
    bound_worker = original_class(mock_provider.Buffer(saturated, 0), fixed_sender_int8=True,
                                  fixed_receive_tokens=32768)
    ids = check_values(exercise(mod, bound_worker, device, capacity=4096), fallback=False,
                       capacity=4096)
    assert len(ids.data) == 4096 and all(row == [0] * 6 for row in ids.data)
    saturated[7].append((0,) * 6)
    try:
        exercise(mod, bound_worker, device, capacity=4096)
    except AssertionError as error:
        assert str(error) == 'hard receive capacity, no truncation'
    else:
        raise AssertionError('overflow reached the receive closure')

    pending_hot = exercise(mod, worker, device)
    assert buffer.last[0]
    receipts['undo'] = ok(part.undo('local-O'))
    assert bound.__code__ is original_code and not hasattr(mod, CONVERTER)
    assert not hasattr(mod, '_pcp8_native_count_provider')
    assert ok(part.fingerprint([MODULE]))['code'] == base_fingerprint
    check_values(pending_hot)
    check_values(exercise(mod, worker, device))
    assert not buffer.last[0]
    receipts['coverage'] = ['existing owners and saved bound method', 'pending old and hot closures',
                            'eight rank mappings, duplicate slots, all-invalid row and padding',
                            'capacity exactly full and overflow in CPU model',
                            'dtype, shape, device, stride, BF16, replay, dynamic and geometry fallback',
                            'non-fused only, legacy API, outside RECORD and changed binary fallback',
                            '48 SM handle and BF16 combine pairing, exact witness and undo fingerprint']
    print(json.dumps(receipts, indent=2))


if __name__ == '__main__':
    with TemporaryDirectory(dir=HERE, prefix='cpu-provider-') as directory:
        path = Path(directory)
        provider, binary = install_fixture(path)
        main(provider, binary)
