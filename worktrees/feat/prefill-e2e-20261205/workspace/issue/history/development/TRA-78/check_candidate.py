"""Replay the frozen patch with real RSI and CPU-only tensor and ROCm doubles."""

import ast
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
import difflib
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from weakref import ref


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[7]
PLUGIN = HERE.parents[4] / 'vllm-hcu'
CORE = PROJECT / 'vllm/vllm'
sys.path.insert(0, str(PROJECT / 'data/frameworks/rsibox/core/livelab'))

from kernel.locate import text_hash
from kernel.witness import HIT, stub as witness_stub
from rsipod.lab import RoleEndpoint


MANIFEST = json.loads((HERE / 'candidate.json').read_text())
MODULE, EDIT = next(iter(MANIFEST['modules'].items()))
SLOT = '_dspark_main_proj_slot'
MIB = 1024**2
BF16 = 'bf16'
ACTIVATION = ((1, -2, 3), (4, 0, -1))
WEIGHTS = ((2, 4, 1), (-3, 0, 5))


def module_stub(name, **bindings):
    if name not in sys.modules:
        module = ModuleType(name)
        module.__path__ = []
        sys.modules[name] = module
        parent, _, attr = name.rpartition('.')
        if parent:
            setattr(module_stub(parent), attr, module)
    module = sys.modules[name]
    vars(module).update(bindings)
    return module


def git(*args, **kwargs):
    return subprocess.check_output(['git', '--no-optional-locks', '-C', str(PLUGIN), *args],
                                   **kwargs)


def verify_snapshot():
    source_path = MANIFEST['plugin_path']
    base = HERE / 'base.py'
    candidate = HERE / 'candidate.py'
    assert base.read_bytes() == git('show', f"{MANIFEST['plugin_commit']}:{source_path}")
    assert git('hash-object', str(base), text=True).strip() == MANIFEST['base_blob']
    assert EDIT['rsi']['base_hash'] == text_hash(base.read_text())
    for kind, file in (('base', base), ('candidate', candidate)):
        assert hashlib.sha256(file.read_bytes()).hexdigest() == MANIFEST[f'{kind}_sha256']
    compile(candidate.read_text(), str(candidate), 'exec')
    git('apply', '--check', '--whitespace=error-all', str(HERE / 'TRA-78.patch'))

    # Verify the forward patch against the exact blob without writing an index or a checkout.
    diff = ''.join(difflib.unified_diff(base.read_text().splitlines(keepends=True),
        candidate.read_text().splitlines(keepends=True), f'a/{source_path}', f'b/{source_path}'))
    assert (HERE / 'TRA-78.patch').read_text() == f'diff --git a/{source_path} b/{source_path}\n{diff}'


def source_method(path, class_name, name):
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == name)
    body = [ast.parse('from __future__ import annotations').body[0], method]
    scope = {}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), 'exec'), scope)
    return scope[name]


@dataclass(frozen=True)
class Device:
    type: str = 'cuda'
    index: int = 0


class OutOfMemoryError(RuntimeError):
    pass


class Tensor:
    def __init__(self, fixture, shape, values, *, dtype=BF16, device=Device(),
                 stride=None, offset=0, inference=False):
        self.fixture = fixture
        self.shape = shape
        self.dtype = dtype
        self.device = device
        self.requires_grad = False
        self.inference = inference
        self._stride = stride or (shape[-1], 1)
        self._offset = offset
        self._storage = SimpleNamespace(values=values)
        self._transposed = False
        self._version = 0

    @property
    def values(self):
        values = self._storage.values
        return tuple(zip(*values)) if self._transposed else values

    def data_ptr(self):
        return id(self._storage)

    def is_inference(self):
        return self.inference

    def is_contiguous(self):
        return self._stride == (self.shape[-1], 1)

    def stride(self):
        return self._stride

    def storage_offset(self):
        return self._offset

    def numel(self):
        return self.shape[0] * self.shape[1]

    def element_size(self):
        return 2

    def detach(self):
        view = Tensor(self.fixture, self.shape, (), dtype=self.dtype, device=self.device,
                      stride=self._stride, offset=self._offset)
        view._storage = self._storage
        view._transposed = self._transposed
        return view

    def t(self):
        view = self.detach()
        view.shape = self.shape[::-1]
        view._stride = self._stride[::-1]
        view._transposed = not self._transposed
        return view

    def contiguous(self):
        if self.is_contiguous():
            return self
        self.fixture.calls['pack_attempt'] += 1
        if self.fixture.pack_oom:
            raise OutOfMemoryError('pack allocation')
        self.fixture.calls['pack'] += 1
        return Tensor(self.fixture, self.shape, self.values, dtype=self.dtype, device=self.device)

    def copy_(self, values):
        self._storage.values = values
        self._version += 1


class Parameter(Tensor):
    pass


class ModelWeightParameter(Parameter):
    pass


def rocm_unquantized_gemm(layer, x, w, bias):
    return x.fixture.linear(x, w, bias)


class UnquantizedLinearMethod:
    _gemm_impl = staticmethod(rocm_unquantized_gemm)

    def apply(self, layer, x, bias):
        return self._gemm_impl(layer, x, layer.weight, bias)


class ReplicatedLinear:
    __call__ = source_method(CORE / 'model_executor/layers/linear.py', 'ReplicatedLinear', 'forward')

    def __init__(self, weight):
        self.weight = weight
        self.quant_method = UnquantizedLinearMethod()
        self.bias = None
        self.skip_bias_add = False
        self.return_bias = False
        self._forward_pre_hooks = {}
        self._forward_hooks = {}


class NativeModel:
    combine_hidden_states = source_method(CORE / 'models/deepseek_v41/amd/dspark.py',
                                          'DSparkDeepseekV4Model', 'combine_hidden_states')


class NativeDraft:
    combine_hidden_states = source_method(CORE / 'models/deepseek_v41/amd/dspark.py',
                                          'DSparkDeepseekV4ForCausalLM', 'combine_hidden_states')

    def load_weights(self, values):
        # ReplicatedLinear.weight_loader copies via param.data in Core.
        self.model.main_proj.weight._storage.values = values
        return {'model.main_proj.weight'}


class Fixture:
    def __init__(self, name):
        self.name = name
        self.calls = Counter()
        self.free = 8 * 1024 * MIB
        self.device = 0
        self.stream = 17
        self.capture = self.grad = self.autocast = False
        self.aiter_tgemm = self.aiter_triton = False
        self.packed_error = self.memory_error = None
        self.pack_oom = self.norm_oom = False
        self.last_packed = None
        self.env = module_stub('vllm.envs', VLLM_BATCH_INVARIANT=False)
        module_stub('vllm._aiter_ops', rocm_aiter_ops=SimpleNamespace(
            is_tgemm_enabled=lambda: self.aiter_tgemm))
        module_stub('vllm.model_executor.layers.linear', ReplicatedLinear=ReplicatedLinear,
                    UnquantizedLinearMethod=UnquantizedLinearMethod)
        module_stub('vllm.model_executor.layers.utils', rocm_unquantized_gemm=rocm_unquantized_gemm,
                    use_aiter_triton_gemm=lambda *_: self.aiter_triton)
        module_stub('vllm.model_executor.parameter', ModelWeightParameter=ModelWeightParameter)
        self.torch = module_stub('torch', bfloat16=BF16, OutOfMemoryError=OutOfMemoryError,
            version=SimpleNamespace(hip='simulated-hip'), inference_mode=lambda: (lambda fn: fn),
            is_grad_enabled=lambda: self.grad, is_autocast_enabled=lambda device: self.autocast,
            nn=SimpleNamespace(Parameter=Parameter, functional=SimpleNamespace(linear=self.linear)),
            cuda=SimpleNamespace(mem_get_info=self.mem_get_info, current_device=lambda: self.device,
                current_stream=lambda _: SimpleNamespace(cuda_stream=self.stream),
                is_current_stream_capturing=lambda: self.capture))
        module_stub('hcu_vllm_das.adapter_api', adapter_module=lambda _: SimpleNamespace(
            HcuDSV41DraftWeightAliasModel=NativeDraft))
        spec = importlib.util.spec_from_file_location(MODULE, HERE / 'base.py')
        self.module = importlib.util.module_from_spec(spec)
        sys.modules[MODULE] = self.module
        module_stub(MODULE.rpartition('.')[0], dsv41_dspark=self.module)
        spec.loader.exec_module(self.module)
        self.cls = self.module.HcuDSparkDeepseekV41ForCausalLM
        self.live = self.make_owner()
        self.prebound = self.live.combine_hidden_states
        self.worker = RoleEndpoint('worker', rank=0)

    def make_owner(self, **weight_kwargs):
        owner = object.__new__(self.cls)
        owner.model = NativeModel()
        owner.model.main_proj = ReplicatedLinear(self.weight(**weight_kwargs))
        owner.model.main_norm = self.norm
        return owner

    def weight(self, cls=ModelWeightParameter, values=WEIGHTS, **kwargs):
        return cls(self, (5120, 15360), values, **kwargs)

    def x(self, shape=(32768, 15360), **kwargs):
        return Tensor(self, shape, ACTIVATION, **kwargs)

    def mem_get_info(self, device):
        assert device == Device()
        self.calls['memory_query'] += 1
        if self.memory_error is not None:
            raise self.memory_error
        return self.free, 96 * 1024 * MIB

    def linear(self, x, weight, bias=None):
        packed = weight.stride() == (1, 5120) and type(weight) is Tensor
        self.calls['packed_gemm' if packed else 'stock_gemm'] += 1
        if packed:
            self.last_packed = ref(weight)
            if self.packed_error is not None:
                raise self.packed_error()
        rows = tuple(tuple(sum(a * w for a, w in zip(row, output_weights, strict=True))
                           for output_weights in weight.values) for row in x.values)
        return rows

    def norm(self, rows):
        self.calls['norm'] += 1
        if self.norm_oom:
            self.norm_oom = False
            raise OutOfMemoryError('norm scratch')
        return tuple(tuple(value / 2 for value in row) for row in rows)

    def slot(self):
        return getattr(self.module, SLOT)

    def proof_hits(self):
        receipt = self.worker.local('proof', self.name)
        assert receipt['ok'], receipt
        prefix = MANIFEST['witness'][0] + ':'
        return sum(count for key, count in receipt['witness'].items() if key.startswith(prefix))

    @contextmanager
    def install(self):
        class_before = dict(vars(self.cls))
        module_before = dict(vars(self.module))
        slot_before = dict(vars(self.live))
        stock_function = self.prebound.__func__
        fingerprint_before = self.worker.dispatch('fingerprint', [MODULE])
        assert fingerprint_before['ok'], fingerprint_before
        assert 'combine_hidden_states' not in class_before
        plan = {'id': self.name, 'modules': {MODULE: {
            'on': EDIT['on'], **EDIT['rsi'], 'source': (HERE / 'candidate.py').read_text(),
        }}}
        ready = self.worker.prepare(plan)
        assert ready['ok'] and not ready['findings'] and ready['targets'][MODULE] == [], ready
        staged, _, _ = self.worker.lp._staged[self.name]
        assert not hasattr(self.module, SLOT)
        vote = self.worker.local('validate', self.name)
        assert vote['ok'] and not vote['findings'], vote
        installed = self.worker.local('commit', self.name)
        assert installed['ok'], installed
        assert vars(self.cls)['combine_hidden_states'] is self.live.combine_hidden_states.__func__
        assert self.slot() is NotImplemented
        try:
            yield staged[0]
        finally:
            undone = self.worker.local('undo', self.name)
            assert undone['ok'] and not undone['findings'], undone
            assert self.worker.local('status', self.name)['state'] == 'undone'
            assert self.worker.lp.at_base()['ok'], self.worker.lp.at_base()
            fingerprint_after = self.worker.dispatch('fingerprint', [MODULE])
            assert fingerprint_after['ok'] and fingerprint_after['code'] == fingerprint_before['code']
            assert vars(self.cls) == class_before
            assert vars(self.live) == slot_before
            assert self.live.combine_hidden_states.__func__ is stock_function
            # RSI's protocol leaves only its documented no-op hook in a fresh module.
            assert getattr(self.module, HIT) is witness_stub
            module_after = {key: val for key, val in vars(self.module).items() if key != HIT}
            assert module_after == module_before
            self.undo_changes = undone['undone']


def check_valid_and_fallback():
    f = Fixture('tra-78-valid')
    x = f.x()
    weight = f.live.model.main_proj.weight
    original = weight.data_ptr(), weight._version, weight.stride(), weight.values
    expected = f.prebound(x)
    second = f.make_owner(cls=Parameter)
    with f.install() as staged:
        fallback_x = [f.x((6656, 15360)), f.x((4096, 15360)), f.x((1, 15360)),
                      f.x((0, 15360)), f.x((32767, 15360)), f.x((32768, 15359)),
                      f.x((32768, 15360, 1)), f.x(dtype='fp16'),
                      f.x(stride=(1, 32768)), f.x(device=Device('cpu'))]
        for fallback in fallback_x:
            assert f.live.combine_hidden_states(fallback) == f.prebound(fallback)
        for obj, attr, value in (
            (f, 'capture', True), (f, 'grad', True), (f, 'autocast', True), (f, 'device', 1),
            (f.torch.version, 'hip', None), (f.env, 'VLLM_BATCH_INVARIANT', True),
            (f, 'aiter_tgemm', True), (f, 'aiter_triton', True),
        ):
            previous = getattr(obj, attr)
            setattr(obj, attr, value)
            assert f.live.combine_hidden_states(x) == expected
            setattr(obj, attr, previous)
        assert f.calls['memory_query'] == 0 and f.proof_hits() == 0
        assert f.live.combine_hidden_states(x) == expected
        packed_ref = ref(f.slot()[4])
        assert packed_ref() is f.last_packed()
        assert packed_ref().stride() == (1, 5120) and packed_ref().storage_offset() == 0
        assert packed_ref().values == weight.values and packed_ref().data_ptr() != weight.data_ptr()
        assert f.live.combine_hidden_states(x) == expected and packed_ref() is f.last_packed()
        assert second.combine_hidden_states(x) == expected
        f.stream = 18
        assert f.live.combine_hidden_states(x) == expected
        assert f.proof_hits() == 2
        witness = f.worker.local('witness_check', f.name)
        assert all(item['check'] == 'zero_witness' and item['overridable']
                   for item in witness['findings']), witness
        idle_witnesses = [item['subject'].rsplit(':', 1)[0] for item in witness['findings']]
        assert idle_witnesses == MANIFEST['install_only'], witness
        assert f.slot()[4] is packed_ref() and f.calls['memory_query'] == f.calls['pack'] == 1
        assert f.live.model.main_proj.weight is weight
        assert (weight.data_ptr(), weight._version, weight.stride(), weight.values) == original
        assert staged.imports[SLOT] is NotImplemented
    assert staged.imports[SLOT] is NotImplemented and staged.adds and packed_ref() is None
    assert f.live.combine_hidden_states(x) == f.prebound(x) == expected
    assert f.live.model.main_proj.weight is weight
    return {'fallback_inputs': len(fallback_x), 'context_or_provider_fallbacks': 8,
            'packed_witness_hits': 2, 'packed_copies': f.calls['pack'],
            'different_owner_and_stream_fallback': True, 'source_parameter_unchanged': True,
            'restored_original_function_and_fingerprint': True,
            'payload_released_with_staged_plan_retained': True, 'undo_changes': f.undo_changes,
            'witness_counts': witness['counts'], 'idle_witnesses': idle_witnesses}


def check_weight_abi():
    f = Fixture('tra-78-weight-abi')
    x = f.x()
    unsupported = [f.make_owner(inference=True), f.make_owner(dtype='fp16'), f.make_owner(offset=1),
                   f.make_owner(stride=(15361, 1)), f.make_owner(device=Device(index=1)),
                   f.make_owner(cls=Tensor)]
    foreign_method = f.make_owner()
    foreign_method.model.main_proj.quant_method = type('ForeignMethod', (UnquantizedLinearMethod,), {})()
    foreign_provider = f.make_owner()
    foreign_provider.model.main_proj.quant_method._gemm_impl = lambda *args: rocm_unquantized_gemm(*args)
    local_hook = f.make_owner()
    local_hook.model.main_proj._forward_hooks[0] = object()
    biased = f.make_owner()
    biased.model.main_proj.bias = object()
    unsupported.extend((foreign_method, foreign_provider, local_hook, biased))
    with f.install():
        for owner in unsupported:
            assert owner.combine_hidden_states(x) == NativeDraft.combine_hidden_states(owner, x)
        assert f.proof_hits() == 0 and f.calls['memory_query'] == 0
        ordinary = f.make_owner(cls=Parameter)
        assert ordinary.combine_hidden_states(x) == NativeDraft.combine_hidden_states(ordinary, x)
        assert f.proof_hits() == f.calls['pack'] == 1
    return {'unsupported_weight_or_projection_paths': len(unsupported), 'plain_parameter_admitted': True}


def check_stale_weight(cause):
    f = Fixture('tra-78-stale-' + cause)
    weight = f.live.model.main_proj.weight
    x = f.x()
    replacement = ((6, 5, 4), (3, 2, 1))
    original_stamp = weight.data_ptr(), weight._version
    with f.install():
        before = f.live.combine_hidden_states(x)
        packed_ref = f.last_packed
        if cause == 'identity':
            f.live.model.main_proj.weight = f.weight(values=replacement)
        elif cause == 'storage':
            weight._storage = SimpleNamespace(values=replacement)
            assert weight._version == original_stamp[1] and weight.data_ptr() != original_stamp[0]
        elif cause == 'version':
            weight.copy_(replacement)
            assert weight.data_ptr() == original_stamp[0] and weight._version != original_stamp[1]
        else:
            assert f.live.load_weights(replacement) == {'model.main_proj.weight'}
            assert (weight.data_ptr(), weight._version) == original_stamp
        after = f.prebound(x)
        assert after != before and f.live.combine_hidden_states(x) == after
        assert packed_ref() is None and f.slot() is False
        assert f.live.combine_hidden_states(x) == after
        assert f.proof_hits() == f.calls['pack'] == 1 and f.calls['memory_query'] == 1
    return 'retired / stock / no repack'


def check_memory_failure(cause):
    f = Fixture('tra-78-memory-' + cause)
    x = f.x()
    expected = f.prebound(x)
    if cause == 'below_driver_floor':
        f.free = 726 * MIB - 1
    elif cause == 'driver_query_error':
        f.memory_error = RuntimeError('memory query unavailable')
    elif cause == 'pack_oom':
        f.pack_oom = True
    elif cause == 'gemm_oom':
        f.packed_error = lambda: OutOfMemoryError('GEMM scratch')
    else:
        f.norm_oom = True
    with f.install():
        assert f.live.combine_hidden_states(x) == expected
        if f.last_packed is not None:
            assert f.last_packed() is None
        assert f.slot() is False and f.proof_hits() == 0
        f.free = 8 * 1024 * MIB
        f.pack_oom = False
        f.packed_error = f.memory_error = None
        assert f.live.combine_hidden_states(x) == expected and f.calls['memory_query'] == 1
        assert f.calls['pack_attempt'] == int(cause.endswith('_oom'))
    return 'stock / no retry / zero packed proof'


def check_floor_and_error():
    f = Fixture('tra-78-error')
    x = f.x()
    f.free = 726 * MIB
    f.packed_error = lambda: ValueError('injected non-OOM error')
    with f.install():
        try:
            f.live.combine_hidden_states(x)
        except ValueError as exc:
            assert str(exc) == 'injected non-OOM error'
        else:
            raise AssertionError('a non-OOM GEMM error must propagate')
        assert f.calls['pack'] == 1 and not f.calls['stock_gemm'] and f.proof_hits() == 0
        packed_ref = f.last_packed
    assert packed_ref() is None
    return {'exact_driver_floor_admitted': True, 'non_oom_compute_error_propagates': True}


def check_warm_oom():
    f = Fixture('tra-78-warm-oom')
    x = f.x()
    expected = f.prebound(x)
    with f.install():
        assert f.live.combine_hidden_states(x) == expected and f.proof_hits() == 1
        packed_ref = f.last_packed
        f.packed_error = lambda: OutOfMemoryError('warm GEMM scratch')
        assert f.live.combine_hidden_states(x) == expected
        assert packed_ref() is None and f.slot() is False
        assert f.proof_hits() == f.calls['memory_query'] == f.calls['pack'] == 1
        assert f.live.combine_hidden_states(x) == expected and f.calls['packed_gemm'] == 2
    return 'released warm pack / stock / no retry / no new packed proof'


def main():
    verify_snapshot()
    report = {
        'result': 'pass', 'scope': 'stdlib CPU doubles and real RSI worker participant',
        'plugin_commit': MANIFEST['plugin_commit'], 'base_blob': MANIFEST['base_blob'],
        'rsi_base_hash': EDIT['rsi']['base_hash'], 'candidate_sha256': MANIFEST['candidate_sha256'],
        'valid_and_fallback': check_valid_and_fallback(), 'weight_abi': check_weight_abi(),
        'stale': {cause: check_stale_weight(cause) for cause in ('identity', 'storage', 'version', 'loader')},
        'memory': {cause: check_memory_failure(cause) for cause in (
            'below_driver_floor', 'driver_query_error', 'pack_oom', 'gemm_oom', 'norm_oom')},
        'warm_oom': check_warm_oom(),
        'error_boundary': check_floor_and_error(),
    }
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
