"""Check buffers, per-forward OOM retries and RSI on the original gather object."""
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType

from kernel.coordinator import LocalParticipant
from kernel.locate import text_hash

HERE = Path(__file__).resolve().parent
NAME = 'hcu_vllm_das.dsv41.prefill_workspace'
CANDIDATE = HERE / 'vllm-hcu/adapter_extension/src/hcu_vllm_das/dsv41/prefill_workspace.py'


def stub(name, **attrs):
    module = ModuleType(name)
    vars(module).update(attrs)
    sys.modules[name] = module
    return module


class Tensor:
    def __init__(self, address, shape):
        self.shape = shape
        self.address = address

    def numel(self):
        return 32

    def element_size(self):
        return 2

    def data_ptr(self):
        return self.address

    def stride(self):
        return (32, 1)


class OOM(RuntimeError):
    pass


allocations = []
reads = []
allow_alloc = False


def allocate(out, *, memory_format):
    allocations.append(out.address)
    if not allow_alloc:
        raise OOM()
    return Tensor(out.address + 100, out.shape)


def read(out, *_args):
    reads.append(out.address)


stub('torch', OutOfMemoryError=OOM, empty_like=allocate, contiguous_format='C')
stub('vllm.forward_context', get_forward_context=None)
stub('hcu_vllm_das.dsa_prefill_pages', active_prefill_pages=None)
rocm = stub('vllm.models.deepseek_v41.amd.rocm', dequantize_and_gather_k_cache=read)
stub('vllm.models.deepseek_v41.amd', rocm=rocm)
for package in ('hcu_vllm_das', 'hcu_vllm_das.dsv41'):
    stub(package, __path__=[])
spec = importlib.util.spec_from_file_location(NAME, HERE / 'base.py')
module = importlib.util.module_from_spec(spec)
sys.modules[NAME] = module
spec.loader.exec_module(module)
part = LocalParticipant('workers/rank0')


def checked(reply):
    assert reply['ok'], reply
    return reply


before = checked(part.fingerprint([NAME]))['code']
gather = module._gather
source = CANDIDATE.read_text()
plan = {'modules': {NAME: {'source': source, 'base_hash': text_hash((HERE / 'base.py').read_text()),
                          'targets': [[gather.__qualname__, gather.__code__.co_firstlineno]]}}}
transaction = 'Q-cache-oom'
stage = checked(part.prepare({'id': transaction, **plan}))
checked(part.validate(transaction))
checked(part.commit(transaction))
assert module._gather is gather
out = Tensor(1, (1, 32))
first, second = Tensor(2, (1, 8)), Tensor(3, (1, 8))


def invoke(source_state, table, *, use_swa):
    step = module._ChunkReads(source_state, (16,), 4)
    step.chunks = ((0, 1, 4, 32),)
    token = module._scope.set(step)
    try:
        gather(out, object(), object(), None, table, 16, 0, max_gather_len=4)
        if use_swa:
            gather(out, object(), object(), object(), table, 16, 4)
        assert step.index == 1
        return step.buffer
    finally:
        module._scope.reset(token)


active = module._Source('prefix', object(), object())
assert invoke(active, first, use_swa=True) is None
assert invoke(active, first, use_swa=True) is None
assert allocations == [1] and reads == [1, 1, 1, 1] and active.used == 0
allow_alloc = True
retained = invoke(active, second, use_swa=True)
assert invoke(active, second, use_swa=True) is retained
assert allocations == [1, 1] and reads[-3:] == [101, 101, 101]
next_step = module._Source('prefix', object(), object())
assert invoke(next_step, first, use_swa=True).address == 101
proof = checked(part.witness_check(transaction))
assert sum(value for name, value in proof['counts'].items() if '_prepared_kv_oom_retry_skipped:' in name) == 1
checked(part.undo(transaction))
assert checked(part.fingerprint([NAME]))['code'] == before
allow_alloc = False
old = module._Source('prefix', object(), object())
allocations.clear()
assert invoke(old, first, use_swa=True) is None
assert invoke(old, first, use_swa=True) is None
assert allocations == [1, 1]
(HERE / 'rsi-plan.json').write_text(json.dumps(plan, indent=2) + '\n')
print('RSI and fallback verified: same failed key 2→1 allocation attempts, retained key reused, next source retries, undo restores fingerprint.')
