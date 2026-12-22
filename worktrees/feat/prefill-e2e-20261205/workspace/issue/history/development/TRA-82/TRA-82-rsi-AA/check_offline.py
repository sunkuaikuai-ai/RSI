#!/usr/bin/env python3
"""Exercise generated RSI edits, EP8 vote and receiver ordering on CPU stubs."""

import ast
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from build import HERE, PREPARE, TXN

RSI = next(root / 'data/frameworks/rsibox/core/livelab' for root in HERE.parents
           if (root / 'data/frameworks/rsibox/core/livelab/kernel/swap.py').is_file())
sys.path.insert(0, str(RSI))
from kernel import journal, locate, swap, witness


def declarations(source, class_name=None):
    nodes = ast.parse(source).body
    if class_name:
        nodes = next(n.body for n in nodes if getattr(n, 'name', '') == class_name)
    return {n.name: n for n in nodes if isinstance(n, ast.FunctionDef)}


@contextmanager
def installed_finalizer(source):
    finalizer = declarations(source, 'HcuCTHTPrepareAndFinalize')['_finalize']
    base = '''from contextvars import ContextVar

def dbo_enabled():
    return False

def dbo_current_ubatch_id():
    return 0

class Parent:
    def _finalize(self, *args):
        return 'stock'

class HcuCTHTPrepareAndFinalize(Parent):
    def _dispatch_fixed(self):
        return 'base dispatch'
'''
    overlay = base.replace('base dispatch', 'patched dispatch') + '\n' + '\n'.join(
        '    ' + line if line else '' for line in ast.unparse(finalizer).splitlines()) + '\n'
    # Include the exact new ContextVar definition, including its default evaluation.
    overlay += '\n' + ast.unparse(declarations(source)['_tra82_state']) + '\n'
    with TemporaryDirectory(dir=HERE) as work:
        mod = ModuleType('tra82_rsi_probe')
        mod.__file__ = str(Path(work) / 'probe.py')
        Path(mod.__file__).write_text(base)
        exec(compile(base, mod.__file__, 'exec'), mod.__dict__)
        mod._tra82_finalize_selected = lambda owner, payload, *args: ('fused', payload)
        with patch.dict(sys.modules, {mod.__name__: mod}):
            cls = mod.HcuCTHTPrepareAndFinalize
            target = ('HcuCTHTPrepareAndFinalize._dispatch_fixed', cls._dispatch_fixed.__code__.co_firstlineno)
            stage = swap.stage(mod.__name__, overlay, targets=[target], base_hash=locate.text_hash(base))
            assert stage['ok'], stage
            log = journal.Journal('TRA-82 CPU probe')
            result = swap.apply(stage['staged'], log, witness.Witness())
            assert result['ok'], result
            assert cls()._dispatch_fixed() == 'patched dispatch'
            assert mod._tra82_state() is mod._tra82_state()
            assert '_finalize' in cls.__dict__
            yield mod
            assert log.undo_to(0)['ok']
            assert cls()._dispatch_fixed() == 'base dispatch'
            assert '_finalize' not in cls.__dict__
            assert '_tra82_state' not in mod.__dict__


def check_finalizer(source):
    module_name = 'vllm.model_executor.layers.fused_moe.topk_weight_and_reduce'
    no_op = type('TopKWeightAndReduceNoOP', (), {})
    with installed_finalizer(source) as mod, patch.dict(sys.modules, {
            module_name: SimpleNamespace(TopKWeightAndReduceNoOP=no_op)}):
        owner = mod.HcuCTHTPrepareAndFinalize()
        prefix = SimpleNamespace()
        owner.handles = [(None, None, prefix, None, None, None)]
        output = SimpleNamespace()
        args = (None, output, None, None, False, no_op(), True)
        assert owner._finalize(*args) == 'stock'
        prefix._tra82_armed = True
        try:
            owner._finalize(*args)
        except RuntimeError as error:
            assert 'lost its payload' in str(error)
        else:
            raise AssertionError('An armed invocation must never enter stock on loss of its payload')
        prefix._tra82_armed = True
        output._tra82_aa = (owner.handles[0],)
        assert owner._finalize(*args) == ('fused', (owner.handles[0],))
        assert not hasattr(prefix, '_tra82_armed') and not hasattr(output, '_tra82_aa')
        assert owner._finalize(*args) == 'stock'


def check_receivers(mode, source):
    log = []
    stream = object()
    down = SimpleNamespace(device='device')
    raw_head = object()
    handle = ('rank', 'send', 'recv', 'src', 'mask', raw_head)
    pair = object()

    class Event:
        def __init__(self, name, async_finish):
            self.name = name
            self.event = object() if async_finish else None

        def current_stream_wait(self):
            log.append(self.name + ':wait')

    class Target:
        def copy_(self, source, non_blocking=False):
            log.append(('copy', source, non_blocking))

    class Buffer:
        def combine(self, **kwargs):
            assert kwargs['handle'] is handle and kwargs['x'] == 'AB'
            assert kwargs['config'] is pair and kwargs['previous_event'] is None
            log.append('stock')
            return 'stock result', None, Event('stock', kwargs['async_finish'])

        def combine_gather(self, **kwargs):
            assert kwargs['previous_event'] is None and kwargs['config'] is pair
            assert kwargs['x'] is down and kwargs['gather_index'] == 'inverse'
            assert kwargs['gather_topk_ids'] == 'routes' and kwargs['gather_weights'] == 'weights'
            assert kwargs['out'] == 'scratch' and kwargs['out_topk_weights'] is None
            assert kwargs['topk_weights'] is None and not kwargs['allocate_on_comm_stream']
            if mode == 'shadow':
                assert kwargs['handle'][:5] == handle[:5] and kwargs['handle'][5] is clone
            else:
                assert kwargs['handle'] is handle
            log.append('fused')
            return 'fused result', None, Event('fused', kwargs['async_finish'])

    def compare(stock, fused, record):
        assert (stock, fused, record) == ('stock result', 'fused result', 'receipt')
        log.append('compared')

    clone = Target()
    tensor = Target()
    env = {'torch': SimpleNamespace(cuda=SimpleNamespace(current_stream=lambda device: stream)),
           '_tra82_compare': compare}
    names = declarations(source)
    relevant = ('_tra82_finalize_selected', '_tra82_wait', '_tra82_fused')
    exec(compile(ast.Module([names[n] for n in relevant], []), 'receiver-stub', 'exec'), env)
    operands = (down, 'inverse', 'routes', 'weights')
    payload = ((handle, pair, operands, ('scratch', clone), 'receipt', stream) if mode == 'shadow'
               else (handle, pair, operands, 'scratch', stream))
    for asynchronous in (True, False):
        log.clear()
        result = env['_tra82_finalize_selected'](SimpleNamespace(buffer=Buffer()), payload,
                                                 tensor, 'AB', asynchronous)
        if asynchronous:
            assert log == ['stock' if mode == 'shadow' else 'fused']
            result()
        else:
            assert result is None
        prefix = ['stock', *(['stock:wait'] if asynchronous else []), ('copy', raw_head, False)]
        fused = ['fused', *(['fused:wait'] if asynchronous else [])]
        expected = (prefix + fused + ['compared', ('copy', 'stock result', True)] if mode == 'shadow'
                    else fused + [('copy', 'fused result', True)])
        assert log == expected, (log, expected)


def check_votes(source):
    class Vote(list):
        def tolist(self):
            return list(self)

    entries = []
    output = None

    def reduce(vote, *, op, group):
        entries.append(tuple(vote))
        if output is not None:
            vote[:] = output

    dist = ModuleType('torch.distributed')
    dist.all_reduce = reduce
    dist.ReduceOp = SimpleNamespace(MIN='min')
    torch = ModuleType('torch')
    torch.distributed = dist
    torch.int64 = 'int64'
    torch.tensor = lambda data, **kw: Vote(data)
    env = {'torch': torch}
    node = declarations(source)['_tra82_vote']
    exec(compile(ast.Module([node], []), 'vote-stub', 'exec'), env)
    vote = env['_tra82_vote']

    def rank_votes(allowed, phases, forced=(False,) * 8, sizes=(2**31,) * 8):
        nonlocal output
        entries.clear()
        output = None
        for flag, phase, size, force in zip(allowed, phases, sizes, forced):
            vote('group', flag, 'same batch', 3, phase, size, force)
        output = tuple(map(min, zip(*entries)))
        return [vote('group', flag, 'same batch', 3, phase, size, force)
                for flag, phase, size, force in zip(allowed, phases, sizes, forced)]

    with patch.dict(sys.modules, {'torch': torch, 'torch.distributed': dist}):
        assert rank_votes([True] * 8, ['4k'] * 8) == [(True, False)] * 8
        assert rank_votes([True] * 7 + [False], ['4k'] * 8) == [(False, False)] * 8
        assert rank_votes([True] * 8, ['4k'] * 7 + ['64k']) == [(False, False)] * 8
        assert rank_votes([True] * 8, ['4k'] * 8, [False] * 7 + [True]) == [(False, True)] * 8
        assert rank_votes([True] * 8, ['4k'] * 8, sizes=[2**31] * 7 + [2**32]) == [(False, False)] * 8


def check_layout(source):
    class Tensor:
        def __init__(self, shape, dtype, ptr, stride=None):
            self.shape, self.dtype, self.ptr = shape, dtype, ptr
            self.device, self.is_cuda = 'device', True
            self._stride = stride or ((shape[1], 1) if len(shape) == 2 else (1,))

        def size(self, axis):
            return self.shape[axis]

        def element_size(self):
            return self.dtype

        def data_ptr(self):
            return self.ptr

        def stride(self):
            return self._stride

        def is_contiguous(self):
            return self._stride == ((self.shape[1], 1) if len(self.shape) == 2 else (1,))

        def numel(self):
            from math import prod
            return prod(self.shape)

        def __getitem__(self, subscript):
            start, stop, _ = subscript.indices(self.shape[0])
            width = self.shape[1] if len(self.shape) == 2 else 1
            return Tensor((stop - start, *self.shape[1:]), self.dtype,
                          self.ptr + start * width * self.dtype)

        def view(self, *args):
            if args == (4,):
                return Tensor((self.shape[0], self.shape[1] // 2), 4, self.ptr)
            return Tensor((self.numel(),) if args == (-1,) else args, self.dtype, self.ptr)

    rows = 32768
    output = Tensor((rows, 5120), 2, 2**30)
    down = Tensor((rows * 6, 5120), 2, 2**34)
    inverse = Tensor((rows, 6), 4, 2**36)
    ids = Tensor((rows, 6), 8, 2**38)
    weights = Tensor((rows, 6), 4, 2**40)
    cfg = (object(), object(), 24)
    group = SimpleNamespace(rank=lambda: 3)
    prefix = Tensor((8, 24), 4, 2**42)
    prefix._hcu_pcp8_prefill_combine = (cfg[1], cfg[2])
    env = {
        'torch': SimpleNamespace(Tensor=Tensor, cuda=SimpleNamespace(is_current_stream_capturing=lambda: False),
                                 int32=4, int64=8, bfloat16=2, float32=4, bool=1),
        'dbo_enabled': lambda: False,
        'dbo_current_ubatch_id': lambda: 0,
        'is_forward_context_available': lambda: True,
        'get_forward_context': lambda: SimpleNamespace(attn_metadata=True, cudagraph_runtime_mode='NONE',
                                                        additional_kwargs={}),
        '_tra82_provider': lambda *_: (2**31, None),
    }
    nodes = declarations(source)
    exec(compile(ast.Module([nodes[n] for n in ('_tra82_scratch', '_tra82_packed')], []),
                 'layout-stub', 'exec'), env)
    owner = SimpleNamespace(buffer=SimpleNamespace(group=group, rank=3), handles=[None])

    def check(sender, route_ids=ids, activation=down, staged_weights=weights):
        handle = (Tensor((8, 8), 4, 2**43), prefix, prefix, Tensor((rows,), 4, 2**44),
                  Tensor((sender, 8), 1, 2**45), Tensor((sender, 8), 4, 2**46))
        owner.handles[0] = handle
        return env['_tra82_scratch'](owner, handle, cfg, rows, sender, output, activation,
                                    inverse, route_ids, staged_weights, True, True, group)

    with patch.dict(sys.modules, {'vllm.config': SimpleNamespace(CUDAGraphMode=SimpleNamespace(NONE='NONE'))}):
        scratch, reason, limit = check(26214)
        assert reason is None and limit == 26214 and scratch[2] == 2**31
        assert scratch[0].shape == (26214, 5120) and scratch[1].shape == (26214, 8)
        assert scratch[0].ptr + 26214 * 10240 == scratch[1].ptr
        assert check(26215) == (None, 'nvl_capacity_or_owner', 26214)
        assert check(1024, route_ids=Tensor((rows, 6), 4, 2**38))[1] == 'operand_layout'
        assert check(1024, staged_weights=Tensor((rows, 6), 4, 2**40, (8, 1)))[1] == 'operand_layout'
        assert check(1024, activation=output)[1] == 'scratch_overlap'
        env['_tra82_provider'] = lambda *_: (2**30, None)
        assert check(13108) == (None, 'nvl_capacity_or_owner', 13107)
        assert check(13107)[2] == 13107


def main():
    rows = []
    for mode in ('shadow', 'formal'):
        directory = HERE / 'generated' / mode
        manifest = json.loads((directory / 'candidate.json').read_text())
        plan = json.loads((directory / 'rsi-plan.json').read_text())
        assert manifest['accepted_txns'] == [TXN]
        for name, item in manifest['modules'].items():
            base = Path(item['base']).read_text()
            candidate = Path(item['candidate']).read_text()
            targets = item['rsi']['targets']
            assert locate.text_hash(base) == item['rsi']['base_hash']
            assert plan['modules'][name]['source'] == candidate
            result = swap.analyze(base, candidate, targets, item['base'], name,
                                  {tuple(target): True for target in targets})
            assert result['resolved'] == targets and not result['new_error'] and not result['outside_changes'], result
        prepare = plan['modules'][PREPARE]['source']
        check_finalizer(prepare)
        check_receivers(mode, prepare)
        check_votes(prepare)
        check_layout(prepare)
        rows.append({'mode': mode, 'rsi_modules_analyzed': 3, 'install_and_undo': 'pass on stub class',
                     'pre_entry_ep8_vote': 'pass on simulated ranks',
                     'native_slot_limit_and_operand_layout': 'pass on metadata stubs',
                     'receiver_and_buffer_order': 'pass on async and sync stubs'})
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
