#!/usr/bin/env python3
"""Exercise the generated attention method through a local RSI Worker endpoint."""

import ast
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace as NS

import numpy as np
from rsipod.lab import RoleEndpoint

from build import HERE, MODULE, TARGET, build
from summarize import summarize


class Tensor:
    dtype = 'bf16'
    device = 'mock-device'
    is_cuda = True

    def __init__(self, shape, value=None):
        self.shape, self.value = shape, value

    @property
    def T(self):
        return Tensor(self.shape[::-1])

    def __getitem__(self, part):
        return Tensor((len(range(*part.indices(self.shape[0]))), self.shape[1]))

    def is_contiguous(self):
        return True

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.value


def load_fixture(path, torch):
    mod = ModuleType(MODULE)
    mod.__file__ = str(path)
    sys.modules[MODULE] = mod
    tree = ast.parse(path.read_text())
    attention = next(node for node in tree.body if getattr(node, 'name', '') == TARGET.split('.')[0])
    attention.body = [node for node in attention.body if getattr(node, 'name', '') == TARGET.split('.')[1]]
    attention.bases = []
    vars(mod).update(torch=torch, envs=NS(VLLM_MULTI_STREAM_GEMM_TOKEN_THRESHOLD=1024),
                     execute_in_parallel=lambda fn, aux, *args, **kwargs: (
                         fn(), tuple(f() if f else None for f in aux)))
    exec(compile(ast.Module(body=[attention], type_ignores=[]), str(path), 'exec'), vars(mod))
    return mod


def check():
    calls = []
    outputs = []
    times = iter((0.0, 6.0, 6.5))

    class Event:
        def record(self, stream):
            assert stream == 'single-stream'
            self.timestamp = next(times)

        def synchronize(self):
            pass

        def elapsed_time(self, end):
            return end.timestamp - self.timestamp

    def mm(left, right, *, out_dtype):
        assert out_dtype == 'fp32' and right.shape[0] == 5120
        calls.append(right.shape[1])
        value = np.ones((left.shape[0], right.shape[1]), dtype=np.float32)
        result = Tensor(value.shape, value)
        result.dtype = out_dtype
        if right.shape[1] == 1024:
            outputs.append(result)
        return result

    def cat(parts, dim):
        calls.append('cat')
        value = np.concatenate([part.value for part in parts], axis=dim)
        result = Tensor(value.shape, value)
        result.dtype = 'fp32'
        return result

    cuda = NS(Event=lambda **_: Event(), current_stream=lambda _: 'single-stream',
              is_current_stream_capturing=lambda: False, mem_get_info=lambda _: (1 << 30, 1 << 30))
    torch = NS(Tensor=Tensor, cuda=cuda, mm=mm, cat=cat, bfloat16='bf16', float32='fp32')
    with TemporaryDirectory(dir=HERE) as tmp:
        directory = Path(tmp)
        modinfo = build(directory)['modules'][MODULE]
        mod = load_fixture(Path(modinfo['base']), torch)
        attention = mod.DeepseekV4Attention()
        attention.compressor = NS(fused_wkv_wgate=NS(weight=Tensor((1024, 5120))),
                                  compress_ratio=2, pcp_size=8, pcp_rank=0,
                                  prefix='model.layers.2.attn.compressor')
        attention.indexer, attention.aux_stream_list = None, None
        attention.ln_events, attention._fused_wqa_wkv_gemm = [None] * 3, lambda _: 'qr_kv'
        x = Tensor((4096, 5120))
        method = attention._run_parallel_input_projections
        stock_code = method.__func__.__code__
        worker, core = RoleEndpoint('worker', rank=0), RoleEndpoint('core')
        txn = 'tra84-local-shadow'
        plan = {'id': txn, 'modules': {MODULE: {**modinfo['rsi'], 'on': ['worker'],
                                             'source': Path(modinfo['candidate']).read_text()}}}
        installed = worker.prepare(plan)
        assert installed['ok'], installed
        assert core.prepare(plan)['abstain']
        for verb in ('validate', 'commit'):
            reply = worker.local(verb, txn)
            assert reply['ok'], reply

        phase = directory / 'workload.phase'
        workers = [{'pid': os.getpid() + rank} for rank in range(8)]
        phase.write_text('4k\n')
        assert method(x)[1] is outputs[-1] and calls == [1024]
        phase.write_text('64k\n')
        attention.compressor.pcp_rank = 1
        assert method(x)[1] is outputs[-1] and calls == [1024, 1024]
        attention.compressor.pcp_rank = 0
        assert method(Tensor((832, 5120)))[1] is outputs[-1]
        assert not (directory / 'shadow-rank0.claim').exists()
        assert method(x)[1] is outputs[-1]
        assert method(x)[1] is outputs[-1]
        assert calls == [1024, 1024, 1024, 1024, 512, 512, 'cat', 1024], calls
        result = summarize(directory, workers)
        assert result['passed'] and result['fp32_exact_equal'], result
        assert result['extrapolated_three_projection_ms'] == 16.5
        receipt = directory / 'shadow-rank0.jsonl'
        body = result['receipt']
        receipt.write_text(json.dumps(dict(body, split_ms=4.0)) + '\n')
        assert not summarize(directory, workers)['passed']
        receipt.write_text(json.dumps(dict(body, pid=body['pid'] + 1)) + '\n')
        assert not summarize(directory, workers)['passed']

        proof = worker.local('proof', txn)
        assert proof['ok'] and proof['witness'], proof
        undone = worker.local('undo', txn)
        assert undone['ok'] and method.__func__.__code__ is stock_code, undone
        assert core.local('undo', txn)['abstain']
        return {'result': 'pass', 'scope': 'local Worker RSI with mocked device operations',
                'checks': ['64k rank0 and exact shape only', 'one shot', 'stock object returned',
                           'finite elementwise receipt', 'timing and identity rejection', 'undo'],
                'proof': proof['witness']}


if __name__ == '__main__':
    print(json.dumps(check(), indent=2))
