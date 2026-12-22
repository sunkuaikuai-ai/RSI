"""Check the exact AB source with CPU Torch, Triton and a local RSI endpoint."""

import argparse
import ast
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import triton
import triton.language as tl


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[3]
PLUGIN_PATH = Path('adapter_extension/src/hcu_vllm_das/moe/ct_w4a8_runtime.py')
BASE = WORKSPACE.parent / 'vllm-hcu' / PLUGIN_PATH
CORE = (WORKSPACE.parents[1] / 'prefill-issue-rsi-20261204/vllm/vllm'
        / 'model_executor/layers/fused_moe/deep_gemm_utils.py')
CANDIDATE = HERE / 'ct_w4a8_runtime.candidate.py'
COMPILE = HERE.parent / 'AB-target/compile.27BK8VXr/compiled.json'
KERNEL = '_fixed_ht_gather_5120_kernel'
STOCK_KERNEL = '_fwd_kernel_ep_gather'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract_function(path, name):
    source = path.read_text()
    node, = (node for node in ast.parse(source).body
             if isinstance(node, ast.FunctionDef) and node.name == name)
    first = node.decorator_list[0].lineno if node.decorator_list else node.lineno
    return ''.join(source.splitlines(keepends=True)[first - 1:node.end_lineno])


def load_kernels(root):
    path = root / 'gather_kernels.py'
    path.write_text('from triton import jit\nimport triton\nimport triton.language as tl\n\n'
                    + extract_function(CORE, STOCK_KERNEL) + '\n\n'
                    + extract_function(CANDIDATE, KERNEL))
    spec = importlib.util.spec_from_file_location('ab_gather_kernels', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return getattr(module, STOCK_KERNEL), getattr(module, KERNEL)


def storage_view(rows, width, dtype, left, right, top, fill):
    backing = torch.full((rows + top + 1, left + width + right), fill, dtype=dtype)
    return backing, backing[top:top + rows, left:left + width]


def values(rows, route_dtype, padded, seed):
    rng = torch.Generator().manual_seed(seed)
    def view(n, width, dtype, left, right, top, fill):
        if padded:
            return storage_view(n, width, dtype, left, right, top, fill)
        data = torch.full((n, width), fill, dtype=dtype)
        return data, data

    _, down = view(35, 5120, torch.bfloat16, 5, 11, 2, float('nan'))
    down.copy_((torch.randn(down.shape, generator=rng) * 2).to(torch.bfloat16))
    _, routes = view(rows, 6, route_dtype, 2, 3, 1, -5)
    _, weights = view(rows, 6, torch.float32, 1, 7, 3, float('nan'))
    _, inverse = view(rows, 6, torch.int32, 4, 2, 2, -2147483648)
    pattern = torch.rand((rows, 6), generator=rng) < 0.55
    if rows > 32:
        pattern[32:] = False
        pattern[-1, 5] = True
        pattern[min(rows - 1, 1024), 1] = True
    for row in range(min(rows, 7)):
        pattern[row] = torch.arange(6) < row
    routes[pattern] = torch.randint(0, 52, (int(pattern.sum()),), generator=rng,
                                    dtype=route_dtype)
    weights[pattern] = torch.randn((int(pattern.sum()),), generator=rng)
    inverse[pattern] = torch.randint(13, 35, (int(pattern.sum()),), generator=rng,
                                     dtype=torch.int32)
    if rows >= 7:
        down[:4] = torch.tensor([2.0 ** 24, 1.0, -(2.0 ** 24), 1.0])[:, None]
        inverse[4, :4] = torch.arange(4, dtype=torch.int32)
        weights[4, :4] = 1.0
        down[4] = 1.0
        inverse[1, 0], weights[1, 0] = 4, 1 + 1 / 256
        down[5] = 1.0
        inverse[2, :2] = 5
        weights[2, :2] = torch.tensor([1.0, 3 / 256])
        down[6, [1023, 1024, 4095, 4096, 5119]] = float('nan')
        down[6, 0], down[6, 1], down[6, 2] = float('inf'), -float('inf'), -0.0
        inverse[3, 0], weights[3, 0] = 6, 1.0

    layout = (5, 11, 2) if padded else (0, 0, 0)
    return down, routes, weights, inverse, layout


def oracle(down, routes, weights, inverse):
    accum = torch.zeros((routes.size(0), 5120), dtype=torch.float32)
    for slot in range(6):
        valid = routes[:, slot] >= 0
        active_rows = inverse[valid, slot].long()
        accum[valid] += down[active_rows].float() * weights[valid, slot, None]
    return accum.to(torch.bfloat16)


def compare(stock, candidate, rows, route_dtype, padded, seed, *, check_oracle=True):
    down, routes, weights, inverse, layout = values(rows, route_dtype, padded, seed)
    base_backing, base = storage_view(rows, 5120, torch.bfloat16, *layout, -321.0)
    ab_backing, ab = storage_view(rows, 5120, torch.bfloat16, *layout, -321.0)
    programs = min(rows, 1024)
    stock[(5, programs)](
        rows, down, *down.stride(), routes, *routes.stride(), weights, *weights.stride(),
        inverse, *inverse.stride(), base, *base.stride(), topk_num=6, expert_map=None,
        HAS_EXPERT_MAP=False, BLOCK_D=1024, num_warps=2,
    )
    candidate[(programs,)](
        down, routes, weights, inverse, ab, rows, down.stride(0), routes.stride(0),
        weights.stride(0), inverse.stride(0), ab.stride(0), num_warps=8,
    )
    assert torch.equal(base_backing.view(torch.int16), ab_backing.view(torch.int16)), (
        rows, route_dtype, padded,
    )
    is_nan = ab.isnan()
    assert torch.all(ab[0].view(torch.int16) == 0)
    if check_oracle:
        expected = oracle(down, routes, weights, inverse)
        assert torch.equal(expected.isnan(), is_nan)
        assert torch.equal(ab.view(torch.int16)[~is_nan], expected.view(torch.int16)[~is_nan])
        if rows >= 7:
            assert torch.all(ab[1] == 1.0) and torch.all(ab[2] == 1 + 2 / 128)
            assert torch.all(ab[4] == 1.0)
    canaries = torch.ones_like(ab_backing, dtype=torch.bool)
    left, _, top = layout
    canaries[top:top + rows, left:left + 5120] = False
    assert torch.all(ab_backing[canaries] == -321.0)
    return {'rows': rows, 'programs': programs, 'route_dtype': str(route_dtype),
            'row_strides': [tensor.stride(0) for tensor in (down, routes, weights, inverse, ab)],
            'nonzero_offsets': padded, 'bf16_values': ab.numel(),
            'untouched_canaries': int(canaries.sum()), 'nan_outputs': int(is_nan.sum())}


def interpreter(root):
    from triton.runtime import interpreter as triton_interpreter

    stock, candidate = load_kernels(root)
    cases = [(1, torch.int64, False), (7, torch.int32, False), (7, torch.int64, True),
             (19, torch.int32, True), (31, torch.int64, False), (4097, torch.int64, True)]
    original = triton_interpreter._convert_float

    def convert(value, source, dest, rounding):
        # The CPU interpreter's generic conversion does not implement BF16 ties to even.
        if source == tl.float32 and dest == tl.bfloat16:
            bits = value.view(np.uint32)
            rounded = (bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16
            nan = (bits & np.uint32(0x7FFF_FFFF)) > np.uint32(0x7F80_0000)
            return np.where(nan, (bits >> 16) | 0x40, rounded).astype(np.uint16)
        if source == tl.bfloat16 and dest == tl.float32:
            return value.astype(np.uint32) << 16
        return original(value, source, dest, rounding)

    raw = compare(stock, candidate, *cases[2], 2, check_oracle=False)
    with patch.object(triton_interpreter, '_convert_float', convert):
        checked = [compare(stock, candidate, *shape, seed) for seed, shape in enumerate(cases)]
    return {'stock_interpreter_parity': raw, 'round_to_nearest_even_oracle': checked}


def local_rsi(root):
    from kernel.locate import text_hash
    from rsipod.lab import RoleEndpoint

    class FixedHTExpertTokens:
        pass

    class FixedHTInt8ExpertTokens(FixedHTExpertTokens):
        pass

    class StubTensor:
        device = 'cuda:0'
        is_cuda = True
        def __init__(self, shape, dtype, inner=1):
            self.shape, self.dtype, self.inner = shape, dtype, inner
            self.ndim = len(shape)
        def size(self, dim):
            return self.shape[dim]
        def stride(self, dim):
            return (self.shape[1] * self.inner, self.inner)[dim]
        def view(self, **kwargs):
            return self
        def to(self, **kwargs):
            return self
        def contiguous(self):
            return self

    calls = Counter()
    def gather(**kwargs):
        calls['stock'] += 1

    def stub(name, **bindings):
        if name not in sys.modules:
            new = ModuleType(name)
            new.__path__ = []
            sys.modules[name] = new
            parent, _, member = name.rpartition('.')
            if parent:
                setattr(stub(parent), member, new)
        target = sys.modules[name]
        vars(target).update(bindings)
        return target

    # Compile and import the entire exact base file. Only unrelated imports and calls use doubles.
    prefix = 'vllm.model_executor.layers.fused_moe'
    stub(f'{prefix}.modular_kernel', FusedMoEExpertsModular=object)
    stub(f'{prefix}.activation', MoEActivation=None)
    stub(f'{prefix}.all2all_utils', maybe_make_prepare_finalize=None)
    stub(f'{prefix}.deep_gemm_utils', compute_aligned_M=None, ep_scatter=None,
         deepgemm_unpermute_and_reduce=gather)
    stub(f'{prefix}.topk_weight_and_reduce', TopKWeightAndReduceDelegate=None,
         TopKWeightAndReduceNoOP=None)
    stub(f'{prefix}.utils', _resize_cache=lambda _, shape: StubTensor(shape, torch.bfloat16))
    stub('vllm.model_executor.layers.quantization.utils.quant_utils',
         kInt4W4A8StaticChannelSym=None, kInt8DynamicTokenSym=None)
    stub('vllm.platforms', current_platform=None)
    stub('vllm.triton_utils', tl=tl, triton=triton)
    stub('ab_fixture.adapter_api', adapter_module=lambda _: None)
    stub('ab_fixture.moe.ct_w4a8_hints', expected_m=None, masked_gemm=None)
    stub('ab_fixture.moe.ct_w4a8_prepare', DeepEPHTPrepareAndFinalize=None,
         DeepEPLLPrepareAndFinalize=None, FixedHTExpertTokens=FixedHTExpertTokens,
         FixedHTInt8ExpertTokens=FixedHTInt8ExpertTokens,
         HcuCTHTPrepareAndFinalize=None, HcuCTLLPrepareAndFinalize=None)
    name = 'ab_fixture.moe.ct_w4a8_runtime'
    base, candidate = BASE.read_text(), CANDIDATE.read_text()
    path = root / 'ct_w4a8_runtime.py'
    path.write_text(base)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    module.deepgemm_moe_permute = lambda **_: (
        None, None, StubTensor((1, 1), torch.int32), StubTensor((4096, 6), torch.int32), None,
    )
    experts = object.__new__(module.HcuCTContiguousExperts)
    original = experts.apply.__func__
    original_code = original.__code__
    experts._check = lambda *_: None
    experts._aligned_rows = lambda *_: 4096
    experts.moe_problem_size = lambda *_: (52, 4096, 4608, 5120, 6)
    experts._fixed_segment_alignment = 256
    experts.weights = (None, None)
    experts.w1_scale = experts.w2_scale = None
    experts._segment_quant = None
    experts._live_row_activation = False
    experts._gather = gather
    experts.quant_config = SimpleNamespace(gemm1_clamp_limit=None)
    def gemm(*args):
        calls['gemm'] += 1
    experts.ops = SimpleNamespace(gemm_contiguous=gemm, silu_quant=lambda *a, **kw: (None, None))
    hidden = StubTensor((4096, 5120), torch.int8)
    output = StubTensor((4096, 5120), torch.bfloat16)
    routes = StubTensor((4096, 6), torch.int64)
    weights = StubTensor((4096, 6), torch.float32)
    def invoke(out=output, ids=routes, meta=FixedHTInt8ExpertTokens()):
        experts.apply(out, hidden, None, None, weights, ids, None, 416, None, None, None,
                      hidden, output, meta, False)

    invoke()
    worker = RoleEndpoint('worker', rank=0)
    plan = {'id': 'ab-local', 'modules': {name: {'on': ['worker'], 'source': candidate,
                                                'base_hash': text_hash(base)}}}
    prepared = worker.prepare(plan)
    assert prepared['ok'] and not prepared['findings'], prepared
    committed = worker.local('commit', plan['id'])
    assert committed['ok'], committed
    kernel = getattr(module, KERNEL)
    def launch(*args, grid, warmup, **kwargs):
        assert args[4] is output and grid == (1024,) and kwargs['num_warps'] == 8
        assert not warmup and calls['gemm'] == 4
        calls['AB'] += 1

    props = SimpleNamespace(gcnArchName='gfx938:sramecc+', multi_processor_count=64)
    with (patch.object(kernel, 'run', side_effect=launch),
          patch.object(torch.version, 'hip', 'offline stub'),
          patch.object(torch.cuda, 'get_device_properties', return_value=props),
          patch.object(torch.cuda, 'is_current_stream_capturing', return_value=False) as capture):
        invoke()
        assert calls['AB'] == calls['stock'] == 1
        invoke(ids=StubTensor((4096, 6), torch.int64, inner=2))
        invoke(out=StubTensor((2048, 5120), torch.bfloat16))
        invoke(meta=FixedHTExpertTokens())
        capture.return_value = True
        invoke()
        capture.return_value = False
        props.gcnArchName = 'gfx942'
        invoke()
        experts._gather = lambda **_: calls.update(['override'])
        invoke()
        assert calls['AB'] == 1 and calls['stock'] == 6 and calls['override'] == 1

    undone = worker.local('undo', plan['id'])
    assert undone['ok'] and worker.lp.at_base()['ok'], undone
    assert experts.apply.__func__ is original and original.__code__ is original_code
    assert not hasattr(module, KERNEL) and not hasattr(module, '_try_fixed_ht_gather_5120')
    experts._gather = gather
    invoke()
    assert calls['stock'] == 7
    return {'candidate_calls': calls['AB'], 'stock_calls': calls['stock'],
            'custom_gather_calls': calls['override'], 'gemm_calls': calls['gemm'],
            'exact_original_apply_restored': True, 'transaction_was_local': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('interpreter', 'rsi'))
    mode = parser.parse_args().mode
    receipt = json.loads(COMPILE.read_text())
    assert receipt['candidate_sha256'] == sha(CANDIDATE)
    assert receipt['reference_sha256'] == sha(CORE)
    assert torch.version.cuda is None and torch.version.hip is None
    torch.set_num_threads(1)
    execute = interpreter if mode == 'interpreter' else local_rsi
    with tempfile.TemporaryDirectory(dir=HERE) as path:
        result = execute(Path(path))
    print(json.dumps({'mode': mode, 'triton': triton.__version__, 'torch': torch.__version__,
                      'candidate_sha256': sha(CANDIDATE), 'stock_core_sha256': sha(CORE),
                      'result': result}, indent=2))


if __name__ == '__main__':
    main()
