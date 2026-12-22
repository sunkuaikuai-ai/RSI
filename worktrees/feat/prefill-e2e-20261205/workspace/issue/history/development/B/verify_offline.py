"""Reproduce candidate B's local evidence with a cached Torch/Triton environment."""

import argparse
import ast
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import CodeType, FunctionType, ModuleType

import torch
import triton


HERE = Path(__file__).resolve().parent
REPO = HERE / 'vllm-hcu'
SOURCE = Path('adapter_extension/src/hcu_vllm_das/moe')
PREFIX = 'hcu_vllm_das.moe.'
SCATTER = 'ct_w4a8_fixed_int8_scatter'
RUNTIME = 'ct_w4a8_runtime'
WITNESS = PREFIX + SCATTER + ':_init_fixed_int8_scatter'


def source(name, base=False):
    path = SOURCE / (name + '.py')
    if base:
        return subprocess.check_output(['git', '-C', str(REPO), 'show', f'HEAD:{path}'], text=True)
    return (REPO / path).read_text()


def load_scatter(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class FixedHTInt8ExpertTokens:
    def __init__(self, counts):
        self.expert_num_tokens = counts


def load_permute(name, text, path):
    # Keep the exact function and its source positions, replacing only external imports.
    module = ModuleType(name)
    module.__file__ = str(path)
    tree = ast.parse(text)
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                module.__dict__[alias.asname or alias.name.split('.')[0]] = None
    module.torch = torch
    module.FixedHTInt8ExpertTokens = FixedHTInt8ExpertTokens
    module_code = compile(tree, module.__file__, 'exec', dont_inherit=True)
    code = next(item for item in module_code.co_consts
                if isinstance(item, CodeType) and item.co_name == 'deepgemm_moe_permute')
    function = FunctionType(code, module.__dict__)
    definition = next(node for node in tree.body if getattr(node, 'name', None) == code.co_name)
    function.__kwdefaults__ = {parameter.arg: ast.literal_eval(default)
                               for parameter, default in zip(definition.args.kwonlyargs,
                                                             definition.args.kw_defaults)
                               if default is not None}
    module.deepgemm_moe_permute = function
    sys.modules[name] = module
    return module


def stage_offline(scratch, base_scatter):
    from kernel import jit, locate, swap

    runtime_path = scratch / (RUNTIME + '.py')
    runtime_path.write_text(source(RUNTIME, base=True))
    base_runtime = load_permute(PREFIX + RUNTIME, runtime_path.read_text(), runtime_path)
    for module, short_name in ((base_scatter, SCATTER), (base_runtime, RUNTIME)):
        base_hash = locate.text_hash(source(short_name, base=True))
        candidate = source(short_name)
        reply = swap.stage(module.__name__, candidate, base_hash=base_hash)
        print(json.dumps({'module': module.__name__, 'base_hash': base_hash,
                          'ok': reply['ok'], 'findings': reply['findings'],
                          'targets': reply['targets'], 'items': reply['items']}, sort_keys=True))
        assert reply['ok'] and not reply['findings']
        staged = reply['staged']
        assert len(staged.swaps) == 1 and not staged.jits and not staged.removes
        if short_name == SCATTER:
            added, = staged.pending_adds
            assert added['key'].startswith(WITNESS + ':')
            namespace = {}
            # Reproduce inspection of the added definition in a scratch namespace.
            with jit.seeded_lines(module.__file__, candidate):
                exec(added['code'], module.__dict__, namespace)
            kernel, _ = jit.unwrap(namespace[added['name']])
            assert kernel is not None and not jit.missing(kernel)
            assert len(kernel.parse().body) == 1 and '__rsipod_hit__' not in kernel.src
            assert added['name'] not in module.__dict__
            print(f'Added JIT source and RSI launch-hook ABI inspected offline: {added["key"]}')
        else:
            assert not staged.pending_adds


def check_scatter(base, candidate):
    cases = [
        ('all_padding', 7, 23, 6, 7, 256, 768, False, ()),
        ('strided_masked_tail', 9, 23, 6, 7, 128, 1152, True,
         ((0, 0, 0), (0, 2, 6), (1, 1, 0), (2, 5, 3), (6, 1, 6))),
        ('full_tile', 8, 32, 1, 4, 256, 1024, False,
         tuple((row, 0, row % 4) for row in range(8))),
        ('expert_alignment_128', 129, 5120, 6, 52, 128, 1024, False,
         tuple((row, 0, 0) for row in range(129)) + ((0, 2, 51), (128, 5, 51))),
        ('expert_alignment_256', 257, 64, 6, 104, 256, 1280, False,
         tuple((row, 0, 2) for row in range(257)) + ((0, 3, 103), (256, 1, 103))),
    ]
    for label, rows, hidden, topk, experts, align, aligned, strided, entries in cases:
        routes = torch.full((rows, topk * 2), -1, dtype=torch.int64)[:, ::2] if strided else \
            torch.full((rows, topk), -1, dtype=torch.int64)
        data = torch.arange(rows * (hidden + 3), dtype=torch.int32).remainder(251).sub(125)
        data = data.to(torch.int8).reshape(rows, hidden + 3)[:, :hidden]
        scales = (torch.arange(rows * 2, dtype=torch.float32) + 1).reshape(rows, 2)[:, :1]
        counts = torch.zeros(experts, dtype=torch.int32)
        for row, slot, expert in entries:
            routes[row, slot] = expert
            counts[expert] += 1
        expected_ends = [0] * experts
        for expert in range(1, experts):
            expected_ends[expert] = expected_ends[expert - 1] + triton.cdiv(int(counts[expert - 1]), align) * align
        expected_data = torch.full((aligned, hidden + 3), -128, dtype=torch.int8)
        scale_width = 2 if strided else 1
        expected_scales = torch.full((aligned, scale_width), -99.0, dtype=torch.float32)
        expected_scales[:, 0] = 0.0
        expected_indices = torch.full((aligned,), -1, dtype=torch.int32)
        expected_inverse = torch.full((rows, topk), -77, dtype=torch.int32)
        for row, slot, expert in sorted(entries):
            dest = expected_ends[expert]
            expected_ends[expert] += 1
            expected_data[dest, :hidden] = data[row]
            expected_scales[dest, 0] = scales[row, 0]
            expected_indices[dest] = expert
            expected_inverse[row, slot] = dest
        for scatter, fused in ((base.scatter_fixed_int8, False), (candidate.scatter_fixed_int8, True)):
            out_data = torch.full_like(expected_data, -128)
            out_scale = torch.full_like(expected_scales, -99.0 if fused else 0.0)
            indices = torch.full_like(expected_indices, 91 if fused else -1)
            inverse = torch.full_like(expected_inverse, -77)
            ends = torch.full_like(counts, -90)
            scatter(data, scales, routes, counts, ends, out_data[:, :hidden],
                    out_scale[:, :1], indices, inverse, align)
            assert torch.equal(out_data, expected_data)
            assert torch.equal(out_scale if fused else out_scale[:, :1],
                               expected_scales if fused else expected_scales[:, :1])
            assert torch.equal(indices, expected_indices)
            assert torch.equal(inverse, expected_inverse)
            assert ends.tolist() == expected_ends
        print(f'PASS Triton interpreter base and B vs oracle: {label}, {len(entries)} live routes')


def check_permute():
    runtime = load_permute(PREFIX + RUNTIME, source(RUNTIME), REPO / SOURCE / (RUNTIME + '.py'))
    fallback_calls = []

    def fallback(**kwargs):
        assert kwargs['output_tensor_scale'].count_nonzero() == 0
        assert (kwargs['m_indices'] == -1).all()
        assert kwargs['expert_map'] is expert_map and kwargs['align_m'] == 256
        fallback_calls.append(1)

    runtime.ep_scatter = fallback
    counts = torch.tensor([1, 1, 0], dtype=torch.int64)
    args = dict(aq=torch.arange(14, dtype=torch.int8).reshape(2, 7), aq_scale=torch.tensor([0.5, 0.25]),
                topk_ids=torch.tensor([[0], [1]], dtype=torch.int64), local_num_experts=3,
                expert_map=None, aq_out=torch.empty((512, 7), dtype=torch.int8), block_size=7)
    _, scales, indices, inverse, ends = runtime.deepgemm_moe_permute(
        **args, expert_tokens_meta=FixedHTInt8ExpertTokens(counts), alignment=128)
    assert not fallback_calls
    assert scales[[0, 128], 0].tolist() == [0.5, 0.25] and scales.count_nonzero() == 2
    assert indices.dtype == inverse.dtype == ends.dtype == torch.int32 and scales.dtype == torch.float32
    assert indices[[0, 128]].tolist() == [0, 1] and (indices == -1).sum() == 510
    assert inverse.tolist() == [[0], [128]] and ends.tolist() == [1, 129, 256]
    expert_map = torch.arange(3, dtype=torch.int32)
    args['expert_map'] = expert_map
    runtime.deepgemm_moe_permute(**args, expert_tokens_meta=type('Other', (), {'expert_num_tokens': counts})())
    assert fallback_calls == [1]
    print('PASS Python permutation: fixed branch INT8/FP32 and route/end outputs; fallback init and arguments')


def compile_kernels(candidate, arch):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    target = GPUTarget('hip', arch, 64)
    for align in (128, 256):
        init_sig = dict(counts='*i32', starts='*i32', dest_scales='*fp32', indices='*i32', rows='i32')
        constants = dict(EXPERTS=52, BLOCK_E=64, ALIGN=align, BLOCK_M=1024, dest_scale_stride=1)
        binary = triton.compile(ASTSource(candidate._init_fixed_int8_scatter, init_sig, constants), target=target)
        assert 'tt.scan' in binary.asm['ttir'] and binary.asm['ttir'].count('tt.store') == 3
        print(f'PASS offline {arch} init align={align}: HSACO {hashlib.sha256(binary.asm["hsaco"]).hexdigest()}')
    scatter_runtime = dict(data='*i8', scales='*fp32', routes='*i64', starts='*i32', dest_data='*i8',
                           dest_scales='*fp32', indices='*i32', inverse='*i32', rows='i32')
    scatter_constants = dict(data_stride=5120, scale_stride=1, route_stride0=6, route_stride1=1,
                             dest_stride=5120, dest_scale_stride=1, inverse_stride=6,
                             HIDDEN=5120, TOPK=6, EXPERTS=52, BLOCK_D=8192, BLOCK_K=8)
    binary = triton.compile(ASTSource(candidate._scatter_fixed_int8, scatter_runtime, scatter_constants),
                            target=target, options={'num_warps': 8})
    print(f'PASS offline {arch} unchanged scatter: HSACO {hashlib.sha256(binary.asm["hsaco"]).hexdigest()}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['stage', 'interpret', 'compile'])
    parser.add_argument('--arch', default='gfx938')
    args = parser.parse_args()
    print(f'Python {sys.version.split()[0]}, torch {torch.__version__}, Triton {triton.__version__}', flush=True)
    with TemporaryDirectory(prefix='verify-', dir=HERE) as tmp:
        scratch = Path(tmp)
        base_path = scratch / (SCATTER + '.py')
        base_path.write_text(source(SCATTER, base=True))
        base = load_scatter(PREFIX + SCATTER, base_path)
        if args.mode == 'stage':
            stage_offline(scratch, base)
            return
        candidate = load_scatter(PREFIX + SCATTER, REPO / SOURCE / (SCATTER + '.py'))
        if args.mode == 'interpret':
            check_scatter(base, candidate)
            check_permute()
        else:
            triton.knobs.cache.dir = str(scratch / 'cache')
            compile_kernels(candidate, args.arch)


if __name__ == '__main__':
    main()
