"""Compare FlashMLA inputs with Triton on CPU and verify RSI undo at 947c66a."""
import ast
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import FunctionType, ModuleType, SimpleNamespace
from unittest.mock import patch

assert all(os.environ.get(key) == '' for key in
           ('CUDA_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES'))

import torch
import triton
import triton.language as tl
from triton.runtime.interpreter import InterpretedFunction
from kernel import jit, swap
from kernel.coordinator import LocalParticipant
from kernel.locate import content_hash, text_hash

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[7]
CORE = ROOT / 'vllm'
ADAPTER = HERE.parents[4] / 'adapter-das'
SPEC = json.loads((HERE / 'candidate.json').read_text())
BASE = SPEC['bases']['vllm-hcu']
ADAPTER_HEAD = SPEC['bases']['adapter-das']
WORKSPACE = 'hcu_vllm_das.dsv41.prefill_workspace'
LAYER_SPLIT = 'hcu_vllm_das.v41_pcp_layer_split'
PROVIDER = 'hcu_adapter.kernels.mla_sparse_prefill_dtk'
KERNEL = '_mask_prefill_selectors'
Y_TXN = 'local-tra76-warm'
PREFIX = Path('adapter_extension/src')
CACHE_UTILS = 'vllm/models/deepseek_v41/common/ops/cache_utils.py'
AMD = 'vllm/models/deepseek_v41/amd/rocm.py'
ARCHIVE = json.loads((HERE.with_name('R') / 'installed-provider.json').read_text())['packages']


def git(repo, *args):
    return subprocess.check_output(['git', '--no-optional-locks', '-C', str(repo), *args], text=True)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def stub(name, **attrs):
    module = ModuleType(name)
    vars(module).update(attrs)
    sys.modules[name] = module
    parent, _, child = name.rpartition('.')
    if parent in sys.modules:
        setattr(sys.modules[parent], child, module)
    return module


def load_function(module, source, file, name, class_name=None):
    nodes = ast.parse(source).body
    if class_name:
        nodes = next(n for n in nodes if getattr(n, 'name', None) == class_name).body
    entry = next(n for n in nodes if getattr(n, 'name', None) == name)
    entry.decorator_list = [d for d in entry.decorator_list if not isinstance(d, ast.Name)
                            or d.id != 'staticmethod']
    future = ast.parse('from __future__ import annotations').body
    exec(compile(ast.Module(body=[*future, entry], type_ignores=[]), str(file), 'exec'), vars(module))
    return getattr(module, name)


def core_function(module, relative, name, class_name=None):
    file = CORE / relative
    receipt = ARCHIVE['vllm']['files'][relative]
    assert receipt['record_matches'] and sha256(file.read_bytes()) == receipt['sha256'], relative
    return load_function(module, file.read_text(), file, name, class_name)


def adapter_module(name):
    relative = name.replace('.', '/') + '.py'
    source = git(ADAPTER, 'show', f'{ADAPTER_HEAD}:{relative}')
    module = stub(name, __file__=str(ADAPTER / relative))
    exec(compile(source, module.__file__, 'exec'), vars(module))
    return module


def accepted(result):
    assert result['ok'], result
    return result


def equal(left, right):
    assert len(left) == len(right)
    for a, b in zip(left, right):
        assert a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)


for name in ('vllm', 'vllm.models', 'vllm.models.deepseek_v41', 'vllm.models.deepseek_v41.amd',
             'vllm.models.deepseek_v41.common', 'vllm.models.deepseek_v41.common.ops', 'hcu_adapter',
             'hcu_adapter.infra', 'hcu_adapter.bridges', 'hcu_adapter.kernels', 'hcu_vllm_das',
             'hcu_vllm_das.dsv41', 'flash_mla'):
    stub(name, __path__=[])
stub('vllm.triton_utils', tl=tl, triton=triton)
stub('vllm.forward_context', get_forward_context=lambda: case.context, override_forward_context=None)
stub('hcu_vllm_das.dsa_prefill_pages', active_prefill_pages=lambda: case.pages)
case = SimpleNamespace(pages=None, context=None, arch='gfx938')
stub('hcu_vllm_das.dsa_cache_layer_split',
     layer_split_state=lambda: (8, (2, 8, 14, 20), 0), **dict.fromkeys((
         '_prefix_owner_rank', 'broadcast_kv_source_cache', 'record_layer_split_state',
         'swa_cache_owner_rank', 'owner_swa_write_metadata', '_is_owner')))

core_launches, mask_launches, vendor_inputs, fallback_inputs = [], [], [], []
ops = stub('vllm.models.deepseek_v41.common.ops.cache_utils', torch=torch, tl=tl, triton=triton,
           next_power_of_2=triton.next_power_of_2, _SPARSE_PREFILL_TOPK_ALIGNMENT=128,
           _COMBINE_TOPK_SWA_NUM_WORKERS=256)
core_kernel = core_function(ops, CACHE_UTILS, 'kernel', 'CombineTopkSwaIndicesKernel')
core_call = core_function(ops, CACHE_UTILS, '__call__', 'CombineTopkSwaIndicesKernel')
ops._COMBINE_TOPK_SWA_INDICES_KERNEL = type('CoreCombiner', (), {
    '__call__': core_call, 'kernel': core_kernel,
})()
core_combine = core_function(ops, CACHE_UTILS, 'combine_topk_swa_indices')


def gather_cpu(out, k_cache, seq_lens, gather_lens, block_table, block_size, offset,
               use_fnuz=False, max_gather_len=None):
    if gather_lens is None:
        out.fill_(float(k_cache))
    else:
        for i, width in enumerate(gather_lens):
            out[i, offset:offset + int(width)].fill_(float(k_cache))


def mock_attention(q, kv, indices, topk_length, out):
    valid_count = (indices.reshape(q.shape[0], -1) >= 0).sum(dim=1)
    result = valid_count.to(q.dtype) + topk_length.to(q.dtype)
    out.copy_(result[:, None, None].expand_as(q))


def native_extension(q, kv, indices, scale, d_v, sink, lengths, *tail):
    rows, _, width = indices.shape
    assert rows == q.shape[0] and indices.is_contiguous()
    assert d_v == 512 and all(option is None for option in tail)
    assert lengths is None or lengths.is_contiguous()
    if lengths is not None:
        outside_length = torch.arange(width)[None, :] >= lengths[:, None]
        assert bool((indices[:, 0, :][outside_length] == -1).all())
    vendor_inputs.append((indices.clone(), None if lengths is None else lengths.clone(),
                          None if sink is None else sink.clone()))
    ids = indices[:, 0, :].long()
    valid = (ids >= 0) & (ids < kv.shape[0])
    values = kv[:, 0, 0][ids.clamp(0, kv.shape[0] - 1)]
    # Read every valid index, even beyond the logical length, to expose NaN tails.
    summed = torch.where(valid, values, 0).float().sum(dim=-1)
    output = summed[:, None, None].expand_as(q).to(q.dtype).contiguous()
    indices.fill_(99)  # Model a vendor writing to its private selector buffer.
    return output, None, None


def stock_attention(q, kv, indices, topk_length, out, **_kwargs):
    fallback_inputs.extend([indices.clone(), topk_length.clone()])
    mock_attention(q, kv, indices, topk_length, out)


rocm = stub('vllm.models.deepseek_v41.amd.rocm', torch=torch,
            combine_topk_swa_indices=core_combine, dequantize_and_gather_k_cache=gather_cpu,
            current_platform=SimpleNamespace(is_fp8_fnuz=lambda: False),
            _validate_sparse_dims=lambda *args: None,
            _can_use_aiter_sparse_prefill_opus=lambda *args: False,
            _rocm_sparse_attn_prefill_triton=stock_attention,
            current_workspace_manager=lambda: SimpleNamespace(
                get_simultaneous=lambda *shapes: [torch.empty(shape, dtype=dtype) for shape, dtype in shapes]))
fallback = ARCHIVE['vllm']['files']['vllm/v1/attention/ops/rocm_aiter_mla_sparse.py']
assert fallback['record_matches']
core_fallback = load_function(rocm, fallback['fallback_source'], fallback['path'], 'rocm_sparse_attn_prefill')
flash_receipt = ARCHIVE['flash-mla']['files']['flash_mla/flash_mla_interface.py']
flash_source = flash_receipt['source']
assert flash_receipt['record_matches'] and sha256(flash_source.encode()) == flash_receipt['sha256']
false = lambda *args: False
stub('flash_mla.cuda', sparse_prefill_fwd=native_extension)
stub('flash_mla.msa_interface', _MSA_BLOCK_SIZE=128, msa128_kv_to_kernel_layout=None)
flash = stub('flash_mla.flash_mla_interface', __file__=flash_receipt['path'])
with jit.seeded_lines(flash.__file__, flash_source):
    exec(compile(flash_source, flash.__file__, 'exec'), vars(flash))
flash._is_gfx_tensor = lambda tensor, arch: arch == case.arch


class SWAMetadata:
    def __init__(self, *, replay=False, decodes=0):
        self.num_decodes = self.num_decode_tokens = decodes
        self.num_prefill_tokens = 9
        self.prefill_seq_lens = torch.tensor([624, 629, 643, 850, 859, 1024], dtype=torch.int32)
        self.prefill_seq_lens_cpu = self.prefill_seq_lens
        gathered = [0, 5, 0, 2, 0, 1] if replay else [0, 131, 0, 130, 0, 129]
        self.prefill_gather_lens = torch.tensor(gathered, dtype=torch.int32)
        offsets = [17, 17, 21, 21, 24, 24, 26]
        if decodes:
            offsets = [16, *offsets]
        self.query_start_loc = torch.tensor(offsets, dtype=torch.int32)
        self.query_start_loc_cpu = self.query_start_loc
        self.block_table = torch.zeros((len(offsets) - 1, 32), dtype=torch.int32)
        self.block_size = 32

    def get_prefill_chunk_plan(self, *, compress_ratio, has_compressed, **_kwargs):
        regions = [860 // compress_ratio, 1024 // compress_ratio] if has_compressed else [0, 0]
        return [(start, end, region, region + 131)
                for (start, end), region in zip(((0, 5), (5, 6)), regions)]


class CoreAttention:
    _forward_prefill = core_function(rocm, AMD, '_forward_prefill', 'DeepseekV41ROCMAiterMLAAttention')
    _compressed_kv_cache = None
    _use_aiter_sparse_mla = False
    use_pcp = True
    PREFILL_CHUNK_SIZE = 5
    max_model_len = 1024
    max_num_batched_tokens = 128
    window_size = 128
    scale = 0.1
    head_dim, nope_head_dim, rope_head_dim = 512, 448, 64
    attn_sink = torch.zeros(64)

    def _prefill_workspace_shapes(self, M, _tokens, q):
        return [((self.PREFILL_CHUNK_SIZE, M, q.shape[-1]), torch.bfloat16)]


rocm.DeepseekV41ROCMAiterMLAAttention = CoreAttention
rocm.DeepseekV41ROCMAiterSparseSWAMetadata = SWAMetadata
stub('vllm.models.deepseek_v41.attention', DeepseekV4Attention=CoreAttention)
stub('hcu_adapter.kernels.pcp_fork', build_classes=lambda: {'attention': CoreAttention, 'indexer': object})
stub('hcu_adapter.infra.hcu_env')
stub('hcu_adapter.infra.registry', register=lambda **kwargs: None, MECH_REBIND='rebind')
stub('hcu_adapter.infra.kill_switch', op_disabled=false)
stub('hcu_adapter.infra.runtime_lifecycle', ProcessLocalLifecycle=lambda **kwargs: SimpleNamespace(
    run_once=lambda name, init: init(), require_runtime_healthy=lambda: None))
stub('hcu_adapter.bridges.vllm', detect_hcu=lambda: SimpleNamespace(detected=True, architecture='gfx938'),
     _installed_vllm_version=lambda: ARCHIVE['vllm']['version'])
edit = SPEC['modules'][PROVIDER]
base_file = Path(edit['base'])
base = base_file.read_text()
relative = PROVIDER.replace('.', '/') + '.py'
assert sha256(base.encode()) == edit['base_sha256']
assert base == git(ADAPTER, 'show', f'{ADAPTER_HEAD}:{relative}')
provider = stub(PROVIDER, __file__=str(base_file))
exec(compile(base, provider.__file__, 'exec'), vars(provider))
bridge = adapter_module('hcu_adapter.bridges.vllm_flashmla')
bridge.selected_mode = lambda: 'native'


try_prefill = provider.try_prefill
try_prefill_base_code = try_prefill.__code__
assert bridge.install()
assert bridge._publication.original is core_fallback

repo = HERE.parents[4] / 'vllm-hcu'
assert git(repo, 'rev-parse', 'HEAD').strip() == BASE
assert git(ADAPTER, 'rev-parse', 'HEAD').strip() == ADAPTER_HEAD
assert git(CORE, 'rev-parse', 'HEAD').strip() == SPEC['core_source_reference']
for name in (WORKSPACE, LAYER_SPLIT):
    relative = PREFIX / (name.replace('.', '/') + '.py')
    plugin_source = git(repo, 'show', f'{BASE}:{relative}')
    assert sha256(plugin_source.encode()) == SPEC['plugin_reader_sha256'][str(relative)]
    mod = stub(name, __file__=str(repo / relative))
    exec(compile(plugin_source, mod.__file__, 'exec'), vars(mod))
workspace = sys.modules[WORKSPACE]
layer_split = sys.modules[LAYER_SPLIT]
candidate = Path(edit['candidate']).read_text()
assert sha256(candidate.encode()) == edit['candidate_sha256']
targets = swap.changed_targets(base, candidate)
assert targets == [['try_prefill', try_prefill_base_code.co_firstlineno]], targets
y_plan = {'modules': {PROVIDER: {'on': ['worker'], 'base_hash': text_hash(base),
                                 'source': candidate, 'targets': targets}}}
assert y_plan['modules'][PROVIDER] == {**edit['rsi'], 'on': edit['on'], 'source': candidate}


def interpreted_run(kernel, *, is_mask):
    # Triton's interpreter injects its helpers into the function globals.
    # Keep those mock-only bindings out of the live RSI module namespace.
    fn = kernel.fn
    isolated = FunctionType(fn.__code__, fn.__globals__.copy(), fn.__name__,
                            fn.__defaults__, fn.__closure__)
    isolated.__annotations__ = fn.__annotations__
    isolated.__kwdefaults__ = fn.__kwdefaults__
    interpreter = InterpretedFunction(isolated)
    if is_mask:
        with jit.seeded_lines(kernel.fn.__code__.co_filename, candidate):
            interpreter.rewrite()

    def launch(*args, grid, warmup, **kwargs):
        assert not warmup
        for hook in kernel.pre_run_hooks:
            hook(*args, **kwargs)
        if is_mask:
            args[2].fill_(1234567)
            mask_launches.append((args[3], args[4]))
        else:
            core_launches.append(args[0].shape[0])
        interpreter[grid](*args, **kwargs)

    return launch


def reset_observations():
    for log in (core_launches, mask_launches, vendor_inputs, fallback_inputs):
        log.clear()


def check_device(capture=False, other_device=False, arch='gfx938'):
    stack = ExitStack()
    case.arch = arch
    stack.enter_context(patch.object(torch.cuda, 'get_device_properties',
                                    return_value=SimpleNamespace(gcnArchName=f'{arch}:xnack-')))
    stack.enter_context(patch.object(torch.cuda, 'current_device', return_value=1 if other_device else None))
    stack.enter_context(patch.object(torch.cuda, 'is_current_stream_capturing', return_value=capture))
    return stack


def run_reader(prepared, ratio, *, replay=False, decline=False, decodes=0):
    reset_observations()
    case.pages = SimpleNamespace(complete_prompts=True, has_cached_prefix=prepared)
    case.context = SimpleNamespace(attn_metadata={})
    swa = SWAMetadata(replay=replay, decodes=decodes)
    topk = (torch.arange(12 * 512, dtype=torch.int32).reshape(12, 512) * 7 % 523)
    topk[:, 0], topk[:, 1], topk[:, 2] = -1, 98765, 1
    q = torch.zeros((9, 64, 512), dtype=torch.bfloat16)
    meta = SimpleNamespace(block_table=swa.block_table, block_size=32) if ratio else None
    compressed = torch.tensor(7) if ratio else None
    calls, outputs = [], []
    with check_device(), patch.object(provider, '_supported_device', return_value=not decline):
        for layer_id in (2, 3, 8):
            if layer_id == 8:
                topk.numpy()[:, 2] = 31  # Simulate the next raw publication without a version bump.
            attention = layer_split.HcuV41PcpAttention()
            attention.layer_id = layer_id
            attention.prefix = f'layer.{layer_id}'
            attention._index_source_prefix = 'layer.8' if layer_id == 8 else 'layer.2'
            attention.is_index_source = layer_id in (2, 8)
            attention.is_kv_source = attention.is_index_source
            attention.topk_indices_buffer = topk
            attention.compressed_cache_prefix = 'shared'
            attention.compress_ratio = ratio
            output = torch.empty_like(q)
            start = len(core_launches)
            attention._forward_prefill(q, None, compressed, 17, output, meta, swa)
            outputs.append(output)
            calls.append(core_launches[start:])
            batch = getattr(case.pages, 'prefill_selectors', None)
            if batch is not None:
                for indices, lengths in batch.chunks.values():
                    assert not bool((indices == 99).all()), 'vendor wrote into R storage'
                    assert bool((indices[torch.arange(640) >= lengths[:, None]] == -1).all())
    payload = [*outputs, *fallback_inputs, *(t for call in vendor_inputs for t in call if t is not None)]
    return calls, list(mask_launches), len(vendor_inputs), payload


def run_direct(width=640, rows=7, *, rank3=False, offsets=False, stride=None,
               omit_lengths=False, omit_sink=False, heads=64, capture=False,
               other_device=False, arch='gfx938', unknown_provider=False, ragged=False,
               rejected=False, kernel_error=False):
    reset_observations()
    q = torch.zeros((rows, heads, 512), dtype=torch.bfloat16)
    kv = torch.arange(40, dtype=torch.bfloat16)[:, None, None].repeat(1, 1, 512)
    kv[-1] = torch.nan
    lengths = torch.tensor([-8, 0, 1, 127, width - 1, width, width + 3], dtype=torch.int32)[:rows]
    indices = torch.arange(rows * width, dtype=torch.int32).reshape(rows, width) % 37
    indices[:, 1:3] = -1  # Keep interior negative and out-of-bounds entries in the prefix.
    indices[:, 3:4] = kv.shape[0] + 3
    if not omit_lengths:
        indices[torch.arange(width) >= lengths[:, None]] = kv.shape[0] - 1
    if stride == 'indices':
        storage = torch.empty((rows, width + 3), dtype=torch.int32)
        storage[:, :width].copy_(indices)
        indices = storage[:, :width]
    elif stride == 'lengths':
        storage = torch.empty(rows * 2, dtype=torch.int32)
        storage[::2].copy_(lengths)
        lengths = storage[::2]
    elif offsets:
        indices = torch.cat((torch.zeros(1, dtype=torch.int32), indices.flatten()))[1:].reshape_as(indices)
        lengths = torch.cat((torch.zeros(1, dtype=torch.int32), lengths))[1:]
    if rank3:
        indices = indices.unsqueeze(1)
    before = (indices.clone(), lengths.clone())
    output = torch.full_like(q, 9.)
    sink = None if omit_sink else torch.arange((heads + 4) * 2, dtype=torch.float32)[::2]
    native = (lambda *args: flash.flash_mla_sparse_fwd(*args)) if unknown_provider else flash.flash_mla_sparse_fwd
    with check_device(capture, other_device, arch), patch.object(provider, '_supported_device', return_value=True):
        if kernel_error:
            native = lambda *args: (_ for _ in ()).throw(RuntimeError('native launch failed'))
        try:
            admitted = try_prefill(q, kv, indices, None if omit_lengths else lengths, .1,
                                   576 if rejected else 512, 448, 64, sink, output,
                                   ragged_indices=indices.flatten() if ragged else None, provider=native)
        except RuntimeError as error:
            assert kernel_error and str(error) == 'native launch failed'
            admitted = False
    assert admitted == (not (ragged or rejected or kernel_error))
    equal(before, (indices, lengths))
    if admitted:
        assert bool(output.isfinite().all())
    else:
        assert bool((output == 9.).all())
    return list(mask_launches), [output, *(t for call in vendor_inputs for t in call if t is not None)]


readers = {
    'stock_c1': (False, 1, {}),
    'prepared_c2_bounded_replay': (True, 2, {'replay': True}),
    'swa_only': (False, 0, {}),
    'adapter_decline_to_exact_core_fallback': (True, 2, {'replay': True, 'decline': True}),
    'mixed_decode_metadata': (False, 1, {'decodes': 1}),
}
direct = {
    'target_640_partial_tile': ({}, True),
    'target_128_rank3_no_sink': ({'width': 128, 'rank3': True, 'omit_sink': True}, True),
    'target_640_unaligned_contiguous': ({'offsets': True}, True),
    'target_640_single_row': ({'rows': 1}, True),
    'gfx936': ({'arch': 'gfx936'}, False),
    'capture': ({'capture': True}, False),
    'different_current_device': ({'other_device': True}, False),
    'other_provider_same_abi': ({'unknown_provider': True}, False),
    'other_supported_heads': ({'heads': 16}, False),
    'other_supported_width': ({'width': 256}, False),
    'strided_indices': ({'stride': 'indices'}, False),
    'strided_lengths': ({'stride': 'lengths'}, False),
    'no_lengths': ({'omit_lengths': True}, False),
    'ragged': ({'ragged': True}, False),
    'unsupported_dimensions': ({'rejected': True}, False),
    'vendor_error_propagates': ({'kernel_error': True}, False),
}

participant = LocalParticipant('worker')
receipts = {}
assert try_prefill is provider.try_prefill
r_combine = workspace._combine_selectors
r_code = r_combine.__code__
prepared = workspace._native_reader()
r_readers = [workspace._selector_reader(reader) for reader in (CoreAttention._forward_prefill, prepared)]
assert all(reader.__globals__['combine_topk_swa_indices'] is r_combine for reader in r_readers)
assert r_readers[0].__globals__['rocm_sparse_attn_prefill'] is bridge._publication.replacement
assert prepared.__globals__['rocm_sparse_attn_prefill'] is workspace._attention
r_modules = [WORKSPACE, LAYER_SPLIT]
comparison = {'readers': {}, 'direct': {}}

with ExitStack() as stack:
    stack.enter_context(patch.object(core_kernel, 'run', side_effect=interpreted_run(core_kernel, is_mask=False)))
    stack.enter_context(patch.object(workspace, '_selector_device', return_value=True))
    stack.enter_context(patch.object(torch.cuda, 'current_stream', return_value=object()))
    before_readers = {name: run_reader(prepared, ratio, **opts)
                      for name, (prepared, ratio, opts) in readers.items()}
    before_direct = {name: run_direct(**opts) for name, (opts, _) in direct.items()}
    r_fingerprint = accepted(participant.fingerprint(r_modules))['code']
    provider_fingerprint = accepted(participant.fingerprint([PROVIDER]))['code']
    for step, payload in (('prepare', {'id': Y_TXN, **y_plan}), ('validate', Y_TXN), ('commit', Y_TXN)):
        receipts[step] = accepted(getattr(participant, step)(payload))
    assert provider.try_prefill is try_prefill and try_prefill.__code__ is not try_prefill_base_code
    assert bridge._publication.replacement is rocm.rocm_sparse_attn_prefill
    added = getattr(provider, KERNEL)
    assert added.pre_run_hooks and '__rsi' not in added.src
    fused_total = 0
    with patch.object(added, 'run', side_effect=interpreted_run(added, is_mask=True)):
        for name, (is_prepared, ratio, opts) in readers.items():
            core_a, mask_a, vendor_a, expected = before_readers[name]
            core_b, mask_b, vendor_b, actual = run_reader(is_prepared, ratio, **opts)
            equal(expected, actual)
            assert core_a == core_b and vendor_a == vendor_b and not mask_a
            assert len(mask_b) == vendor_a, name
            if name in ('stock_c1', 'prepared_c2_bounded_replay', 'adapter_decline_to_exact_core_fallback'):
                assert core_a[0] and not core_a[1] and core_a[2]  # R miss, hit, new publication.
            fused_total += len(mask_b)
            comparison['readers'][name] = {'core_launch_rows_per_layer': core_b,
                                          'vendor_calls': vendor_b, 'fused_shapes': mask_b,
                                          'equal_tensors': len(actual)}
        for name, (opts, fused) in direct.items():
            mask_a, expected = before_direct[name]
            mask_b, actual = run_direct(**opts)
            assert list(map(tuple, mask_b)) == ([(opts.get('rows', 7), opts.get('width', 640))] if fused else []), name
            assert not mask_a
            equal(expected, actual)
            fused_total += len(mask_b)
            comparison['direct'][name] = {'fused_shapes': mask_b, 'equal_tensors': len(actual)}
    assert workspace._combine_selectors is r_combine and r_combine.__code__ is r_code
    assert r_readers == [workspace._selector_reader(reader) for reader in (CoreAttention._forward_prefill, prepared)]
    active_r_fingerprint = accepted(participant.fingerprint(r_modules))['code']
    assert active_r_fingerprint == r_fingerprint, {
        key: [r_fingerprint.get(key), active_r_fingerprint.get(key)]
        for key in r_fingerprint.keys() | active_r_fingerprint.keys()
        if r_fingerprint.get(key) != active_r_fingerprint.get(key)
    }
    proof = accepted(participant.witness_check(Y_TXN))
    hits = {k: v for k, v in proof['counts'].items() if f':{KERNEL}:' in k and '@launch' not in k}
    assert list(hits.values()) == [fused_total], proof
    receipts['witness_check'] = proof
    receipts['undo'] = accepted(participant.undo(Y_TXN))
    assert provider.try_prefill is try_prefill and try_prefill.__code__ is try_prefill_base_code
    assert not hasattr(provider, KERNEL) and not added.pre_run_hooks
    assert accepted(participant.fingerprint([PROVIDER]))['code'] == provider_fingerprint
    assert accepted(participant.fingerprint(r_modules))['code'] == r_fingerprint
    assert accepted(participant.status(Y_TXN))['state'] == 'undone'
    receipts['at_base'] = accepted(participant.at_base())
    for name, (is_prepared, ratio, opts) in readers.items():
        core_a, mask_a, vendor_a, expected = before_readers[name]
        core_b, mask_b, vendor_b, actual = run_reader(is_prepared, ratio, **opts)
        assert (core_a, mask_a, vendor_a) == (core_b, mask_b, vendor_b)
        equal(expected, actual)

print(json.dumps({'outcome': 'pass', 'bases': SPEC['bases'], 'plugin_reader_sha256': SPEC['plugin_reader_sha256'],
                  'base_sha256': edit['base_sha256'], 'candidate_sha256': edit['candidate_sha256'],
                  'provider_source_sha256': flash_receipt['sha256'], 'torch': torch.__version__,
                  'triton': triton.__version__, 'target': targets, 'base_hash': text_hash(base),
                  'try_prefill_base_code_fingerprint': content_hash(try_prefill.__code__),
                  'cases': comparison, 'fused_launch_witnesses': hits,
                  'plugin_readers_preserved_and_adapter_undo_verified': True, 'receipts': receipts}, indent=2))
