"""Rehearse V over live R and compare the exact selector tensors with Triton on CPU."""
import ast
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch
import triton
import triton.language as tl
from triton.runtime.interpreter import InterpretedFunction
from kernel import jit, swap
from kernel.coordinator import LocalParticipant
from kernel.locate import text_hash

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[7]
CORE = ROOT / 'vllm'
ADAPTER = HERE.parents[4] / 'adapter-das'
STARTUP = 'ae9f97e0e40bfeb7abc396e7251279845790b976'
BASE = '91863429787136bf305dadc451d88b1fd040be86'
ADAPTER_HEAD = '6a1648f1389a5aeb3ca8bf8886215ccccdb494ba'
R_RUN = HERE.parent.parent / 'rps-R-20261205_091850-xrtwp076'
R_TXN = 'txn-77791cc0'
WORKSPACE = 'hcu_vllm_das.dsv41.prefill_workspace'
LAYER_SPLIT = 'hcu_vllm_das.v41_pcp_layer_split'
KERNEL = '_combine_topk_swa_full_width'
PREFIX = Path('adapter_extension/src')
CACHE_UTILS = 'vllm/models/deepseek_v41/common/ops/cache_utils.py'
AMD = 'vllm/models/deepseek_v41/amd/rocm.py'
ARCHIVE = json.loads((HERE.with_name('R') / 'installed-provider.json').read_text())['packages']


def git(repo, *args):
    return subprocess.check_output(['git', '-C', str(repo), *args], text=True)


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
case = SimpleNamespace(pages=None, context=None, pcp_size=8)
stub('hcu_vllm_das.dsa_cache_layer_split',
     layer_split_state=lambda: (case.pcp_size, (2, 8, 14, 20), 0), **dict.fromkeys((
         '_prefix_owner_rank', 'broadcast_kv_source_cache', 'record_layer_split_state',
         'swa_cache_owner_rank', 'owner_swa_write_metadata', '_is_owner')))

launches, adapter_inputs, vendor_inputs, fallback_inputs = [], [], [], []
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
    assert indices.shape == (q.shape[0], 1, 640)
    assert not bool((indices[:, 0, :][torch.arange(640) >= lengths[:, None]] != -1).any())
    vendor_inputs.extend([indices.clone(), lengths.clone()])
    output = torch.empty_like(q)
    mock_attention(q, kv, indices, lengths, output)
    # An extension may reorder its private selector table.
    indices.fill_(99)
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
flash = stub('flash_mla.flash_mla_interface', torch=torch, _MSA_BLOCK_SIZE=128,
             _print_sparse_prefill_debug=lambda *args: None,
             _is_gfx936_tensor=false, _is_gfx92a_tensor=false, _is_gfx928_tensor=false,
             _should_use_resident_mls_prefill=false, _should_use_full_topk_length_for_d576_sparse_prefill=false,
             _should_sort_d576_sparse_prefill=false,
             flash_mla_cuda=SimpleNamespace(sparse_prefill_fwd=native_extension))
load_function(flash, flash_source, flash_receipt['path'], 'flash_mla_sparse_fwd')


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
provider = adapter_module('hcu_adapter.kernels.mla_sparse_prefill_dtk')
bridge = adapter_module('hcu_adapter.bridges.vllm_flashmla')
bridge.selected_mode = lambda: 'native'


def inspect_bridge_inputs(real):
    def observe(**kwargs):
        indices, lengths = kwargs['indices'], kwargs['topk_length']
        pair = [indices.clone(), lengths.clone()]
        adapter_inputs.extend(pair)
        result = real(**kwargs)
        equal(pair, (indices, lengths))
        return result
    return observe


provider.try_prefill = inspect_bridge_inputs(provider.try_prefill)
assert bridge.install()
assert bridge._publication.original is core_fallback


r = json.loads((R_RUN / 'candidate.json').read_text())
r_plan = {'id': R_TXN, 'modules': {}}
repo = HERE / 'vllm-hcu'
assert git(repo, 'rev-parse', 'HEAD').strip() == BASE
for name, meta in r['modules'].items():
    relative = PREFIX / (name.replace('.', '/') + '.py')
    base_file = R_RUN / Path(meta['base']).name
    source = (R_RUN / Path(meta['candidate']).name).read_text()
    assert base_file.read_text() == git(repo, 'show', f'{STARTUP}:{relative}')
    assert source == git(repo, 'show', f'{BASE}:{relative}')
    mod = stub(name, __file__=str(base_file))
    exec(compile(base_file.read_text(), str(base_file), 'exec'), vars(mod))
    r_plan['modules'][name] = {**meta['rsi'], 'source': source, 'on': ['worker']}
workspace = sys.modules[WORKSPACE]
layer_split = sys.modules[LAYER_SPLIT]
relative = PREFIX / (WORKSPACE.replace('.', '/') + '.py')
base = r_plan['modules'][WORKSPACE]['source']
candidate = (repo / relative).read_text()
targets = swap.changed_targets(base, candidate)
assert len(targets) == 1 and targets[0][0] == '_combine_selectors', targets
v_plan = {'modules': {WORKSPACE: {'on': ['worker'], 'base_hash': text_hash(base),
                                  'source': candidate, 'targets': targets}}}


def interpreted_run(kernel, label, source=None):
    interpreter = InterpretedFunction(kernel.fn)
    if source is not None:
        with jit.seeded_lines(kernel.fn.__code__.co_filename, source):
            interpreter.rewrite()

    def launch(*args, grid, warmup, **kwargs):
        assert not warmup
        for hook in kernel.pre_run_hooks:
            hook(*args, **kwargs)
        if label == 'V':
            args[4].fill_(1234567)
            args[5].fill_(1234567)
        else:
            assert bool((args[0] == -1).all())
        interpreter[grid](*args, **kwargs)
        launches.append(label)
    return launch


def run_case(prepared, ratio, *, replay=False, decline=False, pcp=8, decodes=0, stride=512,
             budget=16 * 1024**2, new_publication=False):
    case.pages = SimpleNamespace(complete_prompts=True, has_cached_prefix=prepared)
    case.context = SimpleNamespace(attn_metadata={})
    case.pcp_size = pcp
    workspace._SelectorBatch.budget = budget
    swa = SWAMetadata(replay=replay, decodes=decodes)
    topk = (torch.arange(12 * stride, dtype=torch.int32).reshape(12, stride) * 7 % 523)[:, :512]
    topk[:, 0] = -1
    topk[:, 1] = 98765
    topk[:, 2] = 1
    q = torch.zeros((9, 64, 512), dtype=torch.bfloat16)
    meta = SimpleNamespace(block_table=swa.block_table, block_size=32)
    compressed = torch.tensor(7)
    launches.clear()
    adapter_inputs.clear()
    vendor_inputs.clear()
    fallback_inputs.clear()
    outputs = []
    calls = []

    with patch.object(provider, '_supported_device', return_value=not decline):
        for layer_id in (2, 3, 8) if new_publication else (2, 3):
            if layer_id == 8:
                topk.numpy()[:, 2] = 31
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
            start = len(launches)
            attention._forward_prefill(q, None, compressed, 17, output, meta, swa)
            outputs.append(output)
            calls.append(launches[start:])
    case.pcp_size = 8
    workspace._SelectorBatch.budget = 16 * 1024**2
    return calls, [*adapter_inputs, *vendor_inputs, *fallback_inputs, *outputs]


def direct_case(fused, ratio, starts, seq, gather, N, M):
    rows = starts[-1] - starts[0]
    indices = (torch.arange(rows * 512, dtype=torch.int32).reshape(rows, 512) * 11 % (N + 2)) - 1
    operands = (indices, *(torch.tensor(items, dtype=torch.int32) for items in (starts, seq, gather)),
                128, ratio, 512, M, N)
    expected = core_combine(*operands)
    actual = fused(*operands)
    equal(expected, actual)
    return rows


participant = LocalParticipant('worker')
receipts = {'R': {}, 'V': {}}
for step, payload in (('prepare', r_plan), ('validate', R_TXN), ('commit', R_TXN)):
    receipts['R'][step] = accepted(getattr(participant, step)(payload))
assert workspace._combine_selectors.__code__.co_firstlineno == targets[0][1]
r_combine = workspace._combine_selectors
r_code = r_combine.__code__
r_bound_prefill = layer_split.HcuV41PcpAttention()._forward_prefill
prepared = workspace._native_reader()
r_readers = [workspace._selector_reader(reader) for reader in (CoreAttention._forward_prefill, prepared)]
assert all(reader.__globals__['combine_topk_swa_indices'] is r_combine for reader in r_readers)
assert prepared.__globals__['rocm_sparse_attn_prefill'] is workspace._attention
assert r_readers[0].__globals__['rocm_sparse_attn_prefill'] is bridge._publication.replacement
fixtures = {
    'stock': dict(prepared=False, ratio=1),
    'prepared_bounded': dict(prepared=True, ratio=2, replay=True, new_publication=True),
    'adapter_decline': dict(prepared=True, ratio=2, replay=True, decline=True),
    'pcp4': dict(prepared=False, ratio=1, pcp=4),
    'mixed_decode': dict(prepared=True, ratio=1, decodes=1),
    'strided_index': dict(prepared=False, ratio=2, stride=520),
    'r_budget_exhausted': dict(prepared=False, ratio=1, budget=0),
}
with ExitStack() as stack:
    stack.enter_context(patch.object(core_kernel, 'run', side_effect=interpreted_run(core_kernel, 'Core')))
    stack.enter_context(patch.object(workspace, '_selector_device', return_value=True))
    stack.enter_context(patch.object(torch.cuda, 'is_current_stream_capturing', return_value=False))
    stack.enter_context(patch.object(torch.cuda, 'current_stream', return_value=object()))
    before_cases = {name: run_case(**opts) for name, opts in fixtures.items()}
    fingerprint = accepted(participant.fingerprint([WORKSPACE, LAYER_SPLIT]))['code']
    for step, payload in (('prepare', {'id': 'local-V', **v_plan}),
                          ('validate', 'local-V'), ('commit', 'local-V')):
        receipts['V'][step] = accepted(getattr(participant, step)(payload))
    added = getattr(workspace, KERNEL)
    assert added.pre_run_hooks and '__rsi' not in added.src
    assert workspace._combine_selectors is r_combine and r_combine.__code__ is not r_code
    assert r_bound_prefill.__func__ is layer_split.LayerSplitAttentionMixin._forward_prefill
    assert r_readers == [workspace._selector_reader(reader) for reader in (CoreAttention._forward_prefill, prepared)]
    with patch.object(added, 'run', side_effect=interpreted_run(added, 'V', candidate)):
        comparison = {}
        fused_count = 0
        for name, opts in fixtures.items():
            original, expected = before_cases[name]
            actual, result = run_case(**opts)
            equal(expected, result)
            launch = 'Core' if name in ('pcp4', 'mixed_decode', 'strided_index') else 'V'
            assert actual == [[launch] * len(call) for call in original], (name, original, actual)
            if name in ('stock', 'prepared_bounded', 'adapter_decline'):
                assert original[0] and not original[1], (name, original)
            if name == 'prepared_bounded':
                assert original[2]
            fused_count += sum(call.count('V') for call in actual)
            comparison[name] = {'R': original, 'R+V': actual, 'exact_tensors': len(result)}
        direct = {
            'worker_stride_full_topk_internal_empty': direct_case(workspace._try_full_width_selectors,
                1, [57, 317, 317, 320], [1500, 44, 1200], [400, 0, 128], 1500, 1900),
            'bounded_gather_zero_and_negative_warmup': direct_case(workspace._try_full_width_selectors,
                2, [33, 41, 44, 50], [2, 530, 1940], [1, 0, 2], 970, 1029),
        }
    proof = accepted(participant.witness_check('local-V'))
    hits = {k: v for k, v in proof['counts'].items() if f':{KERNEL}:' in k and '@launch' not in k}
    assert list(hits.values()) == [fused_count + len(direct)], proof
    receipts['V']['witness_check'] = proof
    receipts['V']['undo'] = accepted(participant.undo('local-V'))
    assert accepted(participant.fingerprint([WORKSPACE, LAYER_SPLIT]))['code'] == fingerprint
    assert not hasattr(workspace, KERNEL) and not added.pre_run_hooks
    assert workspace._combine_selectors is r_combine and r_combine.__code__ is r_code
    assert accepted(participant.status(R_TXN))['state'] == 'committed'
    for name in ('stock', 'prepared_bounded'):
        original, expected = before_cases[name]
        actual, result = run_case(**fixtures[name])
        assert original == actual
        equal(expected, result)

(HERE / 'rsi-plan.json').write_text(json.dumps(v_plan, indent=2) + '\n')
print(json.dumps({'startup': STARTUP, 'R': BASE, 'R_txn': R_TXN, 'Adapter': ADAPTER_HEAD,
                  'torch': torch.__version__, 'triton': triton.__version__,
                  'target': targets, 'base_hash': text_hash(base), 'cases': comparison,
                  'direct_interpreter_rows': direct, 'kernel_launch_hook': hits,
                  'R_reader_identity_and_cached_bindings_preserved': True,
                  'R_fingerprint_and_behavior_restored': True, 'receipts': receipts}, indent=2))
