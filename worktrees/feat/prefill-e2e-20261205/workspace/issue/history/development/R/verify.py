"""Exercise the retained Core reader and LayerSplit RSI transaction on CPU."""
import ast
from contextlib import ExitStack
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch
from kernel.coordinator import LocalParticipant
from kernel.locate import text_hash

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[7]
CORE = PROJECT / 'vllm/vllm/models/deepseek_v41'
PREFIX = Path('adapter_extension/src/hcu_vllm_das')
WORKSPACE = 'hcu_vllm_das.dsv41.prefill_workspace'
LAYER_SPLIT = 'hcu_vllm_das.v41_pcp_layer_split'
MODULES = {
    WORKSPACE: (PREFIX / 'dsv41/prefill_workspace.py', [('try_prepared_prefill', 104)]),
    LAYER_SPLIT: (PREFIX / 'v41_pcp_layer_split.py', [('LayerSplitAttentionMixin._forward_prefill', 50)]),
}


def stub(name, **attrs):
    module = ModuleType(name)
    vars(module).update(attrs)
    sys.modules[name] = module
    parent, _, child = name.rpartition('.')
    if parent in sys.modules:
        setattr(sys.modules[parent], child, module)
    return module


def load_core_function(module, file, function, cls=None):
    tree = ast.parse(file.read_text())
    if cls is not None:
        tree = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == cls)
    target = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == function)
    future = ast.parse('from __future__ import annotations').body[0]
    exec(compile(ast.Module(body=[future, target], type_ignores=[]), str(file), 'exec'), vars(module))
    return getattr(module, function)


for name in ('vllm', 'vllm.models', 'vllm.models.deepseek_v41', 'vllm.models.deepseek_v41.amd',
             'vllm.models.deepseek_v41.common', 'vllm.models.deepseek_v41.common.ops', 'hcu_adapter',
             'hcu_adapter.bridges', 'hcu_adapter.kernels', 'hcu_vllm_das', 'hcu_vllm_das.dsv41'):
    stub(name, __path__=[])

context = SimpleNamespace(attn_metadata={})
pages = None
reads = []
selectors = []
combines = []
combine_slices = []


def combine_cpu(indices, lengths, topk, starts, seq, gather, M, N, *, TOP_K, COMPRESS_RATIO, WINDOW_SIZE):
    combines.append((starts.tolist(), TOP_K))
    combine_slices.append({'query_offset': starts.storage_offset(), 'query': starts.tolist(),
                           'seq_offset': seq.storage_offset(), 'seq_lens': seq.tolist(),
                           'gather_offset': gather.storage_offset(), 'gather_lens': gather.tolist(),
                           'topk_offset': topk.storage_offset(), 'topk_shape': list(topk.shape),
                           'ratio': COMPRESS_RATIO, 'M': M, 'N': N})
    starts = (starts - starts[0]).tolist()
    for req, (lo, hi) in enumerate(zip(starts, starts[1:])):
        for row in range(lo, hi):
            pos = int(seq[req]) - (hi - row)
            count = max(min((pos + 1) // COMPRESS_RATIO, TOP_K), 0) if TOP_K else 0
            src = topk[row, :count]
            indices[row, :count] = torch.where((src >= 0) & (src < N), src + req * M, -1)
            gather_start = int(seq[req] - gather[req])
            start = max(pos - WINDOW_SIZE + 1, 0, gather_start)
            width = max(pos - start + 1, 0)
            indices[row, count:count + width] = torch.arange(width) + req * M + N + start - gather_start
            lengths[row] = count + width


def gather_cpu(out, k_cache, seq_lens, gather_lens, block_table, block_size, offset, use_fnuz=False, max_gather_len=None):
    reads.append((k_cache, offset, seq_lens.tolist()))
    if gather_lens is None:
        out[:, :offset + 64, :].fill_(k_cache)
    else:
        for req, length in enumerate(gather_lens):
            out[req, offset:offset + int(length)].fill_(k_cache)


def flashmla_cpu(**kwargs):
    indices, lengths = kwargs['indices'], kwargs['topk_length']
    selectors.append((indices.clone(), lengths.clone()))
    # The admitted bridge gives the provider a private dense copy. Simulate a
    # provider that sorts that copy in place while reading lengths as input.
    dense = torch.where(torch.arange(indices.shape[1]) < lengths[:, None], indices, -1)
    dense.copy_(dense.sort(dim=-1).values)
    safe = dense.clamp_min(0).to(torch.long)
    kv = kwargs['kv'][:, 0, 0]
    result = torch.where(dense >= 0, kv[safe], 0).sum(dim=1)
    kwargs['output'].copy_(result[:, None, None].expand_as(kwargs['output']))


class SWAMetadata:
    def __init__(self, chunks=(2,), decodes=0):
        self.num_decodes = decodes
        self.num_decode_tokens = decodes
        self.num_prefill_tokens = 5
        self.prefill_seq_lens = torch.tensor([8, 13], dtype=torch.int32)
        self.prefill_seq_lens_cpu = self.prefill_seq_lens
        self.prefill_gather_lens = torch.tensor([6, 7], dtype=torch.int32)
        self.query_start_loc = torch.tensor([0, 2, 5], dtype=torch.int32)
        if decodes:
            self.query_start_loc = torch.cat((torch.tensor([0], dtype=torch.int32), self.query_start_loc + 1))
        self.query_start_loc_cpu = self.query_start_loc
        self.block_table = torch.ones((2 + decodes, 4), dtype=torch.int32)
        self.block_size = 32
        self.chunks = chunks

    def get_prefill_chunk_plan(self, *, has_compressed, **_kwargs):
        base = 64 if has_compressed else 0
        bounds = (0, *self.chunks)
        return [(start, end, base, base + 16) for start, end in zip(bounds, bounds[1:])]


ops = stub('vllm.models.deepseek_v41.common.ops.cache_utils', torch=torch,
           _COMBINE_TOPK_SWA_INDICES_KERNEL=combine_cpu, _SPARSE_PREFILL_TOPK_ALIGNMENT=128)
combine = load_core_function(ops, CORE / 'common/ops/cache_utils.py', 'combine_topk_swa_indices')
rocm = stub('vllm.models.deepseek_v41.amd.rocm', torch=torch,
            combine_topk_swa_indices=combine, rocm_sparse_attn_prefill=flashmla_cpu,
            dequantize_and_gather_k_cache=gather_cpu, current_platform=SimpleNamespace(is_fp8_fnuz=lambda: False),
            DeepseekV41ROCMAiterSparseSWAMetadata=SWAMetadata,
            current_workspace_manager=lambda: SimpleNamespace(
                get_simultaneous=lambda *shapes: [torch.empty(shape, dtype=dtype) for shape, dtype in shapes]))


class CoreAttention:
    _forward_prefill = load_core_function(rocm, CORE / 'amd/rocm.py', '_forward_prefill',
                                          'DeepseekV41ROCMAiterMLAAttention')
    _forward_prefill_aiter = _forward_prefill
    _compressed_kv_cache = None
    _use_aiter_sparse_mla = False
    _static_forward_context = {}
    use_pcp = True
    is_kv_source = False
    compress_ratio = 2
    PREFILL_CHUNK_SIZE = 4
    max_model_len = 128
    window_size = 4
    max_num_batched_tokens = 16
    scale = 0.1
    head_dim, nope_head_dim, rope_head_dim = 512, 448, 64
    attn_sink = None

    def _prefill_workspace_shapes(self, M, _num_tokens, q):
        return [((self.PREFILL_CHUNK_SIZE, M, q.shape[-1]), torch.bfloat16)]


rocm.DeepseekV41ROCMAiterMLAAttention = CoreAttention
stub('vllm.models.deepseek_v41.attention', DeepseekV4Attention=CoreAttention)
stub('vllm.forward_context', get_forward_context=lambda: context, override_forward_context=None)
bridge = stub('hcu_adapter.bridges.vllm_flashmla', _publication=SimpleNamespace(replacement=flashmla_cpu))
stub('hcu_adapter.kernels.pcp_fork', build_classes=lambda: {'attention': CoreAttention, 'indexer': object})
stub('hcu_vllm_das.dsa_prefill_pages', active_prefill_pages=lambda: pages)
stub('hcu_vllm_das.dsa_cache_layer_split', **dict.fromkeys((
    '_prefix_owner_rank', 'broadcast_kv_source_cache', 'layer_split_state',
    'record_layer_split_state', 'swa_cache_owner_rank', 'owner_swa_write_metadata', '_is_owner')))

plan = {'modules': {}}
for name, (path, targets) in MODULES.items():
    base = subprocess.check_output(['git', '-C', str(HERE / 'vllm-hcu'), 'show', f'HEAD:{path}'], text=True)
    file = HERE / (name.rsplit('.', 1)[-1] + '.base.py')
    file.write_text(base)
    mod = stub(name, __file__=str(file))
    exec(compile(base, str(file), 'exec'), vars(mod))
    plan['modules'][name] = {'source': (HERE / 'vllm-hcu' / path).read_text(),
                             'base_hash': text_hash(base), 'targets': targets}
workspace = sys.modules[WORKSPACE]
layer_split = sys.modules[LAYER_SPLIT]
part = LocalParticipant('workers/rank0')


def checked(reply):
    assert reply['ok'], reply
    return reply


def layer(index, topk, source=2, **attrs):
    attn = layer_split.HcuV41PcpAttention()
    attn.layer_id = index
    attn.prefix = f'layer.{index}'
    attn._index_source_prefix = f'layer.{source}'
    attn.is_index_source = index == source
    attn.topk_indices_buffer = topk
    attn.compressed_cache_prefix = 'shared_compressed'
    vars(attn).update(attrs)
    return attn


def run_case(cached, activate=True):
    global pages, context
    context = SimpleNamespace(attn_metadata={})
    pages = SimpleNamespace(complete_prompts=True, has_cached_prefix=cached) if activate else None
    combines.clear()
    combine_slices.clear()
    reads.clear()
    selectors.clear()
    q = torch.zeros((5, 64, 512), dtype=torch.bfloat16)
    topk = torch.arange(24, dtype=torch.int32).reshape(6, 4) - 2
    swa = SWAMetadata(chunks=(1, 2))
    meta = SimpleNamespace(block_table=torch.ones((3, 4), dtype=torch.int32), block_size=32)
    kv = torch.tensor(7)
    outputs = []
    checkpoints = {}

    def forward(attn, swa, *, meta=meta, compressed=kv, label=None):
        output = torch.empty_like(q)
        first = len(combines)
        attn._forward_prefill(q, None, compressed, 3 + attn.layer_id, output, meta, swa)
        outputs.append(output.clone())
        if label:
            checkpoints[label] = combine_slices[first:]

    forward(layer(2, topk), swa, label='source')
    forward(layer(3, topk), swa, label='consumer')
    forward(layer(4, topk, compress_ratio=1), swa)
    forward(layer(5, topk), swa)
    forward(layer(6, topk), swa)
    version = topk._version
    topk.numpy()[:] += 9
    assert topk._version == version
    forward(layer(8, topk, source=8), swa, label='source_after_raw_write')
    forward(layer(9, topk, source=8), swa, label='consumer_after_raw_write')
    context = SimpleNamespace(attn_metadata={})
    replay = SWAMetadata(chunks=(1, 2))
    replay.query_start_loc[1] = 1
    replay.prefill_gather_lens[0] = 7
    forward(layer(10, topk, source=8), replay, label='replay_context_and_slices')
    forward(layer(11, topk, source=8), swa, label='after_replay')
    forward(layer(12, topk, source=8, compress_ratio=0), swa, meta=None, compressed=None)
    forward(layer(13, topk, source=8), SWAMetadata(decodes=1))
    return {'outputs': outputs, 'selectors': [t for pair in selectors for t in pair],
            'combines': len(combines), 'gathers': len(reads), 'checkpoints': checkpoints}


def verify_equal(base, candidate):
    for name in ('outputs', 'selectors'):
        assert len(base[name]) == len(candidate[name])
        for expected, actual in zip(base[name], candidate[name]):
            torch.testing.assert_close(expected, actual, rtol=0, atol=0)
    assert base['gathers'] == candidate['gathers']


def run():
    torch.set_num_threads(1)
    before = checked(part.fingerprint(list(MODULES)))['code']
    # Prime the real prepared reader cache before staging to match a warm service.
    stock, prepared, no_pages = run_case(False), run_case(True), run_case(False, False)
    assert workspace._native_reader.cache_info().currsize == 1
    live_reader = layer_split.LayerSplitAttentionMixin._forward_prefill
    stage = checked(part.prepare({'id': 'R', **plan}))
    checked(part.validate('R'))
    checked(part.commit('R'))
    assert layer_split.LayerSplitAttentionMixin._forward_prefill is live_reader
    report = {}
    with ExitStack() as mocks:
        mocks.enter_context(patch.object(torch.version, 'hip', 'offline-test'))
        props = mocks.enter_context(patch.object(torch.cuda, 'get_device_properties', return_value=SimpleNamespace(gcnArchName='gfx938:sramecc+')))
        mocks.enter_context(patch.object(torch.cuda, 'current_stream', return_value='stream-0'))
        capture = mocks.enter_context(patch.object(torch.cuda, 'is_current_stream_capturing', return_value=False))
        arch = workspace._selector_device
        assert arch(torch.device('cuda:0')) and not arch(torch.device('cpu'))
        props.return_value.gcnArchName = 'gfx942'
        assert not arch(torch.device('cuda:1'))
        assert props.call_count == 2
        mocks.enter_context(patch.object(workspace, '_selector_device', return_value=True))
        for name, orig, cached in [('stock', stock, False), ('prepared', prepared, True)]:
            candidate = run_case(cached)
            verify_equal(orig, candidate)
            assert candidate['combines'] == orig['combines'] - 8
            checkpoints = candidate['checkpoints']
            assert not checkpoints['consumer'] and not checkpoints['consumer_after_raw_write']
            for key in ('source', 'source_after_raw_write', 'replay_context_and_slices', 'after_replay'):
                assert len(checkpoints[key]) == 2 and checkpoints[key] == orig['checkpoints'][key]
            assert not torch.equal(orig['selectors'][0], orig['selectors'][20])
            report[name] = {'base_combines': orig['combines'], 'candidate_combines': candidate['combines'],
                            'gathers': candidate['gathers'], 'bit_exact': True,
                            'source_write_kept_version': True, 'selector_slices': checkpoints}
        with patch.object(workspace._SelectorBatch, 'budget', 0):
            over = run_case(False)
            verify_equal(stock, over)
            assert over['combines'] == stock['combines']
        with patch.object(bridge, '_publication', None):
            fallback = run_case(False)
            verify_equal(stock, fallback)
            assert fallback['combines'] == stock['combines']
        capture.return_value = True
        assert run_case(False)['combines'] == stock['combines']
        capture.return_value = False
        assert run_case(False, False)['combines'] == no_pages['combines']
        witness = checked(part.witness_check('R'))['counts']
        assert sum(value for name, value in witness.items() if name.startswith(WORKSPACE + ':_reused_prefill_selectors:')) == 16, witness
    checked(part.undo('R'))
    assert checked(part.fingerprint(list(MODULES)))['code'] == before
    restored = run_case(False)
    verify_equal(stock, restored)
    assert restored['combines'] == stock['combines']
    (HERE / 'rsi-plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    report.update({'torch': torch.__version__, 'core_rocm_sha256': hashlib.sha256((CORE / 'amd/rocm.py').read_bytes()).hexdigest(),
                   'witness': witness, 'stage': stage, 'undo_fingerprint_restored': True,
                   'fallback': ['budget', 'foreign provider', 'capture', 'no page scope', 'split metadata', 'mixed decode', 'SWA-only']})
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    run()
