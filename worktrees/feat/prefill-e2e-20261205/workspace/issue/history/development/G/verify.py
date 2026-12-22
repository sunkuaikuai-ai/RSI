"""Exercise RSI and the pinned Core Python reader with CPU tensors and stub kernels."""
import ast
from collections import Counter
import importlib.util
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter_ns
from types import ModuleType, SimpleNamespace

import torch


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[7]
PLUGIN = HERE / 'vllm-hcu/adapter_extension/src/hcu_vllm_das'
CORE = '5afd48292984d91cf35057e231e4986bd792a284'
MODULE = 'hcu_vllm_das.v41_pcp_layer_split'


def module(name, **values):
    result = ModuleType(name)
    result.__dict__.update(values)
    sys.modules[name] = result
    return result


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def core_methods(filename, class_name, methods, namespace):
    path = f'vllm/{filename}'
    source = subprocess.check_output(['git', '-C', str(PROJECT / 'vllm'), 'show',
                                      f'{CORE}:{path}'], text=True)
    tree = ast.parse(source, path)
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef)
               and node.name == class_name)
    selected = [node for node in cls.body if isinstance(node, ast.FunctionDef)
                and node.name in methods]
    assert {node.name for node in selected} == set(methods)
    unit = ast.parse('from __future__ import annotations')
    unit.body.extend(selected)
    exec(compile(unit, path, 'exec'), namespace)


core_planner = {'torch': torch, 'cdiv': lambda a, b: (a + b - 1) // b}
core_methods('v1/attention/backends/mla/sparse_swa.py', 'DeepseekSparseSWAMetadata',
             ['get_prefill_chunk_plan'], core_planner)
core_plan = core_planner['get_prefill_chunk_plan']
core_calls = Counter()


class Metadata(SimpleNamespace):
    def get_prefill_chunk_plan(self, **kwargs):
        core_calls[id(self), tuple(kwargs.items())] += 1
        return core_plan(self, **kwargs)


def metadata(seq, query):
    seq = torch.tensor(seq, dtype=torch.int32)
    query = torch.tensor(query, dtype=torch.int32)
    offsets = torch.cat((torch.zeros(1, dtype=torch.int32), query.cumsum(0)))
    return Metadata(
        num_prefills=len(seq), num_prefill_tokens=int(offsets[-1]),
        num_decodes=0, num_decode_tokens=0, block_size=64,
        prefill_window_size=128, prefill_max_model_len=131072,
        prefill_max_num_batched_tokens=32768, prefill_seq_lens_cpu=seq,
        prefill_query_lens_cpu=query, prefill_seq_lens=seq,
        prefill_gather_lens=query + (seq - query).clamp(0, 127),
        query_start_loc=offsets, query_start_loc_cpu=offsets,
        block_table=torch.arange(len(seq) * 4).reshape(len(seq), 4),
    )


record = []
context = SimpleNamespace(attn_metadata={})


def workspace(*shapes):
    record.append(('workspace', shapes))
    return [torch.zeros(shape, dtype=dtype) for shape, dtype in shapes]


def gather(out, k_cache, seq_lens, gather_lens, block_table, block_size, offset,
           use_fnuz=False, max_gather_len=None):
    lengths = seq_lens if gather_lens is None else gather_lens
    record.append(('gather', tuple(out.shape), tuple(seq_lens.tolist()),
                   tuple(lengths.tolist()), tuple(map(tuple, block_table.tolist())),
                   block_size, offset, use_fnuz, max_gather_len))
    if gather_lens is None:
        out.zero_()
    for row, length in enumerate(lengths.tolist()):
        out[row, offset:offset + length] = int(k_cache[0]) + int(block_table[row, 0])


def combine(topk, starts, seq, gather_lens, window, ratio, top_k, width, n):
    record.append(('combine', tuple(topk.shape), tuple(starts.tolist()),
                   tuple(seq.tolist()), tuple(gather_lens.tolist()), window,
                   ratio, top_k, width, n))
    return (n, top_k), tuple(gather_lens.tolist())


def sparse(q, kv, indices, topk_length, output, **kwargs):
    record.append(('attention', tuple(q.shape), tuple(kv.shape), indices, topk_length))
    offset, _ = indices
    output.copy_(q + kv[offset:offset + 1])


for name in ('vllm', 'vllm.models', 'vllm.models.deepseek_v41', 'hcu_adapter',
             'hcu_adapter.kernels', 'vllm.models.deepseek_v41.amd', 'hcu_vllm_das',
             'hcu_vllm_das.dsv41'):
    module(name, __path__=[])
module('vllm.forward_context', get_forward_context=lambda: context,
       override_forward_context=None)
attention = type('DeepseekV4Attention', (), {'_compressed_kv_cache': None})
module('vllm.models.deepseek_v41.attention', DeepseekV4Attention=attention)
rocm = module('vllm.models.deepseek_v41.amd.rocm', torch=torch, _ON_GFX950=False,
              get_forward_context=lambda: context,
              QuantizedActivation=type('QuantizedActivation', (), {}),
              current_workspace_manager=lambda: SimpleNamespace(get_simultaneous=workspace),
              current_platform=SimpleNamespace(is_fp8_fnuz=lambda: False),
              dequantize_and_gather_k_cache=gather, combine_topk_swa_indices=combine,
              rocm_sparse_attn_prefill=sparse)
core_methods('models/deepseek_v41/amd/rocm.py', 'DeepseekV41ROCMAiterMLAAttention',
             ['forward_mqa', '_forward_prefill', '_prefill_workspace_shapes'], rocm.__dict__)


class Reader:
    forward_mqa = rocm.forward_mqa
    _forward_prefill = rocm._forward_prefill
    _prefill_workspace_shapes = rocm._prefill_workspace_shapes
    _use_aiter_sparse_mla = False
    max_model_len = 131072
    max_num_batched_tokens = 32768
    window_size = 128
    scale = 0.5
    head_dim = 2
    nope_head_dim = 1
    rope_head_dim = 1
    attn_sink = None
    is_kv_source = False
    compressed_cache_prefix = 'source'

    def _forward_prefill_aiter(self, **kwargs):
        assert 'get_prefill_chunk_plan' not in vars(kwargs['swa_metadata'])
        record.append(('aiter',))


rocm.DeepseekV41ROCMAiterMLAAttention = Reader
sys.modules['hcu_adapter.kernels'].pcp_fork = SimpleNamespace(
    build_classes=lambda: {'attention': Reader, 'indexer': type('Indexer', (), {})})
page_module = load('hcu_vllm_das.dsa_prefill_pages', PLUGIN / 'dsa_prefill_pages.py')
module('hcu_vllm_das.dsa_cache_layer_split', **dict.fromkeys((
    '_prefix_owner_rank', 'broadcast_kv_source_cache', 'layer_split_state',
    'record_layer_split_state', 'swa_cache_owner_rank', 'owner_swa_write_metadata',
    '_is_owner')))
load('hcu_vllm_das.dsv41.prefill_workspace', PLUGIN / 'dsv41/prefill_workspace.py')
plugin = load(MODULE, HERE / 'base.py')


def execute(cls, plans, *, prepared=False, enabled=True, aiter=False):
    context.attn_metadata = {}
    pages = page_module.PrefillPages({}, {}, complete_prompts=prepared,
                                     has_cached_prefix=prepared) if enabled else None
    compressed = torch.tensor([1])
    swa = torch.tensor([2])
    outputs = []
    record.clear()
    core_calls.clear()
    with page_module.prefill_pages_scope(pages):
        for meta, ratio, size, has_compressed in plans:
            ctx = cls()
            ctx.compress_ratio = ratio
            ctx.PREFILL_CHUNK_SIZE = size
            ctx._use_aiter_sparse_mla = aiter
            ctx.topk_indices_buffer = torch.zeros(meta.num_prefill_tokens, 16)
            q = torch.full((meta.num_prefill_tokens, 1, 2), 0.5, dtype=torch.bfloat16)
            out = torch.full_like(q, -5)
            ctx._forward_prefill(q, None, compressed if has_compressed else None, swa,
                                 out, meta if has_compressed else None, meta)
            outputs.append(out)
            assert 'get_prefill_chunk_plan' not in vars(meta)
    assert page_module.active_prefill_pages() is None
    return list(record), outputs, sum(core_calls.values())


def equal(expected, actual):
    assert expected[0] == actual[0], 'kernel calls/shape/order changed'
    assert all(torch.equal(a, b) for a, b in zip(expected[1], actual[1], strict=True))


def dummy_warmup(cls):
    attention = cls()
    attention.compress_ratio = 1
    attention.PREFILL_CHUNK_SIZE = 4
    context.attn_metadata = None
    record.clear()
    q = torch.empty((4, 1, 2), dtype=torch.bfloat16)
    out = torch.full_like(q, -5)
    attention.forward_mqa(q, None, None, out)
    assert torch.equal(out, torch.zeros_like(out))
    return list(record)


def verify():
    from kernel import journal, swap, witness

    base_code = plugin.LayerSplitAttentionMixin._forward_prefill.__code__
    full = metadata([63999, 65536, 33001, 4100], [0, 16, 11, 0])
    replay = metadata([63999, 65536, 33001, 4100], [0, 4, 3, 0])
    assert core_plan(full, compress_ratio=1, prefill_chunk_size=3, has_compressed=True) != (
        core_plan(full, compress_ratio=1, prefill_chunk_size=3, has_compressed=False))
    assert core_plan(full, compress_ratio=1, prefill_chunk_size=3, has_compressed=True) != (
        core_plan(replay, compress_ratio=1, prefill_chunk_size=3, has_compressed=True))
    options = [(full, 0, 3, False), (full, 1, 3, True), (full, 1, 3, False),
               (full, 1, 1, True), (full, 2, 3, True), (replay, 1, 3, True)]
    plans = options * 7
    baseline = execute(plugin.HcuV41PcpAttention, plans)
    prepared_baseline = execute(plugin.HcuV41PcpAttention, plans, prepared=True)
    bypass_baseline = execute(plugin.HcuV41PcpAttention, plans, enabled=False)
    aiter_baseline = execute(plugin.HcuV41PcpAttention, plans, aiter=True)
    warmup_baseline = dummy_warmup(plugin.HcuV41PcpAttention)
    evidence = witness.Witness()
    journal = journal.Journal()
    mark = journal.mark('G')
    source = (HERE / 'candidate.py').read_text()
    stage = swap.stage(MODULE, source, base_source=(HERE / 'base.py').read_text())
    assert stage['ok'] and not stage['findings'], stage
    applied = swap.apply(stage['staged'], journal, evidence)
    assert applied['ok'], applied
    key, = [name for name in evidence.counts if name.startswith(f'{MODULE}:_reuse_prefill_chunk_plan:')]
    assert evidence.counts[key] == 0
    first = execute(plugin.HcuV41PcpAttention, options)
    assert evidence.counts[key] == 0 and first[2] == len(options)
    stock = execute(plugin.HcuV41PcpAttention, plans)
    assert stock[2] == len(options) and evidence.counts[key] == len(plans) - len(options)
    equal(baseline, stock)
    prepared = execute(plugin.HcuV41PcpAttention, plans, prepared=True)
    equal(prepared_baseline, prepared)
    assert prepared[2] == len(options) and evidence.counts[key] == 2 * (len(plans) - len(options))
    prepared_attention = [entry for entry in prepared[0] if entry[0] == 'attention']
    stock_attention = [entry for entry in stock[0] if entry[0] == 'attention']
    assert prepared_attention and prepared_attention != stock_attention
    assert sum(entry[0] == 'gather' for entry in prepared[0]) < sum(
        entry[0] == 'gather' for entry in stock[0])
    bypass = execute(plugin.HcuV41PcpAttention, plans, enabled=False)
    equal(bypass_baseline, bypass)
    assert bypass[2] == len(plans)
    equal(aiter_baseline, execute(plugin.HcuV41PcpAttention, plans, aiter=True))
    assert dummy_warmup(plugin.HcuV41PcpAttention) == warmup_baseline
    assert execute(Reader, plans)[2] == len(plans)
    assert evidence.counts[key] == 2 * (len(plans) - len(options))

    # An in-place change across scopes must rebuild even for the same metadata object.
    full.prefill_seq_lens_cpu[1] -= 1024
    equal(execute(plugin.HcuV41PcpAttention, options, enabled=False),
          execute(plugin.HcuV41PcpAttention, options))
    assert evidence.counts[key] == 2 * (len(plans) - len(options))
    counts = dict(evidence.counts)
    args = dict(compress_ratio=1, prefill_chunk_size=3, has_compressed=True)
    memo = {}
    expected_plan = core_plan(full, **args)
    first_plan = plugin._prefill_chunk_plan(memo, full, **args)
    first_plan.clear()
    next_plan = plugin._prefill_chunk_plan(memo, full, **args)
    assert next_plan == expected_plan
    next_plan.clear()
    assert plugin._prefill_chunk_plan(memo, full, **args) == expected_plan
    undone = journal.undo_to(mark)
    assert undone['ok'], undone
    assert plugin.LayerSplitAttentionMixin._forward_prefill.__code__ is base_code
    assert not hasattr(plugin, '_prefill_chunk_plan') and not hasattr(plugin, 'partial')
    assert execute(plugin.HcuV41PcpAttention, options)[2] == len(options)
    return {'staged_findings': stage['findings'], 'rsibox_applied': True, 'undo_exact_code': True,
            'witness': key, 'live_local_counts': counts,
            'stock_core_calls': [baseline[2], stock[2]],
            'prepared_core_calls': [prepared_baseline[2], prepared[2]],
            'shape_dispatch_mock_output_parity': True, 'mock_output_elements_per_arm': sum(
                out.numel() for out in stock[1]), 'fresh_scope_and_bypasses': True,
            'dummy_warmup_shape_and_zero_output_parity': True,
            'fresh_lists_and_independent_core_reader': True}


def bench():
    # Keep the LayerSplit entry and prepared guard. The stub stops where the
    # Core reader consumes the plan, making per-layer Python overhead visible.
    class PlanReader(Reader):
        def _forward_prefill(self, q, positions, compressed, swa, output, attn, meta,
                             mxfp8_out=None):
            return meta.get_prefill_chunk_plan(compress_ratio=self.compress_ratio,
                                               prefill_chunk_size=4,
                                               has_compressed=attn is not None)

    stock = load('hcu_vllm_das._g_stock', HERE / 'base.py')
    candidate = load('hcu_vllm_das._g_candidate', HERE / 'candidate.py')
    metadata_cls = type('BenchMetadata', (Metadata,), {'get_prefill_chunk_plan': core_plan})
    table = []
    for name, num_reqs, seq_len, query_len in [('4K', 8, 4096, 512), ('64K', 16, 65536, 832),
                                               ('small-rank', 1, 65536, 128)]:
        meta = metadata(seq=[seq_len] * num_reqs, query=[query_len] * num_reqs)
        meta = metadata_cls(**vars(meta))
        arms = []
        for mod in (stock, candidate):
            cls = type('BenchLayer', (mod.LayerSplitAttentionMixin, PlanReader), {})
            layers = [cls() for _ in range(40)]
            for layer, ratio in zip(layers, [0, 1, 2, 1] * 10, strict=True):
                layer.compress_ratio = ratio
            arms.append(layers)

        def run(layers, repeats):
            start = perf_counter_ns()
            for _ in range(repeats):
                with page_module.prefill_pages_scope(page_module.PrefillPages({}, {})):
                    for layer in layers:
                        attn = meta if layer.compress_ratio else None
                        layer._forward_prefill(None, None, None, None, None, attn, meta)
            return (perf_counter_ns() - start) / (repeats * 1000)

        samples = [[], []]
        for arm in arms:
            run(arm, 9)
        for trial in range(7):
            for side in ((0, 1) if trial % 2 == 0 else (1, 0)):
                samples[side].append(round(run(arms[side], 50), 3))
        table.append({'case': name, 'requests_per_rank': num_reqs, 'layers': 40,
                      'step_us_median': [median(arm) for arm in samples],
                      'step_us_samples': samples})
    return table


if __name__ == '__main__':
    torch.set_num_threads(1)
    with torch.inference_mode():
        print(json.dumps({'torch': torch.__version__, 'core': CORE,
                          'checks': verify(), 'plan_only_benchmark': bench()}, indent=2))
