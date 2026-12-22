#!/usr/bin/env python3
"""Exercise exact-source functions on CPU tensors and a local RSI worker."""
import ast
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import dataclass, replace
from functools import wraps
from importlib import import_module
from inspect import unwrap
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS

import numpy as np
import torch
import torch.nn.functional as F

from freeze_candidate import CORE, DSPARK, HERE, PCP, PROJECT, RUNNER, WORKSPACE, git, sha

sys.path.insert(0, str(PROJECT / 'data/frameworks/rsibox/core/livelab'))
from rsipod.lab import RoleEndpoint
from kernel.locate import code_tree

MANIFEST = json.loads((HERE / 'candidate.json').read_text())
GPU = HERE / 'installed/v1/worker/gpu'
N = 8
WIDTH = 8


def module(name, **bindings):
    if name not in sys.modules:
        target = ModuleType(name)
        target.__path__ = []
        sys.modules[name] = target
        parent, _, leaf = name.rpartition('.')
        target.__package__ = parent
        if parent:
            setattr(module(parent), leaf, target)
    target = sys.modules[name]
    vars(target).update(bindings)
    return target


def source(path, target, entries, cls=None, strict=False):
    """Compile selected unmodified definitions at their real source coordinates."""
    body = ast.parse(path.read_text()).body
    if cls:
        owner = next(n for n in body if isinstance(n, ast.ClassDef) and n.name == cls)
        owner.body = [n for n in owner.body if getattr(n, 'name', '') in entries]
        assert {n.name for n in owner.body} == set(entries)
        selected = [owner]
    else:
        selected = [n for n in body if getattr(n, 'name', '') in entries]
        assert {n.name for n in selected} == set(entries)
    if not strict:
        selected.insert(0, ast.parse('from __future__ import annotations').body[0])
    target.__file__ = str(path)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec', dont_inherit=True),
         vars(target))


def stub_imports():
    """Provide the unrelated runtime bindings that RSI stages from full source."""
    for module_name, sides in MANIFEST['modules'].items():
        live = vars(sys.modules[module_name])
        for node in ast.parse(Path(sides['base']).read_text()).body:
            if isinstance(node, ast.Import):
                for name in node.names:
                    try:
                        import_module(name.name)
                    except ModuleNotFoundError:
                        module(name.name)
            if isinstance(node, ast.ImportFrom) and node.module != '__future__':
                if node.level:
                    continue
                try:
                    owner = import_module(node.module)
                except ModuleNotFoundError:
                    owner = module(node.module)
                for name in node.names:
                    if not hasattr(owner, name.name):
                        setattr(owner, name.name, live.get(name.asname or name.name, object))


class UnquantizedLinearMethod:
    pass


class ReplicatedLinear:
    quant_method = UnquantizedLinearMethod()
    weight = ((torch.arange(WIDTH * WIDTH * 3).view(WIDTH, WIDTH * 3) % 13 - 6)
              .to(torch.bfloat16) / 128)

    def __call__(self, rows):
        return F.linear(rows, self.weight)


@dataclass
class Batch:
    req_ids: list
    num_reqs: int
    num_tokens: int
    num_draft_tokens: int
    idx_mapping: torch.Tensor
    idx_mapping_np: np.ndarray
    is_prefilling_np: np.ndarray
    logits_indices: torch.Tensor
    query_start_loc: torch.Tensor
    seq_lens_cpu_upper_bound: torch.Tensor
    positions: torch.Tensor


def byte_equal(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def load_modules():
    helpers = module('tra80_fixture', wraps=wraps, nn=torch.nn)
    eplb_path = PROJECT / 'vllm/vllm/v1/worker/gpu/eplb_utils.py'
    patched = git(PROJECT / 'vllm', 'show', f'{CORE}:vllm/v1/worker/gpu/eplb_utils.py')
    assert patched == eplb_path.read_bytes()
    source(eplb_path, helpers, {'step_eplb_after'})
    source(GPU / 'spec_decode/utils.py', helpers, {'get_drafter_hidden_states'})

    pcp = module(PCP, torch=torch, np=np, dataclass=dataclass, replace=replace, Iterator=Iterator,
                 async_tensor_h2d=lambda a, device: torch.as_tensor(a, device=device))
    base_pcp = Path(MANIFEST['modules'][PCP]['base'])
    source(base_pcp, pcp, {'RankSegment'})
    source(base_pcp, pcp, {'_reorder_segments', 'replicated_requests', '_iter_rank_chunks',
                           '_get_rank_segments', '_build_batch_layout', 'global_batch',
                           'restore_hidden_states', 'restore_for_sampling'}, 'PCPManager')

    source(HERE / 'installed/models/deepseek_v41/amd/dspark.py', helpers,
           {'combine_hidden_states'}, 'DSparkDeepseekV4Model')

    class AliasModel:
        def combine_hidden_states(self, x):
            return self.model.combine_hidden_states(x)

    module('hcu_vllm_das.adapter_api',
           adapter_module=lambda name: NS(HcuDSV41DraftWeightAliasModel=AliasModel))
    module('vllm.model_executor.layers.linear', ReplicatedLinear=ReplicatedLinear,
           UnquantizedLinearMethod=UnquantizedLinearMethod)
    plugin_src = WORKSPACE.parent / 'vllm-hcu/adapter_extension/src/hcu_vllm_das'
    layer_split = module('hcu_vllm_das.layer_split_config', KEY='hcu_layer_split')
    source(plugin_src / 'layer_split_config.py', layer_split, {'layer_split_enabled'})
    module('hcu_vllm_das.dspark_agrs', _owned_quant_kind=lambda cfg: cfg.quant_kind)
    plugin = module(DSPARK, torch=torch, HcuDSV41DraftWeightAliasModel=AliasModel)
    source(Path(MANIFEST['modules'][DSPARK]['base']), plugin,
           {'precompute_and_store_context_kv'}, 'HcuDSparkDeepseekV41ForCausalLM')

    dflash = module('tra80_dflash', torch=torch, DraftModelSpeculator=object,
                    build_slot_mappings_by_layer=lambda *a: {})
    source(GPU / 'spec_decode/dflash/speculator.py', dflash,
           {'propose', '_store_hidden_states', '_precompute_context_kv',
            'prepare_context_anchor'}, 'DFlashSpeculator')
    graph = module('tra80_dspark_graph', inspect=__import__('inspect'),
                   functools=__import__('functools'), _BATCH_MARKER='_hcu_dsv41_dspark_batch_capacity')
    source(plugin_src / 'dspark_graph.py', graph, {'_patch_draft_batch'})
    graph._patch_draft_batch(dflash.DFlashSpeculator)

    runner = module(RUNNER, torch=torch, replace=replace, LoRAModelRunnerMixin=object,
                    DraftModelSpeculator=dflash.DFlashSpeculator,
                    GPUWatermarkSampler=type('GPUWatermarkSampler', (), {}),
                    step_eplb_after=helpers.step_eplb_after,
                    get_drafter_hidden_states=helpers.get_drafter_hidden_states,
                    ModelRunnerOutput=NS, AsyncOutput=NS, use_workspace_lane=nullcontext,
                    SamplerOutput=NS, InputBatch=Batch, GrammarOutput=NS)
    source(Path(MANIFEST['modules'][RUNNER]['base']), runner,
           {'sample', 'sample_tokens'}, 'GPUModelRunner', strict=True)
    # Full-module compilation also fixes the exact CPython constant encoding
    # RSI fingerprints, while the extracted class supplies the real decorators.
    runner_base = Path(MANIFEST['modules'][RUNNER]['base'])
    codes, _ = code_tree(compile(runner_base.read_text(), str(runner_base), 'exec',
                                 dont_inherit=True))
    unwrap(runner.GPUModelRunner.sample_tokens).__code__ = codes[
        ('GPUModelRunner.sample_tokens', 2147)][0]
    stub_imports()
    return pcp, plugin, dflash, runner, helpers


def prove_packet_and_calls(modules, shape, optimized, reason='', rank_zero_only=False):
    pcp, plugin, dflash, runner, helpers = modules
    label, lengths, starts, prefilling = shape
    num_reqs = len(lengths)
    offsets = np.r_[0, np.cumsum(lengths)]
    row_count = int(offsets[-1])
    sampled_rows = torch.as_tensor(offsets[1:] - 1)
    hidden = ((torch.arange(row_count * WIDTH).view(-1, WIDTH) % 197 - 98)
              .to(torch.bfloat16) / 32)
    aux = [hidden * factor + factor for factor in (1, -2, 3)]
    positions = torch.cat([torch.arange(start, start + length)
                           for start, length in zip(starts, lengths)])
    real_slots = torch.cat([
        torch.cat((torch.full((max(0, length - 128),), -1),
                   torch.arange(i * 128 + 1, i * 128 + 1 + min(128, length))))
        for i, length in enumerate(lengths)
    ])
    requests = [f'req-{i}' for i in range(num_reqs)]
    batch = Batch(requests, num_reqs, row_count, int(reason == 'verify'),
                  torch.arange(num_reqs), np.arange(num_reqs), np.array(prefilling, bool),
                  sampled_rows, torch.as_tensor(offsets),
                  torch.as_tensor(np.array(lengths) + starts), positions)
    events_by_rank = []

    class ReplayDraft(dflash.DFlashSpeculator):
        _speculator_name = 'DSpark'
        supports_mm_inputs = False
        num_speculative_steps = num_query_per_req = 5
        draft_kv_cache_group_ids = [0]
        draft_kv_cache_group_id = 0
        pcp_manager = _layer_group_idx = None
        max_num_reqs = num_reqs
        max_num_tokens = 32768
        max_model_len = 131072
        block_tables = NS(slot_mappings=torch.zeros((1, row_count), dtype=torch.int64),
                          input_block_tables=[None], block_sizes=[64], cp_rank=0, cp_interleave=1)
        dcp_size = 1
        dp_size = 1
        dp_rank = 0
        parallel_drafting_token_id = 1
        sample_from_anchor = True
        input_buffers = sample_indices = sample_pos = sample_idx_mapping = temperature = seeds = None
        draft_tokens = torch.zeros((num_reqs, 5), dtype=torch.int64)

        def observe_verification(self, *args):
            pass

    for rank in range(1 if rank_zero_only else N):
        manager = pcp.PCPManager()
        manager.pcp_world_size = N
        manager.pcp_rank = rank
        manager.dcp_world_size = 1
        manager.device = 'cpu'
        manager.shard_decode_requests = False
        manager._global_batch = batch
        _, counts = manager._build_batch_layout(np.array(lengths), np.array(starts),
                                                batch.is_prefilling_np, offsets)
        pad = max(counts)
        restore = manager._hidden_restore_idx
        rank_to_global = manager._padded_gather_idx
        assert torch.equal(rank_to_global[restore], torch.arange(row_count))
        assert manager._gathered_kv_write_mask[restore].all()
        local = [x[rank_to_global].view(N, pad, WIDTH) for x in [hidden, *aux]]

        model = plugin.HcuDSparkDeepseekV41ForCausalLM()
        model.model = helpers.DSparkDeepseekV4Model()
        model.model.main_proj = ReplicatedLinear()
        model.model.main_norm = lambda x: F.rms_norm(x, (WIDTH,))
        projected = model.combine_hidden_states(torch.cat(aux, dim=-1))
        local_projected = [model.combine_hidden_states(torch.cat([h[r] for h in local[1:]], -1))
                           for r in range(N)]
        byte_equal(torch.cat(local_projected)[restore], projected)
        if reason == 'other-projection':
            model.model.main_proj.quant_method = object()

        exchanges = []
        expected_packets = (
            [local[0][:, restore[sampled_rows] % pad, :], torch.stack(local_projected)]
            if optimized else local
        )

        class Group:
            def all_gather(self, packet, dim):
                expected = expected_packets[len(exchanges)]
                assert dim == 0 and packet.is_contiguous()
                byte_equal(packet, expected[rank])
                exchanges.append(list(packet.shape))
                return expected.flatten(0, 1)

        pcp.get_pcp_group = Group
        events = []
        draft = ReplayDraft()
        draft.model = model
        draft.hidden_states = torch.empty_like(projected)
        draft.context_positions = torch.zeros_like(positions)
        draft._context_slot_mappings = torch.empty((1, row_count), dtype=torch.int64)

        def prepare_dflash_inputs(_, _query_slots, ctx_positions, ctx_slots, *args):
            assert args[5] is batch
            ctx_positions.copy_(positions)
            ctx_slots.copy_(real_slots)

        dflash.prepare_dflash_inputs = prepare_dflash_inputs
        dflash.dispatch_cg_and_sync_dp = lambda *a, **k: (
            NS(cg_mode=0, num_tokens=num_reqs * 5), None)
        dflash.CUDAGraphMode = NS(FULL=1)
        draft.query_cudagraph_manager = None
        draft._group_causal = True
        draft._prepare_eplb_forward = lambda n: events.append(('draft-eplb', n))
        draft._build_uniform_attn_metadata = lambda **kw: {}
        draft.kv_cache_config = None
        draft._generate_draft = lambda num_reqs, *a, **k: events.append(('draft-query', num_reqs))

        def insert_context(states, context_positions, slots):
            assert slots is not None and torch.equal(slots, real_slots)
            assert torch.equal(context_positions, positions)
            byte_equal(states, projected)
            events.append(('replicated-kv-writes', int((slots >= 0).sum())))

        model.precompute_and_store_context_kv = insert_context
        live = runner.GPUModelRunner()
        local_batch = NS(num_tokens=counts[rank])
        live.execute_model_state = NS(input_batch=local_batch, attn_metadata={},
                                      slot_mappings_by_layer={}, hidden_states=local[0][rank],
                                      aux_hidden_states=[h[rank] for h in local[1:]],
                                      dp_sync_state=None, finished_req_ids=set(),
                                      ec_connector_output=None, cudagraph_stats=None,
                                      num_spec_tokens_to_schedule=5 if reason == 'draft-query' else 0)
        live.is_last_pp_rank = True
        live.pp_handler = live.batch_sharder = live.rejection_sampler = None
        live.pcp_manager = manager
        live.speculator = draft
        live.num_speculative_steps = 5
        live.adaptive_verification = live.aux_output_connector = None
        live.vllm_config = NS(
            parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=1,
                               data_parallel_size=1, decode_context_parallel_size=1,
                               prefill_context_parallel_size=8, enable_expert_parallel=True,
                               all2all_backend='deepep_high_throughput'),
            speculative_config=NS(method='dspark', draft_model_config=NS(enforce_eager=True)),
            model_config=NS(enforce_eager=reason != 'target-graph'), quant_kind='ct_w4a8',
            additional_config={'hcu_layer_split': {'enabled': reason != 'layer-split-off'}},
        )
        if reason == 'draft-graph':
            live.vllm_config.speculative_config.draft_model_config.enforce_eager = False
        if reason == 'pcp4':
            live.vllm_config.parallel_config.prefill_context_parallel_size = 4
        if reason == 'non-dspark':
            live.vllm_config.speculative_config.method = 'dflash'
        if reason == 'non-ct':
            live.vllm_config.quant_kind = 'channel_fp8'

        def compute_logits(rows):
            byte_equal(rows, hidden[sampled_rows])
            events.append(('logits', len(rows)))
            return rows

        def score_prompt(_, rows, source_batch, *args):
            assert source_batch is batch
            if reason in ('prompt', 'prompt-token-ids'):
                byte_equal(rows, hidden)
            return {}

        def sample(logits, sample_batch):
            byte_equal(logits, hidden[sampled_rows])
            assert torch.equal(sample_batch.idx_mapping, batch.idx_mapping)
            assert sample_batch is not batch if optimized else sample_batch is batch
            return NS(sampled_token_ids=torch.zeros((num_reqs, 1), dtype=torch.int64),
                      num_sampled=torch.ones(num_reqs), num_rejected=torch.zeros(num_reqs))

        live.model = NS(compute_logits=compute_logits)
        live.sampler = sample
        sample.sampling_states = NS(temperature=NS(gpu=None), seeds=NS(gpu=None))
        live.req_states = NS(draft_tokens=torch.empty_like(draft.draft_tokens),
                             all_token_ids=NS(gpu=None), num_computed_tokens=NS(gpu=None),
                             prompt_len=NS(np=np.array(lengths) + starts),
                             last_sampled_tokens=None, next_prefill_tokens=None)
        live.prompt_logprobs_worker = NS(
            uses_prompt_logprobs=np.full(num_reqs, reason == 'prompt'),
            token_id_scores={requests[-1]: True} if reason == 'prompt-token-ids' else {},
            compute_prompt_logprobs=score_prompt, compute_prompt_token_id_logprobs=score_prompt)
        live.main_stream = live.output_copy_stream = live.check_ep_fault = None
        live._draft_workspace_lane = None
        live.kv_connector = NS(post_forward=lambda *a, **kw: None, finalize_step=lambda: None)
        def publish_drafts(source_batch, tokens):
            assert source_batch is batch
            events.append(('published-drafts', tokens.shape[1]))

        live.draft_tokens_handler = NS(set_draft_tokens=publish_drafts)
        live.eplb = NS(step=lambda **kw: events.append(('eplb', 1)))
        live.postprocess_sampled = lambda *args: events.append(('postprocess', len(args[0])))
        out = live.sample_tokens(None)
        assert out.model_runner_output.req_ids == requests
        assert len(exchanges) == len(expected_packets)
        assert events[0] == ('logits', num_reqs) and events[1] == ('postprocess', num_reqs)
        assert events[2] == ('replicated-kv-writes', int((real_slots >= 0).sum()))
        assert any(name == 'draft-query' for name, _ in events) == (reason == 'draft-query')
        assert ('published-drafts', 5 if reason == 'draft-query' else 0) in events
        assert live.execute_model_state is None
        events_by_rank.append((exchanges, events))
    assert all(e == events_by_rank[0] for e in events_by_rank)
    return {'shape': label, 'reason': reason, 'ranks': len(events_by_rank), 'padded_rows': pad,
            'local_rows': counts, 'gather_input_shapes': events_by_rank[0][0],
            'events': events_by_rank[0][1], 'byte_equal': True}


def checked(reply):
    assert reply['ok'] and not reply.get('findings'), reply
    return reply


def main():
    torch.set_num_threads(1)
    modules = load_modules()
    rsi = RoleEndpoint('worker', rank=0)
    txn = 'tra80-offline'
    receipts = {}
    payload = {name: {**sides['rsi'], 'on': sides['on'],
                      'source': Path(sides['candidate']).read_text()}
               for name, sides in MANIFEST['modules'].items()}
    for name, sides in MANIFEST['modules'].items():
        assert sha(Path(sides['candidate']).read_bytes()) == sides['candidate_sha256'], name
    fingerprint = checked(rsi.dispatch('fingerprint', list(payload)))
    shapes = [
        ('4K batch', [4096] * 8, [0] * 8, [1] * 8),
        ('64K one suffix', [6656], [58880], [1]),
        ('64K mixed progress', [6656, 6400, 5297, 4311, 3081, 7023],
         [58880, 59136, 60239, 61225, 62455, 58880], [1] * 6),
        ('short prefill with empty ranks', [1, 2, 3], [0, 0, 0], [1, 1, 1]),
    ]
    before = prove_packet_and_calls(modules, shapes[-1], False)
    existing_runner = modules[3].GPUModelRunner()
    prebound = existing_runner.sample_tokens
    original_code = unwrap(prebound).__code__
    receipts['prepare'] = checked(rsi.prepare({'id': txn, 'modules': payload}))
    receipts['validate'] = checked(rsi.local('validate', txn))
    receipts['commit'] = checked(rsi.local('commit', txn))
    try:
        assert prebound.__func__ is existing_runner.sample_tokens.__func__
        assert unwrap(prebound).__code__ is not original_code
        positive = [prove_packet_and_calls(modules, shape, True) for shape in shapes]
        negative = [prove_packet_and_calls(modules, shapes[-1], False, reason, True)
                    for reason in ['prompt', 'prompt-token-ids', 'verify', 'draft-query',
                                   'target-graph', 'draft-graph', 'layer-split-off', 'pcp4',
                                   'non-dspark', 'non-ct', 'other-projection']]
        negative.append(prove_packet_and_calls(modules, ('mixed decode', [1, 9], [12, 15], [0, 1]),
                                               False, 'mixed', True))
        receipts['proof'] = checked(rsi.local('proof', txn))
        for prefix in MANIFEST['witness']:
            assert any(key.startswith(prefix + ':') and count == len(shapes) * N
                       for key, count in receipts['proof']['witness'].items()), prefix
    finally:
        receipts['undo'] = checked(rsi.local('undo', txn))
    receipts['at_base'] = checked(rsi.lp.at_base())
    assert unwrap(prebound).__code__ is original_code
    assert checked(rsi.dispatch('fingerprint', list(payload)))['code'] == fingerprint['code']
    after = prove_packet_and_calls(modules, shapes[-1], False)
    assert before == after
    report = {'outcome': 'pass', 'scope': 'real extracted Python methods and CPU BF16; simulated collectives and cache sink',
              'torch': torch.__version__, 'numpy': np.__version__, 'positive': positive,
              'stock_fallbacks': negative, 'undo_stock_replay': after, 'rsi': receipts}
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
