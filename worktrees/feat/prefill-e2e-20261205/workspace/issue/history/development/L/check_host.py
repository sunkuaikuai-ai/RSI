"""Replay L on eight pre-existing attention objects over real CPU Gloo."""
import ast
from datetime import timedelta
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace as Obj
from typing import cast

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from kernel.coordinator import LocalParticipant
from kernel.locate import text_hash

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[3]
TREE = HERE / 'vllm-hcu'
CORE = WORKSPACE.parents[3] / 'vllm/vllm/models/deepseek_v41/attention.py'
FILE = Path('adapter_extension/src/hcu_vllm_das/v41_pcp_layer_split.py')
MODULE = 'hcu_vllm_das.v41_pcp_layer_split'
BASE = subprocess.check_output(['git', '-C', str(TREE), 'show', f'HEAD:{FILE}'], text=True)
PATCHED = (TREE / FILE).read_text()
WORLD = 8


def module(name, **attrs):
    result = ModuleType(name)
    vars(result).update(attrs)
    sys.modules[name] = result
    return result


def accepted(result):
    assert result['ok'], result
    return result


def install_base(rank, view):
    def group():
        return pcp

    def all_gather(value, dim=0):
        assert dim == 0
        view.calls.append('all_gather')
        chunks = [torch.empty_like(value) for _ in range(WORLD)]
        dist.all_gather(chunks, value)
        return torch.cat(chunks)

    def owner(prefix, ids, width):
        assert width == WORLD and prefix.removesuffix('.indexer.k_cache') == 'layer'
        return ids[0]

    pcp = Obj(all_gather=all_gather, rank_in_group=rank, world_size=WORLD,
              ranks=list(range(WORLD)), device_group=dist.group.WORLD)
    module('vllm.distributed', get_pcp_group=group)
    module('vllm.forward_context', get_forward_context=lambda: view.context,
           override_forward_context=None)
    module('hcu_vllm_das', __path__=[])
    module('hcu_vllm_das.dsa_cache_pools',
           indexer_receive_slot=lambda prefix: prefix.endswith('.indexer.k_cache'))
    pages = load_plugin('dsa_prefill_pages')
    runner = load_plugin('dsa_prefill_runner')

    def broadcast_cache(prefix, source, _cache):
        assert prefix == 'layer.indexer.k_cache' and source == view.owner
        dist.broadcast(view.index_value, src=source)
        view.calls.append('index_broadcast')

    module('hcu_vllm_das.dsa_cache_layer_split', _prefix_owner_rank=owner,
           broadcast_kv_source_cache=broadcast_cache,
           layer_split_state=lambda: (WORLD, (view.owner,), rank),
           record_layer_split_state=None, swa_cache_owner_rank=None,
           owner_swa_write_metadata=lambda metadata, prefix: metadata,
           _is_owner=lambda prefix: rank == view.owner)

    class NativeIndexer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.k_cache = Obj(prefix='layer.indexer.k_cache', kv_cache=None)

        def _produce_k(self, latent, positions, _rotary):
            torch.testing.assert_close(latent, view.expected, rtol=0, atol=0)
            torch.testing.assert_close(positions, view.cache_positions, rtol=0, atol=0)
            view.index_value.copy_(latent.float().sum())
            view.calls.append('index_write')

        def forward(self, qr, latent, weights, positions, rotary, qr_scale,
                    *, cache_latent=None, cache_positions=None):
            if view.context.attn_metadata is not None:
                self._produce_k(latent if cache_latent is None else cache_latent,
                                positions if cache_positions is None else cache_positions, rotary)
            return qr, qr_scale, weights

    class NativeAttention(torch.nn.Module):
        compressed_cache_prefix = 'layer'
        n_local_heads = 1
        head_dim = 512
        use_pcp = True
        indexer_rotary_emb = rotary_emb = None
        ln_events = (None, None)
        swa_cache_layer = Obj(prefix='swa')
        _compressed_kv_cache = None

        def __init__(self, indexer):
            super().__init__()
            self.indexer = indexer
            self._prepare_and_attn_fn = self._prepare_and_attn
            self.compressor = Compressor(self.insert_cache)
            self.aux_stream_list = [Obj(rank=rank) for _ in range(3)]

        def insert_cache(self, latent, positions, _rotary):
            view.calls.append('insert_cache')
            if rank == view.owner and latent is not None:
                torch.testing.assert_close(latent, view.expected, rtol=0, atol=0)
                torch.testing.assert_close(positions, view.cache_positions, rtol=0, atol=0)
                assert 'index_broadcast' in view.calls
                view.main_value.copy_(latent.float().amax())
                view.calls.append('main_write')
            elif view.expect_gather:
                assert latent is None

        def _alloc_attn_out(self, rows, hidden):
            return hidden.new_empty((rows, 2))

        def _run_parallel_input_projections(self, hidden):
            return hidden, hidden, None

        def _split_qkv_and_norm(self, qkv):
            return qkv, None, qkv

        def _wq_b_proj(self, qr, scale):
            return qr

        def _fused_qnorm_rope_kv_insert(self, q, kv, positions, metadata):
            view.calls.append('swa_insert')
            return q

        def _sparse_indexer_and_attn(self, hidden, index_q, index_scale, index_weights,
                                     q, kv, pos, output):
            dist.broadcast(view.main_value, src=view.owner)
            output[:, 0] = q[:, 0, 0] + view.main_value
            output[:, 1] = view.index_value
            view.calls.append('attention')

        def _o_proj(self, output, pos):
            return output

    class Compressor:
        k_cache_prefix = 'layer'

        def __init__(self, insert_cache):
            self.insert_cache = insert_cache

        def __call__(self, kv_score, positions):
            view.calls.append('compressor')
            return kv_score if view.context.attn_metadata is not None else None

    # Use the actual Core baseline forward and preparation. Stub projection and
    # cache kernels around those methods so the test can run on a CPU.
    source = CORE.read_text()
    cls = next(n for n in ast.parse(source).body
               if isinstance(n, ast.ClassDef) and n.name == 'DeepseekV4Attention')
    def run_serial(a, b, _start, _end, stream):
        assert stream is None
        return a(), b()

    symbols = {'torch': torch, 'cast': cast, 'get_forward_context': lambda: view.context,
               'get_pcp_group': group, 'DeepseekSparseSWAMetadata': Obj,
               'maybe_execute_in_parallel': run_serial}
    for fn in cls.body:
        if isinstance(fn, ast.FunctionDef) and fn.name in {'forward', '_prepare_and_attn'}:
            code = 'from __future__ import annotations\n' + ast.get_source_segment(source, fn)
            exec(code, symbols)
            setattr(NativeAttention, fn.name, symbols[fn.name])
    module('vllm.models.deepseek_v41.attention', DeepseekV4Attention=NativeAttention)
    module('hcu_adapter.kernels', pcp_fork=Obj(build_classes=lambda: {
        'attention': NativeAttention, 'indexer': NativeIndexer}))
    model = module(MODULE, __file__=str(TREE / FILE), __package__='hcu_vllm_das')
    # RSI needs the real baseline text on disk and an already constructed class.
    model.__file__ = str(HERE / 'base.py')
    exec(compile(BASE, model.__file__, 'exec'), vars(model))
    return model, NativeAttention, NativeIndexer, pages, runner


def load_plugin(name):
    path = TREE / FILE.parent / f'{name}.py'
    mod = module(f'hcu_vllm_das.{name}', __file__=str(path), __package__='hcu_vllm_das')
    exec(compile(path.read_text(), str(path), 'exec'), vars(mod))
    return mod


def worker(rank, store, out):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=f'file://{store}', world_size=WORLD,
                            rank=rank, timeout=timedelta(seconds=35))
    try:
        view = Obj()
        mod, NativeAttention, NativeIndexer, pages, runner = install_base(rank, view)
        # Exercise the same inheritance pattern as the live FP4 mixin users.
        class Fp4Attention(mod.LayerSplitAttentionMixin, NativeAttention):
            pass

        class Fp4Indexer(mod.LayerSplitIndexerMixin, NativeIndexer):
            pass

        class NativeRunner:
            def execute_model(self, scheduler_output, intermediate_tensors, *args, **kwargs):
                return self.run()

        class Planner(runner.LayerSplitPrefillRunnerMixin, NativeRunner):
            device = torch.device('cpu')
            model_state = None
            kv_cache_config = Obj()
            pcp_manager = Obj()
            block_tables = Obj(redirect_writes_to_null_block=False)
            vllm_config = Obj()

        planner = Planner()

        attention = Fp4Attention(Fp4Indexer())
        before = attention._prepare_and_attn_fn
        participant = LocalParticipant(f'workers/rank{rank}')
        txn = 'local-L'
        initial = accepted(participant.fingerprint([MODULE]))['code']

        def exercise(rows, owner, *, planned, changed, noncontiguous=False, metadata=True,
                     source_in_plan=True):
            view.owner = owner
            view.calls = []
            view.expect_gather = changed
            view.index_value = torch.zeros(())
            view.main_value = torch.zeros(())
            view.cache_positions = torch.arange(rows * WORLD)
            view.context = Obj(attn_metadata={'swa': Obj(cache_positions=view.cache_positions,
                                                         num_prefill_tokens=0 if rank == 7 else rows)}
                               if metadata else None)
            # Exercise cross-rank agreement with Core-shaped new and continuation
            # descriptors. The local query count above varies across ranks.
            start = {512: 0, 832: 58880, 4096: 32768}.get(rows, 0)
            total = start + rows * WORLD
            block_ids = (list(range(1, (total + 127) // 128 + 1)),)
            continued = rows == 4096
            new = Obj(req_id='r', num_computed_tokens=start, prompt_token_ids=[0] * total,
                      block_ids=block_ids, replay_start=None, mm_features=[], sampling_params=None)
            scheduler = Obj(num_scheduled_tokens={'r': rows * WORLD},
                            scheduled_new_reqs=[] if continued else [new],
                            scheduled_cached_reqs=Obj(req_ids=['r'] if continued else []),
                            scheduled_spec_decode_tokens={} if planned else {'r': [1]},
                            scheduled_encoder_inputs={},
                            hcu_prefill_continuations=[pages.PrefillRequest(
                                'r', start, total, block_ids, False)] if continued else [])
            prefixes = ('layer', 'layer.indexer.k_cache') if source_in_plan else ('another',)
            planner._hcu_layer_split_page_groups = (pages.PageGroup(0, 128, 1000, prefixes),)
            senders = [(torch.arange(rows * 512).reshape(rows, 512).remainder(89) + s * 128)
                       .to(torch.bfloat16) for s in range(WORLD)]
            view.expected = torch.cat(senders)
            latent = senders[rank]
            if noncontiguous:
                latent = torch.stack((latent, latent), dim=-1)[..., 0]
            def run():
                plan = pages.active_prefill_pages()
                assert (plan is not None) == (planned and metadata)
                if plan is not None:
                    assert tuple(plan.by_prefix) == prefixes
                    for ids in plan.by_prefix.values():
                        assert ids.tolist() == block_ids[0]
                return attention(torch.arange(rows), latent)

            planner.run = run
            result = planner.execute_model(scheduler, dummy_run=not metadata)
            assert ('all_gather' in view.calls) == (metadata and not changed), view.calls
            if metadata:
                assert view.calls[:2] == ['swa_insert', 'compressor']
                assert view.calls[-1] == 'attention'
                assert ('main_write' in view.calls) == (rank == owner)
                assert ('index_write' in view.calls) == (rank == owner)
            return result

        shapes = ((512, 0), (832, 7), (4096, 2))
        baseline = [exercise(*case, planned=True, changed=False) for case in shapes]
        plan = {'id': txn, 'modules': {MODULE: {'source': PATCHED, 'base_hash': text_hash(BASE)}}}
        staged = accepted(participant.prepare(plan))
        assert not staged.get('findings'), staged
        accepted(participant.validate(txn))
        commit = accepted(participant.commit(txn))
        assert attention._prepare_and_attn_fn is before
        for case, expected in zip(shapes, baseline):
            actual = exercise(*case, planned=True, changed=True, noncontiguous=True)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        actual = exercise(*shapes[0], planned=False, changed=False)
        torch.testing.assert_close(actual, baseline[0], rtol=0, atol=0)
        actual = exercise(*shapes[0], planned=True, changed=False, source_in_plan=False)
        torch.testing.assert_close(actual, baseline[0], rtol=0, atol=0)
        exercise(1, 7, planned=True, changed=False, metadata=False)
        witness = accepted(participant.witness_check(txn))
        hits = {key: n for key, n in witness['counts'].items() if ':_gather_compressor_latent:' in key}
        assert list(hits.values()) == [3], witness
        undo = accepted(participant.undo(txn))
        assert 'forward' not in vars(mod.LayerSplitAttentionMixin)
        assert not hasattr(mod, '_gather_compressor_latent')
        assert accepted(participant.fingerprint([MODULE]))['code'] == initial
        accepted(participant.at_base())
        torch.testing.assert_close(exercise(*shapes[0], planned=True, changed=False),
                                   baseline[0], rtol=0, atol=0)
        (Path(out) / f'rank{rank}.json').write_text(json.dumps({
            'rank': rank, 'shapes': shapes, 'stage_findings': staged.get('findings', []),
            'commit_ok': commit['ok'], 'witness': witness['counts'], 'undo_ok': undo['ok'],
            'base_fingerprint_restored': True, 'bit_exact': True, 'aux_streams_present': True,
            'actual_runner_plans_identical': True, 'varied_local_query_counts': True,
        }) + '\n')
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    assert (HERE / 'base.py').read_text() == BASE
    with TemporaryDirectory(dir=HERE) as directory:
        mp.start_processes(worker, args=(str(Path(directory) / 'gloo'), directory),
                           nprocs=WORLD, start_method='fork')
        ranks = [json.loads((Path(directory) / f'rank{rank}.json').read_text()) for rank in range(WORLD)]
    result = {'torch': torch.__version__, 'backend': 'gloo', 'ranks': ranks}
    (HERE / 'host-result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(f'{len(ranks)} ranks passed Gloo payload and RSI apply/undo checks')
