"""TRA-170 rsipod commit/undo lifecycle equivalence test (cpu/mocked, no GPU)."""
from contextlib import ExitStack, nullcontext
from hashlib import sha256
import importlib.util
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as Namespace
from unittest.mock import Mock, patch

import pytest
import torch


def _import_kernel_modules():
    for candidate in ('/rsibox/core/livelab', '/nfs/laibao/decode-agentx-rsi-20261213/rsibox/core/livelab'):
        if candidate not in sys.path and Path(candidate).is_dir():
            sys.path.insert(0, candidate)
    from kernel import swap
    from kernel.coordinator import LocalParticipant
    return swap, LocalParticipant


def _load_base_module(mod_name, base_src, filename):
    spec = importlib.util.spec_from_loader(mod_name, loader=None, origin=filename)
    mod = importlib.util.module_from_spec(spec)
    mod.__file__ = filename
    mod.__package__ = mod_name.rpartition('.')[0]
    exec(compile(base_src, filename, 'exec'), mod.__dict__)
    return mod


def _base_and_candidate_sources(tmp_path=None):
    import os
    repo_root = Path(__file__).resolve().parents[2]
    base_root = os.environ.get('VLLM_HCU_BASE_ROOT', '/delivery_vllm_hcu')
    specs = {
        'hcu_vllm_das.mooncake_layer_split': 'adapter_extension/src/hcu_vllm_das/mooncake_layer_split.py',
        'hcu_vllm_das.v41_engram': 'adapter_extension/src/hcu_vllm_das/v41_engram.py',
    }
    out = {}
    for mod_name, rel in specs.items():
        cand_path = repo_root / rel
        cand_src = cand_path.read_text()
        base_file = Path(base_root) / rel
        if base_file.is_file():
            base_src = base_file.read_text()
            base_path = str(base_file)
        else:
            base_src = subprocess.check_output(
                ['git', '-C', str(repo_root), 'show', f'HEAD:{rel}'],
                text=True,
            )
            if tmp_path is not None:
                p = tmp_path / Path(rel).name
                p.write_text(base_src)
                base_path = str(p)
            else:
                base_path = str(cand_path)
        out[mod_name] = (rel, base_path, base_src, cand_src)
    return out


def test_tra170_swap_analyze_zero_outside_changes():
    swap, _ = _import_kernel_modules()
    import ast
    for mod_name, (_, path, base_src, cand_src) in _base_and_candidate_sources().items():
        targets = swap._changed(
            base_src, swap.qual_index(ast.parse(base_src)),
            cand_src, swap.qual_index(ast.parse(cand_src)),
        )
        live = {(q, int(line)): True for q, line in targets}
        res = swap.analyze(base_src, cand_src, targets, path, mod_name, live)
        assert res.get('error') is None, mod_name
        assert res.get('outside_changes') is False, mod_name
        assert res.get('new_error') is None, mod_name
        assert res.get('new_fields') == [], mod_name
        assert all(t.get('status') == 'ok' for t in res.get('targets', [])), res
        assert all('<' not in q for q, _ in res.get('resolved', [])), res.get('resolved')
        assert all('<' not in a.get('q', '') for a in res.get('added', [])), res.get('added')


@pytest.mark.parametrize('scope', ['both', 'v41_engram', 'mooncake_layer_split'])
def test_tra170_local_participant_commit_and_undo_restores_engram(scope, tmp_path):
    """Equivalent to 160 undo170.py: prepare->validate->commit->candidate->undo->at_base->after."""
    swap, LocalParticipant = _import_kernel_modules()
    import ast
    import hcu_vllm_das

    sources = _base_and_candidate_sources(tmp_path)
    saved_modules = {name: sys.modules.get(name) for name in sources}
    saved_pkg_attrs = {name.rsplit('.', 1)[1]: getattr(hcu_vllm_das, name.rsplit('.', 1)[1], None) for name in sources}

    try:
        loaded_base = {}
        for mod_name, (_, path, base_src, _) in sources.items():
            base_mod = _load_base_module(mod_name, base_src, path)
            sys.modules[mod_name] = base_mod
            setattr(hcu_vllm_das, mod_name.rsplit('.', 1)[1], base_mod)
            loaded_base[mod_name] = base_mod

        engram = loaded_base['hcu_vllm_das.v41_engram']
        plan = {'id': f'check170_{scope}', 'modules': {}}
        for mod_name, (_, _, base_src, cand_src) in sources.items():
            if scope != 'both' and mod_name.rsplit('.', 1)[1] != scope:
                continue
            targets = swap._changed(
                base_src, swap.qual_index(ast.parse(base_src)),
                cand_src, swap.qual_index(ast.parse(cand_src)),
            )
            plan['modules'][mod_name] = {
                'source': cand_src,
                'base_hash': sha256(base_src.encode()).hexdigest()[:16],
                'targets': targets,
            }
        assert plan['modules']

        worker = LocalParticipant('worker')
        calls = []
        group = Namespace(world_size=8, rank_in_group=0, device_group=object())
        gathered = Namespace(shape=(8, 2), device=torch.device('cuda:0'), is_cuda=True, record_stream=Mock())
        group.all_gather = lambda tensor, dim: gathered

        layer = engram.HcuV41PcpEngram.__new__(engram.HcuV41PcpEngram)
        layer.embed_tokens = Namespace(
            cpu_offload=True, _hcu_pcp_size=8, _hcu_pcp_rank=0,
            n_hash_cols=2, part_n_hash_cols=1, dim=4, tp_size=1, dp_size=1,
            lookup=lambda *args, background=False: calls.append('background' if background else 'sync'),
        )
        layer.staged_rows = torch.zeros(16, 1, 4, dtype=torch.bfloat16)
        layer._prefetch_stream = layer._prefetch_done = layer._hcu_prepared = None
        indices = torch.zeros((1, 2), dtype=torch.int32)

        def iteration():
            with ExitStack() as stack:
                for module, key, value in [
                    (engram, 'get_pcp_group', lambda: group),
                    (engram, 'active_prefill_pages', lambda: object()),
                    (engram, 'get_forward_context', lambda: Namespace(batch_descriptor=Namespace(num_tokens=1))),
                    (torch.cuda, 'Stream', Mock()),
                    (torch.cuda, 'Event', Mock()),
                    (torch.cuda, 'current_stream', Mock()),
                    (torch.cuda, 'stream', lambda stream: nullcontext()),
                    (torch.distributed, 'all_to_all_single', Mock()),
                    (engram.native, '_engram_lookup_thresholds', lambda device: (None, None)),
                ]:
                    stack.enter_context(patch.object(module, key, value))
                layer.prepare_embeddings(indices)
                layer.embed(indices)
                assert layer._prefetch_stream is None
                assert layer._prefetch_done is None
                assert not hasattr(layer, '_tra170_prefetch_done')

        def run_phase(op, argument):
            res = getattr(worker, op)(argument)
            assert res.get('ok'), (op, res)
            assert res.get('error') is None, (op, res)
            assert not res.get('findings'), (op, res.get('findings'))

        iteration()
        run_phase('prepare', plan)
        run_phase('validate', plan['id'])
        run_phase('commit', plan['id'])
        try:
            iteration()
        finally:
            run_phase('undo', plan['id'])
            run_phase('at_base', None)
        iteration()

        expected_mid = 'background' if scope in ('both', 'v41_engram') else 'sync'
        assert calls == ['sync', expected_mid, 'sync']
        assert layer._prefetch_stream is None
        assert layer._prefetch_done is None
        assert not hasattr(layer, '_tra170_prefetch_done')
        assert not torch.cuda.is_initialized()
    finally:
        for mod_name, prev in saved_modules.items():
            if prev is None:
                sys.modules.pop(mod_name, None)
            else:
                sys.modules[mod_name] = prev
        for attr, prev in saved_pkg_attrs.items():
            if prev is None:
                if hasattr(hcu_vllm_das, attr):
                    delattr(hcu_vllm_das, attr)
            else:
                setattr(hcu_vllm_das, attr, prev)


def test_tra170_witness_all_keys_positive_on_commit_and_clean_undo(tmp_path):
    """Commit both modules, exercise Engram + OwnerWorker paths, verify 100% witness > 0, then undo."""
    import ast
    import asyncio
    import hcu_vllm_das

    swap, LocalParticipant = _import_kernel_modules()
    sources = _base_and_candidate_sources(tmp_path)
    saved_modules = {name: sys.modules.get(name) for name in sources}
    saved_pkg_attrs = {name.rsplit('.', 1)[1]: getattr(hcu_vllm_das, name.rsplit('.', 1)[1], None) for name in sources}

    try:
        loaded_base = {}
        for mod_name, (_, path, base_src, _) in sources.items():
            base_mod = _load_base_module(mod_name, base_src, path)
            sys.modules[mod_name] = base_mod
            setattr(hcu_vllm_das, mod_name.rsplit('.', 1)[1], base_mod)
            loaded_base[mod_name] = base_mod

        engram = loaded_base['hcu_vllm_das.v41_engram']
        mooncake = loaded_base['hcu_vllm_das.mooncake_layer_split']

        plan = {'id': 'check170_witness', 'modules': {}}
        for mod_name, (_, _, base_src, cand_src) in sources.items():
            targets = swap._changed(
                base_src, swap.qual_index(ast.parse(base_src)),
                cand_src, swap.qual_index(ast.parse(cand_src)),
            )
            assert all('<' not in q for q, _ in targets), targets
            plan['modules'][mod_name] = {
                'source': cand_src,
                'base_hash': sha256(base_src.encode()).hexdigest()[:16],
                'targets': targets,
            }

        worker = LocalParticipant('worker')
        for op, arg in (('prepare', plan), ('validate', plan['id']), ('commit', plan['id'])):
            res = getattr(worker, op)(arg)
            assert res.get('ok') and res.get('error') is None and not res.get('findings'), (op, res)

        try:
            # 1. Exercise Engram candidate paths
            group = Namespace(world_size=8, rank_in_group=0, device_group=object())
            gathered = Namespace(shape=(8, 2), device=torch.device('cuda:0'), is_cuda=True, record_stream=Mock())
            group.all_gather = lambda tensor, dim: gathered
            layer = engram.HcuV41PcpEngram.__new__(engram.HcuV41PcpEngram)
            layer.embed_tokens = Namespace(
                cpu_offload=True, _hcu_pcp_size=8, _hcu_pcp_rank=0,
                n_hash_cols=2, part_n_hash_cols=1, dim=4, tp_size=1, dp_size=1,
                lookup=lambda *args, background=False: None,
            )
            layer.staged_rows = torch.zeros(16, 1, 4, dtype=torch.bfloat16)
            layer._prefetch_stream = layer._prefetch_done = layer._hcu_prepared = None
            indices = torch.zeros((1, 2), dtype=torch.int32)
            with ExitStack() as stack:
                for module, key, value in [
                    (engram, 'get_pcp_group', lambda: group),
                    (engram, 'active_prefill_pages', lambda: object()),
                    (engram, 'get_forward_context', lambda: Namespace(batch_descriptor=Namespace(num_tokens=1))),
                    (torch.cuda, 'Stream', Mock()),
                    (torch.cuda, 'Event', Mock()),
                    (torch.cuda, 'current_stream', Mock()),
                    (torch.cuda, 'stream', lambda stream: nullcontext()),
                    (torch.distributed, 'all_to_all_single', Mock()),
                ]:
                    stack.enter_context(patch.object(module, key, value))
                layer.prepare_embeddings(indices)
                layer.embed(indices)

            # 2. Exercise Mooncake OwnerWorker candidate paths
            async def drive_owner():
                spec = mooncake.core.KVCacheConfig if hasattr(mooncake.core, 'KVCacheConfig') else None
                del spec
                ow = object.__new__(mooncake.OwnerWorker)
                ow.is_kv_producer = True
                ow.is_kv_consumer = False
                ow.sender_loop = asyncio.get_running_loop()
                ow._draft_groups = {}
                ow._get_sender_transfer_plan = lambda **kw: (True, 0, 0, kw['local_kv_block_len'])
                ow.kv_cache_config = Namespace(
                    transfer_groups=[Namespace(kv_cache_spec=object(), layer_names=('l0',))],
                    kv_cache_tensors=[Namespace(layers=('l0',))],
                    num_blocks_of=lambda t: 32,
                )
                ow.record_send_reqs = Mock(side_effect=lambda m: asyncio.sleep(0))
                meta = mooncake.core.MooncakeConnectorMetadata()
                meta.reqs_to_send['r1'] = ('t1', [[1, 2]])
                with patch.object(mooncake.torch.cuda, 'Event', return_value=Namespace(
                    record=lambda: None, query=lambda: True,
                )):
                    ow.start_load_kv(meta)
                    await asyncio.sleep(0.01)

                reg = mooncake.core.TransferRegion(
                    layer_name='l0', layer_index=0, group_index=0,
                    base_addr=4096, block_len=128, kv_block_len=128,
                )
                rreg = mooncake.PeerRegions([mooncake.core.TransferRegion(
                    layer_name='l0', layer_index=0, group_index=0,
                    base_addr=8192, block_len=128, kv_block_len=128,
                )], 1)
                send = mooncake.core.SendBlockMeta('r1', 't1', [[1, 2]], asyncio.Event())
                ameta = Namespace(remote_tp_rank=0, remote_tp_size=1, req_blocks={'r1': ('t1', [[1, 2]])})
                s, d, sz, errs, msg = await ow._build_transfer_params([('r1', send)], ameta, [reg], rreg)
                assert errs == [] and msg is None and s == [4096 + 128] and d == [8192 + 128] and sz == [256]

            asyncio.run(drive_owner())

            w = worker.witness_check(plan['id'])
            counts = w.get('counts', {})
            assert w.get('ok'), w
            assert not w.get('findings'), w.get('findings')
            assert len(counts) == 14, counts
            assert all('<' not in k and v > 0 for k, v in counts.items()), counts
        finally:
            undo_res = worker.undo(plan['id'])
            base_res = worker.at_base(None)
            assert undo_res.get('ok') and not undo_res.get('findings'), undo_res
            assert base_res.get('ok') and not base_res.get('findings'), base_res
    finally:
        for mod_name, prev in saved_modules.items():
            if prev is None:
                sys.modules.pop(mod_name, None)
            else:
                sys.modules[mod_name] = prev
        for attr, prev in saved_pkg_attrs.items():
            if prev is None:
                if hasattr(hcu_vllm_das, attr):
                    delattr(hcu_vllm_das, attr)
            else:
                setattr(hcu_vllm_das, attr, prev)
