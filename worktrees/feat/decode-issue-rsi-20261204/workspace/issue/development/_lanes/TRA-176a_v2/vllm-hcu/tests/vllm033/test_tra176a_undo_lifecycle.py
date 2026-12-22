# SPDX-License-Identifier: Apache-2.0
"""TRA-176a rsibox.swap live-patch, pre-cached _native_reader(), witness, and undo tests."""
import ast
from hashlib import sha256
import importlib.util
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS

import pytest
import torch


# Top-level placeholders resolved via native.__globals__ inside _native_reader().
def get_prefill_chunk_plan(*args, **kwargs):
    raise AssertionError('unexpected direct get_prefill_chunk_plan call')


def dequantize_and_gather_k_cache(*args, **kwargs):
    raise AssertionError('unexpected unpatched dequantize_and_gather_k_cache call')


def rocm_sparse_attn_prefill(*args, **kwargs):
    raise AssertionError('unexpected unpatched rocm_sparse_attn_prefill call')


def _import_kernel_modules():
    repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        '/rsibox/core/livelab',
        str(repo_root.parent / 'rsibox' / 'core' / 'livelab'),
        '/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/dsv41-agentx-delivery-20261213/rsibox/core/livelab',
    ]
    for candidate in candidates:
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


def _base_and_candidate_sources():
    import os
    repo_root = Path(__file__).resolve().parents[2]
    rel = 'adapter_extension/src/hcu_vllm_das/dsv41/prefill_workspace.py'
    cand_path = repo_root / rel
    cand_src = cand_path.read_text()
    base_root = os.environ.get('VLLM_HCU_BASE_ROOT', '/delivery_vllm_hcu')
    base_file = Path(base_root) / rel
    if base_file.is_file():
        base_src = base_file.read_text()
        base_path = str(base_file)
    else:
        base_src = subprocess.check_output(
            ['git', '-C', str(repo_root), 'show', f'HEAD:{rel}'],
            text=True,
        )
        base_path = str(cand_path)
    return 'hcu_vllm_das.dsv41.prefill_workspace', base_path, base_src, cand_src


def test_tra176a_swap_analyze_zero_outside_changes_and_zero_extra_code_objects():
    swap, _ = _import_kernel_modules()
    mod_name, path, base_src, cand_src = _base_and_candidate_sources()
    targets = swap._changed(
        base_src, swap.qual_index(ast.parse(base_src)),
        cand_src, swap.qual_index(ast.parse(cand_src)),
    )
    assert targets == [['_gather', 51]], targets
    live = {(q, int(line)): True for q, line in targets}
    res = swap.analyze(base_src, cand_src, targets, path, mod_name, live)
    assert res.get('error') is None, res
    assert res.get('outside_changes') is False, res
    assert res.get('new_error') is None, res
    assert res.get('new_fields') == [], res
    assert res.get('removed') == [], res
    assert res.get('added') == [], res
    assert all(t.get('status') == 'ok' for t in res.get('targets', [])), res
    assert res.get('resolved') == [['_gather', 51]], res


def test_tra176a_local_participant_precached_reader_commit_witness_and_undo(tmp_path, monkeypatch):
    """Prove live swap takes effect on an already-@cache'd _native_reader(), hits witness, and undoes cleanly."""
    swap, LocalParticipant = _import_kernel_modules()
    import hcu_vllm_das.dsv41 as dsv41_pkg
    from hcu_vllm_das.dsa_prefill_pages import PrefillPages, prefill_pages_scope

    mod_name, orig_path, base_src, cand_src = _base_and_candidate_sources()
    base_file = tmp_path / 'prefill_workspace.py'
    base_file.write_text(base_src)
    base_hash = sha256(base_src.encode()).hexdigest()[:16]

    saved_mod = sys.modules.get(mod_name)
    saved_pkg_attr = getattr(dsv41_pkg, 'prefill_workspace', None)
    base_mod = _load_base_module(mod_name, base_src, str(base_file))
    sys.modules[mod_name] = base_mod
    dsv41_pkg.prefill_workspace = base_mod

    try:
        calls = []
        orig_empty_like = torch.empty_like
        logical_bytes = 1100 * 1024**2

        class _SizedOut:
            def __init__(self, real):
                self._real = real
                self.shape = real.shape
                self.dtype = real.dtype
                self.is_cuda = False
                self.device = real.device

            def __getitem__(self, item):
                return _SizedOut(self._real[item])

            def numel(self):
                return logical_bytes // 2

            def element_size(self):
                return 2

            def view(self, *args):
                return self._real.view(*args)

        def _fake_gather(out, k_cache, seq_lens, gather_lens, block_table, block_size,
                         offset, use_fnuz=False, max_gather_len=None):
            calls.append(offset)

        def _fake_attn(*, q, kv, **kwargs):
            return None

        def _fake_forward(self, q, positions, compressed, swa, output, metadata, swa_metadata,
                          mxfp8_out=None):
            swa_metadata.get_prefill_chunk_plan(seq_lens=swa_metadata.prefill_seq_lens_cpu)
            kv = _SizedOut(self._kv_buf)
            dequantize_and_gather_k_cache(
                kv, compressed,
                seq_lens=swa_metadata.prefill_seq_lens, gather_lens=None,
                block_table=metadata['bt'], block_size=64, offset=0, use_fnuz=False,
                max_gather_len=8,
            )
            rocm_sparse_attn_prefill(q=q, kv=kv.view(-1, 1, kv.shape[-1]), output=output)

        base_mod.rocm = NS(
            dequantize_and_gather_k_cache=_fake_gather,
            rocm_sparse_attn_prefill=_fake_attn,
            DeepseekV41ROCMAiterMLAAttention=NS(_forward_prefill=_fake_forward),
        )
        base_mod.get_forward_context = lambda: NS(attn_metadata='ctx')
        monkeypatch.setattr(
            base_mod.torch,
            'empty_like',
            lambda t, memory_format=torch.contiguous_format: _SizedOut(
                orig_empty_like(t._real, memory_format=memory_format)
            ),
        )
        monkeypatch.delenv('HCU_DSV41_PREFILL_KV_BUDGET_MB', raising=False)

        bt = torch.tensor([[1, 2]], dtype=torch.int32)
        q = torch.ones(2, 1, 512, dtype=torch.bfloat16)
        output = torch.zeros_like(q)
        kv_buf = torch.zeros(1, 8, 512, dtype=torch.bfloat16)
        swa_meta = NS(
            num_prefill_tokens=2,
            num_decodes=0,
            prefill_seq_lens=torch.tensor([8], dtype=torch.int32),
            prefill_seq_lens_cpu=torch.tensor([8], dtype=torch.int32),
            query_start_loc_cpu=torch.tensor([0, 2], dtype=torch.int32),
            get_prefill_chunk_plan=lambda **kw: [(0, 1, 2, 8)],
        )
        meta = {'bt': bt}

        def run_two_layers():
            calls.clear()
            compressed = torch.ones(2)
            swa = torch.empty(1)
            pages = PrefillPages({}, {'L2': (0, False)}, has_cached_prefix=True)
            pages.finish_transfer('L2')
            with prefill_pages_scope(pages):
                for idx in range(2):
                    layer = NS(compressed_cache_prefix='L2', _use_aiter_sparse_mla=False,
                               is_kv_source=(idx == 0), compress_ratio=2, _kv_buf=kv_buf)
                    assert base_mod.try_prepared_prefill(
                        layer, q, None, compressed, swa, output, meta, swa_meta, None
                    )
            return len(calls), pages.prepared_kv_source.used

        # 1) Pre-cache _native_reader() BEFORE hot-swap: 1100 MiB > 768 MiB misses both layers (2 calls).
        cached_reader_before = base_mod._native_reader()
        assert cached_reader_before is not None
        cnt_base, used_base = run_two_layers()
        assert cnt_base == 2 and used_base == 0

        # 2) Stage & commit candidate via LocalParticipant (do NOT clear _native_reader cache).
        participant = LocalParticipant('worker')
        plan = {
            'id': 'tra176a-test',
            'modules': {
                mod_name: {
                    'source': cand_src,
                    'base_hash': base_hash,
                    'targets': [['_gather', 51]],
                }
            },
        }
        assert participant.prepare(plan)['ok']
        assert participant.validate(plan['id'])['ok']
        commit_resp = participant.commit(plan['id'])
        assert commit_resp['ok'] and not commit_resp.get('findings'), commit_resp
        # Verify @cache still returns the EXACT same pre-cached FunctionType object!
        assert base_mod._native_reader() is cached_reader_before

        # 3) Live candidate executes via pre-cached _native_reader(): 1100 MiB hits on layer 1 (1 call).
        cnt_cand, used_cand = run_two_layers()
        assert cnt_cand == 1 and used_cand == logical_bytes

        # 4) Verify witness sees only the single expected key with positive count (> 0).
        witness = participant.witness_check(plan['id'])
        assert witness['ok'] and not witness.get('findings'), witness
        assert list(witness['counts'].keys()) == [f'{mod_name}:_gather:51'], witness
        assert witness['counts'][f'{mod_name}:_gather:51'] == 2

        # 5) Undo restores exact base behavior even with the same pre-cached _native_reader().
        undo_resp = participant.undo(plan['id'])
        assert undo_resp['ok'] and not undo_resp.get('findings'), undo_resp
        base_resp = participant.at_base(None)
        assert base_resp['ok'] and not base_resp.get('findings'), base_resp
        assert base_mod._native_reader() is cached_reader_before
        cnt_restored, used_restored = run_two_layers()
        assert cnt_restored == 2 and used_restored == 0
    finally:
        base_mod._native_reader.cache_clear()
        if saved_mod is None:
            sys.modules.pop(mod_name, None)
        else:
            sys.modules[mod_name] = saved_mod
        dsv41_pkg.prefill_workspace = saved_pkg_attr
