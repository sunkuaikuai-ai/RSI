#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU unit & contract tests for TRA-175 (VLLM_SPARSE_INDEXER_MAX_LOGITS_MB)."""
from __future__ import annotations

import ast
from contextlib import contextmanager
import hashlib
import importlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import verify_tra175_max_logits as verify


HERE = Path(__file__).resolve().parent
MANIFEST = json.loads((HERE / 'manifest.json').read_text())
BASE = MANIFEST['baseline']
LANES = next((parent / '_lanes' for parent in HERE.parents if (parent / '_lanes').is_dir()), HERE.parent)
LANES = Path(os.environ.get('TRA175_LANES_DIR', LANES))


def _load_fp4_workspace():
    explicit = os.environ.get('TRA175_FP4_WORKSPACE_PATH')
    relative = 'adapter_extension/src/hcu_vllm_das/fp4_workspace.py'
    merged = HERE / 'vllm-hcu' / relative
    if explicit or merged.is_file():
        path = Path(explicit) if explicit else merged
        source = path.read_bytes()
    elif (Path(BASE['worktree']) / 'vllm-hcu').is_dir():
        path = BASE['vllm-hcu'] + ':' + relative
        source = subprocess.check_output(['git', '-C', str(Path(BASE['worktree']) / 'vllm-hcu'), 'show', path])
        if hashlib.sha256(source).hexdigest() != BASE['fp4_workspace_sha256']:
            raise AssertionError('unexpected Delivery workspace source')
    else:
        return importlib.import_module('hcu_vllm_das.fp4_workspace')
    module = SimpleNamespace()
    exec(compile(source, str(path), 'exec', dont_inherit=True), vars(module))
    return module


@contextmanager
def _cpu_overlay(root, *, wrong_owner=False):
    """Load actual lane leaves over regular packages, stubbing only heavy dependencies."""
    with TemporaryDirectory() as tmp, patch.dict(sys.modules), patch.object(sys, 'path', sys.path.copy()):
        for name in list(sys.modules):
            if name.split('.')[0] in ('hcu_adapter', 'hcu_vllm_das'):
                del sys.modules[name]
        for name in verify.RUNTIME_MODULES:
            parent = Path(tmp)
            for part in name.split('.')[:-1]:
                parent /= part
                parent.mkdir(exist_ok=True)
                (parent / '__init__.py').touch()
            (parent / (name.split('.')[-1] + '.py')).write_text('raise AssertionError("wrong wheel leaf")')
        sys.path.insert(0, tmp)
        torch = MagicMock()
        lang = SimpleNamespace(constexpr=int)
        triton = SimpleNamespace(language=lang, jit=lambda fn=None, **kw: fn or (lambda f: f))
        sys.modules.update({
            'torch': torch, 'triton': triton, 'triton.language': lang,
            'hcu_adapter.kernels.indexer_topk_post_triton': SimpleNamespace(_supported_device=None, finish_topk=None),
            'vllm.forward_context': SimpleNamespace(get_forward_context=None),
            'vllm.v1.attention.backends.mla.indexer': SimpleNamespace(DeepseekV32IndexerMetadata=object),
            'hcu_vllm_das.adapter_api': SimpleNamespace(optional_adapter_module=None),
            'hcu_vllm_das.dsa_prefill_pages': SimpleNamespace(active_prefill_pages=None),
            'hcu_vllm_das.fp4_workspace': _load_fp4_workspace(),
        })
        argv = ['verify', '--lane-dir', str(root)]
        if wrong_owner:
            sys.modules['hcu_vllm_das.v41_indexer'] = SimpleNamespace(_impl=object())
        else:
            argv.append('--skip-vllm')
        with patch.object(sys, 'argv', argv):
            args = verify.parse_args()
        report = verify._bind_modules(args)
        yield report, sys.modules['hcu_adapter.kernels.indexer_prefill_wide_topk_triton'], torch


class Tra175MaxLogitsCpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ws = _load_fp4_workspace()

    def test_prefill_chunk_rows_across_widths_and_budgets(self):
        expected_rows = {
            32768: {32: 256, 64: 512, 128: 1024, 256: 2048, 512: 4096},
            65536: {32: 128, 64: 256, 128: 512, 256: 1024, 512: 2048},
            131072: {32: 64, 64: 128, 128: 256, 256: 512, 512: 1024},
            222690: {32: 37, 64: 75, 128: 150, 256: 301, 512: 602},
            222692: {32: 37, 64: 75, 128: 150, 256: 301, 512: 602},
            262144: {32: 32, 64: 64, 128: 128, 256: 256, 512: 512},
            524288: {32: 16, 64: 32, 128: 64, 256: 128, 512: 256},
        }
        for width, mb_map in expected_rows.items():
            for mb, want in mb_map.items():
                got = self.ws.prefill_chunk_rows(524288, width, mb * 1024**2, widen_short_prefill=False)
                self.assertEqual(got, want, f'width={width} mb={mb}')
                aligned_w = (width + 3) // 4 * 4
                self.assertLessEqual(got * aligned_w * 4, mb * 1024**2)

        # Short floor=32768 holds for small widths when widen_short_prefill=False,
        # while widen_short_prefill=True only widens live_width <= 2048 up to 2048 rows.
        self.assertEqual(self.ws.prefill_chunk_rows(524288, 0, 128 * 1024**2, widen_short_prefill=False), 1024)
        self.assertEqual(self.ws.prefill_chunk_rows(524288, 1024, 128 * 1024**2, widen_short_prefill=True), 2048)
        self.assertEqual(self.ws.prefill_chunk_rows(524288, 4096, 128 * 1024**2, widen_short_prefill=True), 1024)

    def test_workspace_bytes_kv_budget_impact_32_64_128_256_512(self):
        # Case 1: Projected 160 P (PCP=8, pcp_shard_decode_requests=True -> decode_rows=32*6=192,
        # bounded_prefill_rows total_seq_lens=3*1024**2, ratio-1 524288/page64).
        common_pcp8 = dict(
            max_model_len=524288,
            query_rows=4096,
            total_seq_lens=3 * 1024**2,
            topk_tokens=512,
            num_query_heads=32,
            physical_page_size=64,
            widen_short_prefill=False,
            decode_rows=192,
            decode_group_rows=6,
            persistent_staging=False,
            fused_staging=False,
        )
        exact_pcp8 = {
            32: 341_835_776,
            64: 440_401_920,
            128: 637_534_208,
            256: 1_031_798_784,
            512: 1_820_327_936,
        }
        for mb, want in exact_pcp8.items():
            got = self.ws.workspace_bytes(max_logits_bytes=mb * 1024**2, **common_pcp8)
            self.assertEqual(got, want, f'pcp8 ratio-1 mb={mb}')
        self.assertEqual(exact_pcp8[128] - exact_pcp8[32], 282 * 1024**2)
        self.assertEqual(exact_pcp8[256] - exact_pcp8[32], 658 * 1024**2)

        # Case 2: Ratio-2 layer (262144/page32, persistent+fused staging).
        common_r2 = dict(
            common_pcp8,
            max_model_len=262144,
            physical_page_size=32,
            persistent_staging=True,
            fused_staging=True,
        )
        self.assertEqual(self.ws.workspace_bytes(max_logits_bytes=32 * 1024**2, **common_r2), 339_738_624)
        self.assertEqual(self.ws.workspace_bytes(max_logits_bytes=128 * 1024**2, **common_r2), 635_437_056)
        self.assertEqual(self.ws.workspace_bytes(max_logits_bytes=256 * 1024**2, **common_r2), 1_029_701_632)

        # Case 3: Unsharded decode_rows=1536, total_seq_lens=628K (decode leads at 32/64, prefill at >=128).
        prompt_case = dict(
            common_pcp8,
            total_seq_lens=628 * 1024,
            decode_rows=1536,
        )
        exact_prompt = {
            32: 166_920_192,
            64: 250_806_272,
            128: 447_332_352,
            256: 841_596_928,
            512: 1_630_126_080,
        }
        for mb, want in exact_prompt.items():
            self.assertEqual(self.ws.workspace_bytes(max_logits_bytes=mb * 1024**2, **prompt_case), want)

        # Conditional 160 P P=0.90 fixed-layout KV margin check from tra168/tra169 logs (bottleneck rank PCP4):
        # Requested KV post-1.25GiB margin ~ 9,491,772,404 B (8.84 GiB); 13.00x pools = 9,095,630,848 B.
        pcp4_budget_bytes = 10_676_663_092 + 150 * 1024**2 - 1280 * 1024**2
        pools_13x_bytes = 9_095_630_848
        spare_bytes = pcp4_budget_bytes - pools_13x_bytes
        delta_128 = exact_pcp8[128] - exact_pcp8[32]
        delta_256 = exact_pcp8[256] - exact_pcp8[32]
        self.assertLess(delta_128, spare_bytes)
        self.assertGreater(delta_256, spare_bytes)

    def test_chunk_loop_equivalence_across_budgets(self):
        # Verify chunk slicing covers [0, mq) cleanly and produces identical rowwise TopK
        # across MAX_LOGITS_MB = 32, 64, 128, 256 including uneven widths and rows=1 tails.
        for mq, width, num_cols_sim in ((4096, 222690, 640), (257, 131072, 640)):
            prefill_width = (width + 3) // 4 * 4
            rng = random.Random(17501 + mq + width)
            row_keys = [[rng.random() for _ in range(num_cols_sim)] for _ in range(mq)]

            def run_budget(mb: int):
                chunk_rows = self.ws.prefill_chunk_rows(524288, prefill_width, mb * 1024**2)
                visited = []
                out = []
                for start in range(0, mq, chunk_rows):
                    end = min(mq, start + chunk_rows)
                    self.assertLessEqual((end - start) * prefill_width * 4, mb * 1024**2)
                    visited.extend(range(start, end))
                    for r in range(start, end):
                        # Mirror per-row Top512 selection (value desc, smaller col on tie).
                        top = sorted(range(num_cols_sim), key=lambda c, rr=r: (-row_keys[rr][c], c))[:512]
                        out.append(top)
                self.assertEqual(visited, list(range(mq)))
                return out

            ref = run_budget(32)
            for mb in (64, 128, 256):
                self.assertEqual(run_budget(mb), ref, f'mq={mq} width={width} mb={mb}')

    def test_int32_bounds_and_wide_topk_routing_safety(self):
        with _cpu_overlay(LANES / 'TRA-169_v3'):
            split_plan = sys.modules['hcu_adapter.kernels.indexer_topk_lightop']._split_topk_plan
        # Verify kernel int32 index & CTA bounds hold across widths 32772..524288 and MB 32..512.
        for width in (32772, 65536, 98304, 131072, 222690, 222692, 262144, 524288):
            for mb in (32, 64, 128, 256, 512):
                rows = self.ws.prefill_chunk_rows(524288, width, mb * 1024**2)
                self.assertGreaterEqual(rows, 1)
                self.assertLessEqual(rows, 262143)  # fp8_fp4_mqa_logits.cu H=32 limit
                splits, chunk_w = split_plan(rows, width)
                subrows = rows * splits
                self.assertGreater(chunk_w, 4096)
                self.assertLessEqual(chunk_w, 32768)
                self.assertLessEqual(subrows, (2**31 - 1) // 512)
                self.assertLess(subrows * chunk_w, 2**31)

    def test_staged_artifacts_syntax_and_patch_contract(self):
        here = Path(__file__).resolve().parent
        verify_py = here / 'verify_tra175_max_logits.py'
        self.assertTrue(verify_py.is_file(), f'Missing {verify_py}')
        ast.parse(verify_py.read_text(encoding='utf-8'))

        patch_file = here / 'wheel_p_max_logits.patch'
        self.assertTrue(patch_file.is_file(), f'Missing {patch_file}')
        patch_text = patch_file.read_text(encoding='utf-8')
        self.assertIn('-export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=32', patch_text)
        self.assertIn('+export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB="${AX_MAX_LOGITS_MB:-128}"', patch_text)


class OverlayTests(unittest.TestCase):
    def test_sparse_sources_and_preload_guard(self):
        for lane, hashes in MANIFEST['companion_sha256'].items():
            root = LANES / lane
            with self.subTest(lane=lane), _cpu_overlay(root) as (report, wide, _):
                self.assertEqual(len(report), 4)
                for name, relative in verify.RUNTIME_MODULES.items():
                    self.assertEqual(Path(report[name]['path']), (root / relative).resolve())
                    self.assertEqual(report[name]['sha256'], hashes[name])
                with self.assertRaisesRegex(RuntimeError, 'already loaded'):
                    verify._bind_modules(SimpleNamespace(lane_dir=root))
                self.assertIs(wide.select_topk_candidates,
                              sys.modules['hcu_adapter.kernels.indexer_topk_lightop'].select_topk_candidates)
        with patch.object(sys, 'argv', ['verify', '--tra169-dir', str(LANES / 'TRA-169_v4')]):
            self.assertEqual(verify._lane_root(verify.parse_args()), (LANES / 'TRA-169_v4').resolve())

    def test_wrong_plugin_owner_fails_before_sweep(self):
        with self.assertRaisesRegex(RuntimeError, 'Plugin _select'):
            with _cpu_overlay(LANES / 'TRA-169_v3', wrong_owner=True):
                self.fail('unexpectedly accepted a foreign Adapter binding')

    def test_missing_changed_and_mixed_sources_fail_closed(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = LANES / 'TRA-169_v4'
            for relative in (*verify.RUNTIME_MODULES.values(), 'ready.sha256'):
                (root / relative).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source / relative, root / relative)
            for relative in verify.RUNTIME_MODULES.values():
                path = root / relative
                original = path.read_bytes()
                path.unlink()
                with self.assertRaises(FileNotFoundError):
                    verify._checked_inputs(root)
                path.write_bytes(original + b'# changed')
                with self.assertRaisesRegex(ValueError, 'SHA256'):
                    verify._checked_inputs(root)
                path.write_bytes(original)
            ready = root / 'ready.sha256'
            ready.write_text(ready.read_text() * 2)
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                verify._checked_inputs(root)
            ready.unlink()
            for name, relative in verify.RUNTIME_MODULES.items():
                parent = (root / relative).parent
                for _ in name.split('.')[:-1]:
                    (parent / '__init__.py').touch()
                    parent = parent.parent
            with _cpu_overlay(root) as (report, _, _):
                self.assertEqual(len(report), 4)
            relative = verify.RUNTIME_MODULES['hcu_vllm_das.fp4_indexer_lightop']
            shutil.copyfile(LANES / 'TRA-169_v3' / relative, root / relative)
            with self.assertRaisesRegex(ValueError, 'unrecognized'):
                verify._checked_inputs(root)


class _Array:
    """Small CPU stand-in for the indexing and gather operations used by parity."""
    def __init__(self, data):
        self.data = data
        self.shape = (len(data), len(data[0])) if isinstance(data[0], list) else (len(data),)

    def __getitem__(self, index):
        if isinstance(index, list):
            return _Array([self.data[i] for i in index])
        return _Array(self.data[index])

    def __sub__(self, other):
        return _Array([a - b for a, b in zip(self.data, other.data, strict=True)])

    def tolist(self):
        return self.data

    def contiguous(self):
        return self

    def long(self):
        return self

    def clamp_min(self, minimum):
        return _Array([[max(minimum, i) for i in row] for row in self.data])

    def gather(self, dim, indices):
        if dim != 1:
            raise AssertionError('expected column gather')
        return _Array([[row[i] for i in cols] for row, cols in zip(self.data, indices.data, strict=True)])


class ParityTests(unittest.TestCase):
    def setUp(self):
        self.rows = 9
        self.ref = [list(range(512)) for _ in range(self.rows)]
        self.got = [row[:-1] + [512] for row in self.ref]
        self.scores = [[1.0] * 520 for _ in self.ref]
        self.batches = []

    def check(self, allow=True):
        def recompute(query, kv, weights, ks, ke, clean, width):
            rows = query[0].tolist()
            self.batches.append(rows)
            return _Array([self.scores[row] for row in rows])
        ids = _Array(list(range(self.rows)))
        return verify._check_parity(
            _Array(self.got), _Array(self.ref), q_bf16=ids, k_data=None, k_scale=None,
            weights=ids, ks=_Array([7] * self.rows), ke=_Array([520] * self.rows),
            prefill_width=520, fp8_fp4_mqa_logits=recompute, label='cpu', allow_exact_ties=allow,
        )

    def test_all_rows_and_strict_mode(self):
        with self.assertRaisesRegex(AssertionError, 'parity mismatch'):
            self.check(False)
        self.assertEqual(self.batches, [])
        self.assertEqual(self.check()['mismatch_rows'], 9)
        self.assertEqual(self.batches, [[0, 1, 2, 3], [4, 5, 6, 7], [8]])
        self.got = self.ref
        self.assertEqual(self.check(False)['mismatch_elems'], 0)

    def test_fifth_row_lower_score_and_last_row_signed_zero(self):
        self.scores[4][512] = 0.5
        with self.assertRaisesRegex(AssertionError, 'non-tie row=4'):
            self.check()
        self.scores[4][512] = 1.0
        self.scores[-1][511:513] = [0.0, -0.0]
        with self.assertRaisesRegex(AssertionError, 'non-tie row=8'):
            self.check()
        self.scores[-1][511:513] = [float('nan')] * 2
        with self.assertRaisesRegex(AssertionError, 'non-tie row=8'):
            self.check()

    def test_invalid_duplicate_padding_and_reference(self):
        for invalid in (-2, -1, 0, 513, 520):
            self.got[-1][-1] = invalid
            with self.assertRaisesRegex(AssertionError, 'invalid.*row=8'):
                self.check()
        self.got = self.ref
        self.ref[-1][-1] = 0
        with self.assertRaisesRegex(AssertionError, 'reference.*row=8'):
            self.check()
        verify._validate_indices([0, 1, -1, -1], 2, 'short', 0)
        with self.assertRaises(AssertionError):
            verify._validate_indices([0, -1, 1, -1], 2, 'short', 0)


class RouteTests(unittest.TestCase):
    def run_chunks(self, wide, torch, mq, width, chunk_rows, *, split=True, single=True,
                   finish=True, native=True):
        # Exercise the real chunk loop and TRA-169 Python selector. Only tensor/kernel work is stubbed.
        ids = _Array(list(range(mq)))
        ids.device = 'cpu'
        out, ke = MagicMock(), MagicMock()

        def tensor(block, *dims):
            value = MagicMock(shape=(block.stop - block.start, *dims), device='cpu', dtype=torch.int32)
            value.is_neg.return_value = False
            value.is_contiguous.return_value = True
            return value

        def ends(block):
            value = MagicMock()
            value.__sub__.return_value.contiguous.return_value = tensor(block)
            return value

        def mqa(query, *args):
            logits = MagicMock(ndim=2, shape=(query[0].shape[0], width), device='cpu')
            logits.gather.return_value.masked_fill_.return_value.sort.return_value = (object(), object())
            logits.topk.return_value = (object(), object())
            return logits

        out.__getitem__.side_effect = lambda block: tensor(block, 512)
        ke.__getitem__.side_effect = ends
        torch.empty.return_value.__lt__.return_value = False
        torch.arange.return_value.__getitem__.return_value.__ge__.return_value = True
        providers = dict(select_split_topk_candidates=MagicMock(return_value=MagicMock() if split else None),
                         select_topk_candidates=MagicMock(return_value=MagicMock() if single else None),
                         _merge_split_topk=MagicMock(), _unsorted_indices=MagicMock(),
                         finish_topk=MagicMock(return_value=object() if finish else None))
        with patch.multiple(wide, **providers), verify._observe_wide(wide) as routes:
            chunks, *_ = verify._run_chunked_fp4_pass(
                ids, None, None, ids, ids, ke, out, prefill_width=width, chunk_rows=chunk_rows,
                fp8_fp4_mqa_logits=mqa, wide_mod=wide, routes=routes,
                select_topk=MagicMock(return_value=object() if native else None), finish_topk=MagicMock(),
            )
        self.assertEqual(len(routes), chunks)
        return verify._route_summary(routes, mq, chunk_rows, width)

    def test_boundaries_rejections_and_true_fallbacks(self):
        with _cpu_overlay(LANES / 'TRA-169_v4') as (_, wide, torch):
            cases = [(1, 98304, {}, 'select_topk'), (2, 98304, {}, 'split_k'),
                     (84, 98304, {}, 'split_k'), (85, 98304, {}, '1_stage'),
                     (85, 98308, {}, 'split_k'), (84, 98304, {'split': False}, '1_stage'),
                     (84, 98304, {'split': False, 'single': False}, 'select_topk'),
                     (84, 98304, {'finish': False}, 'select_topk'),
                     (84, 98304, {'finish': False, 'native': False}, 'torch'),
                     (1, 98304, {'native': False}, 'torch')]
            for rows, width, kwargs, want in cases:
                with self.subTest(rows=rows, width=width, kwargs=kwargs):
                    result = self.run_chunks(wide, torch, rows, width, rows, **kwargs)
                    self.assertEqual(result['route_counts'][want], 1)
                    self.assertEqual(result['chunk_routes'][0]['route'], want)

    def test_gate_shapes_on_both_companions(self):
        workspace = _load_fp4_workspace()
        for lane in MANIFEST['companion_sha256']:
            with _cpu_overlay(LANES / lane) as (_, wide, torch):
                for width, route, count in ((65536, '1_stage', 1), (222690, 'split_k', 4),
                                            (524288, 'split_k', 8)):
                    aligned = (width + 3) // 4 * 4
                    capacity = workspace.prefill_chunk_rows(524288, aligned, 128 * 1024**2)
                    result = self.run_chunks(wide, torch, 512, aligned, capacity)
                    self.assertEqual(result['route_counts'][route], count, (lane, width))

    def test_mixed_tail_and_profiler_counts(self):
        capacity = _load_fp4_workspace().prefill_chunk_rows(524288, 98304, 128 * 1024**2)
        self.assertEqual(capacity, 341)
        with _cpu_overlay(LANES / 'TRA-169_v3') as (_, wide, torch):
            summary = self.run_chunks(wide, torch, 4096, 98304, capacity)
        self.assertEqual(summary['route_counts'], {'1_stage': 12, 'split_k': 1, 'select_topk': 0, 'torch': 0})
        self.assertEqual([r['rows'] for r in summary['chunk_routes']], [341] * 12 + [4])
        events = [SimpleNamespace(key=name, count=n) for name, n in (
            ('bf16_fp4', 13), ('_unsorted_indices', 12), ('_split_live_scores', 1), ('_merge_split_topk', 1))]
        verify._check_profile(events, summary)
        for i in range(len(events)):
            with self.assertRaises(AssertionError):
                verify._check_profile(events[:i] + events[i + 1:], summary)
        with self.assertRaises(AssertionError):
            verify._check_profile(events + [SimpleNamespace(key='mbtopk', count=1)], summary)
        events[-1].count = 2
        with self.assertRaises(AssertionError):
            verify._check_profile(events, summary)


class ColdstartTests(unittest.TestCase):
    def check_p_script(self, target):
        switch = MANIFEST['env_switch']
        self.assertEqual(hashlib.sha256(target.read_bytes()).hexdigest(), switch['sha256'],
                         f'P script drift after coldstart generation: {target}')

    def test_final_p_script_digest(self):
        default = HERE / MANIFEST['env_switch']['targets'][0]
        self.check_p_script(Path(os.environ.get('TRA175_WHEEL_P_PATH', default)))

    def test_standalone_patch_regeneration_and_final_hash(self):
        switch = MANIFEST['env_switch']
        raw = (LANES / switch['source']).read_bytes()
        final = (HERE / switch['targets'][0]).read_bytes()
        diff = HERE / switch['patch_file']
        self.assertEqual(hashlib.sha256(raw).hexdigest(), switch['base_sha256'])
        self.assertEqual(hashlib.sha256(diff.read_bytes()).hexdigest(), switch['patch_sha256'])
        self.assertEqual(hashlib.sha256(final).hexdigest(), switch['sha256'])
        self.assertNotEqual(raw, final)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'wheel_p.sh'
            for tool in (['git', 'apply'], ['patch', '--batch', '--fuzz=0', '-p1', '-i']):
                path.write_bytes(raw)
                subprocess.run([*tool, str(diff)], check=True, cwd=tmp)
                self.assertEqual(path.read_bytes(), final)
                subprocess.run(['bash', '-n', path], check=True)
            path.write_bytes(raw)
            with self.assertRaisesRegex(AssertionError, 'P script drift'):
                self.check_p_script(path)

    def test_effective_launch_args_without_service(self):
        script = (HERE / 'coldstart/wheel_p.sh').read_text()
        self.assertEqual(script.count('export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB='), 1)
        # Run just the export/NUMA block. Expand P CLI arguments as Bash positional parameters.
        exports = script[script.index('export HCU_ADAPTER_HOST'):script.index("spec='")]
        args = script[script.index('--tensor-parallel-size'):script.index('  2>&1 | tee')]
        probe = ('set -euo pipefail\n' + exports + 'set -- ' + args.rstrip().removesuffix(chr(92))
                 + '\necho "$OMP_NUM_THREADS $AX_TRA158_WAIT_S $VLLM_SPARSE_INDEXER_MAX_LOGITS_MB"\n'
                 + 'printf "%s\\n" "$@"')
        self.assertNotIn('vllm serve', probe)
        env = {key: str(value) for key, value in MANIFEST['p04_external_env'].items()}
        env.update(PD_DEEPEP_BUFFER_MB='512', PD_BOOTSTRAP_PORT='1', PD_MAX_NUM_SEQS='256',
                   spec='{}', engram='{}', extra='{}', kv='{}', VLLM_SPARSE_INDEXER_MAX_LOGITS_MB='32')
        for override, expected in ((None, 128), ('', 128), ('32', 32), ('64', 64), ('128', 128), ('256', 256)):
            with self.subTest(override=override):
                if override is not None:
                    env['AX_MAX_LOGITS_MB'] = override
                log, effective, *cli = subprocess.check_output(['/bin/bash', '-c', probe], env=env, text=True).splitlines()
                self.assertIn(f'VLLM_SPARSE_INDEXER_MAX_LOGITS_MB={expected} MiB', log)
                self.assertEqual(effective, f'1 90 {expected}')
                for flag, value in (('--gpu-memory-utilization', '0.90'), ('--max-model-len', '524288'),
                                    ('--max-num-batched-tokens', '32768'), ('--prefill-context-parallel-size', '8')):
                    self.assertEqual(cli[cli.index(flag) + 1], value)
                self.assertIn('--numa-bind', cli)
                start = cli.index('--numa-bind-nodes') + 1
                self.assertEqual(cli[start:start + 8], ['0'] * 4 + ['1'] * 4)
                self.assertIn('--numa-bind-cpus', cli)
        env.update(AX_MAX_LOGITS_MB='32', AX_NUMA_BIND='0', AX_OMP_THREADS='2', AX_TRA158_WAIT_S='0')
        _, effective, *cli = subprocess.check_output(['/bin/bash', '-c', probe], env=env, text=True).splitlines()
        self.assertEqual(effective, '2 0 32')
        self.assertNotIn('--numa-bind', cli)


if __name__ == '__main__':
    unittest.main()
