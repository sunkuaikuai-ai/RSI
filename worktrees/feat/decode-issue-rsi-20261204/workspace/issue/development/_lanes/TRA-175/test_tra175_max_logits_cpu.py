#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU unit & contract tests for TRA-175 (VLLM_SPARSE_INDEXER_MAX_LOGITS_MB)."""
from __future__ import annotations

import ast
import importlib
import importlib.util
import os
from pathlib import Path
import random
import unittest


_DEFAULT_DELIV_FP4_WORKSPACE = Path(
    '/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/'
    'worktrees/feat/dsv41-agentx-delivery-20261213/vllm-hcu/adapter_extension/src/'
    'hcu_vllm_das/fp4_workspace.py'
)


def _load_fp4_workspace():
    env_path = os.environ.get('TRA175_FP4_WORKSPACE_PATH')
    if env_path:
        path = Path(env_path)
    elif _DEFAULT_DELIV_FP4_WORKSPACE.is_file():
        path = _DEFAULT_DELIV_FP4_WORKSPACE
    else:
        return importlib.import_module('hcu_vllm_das.fp4_workspace')
    spec = importlib.util.spec_from_file_location('hcu_vllm_das_fp4_workspace_ref', path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _split_topk_plan(rows: int, width: int) -> tuple[int, int]:
    """Exact mirror of TRA-169_v3 indexer_topk_lightop._split_topk_plan."""
    splits = (width + 32767) // 32768
    while rows * splits < 32 and splits * 2 <= 16:
        cand_splits = splits * 2
        cand_w = ((width + cand_splits - 1) // cand_splits + 4095) // 4096 * 4096
        if cand_w < 8192 or cand_splits * cand_w > width + max(8192, width // 4):
            break
        splits = cand_splits
    chunk_w = ((width + splits - 1) // splits + 4095) // 4096 * 4096
    while chunk_w > 32768:
        splits += 1
        chunk_w = ((width + splits - 1) // splits + 4095) // 4096 * 4096
    return splits, chunk_w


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
        # Case 1: Actual 160 P (PCP=8, pcp_shard_decode_requests=True -> decode_rows=32*6=192,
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

        # 160 P P=0.90 worst-case KV160 margin check from tra168/tra169 logs (bottleneck rank PCP4):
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
        # Verify kernel int32 index & CTA bounds hold across widths 32772..524288 and MB 32..512.
        for width in (32772, 65536, 98304, 131072, 222690, 222692, 262144, 524288):
            for mb in (32, 64, 128, 256, 512):
                rows = self.ws.prefill_chunk_rows(524288, width, mb * 1024**2)
                self.assertGreaterEqual(rows, 1)
                self.assertLessEqual(rows, 262143)  # fp8_fp4_mqa_logits.cu H=32 limit
                splits, chunk_w = _split_topk_plan(rows, width)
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


if __name__ == '__main__':
    unittest.main()
