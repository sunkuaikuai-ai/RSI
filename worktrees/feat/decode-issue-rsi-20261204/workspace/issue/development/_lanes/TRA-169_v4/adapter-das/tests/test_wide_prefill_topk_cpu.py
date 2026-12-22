# SPDX-License-Identifier: Apache-2.0
"""CPU contract and IEEE-754 numerical model checks for TRA-169 wide prefill TopK."""
import ast
import math
from pathlib import Path
import struct
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
WIDE_TOPK = ROOT / 'hcu_adapter/kernels/indexer_prefill_wide_topk_triton.py'
LIGHTOP_TOPK = ROOT / 'hcu_adapter/kernels/indexer_topk_lightop.py'
FP8_INDEXER = ROOT / 'hcu_adapter/features/dsv41/v41_fp8_indexer.py'


def _f32_bits(value: float) -> int:
    return struct.unpack('<I', struct.pack('<f', value))[0]


def _bits_f32(bits: int) -> float:
    return struct.unpack('<f', struct.pack('<I', bits & 0xffffffff))[0]


def _radix_key_ref(value: float) -> int:
    bits = _f32_bits(value)
    if (bits & 0x7fffffff) > 0x7f800000:
        return 0xffffffff
    return (~bits & 0xffffffff) if (bits & 0x80000000) else (bits ^ 0x80000000)


def _live_score_map(value: float) -> float:
    bits = _f32_bits(value)
    negative = (bits & 0x80000000) != 0
    zero = (bits & 0x7fffffff) == 0
    nan = (bits & 0x7fffffff) > 0x7f800000
    if nan:
        mapped = 0x7f800000
    elif zero:
        mapped = 0x80000000
    elif negative:
        mapped = bits
    else:
        mapped = bits - 1
    return _bits_f32(mapped)


def _fast_key_ref(value: float) -> int:
    bits = _f32_bits(value)
    return (~bits & 0xffffffff) if (bits & 0x80000000) else (bits | 0x80000000)


def _mbtopk_reference(row, start, end, k=512):
    """Exact PyTorch ROCm multiblock topk (rows >= 2) + finish_topk reference."""
    valid = [(i, v) for i, v in enumerate(row) if v != -float('inf')]
    # Selection threshold uses FP32 radix order (NaN > +inf > finite > +0 > -0 > neg, ties by col asc).
    valid.sort(key=lambda item: (-_radix_key_ref(item[1]), item[0]))
    chosen = valid[:k]
    if chosen and not (len(chosen) == k and _radix_key_ref(chosen[-1][1]) in (0x80000000, 0x7fffffff)):
        # Final sort in mbtopk treats +0.0 == -0.0 numerically and breaks equal-score ties by col asc.
        chosen.sort(key=lambda item: (0 if math.isnan(item[1]) else 1,
                                      0.0 if math.isnan(item[1]) else -item[1],
                                      item[0]))
    if end - start <= k:
        indices = sorted(i - start for i, _ in chosen)
    else:
        indices = [i - start for i, _ in chosen]
    return indices + [-1] * (k - len(indices))


def _model_select_wide_prefill(row, start, end, *, bounded=True, k=512):
    """Exact bit-level simulation of _topk_live_scores -> ragged1024 -> _unsorted_indices -> finish_topk."""
    width = len(row)
    scan_end = max(0, min(end, width)) if bounded else width

    # Step 1: _topk_live_scores + LightOp topk_transform_ragged_v2(k=1024).
    # Native selection sees mapped scores on [0, scan_end) and distinguishes +0 > -0,
    # while original +0/-0 both map to -0 (0x80000000) and NaNs map to +inf (0x7f800000).
    # Adversarially pick HIGHER indices first on equal mapped keys to stress _unsorted_indices.
    native_pool = []
    for col in range(scan_end):
        mapped_bits = _f32_bits(_live_score_map(row[col]))
        native_rank = (~mapped_bits & 0xffffffff) if (mapped_bits & 0x80000000) else (mapped_bits ^ 0x80000000)
        native_pool.append((native_rank, col))
    native_pool.sort(key=lambda item: (-item[0], -item[1]))
    candidates = [col for _, col in native_pool[:1024]]
    candidates.extend([-1] * (1024 - len(candidates)))

    # Step 2: _unsorted_indices kernel model.
    pairs = []
    for idx in candidates:
        if 0 <= idx < scan_end and row[idx] != -float('inf'):
            pairs.append(((_radix_key_ref(row[idx]) << 32) | (0xffffffff - idx), idx))
        else:
            pairs.append((0, -1))
    pairs.sort(key=lambda item: item[0], reverse=True)
    keys = [p[0] >> 32 for p in pairs]
    sources = [(0xffffffff - (p[0] & 0xffffffff)) if p[0] != 0 else -1 for p in pairs]
    cutoff = keys[511]
    last = keys[1023]
    zero_cutoff = cutoff in (0x80000000, 0x7fffffff)
    truncated_ties = (cutoff == last) and (last != 0)
    strict_count = sum(1 for lane in range(512) if keys[lane] > cutoff)
    group = []
    for lane in range(1024):
        if lane < 512 and keys[lane] > cutoff:
            group.append(sources[lane] & 0xffffffff)
        elif lane < 512 and pairs[lane][0] != 0:
            group.append((1 << 32) | (sources[lane] & 0xffffffff))
        else:
            group.append(0xffffffffffffffff)
    grouped = sorted(group)
    direct_count = 0 if zero_cutoff else (strict_count if truncated_ties else 512)

    out_idx = [-1] * 512
    for lane in range(direct_count):
        out_idx[lane] = -1 if grouped[lane] == 0xffffffffffffffff else (grouped[lane] & 0xffffffff)
    if zero_cutoff:
        nonnegative = sum(1 for col in range(scan_end) if _radix_key_ref(row[col]) >= 0x80000000)
        new_cutoff = 0x80000000 if nonnegative >= 512 else 0x7fffffff
        bigger = [col for col in range(scan_end) if _radix_key_ref(row[col]) > new_cutoff]
        equal = [col for col in range(scan_end) if _radix_key_ref(row[col]) == new_cutoff]
        combined = (bigger + equal)[:512]
        out_idx[:len(combined)] = combined
    elif truncated_ties:
        next_pos = strict_count
        for col in range(scan_end):
            if _radix_key_ref(row[col]) == cutoff:
                out_idx[next_pos] = col
                next_pos += 1
                if next_pos >= 512:
                    break

    # Step 3: Python stable sort by score descending + finish_topk.
    gathered = [(row[i] if i >= 0 else -float('inf'), i) for i in out_idx]
    # Note: torch.sort(descending=True, stable=True) puts NaN first, preserves order for ties (+0/-0).
    gathered.sort(key=lambda item: (0 if math.isnan(item[0]) else 1, 0.0 if math.isnan(item[0]) else -item[0]))
    if end - start <= k:
        valid_sorted = sorted(i - start for v, i in gathered if v != -float('inf'))
        return valid_sorted + [-1] * (k - len(valid_sorted))
    return [(i - start if v != -float('inf') else -1) for v, i in gathered]


def _model_select_split_wide_prefill(
    row, start, end, *, splits=4, bounded=True, k=512
):
    """Exact bit-level simulation of 2-Stage Split-K (_split_live_scores -> fast_topk512 -> _merge_split_topk)."""
    width = len(row)
    scan_end = max(0, min(end, width)) if bounded else width
    chunk_w = (width + splits - 1) // splits

    # Stage 1: per-chunk fast_topk512 (k=512) over [col_base, col_base + split_len)
    cand_global = []
    for s in range(splits):
        col_base = s * chunk_w
        split_len = max(0, min(scan_end - col_base, chunk_w))
        pool = []
        for local_col in range(split_len):
            gcol = col_base + local_col
            mapped = _live_score_map(row[gcol])
            # Adversarially pick higher local_col on exact fast_key tie to verify Stage-2 fallback safety.
            pool.append((_fast_key_ref(mapped), -local_col, gcol))
        pool.sort(key=lambda item: (-item[0], item[1]))
        chunk_ids = [item[2] for item in pool[:512]]
        chunk_ids.extend([-1] * (512 - len(chunk_ids)))
        cand_global.append(chunk_ids)

    # Stage 2: _merge_split_topk streaming merge
    acc = [(0, -1)] * 1024
    any_full = False
    any_full_zero_min = False
    max_full_min = 0
    for s in range(splits):
        chunk_valid = 0
        chunk_min_key = 0xffffffff
        pairs = list(acc[:512]) + [(0, -1)] * 512
        for j, idx in enumerate(cand_global[s]):
            if 0 <= idx < scan_end and row[idx] != -float('inf'):
                key = _radix_key_ref(row[idx])
                pair = ((key << 32) | (0xffffffff - idx), idx)
                chunk_valid += 1
                chunk_min_key = min(chunk_min_key, key)
            else:
                pair = (0, -1)
            pairs[512 + j] = pair
        is_full = chunk_valid == 512
        if is_full:
            any_full = True
            if chunk_min_key in (0x80000000, 0x7fffffff):
                any_full_zero_min = True
            max_full_min = max(max_full_min, chunk_min_key)
        pairs.sort(key=lambda item: item[0], reverse=True)
        acc = pairs[:512] + [(0, -1)] * 512

    keys = [p[0] >> 32 for p in acc[:512]]
    sources = [(0xffffffff - (p[0] & 0xffffffff)) if p[0] != 0 else -1 for p in acc[:512]]
    cutoff = keys[511]
    strict = [lane for lane in range(512) if keys[lane] > cutoff]
    strict_count = len(strict)
    group = []
    for lane in range(512):
        if keys[lane] > cutoff:
            group.append(sources[lane] & 0xffffffff)
        elif acc[lane][0] != 0:
            group.append((1 << 32) | (sources[lane] & 0xffffffff))
        else:
            group.append(0xffffffffffffffff)
    grouped = sorted(group)
    zero_cutoff = cutoff in (0x80000000, 0x7fffffff)
    zero_fallback = zero_cutoff or (cutoff < 0x80000000 and any_full_zero_min)
    truncated_ties = any_full and (max_full_min == cutoff) and (cutoff != 0)
    direct_count = 0 if zero_fallback else (strict_count if truncated_ties else 512)

    out_idx = [-1] * 512
    for lane in range(direct_count):
        out_idx[lane] = -1 if grouped[lane] == 0xffffffffffffffff else (grouped[lane] & 0xffffffff)
    if zero_fallback:
        nonnegative = sum(1 for col in range(scan_end) if _radix_key_ref(row[col]) >= 0x80000000)
        new_cutoff = 0x80000000 if nonnegative >= 512 else 0x7fffffff
        bigger = [col for col in range(scan_end) if _radix_key_ref(row[col]) > new_cutoff]
        equal = [col for col in range(scan_end) if _radix_key_ref(row[col]) == new_cutoff]
        combined = (bigger + equal)[:512]
        out_idx[:len(combined)] = combined
    elif truncated_ties:
        next_pos = strict_count
        for col in range(scan_end):
            if _radix_key_ref(row[col]) == cutoff:
                out_idx[next_pos] = col
                next_pos += 1
                if next_pos >= 512:
                    break

    gathered = [(row[i] if i >= 0 else -float('inf'), i) for i in out_idx]
    gathered.sort(key=lambda item: (0 if math.isnan(item[0]) else 1, 0.0 if math.isnan(item[0]) else -item[0]))
    if end - start <= k:
        valid_sorted = sorted(i - start for v, i in gathered if v != -float('inf'))
        return valid_sorted + [-1] * (k - len(valid_sorted))
    return [(i - start if v != -float('inf') else -1) for v, i in gathered]


class WidePrefillTopkContractTests(unittest.TestCase):
    def test_wide_topk_admits_rows_below_128_and_preserves_stable_order(self):
        src = WIDE_TOPK.read_text(encoding='utf-8')
        tree = ast.parse(src)
        funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        fn = funcs['select_wide_prefill_topk']
        fn_src = ast.get_source_segment(src, fn)
        self.assertNotIn('rows < 128', fn_src)
        self.assertIn('rows < 2', fn_src)
        self.assertIn('bounded=True', fn_src)
        self.assertIn('stable=True', fn_src)
        self.assertIn('lengths.device != logits.device', fn_src)
        self.assertIn('lengths.is_neg()', fn_src)
        self.assertIn('select_split_topk_candidates', fn_src)
        self.assertIn('_merge_split_topk', fn_src)
        self.assertIn('rows < 85 or width > 98304', fn_src)
        kernel_src = ast.get_source_segment(src, funcs['_unsorted_indices'])
        self.assertIn('grouped = tl.sort(group)', kernel_src)
        self.assertIn('tl.maximum(0, tl.load(lengths + row))', kernel_src)
        merge_src = ast.get_source_segment(src, funcs['_merge_split_topk'])
        self.assertIn('grouped = tl.sort(group)', merge_src)
        self.assertIn('any_full_zero_min', merge_src)
        self.assertIn('max_full_min == cutoff', merge_src)
        self.assertIn('tl.maximum(0, tl.load(lengths + row))', merge_src)

    def test_live_scores_grid_and_overflow_guard(self):
        src = LIGHTOP_TOPK.read_text(encoding='utf-8')
        tree = ast.parse(src)
        funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        cand_src = ast.get_source_segment(src, funcs['select_topk_candidates'])
        self.assertIn('rows * pitch >= 2**31', cand_src)
        self.assertIn('max(1, torch.cuda.get_device_properties', cand_src)
        split_cand_src = ast.get_source_segment(src, funcs['select_split_topk_candidates'])
        self.assertIn('subrows * chunk_w >= 2**31', split_cand_src)
        self.assertIn('_split_live_scores', split_cand_src)
        live_src = ast.get_source_segment(src, funcs['_topk_live_scores'])
        self.assertIn('tl.maximum(0,', live_src)

        ns = {}
        exec(compile(ast.Module(body=[funcs['_split_topk_plan']], type_ignores=[]), '<split-plan>', 'exec'), ns)
        split_plan = ns['_split_topk_plan']

        cdiv = lambda a, b: (a + b - 1) // b
        for sms in (64, 72, 80):
            for rows in (1, 2, 8, 16, 32, 64, 84, 85, 127, 128, 256):
                for width in (32772, 40960, 65536, 98304, 98308, 131072, 222692, 262144, 524288):
                    pitch = max(1024, cdiv(width, 4) * 4)
                    grid1 = min(cdiv(pitch, 4096), cdiv(sms, rows))
                    self.assertGreaterEqual(grid1, 1)
                    self.assertLess(rows * pitch, 2**31)
                    splits, chunk_w = split_plan(rows, width)
                    self.assertGreater(chunk_w, 4096)
                    self.assertLessEqual(chunk_w, 32768)
                    self.assertEqual(chunk_w % 4096, 0)
                    self.assertGreaterEqual(splits * chunk_w, width)
                    self.assertLess(rows * splits * chunk_w, 2**31)

    def test_fp8_local_topk_routes_unbounded_wide_rows_away_from_mbtopk(self):
        src = FP8_INDEXER.read_text(encoding='utf-8')
        self.assertIn('select_wide_prefill_topk(logits, starts, ends, wide, bounded=False)', src)

    def test_wide_fallback_reaches_torch_topk(self):
        # Run actual closure bodies and native admission up to the torch call.
        tree = ast.parse(FP8_INDEXER.read_text(encoding='utf-8'))
        functions = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
                     and node.name in ('_select', 'local_topk')]
        native_tree = ast.parse(LIGHTOP_TOPK.read_text(encoding='utf-8'))
        native = [node for node in native_tree.body if isinstance(node, ast.FunctionDef)
                  and node.name in ('select_topk', 'select_topk_candidates')]
        ns = {'_validate_candidates_inputs': lambda *args: True}
        exec(compile(ast.Module(body=functions + native, type_ignores=[]), '<dispatch>', 'exec'), ns)
        finished = object()
        post = Mock(return_value=finished)
        modules = {
            'hcu_adapter.kernels.indexer_topk_lightop': SimpleNamespace(select_topk=ns['select_topk']),
            'hcu_adapter.kernels.indexer_topk_post_triton': SimpleNamespace(finish_topk=post),
        }
        with patch.dict(sys.modules, modules):
            for rows, k in ((1, 512), (2, 1024), (64, 2048)):
                logits = Mock(shape=(rows, 524288), is_cuda=True)
                out = Mock(shape=(rows, k))
                ns['_select'](logits, 'starts', 'ends', out, None, 8, False)
                logits.topk.assert_called_once_with(k, dim=-1)
                post.assert_called_with(logits.topk.return_value.values, logits.topk.return_value.indices,
                                        'starts', 'ends', k, 524288)
                out.copy_.assert_called_once_with(finished)

    def test_lightop_scratch_encoding(self):
        tree = ast.parse(LIGHTOP_TOPK.read_text(encoding='utf-8'))
        funcs = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
        for name in ('_topk_native_scores', '_topk_live_scores', '_split_live_scores'):
            self.assertIn('_lightop_score_bits(value.to(tl.uint32, bitcast=True))', ast.unparse(funcs[name]))
        # Execute the Triton helper's integer expressions using scalar where.
        mapper = funcs['_lightop_score_bits']
        mapper.decorator_list = []
        ns = {'tl': SimpleNamespace(where=lambda condition, left, right: left if condition else right)}
        exec(compile(ast.Module(body=[mapper], type_ignores=[]), '<score-bits>', 'exec'), ns)
        bits = [0xff800000, 0xff7fffff, 0x80000001, 0x80000000, 0,
                1, 0x7f7fffff, 0x7f800000, 0x7fc00001, 0xffc00001]
        encoded = [ns['_lightop_score_bits'](b) for b in bits]
        self.assertEqual(encoded, [0xff800000, 0xff7fffff, 0x80000001, 0x80000000,
                                   0x80000000, 0, 0x7f7ffffe, 0x7f7fffff, 0x7f800000, 0x7f800000])
        self.assertFalse(any(math.isnan(_bits_f32(b)) for b in encoded))
        self.assertEqual(struct.unpack('<i', struct.pack('<I', bits[-1]))[0], -4194303)

    def test_split_nan_cutoffs_preserve_indices(self):
        for count in (1, 511, 512, 513, 1025):
            for start in (0, 2048 - count // 2):
                row = [-1.] * 4096
                row[-7:] = [_bits_f32(b) for b in (0x7f800000, 0x7f7fffff, 1, 0, 0x80000000,
                                                   0x80000001, 0xff800000)]
                for col in range(start, start + count):
                    row[col] = _bits_f32(0xffc00001 if col % 2 == 0 else 0x7fc00001)
                with self.subTest(count=count, start=start):
                    self.assertEqual(_model_select_split_wide_prefill(row, 0, len(row), splits=2),
                                     _mbtopk_reference(row, 0, len(row)))

    def test_p04_split_plans_and_device_rejection(self):
        tree = ast.parse(LIGHTOP_TOPK.read_text(encoding='utf-8'))
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                     and node.name in ('_split_topk_plan', 'select_split_topk_candidates',
                                       'select_topk_candidates')]
        supported = Mock(return_value=False)
        ns = {'_validate_candidates_inputs': lambda *args: True, '_supported_device': supported}
        exec(compile(ast.Module(body=functions, type_ignores=[]), '<admission>', 'exec'), ns)
        for width, expected in ((98308, (341, 4, 28672)), (131072, (256, 4, 32768)),
                                (222692, (150, 7, 32768)), (262144, (128, 8, 32768)),
                                (524288, (64, 16, 32768))):
            rows = 128 * 1024**2 // (4 * width)
            splits, chunk = ns['_split_topk_plan'](rows, width)
            self.assertEqual((rows, splits, chunk), expected)
            logits = SimpleNamespace(shape=(rows, width), device=SimpleNamespace(index=0))
            self.assertIsNone(ns['select_split_topk_candidates'](logits, None, None, valid_lengths=object()))
            self.assertIsNone(ns['select_topk_candidates'](logits, None, None, 1024, valid_lengths=object()))
        self.assertEqual(supported.call_count, 10)

    def test_max_logits_mb_32_memory_budget_invariant(self):
        # Under VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=32 (33,554,432 B), logits + scores <= 80 MiB transient.
        tree = ast.parse(LIGHTOP_TOPK.read_text(encoding='utf-8'))
        plan_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_split_topk_plan')
        ns = {}
        exec(compile(ast.Module(body=[plan_node], type_ignores=[]), '<split-plan>', 'exec'), ns)
        split_plan = ns['_split_topk_plan']

        budget_bytes = 32 * 1024 * 1024
        max_elems = budget_bytes // 4
        for width in (40960, 65536, 98304, 131072, 262144, 524288):
            rows = max(1, max_elems // width)
            logits_bytes = rows * width * 4
            scores_bytes = rows * ((width + 3) // 4 * 4) * 4
            splits, chunk_w = split_plan(rows, width)
            split_scores_bytes = rows * splits * chunk_w * 4
            fast_cand_bytes = rows * splits * 3072 * 8
            self.assertLessEqual(logits_bytes, budget_bytes)
            self.assertLessEqual(logits_bytes + scores_bytes, max_elems * 10)
            self.assertLessEqual(logits_bytes + split_scores_bytes + fast_cand_bytes, max_elems * 10)

    def test_exact_ieee_parity_across_adversarial_edge_cases(self):
        width = 2400
        min_sub = _bits_f32(0x00000001)
        neg_min_sub = _bits_f32(0x80000001)

        # 1. Mixed signed zero at cutoff (zero_cutoff=True)
        row_zeros = [-1.0] * width
        for i in range(0, 1200, 2):
            row_zeros[i] = -0.0
        for i in range(1, 300, 2):
            row_zeros[i] = 0.0
        row_zeros[5] = float('nan')
        row_zeros[7] = float('inf')
        row_zeros[9] = min_sub
        self.assertEqual(
            _model_select_wide_prefill(row_zeros, 0, width, bounded=True),
            _mbtopk_reference(row_zeros, 0, width),
        )

        # 2. Signed zeros strictly above cutoff (cutoff < -0.0, zero_cutoff=False):
        # -0.0 at lower indices must stay ahead of +0.0 at higher indices (matching mbtopk).
        row_above_zero = [-2.0] * width
        row_above_zero[10] = -0.0
        row_above_zero[20] = 0.0
        for i in range(25, 45):
            row_above_zero[i] = -0.0
        for i in range(50, 80):
            row_above_zero[i] = 0.0
        row_above_zero[90] = neg_min_sub
        for i in range(100, 700):
            row_above_zero[i] = -1.0
        self.assertEqual(
            _model_select_wide_prefill(row_above_zero, 0, width, bounded=True),
            _mbtopk_reference(row_above_zero, 0, width),
        )
        # Also test negative length clamping (no sync; bounded=True -> all -1).
        self.assertEqual(
            _model_select_wide_prefill(row_above_zero, 0, -500, bounded=True),
            [-1] * 512,
        )

        # 3. >1024 non-zero ties spanning cutoff (truncated_ties=True)
        row_ties = [0.25] * width
        for i in range(150):
            row_ties[i * 11] = 2.0
        for i in range(1300):
            row_ties[i] = 1.0 if row_ties[i] != 2.0 else 2.0
        self.assertEqual(
            _model_select_wide_prefill(row_ties, 0, width, bounded=True),
            _mbtopk_reference(row_ties, 0, width),
        )

        # 4. >1024 NaNs with distinct payloads
        row_nans = [1.0] * width
        for i in range(1200):
            row_nans[i] = _bits_f32(0x7fc00001 + (i % 17))
        self.assertEqual(
            _model_select_wide_prefill(row_nans, 0, width, bounded=True),
            _mbtopk_reference(row_nans, 0, width),
        )

        # 5. Short rows (<512) and starts > 0 and ends > width and -inf
        for start, end in [(0, 0), (0, 127), (0, 512), (97, 300), (97, width + 9)]:
            row_short = [-float('inf')] * width
            clamped_end = min(end, width)
            for col in range(start, clamped_end):
                row_short[col] = -float('inf') if col % 13 == 0 else float(col % 7)
            # Poison uninitialized tail when bounded=True
            poisoned = list(row_short)
            for col in range(clamped_end, width):
                poisoned[col] = float('nan')
            self.assertEqual(
                _model_select_wide_prefill(poisoned, start, end, bounded=True),
                _mbtopk_reference(row_short, start, end),
            )
            self.assertEqual(
                _model_select_wide_prefill(row_short, start, end, bounded=False),
                _mbtopk_reference(row_short, start, end),
            )

        # 6. bounded=False keeps whole-row finite entries past ends (matching torch.topk)
        row_unbounded = [float(i) for i in range(width)]
        self.assertEqual(
            _model_select_wide_prefill(row_unbounded, 10, 100, bounded=False),
            _mbtopk_reference(row_unbounded, 10, 100),
        )

        # 7. Split-K bit-level simulation across split counts, signed zeros, ties, NaNs & short rows
        for s in (2, 4, 8):
            self.assertEqual(_model_select_split_wide_prefill(row_zeros, 0, width, splits=s), _mbtopk_reference(row_zeros, 0, width))
            self.assertEqual(_model_select_split_wide_prefill(row_zeros, 0, width, splits=s, bounded=False), _mbtopk_reference(row_zeros, 0, width))
            self.assertEqual(_model_select_split_wide_prefill(row_above_zero, 0, width, splits=s), _mbtopk_reference(row_above_zero, 0, width))
            self.assertEqual(_model_select_split_wide_prefill(row_ties, 0, width, splits=s), _mbtopk_reference(row_ties, 0, width))
            self.assertEqual(_model_select_split_wide_prefill(row_nans, 0, width, splits=s), _mbtopk_reference(row_nans, 0, width))
            self.assertEqual(_model_select_split_wide_prefill(row_above_zero, 0, -500, splits=s, bounded=True), [-1] * 512)

        row_neg_nan = list(row_nans)
        row_neg_nan[3] = _bits_f32(0xffc00001)
        row_neg_nan[width - 5] = float('inf')
        self.assertEqual(
            _model_select_split_wide_prefill(row_neg_nan, 0, width, splits=4),
            _mbtopk_reference(row_neg_nan, 0, width),
        )
        row_zero_split_risk = [-2.0] * width
        for i in range(300):
            row_zero_split_risk[i] = 1.0
        for i in range(300, 600):
            row_zero_split_risk[i] = -0.0
        for i in range(600, 900):
            row_zero_split_risk[i] = 0.0
        self.assertEqual(
            _model_select_split_wide_prefill(row_zero_split_risk, 0, width, splits=4),
            _mbtopk_reference(row_zero_split_risk, 0, width),
        )
        for start, end in [(0, 0), (0, 127), (0, 512), (97, 300), (97, width + 9)]:
            row_short = [-float('inf')] * width
            clamped_end = min(end, width)
            for col in range(start, clamped_end):
                row_short[col] = -float('inf') if col % 13 == 0 else float(col % 7)
            poisoned = list(row_short)
            for col in range(clamped_end, width):
                poisoned[col] = float('nan')
            self.assertEqual(_model_select_split_wide_prefill(poisoned, start, end, splits=4, bounded=True), _mbtopk_reference(row_short, start, end))
            self.assertEqual(_model_select_split_wide_prefill(row_short, start, end, splits=4, bounded=False), _mbtopk_reference(row_short, start, end))
        self.assertEqual(_model_select_split_wide_prefill(row_unbounded, 10, 100, splits=4, bounded=False), _mbtopk_reference(row_unbounded, 10, 100))


if __name__ == '__main__':
    unittest.main()
