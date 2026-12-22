# SPDX-License-Identifier: Apache-2.0
"""CPU contract and IEEE-754 numerical model checks for TRA-169 wide prefill TopK."""
import ast
import math
from pathlib import Path
import struct
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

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
    """LightOp ordered keys, unordered native IDs, then Adapter tie repair."""
    stop = max(0, min(end, len(row))) if bounded else len(row)
    pool = sorted(range(stop), key=lambda i: -_fast_key_ref(_live_score_map(row[i])))
    native = list(reversed(pool[:k]))
    chosen = sorted(native)
    if len(chosen) == k and min(_radix_key_ref(row[i]) for i in chosen) == 0x7fffffff:
        winners = [i for i in chosen if _radix_key_ref(row[i]) > 0x80000000]
        plus = [i for i in range(stop) if _f32_bits(row[i]) == 0]
        minus = [i for i in chosen if _f32_bits(row[i]) == 0x80000000]
        chosen = (winners + plus + minus)[:k]
    chosen = [i for i in chosen if row[i] != -float('inf')]
    if end - start <= k:
        chosen.sort()
    else:
        chosen.sort(key=lambda i: (0, 0.) if math.isnan(row[i]) else (1, -row[i]))
    return [i - start for i in chosen] + [-1] * (k - len(chosen))


class WidePrefillTopkContractTests(unittest.TestCase):
    def test_direct_dispatch_and_native_rejection(self):
        tree = ast.parse(WIDE_TOPK.read_text(encoding='utf-8'))
        dispatch = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                        and n.name == 'select_wide_prefill_topk')
        torch = MagicMock(int32='int32')
        torch.empty.return_value.__lt__.return_value = 'mask'
        native = Mock()
        order = MagicMock()
        finish = Mock()
        ns = dict(torch=torch, select_topk_candidates=native, _order_wide_top512=order,
                  finish_topk=finish)
        exec(compile(ast.Module(body=[dispatch], type_ignores=[]), '<wide>', 'exec'), ns)
        select = ns['select_wide_prefill_topk']
        for rows, width in ((2, 524288), (64, 131072), (85, 98304), (128, 32772), (150, 222692)):
            for bounded in (True, False):
                logits = MagicMock(shape=(rows, width), ndim=2, device='gpu')
                logits.gather.return_value.masked_fill_.return_value.sort.return_value = (Mock(), Mock())
                starts = Mock()
                ends = Mock(shape=(rows,), dtype='int32', device='gpu')
                out = Mock(shape=(rows, 512), dtype='int32', device='gpu')
                ends.is_neg.return_value = out.is_neg.return_value = False
                ends.is_contiguous.return_value = True
                native.reset_mock()
                self.assertTrue(select(logits, starts, ends, out, bounded=bounded))
                limit = ends.clamp.return_value if bounded else torch.full.return_value
                if bounded:
                    ends.clamp.assert_called_once_with(0, width)
                else:
                    torch.full.assert_called_with((rows,), width, dtype='int32', device='gpu')
                native.assert_called_once_with(logits, starts, ends, 512, valid_lengths=limit)
                order.__getitem__.assert_called_with((rows,))
                out.copy_.assert_called_once_with(finish.return_value)
        out.reset_mock()
        native.return_value = None
        self.assertFalse(select(logits, starts, ends, out))
        out.copy_.assert_not_called()
        native.reset_mock()
        for shape in ((1, 524288), (128, 32768)):
            logits.shape = shape
            ends.shape = (shape[0],)
            out.shape = (shape[0], 512)
            self.assertFalse(select(logits, starts, ends, out))
        native.assert_not_called()

    def test_native_call_keeps_rows_and_full_width(self):
        tree = ast.parse(LIGHTOP_TOPK.read_text(encoding='utf-8'))
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                  and n.name == 'select_topk_candidates')
        torch = MagicMock()
        torch.empty.side_effect = lambda shape, **kwargs: SimpleNamespace(shape=shape)
        torch.empty_like.side_effect = lambda source: SimpleNamespace(shape=source.shape)
        supported = Mock(return_value=True)
        op = Mock()
        ns = dict(torch=torch, _supported_device=supported, _topk_live_scores=MagicMock(),
                  triton=SimpleNamespace(cdiv=lambda n, d: (n + d - 1) // d),
                  _validate_candidates_inputs=lambda *args: True)
        exec(compile(ast.Module(body=[fn], type_ignores=[]), '<native>', 'exec'), ns)
        lightop = SimpleNamespace(topk_transform_ragged_v2=op)
        with patch.dict(sys.modules, {'lightop.fuse_topk_transform': lightop}):
            for cu in (64, 72):
                torch.cuda.get_device_properties.return_value.multi_processor_count = cu
                for rows, width in ((2, 524288), (16, 524288), (85, 98304), (150, 222692), (128, 32769)):
                    logits = MagicMock(shape=(rows, width))
                    lengths = Mock(shape=(rows,))
                    op.reset_mock()
                    result = ns['select_topk_candidates'](logits, None, None, 512, valid_lengths=lengths)
                    op.assert_called_once()
                    self.assertEqual(op.call_args.args[0].shape, (rows, (width + 3) // 4 * 4))
                    self.assertIs(op.call_args.args[1], lengths)
                    self.assertEqual(op.call_args.kwargs['out_offsets'].shape, (rows,))
                    self.assertIs(result, op.call_args.kwargs['out_indices'])
                    self.assertEqual(result.shape, (rows, 512))
            op.reset_mock()
            for allowed, shape in ((False, (16, 524288)), (True, (4096, 524288))):
                supported.return_value = allowed
                logits.shape = shape
                self.assertIsNone(ns['select_topk_candidates'](logits, None, None, 512, valid_lengths=lengths))
            op.assert_not_called()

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
        for name in ('_topk_native_scores', '_topk_live_scores'):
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

    def test_native_nan_cutoffs_preserve_indices(self):
        for count in (1, 511, 512, 513, 1025):
            for start in (0, 2048 - count // 2):
                row = [-1.] * 4096
                row[-7:] = [_bits_f32(b) for b in (0x7f800000, 0x7f7fffff, 1, 0, 0x80000000,
                                                   0x80000001, 0xff800000)]
                for col in range(start, start + count):
                    row[col] = _bits_f32(0xffc00001 if col % 2 == 0 else 0x7fc00001)
                with self.subTest(count=count, start=start):
                    self.assertEqual(_model_select_wide_prefill(row, 0, len(row)),
                                     _mbtopk_reference(row, 0, len(row)))

    def test_late_positive_zeros_replace_early_negative_zeros(self):
        for count in (0, 1, 211, 212, 213, 513):
            row = [1.0] * 300 + [-0.] * 650 + [-2.] * 200 + [0.] * count
            for bound in (len(row), 1150):
                expected = _mbtopk_reference(row[:bound], 0, bound)
                self.assertEqual(_model_select_wide_prefill(row, 0, bound), expected)

    def test_exact_ieee_parity_across_adversarial_edge_cases(self):
        width = 2400
        min_sub = _bits_f32(0x00000001)
        neg_min_sub = _bits_f32(0x80000001)

        # 1. Mixed signed zero at cutoff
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

        # 2. Signed zeros strictly above cutoff:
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

        # 3. >1024 non-zero ties spanning cutoff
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


if __name__ == '__main__':
    unittest.main()
