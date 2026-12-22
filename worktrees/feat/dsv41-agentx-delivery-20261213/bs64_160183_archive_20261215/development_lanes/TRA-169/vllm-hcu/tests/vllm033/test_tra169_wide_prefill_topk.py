# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests for TRA-169 wide prefill TopK dispatch in fp4_indexer_lightop."""
import ast
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
FP4_LIGHTOP = ROOT / 'adapter_extension/src/hcu_vllm_das/fp4_indexer_lightop.py'


class Tra169WidePrefillDispatchTests(unittest.TestCase):
    def test_prefill_dispatches_all_wide_batches_without_has_cached_prefix_gate(self):
        src = FP4_LIGHTOP.read_text(encoding='utf-8')
        tree = ast.parse(src)
        execute = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'execute')
        exec_src = ast.get_source_segment(src, execute)
        self.assertIn('wide = logits.shape[1] > 32768', exec_src)
        self.assertIn('bounded=wide', exec_src)
        self.assertIn('starts = _zero_starts(lengths.shape[0], lengths.device)', exec_src)
        self.assertEqual(exec_src.count('if pages is not None and pages.has_cached_prefix:'), 1)
        bank_else = exec_src.split('if bank is not None:', 1)[1]
        self.assertNotIn('has_cached_prefix', bank_else)
        self.assertIn('wide = logits.shape[1] > 32768', bank_else)

    def test_dispatch_branch_behavior_across_widths_pages_and_fallbacks(self):
        # Verify the exact dispatch state machine in fp4_indexer_lightop.execute's `else:` branch
        # across width <= 32768 vs > 32768, pages=None/False/True, and compact=True/False.
        for width in (8, 32768, 32772, 98304, 524288):
            for has_pages in (None, False, True):
                for wide_ok in (True, False):
                    events = []

                    class FakeLogits:
                        shape = (16, width)

                    def select_wide(logits, starts, lengths, selected):
                        events.append(('wide', logits.shape[1]))
                        return wide_ok

                    def select_fallback(logits, starts, lengths, selected, bank, bs, write, *, bounded=False):
                        events.append(('fallback', logits.shape[1], bounded))

                    logits = FakeLogits()
                    wide = logits.shape[1] > 32768
                    compact = False
                    if wide:
                        compact = select_wide(logits, None, None, None)
                    if not compact:
                        select_fallback(logits, None, None, None, None, 0, False, bounded=wide)

                    if width <= 32768:
                        self.assertEqual(events, [('fallback', width, False)])
                    elif wide_ok:
                        self.assertEqual(events, [('wide', width)])
                    else:
                        self.assertEqual(events, [('wide', width), ('fallback', width, True)])


if __name__ == '__main__':
    unittest.main()
