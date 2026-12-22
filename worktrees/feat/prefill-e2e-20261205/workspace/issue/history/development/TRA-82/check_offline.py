#!/usr/bin/env python3
"""Exercise the isolation fixture and admission decisions using the standard library."""

from pathlib import Path
import unittest
from unittest.mock import patch

from admit_aa import NATIVE_FILE, NATIVE_SHA, PYTHON_FILE, PYTHON_SHA, archived_replay, fingerprint
from isolated_ep8 import CASES, TOPK, WIDTH, agree, compare_bytes, make_fixture


class AdmissionChecks(unittest.TestCase):
    def test_frozen_wrapper(self):
        replay = archived_replay()
        self.assertEqual(replay["archived_native_sha256"], NATIVE_SHA)
        self.assertFalse(replay["native_execution"])

    def test_file_hashes_require_exact_wheel(self):
        package = Path("test-package")
        with patch("admit_aa.digest", side_effect=[PYTHON_SHA, NATIVE_SHA]) as digest:
            self.assertEqual(fingerprint(package), {PYTHON_FILE: PYTHON_SHA, NATIVE_FILE: NATIVE_SHA})
            self.assertEqual([call.args[0] for call in digest.call_args_list],
                             [package / PYTHON_FILE, package / NATIVE_FILE])
        with patch("admit_aa.digest", side_effect=[PYTHON_SHA, "0" * 64]):
            with self.assertRaisesRegex(ValueError, NATIVE_FILE):
                fingerprint(package)
        with patch("admit_aa.digest", side_effect=["0" * 64, NATIVE_SHA]):
            with self.assertRaisesRegex(ValueError, PYTHON_FILE):
                fingerprint(package)

    def test_fixture_geometry(self):
        for case in CASES:
            sources, receive_rows = make_fixture(*case)
            self.assertEqual([len(rows) for rows in sources], [case[1] - 13 * rank for rank in range(8)])
            self.assertEqual(receive_rows[7], 0)
            self.assertEqual(len(set(receive_rows)), 8)
            self.assertLess(max(receive_rows), case[0])
            for source in sources:
                self.assertTrue(all(expert == -1 for expert, _ in source[0]))
                self.assertEqual(sum(expert >= 0 for expert, _ in source[5]), TOPK)
                self.assertTrue(any(r[0][0] == -1 and r[-1][0] >= 0 for r in source[6:]))
            print(f"R={case[0]} T_max={case[1]} receive_rows={receive_rows}", flush=True)

    def test_all_rank_decision(self):
        key = ("epoch", "private-ep8", 4096, 0, "fused", "sync")
        votes = [(rank, key, True, None) for rank in range(8)]
        self.assertEqual(agree(votes, key), "fused")
        self.assertEqual(agree(votes[:7] + [(7, key, False, None)], key), "stock")
        for invalid in (votes[:7], votes[:7] + [votes[0]], votes[:7] + [(7, (), True, None)],
                        votes[:7] + [(7, key, True, "invalid inverse")]):
            with self.assertRaises(ValueError):
                agree(invalid, key)

    def test_bf16_mismatch_reports_original_token_and_column(self):
        stock = bytes(WIDTH * 4)
        compare_bytes(stock, stock)
        changed = bytearray(stock)
        changed[2 * (WIDTH + 9) + 1] = 0x3B
        with self.assertRaisesRegex(ValueError, "token 1 column 9: stock 0000, comparison 3b00"):
            compare_bytes(stock, changed)


if __name__ == "__main__":
    unittest.main(verbosity=2)
