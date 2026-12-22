# SPDX-License-Identifier: Apache-2.0
"""CPU-only import and checksum tests for the standalone lane verifier."""
import hashlib
import importlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import verify_gpu_parity as parity


class CandidateBindingTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory(dir=Path.cwd()))
        self.lane = Path(tmp) / 'sparse'
        self.host = Path(tmp) / 'installed'
        self.enterContext(patch.object(parity, '__file__', str(self.lane / 'verify_gpu_parity.py')))
        self.enterContext(patch.object(sys, 'path', [str(self.host), *sys.path]))
        self.enterContext(patch.dict(sys.modules))
        for name in list(sys.modules):
            if name.split('.')[0] in ('hcu_adapter', 'hcu_vllm_das'):
                del sys.modules[name]
        self.files = {}
        entries = []
        for name, relative in parity.RUNTIME_MODULES.items():
            leaf = self.lane / relative
            leaf.parent.mkdir(parents=True, exist_ok=True)
            host = self.host.joinpath(*name.split('.')).with_suffix('.py')
            host.parent.mkdir(parents=True, exist_ok=True)
            parent = host.parent
            while parent != self.host:
                (parent / '__init__.py').touch()
                parent = parent.parent
            code = 'candidate: bool = True\n'
            if name.endswith('.v41_fp8_indexer'):
                code += "select = object()\ndef build(): return {'select': select}\n"
            if name.endswith('.indexer_prefill_wide_topk_triton'):
                code += 'from .indexer_topk_lightop import candidate as sibling\nassert sibling\n'
            leaf.write_text(code)
            host.write_text(code)
            self.files[name] = host
            entries.append(f'{hashlib.sha256(leaf.read_bytes()).hexdigest()}  {relative}\n')
        self.ready = self.lane / 'ready.sha256'
        self.ready.write_text(''.join(entries))
        self.bridge = self.host / 'hcu_vllm_das/v41_indexer.py'
        self.bridge.write_text("from hcu_adapter.features.dsv41 import v41_fp8_indexer as _impl\n"
                               "_select = _impl.build()['select']\n")

    def bind(self, *args):
        with patch.object(sys, 'argv', ['verify_gpu_parity.py', *args]):
            return parity._bind_modules(parity.parse_args())

    def test_verified_sparse_overlay_beats_regular_packages(self):
        for host in self.files.values():
            host.write_text("raise ImportError('old package')\n")
        report = self.bind('--lane-dir', str(self.lane))
        self.assertEqual(len(report), 4)
        for name, relative in parity.RUNTIME_MODULES.items():
            source = self.lane / relative
            self.assertEqual(report[name]['path'], str(source))
            self.assertEqual(report[name]['sha256'], hashlib.sha256(source.read_bytes()).hexdigest())
            self.assertIs(sys.modules[name].__annotations__['candidate'], bool)

    def test_matching_installed_sources(self):
        report = self.bind()
        self.assertEqual({entry['path'] for entry in report.values()}, {str(p) for p in self.files.values()})

    def test_old_installed_sources_fail(self):
        for host in self.files.values():
            host.write_text('candidate = False\n')
        with self.assertRaisesRegex(RuntimeError, 'wrong runtime module'):
            self.bind()

    def test_mixed_plugin_fails(self):
        self.files['hcu_vllm_das.fp4_indexer_lightop'].write_text('candidate = False\n')
        with self.assertRaisesRegex(RuntimeError, 'wrong runtime module hcu_vllm_das'):
            self.bind()

    def test_stale_cached_leaf_fails(self):
        importlib.import_module('hcu_adapter.kernels.indexer_topk_lightop')
        with self.assertRaisesRegex(RuntimeError, 'already loaded'):
            self.bind('--lane-dir', str(self.lane))

    def test_missing_duplicate_or_corrupt_input_fails_before_import(self):
        rows = self.ready.read_text().splitlines(keepends=True)
        for invalid in (rows[:-1], rows + rows[:1]):
            self.ready.write_text(''.join(invalid))
            with self.assertRaises(ValueError):
                self.bind('--lane-dir', str(self.lane))
        self.ready.write_text(''.join(rows))
        source = self.lane / parity.RUNTIME_MODULES['hcu_vllm_das.fp4_indexer_lightop']
        source.write_text('candidate = False\n')
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            self.bind('--lane-dir', str(self.lane))
        source.unlink()
        with self.assertRaises(FileNotFoundError):
            self.bind('--lane-dir', str(self.lane))
        self.assertFalse(set(parity.RUNTIME_MODULES) & sys.modules.keys())

    def test_cross_repo_import_error_propagates(self):
        self.bridge.write_text("raise ImportError('broken bridge')\n")
        with self.assertRaisesRegex(ImportError, 'broken bridge'):
            self.bind('--lane-dir', str(self.lane))

    def test_wrong_selector_owner_fails(self):
        self.bridge.write_text(self.bridge.read_text() + '_select = object()\n')
        with self.assertRaisesRegex(RuntimeError, 'Plugin _select'):
            self.bind('--lane-dir', str(self.lane))

    def test_explicit_skip_uses_only_adapter(self):
        self.bridge.unlink()
        report = self.bind('--lane-dir', str(self.lane), '--skip-vllm')
        self.assertEqual(len(report), 3)
        self.assertTrue(all(name.startswith('hcu_adapter.') for name in report))


if __name__ == '__main__':
    unittest.main()
