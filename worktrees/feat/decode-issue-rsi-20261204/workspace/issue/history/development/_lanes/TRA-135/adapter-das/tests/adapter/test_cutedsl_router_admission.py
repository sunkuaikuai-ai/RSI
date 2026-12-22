# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""CPU eligibility contracts; no framework, CUDA or tensor dependencies."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from hcu_adapter.bridges import vllm_cutedsl_router as bridge


class RouterAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.patches = [patch.object(bridge, '_publication', None),
                        patch.object(bridge, '_failure', None),
                        patch.object(bridge, 'detect_hcu', return_value=SimpleNamespace(detected=True)),
                        patch.object(bridge, 'version', return_value='0.33.0+cpu-fixture')]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)

    def module(self, function='def is_available() -> bool:\n    return is_cutedsl_available("ll_bf16_gemm")\n'):
        source = self.root / f'll_bf16_{len(list(self.root.glob("*.py")))}.py'
        source.write_text('cached_vendor = True\ncalls = []\n'
                          'def is_cutedsl_available(name):\n    calls.append(name)\n    return cached_vendor\n'
                          'def other_warmup():\n    return "retained"\n' + function,
                          encoding='utf-8')
        spec = importlib.util.spec_from_file_location(bridge.TARGET, source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def install(self, module):
        with patch.object(bridge, 'import_module', return_value=module) as importer:
            result = bridge.install()
        importer.assert_called_once_with(bridge.TARGET)
        return result

    def test_alias_and_vendor_cache_preserved_without_calling_cuda_probe(self):
        module = self.module()
        alias, other = module.is_available, module.other_warmup
        self.assertTrue(alias())
        self.assertEqual(module.calls, ['ll_bf16_gemm'])
        self.assertTrue(self.install(module))
        self.assertIs(module.is_available, alias)
        self.assertFalse(alias())
        self.assertTrue(module.cached_vendor)
        self.assertEqual(module.calls, ['ll_bf16_gemm'])
        self.assertIs(module.other_warmup, other)
        self.assertEqual(other(), 'retained')
        bridge.require_healthy()
        self.assertFalse(bridge.install())

    def test_non_hcu_and_other_release_do_not_import_target(self):
        for detected, release in ((False, '0.33.0'), (True, '0.32.0'), (True, '0.34.0')):
            with self.subTest(detected=detected, release=release), \
                 patch.object(bridge, 'detect_hcu', return_value=SimpleNamespace(detected=detected)), \
                 patch.object(bridge, 'version', return_value=release), \
                 patch.object(bridge, 'import_module') as importer:
                self.assertFalse(bridge.install())
                importer.assert_not_called()

    def test_missing_public_target_noop_but_nested_dependency_error_propagates(self):
        for name in (bridge.TARGET, 'vllm.model_executor.kernels.linear.cute_dsl'):
            with self.subTest(name=name), patch.object(bridge, 'import_module', side_effect=ModuleNotFoundError(name=name)):
                self.assertFalse(bridge.install())
        for error in (ModuleNotFoundError(name='quack'), ImportError('bad native dependency')):
            with self.subTest(error=error), patch.object(bridge, 'import_module', side_effect=error):
                with self.assertRaises(type(error)):
                    bridge.install()
        self.assertFalse(self.install(SimpleNamespace()))

    def test_unknown_bodies_and_signatures_are_left_official(self):
        sources = ['def is_available():\n    return True\n',
                   'def is_available(option=False):\n    return is_cutedsl_available("ll_bf16_gemm")\n',
                   'def is_available() -> bool:\n    return is_cutedsl_available("future_hip_kernel")\n',
                   'def is_available() -> bool:\n    raise RuntimeError("future")\n']
        for source in sources:
            with self.subTest(source=source):
                module = self.module(source)
                original, code = module.is_available, module.is_available.__code__
                self.assertFalse(self.install(module))
                self.assertIs(module.is_available, original)
                self.assertIs(original.__code__, code)
                bridge.require_healthy()

    def test_unavailable_source_and_foreign_callable_are_untouched(self):
        module = self.module()
        original = module.is_available
        with patch.object(bridge.inspect, 'getsource', side_effect=OSError('source unavailable')):
            self.assertFalse(self.install(module))
        self.assertIs(module.is_available, original)
        module.is_available = lambda: 'foreign'
        self.assertFalse(self.install(module))
        self.assertEqual(module.is_available(), 'foreign')

    def test_live_code_drift_cannot_hide_behind_unchanged_source_text(self):
        module = self.module()
        original = module.is_available
        original.__code__ = original.__code__.replace(co_consts=(None, 'different_kernel'))
        self.assertFalse(self.install(module))
        self.assertIs(module.is_available, original)

    def test_fresh_interpreter_install_needs_no_framework_or_native_packages(self):
        module = self.module()
        script = '''
import importlib.util, json, sys
from types import SimpleNamespace
from hcu_adapter.bridges import vllm_cutedsl_router as bridge
spec = importlib.util.spec_from_file_location(bridge.TARGET, sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
bridge.detect_hcu = lambda: SimpleNamespace(detected=True)
bridge.version = lambda name: '0.33.0'
bridge.import_module = lambda name: module
installed = bridge.install()
bridge.require_healthy()
print(json.dumps({'installed': installed, 'available': module.is_available(),
                  'unexpected_imports': sorted(set(('torch','vllm','cutlass','cuda','quack')) & set(sys.modules))}))
'''
        result = subprocess.run([sys.executable, '-c', script, module.__file__],
                                env={**os.environ, 'HCU_ADAPTER_HOST': 'none'},
                                cwd=Path(__file__).resolve().parents[2],
                                capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), {'installed': True, 'available': False, 'unexpected_imports': []})

    def test_published_mutation_refuses_health_and_reinstallation(self):
        for mutation in ('module', 'code', 'marker', 'defaults'):
            with self.subTest(mutation=mutation), patch.object(bridge, '_publication', None), patch.object(bridge, '_failure', None):
                module = self.module()
                self.assertTrue(self.install(module))
                fn = module.is_available
                if mutation == 'module':
                    module.is_available = lambda: True
                elif mutation == 'code':
                    fn.__code__ = (lambda: True).__code__
                elif mutation == 'marker':
                    delattr(fn, bridge.MARKER)
                else:
                    fn.__defaults__ = (True,)
                with self.assertRaises(bridge.RouterCompatibilityError):
                    bridge.require_healthy()
                with self.assertRaises(bridge.RouterCompatibilityError):
                    bridge.install()

    @unittest.skipUnless(os.name == 'posix', 'fork is POSIX-only')
    def test_pure_false_alias_is_healthy_in_fork_without_reprobe(self):
        module = self.module()
        alias = module.is_available
        self.install(module)
        pid = os.fork()
        if pid == 0:
            try:
                bridge.require_healthy()
                os._exit(0 if alias() is False and not module.calls else 1)
            except BaseException:
                os._exit(2)
        _, status = os.waitpid(pid, 0)
        self.assertEqual(os.waitstatus_to_exitcode(status), 0)
        self.assertFalse(alias())


if __name__ == '__main__':
    unittest.main()
