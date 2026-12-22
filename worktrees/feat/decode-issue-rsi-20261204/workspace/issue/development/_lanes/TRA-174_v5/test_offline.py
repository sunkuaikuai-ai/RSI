"""Dependency-free checks of this lane's combined dispatch and GPU verifier."""
import importlib.util
from pathlib import Path
import sys
from types import MethodType, SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch
import weakref

ROOT = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fixture = load('adapter_fixture', 'adapter-das/tests/test_tra174_grouped_int8_prefill_cpu.py')


class Tensor(fixture._FakeCudaProxy):
    def __getitem__(self, key):
        if key == (slice(None), slice(None, 8)):
            return self
        return super().__getitem__(key)

    def reshape(self, *shape):
        if shape == (self.shape[0] * 8, 4096):
            return NS(contiguous=lambda: Tensor(shape, self.dtype))
        if shape != self.shape:
            raise AssertionError(shape)
        return self

    def new_empty(self, shape, dtype=None):
        return Tensor(shape, dtype or self.dtype)

    def flatten(self, start):
        if start != 1 or self.shape[1:] != (8, 1024):
            raise AssertionError(self.shape)
        return Tensor((self.shape[0], 8192), self.dtype)


class Kernel:
    def apply_weights(self, layer, x, bias=None):
        return x.shape[0]


class Scheme:
    strategy = 'channel'
    is_static_input_scheme = False
    input_symmetric = True

    def __init__(self):
        self.kernel = Kernel()

    def apply_weights(self, layer, x, bias=None):
        return self.kernel.apply_weights(layer, x, bias)


class CompressedTensorsLinearMethod:
    def __init__(self, quant_config=None):
        self.quant_config = quant_config

    def apply(self, layer, x, bias=None):
        return layer.scheme.apply_weights(layer, x, bias=bias)


class HcuDSV41Int8LinearMethod(CompressedTensorsLinearMethod):
    def apply(self, layer, x, bias=None):
        return super().apply(layer, x, bias)

    _hcu_wq_b_int8_apply_v1 = apply


class Linear:
    def __init__(self):
        self.quant_method = CompressedTensorsLinearMethod()
        self.scheme = Scheme()
        self.weight = Tensor((8192, 5120), 'int8')
        self.weight_scale = Tensor((5120, 1), 'float32')

    def forward(self, x):
        return self.quant_method.apply(self, x, None)


class Attention:
    n_local_heads = n_local_groups = 8

    def _wo_b_after_wo_a(self, x):
        return self.wo_b.forward(x)


class TestCombinedRouting(unittest.TestCase):
    def setUp(self):
        torch = fixture._build_fake_torch()
        self.hooks = NS(_global_forward_hooks={}, _global_forward_pre_hooks={})
        torch.nn = NS(modules=NS(module=self.hooks))
        torch.Tensor = Tensor
        torch.empty = lambda shape, dtype, device: Tensor(shape, dtype)
        torch.cuda.get_device_properties = lambda dev: NS(multi_processor_count=64)
        torch.ops = NS(vllm=NS(int8_scaled_mm_func=self.consume))
        self.pages = NS(complete_prompts=True, has_cached_prefix=False)
        self.vendor = Mock(side_effect=lambda a, *args: Tensor((a.shape[0], 1024), 'bfloat16'))
        ct = 'vllm.model_executor.layers.quantization.compressed_tensors.'
        stubs = {
            'torch': torch,
            'vllm.model_executor.kernels.linear.scaled_mm.triton': NS(TritonInt8ScaledMMLinearKernel=Kernel),
            'vllm.model_executor.layers.linear': NS(RowParallelLinear=Linear),
            ct + 'compressed_tensors': NS(CompressedTensorsLinearMethod=CompressedTensorsLinearMethod),
            ct + 'schemes.compressed_tensors_w8a8_int8': NS(CompressedTensorsW8A8Int8=Scheme),
            'vllm.models.deepseek_v41.amd': NS(rocm=NS(DeepseekV41ROCMAiterMLAAttention=Attention)),
            'lane.adapter_api': NS(optional_adapter_module=lambda name: self.adapter),
            'lane.dsa_prefill_pages': NS(active_prefill_pages=lambda: self.pages),
            'hcu_adapter.kernels.int8_scaled_mm_cpp': NS(try_scaled_mm=self.vendor),
            'lightop.quant': NS(per_token_quant_int8=lambda x: (object(), object())),
        }
        self.enterContext(patch.dict(sys.modules, stubs))
        self.enterContext(fixture._patched_env(HCU_DSV41_WOA_PREFILL_MIN_ROWS=None))
        self.adapter, _, self.launches, _ = self.enterContext(fixture._load_target_module())
        self.adapter._supported_device = lambda index: True
        self.adapter._quantizer = lambda: fixture._FakeKernel(self.cached_quant, self.launches)
        self.adapter.triton.next_power_of_2 = lambda n: 1 << (n - 1).bit_length()
        self.plugin = load('lane.quantization.projections',
                           'vllm-hcu/adapter_extension/src/hcu_vllm_das/quantization/v41_int8_projections.py')
        self.owner = Attention()
        self.owner.wo_b = Linear()
        self.owner.wo_a = NS(weight=Tensor((8192, 4096), 'int8'), weight_scale=Tensor((8192, 1), 'float32'))
        self.owner._hcu_grouped_int8 = self.adapter

    def cached_quant(self):
        pass

    def consume(self, q, w, s, ws, dtype, bias):
        self.assertIs(w, self.owner.wo_b.weight)
        self.assertIs(ws, self.owner.wo_b.weight_scale)
        self.assertEqual((q.shape, s.shape), ((self.m, 8192), (self.m, 1)))
        self.assertEqual((q.dtype, s.dtype, dtype, bias), ('int8', 'float32', 'bfloat16', None))
        return 'fused'

    def run_rows(self, m):
        self.m = m
        self.launches.clear()
        self.vendor.reset_mock()
        x = Tensor((m, 8, 4096), 'bfloat16')
        return self.plugin._int8_o_proj(self.owner, x, None)

    def names(self):
        return [entry[0] for entry in self.launches]

    def test_override_and_restore(self):
        scheme = self.owner.wo_b.scheme
        native = scheme.apply_weights

        def custom(receiver, layer, x, bias=None):
            self.assertIs(receiver, scheme)
            return native(layer, x, bias) + 17

        for cached in (False, True):
            self.pages.has_cached_prefix = cached
            for m in (2048, 4096):
                with patch.object(scheme, 'apply_weights', MethodType(custom, scheme)):
                    self.assertEqual(self.run_rows(m), m + 17)
                    self.vendor.assert_not_called()
                    self.assertEqual(self.names(), (['cached_quant'] if cached else []) + ['_grouped_int8'])
                self.assertEqual(self.run_rows(m), 'fused')
                self.assertEqual(self.vendor.call_count, 8)
                self.assertEqual(self.names(), ['_quant_group_major_int8', '_interleave_quant_8_groups_int8'])

    def test_wo_b_contract(self):
        layer = self.owner.wo_b
        self.pages.has_cached_prefix = True
        for obj, attr in [(layer.quant_method, 'apply'), (CompressedTensorsLinearMethod, 'apply'),
                          (Scheme, 'apply_weights'), (Kernel, 'apply_weights'),
                          (layer.scheme.kernel, 'apply_weights'), (layer, 'forward'),
                          (self.owner, '_wo_b_after_wo_a')]:
            with patch.object(obj, attr, lambda *args, **kwargs: 'custom'):
                self.assertEqual(self.run_rows(4096), 'custom')
                self.vendor.assert_not_called()
        with patch.object(layer.scheme, 'apply_weights', Scheme().apply_weights):
            self.assertEqual(self.run_rows(4096), 4096)
        for obj, attr in [(self.hooks, '_global_forward_hooks'), (self.hooks, '_global_forward_pre_hooks'),
                          (layer, '_forward_hooks'), (layer, '_forward_pre_hooks'),
                          (layer, 'input_scale'), (layer, 'input_zero_point'), (layer, 'azp_adj')]:
            with patch.object(obj, attr, {1: True}, create=True):
                self.assertEqual(self.run_rows(4096), 4096)
                self.vendor.assert_not_called()
        layer.quant_method = HcuDSV41Int8LinearMethod()
        self.assertEqual(self.run_rows(4096), 'fused')
        with patch.object(HcuDSV41Int8LinearMethod, 'apply', lambda *a: 'custom'):
            self.assertEqual(self.run_rows(4096), 'custom')

    def test_decode_and_prefill_boundaries(self):
        for cached in (True, False):
            self.pages.has_cached_prefix = cached
            for m in (1, 16, 17, 32, 33, 48):
                self.assertEqual(self.run_rows(m), 'fused')
                self.assertEqual(self.names()[-1], '_grouped_int8_splitk_s2_quant')
                self.vendor.assert_not_called()
            for m in (0, 49, 127, 128, 256, 257, 2047):
                self.assertEqual(self.run_rows(m), m)
                self.assertEqual('cached_quant' in self.names(), cached and m >= 128)
                self.vendor.assert_not_called()
            for m in (2048, 2049, 4096, 8192):
                self.assertEqual(self.run_rows(m), 'fused')
                self.assertEqual(self.vendor.call_count, 8)

    def test_native_prefill_from_plugin(self):
        from contextlib import nullcontext
        torch = self.adapter.torch
        torch.version.hip = '7'
        torch.cuda.device = lambda dev: nullcontext()
        torch.cuda.is_current_stream_capturing = lambda: False
        gemm = Mock()
        provider = NS(_native_ops=lambda: (None, gemm, None))
        with patch.dict(sys.modules, {'_tra174_kernels.dsv41_int8_cpp': provider}):
            for cached in (False, True):
                self.pages.has_cached_prefix = cached
                for m in (2048, 4096):
                    gemm.reset_mock()
                    self.assertEqual(self.run_rows(m), 'fused')
                    gemm.assert_called_once()
                    self.assertEqual(self.names(), ['_fast_in_quant_int8', '_grouped_int8_splitk_s2_quant'])
                    self.vendor.assert_not_called()
            torch.cuda.is_current_stream_capturing = lambda: True
            self.assertEqual(self.run_rows(4096), 'fused')
            self.assertEqual(self.vendor.call_count, 8)

    def test_provider_fallback(self):
        self.pages.has_cached_prefix = True
        for failed in (1, 5, 8):
            self.vendor.side_effect = [object()] * (failed - 1) + [None]
            self.assertEqual(self.run_rows(4096), 4096)
            self.assertEqual(self.vendor.call_count, failed)
            self.assertEqual(self.names(), ['_quant_group_major_int8', 'cached_quant', '_grouped_int8'])
        with patch.object(self.adapter, 'grouped_projection_quantized', None):
            self.assertEqual(self.run_rows(4096), 4096)
            self.assertEqual(self.names(), ['cached_quant', '_grouped_int8'])
        with fixture._patched_env(HCU_DSV41_WOA_PREFILL_MIN_ROWS='0'):
            self.assertEqual(self.run_rows(4096), 4096)
            self.assertEqual(self.names(), ['cached_quant', '_grouped_int8'])
            self.assertEqual(self.run_rows(32), 'fused')
        self.owner._hcu_grouped_int8_candidate = lambda x, *a: Tensor((4096, 8, 1024), x.dtype)
        self.assertEqual(self.run_rows(4096), 4096)
        self.assertEqual(self.names(), [])

    def test_bind_and_unavailable_providers(self):
        bind = self.plugin.try_bind_grouped_wo_a
        with patch.object(self.adapter, '_supported_device', return_value=False):
            self.assertFalse(bind(self.owner, None))
            self.assertFalse(hasattr(self.owner, '_o_proj'))
        self.assertTrue(bind(self.owner, None))
        self.owner.wo_a.quant_method.process_weights_after_loading(self.owner.wo_a)
        self.pages.has_cached_prefix = True
        self.m = 4096
        x = Tensor((self.m, 8, 4096), 'bfloat16')
        with patch.dict(sys.modules, {'hcu_adapter.kernels.int8_scaled_mm_cpp': None}):
            self.assertEqual(self.owner._o_proj(x, None), self.m)
            self.assertEqual(self.names(), ['cached_quant', '_grouped_int8'])
            self.launches.clear()
            self.adapter._quantizer = lambda: None
            self.assertEqual(self.owner._o_proj(x, None), self.m)
            self.assertEqual(self.names(), ['_grouped_int8'])
        self.assertEqual(self.owner._o_proj(x, None), 'fused')


class TestParityVerifier(unittest.TestCase):
    def setUp(self):
        self.torch = fixture._build_fake_torch()
        self.enterContext(patch.dict(sys.modules, {'torch': self.torch}))
        self.gpu = load('gpu_verifier', 'verify_gpu_parity.py')

    def test_wo_b_consumer_and_reference_selection(self):
        quant = Mock(return_value=('codes', 'scales', None))
        name = 'vllm.model_executor.kernels.linear.scaled_mm.triton'
        sys.modules[name] = NS(ops=NS(scaled_int8_quant=quant))
        mod = Mock()
        for cached in (True, False):
            mod.reset_mock()
            quant.reset_mock()
            self.assertEqual(self.gpu._baseline(mod, 'x', 'w', 's', cached), ('codes', 'scales'))
            chosen = mod.try_grouped_projection if cached else mod.grouped_projection
            chosen.assert_called_once_with('x', 'w', 's')
            chosen.return_value.flatten.assert_called_once_with(1)
            quant.assert_called_once_with(chosen.return_value.flatten.return_value.contiguous.return_value,
                                          None, None, symmetric=True)
        mod.try_grouped_projection.return_value = None
        with self.assertRaisesRegex(RuntimeError, 'Cached reference'):
            self.gpu._baseline(mod, 'x', 'w', 's', True)
        quant.return_value = ('codes', 'scales', 1)
        with self.assertRaisesRegex(RuntimeError, 'zero point'):
            self.gpu._wo_b_quant(Mock())

    def test_each_single_token_mismatch_fails(self):
        from unittest.mock import MagicMock

        q = MagicMock(shape=(2, 8192), dtype='int8')
        s = MagicMock(shape=(2, 1), dtype='float32')
        out = Tensor((2, 5120), 'bfloat16')
        mm = Mock(return_value=out)
        self.torch.ops = NS(vllm=NS(int8_scaled_mm_func=mm))
        self.torch.isfinite = lambda t: NS(all=lambda: True)
        for diffs in ([0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]):
            with patch.object(self.gpu, '_mismatch_rows', side_effect=diffs):
                stats = self.gpu._compare((q, s), (q, s), NS(shape=(8192, 5120)), 'scale', 2)
                self.assertEqual(stats['ok'], not any(diffs))
        self.assertEqual(mm.call_count, 8)

    def test_measure_releases_warmup_and_outputs_and_detects_retention(self):
        class Allocation:
            pass

        live = weakref.WeakSet()
        retained = []
        self.torch._C = NS()
        self.torch.cuda = NS(synchronize=Mock(), reset_peak_memory_stats=Mock(),
                             memory_allocated=lambda: len(live) * 1024, max_memory_allocated=lambda: 2048,
                             memory_reserved=lambda: 4096, mem_get_info=lambda: (2048, 6144))

        def allocate():
            result = (Allocation(), Allocation())
            live.update(result)
            return result

        for _ in range(2):
            result = self.gpu._measure(allocate)
            self.assertTrue(result['ok'])
            self.assertEqual(result['before_bytes']['allocated'], 0)
            self.assertEqual(result['after_bytes']['allocated'], 0)
        result = self.gpu._measure(lambda: retained.append(allocate()))
        self.assertFalse(result['ok'])
        self.assertEqual(result['persistent_delta_bytes'], 3 * 2048)


if __name__ == '__main__':
    unittest.main()
