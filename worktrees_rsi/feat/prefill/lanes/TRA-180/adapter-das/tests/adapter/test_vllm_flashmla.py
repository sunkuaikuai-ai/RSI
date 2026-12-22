# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""CPU startup/rebind/gate contracts; framework/vendor doubles, no device proof.
Run: HCU_ADAPTER_HOST=none pytest tests/adapter/test_vllm_flashmla.py -v
"""
import importlib
import inspect
import multiprocessing
from types import SimpleNamespace

import pytest

from hcu_adapter.infra import registry
from hcu_adapter.infra import hcu_config
from hcu_adapter.infra import hcu_env
from hcu_adapter.bridges import vllm as host
from test_vllm_flashmla_decode import setup as decode_setup


def official(q, kv, indices, topk_length, scale, head_dim, nope_head_dim,
             rope_head_dim, attn_sink, output, ragged_indices=None, ragged_indptr=None):
    return 'stock'


def provider(q, kv, indices, sm_scale, d_v=512, attn_sink=None, topk_length=None):
    raise AssertionError('CPU bridge tests must not launch vendor')


@pytest.fixture
def setup(monkeypatch):
    from hcu_adapter.bridges import vllm_flashmla
    bridge = importlib.reload(vllm_flashmla)
    monkeypatch.delenv(bridge.MODE_VARIABLE, raising=False)
    monkeypatch.delenv('HCU_DISABLE_OPS', raising=False)
    monkeypatch.setattr(hcu_config, '_STATE', {'loaded': True, 'path': None,
                         'ops': {}, 'overrides': {}, 'hosts': {}})
    monkeypatch.setattr(registry, '_RECORDS', {})
    monkeypatch.setattr(registry, '_BOUND', {})
    monkeypatch.setattr(host, 'detect_hcu', lambda: host.HcuDetection(True, 'gfx938', ''))
    monkeypatch.setattr(host, '_installed_vllm_version', lambda: '0.33.0')
    target = SimpleNamespace(rocm_sparse_attn_prefill=official)
    vendor = SimpleNamespace(flash_mla_sparse_fwd=provider)
    calls = []
    def load(name):
        calls.append(name)
        return {bridge.TARGET_MODULE: target, 'flash_mla.flash_mla_interface': vendor}[name]
    monkeypatch.setattr(bridge, 'import_module', load)
    yield bridge, target, vendor, calls
    # Do not leak activated owner state into other host lifecycle tests.
    importlib.reload(bridge)


def test_stock_does_not_import_host_or_vendor(setup, monkeypatch):
    bridge, target, _, calls = setup
    # Default is now native, so an explicit stock is what must stay inert.
    monkeypatch.setenv(bridge.MODE_VARIABLE, 'stock')
    assert hcu_env.resolve(bridge.MODE_VARIABLE) == ('stock', 'explicit')
    assert bridge.install() is False
    assert calls == []
    assert target.rocm_sparse_attn_prefill is official
    assert registry.get(bridge.OP) is None


@pytest.mark.parametrize('choice', ['native', 'invalid'])
def test_kill_vetoes_before_import_or_signature(setup, monkeypatch, choice):
    bridge, target, _, calls = setup
    monkeypatch.setenv(bridge.MODE_VARIABLE, choice)
    monkeypatch.setenv('HCU_DISABLE_OPS', bridge.OP)
    target.rocm_sparse_attn_prefill = lambda: None
    assert bridge.install() is False
    assert calls == []
    assert registry.get(bridge.OP) is None


def test_empty_pcp_prefill_chunk_skips_both_local_kernels(setup, monkeypatch):
    import torch
    from hcu_adapter.kernels import mla_sparse_prefill_dtk

    bridge, target, _, _ = setup
    monkeypatch.setenv(bridge.MODE_VARIABLE, 'native')
    monkeypatch.setattr(mla_sparse_prefill_dtk, 'try_prefill',
                        lambda **kw: pytest.fail('empty local kernel launch'))
    assert bridge.install()
    q = torch.empty(0, 64, 512)
    output = torch.empty_like(q)
    assert target.rocm_sparse_attn_prefill(
        q, torch.empty(1, 1, 512), torch.empty(0, 1, 128, dtype=torch.int32),
        torch.empty(0, dtype=torch.int32), 1.0, 512, 448, 64, None, output) is None


@pytest.mark.parametrize('extended_provider', [False, True])
def test_native_preserves_original_and_registers(setup, monkeypatch, extended_provider):
    bridge, target, vendor, _ = setup
    if extended_provider:
        def provider_with_optional_parameters(q, kv, indices, sm_scale, d_v=512,
                                              attn_sink=None, topk_length=None, v=None,
                                              *, q_scale=None, k_scale=None, v_scale=None):
            raise AssertionError('CPU bridge tests must not launch vendor')
        vendor.flash_mla_sparse_fwd = provider_with_optional_parameters
    else:
        monkeypatch.setenv(bridge.MODE_VARIABLE, 'native')
    from hcu_adapter.kernels import mla_sparse_prefill_dtk
    seen = []
    monkeypatch.setattr(mla_sparse_prefill_dtk, 'try_prefill', lambda **kw: seen.append(kw) or False)
    assert bridge.install()
    routed = target.rocm_sparse_attn_prefill
    assert routed is not official
    assert routed.__wrapped__ is official
    assert inspect.signature(routed) == inspect.signature(official)
    assert bridge._publication.original is official
    record = registry.get(bridge.OP)
    assert record['mechanism'] == registry.MECH_REBIND
    assert record['target'] == bridge.TARGET
    assert record['implementation'] == 'native'
    assert bridge.install()  # Idempotent, no second wrapper.
    assert target.rocm_sparse_attn_prefill is routed
    # A forward must not repeat the startup policy lookup.
    policy_lookup = []
    monkeypatch.setattr(bridge, 'selected_mode', lambda: policy_lookup.append(True) or 'native')
    assert target.rocm_sparse_attn_prefill(*range(10)) == 'stock'
    assert not policy_lookup
    assert seen[0]['provider'] is vendor.flash_mla_sparse_fwd


def test_vendor_rejects_required_extra_argument(setup, monkeypatch):
    bridge, target, vendor, _ = setup

    def provider_with_required_argument(q, kv, indices, sm_scale, d_v=512,
                                        attn_sink=None, topk_length=None, *, q_scale):
        pytest.fail('must not execute an incompatible vendor function')

    vendor.flash_mla_sparse_fwd = provider_with_required_argument
    with pytest.raises(bridge.FlashMLACompatibilityError, match='ABI changed'):
        bridge._native_provider()
    assert bridge.install() is False
    monkeypatch.setenv(bridge.MODE_VARIABLE, 'native')
    with pytest.raises(bridge.FlashMLACompatibilityError):
        bridge.install()
    assert target.rocm_sparse_attn_prefill is official
    assert registry.get(bridge.OP) is None


@pytest.mark.parametrize('kind', ['missing', 'extra', 'default', 'keyword_only'])
def test_signature_drift_rejected_before_publication(setup, monkeypatch, kind):
    bridge, target, _, _ = setup
    monkeypatch.setenv(bridge.MODE_VARIABLE, 'native')
    signature = inspect.signature(official)
    params = list(signature.parameters.values())
    if kind == 'missing': params.pop()
    if kind == 'extra': params.append(inspect.Parameter('new', inspect.Parameter.POSITIONAL_OR_KEYWORD, default=None))
    if kind == 'default': params[-1] = params[-1].replace(default=0)
    if kind == 'keyword_only': params[-1] = params[-1].replace(kind=inspect.Parameter.KEYWORD_ONLY)
    def changed(*args, **kwargs): pass
    changed.__signature__ = signature.replace(parameters=params)
    target.rocm_sparse_attn_prefill = changed
    with pytest.raises(bridge.FlashMLACompatibilityError): bridge.install()
    assert target.rocm_sparse_attn_prefill is changed
    assert registry.get(bridge.OP) is None
    target.rocm_sparse_attn_prefill = official
    with pytest.raises(bridge.FlashMLACompatibilityError): bridge.install()


@pytest.mark.parametrize('change', ['stock', 'kill', 'invalid', 'binding'])
def test_late_policy_or_binding_drift_latches_failure(setup, monkeypatch, change):
    bridge, target, _, _ = setup
    monkeypatch.setenv(bridge.MODE_VARIABLE, 'native')
    bridge.install()
    saved = target.rocm_sparse_attn_prefill
    if change == 'stock': monkeypatch.setenv(bridge.MODE_VARIABLE, 'stock')
    if change == 'kill': monkeypatch.setenv('HCU_DISABLE_OPS', bridge.OP)
    if change == 'invalid': monkeypatch.setenv(bridge.MODE_VARIABLE, 'bad')
    if change == 'binding':
        target.rocm_sparse_attn_prefill = official
        with pytest.raises(bridge.FlashMLACompatibilityError, match='binding changed'):
            saved(*range(10))
    with pytest.raises(bridge.FlashMLACompatibilityError): bridge.require_healthy()
    with pytest.raises(bridge.FlashMLACompatibilityError): saved(*range(10))
    monkeypatch.setenv(bridge.MODE_VARIABLE, 'native')
    monkeypatch.delenv('HCU_DISABLE_OPS', raising=False)
    target.rocm_sparse_attn_prefill = saved
    with pytest.raises(bridge.FlashMLACompatibilityError): bridge.install()


@pytest.mark.parametrize('reason', ['version', 'arch', 'missing_vendor', 'vendor_signature'])
def test_explicit_native_unavailable_fails_closed(setup, monkeypatch, reason):
    bridge, target, vendor, _ = setup
    monkeypatch.setenv(bridge.MODE_VARIABLE, 'native')
    if reason == 'version': monkeypatch.setattr(host, '_installed_vllm_version', lambda: '0.32.0')
    if reason == 'arch': monkeypatch.setattr(host, 'detect_hcu', lambda: host.HcuDetection(True, 'gfx950', ''))
    if reason == 'missing_vendor': del vendor.flash_mla_sparse_fwd
    if reason == 'vendor_signature': vendor.flash_mla_sparse_fwd = lambda: None
    with pytest.raises(bridge.FlashMLACompatibilityError): bridge.install()
    assert target.rocm_sparse_attn_prefill is official
    assert registry.get(bridge.OP) is None


def test_host_installs_prefill_before_extensions_and_checks_owner(setup, monkeypatch):
    bridge, target, _, calls = setup
    monkeypatch.setenv(bridge.MODE_VARIABLE, 'native')
    monkeypatch.setattr(host, '_RUNTIME_ACTIONS', host.ProcessLocalActions())
    monkeypatch.setattr(host, '_ensure_vllm_compatible', lambda: '0.33.0')
    monkeypatch.setattr(host, '_ensure_hcu_platform_selected', lambda: None)
    monkeypatch.setattr(host, 'configure_vllm_hip_runtime_path', lambda: None)
    monkeypatch.setattr(host, '_require_vllm_hip_runtime_abi', lambda: None)
    monkeypatch.setattr(host, '_installed_adapter_version', lambda: 'test')
    from hcu_adapter.bridges import vllm_fp8, vllm_scaled_mm, vllm_allreduce
    from hcu_adapter.bridges import vllm_mhc, vllm_sparse_indexer
    for owner, method in ((vllm_fp8, 'install'), (vllm_scaled_mm, 'install'),
                          (vllm_allreduce, 'prepare_runtime'), (vllm_mhc, 'install'),
                          (vllm_sparse_indexer, 'install')):
        monkeypatch.setattr(owner, method, lambda: None)
    monkeypatch.setattr(vllm_mhc, 'require_healthy', lambda: calls.append('mhc-health'))
    monkeypatch.setattr(vllm_sparse_indexer, 'require_healthy', lambda: calls.append('indexer-health'))
    # Both FlashMLA tiers default to native now; stub the decode owner so this
    # ordering test stays a wiring check, not a real vLLM import.
    from hcu_adapter.bridges import vllm_flashmla_decode
    decode_bridge = importlib.reload(vllm_flashmla_decode)
    monkeypatch.setattr(decode_bridge, 'install', lambda: None)
    monkeypatch.setattr(decode_bridge, 'require_healthy', lambda: None)
    def extensions(context, *, health_check_sink):
        assert target.rocm_sparse_attn_prefill is not official
        calls.append('extensions')
        return ()
    monkeypatch.setattr(host, 'activate_extensions', extensions)
    host.hcu_runtime_plugin()
    host.hcu_runtime_plugin()
    assert calls.count('extensions') == 1
    assert calls.count('mhc-health') == 2
    assert calls.count('indexer-health') == 2
    target.rocm_sparse_attn_prefill = official
    with pytest.raises(bridge.FlashMLACompatibilityError):
        host.require_runtime_healthy()

@pytest.mark.parametrize('failed', [False, True])
def test_fork_adopts_healthy_binding_but_preserves_failure(setup, monkeypatch, failed):
    bridge, target, _, _ = setup
    monkeypatch.setenv(bridge.MODE_VARIABLE, 'native')
    bridge.install()
    if failed:
        monkeypatch.setenv(bridge.MODE_VARIABLE, 'stock')
        with pytest.raises(bridge.FlashMLACompatibilityError): bridge.require_healthy()
        monkeypatch.setenv(bridge.MODE_VARIABLE, 'native')
    context = multiprocessing.get_context('fork')
    receive, send = context.Pipe(duplex=False)
    def child():
        try:
            if not failed:
                with pytest.raises(bridge.FlashMLACompatibilityError, match='child runtime activation'):
                    target.rocm_sparse_attn_prefill(*range(10))
                with pytest.raises(bridge.FlashMLACompatibilityError): bridge.require_healthy()
            bridge.install()
            bridge.require_healthy()
            send.send('healthy')
        except bridge.FlashMLACompatibilityError:
            send.send('refused')
        finally:
            send.close()
    process = context.Process(target=child)
    process.start()
    send.close()
    try:
        assert receive.poll(10), 'child did not report health'
        assert receive.recv() == ('refused' if failed else 'healthy')
        process.join(10)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.terminate()
            process.join(10)
        receive.close()


def test_fresh_interpreter_has_stock_policy_and_no_host_import():
    import os
    from pathlib import Path
    import subprocess
    import sys
    root = str(Path(__file__).resolve().parents[2])
    paths = [root] + [p for p in sys.path if p.endswith(('site-packages', 'dist-packages'))]
    code = f'''import sys
sys.path[:0] = {paths!r}
from hcu_adapter.bridges import vllm_flashmla as b
assert b.install() is False
assert b._publication is None
assert 'vllm' not in sys.modules
assert 'flash_mla' not in sys.modules
print('fresh-stock-ok')
'''
    # The default is native, so drive the stock policy explicitly here.
    environment = dict(os.environ, HCU_ADAPTER_HOST='none',
                       HCU_VLLM_FLASHMLA_PREFILL='stock')
    environment.pop('HCU_DISABLE_OPS', None)
    result = subprocess.run([sys.executable, '-I', '-S', '-c', code],
                            env=environment, text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == 'fresh-stock-ok'


def test_unset_environment_defaults_the_flashmla_tiers_to_native(setup, decode_setup, monkeypatch):
    bridge, _, _, _ = setup
    decode, _, _, _ = decode_setup
    monkeypatch.delenv('HCU_VLLM_FLASHMLA_PREFILL', raising=False)
    monkeypatch.delenv('HCU_VLLM_FLASHMLA_DECODE', raising=False)
    monkeypatch.delenv('HCU_DISABLE_OPS', raising=False)
    # Nothing configured anywhere: both tiers must answer native by default.
    assert hcu_env.resolve('HCU_VLLM_FLASHMLA_PREFILL', host='vllm') == ('native', 'default')
    assert hcu_env.resolve('HCU_VLLM_FLASHMLA_DECODE', host='vllm') == ('native', 'default')
    assert bridge.selected_mode() == 'native'
    assert decode.selected_mode() == 'native'
    # Explicit stock still disables either tier, and kill switch still wins.
    monkeypatch.setenv('HCU_VLLM_FLASHMLA_PREFILL', 'stock')
    monkeypatch.setenv('HCU_VLLM_FLASHMLA_DECODE', 'stock')
    assert bridge.selected_mode() == 'stock'
    assert decode.selected_mode() == 'stock'
    monkeypatch.setenv('HCU_VLLM_FLASHMLA_PREFILL', 'native')
    monkeypatch.setenv('HCU_VLLM_FLASHMLA_DECODE', 'native')
    monkeypatch.setenv('HCU_DISABLE_OPS', 'vllm_flashmla_prefill,vllm_flashmla_decode')
    assert bridge.selected_mode() == 'stock'
    assert decode.selected_mode() == 'stock'


def test_config_and_explicit_env_precedence(setup, monkeypatch):
    bridge, _, _, _ = setup
    hcu_config._STATE['overrides'][bridge.MODE_VARIABLE] = 'native'
    assert hcu_env.resolve(bridge.MODE_VARIABLE) == ('native', 'config')
    monkeypatch.setenv(bridge.MODE_VARIABLE, 'stock')
    assert hcu_env.resolve(bridge.MODE_VARIABLE) == ('stock', 'explicit')
    assert bridge.install() is False


@pytest.mark.parametrize("cache_dtype", ["auto", "bfloat16", "mxfp4_mla", "fp8_ds_mla", "future_cache"])
def test_known_cache_dtype_abi_preserves_scheme_on_fallback(setup, monkeypatch, cache_dtype):
    bridge, target, _, _ = setup
    monkeypatch.setenv(bridge.MODE_VARIABLE, "native")
    from hcu_adapter.kernels import mla_sparse_prefill_dtk
    native_calls, stock_calls = [], []

    def newer(q, kv, indices, topk_length, scale, head_dim, nope_head_dim,
              rope_head_dim, attn_sink, output, ragged_indices=None,
              ragged_indptr=None, kv_cache_dtype="auto"):
        stock_calls.append(kv_cache_dtype)
        return "stock-new"

    target.rocm_sparse_attn_prefill = newer
    monkeypatch.setattr(mla_sparse_prefill_dtk, "try_prefill",
                        lambda **kw: native_calls.append(kw) or False)
    assert bridge.install()
    routed = target.rocm_sparse_attn_prefill
    assert inspect.signature(routed) == inspect.signature(newer)
    # The extended ABI must keep upstream's startup-only policy resolution too.
    policy_lookups = []
    monkeypatch.setattr(bridge, "selected_mode",
                        lambda: policy_lookups.append(True) or "native")
    assert routed(*range(10), kv_cache_dtype=cache_dtype) == "stock-new"
    assert not policy_lookups
    assert stock_calls == [cache_dtype]
    assert len(native_calls) == (1 if cache_dtype in ("auto", "bfloat16") else 0)
    assert all("kv_cache_dtype" not in kw for kw in native_calls)


def test_cache_dtype_abi_wrong_default_refused_before_rebind(setup, monkeypatch):
    bridge, target, _, _ = setup
    monkeypatch.setenv(bridge.MODE_VARIABLE, "native")
    signature = inspect.signature(official)
    params = [*signature.parameters.values(),
              inspect.Parameter("kv_cache_dtype", inspect.Parameter.POSITIONAL_OR_KEYWORD,
                                default="mxfp4_mla")]
    def changed(*args, **kwargs):
        pytest.fail("must not execute changed upstream function")
    changed.__signature__ = signature.replace(parameters=params)
    target.rocm_sparse_attn_prefill = changed
    with pytest.raises(bridge.FlashMLACompatibilityError):
        bridge.install()
    assert target.rocm_sparse_attn_prefill is changed
    assert registry.get(bridge.OP) is None


@pytest.mark.parametrize("query_len,expected_lengths", [(1, [66, 11]), (4, [63, 64, 65, 66, 8, 9, 10, 11])])
def test_dense_e5m2_flattens_mtp_as_single_query_rows(query_len, expected_lengths):
    import torch

    from hcu_adapter.kernels.vllm_dense_flashmla_dtk import expand_decode_rows

    block_table = torch.tensor([[10, 11], [20, 21]], dtype=torch.int32)
    seq_lens = torch.tensor([66, 11], dtype=torch.int32)
    blocks, lengths = expand_decode_rows(block_table, seq_lens, query_len)
    assert lengths.tolist() == expected_lengths
    assert blocks.tolist() == [[10, 11]] * query_len + [[20, 21]] * query_len
    assert lengths.dtype == seq_lens.dtype
    assert blocks.is_contiguous()


@pytest.mark.parametrize('kv_block_size,manager_width,kernel_width', [(64, 66, 66), (256, 17, 68)])
def test_dense_flashmla_full_graph_copies_core_block_table(
    monkeypatch, kv_block_size, manager_width, kernel_width,
):
    import torch
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.kv_cache_interface import MLAAttentionSpec
    from vllm.v1.worker.utils import AttentionGroup

    from hcu_adapter.kernels import vllm_dense_flashmla_dtk as dense

    def init_mla_base(builder, kv_cache_spec, layer_names, vllm_config, device, metadata_cls):
        builder.compilation_config = vllm_config.compilation_config

    def schedule(lengths, *_):
        return lengths.new_zeros((1, 8)), lengths.new_zeros(lengths.numel() + 1)

    monkeypatch.setattr(dense.MLACommonMetadataBuilder, '__init__', init_mla_base)
    monkeypatch.setattr(dense, 'get_mla_decoding_metadata_dense_fp8', schedule)
    config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=4097, get_num_attention_heads=lambda _: 16),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=1, max_num_seqs=1),
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL),
    )
    group = AttentionGroup(
        backend=dense.HcuDenseFlashMLABackend,
        layer_names=['attn'],
        kv_cache_spec=MLAAttentionSpec(
            block_size=kv_block_size, num_kv_heads=1, head_size=576, dtype=torch.uint8,
        ),
        kv_cache_group_id=0,
    )
    group.create_metadata_builders(config, torch.device('cpu'), kernel_block_size=64)
    builder = group.get_metadata_builder()
    manager_table = torch.arange(manager_width, dtype=torch.int32).unsqueeze(0)
    block_table = group.map_to_kernel_block_table(manager_table)
    assert block_table.shape == (1, kernel_width)
    seq_lens = torch.tensor([4097], dtype=torch.int32)
    query_starts = torch.tensor([0, 1], dtype=torch.int32)

    first = builder._build_decode(
        block_table, seq_lens, 4097, query_starts, query_starts, 1, 1, None,
    )
    assert torch.equal(first.block_table, block_table)
    assert first.block_table.data_ptr() != block_table.data_ptr()
    manager_table.add_(1)
    block_table = group.map_to_kernel_block_table(manager_table)
    second = builder._build_decode(
        block_table, seq_lens, 4097, query_starts, query_starts, 1, 1, None,
    )
    assert second.block_table.data_ptr() == first.block_table.data_ptr()
    assert torch.equal(second.block_table, block_table)


@pytest.fixture
def make_dense_flashmla_impl(monkeypatch):
    from vllm.model_executor.layers.attention import mla_attention

    config = SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=1)
    )
    monkeypatch.setattr(mla_attention, 'get_current_vllm_config', lambda: config)

    def make(impl_cls, kv_cache_dtype):
        return impl_cls(
            num_heads=16, head_size=576, scale=0.125, num_kv_heads=1,
            alibi_slopes=None, sliding_window=None, kv_cache_dtype=kv_cache_dtype,
            logits_soft_cap=None, attn_type='decoder', kv_sharing_target_layer_name=None,
            q_lora_rank=1536, kv_lora_rank=512, qk_nope_head_dim=128,
            qk_rope_head_dim=64, qk_head_dim=192, v_head_dim=128, kv_b_proj=None,
        )

    return make


@pytest.fixture
def dense_e5m2_impl(make_dense_flashmla_impl):
    from hcu_adapter.kernels.vllm_dense_flashmla_dtk import DenseE5M2Impl

    return make_dense_flashmla_impl(DenseE5M2Impl, 'fp8_e5m2')


@pytest.mark.parametrize(
    'architecture,cache_dtype,use_sparse,registered',
    [
        ('gfx938', 'fp8_e4m3', False, True),
        ('gfx936', 'fp8_e5m2', False, True),
        ('gfx936', 'auto', False, True),
        ('gfx936', 'bfloat16', False, True),
        ('gfx936', 'auto', True, False),
        ('gfx938', 'auto', False, False),
        ('gfx936', 'fp8_e4m3', False, False),
        ('gfx938', 'fp8_e5m2', False, False),
        ('gfx938', 'fp8_e4m3', True, False),
    ],
)
def test_dense_flashmla_registration_is_arch_dtype_scoped(
    monkeypatch, architecture, cache_dtype, use_sparse, registered,
):
    from vllm.platforms.rocm import RocmPlatform
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    from hcu_adapter.kernels import vllm_dense_flashmla_dtk as dense

    calls = []
    monkeypatch.setattr(host, 'require_runtime_healthy', lambda: None)
    monkeypatch.setattr(host, 'HcuPlatform', None, raising=False)
    monkeypatch.setattr(host, 'detect_hcu', lambda: SimpleNamespace(architecture=architecture))
    monkeypatch.setattr(dense, 'register_backend', lambda dtype='fp8_e5m2': calls.append(dtype))
    monkeypatch.setattr(RocmPlatform, 'get_attn_backend_cls', classmethod(lambda *args: 'stock'))
    config = SimpleNamespace(use_mla=True, use_sparse=use_sparse, kv_cache_dtype=cache_dtype)

    assert host._hcu_platform_class().get_attn_backend_cls(
        AttentionBackendEnum.FLASHMLA, config,
    ) == 'stock'
    assert calls == ([cache_dtype] if registered else [])


def test_dense_e4m3_flashmla_native_query_and_cache_contract(
    monkeypatch, make_dense_flashmla_impl,
):
    import torch
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.attention import mla_attention
    from vllm.v1.attention.backends import registry as vllm_registry

    from hcu_adapter.kernels import vllm_dense_flashmla_dtk as dense

    stock_gather = ops.gather_and_maybe_dequant_cache
    stock_proj_dtype = mla_attention._get_kv_b_proj_input_dtype
    monkeypatch.setattr(vllm_registry, '_ATTN_OVERRIDES', {})
    monkeypatch.setattr(mla_attention, '_get_kv_b_proj_input_dtype', stock_proj_dtype)
    monkeypatch.setattr(ops, 'gather_and_maybe_dequant_cache', stock_gather)
    dense.register_backend('fp8_e4m3')

    backend = vllm_registry.AttentionBackendEnum.FLASHMLA.get_class()
    assert backend is dense.HcuDenseE4M3FlashMLABackend
    assert backend.supported_kv_cache_dtypes == ['fp8_e4m3']
    assert ops.gather_and_maybe_dequant_cache is stock_gather
    assert mla_attention._get_kv_b_proj_input_dtype.__wrapped__ is stock_proj_dtype
    impl = make_dense_flashmla_impl(backend.get_impl_cls(), 'fp8_e4m3')
    assert impl.supports_quant_query_input
    q = torch.zeros((2, 16, 576), dtype=torch.float8_e4m3fn)
    cache = torch.zeros((1, 64, 576), dtype=torch.uint8)
    layer = SimpleNamespace(_q_scale=torch.tensor(0.125), _k_scale=torch.tensor(0.5))
    decode = SimpleNamespace(
        block_table=torch.zeros((2, 1), dtype=torch.int32),
        seq_lens=torch.tensor([28, 29], dtype=torch.int32),
        tile_scheduler_metadata=object(), num_splits=object(),
    )
    captured = {}

    def native(**kwargs):
        captured.update(kwargs)
        return torch.zeros((2, 1, 16, 512)), torch.zeros((2, 16, 1))

    monkeypatch.setattr(dense, 'flash_mla_with_kvcache_fp8', native)
    out, lse = impl.forward_mqa(q, cache, SimpleNamespace(decode=decode), layer)
    assert out.shape == (2, 16, 512) and lse.shape == (2, 16)
    assert captured['q'].shape == (2, 1, 16, 576)
    assert captured['q'].dtype == captured['k_cache'].dtype == torch.float8_e4m3fn
    assert captured['k_cache'].data_ptr() == cache.data_ptr()
    assert captured['cache_seqlens'] is decode.seq_lens
    assert captured['causal'] is True
    assert captured['descale_q'].shape == captured['descale_k'].shape == (1,)
    assert captured['descale_q'].item() == 0.125
    assert captured['descale_k'].item() == 0.5

    writes = []
    monkeypatch.setattr(ops, 'concat_and_cache_mla', lambda *a, **kw: writes.append(kw))
    impl.do_kv_cache_update(
        torch.empty(2, 512), torch.empty(2, 1, 64), cache, torch.arange(2),
        'fp8_e4m3', layer._k_scale,
    )
    assert writes == [{'kv_cache_dtype': 'fp8_e4m3', 'scale': layer._k_scale, 'skip_scale': False}]


def test_dense_e5m2_keeps_queries_unquantized(dense_e5m2_impl):
    assert dense_e5m2_impl.supports_quant_query_input is False


@pytest.mark.parametrize('query_len', [1, 4])
def test_dense_bf16_flashmla_uses_native_causal_decode(
    monkeypatch, make_dense_flashmla_impl, query_len,
):
    import torch
    from vllm.v1.attention.backends import registry as vllm_registry

    from hcu_adapter.kernels import vllm_dense_flashmla_dtk as dense

    monkeypatch.setattr(vllm_registry, '_ATTN_OVERRIDES', {})
    dense.register_backend('auto')
    backend = vllm_registry.AttentionBackendEnum.FLASHMLA.get_class()
    assert backend is dense.HcuDenseBF16FlashMLABackend
    assert backend.supported_kv_cache_dtypes == ['auto', 'bfloat16']
    impl = make_dense_flashmla_impl(backend.get_impl_cls(), 'auto')
    q_nope = torch.zeros((2 * query_len, 16, 512), dtype=torch.bfloat16)
    q_rope = torch.zeros((2 * query_len, 16, 64), dtype=torch.bfloat16)
    cache = torch.zeros((1, 64, 576), dtype=torch.bfloat16)
    blocks = torch.zeros((2, 1), dtype=torch.int32)
    lengths = torch.tensor([31, 47], dtype=torch.int32)
    scheduler_metadata = object()
    monkeypatch.setattr(dense, 'get_mla_metadata', lambda: (scheduler_metadata, None))
    builder_cls = backend.get_builder_cls()
    builder = object.__new__(builder_cls)
    starts = torch.arange(3, dtype=torch.int32) * query_len
    decode = builder._build_decode(blocks, lengths, 47, starts, starts, 2 * query_len,
                                   query_len, None)

    calls = []

    def vendor(**kwargs):
        calls.append(kwargs)
        return torch.zeros((2, query_len, 16, 512)), torch.zeros((2, 16, query_len))

    monkeypatch.setattr(dense, 'flash_mla_with_kvcache', vendor)
    out, lse = impl.forward_mqa(
        (q_nope, q_rope), cache, SimpleNamespace(decode=decode, num_decodes=2), None,
    )
    assert out.shape == (2 * query_len, 16, 512)
    assert lse.shape == (2 * query_len, 16)
    assert len(calls) == 1
    call = calls[0]
    assert call['q'].shape == (2, query_len, 16, 576)
    assert call['q'].dtype == call['k_cache'].dtype == torch.bfloat16
    assert call['k_cache'].data_ptr() == cache.data_ptr()
    assert call['block_table'] is blocks and call['cache_seqlens'] is lengths
    assert call['tile_scheduler_metadata'] is scheduler_metadata
    assert call['causal'] is True and call['is_fp8_kvcache'] is False


@pytest.fixture
def gfx936_device():
    import torch

    if not torch.cuda.is_available() or not torch.version.hip:
        pytest.skip('requires DTK ROCm')
    device = torch.device('cuda')
    if not torch.cuda.get_device_properties(device).gcnArchName.startswith('gfx936'):
        pytest.skip('covers the gfx936 FlashMLA backend')
    return device


@pytest.mark.parametrize('query_len', [1, 4])
def test_dense_bf16_flashmla_graph_reads_live_kv(
    gfx936_device, make_dense_flashmla_impl, query_len,
):
    import torch

    from hcu_adapter.kernels import vllm_dense_flashmla_dtk as dense

    device = gfx936_device
    rng = torch.Generator(device=device).manual_seed(17)
    q = torch.randn((2 * query_len, 16, 576), device=device, generator=rng).bfloat16()
    cache = torch.randn((32, 64, 576), device=device, generator=rng).bfloat16()
    blocks = torch.arange(32, device=device, dtype=torch.int32).view(2, 16)
    seq_lens = torch.tensor([257, 1024], device=device, dtype=torch.int32)
    starts = torch.arange(3, dtype=torch.int32) * query_len
    builder = object.__new__(dense.DenseBF16MetadataBuilder)
    impl = make_dense_flashmla_impl(dense.DenseBF16Impl, 'auto')

    def build():
        decode = builder._build_decode(blocks, seq_lens, 1024, starts, starts,
                                       2 * query_len, query_len, None)
        return SimpleNamespace(decode=decode, num_decodes=2)

    def reference():
        outputs = []
        for request, length in enumerate(seq_lens.tolist()):
            k = cache[blocks[request].long()].flatten(0, 1)[:length].float()
            for column in range(query_len):
                stop = length - query_len + column + 1
                logits = (q[request * query_len + column].float() @ k[:stop].T) * impl.scale
                outputs.append(logits.softmax(dim=-1) @ k[:stop, :512])
        return torch.stack(outputs)

    eager, _ = impl.forward_mqa(q, cache, build(), None)
    torch.testing.assert_close(eager.float(), reference(), atol=0.025, rtol=0.025)
    graph = torch.cuda.CUDAGraph()
    metadata = build()
    with torch.cuda.graph(graph):
        replay, _ = impl.forward_mqa(q, cache, metadata, None)
    graph.replay()
    torch.testing.assert_close(replay, eager)

    q.copy_(q.roll(1, dims=-1))
    blocks.copy_(blocks.flip(1))
    seq_lens.copy_(torch.tensor([67, 521], device=device, dtype=torch.int32))
    graph.replay()
    eager, _ = impl.forward_mqa(q, cache, build(), None)
    torch.testing.assert_close(replay, eager)
    torch.testing.assert_close(replay.float(), reference(), atol=0.025, rtol=0.025)


def test_dense_e5m2_bf16_mtp_graph_matches_reference(gfx936_device, dense_e5m2_impl):
    import torch

    from hcu_adapter.kernels.vllm_dense_flashmla_dtk import (
        expand_decode_rows,
        get_mla_decoding_metadata_dense_fp8,
    )

    device = gfx936_device
    impl = dense_e5m2_impl
    torch.manual_seed(37)
    table = torch.tensor([[0, 1]], dtype=torch.int32, device=device)
    lengths = torch.tensor([68], dtype=torch.int32, device=device)
    blocks, lengths = expand_decode_rows(table, lengths, 4)
    tile, splits = get_mla_decoding_metadata_dense_fp8(lengths, 16, 1)
    metadata = SimpleNamespace(decode=SimpleNamespace(
        block_table=blocks, seq_lens=lengths, tile_scheduler_metadata=tile,
        num_splits=splits,
    ))
    cache = (torch.randn((2, 64, 576), device=device) * 0.2).to(torch.float8_e5m2)
    layer = SimpleNamespace(_k_scale=torch.ones(1, device=device))
    query = torch.randn((4, 16, 576), device=device, dtype=torch.bfloat16) * 0.2
    query_parts = query.split((512, 64), dim=-1)
    out, lse = impl.forward_mqa(query_parts, cache, metadata, layer)

    kv = cache.float().view(-1, 576)
    reference = []
    for q, length in zip(query, lengths.tolist(), strict=True):
        logits = (q.float() @ kv[:length].T) * impl.scale
        reference.append(logits.softmax(dim=-1) @ kv[:length, :512])
    torch.testing.assert_close(out, torch.stack(reference).to(out.dtype), rtol=0.04, atol=0.001)

    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_graph, lse_graph = impl.forward_mqa(query_parts, cache, metadata, layer)
    graph.replay()
    torch.testing.assert_close(out_graph, out, rtol=0, atol=0)
    torch.testing.assert_close(lse_graph, lse, rtol=0, atol=0)


def test_dense_e5m2_prefix_runs_w8a8_projection(gfx936_device, dense_e5m2_impl, monkeypatch):
    import torch
    from compressed_tensors.quantization import QuantizationStrategy
    from vllm import _custom_ops
    from vllm.model_executor import parameter
    from vllm.model_executor.layers.attention import mla_attention
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_int8 import (
        CompressedTensorsW8A8Int8,
    )

    from hcu_adapter.kernels.vllm_dense_flashmla_dtk import (
        wrap_dense_prefix_gather,
        wrap_w8a8_prefill_proj_dtype,
    )

    device = gfx936_device
    impl = dense_e5m2_impl
    proj = torch.nn.Module()
    proj.params_dtype = torch.bfloat16
    proj.scheme = CompressedTensorsW8A8Int8(QuantizationStrategy.CHANNEL, False, True)
    monkeypatch.setattr(parameter, 'get_tensor_model_parallel_rank', lambda: 0)
    monkeypatch.setattr(parameter, 'get_tensor_model_parallel_world_size', lambda: 1)
    with torch.device(device):
        proj.scheme.create_weights(proj, [16 * 256], 512, proj.params_dtype, lambda *_: None)
    with torch.no_grad():
        proj.weight.random_(-8, 8)
        proj.weight_scale.fill_(0.01)
    proj.scheme.process_weights_after_loading(proj)
    proj.forward = lambda x: (proj.scheme.apply_weights(proj, x, None), None)
    impl.kv_b_proj = proj

    dtype_hook = wrap_w8a8_prefill_proj_dtype(mla_attention._get_kv_b_proj_input_dtype)
    assert dtype_hook(SimpleNamespace(weight=proj.weight), False) == torch.int8
    monkeypatch.setattr(mla_attention, '_get_kv_b_proj_input_dtype', dtype_hook)
    monkeypatch.setattr(
        _custom_ops, 'gather_and_maybe_dequant_cache',
        wrap_dense_prefix_gather(_custom_ops.gather_and_maybe_dequant_cache),
    )
    q = torch.zeros((1, 16, 192), dtype=torch.bfloat16, device=device)
    cache = torch.randn((2, 64, 576), device=device).to(torch.float8_e5m2)
    scale = torch.ones(1, device=device)
    chunk = SimpleNamespace(
        num_context_tokens=2, request_slice=slice(0, 1), token_slice=slice(0, 1),
        cu_seq_lens=torch.tensor([0, 2], dtype=torch.int32, device=device),
        token_to_seq=torch.zeros(2, dtype=torch.int32, device=device),
        starts=torch.tensor([63], dtype=torch.int32, device=device),
    )
    prefill = SimpleNamespace(
        q_data_type=q.dtype,
        block_table=torch.tensor([[0, 1]], dtype=torch.int32, device=device),
        chunked_context=SimpleNamespace(
            chunks=[chunk], empty_token_slices=[],
            workspace=torch.empty((2, 576), dtype=q.dtype, device=device),
        ),
        prefill_backend=SimpleNamespace(
            run_prefill_context_chunk=lambda **kwargs: (kwargs['v'], None),
        ),
    )
    actual, _ = impl._compute_prefill_context(q, cache, SimpleNamespace(prefill=prefill), scale)
    activation = torch.stack((cache[0, 63].float(), cache[1, 0].float()))[:, :512]
    expected = proj(activation.to(q.dtype))[0].view(2, 16, 256)[..., 128:]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_dense_e5m2_cache_graph_updates_and_reads_prefix(gfx936_device):
    import torch

    device = gfx936_device

    from hcu_adapter.kernels.vllm_dense_e5m2_cache_triton import (
        gather_dense_e5m2,
        store_dense_e5m2,
    )

    torch.manual_seed(39)
    nope = torch.randn((4, 1024), device=device, dtype=torch.bfloat16)[:, ::2]
    rope = torch.randn((4, 1, 128), device=device, dtype=torch.bfloat16)[:, :, ::2]
    nope[0, 0] = 40000
    cache = torch.zeros((3, 64, 584), device=device, dtype=torch.uint8)[..., :576]
    output = torch.empty((3, 584), device=device, dtype=torch.bfloat16)[:, :576]
    slots = torch.tensor([63, -1, 64, 128], device=device, dtype=torch.int64)
    scale = torch.tensor([0.25], device=device)
    pages = torch.tensor([[0, 1], [2, 0]], device=device, dtype=torch.int32)
    cu_lens = torch.tensor([0, 2, 3], device=device, dtype=torch.int32)
    token_to_seq = torch.tensor([0, 0, 1], device=device, dtype=torch.int32)
    starts = torch.tensor([63, 0], device=device, dtype=torch.int32)

    def cache_io():
        store_dense_e5m2(nope, rope, cache, slots, scale)
        gather_dense_e5m2(cache, output, pages, cu_lens, token_to_seq, 3, scale, starts)

    def check():
        reference = torch.zeros_like(cache)
        for index, slot in enumerate(slots.tolist()):
            if slot >= 0:
                row = torch.cat((nope[index], rope[index, 0])).float() / scale
                reference[slot // 64, slot % 64] = (
                    row.clamp(-57344, 57344).to(torch.float8_e5m2).view(torch.uint8)
                )
        assert torch.equal(cache, reference)
        ref_fp8 = reference.view(torch.float8_e5m2)
        values = torch.stack(
            (ref_fp8[0, 63].float(), ref_fp8[1, 0].float(), ref_fp8[2, 0].float())
        )
        torch.testing.assert_close(output, (values * scale).to(output.dtype), rtol=0, atol=0)

    cache_io()
    check()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        cache_io()
    slots[1] = 65
    scale.fill_(0.5)
    graph.replay()
    check()
