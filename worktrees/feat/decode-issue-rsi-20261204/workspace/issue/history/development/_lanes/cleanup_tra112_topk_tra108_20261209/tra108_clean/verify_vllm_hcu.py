import os
import py_compile
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

OUT = Path("/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/_lanes/cleanup_tra112_topk_tra108_20261209")
VLLM_HCU = OUT / "src/vllm-hcu"


def check_py_compile():
    files = [
        VLLM_HCU / "adapter_extension/src/hcu_vllm_das/dspark_ll.py",
        VLLM_HCU / "adapter_extension/src/hcu_vllm_das/models/dsv41_dspark.py",
        VLLM_HCU / "adapter_extension/src/hcu_vllm_das/models/v41_pcp.py",
    ]
    for f in files:
        py_compile.compile(str(f), doraise=True)
        print(f"py_compile OK: {f.relative_to(VLLM_HCU)}")


def run_pinned_layout_contracts():
    # Ensure stripped DBO module does NOT exist in $OUT/src/vllm-hcu
    dbo_path = VLLM_HCU / "adapter_extension/src/hcu_vllm_das/dsv41_decode_dbo.py"
    assert not dbo_path.exists(), f"Dead DBO file should not exist: {dbo_path}"

    # Load dspark_ll cleanly from $OUT/src/vllm-hcu against container vllm types
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "hcu_vllm_das.dspark_ll",
        str(VLLM_HCU / "adapter_extension/src/hcu_vllm_das/dspark_ll.py"),
    )
    sys.path.insert(0, str(VLLM_HCU / "adapter_extension/src"))
    import hcu_vllm_das.dspark_ll as orig_pkg_dummy  # ensure package exists
    mod = importlib.util.module_from_spec(spec)
    sys.modules["hcu_vllm_das.dspark_ll"] = mod
    spec.loader.exec_module(mod)

    # Check symbols & absence of any DBO symbols
    assert not hasattr(mod, "install_decode_dbo")
    assert hasattr(mod, "_pinned_layout_enabled")
    assert hasattr(mod, "SharedIPCManager")
    assert hasattr(mod, "install_model_entry_reset")

    # Test env contract: default / 1 / 0 / invalid
    for val, expected in [(None, True), ("", True), ("1", True), ("true", True), ("0", False), ("false", False), ("off", False)]:
        with mock.patch.dict(os.environ, {} if val is None else {"HCU_DSV41_LL_PINNED_LAYOUT": val}, clear=False):
            if val is None:
                os.environ.pop("HCU_DSV41_LL_PINNED_LAYOUT", None)
            assert mod._pinned_layout_enabled() is expected, f"env {val!r} mismatch"

    for bad in ("2", "maybe", "invalid"):
        with mock.patch.dict(os.environ, {"HCU_DSV41_LL_PINNED_LAYOUT": bad}):
            try:
                mod._pinned_layout_enabled()
                raise AssertionError(f"Expected ValueError for {bad!r}")
            except ValueError as e:
                assert "HCU_DSV41_LL_PINNED_LAYOUT must be 0 or 1" in str(e)

    # Test SharedIPCManager._maybe_pin_shared_layout + get_handle + clean_at_entry contract with mocks
    import importlib.machinery
    import vllm.model_executor.layers.fused_moe.all2all_utils as a2a_utils
    import hcu_vllm_das.dspark_backend as dspark_backend
    import hcu_vllm_das.dspark_graph as dspark_graph
    assert str(dspark_backend.__file__).startswith(str(VLLM_HCU)), dspark_backend.__file__
    from vllm.distributed.device_communicators.all2all import DeepEPLLAll2AllManager

    class FakeBuffer:
        @staticmethod
        def is_ll_layered_opt_enabled(ws):
            return False
        @staticmethod
        def is_ll_layered_develop_enabled(ws):
            return False
        def __init__(self):
            self.pinned_calls = []
            self.clean_calls = []
        def set_low_latency_layout_num_experts(self, n):
            self.pinned_calls.append(n)
        def clean_low_latency_buffer(self, *args, **kwargs):
            self.clean_calls.append((args, kwargs))

    class FakeNativeManager(DeepEPLLAll2AllManager):
        def __init__(self):
            self.internode = False
            self.world_size = 8
            self.dp_world_size = 8
            self.support_fault_tolerance = False
            self.buf = FakeBuffer()
            self.get_handle_calls = []
        def get_handle(self, kwargs):
            self.get_handle_calls.append(kwargs)
            return self.buf

    fake_deep_ep = types.SimpleNamespace(
        Buffer=FakeBuffer,
        __spec__=importlib.machinery.ModuleSpec("deep_ep", None),
    )
    native = FakeNativeManager()

    # Run with HCU_DSV41_LL_PINNED_LAYOUT=1
    with mock.patch.dict(sys.modules, {"deep_ep": fake_deep_ep}), \
         mock.patch.dict(os.environ, {"HCU_DSV41_LL_PINNED_LAYOUT": "1", "ROCSHMEM_BACKEND": "ipc"}):
        mgr = mod.SharedIPCManager(native, 16, allow_sbo=False)
        b1 = mgr.get_handle(dict(max_num_tokens_per_dp_rank=16, token_hidden_size=5120,
                                num_ep_ranks=8, num_global_experts=128, num_local_experts=16))
        assert b1 is native.buf
        assert native.buf.pinned_calls == [384]
        assert mgr.last_pinned is True

    # Run with HCU_DSV41_LL_PINNED_LAYOUT=0
    native.buf.pinned_calls.clear()
    with mock.patch.dict(sys.modules, {"deep_ep": fake_deep_ep}), \
         mock.patch.dict(os.environ, {"HCU_DSV41_LL_PINNED_LAYOUT": "0", "ROCSHMEM_BACKEND": "ipc"}):
        mgr0 = mod.SharedIPCManager(native, 16, allow_sbo=False)
        b0 = mgr0.get_handle(dict(max_num_tokens_per_dp_rank=16, token_hidden_size=5120,
                                 num_ep_ranks=8, num_global_experts=128, num_local_experts=16))
        assert b0 is native.buf
        assert native.buf.pinned_calls == []
        assert mgr0.last_pinned is False

    # Test install_model_entry_reset hook count: pinned -> 1 clean across multiple entries; unpinned -> 1 clean per entry
    from types import SimpleNamespace
    class FakeModel:
        def __init__(self):
            self.hooks = []
        def register_forward_pre_hook(self, fn):
            self.hooks.append(fn)

    cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                hidden_size=5120, n_routed_experts=384, num_experts_per_tok=6,
                dspark_n_routed_experts=128, dspark_num_experts_per_tok=3, num_hidden_layers=40,
            ),
            hf_config=None,
        ),
        parallel_config=SimpleNamespace(use_ubatching=False),
    )

    for pin_env, expected_cleans in [("1", [1, 1, 1]), ("0", [1, 2, 3])]:
        native_m = FakeNativeManager()
        mdl = FakeModel()
        with mock.patch.dict(sys.modules, {"deep_ep": fake_deep_ep}), \
             mock.patch.dict(os.environ, {"HCU_DSV41_LL_PINNED_LAYOUT": pin_env, "ROCSHMEM_BACKEND": "ipc"}), \
             mock.patch.object(dspark_backend, "native_draft_ll_requested", return_value=True), \
             mock.patch.object(a2a_utils, "get_ep_all2all_manager", return_value=native_m), \
             mock.patch.object(dspark_graph, "token_capacity", return_value=SimpleNamespace(query_rows=16)):
            ok = mod.install_model_entry_reset(mdl, cfg, 128)
            assert ok is True
            counts = []
            for _ in range(3):
                mdl.hooks[0](mdl, ())
                counts.append(len(native_m.buf.clean_calls))
            assert counts == expected_cleans, f"pin={pin_env}: got {counts}, exp {expected_cleans}"
            if pin_env == "1":
                assert native_m.buf.clean_calls[0][0][:3] == (16, 5120, 384)
                assert native_m.buf.clean_calls[0][1]["num_topk"] == 6
            else:
                assert native_m.buf.clean_calls[0][0][:3] == (16, 5120, 128)
                assert native_m.buf.clean_calls[0][1]["num_topk"] == 3

    print("vllm-hcu contract checks (env 0/1/invalid, pinned clean-once, unpinned per-entry, no DBO): PASS")


if __name__ == "__main__":
    check_py_compile()
    run_pinned_layout_contracts()
