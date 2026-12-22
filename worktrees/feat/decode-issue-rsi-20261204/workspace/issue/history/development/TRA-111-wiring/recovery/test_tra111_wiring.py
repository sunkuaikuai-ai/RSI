#!/usr/bin/env python3
"""CPU-only checks of the plugin's LL-SBO factory and split-stream execution."""

import argparse
import ast
from contextlib import contextmanager
import copy
import importlib
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
PLUGIN = HERE.parents[1] / "_lanes/TRA-111-wiring/vllm-hcu"
BUCKETS = (6, 12, 18, 24, 30, 36, 42, 48, 60, 72, 84, 96, 108, 120, 144,
           168, 192, 216, 240, 252)
FLAG = "VLLM_HCU_DEEPEP_COMBINE_OVERLAP"
DRAFT_KEY = "hcu_dsv41_dspark_draft_backend"
AGRS = "allgather_reducescatter"


def load_definitions(path, names, **bindings):
    """Run the plugin definitions with doubles for Core and the GPU providers."""
    tree = ast.parse(path.read_text(), str(path))
    tree.body = [node for node in tree.body if getattr(node, "name", None) in names]
    namespace = dict(__package__="hcu_vllm_das.moe", **bindings)
    exec(compile(tree, str(path), "exec"), namespace)
    return namespace


class Stream:
    def __init__(self, name):
        self.name = name
        self.deps = set()

    def wait_event(self, event):
        self.deps.update(event.deps)


class Event:
    def record(self, stream):
        self.deps = stream.deps.copy()


class CPUStreams:
    def __init__(self):
        self.main = self.current = Stream("main")
        self.nodes = []
        self.allocations = []
        self.capturing = False

    def Stream(self, device):
        self.allocate("stream")
        return Stream("combine")

    def Event(self):
        self.allocate("event")
        return Event()

    def allocate(self, kind):
        assert not self.capturing, f"{kind} allocated inside capture"
        self.allocations.append(kind)

    @contextmanager
    def stream(self, stream):
        old, self.current = self.current, stream
        try:
            yield
        finally:
            self.current = old

    def current_stream(self, device):
        return self.current

    @staticmethod
    def current_device():
        return 0

    @staticmethod
    def get_device_properties(device):
        return NS(gcnArchName="gfx938", multi_processor_count=64)

    def submit(self, name, callback=None):
        self.nodes.append((name, self.current.name, self.current.deps.copy(), callback))
        self.current.deps.add(len(self.nodes) - 1)
        if callback is not None and not self.capturing:
            callback()

    @contextmanager
    def capture(self):
        start = len(self.nodes)
        self.capturing = True
        try:
            yield
        finally:
            self.capturing = False
        self.graph = self.nodes[start:]

    def replay(self, graph):
        for _, _, _, callback in graph:
            if callback is not None:
                callback()


class Tensor:
    def __init__(self, shape, dtype, gpu=None):
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype
        self.device = 0
        self.gpu = gpu

    def to(self, dtype):
        return self if dtype == self.dtype else Tensor(self.shape, dtype)

    def contiguous(self):
        return self

    def zero_(self):
        self.gpu.submit("zero", lambda: setattr(self, "value", 0))
        return self

    def __getitem__(self, ids):
        return Tensor(ids.shape, self.dtype)


class Delegate:
    pass


class NativePrepare:
    SUPPORTED_HIDDEN_SIZES = (5120,)

    def __init__(self, buffer, capacity, ranks, **routing):
        self.buffer = buffer
        self.max_tokens_per_rank = capacity
        self.ranks = ranks
        self.handles = [None]
        self.use_fp8_dispatch = self.use_ue8m0_dispatch = False
        self.activation_format = "batched"
        for name, value in routing.items():
            setattr(self, name, value)

    def max_num_tokens_per_rank(self):
        return self.max_tokens_per_rank

    def num_dispatchers(self):
        return self.ranks

    def finalize_async(self, *args):
        return self._finalize(*args, do_async=True)

    def _finalize(self, output, expert_output, weights, ids, _, reduction, do_async):
        _, _, hook = self.buffer.low_latency_combine(
            expert_output, ids, weights, self.handles[0],
            out=output, zero_copy=False, async_finish=False, return_recv_hook=do_async,
        )
        return hook, lambda: None


class NativeExperts:
    def __init__(self, moe, quant, max_num_tokens, num_dispatchers):
        self.max_num_tokens = max_num_tokens
        self.num_dispatchers = num_dispatchers
        self.quant_config = quant
        self.w1_scale = self.w2_scale = Tensor((48, 1), "float32")

    def _check(self, *args):
        pass

    @staticmethod
    def moe_problem_size(hidden, w1, w2, ids):
        experts, rows, width = hidden.shape
        return experts, rows, 4608, width, ids.shape[1]


class Wiring:
    def __init__(self, plugin, missing=None):
        self.gpu = CPUStreams()
        self.buffer_options = []
        self.handles = {}
        self.delegate = Delegate()
        self.mock_modules = {}
        self.draft_prepare = object()

        def module(name, **attrs):
            stub = ModuleType(name)
            vars(stub).update(attrs)
            self.mock_modules[name] = stub

        def empty(size, *, device, dtype):
            self.gpu.allocate("signal")
            return Tensor((size,), dtype, self.gpu)

        torch = NS(cuda=self.gpu, Tensor=Tensor, empty=empty, int8="int8",
                   int32="int32", int64="int64", bfloat16="bf16", float32="float32")
        root = plugin / "adapter_extension/src/hcu_vllm_das"
        moe_dir = root / "moe"
        module("torch", **vars(torch))
        module("hcu_vllm_das", __path__=[str(root)])
        module("hcu_vllm_das.moe", __path__=[str(moe_dir)])
        module("hcu_vllm_das.dspark_agrs", make_draft_prepare=lambda *_: self.draft_prepare)
        module("hcu_vllm_das.dspark_graph", token_capacity=lambda _: NS(query_rows=256))
        module("vllm.model_executor.layers.fused_moe.all2all_utils",
               get_ep_all2all_manager=lambda: self.manager)
        module("vllm.model_executor.layers.fused_moe.topk_weight_and_reduce",
               TopKWeightAndReduceDelegate=Delegate)
        module("deep_ep", Buffer=self.buffer_class(missing))

        def get_or_create(options, factory):
            key = tuple(sorted(options.items()))
            if key not in self.handles:
                self.handles[key] = factory(**options)
            return self.handles[key]

        self.manager = NS(world_size=8, dp_world_size=8, internode=False,
                          support_fault_tolerance=False,
                          _make_all2all_kwargs=lambda **kw: {"group": kw["num_ep_ranks"]},
                          handle_cache=NS(get_or_create=get_or_create))
        self.manager.get_handle = lambda kw: get_or_create(
            self.manager._make_all2all_kwargs(**kw), self.mock_modules["deep_ep"].Buffer
        )

        self.moe = NS(moe_parallel_config=NS(ep_size=8, all2all_backend="deepep_low_latency"),
                      max_num_tokens=256, num_experts=384, num_local_experts=48,
                      hidden_dim=5120, experts_per_token=6, intermediate_size_per_partition=2304)
        self.config = NS(parallel_config=NS(use_ubatching=False),
                         speculative_config=NS(method="dspark"), additional_config={DRAFT_KEY: AGRS})
        self.quant = NS(gemm1_clamp_limit=0)
        self.weights = (object(), object())
        self.ops = NS(gemm_masked=self.legacy_gemm if missing == "gemm" else self.gemm,
                      silu_quant_ep=self.quantize)
        self.mk = NS(FusedMoEActivationFormat=NS(BatchedExperts="batched"),
                     ExpertTokensMetadata=lambda counts, _: NS(expert_num_tokens=counts))
        self.plugin = plugin
        self.shared_overlap = (moe_dir / "ct_w4a8_overlap.py").is_file()

        def native_make(moe, routing_tables, all2all_manager=self.manager, **kwargs):
            capacity = moe.max_num_tokens
            buffer = all2all_manager.get_handle(dict(max_num_tokens_per_dp_rank=capacity,
                                                    num_ep_ranks=8, num_local_experts=48))
            return NativePrepare(buffer, capacity, 8, **routing_tables)

        def check_abi(function, names):
            from inspect import signature
            assert set(names) <= signature(function).parameters.keys()

        def plain_experts(moe, quant, weights, ops, prepare):
            return self.runtime["HcuCTMaskedExperts"](
                moe, quant, weights, ops, prepare.max_num_tokens_per_rank(),
                prepare.num_dispatchers(),
            )

        module("hcu_vllm_das.hy4_ll_experts", make_ll_experts=plain_experts)
        module("hcu_vllm_das.moe.clamped_int8_admission",
               masked_qualifier=lambda *args: None)

        self.modules = patch.dict(sys.modules, self.mock_modules)
        self.modules.start()
        try:
            self.backend = importlib.import_module("hcu_vllm_das.dspark_backend")
            self.sbo = importlib.import_module("hcu_vllm_das.moe.ct_w4a8_sbo")
            self.aux = importlib.import_module("hcu_vllm_das.moe.ct_w4a8_overlap") if self.shared_overlap else None
            prepare = load_definitions(
                moe_dir / "ct_w4a8_prepare.py", {"HcuCTLLPrepareAndFinalize"},
                DeepEPLLPrepareAndFinalize=NativePrepare, torch=torch, mk=self.mk,
                _check_quant=lambda _: None, normalize_batched_scales_shape=lambda x, _: x,
                dbo_enabled=lambda: False, dbo_current_ubatch_id=lambda: 0,
                TopKWeightAndReduceDelegate=Delegate,
                active_forward=(self.aux.active_forward if self.aux else None),
            )["HcuCTLLPrepareAndFinalize"]
            self.runtime = load_definitions(
                moe_dir / "ct_w4a8_runtime.py",
                {"make_prepare", "make_experts", "HcuCTMaskedExperts", "HcuCTMaskedOverlapExperts"},
                native_make_prepare_finalize=native_make, _require_abi=check_abi,
                DeepEPLLPrepareAndFinalize=NativePrepare, DeepEPHTPrepareAndFinalize=type("HT", (), {}),
                HcuCTLLPrepareAndFinalize=prepare, _Experts=NativeExperts, mk=self.mk, torch=torch,
                copy=copy,
                hcu_env=NS(resolve=lambda *args, **kw: ("0", None)), get_ops=lambda: self.ops,
                _resize_cache=lambda _, shape: Tensor(shape, "bf16"),
                active_forward=(self.aux.active_forward if self.aux else None),
            )
        except BaseException:
            self.modules.stop()
            raise

    def buffer_class(self, missing):
        wiring = self

        class Buffer:
            def __init__(self, group, *, enable_combine_overlap=False):
                self.overlap = enable_combine_overlap
                wiring.buffer_options.append(enable_combine_overlap)

            @staticmethod
            def is_ll_layered_opt_enabled(ranks):
                return False

            is_ll_layered_develop_enabled = is_ll_layered_opt_enabled

            def low_latency_dispatch(self, x, ids, topk_weight, capacity, experts, *,
                                     quant_type, quant_group_size, fp8_round_scale,
                                     async_finish, return_recv_hook):
                assert (quant_type, quant_group_size, return_recv_hook) == (1, 0, True)
                if self.overlap:
                    assert ids.dtype == "int64"
                rows = 8 * capacity
                counts = Tensor((48,), "int32")
                handle = (ids, topk_weight, counts)
                wiring.gpu.submit("dispatch send")
                received = Tensor((48, rows, 5120), "int8"), Tensor((48, rows, 1), "float32")
                return received, counts, handle, None, lambda: wiring.gpu.submit("dispatch recv")

            def low_latency_combine(self, x, ids, weights, handle, *, out, return_recv_hook,
                                    packed_recv_count=None, comp_signal=None, block_m=None,
                                    threshold=None, num_sms=None, async_finish, zero_copy):
                assert return_recv_hook and not async_finish and not zero_copy
                if self.overlap:
                    assert ids is handle[0] and weights is handle[1]
                    assert packed_recv_count is handle[2]
                    assert comp_signal is self._hcu_w4a8_combine_overlap.signal
                    assert (block_m, threshold, num_sms) == (64, 40, 3)
                else:
                    assert comp_signal is None

                def check_signal():
                    if self.overlap:
                        assert comp_signal.value == threshold

                wiring.gpu.submit("combine send", check_signal)
                return out, None, lambda: wiring.gpu.submit("combine recv")

        if missing == "buffer":
            class LegacyBuffer(Buffer):
                def __init__(self, group):
                    super().__init__(group)

            return LegacyBuffer
        if missing == "combine":
            class LegacyCombine(Buffer):
                def low_latency_combine(self, x, ids, weights, handle, *, out, return_recv_hook,
                                        async_finish, zero_copy):
                    return super().low_latency_combine(
                        x, ids, weights, handle, out=out, return_recv_hook=return_recv_hook,
                        async_finish=async_finish, zero_copy=zero_copy,
                    )

            return LegacyCombine
        return Buffer

    def gemm(self, inputs, weights, output, counts, hint, config=None, *, enable_overlap=False, signal=None):
        if weights[0] is self.weights[0]:
            assert config is None and not enable_overlap and signal is None
            self.gpu.submit("W13")
            return
        assert weights[0] is self.weights[1]
        if enable_overlap:
            assert config == {"MODE": 1017}

        def produce():
            if enable_overlap:
                assert signal.value == 0
                signal.value = 40

        self.gpu.submit("W2", produce)
        return 64, 40

    def legacy_gemm(self, inputs, weights, output, counts, hint):
        return self.gemm(inputs, weights, output, counts, hint)

    def quantize(self, gateup, *, tokens_per_expert):
        self.gpu.submit("quant")
        return Tensor((48, gateup.shape[1], 2304), "int8"), Tensor((), "float32")

    def build(self):
        routes = dict(global_to_physical=Tensor((384,), "int64"),
                      physical_to_global=None, local_expert_global_ids=None)
        prepare = self.runtime["make_prepare"](self.moe, None, routes, self.config)
        experts = self.runtime["make_experts"](self.moe, self.quant, self.weights, self.ops, prepare)
        return prepare, experts

    def build_draft(self):
        moe = NS(moe_parallel_config=NS(all2all_backend=AGRS), num_experts=128)
        return self.runtime["make_prepare"](moe, None, None, self.config)

    def routed(self, prepare, experts, rows):
        x = Tensor((rows, 5120), "bf16")
        ids, weights = Tensor((rows, 6), "int32"), Tensor((rows, 6), "float32")
        recv, receiver = prepare.prepare_async(x, weights, ids, 384, None, False, self.quant)
        recv()
        q, scale, counts, _, _ = receiver()
        expert_out = Tensor(q.shape, "bf16")
        experts.apply(expert_out, q, *self.weights, weights, ids, None, 384, None,
                      scale, None, None, None, counts, False)
        hook, receiver = prepare.finalize_async(x, expert_out, weights, ids, False, self.delegate)
        if hook is not None:
            hook()
        receiver()
        self.gpu.submit("routed ready")
        return x


class WiringTests(unittest.TestCase):
    def fixture(self, enabled, missing=None):
        env = patch.dict(os.environ, {FLAG: "1" if enabled else "0",
                                     "HCU_DSV41_LL_SBO": "0", "ROCSHMEM_BACKEND": "ipc",
                                     "ROCSHMEM_IPC_MNVL": "0", "DEEP_EP_NORMAL_MNVL": "0",
                                     "DEEPEP_TEST_FORCE_ROUTE_MODE": ""})
        self.addCleanup(env.stop)
        env.start()
        wiring = Wiring(PLUGIN, missing)
        self.addCleanup(wiring.modules.stop)
        return wiring

    def test_explicit_agrs_default_off_uses_plain_target(self):
        wiring = self.fixture(False)
        os.environ.pop(FLAG)
        prepare, experts = wiring.build()
        self.assertIs(wiring.build_draft(), wiring.draft_prepare)
        wiring.routed(prepare, experts, 6)
        self.assertEqual(wiring.buffer_options, [False])
        self.assertEqual(wiring.gpu.allocations, [])
        self.assertTrue(all(node[1] == "main" for node in wiring.gpu.nodes))

    def test_missing_provider_keywords_falls_back_before_buffer_creation(self):
        for missing in ("buffer", "combine", "gemm"):
            with self.subTest(missing=missing):
                wiring = self.fixture(True, missing)
                prepare, experts = wiring.build()
                wiring.routed(prepare, experts, 6)
                self.assertEqual(wiring.buffer_options, [False])
                self.assertEqual(wiring.gpu.allocations, [])

    def test_default_native_draft_rejects_sbo_before_buffer_creation(self):
        wiring = self.fixture(True)
        wiring.config.additional_config.clear()
        manager_module = wiring.mock_modules["vllm.model_executor.layers.fused_moe.all2all_utils"]
        with patch.object(wiring.backend, "_validate", return_value=True), patch.object(
                manager_module, "get_ep_all2all_manager", side_effect=AssertionError("manager accessed")
        ):
            with self.assertRaisesRegex(ValueError, "shares the buffer and rocSHMEM backend"):
                wiring.build()
        self.assertEqual(wiring.buffer_options, [])
        self.assertEqual(wiring.gpu.allocations, [])

    def test_default_native_draft_flag_off_preserves_shared_manager(self):
        wiring = self.fixture(False)
        wiring.config.additional_config.clear()
        dspark_ll = importlib.import_module("hcu_vllm_das.dspark_ll")
        manager = NS(world_size=8, get_handle=wiring.manager.get_handle, sbo=False,
                     has_model_entry_reset=lambda experts: experts == 384)
        with patch.object(wiring.backend, "_validate", return_value=True), patch.object(
                dspark_ll, "SharedIPCManager", return_value=manager
        ) as shared:
            prepare, experts = wiring.build()
        shared.assert_called_once_with(wiring.manager, 256, **(
            {"allow_sbo": True} if wiring.shared_overlap else {}
        ))
        wiring.routed(prepare, experts, 6)
        self.assertEqual(wiring.buffer_options, [False])
        self.assertIsNone(prepare.combine_overlap)

    def test_capture_all_buckets_and_replay_with_static_signal(self):
        wiring = self.fixture(True)
        prepare, experts = wiring.build()
        self.assertIs(wiring.build_draft(), wiring.draft_prepare)
        dspark_ll = importlib.import_module("hcu_vllm_das.dspark_ll")
        self.assertFalse(dspark_ll.install_model_entry_reset(None, wiring.config, 384))
        second, _ = wiring.build()
        overlap = prepare.combine_overlap
        signal = overlap.signal
        self.assertIs(overlap, second.combine_overlap)
        self.assertEqual(wiring.buffer_options, [True])
        self.assertEqual(signal.shape, (48 * 32,))
        self.assertEqual(signal.dtype, "int32")

        graphs = []
        previous_recv = None
        for rows in BUCKETS:
            start = len(wiring.gpu.nodes)
            with wiring.gpu.capture():
                wiring.routed(prepare, experts, rows)
            graphs.append(wiring.gpu.graph)
            nodes = {name: (start + i, stream, deps)
                     for i, (name, stream, deps, _) in enumerate(graphs[-1])}
            w2 = nodes["W2"]
            send = nodes["combine send"]
            recv = nodes["combine recv"]
            join = nodes["routed ready"]
            self.assertEqual((w2[1], send[1], recv[1], join[1]),
                             ("main", "combine", "combine", "main"))
            for predecessor in ("dispatch recv", "W13", "quant", "zero"):
                self.assertIn(nodes[predecessor][0], w2[2])
                self.assertIn(nodes[predecessor][0], send[2])
            self.assertNotIn(w2[0], send[2])
            self.assertIn(send[0], recv[2])
            self.assertIn(w2[0], join[2])
            self.assertIn(recv[0], join[2])
            if previous_recv is not None:
                self.assertIn(previous_recv, nodes["zero"][2])
            previous_recv = recv[0]
        for graph in graphs + graphs[::-1]:
            signal.value = -1
            wiring.gpu.replay(graph)
            self.assertIs(overlap.signal, signal)
            self.assertEqual(signal.value, 40)
        self.assertEqual(wiring.gpu.allocations, ["stream", "event", "event", "signal"])

    def test_tra108_aux_stacks_with_separate_stream(self):
        wiring = self.fixture(True)
        if wiring.aux is None:
            self.skipTest("run with --plugin pointing to the stacked TRA-108 checkout")
        prepare, experts = wiring.build()
        gpu = wiring.gpu
        shared_stream = Stream("shared aux")
        start, done = Event(), Event()
        order = NS(MK_INTERNAL_OVERLAPPED=0, MULTI_STREAM_OVERLAPPED=1)
        shared = NS(_hcu_ct_dispatch_branch=NS(stream=shared_stream),
                    _determine_shared_experts_order=lambda _: order.MK_INTERNAL_OVERLAPPED)
        wiring.aux._bind_aux_order(shared, order)
        kernel = NS(prepare_finalize=prepare, apply=lambda **kw: wiring.routed(prepare, experts, 6))
        with patch.dict(os.environ, {"HCU_DSV41_LL_SHARED_OVERLAP": "aux"}):
            self.assertEqual(shared._determine_shared_experts_order(None), order.MULTI_STREAM_OVERLAPPED)
            start.record(gpu.main)
            with gpu.stream(shared_stream):
                shared_stream.wait_event(start)
                gpu.submit("shared")
                done.record(shared_stream)
            wiring.aux.apply_ll_overlap(
                kernel, dict(shared_experts=shared, shared_experts_input=None),
            )
        gpu.main.wait_event(done)
        gpu.submit("output")
        nodes = {name: (i, stream, deps) for i, (name, stream, deps, _) in enumerate(gpu.nodes)}
        self.assertNotIn(nodes["shared"][0], nodes["combine send"][2])
        self.assertNotIn(nodes["shared"][0], nodes["routed ready"][2])
        self.assertIn(nodes["shared"][0], nodes["output"][2])
        self.assertIn(nodes["combine recv"][0], nodes["output"][2])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plugin", type=Path, default=PLUGIN)
    options, unittest_args = parser.parse_known_args()
    PLUGIN = options.plugin.resolve()
    unittest.main(argv=[sys.argv[0], *unittest_args])
