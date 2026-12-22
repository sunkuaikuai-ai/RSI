#!/usr/bin/env python3
"""Run TRA-99 against a CPU DeepEP double, or add --cuda for single-card graph replay."""

import argparse
import ast
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
import copy
from enum import Enum, IntEnum
import inspect
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from typing import final
import unittest
from unittest.mock import patch
import weakref


HERE = Path(__file__).resolve().parent
PLUGIN = HERE.parent / "_lanes/TRA-99/vllm-hcu"
CORE = HERE.parents[7] / "vllm"
BUCKETS = (6, 12, 18, 24, 30, 36, 42, 48, 60, 72, 84, 96, 108, 120, 144,
           168, 192, 216, 240, 252)
ENV = "HCU_DSV41_LL_DISPATCH_MODE"
ORDERS = {
    "off": ("send", "recv", "experts", "combine-send", "shared", "combine-recv"),
    "shared-during-dispatch": ("send", "shared", "recv", "experts", "combine-send", "combine-recv"),
    "fused-dispatch": ("dispatch", "experts", "combine-send", "shared", "combine-recv"),
    "fused-combine": ("send", "shared", "recv", "experts", "combine"),
}


class GraphMode(Enum):
    NONE = 0
    PIECEWISE = 1
    FULL = 2


class CpuTensor:
    """Keep one scalar per row for a synthetic constant-width tensor."""

    def __init__(self, shape, dtype, values=()):
        self.shape, self.dtype, self.values = shape, dtype, tuple(values)
        self.ndim, self.device = len(shape), "cpu"

    def __mul__(self, factor):
        return CpuTensor(self.shape, self.dtype, (x * factor for x in self.values))

    def __add__(self, other):
        return CpuTensor(self.shape, self.dtype, (x + y for x, y in zip(self.values, other.values)))


class Delegate:
    pass


class SharedModule:
    def __call__(self, *args):
        return self.forward(*args)


def load_sections(path, namespace, *, names=(), class_methods=None):
    """Execute the real Python bodies with doubles for heavyweight imports."""
    tree = ast.parse(path.read_text(), filename=str(path))
    class_methods = class_methods or {}
    body = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)]
    for node in tree.body:
        target = getattr(node, "name", None)
        if target in names or (
            isinstance(node, ast.Assign) and len(node.targets) == 1
            and getattr(node.targets[0], "id", None) in names
        ):
            body.append(node)
        elif isinstance(node, ast.ClassDef) and target in class_methods:
            wanted = class_methods[target]
            original = node.body
            node.body = [item for item in original if getattr(item, "name", None) in wanted
                         or (isinstance(item, ast.Assign)
                             and getattr(item.targets[0], "id", None) in wanted)]
            body.append(node)
    code = compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])), str(path), "exec")
    exec(code, namespace)


class Buffer:
    def __init__(self, fixture):
        self.fixture = fixture
        self.transport = fixture.device_torch.cuda.Stream() if fixture.device_torch else None

    def _phase(self, split, label, on_stream):
        if split:
            def receive():
                self.fixture.log.append(label + "recv")
                on_stream()
            return receive
        if self.transport is None:
            on_stream()
        else:
            cuda = self.fixture.device_torch.cuda
            main = cuda.current_stream()
            self.transport.wait_stream(main)
            with cuda.stream(self.transport):
                on_stream()
            main.wait_stream(self.transport)
        return None

    def low_latency_dispatch(self, x, ids, topk_weight, capacity, experts, *,
                             quant_type, quant_group_size, fp8_round_scale,
                             async_finish, return_recv_hook):
        assert (capacity, experts, quant_type, quant_group_size, fp8_round_scale, async_finish) == (
            256, 384, 1, 0, False, False
        )
        assert ids is self.fixture.ids and topk_weight is self.fixture.weights
        f = self.fixture
        e, slots, hidden = experts // 8, capacity * 8, x.shape[1]
        handle = NS(received=False)
        if f.device_torch:
            torch = f.device_torch
            staging = torch.empty((1, slots, hidden), device=x.device, dtype=torch.int8)
            q = staging.expand(e, slots, hidden)
            scale = torch.ones((e, slots, 1), device=x.device, dtype=torch.float32)
            counts = torch.empty((e,), device=x.device, dtype=torch.int32)
        else:
            q = CpuTensor((e, slots, hidden), f.torch.int8)
            scale = CpuTensor((e, slots, 1), f.torch.float32)
            counts = CpuTensor((e,), f.torch.int32)

        def receive():
            assert not handle.received
            handle.received = True
            if f.device_torch:
                staging[0, :x.shape[0]].copy_(x)
                counts.fill_(x.shape[0])
            else:
                q.values = x.values

        f.log.append("send" if return_recv_hook else "dispatch")
        return (q, scale), counts, handle, None, self._phase(return_recv_hook, "", receive)

    def low_latency_combine(self, x, ids, weights, handle, *,
                            async_finish, zero_copy, return_recv_hook, out):
        f = self.fixture
        assert ids is f.ids and weights is f.weights
        assert handle.received and not async_finish and not zero_copy
        f.log.append("combine-send" if return_recv_hook else "combine")

        def receive():
            if f.device_torch:
                out.copy_(x * weights[:, :1])
            else:
                out.values = (x * 0.5).values

        return out, None, self._phase(return_recv_hook, "combine-", receive)


class Fixture:
    def __init__(self, plugin, core, device_torch=None):
        self.device_torch = device_torch
        self.capturing, self.has_context = True, True
        self.dbo, self.disable_shared_overlap, self.mode = False, False, GraphMode.NONE
        self.log = []
        self.failure = None
        self.shared_ref = None
        self.torch = device_torch or NS(
            bfloat16="bf16", int8="int8", int32="int32", int64="int64", float32="fp32",
            cuda=NS(is_current_stream_capturing=lambda: self.capturing),
            nn=NS(Module=SharedModule),
        )
        self.ns = dict(
            torch=self.torch, os=os, contextmanager=contextmanager, nullcontext=nullcontext,
            ContextVar=ContextVar, IntEnum=IntEnum, final=final,
            CUDAGraphMode=GraphMode, dbo_enabled=lambda: self.dbo,
            dbo_current_ubatch_id=lambda: 0, dbo_maybe_run_recv_hook=lambda: None,
            is_forward_context_available=lambda: self.has_context,
            get_forward_context=lambda: NS(cudagraph_runtime_mode=self.mode),
            mk=NS(FusedMoEPrepareAndFinalizeModular=object,
                  ExpertTokensMetadata=lambda counts, cpu: NS(expert_num_tokens=counts)),
            FusedMoEMethodBase=object, TopKWeightAndReduceDelegate=Delegate,
        )
        native = core / "vllm/model_executor/layers/fused_moe"
        extension = plugin / "adapter_extension/src/hcu_vllm_das"
        load_sections(native / "prepare_finalize/deepep_ll.py", self.ns, class_methods={
            "DeepEPLLPrepareAndFinalize": (
                "__init__", "SUPPORTED_HIDDEN_SIZES", "topk_indices_dtype", "num_dispatchers",
                "max_num_tokens_per_rank",
                "_map_global_to_physical_ids", "supports_async", "_finalize", "finalize_async",
            ),
        })
        load_sections(native / "runner/shared_experts.py", self.ns, names=("SharedExpertsOrder",),
                      class_methods={"SharedExperts": ("_output_idx", "output", "forward")})
        load_sections(native / "modular_kernel.py", self.ns, class_methods={
            "FusedMoEKernelModularImpl": ("_prepare", "_maybe_apply_shared_experts", "_finalize"),
        })
        load_sections(native / "utils.py", self.ns, names=("normalize_batched_scales_shape",))
        load_sections(extension / "moe/ct_w4a8_prepare.py", self.ns, names=(
            "_check_quant", "_ll_dispatch_schedule", "ll_dispatch_mode", "schedule_ll_dispatch",
        ), class_methods={"HcuCTLLPrepareAndFinalize": (
            "__init__", "prepare_async", "_finalize", "_dispatch_schedule",
        )})
        load_sections(extension / "quantization/ct_w4a8_method.py", self.ns,
                      class_methods={"HcuCTW4A8MoEMethod": ("apply", "_ll_dispatch_capture_mode")})

        self.prep = self.ns["HcuCTLLPrepareAndFinalize"](
            Buffer(self), 256, 8, model_entry_ipc_target=True,
        )
        self.method = self.ns["HcuCTW4A8MoEMethod"]()
        self.method._failed = False
        self.method._packed = NS(state="ready")
        self.method._capacity = 256
        self.method._config = NS(
            compilation_config=NS(cudagraph_capture_sizes=BUCKETS),
            parallel_config=NS(enable_dbo=False, use_ubatching=False),
        )
        self.mk = self.ns["FusedMoEKernelModularImpl"]()
        self.mk.prepare_finalize = self.prep
        self.mk.fused_experts = NS(
            finalize_weight_and_reduce_impl=Delegate, expects_unquantized_inputs=False,
            quant_config=NS(quant_dtype=self.torch.int8, per_act_token_quant=True, block_shape=None),
        )
        self.method.moe_kernel = NS(apply=self.run_modular, prepare_finalize=self.prep)
        self.layer = NS(w13_weight_packed=None, w2_weight_packed=None, activation="silu",
                        global_num_experts=384, expert_map=None, apply_router_weight_on_input=False)
        self.shared = self.ns["SharedExperts"]()
        self.shared.enable_dbo = False
        self.shared._output = [None, None]
        self.shared._layer = self.run_shared
        orders = self.ns["SharedExpertsOrder"]
        self.shared._determine_shared_experts_order = (
            lambda _: orders.NO_OVERLAP if self.disable_shared_overlap else orders.MK_INTERNAL_OVERLAPPED
        )

    def inputs(self, rows, value=2):
        f = self.torch
        if self.device_torch:
            self.ids = f.zeros((rows, 6), device="cuda", dtype=f.int64)
            self.weights = f.full((rows, 6), 0.5, device="cuda", dtype=f.float32)
            return f.full((rows, 5120), value, device="cuda", dtype=f.bfloat16)
        self.ids = CpuTensor((rows, 6), f.int64)
        self.weights = CpuTensor((rows, 6), f.float32)
        return CpuTensor((rows, 5120), f.bfloat16, (value,) * rows)

    def run_shared(self, x):
        self.log.append("shared")
        if self.failure == "shared":
            raise RuntimeError("test shared failure")
        output = x * 3
        self.shared_ref = weakref.ref(output)
        return output

    def run_modular(self, *, hidden_states, topk_weights, topk_ids, global_num_experts,
                    expert_map, apply_router_weight_on_input, shared_experts,
                    shared_experts_input, **_ignored):
        x = hidden_states
        q, _, _, ids, weights = self.mk._prepare(
            x, topk_weights, topk_ids, global_num_experts, expert_map, apply_router_weight_on_input,
        )
        assert self.prep.handles[0].received
        self.log.append("experts")
        if self.failure == "experts":
            raise RuntimeError("test experts failure")
        if self.device_torch:
            fused = q[0, :x.shape[0]].to(x.dtype) * 2
            output = self.device_torch.empty_like(x)
        else:
            fused = q * 2
            output = CpuTensor(x.shape, x.dtype)
        return self.mk._finalize(output, fused, x, weights, ids,
                                 apply_router_weight_on_input, shared_experts, shared_experts_input)

    def forward(self, x):
        # Runner calls NO_OVERLAP before MK and consumes/reset .output afterwards.
        self.shared(x, self.ns["SharedExpertsOrder"].NO_OVERLAP)
        routed = self.method.apply(self.layer, x, self.weights, self.ids, self.shared, x)
        return self.shared.output + routed


class OfflineTests(unittest.TestCase):
    def setUp(self):
        self.f = Fixture(ARGS.plugin, ARGS.core)

    def test_policy(self):
        f = self.f
        with patch.dict(os.environ):
            os.environ.pop(ENV, None)
            self.assertEqual(f.ns["ll_dispatch_mode"](), "off")
            for mode in ORDERS:
                os.environ[ENV] = f" {mode.upper()} "
                self.assertEqual(f.ns["ll_dispatch_mode"](), mode)
            os.environ[ENV] = "unknown"
            with self.assertRaisesRegex(ValueError, ENV):
                f.ns["ll_dispatch_mode"]()

    def test_all_twenty_buckets_and_graph_order(self):
        f = self.f
        for rows in BUCKETS:
            x = f.inputs(rows)
            for mode, order in ORDERS.items():
                with self.subTest(rows=rows, mode=mode), patch.dict(os.environ, {ENV: mode}):
                    f.log.clear()
                    self.assertEqual(f.forward(x).values, (8.0,) * rows)
                    self.assertEqual(tuple(f.log), order)
                    self.assertIsNone(f.ns["_ll_dispatch_schedule"].get())
                    self.assertEqual(f.shared._output, [None, None])
                    self.assertIsNone(f.shared_ref())
            input_ref = weakref.ref(x)
            del x
            self.assertIsNone(input_ref())

    def test_ineligible_path(self):
        f = self.f
        cases = (
            (f, "capturing", False, 42),
            (f, "mode", GraphMode.PIECEWISE, 42),
            (f, "has_context", False, 42),
            (f.method._config.parallel_config, "enable_dbo", True, 42),
            (f.method._config.parallel_config, "use_ubatching", True, 42),
            (f.prep, "model_entry_ipc_target", False, 42),
            (f, "capturing", True, 43),
        )
        for owner, key, value, rows in cases:
            with self.subTest(key=key, rows=rows), patch.object(owner, key, value):
                x = f.inputs(rows)
                f.log.clear()
                with patch.dict(os.environ, {ENV: "fused-combine"}):
                    self.assertEqual(f.forward(x).values, (8.0,) * rows)
                self.assertEqual(tuple(f.log), ORDERS["off"])
        with patch.object(f, "dbo", True), patch.dict(os.environ, {ENV: "fused-dispatch"}):
            self.assertEqual(f.method._ll_dispatch_capture_mode(f.prep, 42), "off")
        with patch.object(f, "mode", GraphMode.FULL), patch.dict(os.environ, {ENV: "fused-dispatch"}):
            self.assertEqual(f.method._ll_dispatch_capture_mode(f.prep, 42), "fused-dispatch")

    def test_respects_core_no_overlap(self):
        f = self.f
        f.disable_shared_overlap = True
        x = f.inputs(42)
        with patch.dict(os.environ, {ENV: "fused-combine"}):
            self.assertEqual(f.forward(x).values, (8.0,) * 42)
        self.assertEqual(tuple(f.log), ("shared", "send", "recv", "experts", "combine-send", "combine-recv"))

    def test_context_is_instance_local_and_restored(self):
        f = self.f
        other = type(f.prep)(f.prep.buffer, 256, 8)
        with f.ns["schedule_ll_dispatch"](f.prep, "fused-dispatch", None):
            self.assertEqual(other._dispatch_schedule(), ("off", None))
            with f.ns["schedule_ll_dispatch"](f.prep, "fused-combine", None):
                self.assertEqual(f.prep._dispatch_schedule(), ("fused-combine", None))
            self.assertEqual(f.prep._dispatch_schedule(), ("fused-dispatch", None))
        self.assertEqual(f.prep._dispatch_schedule(), ("off", None))

    def test_factory_admits_only_owned_target(self):
        f = self.f
        native_type = f.ns['DeepEPLLPrepareAndFinalize']

        def native_factory(*, moe, **_):
            return native_type(f.prep.buffer, moe.max_num_tokens, moe.moe_parallel_config.ep_size)

        f.ns.update(copy=copy, inspect=inspect, native_make_prepare_finalize=native_factory)
        source = ARGS.plugin / 'adapter_extension/src/hcu_vllm_das/moe/ct_w4a8_runtime.py'
        load_sections(source, f.ns, names=('make_prepare', '_require_abi'))
        modules = {
            'hcu_vllm_das.dspark_backend': NS(native_draft_ll_requested=lambda cfg: cfg.shared),
            'hcu_vllm_das.dspark_ll': NS(SharedIPCManager=lambda manager, capacity: manager),
            'hcu_vllm_das.dspark_graph': NS(token_capacity=lambda cfg: NS(query_rows=256)),
            'vllm.model_executor.layers.fused_moe.all2all_utils': NS(
                get_ep_all2all_manager=lambda: NS(has_model_entry_reset=lambda _: entry),
            ),
        }
        with patch.dict(sys.modules, modules):
            for experts, ranks, shared, entry in (
                (384, 8, True, True), (128, 8, True, True), (384, 4, True, True),
                (384, 8, True, False), (384, 8, False, False),
            ):
                with self.subTest(experts=experts, ranks=ranks, shared=shared, entry=entry):
                    topology = NS(all2all_backend='deepep_low_latency', ep_size=ranks)
                    moe = NS(moe_parallel_config=topology, num_experts=experts, max_num_tokens=252)
                    prepare = f.ns['make_prepare'](moe, None, None, NS(shared=shared))
                    self.assertEqual(prepare.model_entry_ipc_target,
                                     shared and entry and experts == 384 and ranks == 8)
                    self.assertEqual(prepare.preserve_agrs_quantization, shared and experts == 128)
                    self.assertEqual(prepare.reset_before_dispatch, shared and not entry)
                    self.assertEqual(prepare.max_tokens_per_rank, 256 if shared else 252)
                    self.assertEqual(moe.max_num_tokens, 252)

    def test_failure_between_send_and_combine(self):
        f = self.f
        x = f.inputs(42)
        for stage in ("shared", "experts"):
            f.failure = stage
            f.log.clear()
            with patch.dict(os.environ, {ENV: "shared-during-dispatch"}):
                with self.assertRaisesRegex(RuntimeError, f"test {stage} failure"):
                    f.forward(x)
            self.assertEqual(f.log.count("recv"), 1)
            self.assertNotIn("combine-send", f.log)
            self.assertEqual(f.shared._output, [None, None])
            self.assertIsNone(f.ns["_ll_dispatch_schedule"].get())
        f.failure = None
        self.assertEqual(f.forward(x).values, (8.0,) * 42)


def run_single_card(plugin, core):
    import torch

    for mode, order in ORDERS.items():
        with patch.dict(os.environ, {ENV: mode}):
            f = Fixture(plugin, core, torch)
            x = f.inputs(42)
            capture_stream = torch.cuda.Stream()
            capture_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(capture_stream):
                f.forward(x)
            torch.cuda.current_stream().wait_stream(capture_stream)
            f.log.clear()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=capture_stream):
                captured_output = f.forward(x)
            assert tuple(f.log) == order, (mode, f.log)
            assert f.shared._output == [None, None]
            assert f.ns["_ll_dispatch_schedule"].get() is None
            f.log.clear()
            for value in (1, 3, 5):
                x.fill_(value)
                graph.replay()
                torch.testing.assert_close(captured_output, torch.full_like(x, value * 4),
                                           rtol=0, atol=0)
                assert not f.log
            torch.cuda.synchronize()
            print(f"single-card mock capture/replay OK: {mode}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plugin", type=Path, default=PLUGIN, help="vllm-hcu worktree with patch")
    parser.add_argument("--core", type=Path, default=CORE, help="vLLM v0.33 source checkout")
    parser.add_argument("--cuda", action="store_true", help="also run a one-device graph with the mock")
    ARGS = parser.parse_args()
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(OfflineTests),
    )
    if not result.wasSuccessful():
        raise SystemExit(1)
    if ARGS.cuda:
        run_single_card(ARGS.plugin, ARGS.core)
