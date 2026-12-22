#!/usr/bin/env python3
"""CPU scheduler tests, or --cuda for single-card graph replay with mock providers."""
from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager
from contextvars import ContextVar
from enum import IntEnum
from functools import lru_cache, partial
from importlib.metadata import PackageNotFoundError
import logging
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS
from typing import final
import unittest
from unittest.mock import patch

import torch

HERE = Path(__file__).resolve().parent
ROOT = next((parent for parent in HERE.parents
             if (parent / "vllm/vllm/model_executor").is_dir()), HERE)
DEFAULT_PLUGIN = (
    ROOT / "worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history"
    / "development/_lanes/TRA-108/vllm-hcu"
)
BUCKETS = (6, 12, 18, 24, 30, 36, 42, 48, 60, 72, 84, 96, 108, 120, 144,
           168, 192, 216, 240, 252)
SBO = "HCU_DSV41_LL_SBO"
SHARED = "HCU_DSV41_LL_SHARED_OVERLAP"
SMS = "HCU_DSV41_LL_SBO_NUM_SMS"
EXPERTS, CAPACITY, RANKS, WIDTH = 3, 257, 2, 8


def read_bodies(path, namespace, *, names=(), classes=None):
    """Execute actual Python scheduling bodies with native imports replaced by doubles."""
    tree = ast.parse(path.read_text(), filename=str(path))
    classes = classes or {}
    body = [
        ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    ]
    for node in tree.body:
        name = getattr(node, "name", None)
        assigned = isinstance(node, ast.Assign) and any(
            getattr(target, "id", None) in names for target in node.targets
        )
        if name in names or assigned:
            body.append(node)
        elif isinstance(node, ast.ClassDef) and name in classes:
            node.body = [item for item in node.body if getattr(item, "name", None) in classes[name]]
            body.append(node)
    exec(compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])),
                 str(path), "exec"), namespace)


class CpuStreams:
    """Track transitive launch dependencies without pretending to run HIP on CPU."""

    def __init__(self):
        self.main = self.current = self.Stream("main")
        self.timeline = []

    def Stream(self, device=None):
        return NS(name=device, predecessors=set())

    @contextmanager
    def stream(self, stream):
        previous, self.current = self.current, stream
        try:
            yield
        finally:
            self.current = previous

    def current_stream(self, device=None):
        return self.current

    @staticmethod
    def get_device_properties(_device):
        return NS(multi_processor_count=64)

    @staticmethod
    def Event():
        class Event:
            def record(self, stream):
                self.predecessors = stream.predecessors.copy()

            def wait(self, stream):
                stream.predecessors.update(self.predecessors)
        return Event()

    def submit(self, name):
        self.timeline.append((name, self.current, self.current.predecessors.copy()))
        self.current.predecessors.add(len(self.timeline) - 1)


class Module:
    def __call__(self, *args):
        return self.forward(*args)


class Delegate:
    pass


class Buffer:
    """Recreate the 1204 split-phase ABI and the signal consumer's per-band contract."""

    def __init__(self, fixture, enable_combine_overlap=False):
        self.f = fixture
        self.enable_combine_overlap = enable_combine_overlap

    def low_latency_dispatch(self, x, ids, weights, capacity, experts, *,
                             quant_type, quant_group_size, fp8_round_scale,
                             async_finish, return_recv_hook):
        f = self.f
        assert (capacity, experts, quant_type, quant_group_size) == (
            CAPACITY, EXPERTS * RANKS, 1, 0)
        assert not async_finish and return_recv_hook and not fp8_round_scale
        assert ids.dtype == torch.int64 and ids.shape == weights.shape
        f.mark("dispatch send")
        n = x.shape[0]
        q = torch.empty((EXPERTS, RANKS * CAPACITY, WIDTH), device=x.device, dtype=torch.int8)
        scales = torch.empty((*q.shape[:2], 1), device=x.device, dtype=torch.float32)
        counts = torch.empty(EXPERTS, device=x.device, dtype=torch.int32)
        handle = NS(ids=ids, weights=weights, counts=counts, received=False)

        def recv():
            f.mark("dispatch recv")
            q[0, :n].copy_(x)
            q[1, :n // 2].copy_(x[:n // 2])
            scales.fill_(1)
            counts[0].fill_(n)
            counts[1].fill_(n // 2)
            counts[2].zero_()
            handle.received = True

        return (q, scales), counts, handle, None, recv

    def low_latency_combine(self, x, ids, weights, handle, *,
                            packed_recv_count=None, comp_signal=None, block_m=-1,
                            threshold=-1, num_sms=-1, zero_copy, async_finish,
                            return_recv_hook, out):
        f = self.f
        assert handle.received and not zero_copy and not async_finish and return_recv_hook
        assert torch.is_tensor(x) and x.is_contiguous()
        assert ids.shape == handle.ids.shape and weights.shape == handle.weights.shape
        f.mark("combine send")
        stream = f.cuda.current_stream()
        f.status = None
        if self.enable_combine_overlap:
            sbo = f.prepare.sbo
            assert ids is handle.ids and weights is handle.weights
            assert packed_recv_count is handle.counts and comp_signal is sbo.signal
            assert (block_m, threshold, num_sms) == (64, f.threshold, f.num_sms)
            assert stream == sbo.branch.stream
            f.status = f.check_signal(comp_signal, packed_recv_count, threshold)
        else:
            assert (packed_recv_count, comp_signal, block_m, threshold, num_sms) == (
                None, None, -1, -1, -1)

        def recv():
            assert f.cuda.current_stream() == stream
            f.mark("combine recv")
            out.copy_(x[0, :out.shape[0]] * weights[:, :1])

        return out, None, recv


class Fixture:
    def __init__(self, enable_sbo=False, device="cpu"):
        self.device = device
        self.threshold = 40
        self.num_sms = int(os.environ.get(SMS, "3"))
        self.cuda = CpuStreams() if device == "cpu" else torch.cuda
        self.dbo = False
        self.skip_overlap = False
        self.fail = None
        self.status = None
        self.abi = (64, self.threshold)
        self.provider = NS(
            **{name: getattr(torch, name) for name in
               ("Tensor", "empty", "ones_like", "int8", "int32", "int64", "float32", "bfloat16")},
            cuda=self.cuda, nn=NS(Module=Module),
        )
        base = NS(
            FusedMoEPrepareAndFinalizeModular=object,
            ExpertTokensMetadata=lambda counts, cpu: NS(expert_num_tokens=counts),
        )
        self.ns = dict(
            torch=self.provider, mk=base, os=os, logging=logging, lru_cache=lru_cache,
            ContextVar=ContextVar, contextmanager=contextmanager, partial=partial, IntEnum=IntEnum,
            final=final, MoERunnerInterface=object,
            PackageNotFoundError=PackageNotFoundError,
            version=lambda package: "1.1.1+dtk2610.torch2130.2612041658.gb3e225",
            __name__="hcu_vllm_das.moe.ct_w4a8_overlap",
            FusedMoEMethodBase=object, _Experts=object, TopKWeightAndReduceDelegate=Delegate,
            dbo_enabled=lambda: self.dbo, dbo_current_ubatch_id=lambda: 0,
            dbo_maybe_run_recv_hook=lambda: None, _resize_cache=lambda ws, shape: ws.view(shape),
            normalize_batched_scales_shape=lambda scales, experts: scales,
        )
        native = ARGS.core / "vllm/model_executor/layers/fused_moe"
        extension = ARGS.plugin / "adapter_extension/src/hcu_vllm_das"
        overlap = ast.parse((extension / "moe/ct_w4a8_overlap.py").read_text())
        overlap.body = [node for node in overlap.body if not isinstance(node, (ast.Import, ast.ImportFrom))
                        or isinstance(node, ast.ImportFrom) and node.module == "__future__"]
        exec(compile(overlap, str(extension / "moe/ct_w4a8_overlap.py"), "exec"), self.ns)
        read_bodies(native / "prepare_finalize/deepep_ll.py", self.ns, classes={
            "DeepEPLLPrepareAndFinalize": (
                "__init__", "topk_indices_dtype", "num_dispatchers", "max_num_tokens_per_rank",
                "_map_global_to_physical_ids", "post_init_setup", "supports_async",
                "_finalize", "finalize_async",
            ),
        })
        read_bodies(native / "runner/shared_experts.py", self.ns, names=("SharedExpertsOrder",),
                    classes={"SharedExperts": ("_output_idx", "output", "forward",
                                               "maybe_forward_async", "wait")})
        read_bodies(native / "modular_kernel.py", self.ns, classes={
            "FusedMoEKernelModularImpl": ("_prepare", "_maybe_apply_shared_experts", "_finalize"),
        })
        read_bodies(native / "runner/moe_runner.py", self.ns, classes={
            "MoERunner": ("_maybe_apply_shared_experts", "_apply_quant_method", "_quant_method"),
        })
        read_bodies(extension / "moe/ct_w4a8_prepare.py", self.ns, names=("_check_quant",),
                    classes={"HcuCTLLPrepareAndFinalize": (
                        "__init__", "post_init_setup", "prepare_async", "finalize_async",
                    )})
        read_bodies(extension / "moe/ct_w4a8_runtime.py", self.ns, classes={
            "HcuCTMaskedExperts": ("apply", "_masked_gemm", "expected_m",
                                   "finalize_weight_and_reduce_impl"),
        })
        read_bodies(extension / "quantization/ct_w4a8_method.py", self.ns,
                    classes={"HcuCTW4A8MoEMethod": ("apply",)})
        read_bodies(extension / "dspark_ll.py", self.ns, classes={
            "SharedIPCManager": ("get_handle",),
        })
        self.ns["_record_layout"] = lambda *args: None
        self.ns["current_stream"] = self.cuda.current_stream
        self.order = self.ns["SharedExpertsOrder"]
        self.mock_imports = {}
        for module in (
            "hcu_vllm_das.moe.ct_w4a8_overlap",
            "vllm.model_executor.layers.fused_moe.runner.shared_experts",
            "vllm.v1.worker.ubatching",
        ):
            self.mock_imports[module] = ModuleType(module)
        self.mock_imports["hcu_vllm_das.moe.ct_w4a8_overlap"].apply_ll_overlap = self.ns["apply_ll_overlap"]
        self.mock_imports["vllm.model_executor.layers.fused_moe.runner.shared_experts"].SharedExpertsOrder = self.order
        self.mock_imports["vllm.v1.worker.ubatching"].dbo_enabled = lambda: self.dbo
        self.prepare = self.ns["HcuCTLLPrepareAndFinalize"](
            Buffer(self, enable_combine_overlap=enable_sbo), CAPACITY, RANKS, enable_sbo=enable_sbo,
        )
        self.prepare.SUPPORTED_HIDDEN_SIZES = (WIDTH,)
        self.experts = self.ns["HcuCTMaskedExperts"]()
        self.experts._check = lambda *args: None
        self.experts.max_num_tokens, self.experts.num_dispatchers = CAPACITY, RANKS
        self.experts.moe_problem_size = lambda q, *_: (EXPERTS, q.shape[1], WIDTH, WIDTH, 2)
        self.experts._small_batch_hint = self.experts._live_row_activation = False
        self.experts.weights = (0, 1)
        self.experts.w1_scale = self.experts.w2_scale = torch.empty((EXPERTS, WIDTH, 1), device=device)
        self.experts.expects_unquantized_inputs = False
        self.experts.supports_packed_ue8m0_act_scales = lambda: False
        self.experts.quant_config = NS(quant_dtype=torch.int8, per_act_token_quant=True,
                                       block_shape=None, gemm1_clamp_limit=None)
        self.experts.ops = NS(gemm_masked=self.gemm, silu_quant_ep=self.activate)
        self.prepare.post_init_setup(self.experts)
        self.mk = self.ns["FusedMoEKernelModularImpl"]()
        self.mk.prepare_finalize, self.mk.fused_experts = self.prepare, self.experts
        self.method = self.ns["HcuCTW4A8MoEMethod"]()
        self.method._failed, self.method._packed, self.method._capacity = False, NS(state="ready"), CAPACITY
        self.method.is_monolithic = False
        self.method.topk_indices_dtype = torch.int64
        self.method.moe_kernel = NS(apply=self.modular, prepare_finalize=self.prepare)
        self.layer = NS(w13_weight_packed=None, w2_weight_packed=None, activation="silu",
                        global_num_experts=EXPERTS * RANKS, expert_map=None,
                        apply_router_weight_on_input=False, quant_method=self.method)
        self.layer.forward_modular = lambda **kwargs: self.method.apply(self.layer, **kwargs)

        self.shared = self.ns["SharedExperts"]()
        self.shared.enable_dbo, self.shared._output = False, [None, None]
        self.shared._layer = self.shared_mlp
        self.shared._stream = self.cuda.Stream(device=self.device)
        self.shared._input_ready_event = [self.cuda.Event()]
        self.shared._output_ready_event = [self.cuda.Event()]
        self.shared._hcu_ct_dispatch_branch = self.ns["StreamBranch"](self.shared._stream)
        self.shared._determine_shared_experts_order = lambda _: (
            self.order.NO_OVERLAP if self.skip_overlap else self.order.MK_INTERNAL_OVERLAPPED
        )
        self.ns["_bind_aux_order"](self.shared, self.order)
        self.runner = self.ns["MoERunner"]()
        self.runner.routed_experts, self.runner._shared_experts = self.layer, self.shared
        self.runner.router = NS(select_experts=self.select_experts)

    def mark(self, name):
        if self.device == "cpu":
            self.cuda.submit(name)

    def select_experts(self, **_kwargs):
        self.mark("router")
        return self.weights, self.ids

    def inputs(self, rows):
        self.ids = torch.empty((rows, 2), device=self.device, dtype=torch.int64)
        self.ids[:, 0].fill_(0)
        self.ids[:, 1].fill_(1)
        self.weights = torch.full((rows, 2), 0.5, device=self.device, dtype=torch.float32)
        return torch.full((rows, WIDTH), 2, device=self.device, dtype=torch.bfloat16)

    def shared_mlp(self, x):
        self.mark("shared")
        if self.fail == "shared":
            raise RuntimeError("mock shared failure")
        return x * 3

    def activate(self, x, tokens_per_expert):
        self.mark("activation")
        return x.to(torch.int8), torch.empty_like(x[..., :1], dtype=torch.float32)

    def gemm(self, inputs, weights, output, counts, _hint, *, enable_overlap=False, signal=None):
        self.mark("down" if weights[0] else "gateup")
        n = self.weights.shape[0]
        for expert, count in enumerate((n, n // 2)):
            output[expert, :count].copy_(inputs[0][expert, :count] * (2 if weights[0] else 1))
        if not enable_overlap:
            assert signal is None
            return None
        assert weights[0] == 1 and signal is self.prepare.sbo.signal
        assert signal.shape == (EXPERTS * ((CAPACITY * RANKS + 63) // 64),)
        assert signal.dtype == torch.int32
        if self.device == "cpu":
            assert torch.equal(signal, torch.zeros_like(signal))
            self.signal_values(signal, counts, self.threshold, publish=True)
        else:
            self.gpu_signals(signal, counts, self.threshold, None, publish=True)
        return self.abi

    @staticmethod
    def signal_values(signal, counts, threshold, *, publish=False):
        bands = signal.numel() // counts.numel()
        offsets = torch.arange(bands) * 64
        expected = (offsets < counts[:, None]).to(torch.int32).flatten() * threshold
        if publish:
            signal.copy_(expected)
        else:
            assert torch.equal(signal, expected)

    def check_signal(self, signal, counts, threshold):
        if self.device == "cpu":
            self.signal_values(signal, counts, threshold)
            return None
        status = torch.empty(1, device=signal.device, dtype=torch.int32)
        self.gpu_signals(signal, counts, threshold, status, publish=False)
        return status

    def modular(self, *, hidden_states, w1, w2, topk_weights, topk_ids, activation,
                global_num_experts, expert_map, apply_router_weight_on_input,
                shared_experts, shared_experts_input):
        x = hidden_states
        out = torch.empty_like(x)
        q, scale, meta, ids, weights = self.mk._prepare(
            x, topk_weights, topk_ids, global_num_experts, expert_map, apply_router_weight_on_input,
        )
        stage = torch.empty(q.shape, dtype=x.dtype, device=x.device)
        fused = torch.empty_like(stage)
        self.experts.apply(fused, q, w1, w2, weights, ids, activation, global_num_experts,
                           expert_map, scale, None, stage, None, meta, apply_router_weight_on_input)
        return self.mk._finalize(out, fused, x, weights, ids, apply_router_weight_on_input,
                                 shared_experts, shared_experts_input)

    def run(self, x):
        with patch.dict(sys.modules, self.mock_imports):
            pending = self.shared.maybe_forward_async(x)
            shared, routed = self.runner._apply_quant_method(x, None, x, shared_experts_overlapping=pending)
        self.mark("add")
        return shared + routed

    @contextmanager
    def forbid_host_read(self):
        original_zero = torch.Tensor.zero_

        def zero(tensor):
            if self.prepare.sbo is not None and tensor is self.prepare.sbo.signal:
                self.mark("signal zero")
            return original_zero(tensor)

        with patch.object(torch.Tensor, "zero_", zero), patch.object(
            torch.Tensor, "item", side_effect=AssertionError("item"),
        ):
            yield


class OfflineTests(unittest.TestCase):
    def test_flags_and_ep8_capacity_fallback(self):
        f = Fixture()
        enabled_for, shared_mode = f.ns["sbo_enabled_for"], f.ns["shared_mode"]
        with patch.dict(os.environ, clear=True):
            self.assertEqual(shared_mode(), "off")
            self.assertFalse(enabled_for(32))
            enabled_for.cache_clear()
            os.environ[SBO] = "1"
            with self.assertLogs("vllm.hcu_vllm_das.moe.ct_w4a8_overlap", level="WARNING"):
                self.assertFalse(enabled_for(48))
            enabled_for.cache_clear()
            build = f.ns["version"]("deep_ep")
            f.ns["_VERIFIED_LEGACY_SBO_WHEELS"][build] = 40
            self.assertTrue(enabled_for(40))
            with self.assertLogs("vllm.hcu_vllm_das.moe.ct_w4a8_overlap", level="WARNING"):
                self.assertFalse(enabled_for(48))
            for mode in ("aux", "off", "dispatch"):
                os.environ[SHARED] = mode.upper()
                self.assertEqual(shared_mode(), mode)
            with patch.dict(os.environ, {SHARED: "unknown"}):
                with self.assertRaisesRegex(ValueError, SHARED):
                    shared_mode()
            with patch.dict(os.environ, {SBO: "unknown"}):
                with self.assertRaisesRegex(ValueError, SBO):
                    enabled_for(32)
            with patch.dict(os.environ, {SMS: "64"}):
                with self.assertRaisesRegex(ValueError, SMS):
                    f.ns["DownCombine"]("cpu", 48, 2048)
            sbo = f.ns["DownCombine"]("cpu", 48, 2048)
            self.assertEqual(sbo.signal.shape, (1536,))

    def test_buffer_cache_keeps_draft_and_other_callers_on_native_abi(self):
        f = Fixture()
        options_seen = []
        standard, overlap, draft = object(), object(), object()

        def make_buffer(*, enable_combine_overlap):
            self.assertTrue(enable_combine_overlap)
            return overlap

        def get_or_create(options, constructor):
            options_seen.append(options)
            return constructor(enable_combine_overlap=options["enable_combine_overlap"])

        manager = f.ns["SharedIPCManager"].__new__(f.ns["SharedIPCManager"])
        manager.capacity, manager.world_size, manager.sbo = 256, 8, False
        manager.native = NS(
            get_handle=lambda args: standard if args["num_global_experts"] == 384 else draft,
            _make_all2all_kwargs=lambda **kwargs: kwargs,
            handle_cache=NS(get_or_create=get_or_create),
        )
        kwargs = dict(max_num_tokens_per_dp_rank=256, token_hidden_size=5120,
                      num_ep_ranks=8, num_global_experts=384, num_local_experts=48)
        self.assertIs(manager.get_handle(kwargs), standard)
        draft_args = dict(kwargs, num_global_experts=128, num_local_experts=16)
        self.assertIs(manager.get_handle(draft_args), standard)
        self.assertEqual(options_seen, [])
        # Exercise a hypothetical admitted provider with the same factory protocol.
        manager.sbo = True
        with patch.dict(sys.modules, {"deep_ep": NS(Buffer=make_buffer)}):
            self.assertIs(manager.get_handle(kwargs), overlap)
            self.assertIs(manager.get_handle(draft_args), draft)
        self.assertEqual(len(options_seen), 1)
        self.assertNotIn("enable_combine_overlap", kwargs)

    def test_modes_all_buckets_and_dependency_edges(self):
        for enable_sbo in (False, True):
            for mode in ("off", "dispatch", "aux"):
                with patch.dict(os.environ, {SHARED: mode, SMS: "5"}):
                    f = Fixture(enable_sbo)
                    previous_recv = None
                    for rows in BUCKETS:
                        with self.subTest(sbo=enable_sbo, mode=mode, rows=rows):
                            x = f.inputs(rows)
                            first = len(f.cuda.timeline)
                            with f.forbid_host_read():
                                out = f.run(x)
                            self.assertTrue(torch.equal(out, x * 4))
                            current = {name: (idx, stream, deps)
                                       for idx, (name, stream, deps) in
                                       enumerate(f.cuda.timeline[first:], first)}
                            send, recv = current["dispatch send"], current["dispatch recv"]
                            shared, down = current["shared"], current["down"]
                            combine, receive, add = (current[name] for name in
                                                     ("combine send", "combine recv", "add"))
                            self.assertIn(send[0], recv[2])
                            self.assertIn(recv[0], down[2])
                            self.assertIn(shared[0], add[2])
                            self.assertIn(receive[0], add[2])
                            self.assertIs(combine[1], receive[1])
                            if mode == "dispatch":
                                self.assertIn(send[0], shared[2])
                                self.assertNotIn(recv[0], shared[2])
                                self.assertIsNot(shared[1], send[1])
                            elif mode == "aux":
                                self.assertNotIn(current["router"][0], shared[2])
                                self.assertLess(shared[0], current["router"][0])
                                self.assertIsNot(shared[1], send[1])
                            else:
                                self.assertLess(combine[0], shared[0])
                                self.assertIs(shared[1], send[1])
                            if enable_sbo:
                                zero = current["signal zero"]
                                self.assertIn(current["activation"][0], combine[2])
                                self.assertIn(zero[0], combine[2])
                                self.assertIn(zero[0], down[2])
                                if previous_recv is not None:
                                    self.assertIn(previous_recv, zero[2])
                                previous_recv = receive[0]
                                self.assertNotIn(down[0], combine[2])
                                self.assertLess(down[0], combine[0])
                                self.assertIsNot(down[1], combine[1])
                            else:
                                self.assertIn(down[0], combine[2])
                            self.assertIsNone(f.ns["active_forward"]())
                            self.assertEqual(f.shared._output, [None, None])

    def test_shared_safety_gate_preserves_native_order(self):
        for mode in ("dispatch", "aux"):
            with patch.dict(os.environ, {SHARED: mode}):
                f = Fixture()
                f.skip_overlap = True
                x = f.inputs(6)
                self.assertTrue(torch.equal(f.run(x), x * 4))
                first, *_ = f.cuda.timeline
                self.assertEqual(first[0], "shared")
                self.assertIs(first[1], f.cuda.main)

    def test_shared_modes_work_with_preexisting_prepare(self):
        f = Fixture()
        del f.prepare.sbo
        for mode in ("dispatch", "aux", "off"):
            with patch.dict(os.environ, {SHARED: mode}):
                x = f.inputs(6)
                self.assertTrue(torch.equal(f.run(x), x * 4))

    def test_model_binding_is_target_only_and_idempotent(self):
        f = Fixture()
        f.ns["__package__"] = "hcu_vllm_das.moe"
        f.method._backend, f.method.moe = "deepep_low_latency", NS(num_experts=384)
        f.runner.shared_experts = f.shared
        del f.shared._hcu_ct_dispatch_branch
        original_order = lambda _: f.order.MK_INTERNAL_OVERLAPPED
        f.shared._determine_shared_experts_order = original_order

        class SharedMLP:
            gate_up_proj = NS(tp_size=1)
            down_proj = NS(tp_size=1, reduce_results=False)

        f.shared._layer = SharedMLP()
        model = NS(modules=lambda: (f.runner,))
        modules = dict(f.mock_imports)
        modules.update({
            "vllm.model_executor.layers.fused_moe.runner.moe_runner": NS(MoERunner=type(f.runner)),
            "vllm.models.deepseek_v4.amd.model": NS(DeepseekV4MLP=SharedMLP),
            "hcu_vllm_das.quantization.ct_w4a8_method": NS(HcuCTW4A8MoEMethod=type(f.method)),
        })
        with patch.dict(sys.modules, modules):
            with patch.dict(os.environ, {SHARED: "off"}):
                f.ns["bind_shared_overlap"](model)
            self.assertFalse(hasattr(f.shared, "_hcu_ct_dispatch_branch"))
            with patch.dict(os.environ, {SHARED: "aux"}):
                f.method.moe.num_experts = 128
                f.ns["bind_shared_overlap"](model)
                self.assertFalse(hasattr(f.shared, "_hcu_ct_dispatch_branch"))
                f.method.moe.num_experts = 384
                f.ns["bind_shared_overlap"](model)
                branch = f.shared._hcu_ct_dispatch_branch
                determine = f.shared._determine_shared_experts_order
                f.ns["bind_shared_overlap"](model)
                self.assertIs(f.shared._hcu_ct_dispatch_branch, branch)
                self.assertIs(f.shared._determine_shared_experts_order, determine)
                self.assertEqual(determine(None), f.order.MULTI_STREAM_OVERLAPPED)

    def test_outside_verified_signal_layout_never_launches_send(self):
        with patch.dict(os.environ, {SHARED: "off"}):
            f = Fixture(enable_sbo=True)
            f.abi = (16, 40)
            with self.assertRaisesRegex(RuntimeError, "signal layout"):
                f.run(f.inputs(6))
            self.assertNotIn("combine send", [name for name, *_ in f.cuda.timeline])
            self.assertIsNone(f.ns["active_forward"]())

    def test_callbacks_are_drained_on_shared_failure(self):
        for mode, send, recv in (("dispatch", "dispatch send", "dispatch recv"),
                                 ("off", "combine send", "combine recv")):
            with patch.dict(os.environ, {SHARED: mode}):
                f = Fixture(enable_sbo=True)
                f.fail = "shared"
                with self.assertRaisesRegex(RuntimeError, "mock shared failure"):
                    f.run(f.inputs(6))
                operations = [name for name, *_ in f.cuda.timeline]
                self.assertLess(operations.index(send), operations.index(recv))
                self.assertIsNone(f.ns["active_forward"]())
                self.assertEqual(f.shared._output, [None, None])
                f.fail = None
                x = f.inputs(6)
                self.assertTrue(torch.equal(f.run(x), x * 4))


def graph_signals():
    import triton
    import triton.language as language

    globals()["tl"] = language

    @triton.jit
    def signal_kernel(SIGNAL, COUNTS, STATUS, THRESHOLD: tl.constexpr,
                      BANDS: tl.constexpr, LENGTH: tl.constexpr,
                      BLOCK: tl.constexpr, PUBLISH: tl.constexpr):
        i = tl.arange(0, BLOCK)
        count = tl.load(COUNTS + i // BANDS, i < LENGTH, other=0)
        live = (i < LENGTH) & ((i % BANDS) * 64 < count)
        if PUBLISH:
            tl.atomic_xchg(SIGNAL + i, THRESHOLD, live, sem="release")
        else:
            value = tl.atomic_add(SIGNAL + i, 0, live, sem="acquire")
            missing = tl.sum((live & (value != THRESHOLD)).to(tl.int32), 0)
            attempts = 0
            while (missing != 0) & (attempts < 100000):
                value = tl.atomic_add(SIGNAL + i, 0, live, sem="acquire")
                missing = tl.sum((live & (value != THRESHOLD)).to(tl.int32), 0)
                attempts += 1
            tl.store(STATUS, missing)

    def launch(signal, counts, threshold, status, *, publish):
        n = signal.numel()
        signal_kernel[(1,)](signal, counts, signal if status is None else status,
                            threshold, n // counts.numel(), n, triton.next_power_of_2(n), publish)
    return launch


def graph_replay():
    if not torch.cuda.is_available():
        raise RuntimeError("--cuda requires one CUDA/ROCm device")
    torch.cuda.set_device(ARGS.device)
    launch_signals = graph_signals()
    torch.cuda.reset_peak_memory_stats()
    for enable_sbo in (False, True):
        for mode in ("off", "dispatch", "aux"):
            with patch.dict(os.environ, {SHARED: mode, SMS: "3"}):
                f = Fixture(enable_sbo, device="cuda")
                f.gpu_signals = launch_signals
                main = torch.cuda.Stream()
                main.wait_stream(torch.cuda.current_stream())
                graphs = []
                for rows in BUCKETS:
                    x = f.inputs(rows)
                    main.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(main):
                        f.run(x)
                    main.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=main):
                        with f.forbid_host_read():
                            replay_out = f.run(x)
                    graphs.append((graph, x, f.ids, f.weights, replay_out, f.status))
                for iteration, order in enumerate((graphs, graphs[::-1], graphs[::2] + graphs[1::2])):
                    for graph, x, _ids, _weights, out, status in order:
                        with torch.cuda.stream(main):
                            x.fill_(iteration + 1)
                            graph.replay()
                        main.synchronize()
                        assert torch.equal(out, x * 4), (enable_sbo, mode, x.shape, iteration)
                        if status is not None:
                            assert torch.equal(status, torch.zeros_like(status)), "signal timed out"
                del graphs, graph, f, replay_out, x, _ids, _weights, out, status
    peak = torch.cuda.max_memory_reserved()
    assert peak < 2 * 1024**3, f"peak reserved bytes {peak}"
    print(f"CUDA Graph mock replay passed for 20 buckets x 6 modes x 3 replays, reserved peak {peak} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plugin", type=Path, default=DEFAULT_PLUGIN)
    parser.add_argument("--core", type=Path, default=ROOT / "vllm")
    parser.add_argument("--cuda", action="store_true", help="also run one-GPU CUDA Graph mock replay")
    parser.add_argument("--device", type=int, default=0, help="logical device for --cuda")
    ARGS = parser.parse_args()
    torch.set_num_threads(1)
    program = unittest.main(argv=[sys.argv[0]], exit=False, verbosity=2)
    if not program.result.wasSuccessful():
        sys.exit(1)
    if ARGS.cuda:
        graph_replay()
