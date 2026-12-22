#!/usr/bin/env python3
"""Offline tests for the startup ports, replaying the frozen Core sources."""

import argparse
import ast
import copyreg
import functools
import inspect
import io
import linecache
import os
import pickle
import subprocess
import sys
import unittest
from array import array
from collections.abc import Iterable, Iterator
from concurrent.futures import Future
from contextlib import contextmanager, nullcontext
from copy import copy
from dataclasses import dataclass, replace
from pathlib import Path
from random import Random
from types import ModuleType, SimpleNamespace as NS
from typing import Any
from unittest.mock import patch

sys.dont_write_bytecode = True
for variable in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
    os.environ[variable] = ""

import numpy as np
import torch
import torch.nn.functional as F


RANKS = 8
WIDTH = 8
RUNNER = "vllm.v1.worker.gpu.model_runner"
PCP = "vllm.v1.worker.gpu.pcp_manager"
EXE = "vllm.v1.executor.multiproc_executor"
DAS = "hcu_vllm_das"
TRA80 = "ac16089b56c7b870d45c377adedb673c2342ae77"
TRA79 = "dfab1733a314f5d6856d2b00ac63b44c0985a58d"
SHAPES = (
    ("4K batch", [4096] * 8, [0] * 8, [1] * 8),
    ("64K prefix-hit suffix", [6656], [58880], [1]),
    ("64K unequal progress", [6656, 6400, 5297, 4311, 3081, 7023],
     [58880, 59136, 60239, 61225, 62455, 58880], [1] * 6),
    ("short prefill with empty ranks", [1, 2, 3], [0, 0, 0], [1] * 3),
)
BASE_PREFILL_ENV = {
    "VLLM_HCU_PREFILL_INDEXER_METADATA_REUSE": "0",
    "VLLM_HCU_PREFILL_UVA_TOKEN_IDS": "0",
}


def module(name, **bindings):
    if name not in sys.modules:
        owner, _, leaf = name.rpartition(".")
        target = sys.modules[name] = ModuleType(name)
        target.__package__ = owner
        target.__path__ = []
        if owner:
            setattr(module(owner), leaf, target)
    target = sys.modules[name]
    vars(target).update(bindings)
    return target


def load(path, target, selections=None, *, source=None, postpone_annotations=False):
    """Compile only the archived definitions needed for CPU replay."""
    filename = str(path)
    source = path.read_text() if source is None else source
    tree = ast.parse(source, filename)
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    if selections is not None:
        tree.body = [node for node in tree.body if getattr(node, "name", None) in selections]
        assert {node.name for node in tree.body} == set(selections)
        for node in tree.body:
            methods = selections[node.name]
            if methods is not None:
                node.body = [item for item in node.body if getattr(item, "name", None) in methods]
                assert {item.name for item in node.body} == set(methods)
    if postpone_annotations:
        tree.body.insert(0, ast.parse("from __future__ import annotations").body[0])
    target.__file__ = filename
    exec(compile(tree, filename, "exec", dont_inherit=True), vars(target))


def read_core(commit, path):
    repo = HISTORY / "TRA-80/worktrees/vllm"
    return subprocess.check_output(
        ["git", "-C", str(repo), "show", f"{commit}:vllm/{path}"], text=True,
    )


def fixture_modules():
    archive = HISTORY / "TRA-80"
    archived_gpu = archive / "installed/v1/worker/gpu"
    helpers = module("tra_port_helpers", wraps=functools.wraps, nn=torch.nn)
    eplb_path = "v1/worker/gpu/eplb_utils.py"
    load(Path(eplb_path), helpers, {"step_eplb_after": None},
         source=read_core(f"{TRA80}^", eplb_path), postpone_annotations=True)
    load(archived_gpu / "spec_decode/utils.py", helpers,
         {"get_drafter_hidden_states": None}, postpone_annotations=True)
    pcp = module(PCP, torch=torch, np=np, dataclass=dataclass, replace=replace, Iterator=Iterator,
                 async_tensor_h2d=lambda a, device: torch.as_tensor(a, device=device))
    load(archive / f"{PCP}.base.py", pcp, {"RankSegment": None, "PCPManager": {
        "_reorder_segments", "replicated_requests", "_iter_rank_chunks",
        "_get_rank_segments", "_build_batch_layout", "global_batch",
        "restore_hidden_states", "restore_for_sampling",
    }}, postpone_annotations=True)
    load(archive / "installed/models/deepseek_v41/amd/dspark.py", helpers,
         {"DSparkDeepseekV4Model": {"combine_hidden_states"}}, postpone_annotations=True)

    replay = module("tra_port_pcp_replay", torch=torch, F=F, np=np, NS=NS, dataclass=dataclass,
                    N=RANKS, WIDTH=WIDTH)
    # Reuse the previously frozen eight-rank fixture and its bitwise checks
    # without importing its RSI driver or reading the main plugin worktree.
    load(archive / "check_candidate.py", replay, {
        "UnquantizedLinearMethod": None, "ReplicatedLinear": None, "Batch": None,
        "byte_equal": None, "prove_packet_and_calls": None,
    })

    class AliasModel:
        def combine_hidden_states(self, states):
            return self.model.combine_hidden_states(states)

    module("vllm.model_executor.layers.linear", ReplicatedLinear=replay.ReplicatedLinear,
           UnquantizedLinearMethod=replay.UnquantizedLinearMethod)
    layer_split = module(f"{DAS}.layer_split_config", KEY="hcu_layer_split")
    load(PLUGIN / "layer_split_config.py", layer_split, {"layer_split_enabled": None},
         postpone_annotations=True)
    module(f"{DAS}.dspark_agrs", _owned_quant_kind=lambda cfg: cfg.quant_kind)
    model = module(f"{DAS}.models.dsv41_dspark", torch=torch,
                   HcuDSV41DraftWeightAliasModel=AliasModel)
    load(PLUGIN / "models/dsv41_dspark.py", model, {"HcuDSparkDeepseekV41ForCausalLM": {
        "get_pcp_context_projector", "_project_pcp_context",
    }}, postpone_annotations=True)
    draft = module("tra_port_dflash", torch=torch, DraftModelSpeculator=object,
                   build_slot_mappings_by_layer=lambda *a: {})
    load(archived_gpu / "spec_decode/dflash/speculator.py", draft, {"DFlashSpeculator": {
        "propose", "_store_hidden_states", "_precompute_context_kv", "prepare_context_anchor",
    }}, postpone_annotations=True)
    graph = module("tra_port_dspark_graph", inspect=inspect, functools=functools,
                   _BATCH_MARKER="_hcu_dsv41_dspark_batch_capacity")
    load(PLUGIN / "dspark_graph.py", graph, {"_patch_draft_batch": None},
         postpone_annotations=True)
    graph._patch_draft_batch(draft.DFlashSpeculator)

    runner = module(RUNNER, torch=torch, replace=replace, LoRAModelRunnerMixin=object,
                    DraftModelSpeculator=draft.DFlashSpeculator, step_eplb_after=helpers.step_eplb_after,
                    GPUWatermarkSampler=type("GPUWatermarkSampler", (), {}),
                    get_drafter_hidden_states=helpers.get_drafter_hidden_states,
                    ModelRunnerOutput=NS, AsyncOutput=NS, use_workspace_lane=nullcontext,
                    SamplerOutput=NS, InputBatch=replay.Batch, GrammarOutput=NS, SchedulerOutput=object)
    load(archive / f"{RUNNER}.base.py", runner,
         {"GPUModelRunner": {"sample", "sample_tokens", "add_requests"}})
    return replay, (pcp, model, draft, runner, helpers)


def wire_modules():
    archive = HISTORY / "TRA-79-int32"
    module("vllm.config.ec_manager_config", EncoderCacheManagerMetadata=object)
    module("vllm.multimodal.utils", strip_covered_mm_data=lambda items, *a, **kw: items)
    output = module("vllm.v1.core.sched.output")
    load(archive / "fixture.v1.core.sched.output.py", output)
    core = module(EXE, Executor=object, SchedulerOutput=output.SchedulerOutput,
                  ModelRunnerOutput=NS, Future=Future, Any=Any, logger=NS(exception=lambda *a: None),
                  get_watch_dog=lambda: NS(feed=lambda: None))
    core.envs = module("vllm.envs", VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=60)
    executor_base = HISTORY / "TRA-79-int32-gated" / f"{EXE}.base.py"
    if executor_base.read_text() != read_core(f"{TRA79}^", "v1/executor/multiproc_executor.py"):
        raise AssertionError("executor fixture differs from the TRA-79 parent")
    load(executor_base, core, {"MultiprocExecutor": {"execute_model"},
                              "WorkerProc": {"_execute_worker_rpc"}})
    queue = module("vllm.distributed.device_communicators.shm_broadcast",
                   pickle=pickle, PickleBuffer=pickle.PickleBuffer, SizedBuffer=object,
                   io=io, copyreg=copyreg, torch=NS(Tensor=type("CPUFakeTensor", (), {})),
                   _reduce_tensor=object, Any=Any, zmq=NS(Socket=object),
                   to_bytes_big=lambda n, width: n.to_bytes(width, "big"),
                   from_bytes_big=lambda buf: int.from_bytes(buf, "big"))
    load(archive / "fixture.distributed.device_communicators.shm_broadcast.py", queue,
         {"MessageQueue": {"enqueue", "dequeue", "recv"}})
    wire = module("tra_port_wire_replay", contextmanager=contextmanager, NS=NS)
    load(archive / "check_candidate.py", wire, dict.fromkeys((
        "Ring", "Socket", "mq", "fixture", "batch", "config", "runner_state", "replay", "Sender",
    )))
    return wire, output, core, queue


class StockUnpickler(pickle.Unpickler):
    def find_class(self, owner, name):
        if owner.startswith(DAS):
            raise AssertionError(f"worker protocol depends on {owner}.{name}")
        return super().find_class(owner, name)


class Ports(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(PLUGIN.parent))
        __import__(DAS)
        cls.replay, cls.pcp_modules = fixture_modules()
        cls.wire, cls.output, cls.core, cls.queue = wire_modules()
        cls.manager, _, _, cls.runner, _ = cls.pcp_modules
        from hcu_vllm_das.dsv41 import prefill_runtime, prefill_tra80_79
        cls.startup, cls.port = prefill_runtime, prefill_tra80_79
        cls.runner_class = cls.runner.GPUModelRunner
        cls.executor_class = cls.core.MultiprocExecutor
        cls.stock_sample = cls.runner_class.sample_tokens
        cls.stock_execute = cls.executor_class.execute_model

    def setUp(self):
        self.env = self.enterContext(patch.dict(os.environ, BASE_PREFILL_ENV))
        self.env.pop(self.port.RANK_LOCAL_PROJ_ENV, None)
        self.env.pop(self.port.UVA_BATCH_WRITE_ENV, None)
        self.addCleanup(self.reset_bindings)
        self.reset_bindings()

    def reset_bindings(self):
        self.runner_class.sample_tokens = type(self).stock_sample
        self.executor_class.execute_model = type(self).stock_execute
        manager = self.manager.PCPManager
        if "restore_sampled_hidden_states" in vars(manager):
            del manager.restore_sampled_hidden_states
        self.port._installed.clear()

    def methods(self):
        return (self.runner_class.sample_tokens,
                getattr(self.manager.PCPManager, "restore_sampled_hidden_states", None),
                self.executor_class.execute_model)

    def test_startup_defaults_and_double_install(self):
        stock = self.methods()
        self.startup.install()
        installed = self.methods()
        self.assertTrue(all(new is not old for new, old in zip(installed, stock, strict=True)))
        self.startup.install()
        self.assertEqual(installed, self.methods())

    def test_startup_environment_switches_are_independent(self):
        for rank_local, packing in (("0", "0"), ("0", "1"), ("1", "0"), ("1", "1")):
            with self.subTest(rank_local=rank_local, packing=packing):
                self.reset_bindings()
                stock = self.methods()
                self.env.update({self.port.RANK_LOCAL_PROJ_ENV: rank_local,
                                 self.port.UVA_BATCH_WRITE_ENV: packing})
                self.startup.install()
                sample, restore, execute = self.methods()
                self.assertEqual(sample is not stock[0], rank_local == "1")
                self.assertEqual(restore is not None, rank_local == "1")
                self.assertEqual(execute is not stock[2], packing == "1")

    def test_changed_signatures_fall_back_independently(self):
        def foreign_sample(self, grammar_output, added_parameter):
            return added_parameter

        def foreign_execute(self, scheduler_output, *, non_block=False):
            return non_block

        self.runner_class.sample_tokens = foreign_sample
        with self.assertLogs(self.port._LOG, "WARNING") as log:
            self.startup.install()
        self.assertIn("signature changed", log.output[0])
        self.assertIs(self.runner_class.sample_tokens, foreign_sample)
        self.assertIsNone(self.methods()[1])
        self.assertIsNot(self.executor_class.execute_model, type(self).stock_execute)
        self.assertEqual(self.runner_class().sample_tokens(None, 42), 42)

        self.reset_bindings()
        self.executor_class.execute_model = foreign_execute
        with self.assertLogs(self.port._LOG, "WARNING") as log:
            self.startup.install()
        self.assertIn("signature changed", log.output[0])
        self.assertIsNotNone(self.methods()[1])
        self.assertIs(self.executor_class.execute_model, foreign_execute)
        self.assertTrue(self.executor_class().execute_model(None, non_block=True))

    def test_foreign_restore_attribute_refuses_atomic_rank_local_group(self):
        stock = self.methods()
        foreign = object()
        self.manager.PCPManager.restore_sampled_hidden_states = foreign
        with self.assertLogs(self.port._LOG, "WARNING") as log:
            self.startup.install()
        self.assertIn("already exists", log.output[0])
        self.assertIs(self.runner_class.sample_tokens, stock[0])
        self.assertIs(self.methods()[1], foreign)

    def test_same_signature_but_changed_source_falls_back(self):
        def foreign_execute(self, scheduler_output, non_block=False):
            return scheduler_output

        self.executor_class.execute_model = foreign_execute
        with self.assertLogs(self.port._LOG, "WARNING") as log:
            self.startup.install()
        self.assertIn("source changed", log.output[0])
        self.assertIs(self.executor_class.execute_model, foreign_execute)

    def test_foreign_sampler_decorator_falls_back(self):
        native = type(self).stock_sample

        @functools.wraps(native)
        def foreign(self, *args, **kwargs):
            return native(self, *args, **kwargs)

        self.runner_class.sample_tokens = foreign
        with self.assertLogs(self.port._LOG, "WARNING") as log:
            self.startup.install()
        self.assertIn("decorators changed", log.output[0])
        self.assertIs(self.runner_class.sample_tokens, foreign)
        self.assertIsNone(self.methods()[1])

    def test_pcp8_rank_local_projection_and_compact_sample_match_stock(self):
        stock = [self.replay.prove_packet_and_calls(self.pcp_modules, shape, False)
                 for shape in SHAPES]
        self.startup.install()
        for shape, old in zip(SHAPES, stock, strict=True):
            with self.subTest(shape=shape[0]):
                new = self.replay.prove_packet_and_calls(self.pcp_modules, shape, True)
                self.assertEqual(old["ranks"], RANKS)
                self.assertEqual(new["ranks"], RANKS)
                self.assertEqual(old["events"], new["events"])
                self.assertTrue(new["byte_equal"])
                padded = old["padded_rows"]
                self.assertEqual(old["gather_input_shapes"], [[padded, WIDTH]] * 4)
                self.assertEqual(new["gather_input_shapes"],
                                 [[len(shape[1]), WIDTH], [padded, WIDTH]])

    def test_pcp8_noneligible_batches_match_stock(self):
        cases = [(SHAPES[-1], reason) for reason in (
            "prompt", "prompt-token-ids", "verify", "draft-query", "target-graph",
            "draft-graph", "layer-split-off", "pcp4", "non-dspark", "non-ct",
            "other-projection",
        )]
        cases.append((("mixed decode", [1, 9], [12, 15], [0, 1]), "mixed"))
        old = [self.replay.prove_packet_and_calls(self.pcp_modules, shape, False, reason, True)
               for shape, reason in cases]
        self.startup.install()
        for (shape, reason), expected in zip(cases, old, strict=True):
            with self.subTest(reason=reason):
                self.assertEqual(self.replay.prove_packet_and_calls(
                    self.pcp_modules, shape, False, reason, True), expected)

    def test_wire_int32_boundary_and_worker_list_abi(self):
        wire, output = self.wire, self.output
        rng = Random(42)
        tokens = [rng.randrange(129280) for _ in range(65536)]

        def row(name, length, **kwargs):
            return wire.fixture(output, name, tokens[:length], **kwargs)

        short = row("4K", 4096)
        below = row("8191", 8191)
        at = row("8192", 8192)
        prefix = row("prefix", 65536, computed=58880)
        cases = (
            ("4K", wire.batch(output, short, lengths=[4096]), set(), 0),
            ("8191", wire.batch(output, below), set(), 0),
            ("8192", wire.batch(output, at), {0}, 1),
            ("64K cold chunk", wire.batch(output, row("cold", 65536), lengths=[1024]), {0}, 1),
            ("64K prefix hit", wire.batch(output, prefix, lengths=[6656]), {0}, 1),
            ("mixed", wire.batch(output, short, at, below, prefix), {1, 3}, 2),
            ("cached only", wire.batch(output), set(), 0),
            ("alias", wire.batch(output, wire.fixture(output, "alias", tokens, prefill=tokens)), set(), 0),
            ("resumed suffix", wire.batch(output, row("resume", 8192, prefill=tokens)), set(), 0),
            ("embedding", wire.batch(output, row("embed", 8192, prompt_embeds=(1,))), set(), 0),
            ("mixed token types", wire.batch(output, row("mask", 8192, prompt_is_token_ids=[True])), set(), 0),
            ("multimodal", wire.batch(output, row("mm", 8192, mm_features=[1])), set(), 0),
            ("pooling", wire.batch(output, row("pool", 8192, pooling_params=NS())), set(), 0),
            ("signed bounds", wire.batch(output, wire.fixture(
                output, "bounds", [-(2**31), 2**31 - 1] + tokens[:8190])), {0}, 1),
            ("overflow", wire.batch(output, wire.fixture(
                output, "overflow", [2**31] + tokens)), set(), 1),
            ("noninteger", wire.batch(output, wire.fixture(
                output, "noninteger", [1.5] + tokens[:8191])), set(), 1),
        )
        stock = wire.Sender(self.core)
        self.startup.install()
        new = wire.Sender(self.core)
        for label, payload, indices, attempts in cases:
            with self.subTest(label=label):
                before = pickle.dumps(stock.execute(payload), protocol=5)
                with patch.object(self.port, "array", wraps=array) as arrays, \
                        patch.object(self.port, "copy", wraps=copy) as copies:
                    message = new.execute(payload)
                self.assertEqual(arrays.call_count, attempts)
                self.assertEqual(copies.call_count, len(indices) + bool(indices))
                sent = message[1][0]
                after = pickle.dumps(message, protocol=5)
                if indices:
                    self.assertIsNot(sent, payload)
                    self.assertLess(len(after), len(before))
                else:
                    self.assertIs(sent, payload)
                    self.assertEqual(after, before)
                self.assertEqual(StockUnpickler(io.BytesIO(after)).load(), pickle.loads(before))
                for index, (original, candidate) in enumerate(zip(
                        payload.scheduled_new_reqs, sent.scheduled_new_reqs, strict=True)):
                    self.assertIs(type(original.prompt_token_ids), list)
                    if index in indices:
                        self.assertIsNot(original, candidate)
                        self.assertIsNot(candidate.prompt_token_ids, candidate.prefill_token_ids)
                        self.assertIs(candidate.prompt_token_ids.ids, candidate.prefill_token_ids.ids)
                        self.assertEqual(candidate.prompt_token_ids.ids.itemsize, 4)
                    else:
                        self.assertIs(original, candidate)
                # Exercise Core's stock MQ, WorkerProc and add_requests on eight
                # CPU ranks. The long prefix-hit row also uses the overflow path.
                if label in ("4K", "8191", "8192", "64K cold chunk", "64K prefix hit", "mixed"):
                    old_replay = wire.replay(self.core, self.queue, self.runner, stock, payload)
                    new_replay = wire.replay(self.core, self.queue, self.runner, new, payload)
                    if indices:
                        self.assertLess(new_replay["wire_bytes"], old_replay["wire_bytes"])
                    else:
                        self.assertEqual(new_replay, old_replay)
                if label == "64K prefix hit":
                    overflow = wire.replay(self.core, self.queue, self.runner, new, payload, chunk=65536)
                    self.assertEqual(overflow["transport"], "overflow")

    def test_packing_composes_with_existing_uva_staging(self):
        path = "v1/worker/gpu/buffer_utils.py"
        buffer = module("vllm.v1.worker.gpu.buffer_utils", torch=torch, np=np, Iterable=Iterable,
                        _WRITE_BLOCK_SIZE=256, _num_write_chunks=lambda _: 1)

        class CpuWriteKernel:
            def __getitem__(self, grid):
                def write(dst, stride, indices, starts, contents, ends, *args, **kwargs):
                    begin = 0
                    for index, start, end in zip(indices, starts, ends, strict=True):
                        dst[index, start:start + end - begin] = contents[begin:end]
                        begin = end
                return write

        buffer._apply_write_kernel = CpuWriteKernel()
        load(Path(path), buffer, {"StagedWriteTensor": {
            "stage_write", "apply_write", "clear_staged_writes",
        }}, source=read_core(f"{TRA80}^", path))
        wire, output = self.wire, self.output
        tokens = list(range(65536))

        def rows():
            return (wire.fixture(output, "short", tokens[:4096]),
                    wire.fixture(output, "long", tokens, computed=58880),
                    wire.fixture(output, "below", tokens[:8191]),
                    wire.fixture(output, "at", tokens[:8192]))

        def written_from(packet):
            staged = buffer.StagedWriteTensor()
            staged.dtype = torch.int32
            staged.gpu = torch.full((len(packet.scheduled_new_reqs), len(tokens)), -1,
                                    dtype=torch.int32, device="cpu")
            staged._staged_write_indices = []
            staged._staged_write_starts = []
            staged._staged_write_cu_lens = []
            staged._staged_write_contents = []
            staged._staged_write_max_len = 0
            addresses = NS(copy_to_uva=lambda items: tuple(items))
            contents_types = []

            def copy_contents(items):
                contents_types.append(type(items))
                return torch.tensor(items, dtype=torch.int32, device="cpu")

            staged.write_indices = staged.write_starts = staged.write_cu_lens = addresses
            staged.write_contents = NS(copy_to_uva=copy_contents)
            runner, _ = wire.runner_state(self.runner)

            def add_request(req_id, all_token_ids, **kwargs):
                indices = runner.req_states.req_id_to_index
                indices[req_id] = len(indices)
                staged.stage_write(indices[req_id], 0, all_token_ids)

            runner.req_states.add_request = add_request
            runner.req_states.apply_staged_writes = staged.apply_write
            runner.add_requests(packet)
            self.assertEqual(len(staged._staged_write_contents), 0)
            return staged.gpu, contents_types

        baseline, baseline_types = written_from(wire.batch(output, *rows()))
        self.assertEqual(baseline_types, [list])
        self.env["VLLM_HCU_PREFILL_UVA_TOKEN_IDS"] = "1"
        self.enterContext(patch.object(self.startup, "_installed_methods", {}))
        for owner, name in ((self.runner_class, "add_requests"),
                            (output.NewRequestData, "from_request")):
            self.addCleanup(setattr, owner, name, inspect.getattr_static(owner, name))
        self.startup.install()
        self.startup.install()

        short, long, below, at = rows()
        self.assertEqual([hasattr(row, "prefill_token_ids_int32") for row in (short, long, below, at)],
                         [False, True, False, True])
        sender = wire.Sender(self.core)
        for selected, expected, input_types in (
            ((short,), baseline[:1], [list]),
            ((short, long, below, at), baseline, [np.ndarray]),
        ):
            payload = wire.batch(output, *selected)
            encoded = pickle.dumps(sender.execute(payload), protocol=5)
            packet = StockUnpickler(io.BytesIO(encoded)).load()[1][0]
            result, contents_types = written_from(packet)
            self.assertEqual(contents_types, input_types)
            self.assertTrue(torch.equal(result, expected))

    def test_noneligible_executor_configs_keep_original_rpc(self):
        self.startup.install()
        sender = self.wire.Sender(self.core)
        row = self.wire.fixture(self.output, "long", list(range(8192)))
        payload = self.wire.batch(self.output, row)
        for key, value in {
            "use_v2_model_runner": False, "scheduler_config.async_scheduling": True,
            "kv_transfer_config": NS(), "ec_transfer_config": NS(),
            "model_config.enforce_eager": False, "model_config.quantization": "other",
            "speculative_config": None, "speculative_config.method": "dflash",
            "parallel_config.prefill_context_parallel_size": 4,
            "parallel_config.data_parallel_size": 2,
            "parallel_config.pipeline_parallel_size": 2,
            "parallel_config.tensor_parallel_size": 2,
            "parallel_config.decode_context_parallel_size": 2,
        }.items():
            with self.subTest(key=key):
                sender.executor.vllm_config = self.wire.config(**{key: value})
                with patch.object(self.port, "array", wraps=array) as arrays:
                    self.assertIs(sender.execute(payload)[1][0], payload)
                arrays.assert_not_called()

    def test_executor_forwards_rpc_options_and_result(self):
        executor = self.executor_class()
        executor.vllm_config = self.wire.config()
        executor.output_rank = 3
        executor.kv_output_aggregator = object()
        executor.ec_output_aggregator = object()
        payload = self.wire.batch(self.output)
        result, calls = object(), []

        def rpc(*args, **kwargs):
            calls.append((args, kwargs))
            return result

        executor.collective_rpc = rpc
        self.assertIs(executor.execute_model(payload, non_block=True), result)
        self.startup.install()
        self.assertIs(executor.execute_model(payload, non_block=True), result)
        self.assertEqual(calls[0], calls[1])
        self.assertIs(calls[1][1]["args"][0], payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", required=True, type=Path,
                        help="vllm-hcu checkout containing the port")
    parser.add_argument("--history-dir", type=Path, default=Path(__file__).resolve().parents[1])
    options = parser.parse_args()
    HISTORY = options.history_dir.resolve()
    PLUGIN = options.checkout.resolve() / "adapter_extension/src/hcu_vllm_das"
    torch.set_num_threads(1)
    unittest.main(argv=[sys.argv[0]], verbosity=2)
