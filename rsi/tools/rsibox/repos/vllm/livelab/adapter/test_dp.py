"""Exercise the DP coordinator over eight independent in-process EngineCore copies."""
import asyncio
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from kernel import toy
from . import dp
from .side import Side
from .test_host import plan, ran
from .worker_ext import KernelWorkerExtension


class WorkerReplyTest(unittest.TestCase):
    def test_endpoint_failure_returns_rank_and_pid_instead_of_raising(self):
        class Worker(KernelWorkerExtension):
            rank = 5

            def rsipod_kernel_endpoint(self):
                raise RuntimeError("endpoint unavailable")

        reply = Worker().rsipod_kernel("recapture", {})
        self.assertFalse(reply["ok"])
        self.assertEqual((reply["rank"], reply["pid"]), (5, os.getpid()))
        self.assertIn("endpoint unavailable", reply["error"])


class Client:
    def __init__(self, groups):
        self.groups = groups
        self.engine_ranks_managed = list(range(len(groups)))
        self.core_engines = list(self.engine_ranks_managed)
        self.drop = None

    async def _call_utility_async(self, utility, role, phase, payload, *, engine):
        assert utility == dp.UTILITY
        if self.drop == (engine, phase):
            raise RuntimeError("DP receipt lost")
        reply = dp.core_phase(self.groups[engine], role, phase, payload)
        return {**reply, "pid": 100 + engine}

    async def call_utility_all_async(self, utility, *args):
        return await asyncio.gather(*(self._call_utility_async(utility, *args, engine=engine)
                                      for engine in self.core_engines))


class DPTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.groups, self.names, self.resume_versions = [], [], []
        for rank in range(8):
            name = f"rsipod_dp_test_{rank}"
            toy.load_copy(name)
            self.names.append(name)
            core = NS(paused=False, pending_pause=False, engines_running=False, batch_queue=[])
            core.is_scheduler_paused = lambda c=core: c.paused
            self.groups.append(NS(core=core, core_side=Side("core", alias={"toy": name}),
                                  dp={"dp_rank": rank, "world": 1}, workers=NS(
                                      _rpc=Side("worker", rank=0).dispatch)))
        self.client = Client(self.groups)
        parallel = NS(data_parallel_size=8, enable_elastic_ep=False)
        llm = NS(engine_core=self.client, vllm_config=NS(parallel_config=parallel),
                 _client_count=1, pause_generation=self.pause, resume_generation=self.resume)
        self.controller = dp.Controller(llm, asyncio.get_running_loop(), Path(folder.name), "cpu")
        self.addCleanup(patch.stopall)
        patch.object(dp, "_SCHED_MODULES", {"toy.engine"}).start()

    def versions(self):
        return [ran(name) for name in self.names]

    async def pause(self, *, mode, clear_cache):
        self.assertEqual((mode, clear_cache), ("wait", False))
        for group in self.groups:
            group.core.paused = True

    async def resume(self):
        self.resume_versions.append(self.versions())
        for group in self.groups:
            group.core.paused = False

    def change(self):
        edit = plan("edit")
        edit["modules"]["toy.engine"]["on"] = ["core"]
        return {"op": "txn", "plan": edit}

    async def test_eight_groups_commit_and_undo_before_resume(self):
        reply = await asyncio.to_thread(self.controller.handle, self.change())
        self.assertEqual(reply.get("outcome"), "committed", reply)
        self.assertFalse(reply["held"])
        self.assertEqual(self.versions(), ["v1"] * 8)
        self.assertEqual(set(reply["receipt"]["participants"]), {
            f"{role}-dp{rank}" for rank in range(8) for role in ("core", "workers")})
        reply = await asyncio.to_thread(self.controller.handle, {"op": "undo", "txn": "edit"})
        self.assertTrue(reply["ok"], reply)
        self.assertEqual(self.resume_versions, [["v1"] * 8, ["base"] * 8])

    async def test_partial_commit_rolls_back_all_before_resume(self):
        side = self.groups[5].core_side
        side._faults["edit"] = {"method": "commit", "delay_s": 0, "fail": True}
        reply = await asyncio.to_thread(self.controller.handle, self.change())
        self.assertEqual(reply.get("outcome"), "rolled_back", reply)
        self.assertFalse(reply["held"])
        self.assertEqual(self.resume_versions, [["base"] * 8])

    async def test_unconfirmed_undo_keeps_all_groups_paused(self):
        initial = await asyncio.to_thread(self.controller.handle, self.change())
        self.assertTrue(initial["ok"], initial)
        self.client.drop = (5, "undo")
        reply = await asyncio.to_thread(self.controller.handle, {"op": "undo", "txn": "edit"})
        self.assertTrue(reply["held"], reply)
        self.assertEqual(self.resume_versions, [["v1"] * 8])
        self.assertTrue(all(group.core.paused for group in self.groups))

    async def test_missing_group_fails_before_any_edit(self):
        self.client.drop = (5, "ping")
        reply = await asyncio.to_thread(self.controller.handle, self.change())
        self.assertFalse(reply["ok"], reply)
        self.assertFalse(reply["held"], reply)
        self.assertEqual(self.versions(), ["base"] * 8)
        self.assertEqual(self.resume_versions, [])

    async def test_failed_commit_verification_undoes_before_resume(self):
        self.client.drop = (5, "proof")
        reply = await asyncio.to_thread(self.controller.handle, self.change())
        self.assertFalse(reply["ok"], reply)
        self.assertTrue(reply["verification_undo"]["ok"], reply)
        self.assertFalse(reply["held"])
        self.assertEqual(self.resume_versions, [["base"] * 8])

    async def test_partial_pause_does_not_prepare_any_group(self):
        async def partial_pause(**kwargs):
            await self.pause(**kwargs)
            self.groups[5].core.pending_pause = True

        self.controller.llm.pause_generation = partial_pause
        reply = await asyncio.to_thread(self.controller.handle, self.change())
        self.assertFalse(reply["ok"], reply)
        self.assertTrue(reply["held"], reply)
        self.assertEqual(self.controller.co.txns, {})
        self.assertEqual(self.resume_versions, [])

    async def test_unknown_undo_leaves_admission_open(self):
        reply = await asyncio.to_thread(self.controller.handle, {"op": "undo", "txn": "missing"})
        self.assertFalse(reply["ok"], reply)
        self.assertFalse(reply["held"], reply)
        self.assertTrue(all(not group.core.paused for group in self.groups))

    async def test_graph_plan_is_rejected_before_pause(self):
        change = self.change()
        change["plan"]["rebuild"] = ["recapture"]
        reply = await asyncio.to_thread(self.controller.handle, change)
        self.assertFalse(reply["ok"], reply)
        self.assertFalse(reply["held"], reply)
        self.assertEqual(self.versions(), ["base"] * 8)

    def install_worker_sides(self):
        for rank, group in enumerate(self.groups):
            side = Side("worker", rank=rank, alias={"toy": self.names[rank]})
            group.workers._rpc = lambda op, payload, side=side: dp.C.merge_ranks(
                op, [side.dispatch(op, payload)])

    async def test_worker_edit_without_graph_smoke_and_undo_to_base(self):
        self.install_worker_sides()
        patch.dict(os.environ, {dp.dp_graph_probe.FLAG: "0"}).start()
        handle = self.controller.handle
        reply = await asyncio.to_thread(handle, {"op": "txn", "plan": plan("edit")})
        self.assertEqual(reply.get("outcome"), "committed", reply)
        self.assertEqual(self.versions(), ["v1"] * 8)
        undo = await asyncio.to_thread(handle, {"op": "undo", "txn": "edit"})
        self.assertTrue(undo["ok"], undo)
        self.assertEqual(self.resume_versions, [["v1"] * 8, ["base"] * 8])
        base = await asyncio.to_thread(handle, {"op": "at_base"})
        self.assertTrue(base["ok"], base)
        self.assertEqual(len(base["participants"]), 16)

    async def run_recapture_transaction(self, failed_rank=None, missing_rank=None):
        edit = plan("edit", rebuild=["recapture"], recapture={"modes": ["FULL"], "sizes": [6]})
        patch.dict(dp.os.environ, {dp.dp_graph_probe.FLAG: "1"}).start()
        patch.object(dp.dp_graph_probe, "plan", return_value=edit).start()
        self.install_worker_sides()

        entered = set()
        all_entered = asyncio.Event()
        original = self.client._call_utility_async
        self.client.drop = None if missing_rank is None else (missing_rank, "undo")

        async def utility(name, role, phase, payload, *, engine):
            if phase == "graph_probe":
                return {"dp_rank": engine, "pid": 100 + engine, "reply": {"ok": True, "ranks": [
                    {"rank": engine, "pid": 300 + engine, "ok": True, "descriptor": "FULL/6"},
                ]}}
            if phase != "recapture":
                return await original(name, role, phase, payload, engine=engine)
            self.assertTrue(self.groups[engine].core.paused)
            entered.add(engine)
            if len(entered) == 8:
                all_entered.set()
            await asyncio.wait_for(all_entered.wait(), 2)
            success = engine != failed_rank
            worker = {"rank": engine, "pid": 300 + engine, "ok": success,
                      "captured": [["FULL", 6, 0.2]] if success else []}
            return {"dp_rank": engine, "pid": 100 + engine,
                    "reply": {"ok": success, "ranks": [worker]}}

        self.client._call_utility_async = utility
        reply = await asyncio.to_thread(self.controller.handle, {"op": "txn", "plan": edit})
        self.assertEqual(entered, set(range(8)), reply)
        return reply

    async def test_recapture_enters_every_group_concurrently_and_checks_worker_hashes(self):
        reply = await self.run_recapture_transaction()
        self.assertEqual(reply.get("outcome"), "committed", reply)
        self.assertEqual(len(reply["receipt"]["rebuild"]["ranks"]), 8)
        self.assertEqual(self.resume_versions, [["v1"] * 8])

    async def test_recapture_failure_rolls_back_every_group_before_resume(self):
        reply = await self.run_recapture_transaction(failed_rank=5)
        self.assertEqual(reply.get("outcome"), "rolled_back", reply)
        self.assertFalse(reply["held"], reply)
        self.assertEqual(self.resume_versions, [["base"] * 8])

    async def test_unknown_graph_undo_keeps_admission_paused(self):
        reply = await self.run_recapture_transaction(failed_rank=5, missing_rank=6)
        self.assertTrue(reply["held"], reply)
        self.assertEqual(self.resume_versions, [])
        self.assertTrue(all(group.core.paused for group in self.groups))
