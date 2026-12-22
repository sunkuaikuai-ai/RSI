"""Opt-in single-frontend DP transactions over the existing vLLM utility channel."""
import asyncio
from concurrent.futures import TimeoutError
from functools import partial, wraps
import os
from pathlib import Path
import stat
import time

from kernel import coordinator as C, findings as F, receipt as R
from rsipod import hooks
from rsipod.lab import RecaptureCoordinator

from . import dp_graph_probe
from services.core_hook import _ChannelMux

FLAG = "RSIPOD_DP_LIVE"
UTILITY = "_rsipod_dp_phase"
_PHASES = frozenset({"prepare_start", "prepare_poll", "validate", "commit", "abort", "undo",
                     "proof", "witness_check", "status", "at_base", "fingerprint",
                     "recapture", "graph_probe"})
_MUTATING = frozenset({"prepare_start", "prepare_poll", "validate", "commit", "abort", "undo",
                       "recapture", "graph_probe"})
_SCHED_MODULES = frozenset({"vllm.v1.core.sched.scheduler", "vllm.v1.core.sched.utils"})


def enabled():
    return os.environ.get(FLAG) == "1"


def _idle(core):
    return (core.is_scheduler_paused() and not core.pending_pause
            and not core.engines_running and not core.batch_queue)


def core_phase(host, role, method, payload):
    """Run one phase on the EngineCore loop, with rank-local worker dispatch."""
    identity = {"dp_rank": host.dp["dp_rank"], "pid": os.getpid()}
    if method == "ping":
        return {**identity, "reply": F.ok(paused=host.core.is_scheduler_paused(),
                                          drained=_idle(host.core), workers=host.dp["world"])}
    if method not in _PHASES or role not in ("core", "workers"):
        return {**identity, "reply": F.not_ok("unknown DP participant operation")}
    if method in _MUTATING and not _idle(host.core):
        return {**identity, "reply": F.not_ok("DP scheduler must be paused and drained")}
    if method == "graph_probe" and (
        role != "workers" or os.environ.get(dp_graph_probe.FLAG) != "1"
    ):
        return {**identity, "reply": F.not_ok("DP graph smoke is disabled")}
    if method == "recapture" and role != "workers":
        return {**identity, "reply": F.not_ok("DP recapture targets workers only")}
    if method == "prepare_start":
        try:
            _checked_plan({key: value for key, value in payload.items() if key != "incarnation"})
        except (AttributeError, ValueError) as error:
            return {**identity, "reply": F.not_ok(str(error))}
    apply = host.core_side.dispatch if role == "core" else host.workers._rpc
    return {**identity, "reply": apply(method, payload)}


def _checked_plan(plan):
    if (isinstance(plan, dict) and "rebuild" in plan
            and os.environ.get(dp_graph_probe.FLAG) == "1"
            and plan == dp_graph_probe.plan()):
        return plan
    if (not isinstance(plan, dict)
            or set(plan) - {"id", "modules", "rebuild", "recapture"}
            or not isinstance(plan.get("modules"), dict) or not plan["modules"]):
        raise ValueError("DP mode accepts only Python module plans (with optional recapture)")
    has_rebuild = "rebuild" in plan
    if has_rebuild and plan["rebuild"] != ["recapture"]:
        raise ValueError("DP mode supports only rebuild=['recapture']")
    if "recapture" in plan and not isinstance(plan["recapture"], dict):
        raise ValueError("DP recapture spec must be a dict")
    roles = set()
    for name, spec in plan["modules"].items():
        if not isinstance(spec, dict):
            raise ValueError("DP module spec must be a dict")
        on = spec.get("on")
        if on not in (["core"], ["worker"]):
            raise ValueError("DP mode requires module 'on' to be ['core'] or ['worker']")
        if on == ["core"] and name not in _SCHED_MODULES:
            raise ValueError("DP mode currently accepts EngineCore scheduler edits only")
        if set(spec) - {"on", "base_hash", "source", "targets"}:
            raise ValueError("DP mode accepts function-body replacements only")
        roles.add(on[0])
    if len(roles) != 1:
        raise ValueError("DP mode requires a single target role ('core' or 'worker') per transaction")
    if roles == {"core"} and has_rebuild:
        raise ValueError("DP mode accepts only graph-external Python module plans for core")
    return plan


class Controller:
    def __init__(self, llm, loop, root, version):
        self.llm, self.loop, self.client = llm, loop, llm.engine_core
        parallel = llm.vllm_config.parallel_config
        self.ranks = tuple(self.client.engine_ranks_managed)
        self.engines = tuple(self.client.core_engines)
        if (parallel.data_parallel_size < 2 or parallel.enable_elastic_ep
                or llm._client_count != 1 or len(self.engines) != len(self.ranks)
                or set(self.ranks) != set(range(parallel.data_parallel_size))):
            raise ValueError("RSIPod DP requires one frontend managing every fixed DP group")
        self.identities = {}
        self.hold = False
        self.hold_recapture = False
        participants = [C.CallParticipant(f"{role}-dp{rank}", partial(self.call, rank, role),
                                          bounded=True)
                        for rank in self.ranks for role in ("core", "workers")]
        self.co = RecaptureCoordinator(
            participants, gap=lambda fn: fn(), rebuild=self._recapture,
            writer=R.ReceiptWriter(str(root / "receipts.jsonl")),
            engine={"name": "vllm", "version": version, "commit": None},
            phase2_deadline_s=30.0,
            rank_fields=RecaptureCoordinator.DEFAULT_RANK_FIELDS + ("worker_rank", "pid", "tier"),
        )

    async def _workers_all(self, action, payload):
        return await asyncio.gather(*(
            self.client._call_utility_async(UTILITY, "workers", action, payload, engine=engine)
            for engine in self.engines
        ), return_exceptions=True)

    def _worker_rows(self, action, payload, timeout):
        replies = self._wait(self._workers_all(action, payload), timeout)
        rows = []
        for rank, envelope in zip(self.ranks, replies, strict=True):
            try:
                if isinstance(envelope, BaseException):
                    raise RuntimeError(str(envelope))
                reply = self._reply(rank, envelope)
                workers = reply.get("ranks", [])
                if not reply.get("ok") or len(workers) != 1 or not workers[0].get("ok"):
                    raise RuntimeError(str(reply.get("error") or workers))
                worker = workers[0]
                rows.append({**worker, "worker_rank": worker.get("rank"), "rank": rank})
            except Exception as error:
                rows.append({**F.not_ok(str(error)), "rank": rank})
        return rows

    def _recapture(self, txn, spec):
        # EP collectives in capture require every EngineCore to enter together.
        timeout_s = float(spec.get("timeout_s", 180))
        try:
            rows = self._worker_rows("recapture", {"txn": txn, **spec, "pointer_swap": False,
                                                   "deadline_at": time.time() + timeout_s},
                                     timeout_s + 5)
        except Exception as error:
            self.hold_recapture = True
            return F.not_ok(f"DP graph recapture unresolved: {error}")
        expected_modes = set(spec.get("modes") or ())
        expected_sizes = set(spec.get("sizes") or ())
        for row in rows:
            if row.get("ok"):
                captured = row.get("captured", ())
                if row.get("skipped") or not captured:
                    row.update(F.not_ok("missing requested CUDA graph capture"))
                elif expected_modes or expected_sizes:
                    got_modes = {entry[0] for entry in captured}
                    got_sizes = {entry[1] for entry in captured}
                    if (expected_modes and not expected_modes.issubset(got_modes)) or (
                        expected_sizes and not expected_sizes.issubset(got_sizes)
                    ):
                        row.update(F.not_ok("missing requested FULL bucket"))
        return {"ok": all(row["ok"] for row in rows), "ranks": rows}

    def _wait(self, coro, timeout=60.0):
        # The utility may already be running when the wait expires. Let the client
        # consume the eventual reply. Treat the operation as unresolved locally.
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout)

    def _reply(self, rank, envelope, pin=False):
        if (not isinstance(envelope, dict) or envelope.get("dp_rank") != rank
                or not isinstance(envelope.get("reply"), dict)
                or not isinstance(envelope.get("pid"), int)):
            raise RuntimeError(f"invalid DP{rank} receipt")
        pid = envelope["pid"]
        if pin:
            self.identities.setdefault(rank, pid)
        if self.identities.get(rank) != pid:
            raise RuntimeError(f"DP{rank} EngineCore identity changed")
        return envelope["reply"]

    def call(self, rank, role, phase, payload):
        engine = self.engines[self.ranks.index(rank)]

        def invoke(action, value, timeout=10.0):
            result = self._wait(self.client._call_utility_async(
                UTILITY, role, action, value, engine=engine), timeout)
            return self._reply(rank, result)

        try:
            if phase == "prepare":
                started = invoke("prepare_start", payload)
                if not started.get("ok"):
                    return started
                until = time.monotonic() + 60.0
                while time.monotonic() < until:
                    reply = invoke("prepare_poll", payload["id"])
                    if not reply.get("pending"):
                        return reply
                    time.sleep(0.02)
                raise TimeoutError("prepare still pending")
            _, deadline = C.txn_ref(payload)
            timeout = 10.0 if deadline is None else max(0, deadline - time.time())
            return invoke(phase, payload, timeout)
        except Exception as error:
            why = f"DP{rank} {role} {phase}: {type(error).__name__}: {error}"
            check = "deadline_missed" if isinstance(error, TimeoutError) else "participant_missing"
            return F.not_ok(why, [F.finding(check, why, "a reply from the expected EngineCore")])

    def probe(self, paused, pin=False):
        if (tuple(self.client.core_engines) != self.engines
                or tuple(self.client.engine_ranks_managed) != self.ranks):
            raise RuntimeError("DP topology changed")
        replies = self._wait(self.client.call_utility_all_async(UTILITY, "core", "ping", None))
        if len(replies) != len(self.ranks):
            raise RuntimeError("incomplete DP ping")
        results = {}
        for rank, envelope in zip(self.ranks, replies):
            reply = self._reply(rank, envelope, pin=pin)
            if (not reply.get("ok") or reply.get("paused") is not paused
                    or paused and reply.get("drained") is not True):
                raise RuntimeError(f"DP{rank} did not report the expected pause state")
            results[rank] = {"pid": self.identities[rank], **reply}
        if len({row["pid"] for row in results.values()}) != len(self.ranks):
            raise RuntimeError("DP groups do not have distinct EngineCore processes")
        return results

    def handle(self, command):
        op = command.get("op")
        if op == "status":
            return {**self.co.status(command.get("txn")), "held": self.hold}
        try:
            if op == "ping":
                return F.ok(groups=self.probe(paused=self.hold, pin=True), held=self.hold)
            if op == "prove":
                return self.co.prove(command["txn"])
            if op == "at_base":
                return self.co.at_base()
            if op == "graph_probe" and os.environ.get(dp_graph_probe.FLAG) != "1":
                return F.not_ok("DP graph smoke is disabled")
            if op not in ("txn", "undo", "graph_probe"):
                return F.not_ok(f"unsupported DP control operation: {op!r}")
            if self.hold:
                return F.not_ok("DP transaction state unresolved; restart required", held=True)
            plan = _checked_plan(command.get("plan")) if op == "txn" else None
            if op == "undo":
                txn = command.get("txn")
                if not isinstance(txn, str) or self.co.status(txn).get("state") != "committed":
                    return F.not_ok("undo requires a committed DP transaction", held=False)
            self.probe(paused=False, pin=True)
            self.hold = True
            self._wait(self.llm.pause_generation(mode="wait", clear_cache=False))
            self.probe(paused=True)
            if op == "graph_probe":
                rows = self._worker_rows("graph_probe", None, 30)
                safe = all(row["ok"] for row in rows)
                reply = {"ok": safe, "ranks": rows}
            elif op == "txn":
                if ("rebuild" in plan
                        and os.environ.get(dp_graph_probe.FLAG) == "1"
                        and plan == dp_graph_probe.plan()):
                    rows = self._worker_rows("graph_probe", None, 30)
                    if (not all(row["ok"] for row in rows)
                            or len({row["descriptor"] for row in rows}) != 1
                            or len({row["pid"] for row in rows}) != len(self.ranks)):
                        return F.not_ok("DP graph capture preflight failed", held=True, ranks=rows)
                reply = self.co.run(plan, edit_time=command.get("edit_time"))
                outcome = reply.get("outcome")
                safe = outcome in ("aborted", "rolled_back", "refused")
                if outcome == "committed":
                    hashes = (reply.get("receipt") or {}).get("commit_hashes", {})
                    target_on = next(iter(plan["modules"].values()))["on"][0]
                    role = "workers" if target_on == "worker" else "core"
                    by_group = [hashes.get("participants", {}).get(f"{role}-dp{rank}")
                                for rank in self.ranks]
                    safe = hashes.get("agree") is True and all(by_group) and all(
                        group == by_group[0] for group in by_group)
                    if not safe:
                        rollback = self.co.undo(reply["txn"])
                        safe = rollback.get("ok") is True
                        reply = {**reply, **F.not_ok("DP code hashes were not confirmed"),
                                 "verification_undo": rollback}
            else:
                reply = self.co.undo(command["txn"])
                safe = reply.get("ok") is True
            if (safe and not self.hold_recapture and not self.co.poison and not self.co.is_recovery_required()
                    and not self.co.has_pending_rollback()):
                self.probe(paused=True)
                self._wait(self.llm.resume_generation())
                self.probe(paused=False)
                self.hold = False
            return {**reply, "held": self.hold}
        except Exception as error:
            return F.not_ok(f"DP {op}: {type(error).__name__}: {error}", held=self.hold)


def install(root):
    """Expose commands through one private controller directory in the frontend."""
    path = Path(root).resolve(strict=True)
    info = path.stat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise ValueError("RSIPod DP control directory must be private and owned by the frontend")

    def patch(module):
        cls = module.AsyncLLM
        if getattr(cls, "_rsipod_dp_frontend", False):
            return
        original = cls.__init__
        shutdown = cls.shutdown

        @wraps(original)
        def init(self, *args, **kwargs):
            original(self, *args, **kwargs)
            try:
                from vllm import __version__
                controller = Controller(self, asyncio.get_running_loop(), path, __version__)
                self._rsipod_dp_channel = _ChannelMux([("dp_live", str(path), controller.handle, 0.01)])
                self._rsipod_dp_channel.start()
            except Exception:
                shutdown(self)
                raise

        @wraps(shutdown)
        def close(self, *args, **kwargs):
            channel = getattr(self, "_rsipod_dp_channel", None)
            if channel is not None:
                channel.stop()
            return shutdown(self, *args, **kwargs)

        cls.__init__ = init
        cls.shutdown = close
        cls._rsipod_dp_frontend = True

    hooks.install_import_hook("vllm.v1.engine.async_llm", patch)
