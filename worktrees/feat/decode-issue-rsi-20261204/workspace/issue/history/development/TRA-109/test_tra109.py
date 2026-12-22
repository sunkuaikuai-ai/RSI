"""CPU checks for the Adapter scaled-MM patch. Run with python3.11 or newer."""

from contextlib import contextmanager
from dataclasses import dataclass, replace
from hashlib import sha256
from math import prod
from pathlib import Path
from random import Random
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
LANE = HERE.parent / "_lanes" / HERE.name
ADAPTER = LANE / "adapter-das"
RSIBOX = HERE.parents[4] / "rsibox"
MODULE = "hcu_adapter.bridges.vllm_scaled_mm"
BRIDGE = Path("hcu_adapter/bridges/vllm_scaled_mm.py")
BASE = "a625e68f65b3170516321d0a6d7059124a37c7a8"
CORE = "vllm.model_executor.kernels.linear.scaled_mm.triton"
CONTRACTS = ((1792, 5120), (4608, 5120), (5120, 8192))
BUCKETS = (24, 30, 36, 42)
FULL_BUCKETS = (6, 12, 18, *BUCKETS, 48, 60, 72, 84, 96, 108, 120,
                144, 168, 192, 216, 240, 252)


@dataclass
class Tensor:
    shape: tuple
    dtype: str
    device: str = "cuda:0"
    dense: bool = True
    is_cuda: bool = True

    @property
    def ndim(self):
        return len(self.shape)

    def numel(self):
        return prod(self.shape)

    def is_contiguous(self):
        return self.dense

    def t(self):
        return replace(self, shape=self.shape[::-1], dense=not self.dense)

    def reshape(self, rows, columns):
        return replace(self, shape=(self.numel() if rows == -1 else rows, columns))

    def expand(self, rows, columns):
        return replace(self, shape=(rows, columns))

    def contiguous(self):
        return replace(self, dense=True)

    def view(self, *shape):
        return replace(self, shape=shape)


def operands(m, n, k):
    return (Tensor((m, k), "int8"), Tensor((k, n), "int8", dense=False),
            Tensor((m, 1), "float32"), Tensor((n,), "float32"), "bfloat16")


CORE_SOURCE = """
def triton_scaled_mm(input, weight, scale_a, scale_b, out_dtype, bias=None,
                     block_size_m=32, block_size_n=32, block_size_k=32,
                     use_heuristic=True):
    m, k = input.shape
    n = weight.shape[1]
    tile = (block_size_m, block_size_n, block_size_k)
    if use_heuristic:
        if m <= 64:
            tile = (64, 128 if m <= 32 and n >= 8192 else 64, 256)
        else:
            tile = (64 if m <= 128 else 128, 128, 128)
    return launch(tile, input, weight, scale_a, scale_b, out_dtype, bias)

def _int8_scaled_mm_func(qx, weight, x_scale, weight_scale, output_dtype, bias=None):
    return triton_scaled_mm(qx, weight, scale_a=x_scale, scale_b=weight_scale,
                            out_dtype=output_dtype, bias=bias)

class TritonFP8ScaledMMLinearKernel:
    def apply_scaled_mm(self, *args):
        return triton_scaled_mm(*args)
"""

def vendor_abi(a, b, scale_a, scale_b, m, n, k, transpose_flag, out_dtype, bias):
    return True, Tensor((m, n), out_dtype)


class RegisteredOp:
    def __init__(self, dispatch):
        self.dispatch = dispatch

    def __call__(self, *args):
        return self.dispatch(*args)

    def register_fake(self, fake):
        self.fake = fake


@contextmanager
def installed_bridge(source, *, arch="gfx938", legacy=False):
    """Keep the live custom-op closure and native import binding in place."""
    with TemporaryDirectory(dir=LANE) as directory:
        root = Path(directory)
        path = root / BRIDGE.name
        path.write_text(source)
        launches = []
        state = SimpleNamespace(calls=launches, eager_result=None, registrations=[])
        core = ModuleType(CORE)

        def launch(tile, *args):
            launches.append((tile, args))
            return tile

        core.launch = launch
        exec(CORE_SOURCE, vars(core))
        if legacy:
            exec("""
def triton_scaled_mm(input, weight, scale_a, scale_b, out_dtype, bias=None):
    return launch((64, 64, 256), input, weight, scale_a, scale_b, out_dtype, bias)
""", vars(core))

        def register(name, dispatch, **kwargs):
            registered = RegisteredOp(dispatch)
            state.registrations.append((name, registered))
            return registered

        monitor = SimpleNamespace(cudagraph_capturing_enabled=False)
        state.monitor = monitor
        state.root = root
        state.core = core
        torch = ModuleType("torch")
        torch.int8, torch.float32, torch.float16 = "int8", "float32", "float16"
        torch.float8_e4m3fn, torch.bfloat16 = "fp8", "bfloat16"
        torch.Tensor = Tensor
        torch.cuda = SimpleNamespace(device=lambda device: dummy_context(),
                                     is_current_stream_capturing=lambda: True)
        torch.library = SimpleNamespace(custom_op=register)
        kernel = ModuleType("hcu_adapter.kernels.scaled_mm_lightop")
        kernel_path = ADAPTER / "hcu_adapter/kernels/scaled_mm_lightop.py"
        modules = {
            MODULE: ModuleType(MODULE),
            CORE: core,
            "torch": torch,
            "vllm": SimpleNamespace(__version__="cpu-mock"),
            "vllm.compilation": SimpleNamespace(monitor=monitor),
            "lightop.gemm_ops": SimpleNamespace(hipblaslt_w8a8_channelwise_gemm=vendor_abi),
            "hcu_adapter.infra": SimpleNamespace(
                registry=SimpleNamespace(register=lambda **kwargs: None, MECH_REBIND="rebind"),
                hcu_config=SimpleNamespace(load=lambda: {"ops": {}}),
            ),
            "hcu_adapter.bridges.vllm": SimpleNamespace(
                detect_hcu=lambda: SimpleNamespace(detected=True, architecture=arch),
                VllmCompatibilityError=RuntimeError,
            ),
            "hcu_adapter.infra.kill_switch": SimpleNamespace(op_disabled=lambda name: False),
            "hcu_adapter.kernels.scaled_mm_lightop": kernel,
            "hcu_adapter.kernels.int8_scaled_mm_cpp": SimpleNamespace(
                try_scaled_mm=lambda *args: state.eager_result,
            ),
            "hcu_adapter.kernels.fp8_scaled_mm_cpp": SimpleNamespace(
                try_scaled_mm=lambda *args: "fp8 vendor",
            ),
        }
        with patch.dict(sys.modules, modules):
            exec(compile(kernel_path.read_text(), str(kernel_path), "exec"), vars(kernel))
            bridge = modules[MODULE]
            bridge.__file__ = str(path)
            exec(compile(source, str(path), "exec"), vars(bridge))
            assert bridge.install()
            yield state


@contextmanager
def dummy_context():
    yield


def fp32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def bf16_bits(value):
    word, = struct.unpack("<I", struct.pack("<f", value))
    return (word + 0x7FFF + ((word >> 16) & 1)) >> 16


class Tra109Test(unittest.TestCase):
    candidate = (ADAPTER / BRIDGE).read_text()

    def test_routing_and_unchanged_operands(self):
        with installed_bridge(self.candidate) as state:
            state.monitor.cudagraph_capturing_enabled = True
            for m in BUCKETS:
                for n, k in CONTRACTS:
                    with self.subTest(m=m, n=n, k=k):
                        args = operands(m, n, k)
                        expected = (32 if m <= 32 else 64, 32, 256)
                        self.assertEqual(state.core._int8_scaled_mm_func(*args), expected)
                        forwarded = state.calls[-1][1]
                        self.assertTrue(all(a is b for a, b in zip(args, forwarded)))
                        self.assertIsNone(forwarded[-1])

    def test_fallbacks_and_fp8(self):
        with installed_bridge(self.candidate) as state:
            call = state.core._int8_scaled_mm_func
            args = operands(42, 5120, 8192)
            state.eager_result = "eager vendor"
            self.assertEqual(call(*args), "eager vendor")
            state.eager_result = None
            state.monitor.cudagraph_capturing_enabled = True
            for miss in (operands(48, 5120, 8192), operands(42, 5120, 2304),
                         (*args[:2], Tensor((1,), "float32"), *args[3:]),
                         (*args[:3], replace(args[3], dense=False), args[4]),
                         (*args[:4], "float16"), (*args, Tensor((5120,), "bfloat16")),
                         (replace(args[0], is_cuda=False), *args[1:]),
                         (replace(args[0], dense=False), *args[1:])):
                with self.subTest(miss=miss):
                    self.assertEqual(call(*miss), (64, 64, 256))
            fp8_args = (replace(args[0], dtype="fp8"), replace(args[1], dtype="fp8"), *args[2:])
            kernel = state.core.TritonFP8ScaledMMLinearKernel()
            self.assertEqual(kernel.apply_scaled_mm(*fp8_args), "fp8 vendor")
        with installed_bridge(self.candidate, arch="gfx936") as state:
            state.monitor.cudagraph_capturing_enabled = True
            self.assertEqual(state.core._int8_scaled_mm_func(*args), Tensor((42, 5120), "bfloat16"))
            self.assertEqual(state.calls, [])
        with installed_bridge(self.candidate, legacy=True) as state:
            state.monitor.cudagraph_capturing_enabled = True
            self.assertEqual(state.core._int8_scaled_mm_func(*args), (64, 64, 256))

    def test_sampled_int8_dot_and_bf16_epilogue(self):
        rng = Random(109)
        with installed_bridge(self.candidate) as state:
            for m in BUCKETS:
                for n, k in CONTRACTS:
                    args = operands(m, n, k)
                    state.monitor.cudagraph_capturing_enabled = False
                    baseline = state.core._int8_scaled_mm_func(*args)
                    state.monitor.cudagraph_capturing_enabled = True
                    candidate = state.core._int8_scaled_mm_func(*args)
                    for row, col in ((0, 0), (m - 1, 31), (m - 1, 32), (m - 1, n - 1)):
                        # Include signed extremes at the largest K and a zero token scale.
                        a = [-128] * k if col == 0 else rng.choices(range(-128, 128), k=k)
                        b = [-128] * k if col == 0 else rng.choices(range(-128, 128), k=k)
                        sa, sb = fp32(rng.random() / 127), fp32(rng.random() / 127)
                        if col == n - 1:
                            sa = 0.0
                        dot = sum(x * y for x, y in zip(a, b))
                        reference = bf16_bits(fp32(fp32(fp32(dot) * sa) * sb))
                        for bm, bn, bk in (baseline, candidate):
                            self.assertEqual((m + bm - 1) // bm, 1)
                            self.assertLess(row // bm, (m + bm - 1) // bm)
                            self.assertLess(col // bn, (n + bn - 1) // bn)
                            tiled_dot = sum(sum(x * y for x, y in zip(
                                a[start:start + bk], b[start:start + bk]))
                                for start in range(0, k, bk))
                            self.assertEqual(tiled_dot, dot)
                            self.assertEqual(bf16_bits(fp32(fp32(fp32(tiled_dot) * sa) * sb)),
                                             reference)

    def test_rsipod_commit_full_recapture_and_undo(self):
        for subdir in ("core/livelab", "repos/vllm/livelab"):
            sys.path.insert(0, str(RSIBOX / subdir))
            self.addCleanup(sys.path.pop, 0)
        from adapter.dp import _checked_plan
        from adapter.host import Host
        from adapter.recapture import Engine
        from adapter.side import Side

        base = subprocess.check_output(
            ["git", "show", f"{BASE}:{BRIDGE.as_posix()}"], cwd=ADAPTER, text=True)
        plan = {"id": "tra109-cpu", "modules": {MODULE: {
            "on": ["worker"], "base_hash": sha256(base.encode()).hexdigest()[:16],
            "source": self.candidate,
        }}, "rebuild": ["recapture"], "recapture": {"modes": ["FULL"]}}
        self.assertIs(_checked_plan(plan), plan)
        with installed_bridge(base) as state:
            registered, = state.registrations
            original_dispatch = registered[1].dispatch
            original_code = original_dispatch.__code__
            call = state.core._int8_scaled_mm_func
            old_entries = {m: call(*operands(m, 5120, 8192)) for m in FULL_BUCKETS}
            graph = SimpleNamespace(runtime_mode="FULL", entries=old_entries)
            keys = {"FULL": set(FULL_BUCKETS)}

            @contextmanager
            def graph_session():
                state.monitor.cudagraph_capturing_enabled = True
                try:
                    yield
                finally:
                    state.monitor.cudagraph_capturing_enabled = False

            def capture(mode, m):
                args = operands(m, 5120, 8192)
                warmup = call(*args)
                graph.entries[m] = call(*args)
                self.assertEqual(graph.entries[m], warmup)

            engine = Engine(lambda: [graph], keys, capture, graph_session)
            side = Side("worker", scope={"r1_engine": engine}, rank=0)

            class Executor:
                def collective_rpc(self, name, timeout=None, args=()):
                    return [side.dispatch(*args)]

            control = state.root / "control"
            control.mkdir(mode=0o700)
            host = Host(SimpleNamespace(model_executor=Executor()), str(control))
            report = host.handle({"op": "txn", "plan": plan})
            self.assertEqual(report.get("outcome"), "committed", report)
            rebuilt = report["receipt"]["rebuild"]
            self.assertTrue(rebuilt["ok"], rebuilt)
            self.assertEqual({tuple(x[:2]) for x in rebuilt["ranks"]["0"]["captured"]},
                             {("FULL", m) for m in FULL_BUCKETS})
            expected = {**old_entries, **{m: (32 if m <= 32 else 64, 32, 256) for m in BUCKETS}}
            self.assertEqual(graph.entries, expected)
            self.assertEqual(len(state.registrations), 1)
            self.assertIs(registered[1].dispatch, original_dispatch)
            self.assertTrue(host.handle({"op": "undo", "txn": plan["id"]})["ok"])
            self.assertIs(graph.entries, old_entries)
            self.assertIs(original_dispatch.__code__, original_code)
            self.assertTrue(host.handle({"op": "at_base"})["ok"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
