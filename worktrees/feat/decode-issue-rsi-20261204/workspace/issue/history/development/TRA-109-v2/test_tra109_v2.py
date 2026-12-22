"""CPU checks and offline RSIPod plan generation. Requires Python 3.11 or newer."""

from ast import parse, walk, FunctionDef
from contextlib import contextmanager
from dataclasses import dataclass, replace
from hashlib import sha256
import json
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
V1_PLAN = HERE.parents[3] / (
    "ifb/d/rsipod_live/20261208_082236_W4iWQE/item25-verify/TRA-109/plan.json"
)
MODULE = "hcu_adapter.bridges.vllm_scaled_mm"
BRIDGE = Path("hcu_adapter/bridges/vllm_scaled_mm.py")
GROUPED = "hcu_adapter.kernels.dsv41_grouped_int8_triton"
GROUPED_PATH = Path("hcu_adapter/kernels/dsv41_grouped_int8_triton.py")
DEVICE_HELPER = "hcu_adapter.kernels.indexer_topk_post_triton"
BASE = "a625e68f65b3170516321d0a6d7059124a37c7a8"
CORE = "vllm.model_executor.kernels.linear.scaled_mm.triton"
V1_CONTRACTS = ((1792, 5120), (4608, 5120), (5120, 8192))
V1_BUCKETS = (24, 30, 36, 42)
BUCKETS = (6, 12, 18, *V1_BUCKETS, 48)
FULL_BUCKETS = (*BUCKETS, 60, 72, 84, 96, 108, 120,
                144, 168, 192, 216, 240, 252)


@dataclass(frozen=True)
class Device:
    type: str = "cuda"
    index: int = 0


@dataclass
class Tensor:
    shape: tuple
    dtype: str
    device: Device = Device()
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
        return replace(self, shape=(self.numel() // columns if rows == -1 else rows, columns))

    def expand(self, rows, columns):
        return replace(self, shape=(rows, columns))

    def contiguous(self):
        return replace(self, dense=True)

    def new_empty(self, shape):
        return replace(self, shape=shape)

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
def installed_bridge(source, grouped_source, *, arch="gfx938", legacy=False):
    """Keep the live custom-op closure and native import binding in place."""
    with TemporaryDirectory(dir=ADAPTER) as directory:
        root = Path(directory)
        path = root / BRIDGE.name
        path.write_text(source)
        state = SimpleNamespace(calls=[], grouped_calls=[], quant_calls=[],
                                eager_result=None, registrations=[])
        core = ModuleType(CORE)

        def launch(tile, *args):
            state.calls.append((tile, args))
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

        monitor = ModuleType("vllm.compilation.monitor")
        monitor.cudagraph_capturing_enabled = False
        state.monitor = monitor
        state.root = root
        state.core = core
        torch = ModuleType("torch")
        torch.int8, torch.float32, torch.float16 = "int8", "float32", "float16"
        torch.float8_e4m3fn, torch.bfloat16 = "fp8", "bfloat16"
        torch.Tensor = Tensor
        torch.cuda = SimpleNamespace(device=lambda device: dummy_context(),
                                     is_current_stream_capturing=lambda: True,
                                     is_initialized=lambda: False,
                                     get_device_properties=lambda device:
                                         SimpleNamespace(multi_processor_count=64))
        torch.library = SimpleNamespace(custom_op=register)
        kernel = ModuleType("hcu_adapter.kernels.scaled_mm_lightop")
        kernel_path = ADAPTER / "hcu_adapter/kernels/scaled_mm_lightop.py"
        class Kernel:
            def __init__(self, function):
                self.function = function

            def __getitem__(self, grid):
                def launch(*args, **kwargs):
                    state.grouped_calls.append((grid, args, kwargs))
                return launch

        def quantize(x):
            state.quant_calls.append(x)
            return replace(x, dtype="int8"), Tensor((x.shape[0],), "float32", x.device)

        tl = SimpleNamespace(constexpr=object())
        modules = {
            GROUPED: ModuleType(GROUPED),
            "triton": SimpleNamespace(jit=Kernel, language=tl,
                                      cdiv=lambda x, y: (x + y - 1) // y,
                                      next_power_of_2=lambda x: 1 << (x - 1).bit_length()),
            "triton.language": tl,
            DEVICE_HELPER: SimpleNamespace(_supported_device=lambda index: arch == "gfx938"),
            "lightop.quant": SimpleNamespace(per_token_quant_int8=quantize),
            "vllm.compilation.monitor": monitor,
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
            grouped = modules[GROUPED]
            grouped.__file__ = str(root / GROUPED_PATH.name)
            grouped.__package__ = GROUPED.rsplit(".", 1)[0]
            Path(grouped.__file__).write_text(grouped_source)
            exec(compile(grouped_source, grouped.__file__, "exec"), vars(grouped))
            state.grouped = grouped
            state.bridge = bridge
            yield state


@contextmanager
def dummy_context():
    yield


def fp32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def bf16_bits(value):
    word, = struct.unpack("<I", struct.pack("<f", value))
    return (word + 0x7FFF + ((word >> 16) & 1)) >> 16


CONTRACTS = {
    (1792, 5120): "narrow",
    (32768, 1280): "wide",
    (4096, 1280): "narrow",
    (5120, 8192): "narrow",
    (4608, 5120): "narrow",
    (5120, 2304): "narrow",
    (25600, 6144): "wide",
    (129280, 5120): "vocab",
    (129280, 256): "vocab",
}
ROW_BLOCKS = dict(zip(BUCKETS, (16, 16, 32, 32, 32, 64, 64, 64)))


def expected_tile(m, kind):
    bm = ROW_BLOCKS[m]
    if kind == "narrow":
        return bm, 32, 256
    if kind == "wide":
        return bm, 64, 128 if bm == 64 else 256
    return bm, 128, 256


def baseline_source(path):
    return subprocess.check_output(
        ["git", "show", f"{BASE}:{path.as_posix()}"], cwd=ADAPTER, text=True,
    )


def running_sources(version):
    bridge = baseline_source(BRIDGE)
    if version == "v1":
        bridge = json.loads(V1_PLAN.read_text())["modules"][MODULE]["source"]
    return bridge, baseline_source(GROUPED_PATH)


def function_line(source, name):
    definition, = (node for node in walk(parse(source))
                   if isinstance(node, FunctionDef) and node.name == name)
    return definition.lineno


def make_plan(version, txn):
    bridge, grouped = running_sources(version)
    target = "install.<locals>.dispatch" if version == "base" else "_small_m_int8_tile"
    modules = {
        MODULE: (BRIDGE, bridge, target),
        GROUPED: (GROUPED_PATH, grouped, "grouped_projection"),
    }
    return {
        "id": txn,
        "modules": {
            name: {
                "on": ["worker"],
                "base_hash": sha256(source.encode()).hexdigest()[:16],
                "source": (ADAPTER / path).read_text(),
                "targets": [[target, function_line(source, target.rsplit(".", 1)[-1])]],
            }
            for name, (path, source, target) in modules.items()
        },
        "rebuild": ["recapture"],
        "recapture": {"modes": ["FULL"], "sizes": list(FULL_BUCKETS)},
    }


def grouped_call(state, m, shape=(8, 1024, 4096)):
    groups, rank, width = shape
    x = Tensor((m, groups, width), "bfloat16")
    weight = Tensor((groups * rank, width), "int8")
    scale = Tensor((groups * rank, 1), "float32")
    result = state.grouped.grouped_projection(x, weight, scale)
    return result, weight, scale


class Tra109V2Test(unittest.TestCase):
    candidate = (ADAPTER / BRIDGE).read_text()
    grouped_candidate = (ADAPTER / GROUPED_PATH).read_text()

    def test_dispatch_all_contracts_and_unchanged_operands(self):
        with installed_bridge(self.candidate, self.grouped_candidate) as state:
            state.monitor.cudagraph_capturing_enabled = True
            for m in BUCKETS:
                for (n, k), kind in CONTRACTS.items():
                    with self.subTest(m=m, n=n, k=k):
                        args = operands(m, n, k)
                        got = state.core._int8_scaled_mm_func(*args)
                        self.assertEqual(got, expected_tile(m, kind))
                        forwarded = state.calls[-1][1]
                        self.assertTrue(all(a is b for a, b in zip(args, forwarded)))
                        self.assertIsNone(forwarded[-1])

    def test_preserves_v1_launches(self):
        v1, grouped = running_sources("v1")
        with installed_bridge(v1, grouped) as state:
            state.monitor.cudagraph_capturing_enabled = True
            expected = {
                (m, n, k): state.core._int8_scaled_mm_func(*operands(m, n, k))
                for m in V1_BUCKETS for n, k in V1_CONTRACTS
            }
        with installed_bridge(self.candidate, self.grouped_candidate) as state:
            state.monitor.cudagraph_capturing_enabled = True
            for (m, n, k), tile in expected.items():
                self.assertEqual(state.core._int8_scaled_mm_func(*operands(m, n, k)), tile)

    def test_eager_and_unsupported_dispatch(self):
        with installed_bridge(self.candidate, self.grouped_candidate) as state:
            call = state.core._int8_scaled_mm_func
            args = operands(30, 5120, 8192)
            state.eager_result = "eager vendor"
            self.assertEqual(call(*args), "eager vendor")
            state.monitor.cudagraph_capturing_enabled = True
            self.assertEqual(call(*operands(31, 5120, 8192)), "eager vendor")
            self.assertEqual(call(*operands(60, 5120, 8192)), "eager vendor")
            self.assertEqual(call(*operands(30, 5120, 4096)), "eager vendor")
            a, b, sa, sb, dtype = args
            self.assertEqual(call(a, b, replace(sa, shape=(1,)), sb, dtype), "eager vendor")
            self.assertEqual(call(a, b, sa, replace(sb, dense=False), dtype), "eager vendor")
            self.assertEqual(call(a, b, sa, sb, "float16"), (64, 64, 256))
            self.assertEqual(call(*args, Tensor((5120,), dtype)), (64, 64, 256))
            self.assertEqual(call(replace(a, dtype="fp8"), replace(b, dtype="fp8"),
                                  sa, sb, dtype), "fp8 vendor")
            self.assertEqual(call(replace(a, dense=False), b, sa, sb, dtype), (64, 64, 256))

        for kwargs, expected in (
            ({"legacy": True}, (64, 64, 256)),
            ({"arch": "gfx936"}, Tensor((30, 5120), "bfloat16")),
        ):
            with installed_bridge(self.candidate, self.grouped_candidate, **kwargs) as state:
                state.monitor.cudagraph_capturing_enabled = True
                self.assertEqual(state.core._int8_scaled_mm_func(*args), expected)

    def test_grouped_launch_reuses_quantization_and_workspaces(self):
        with installed_bridge(self.candidate, self.grouped_candidate) as state:
            for m, bm in ROW_BLOCKS.items():
                with self.subTest(m=m):
                    project = state.grouped.grouped_projection
                    state.monitor.cudagraph_capturing_enabled = False
                    _, w, s = grouped_call(state, m)
                    baseline_grid, baseline_args, baseline_kwargs = state.grouped_calls[-1]
                    state.monitor.cudagraph_capturing_enabled = True
                    got = project(Tensor((m, 8, 4096), "bfloat16"), w, s)
                    grid, args, kwargs = state.grouped_calls[-1]
                    self.assertEqual((grid, args[-3:], kwargs), ((1, 32, 8), (bm, 32, 256),
                                                               {"num_warps": 4}))
                    self.assertEqual(baseline_grid, (1, 16, 8))
                    self.assertEqual(baseline_kwargs, kwargs)
                    self.assertEqual(baseline_args[:-3], args[:-3])
                    self.assertEqual(state.quant_calls[-1], state.quant_calls[-2])
                    self.assertEqual(state.quant_calls[-1].shape, (m * 8, 4096))
                    self.assertIs(args[1], w)
                    self.assertIs(args[3], s)
                    self.assertIs(args[4], got)

            grouped_call(state, 60)
            self.assertEqual(state.grouped_calls[-1][1][-3:], (64, 64, 256))
            grouped_call(state, 24, (4, 1024, 4096))
            self.assertEqual(state.grouped_calls[-1][1][-3:], (32, 64, 256))
            calls = len(state.grouped_calls)
            grouped_call(state, 0)
            self.assertEqual(len(state.grouped_calls), calls)

    def test_cpu_int32_and_bf16_epilogue(self):
        rng = Random(1092)
        with installed_bridge(self.candidate, self.grouped_candidate) as state:
            state.monitor.cudagraph_capturing_enabled = True
            for m in BUCKETS:
                for n, k in CONTRACTS:
                    tile = state.core._int8_scaled_mm_func(*operands(m, n, k))
                    self.check_sampled_dots(rng, m, n, k, tile)
                grouped_call(state, m)
                grid, args, _ = state.grouped_calls[-1]
                self.assertEqual(grid[2], 8)
                self.check_sampled_dots(rng, m, 1024, 4096, args[-3:], groups=8)

    def check_sampled_dots(self, rng, m, n, k, tile, *, groups=1):
        # Probe first/last rows and group/channel boundaries with signed INT8
        # extremes. Check flat token-major scale and writeback addresses too.
        bm, bn, bk = tile
        for row, group, channel in ((0, 0, 0), (m - 1, groups - 1, n - 1),
                                    (m // 2, groups // 2, min(bn, n - 1))):
            activations = rng.choices(range(-128, 128), k=k)
            weights = rng.choices(range(-128, 128), k=k)
            row_scales = [fp32(1 / (257 + i)) for i in range(m * groups)]
            channel_scale = fp32(1 / (769 + group * n + channel))
            scale = row_scales[row * groups + group]
            row_tile, row_lane = divmod(row, bm)
            col_tile, col_lane = divmod(channel, bn)
            local_row = row_tile * bm + row_lane
            local_col = col_tile * bn + col_lane
            out_index = (local_row * groups + group) * n + local_col
            self.assertEqual(out_index, (row * groups + group) * n + channel)
            reference = sum(a * b for a, b in zip(activations, weights))
            tiled = 0
            for start in range(0, k, bk):
                stop = min(start + bk, k)
                tiled += sum(activations[i] * weights[i] for i in range(start, stop))
            self.assertLess(abs(tiled), 2**31)
            self.assertEqual(tiled, reference)
            want = bf16_bits(fp32(fp32(fp32(reference) * scale) * channel_scale))
            got = bf16_bits(fp32(fp32(fp32(tiled) * scale) * channel_scale))
            self.assertEqual(got, want)

    def test_rsipod_commit_recapture_and_undo_from_base_and_v1(self):
        for version in ("base", "v1"):
            with self.subTest(version=version):
                self.exercise_rsipod(version)

    def test_rsipod_recapture_failure_restores_live_state(self):
        self.exercise_rsipod("base", fail_capture=True)

    def exercise_rsipod(self, version, *, fail_capture=False):
        for subdir in ("core/livelab", "repos/vllm/livelab"):
            sys.path.insert(0, str(RSIBOX / subdir))
            self.addCleanup(sys.path.pop, 0)
        from adapter.dp import _checked_plan
        from adapter.host import Host
        from adapter.recapture import Engine
        from adapter.side import Side

        plan = make_plan(version, f"tra109-v2-cpu-{version}")
        self.assertIs(_checked_plan(plan), plan)
        bridge, grouped = running_sources("base")
        with installed_bridge(bridge, grouped) as state:
            registered, = state.registrations
            dispatch = registered[1].dispatch
            grouped_projection = state.grouped.grouped_projection

            @contextmanager
            def graph_session():
                state.monitor.cudagraph_capturing_enabled = True
                try:
                    yield
                finally:
                    state.monitor.cudagraph_capturing_enabled = False

            def replay_key(m):
                scaled = tuple(state.core._int8_scaled_mm_func(*operands(m, n, k))
                               for n, k in CONTRACTS)
                grouped_call(state, m)
                return scaled, state.grouped_calls[-1][1][-3:]

            with graph_session():
                base_entries = {m: replay_key(m) for m in FULL_BUCKETS}
            graph = SimpleNamespace(runtime_mode="FULL", entries=base_entries)
            keys = {"FULL": set(FULL_BUCKETS)}
            captures = []

            def capture(mode, m):
                if fail_capture and m == 30:
                    raise RuntimeError("forced capture failure")
                self.assertEqual(mode, "FULL")
                warmup = replay_key(m)
                graph.entries[m] = replay_key(m)
                self.assertEqual(graph.entries[m], warmup)
                captures.append(m)

            engine = Engine(lambda: [graph], keys, capture, graph_session)
            side = Side("worker", scope={"r1_engine": engine}, rank=0)

            class Executor:
                def collective_rpc(self, name, timeout=None, args=()):
                    return [side.dispatch(*args)]

            control = state.root / "control"
            control.mkdir(mode=0o700)
            host = Host(SimpleNamespace(model_executor=Executor()), str(control))
            if version == "v1":
                v1_plan = json.loads(V1_PLAN.read_text())
                v1 = host.handle({"op": "txn", "plan": v1_plan})
                self.assertEqual(v1.get("outcome"), "committed", v1)
                self.assertIsNot(graph.entries, base_entries)
                captures.clear()
            old_entries = graph.entries
            previous_codes = (dispatch.__code__, grouped_projection.__code__)
            old_helper = getattr(state.bridge, "_small_m_int8_tile", None)
            old_helper_code = None if old_helper is None else old_helper.__code__
            report = host.handle({"op": "txn", "plan": plan})
            if fail_capture:
                self.assertNotEqual(report.get("outcome"), "committed", report)
                self.assertIn("forced capture failure", str(report))
                self.assertTrue(captures)
            else:
                self.assertEqual(report.get("outcome"), "committed", report)
                rebuilt = report["receipt"]["rebuild"]
                self.assertTrue(rebuilt["ok"], rebuilt)
                hashes = report["receipt"]["commit_hashes"]["participants"]["workers"]
                self.assertEqual({key.split(":")[0] for key in hashes}, {MODULE, GROUPED})
                self.assertTrue(all(hashes.values()))
                self.assertEqual({tuple(x[:2]) for x in rebuilt["ranks"]["0"]["captured"]},
                                 {("FULL", m) for m in FULL_BUCKETS})
                expected = {**old_entries, **{
                    m: (tuple(expected_tile(m, kind) for kind in CONTRACTS.values()),
                        (ROW_BLOCKS[m], 32, 256))
                    for m in BUCKETS
                }}
                self.assertEqual(graph.entries, expected)
                self.assertEqual(len(state.registrations), 1)
                self.assertIs(registered[1].dispatch, dispatch)
                self.assertIs(state.grouped.grouped_projection, grouped_projection)
                self.assertTrue(host.handle({"op": "undo", "txn": plan["id"]})["ok"])
            self.assertIs(graph.entries, old_entries)
            self.assertEqual(keys, {"FULL": set(FULL_BUCKETS)})
            self.assertIs(dispatch.__code__, previous_codes[0])
            self.assertIs(grouped_projection.__code__, previous_codes[1])
            self.assertIs(getattr(state.bridge, "_small_m_int8_tile", None), old_helper)
            if old_helper is not None:
                self.assertIs(old_helper.__code__, old_helper_code)
                self.assertTrue(host.handle({"op": "undo", "txn": v1_plan["id"]})["ok"])
                self.assertIs(graph.entries, base_entries)
            self.assertTrue(host.handle({"op": "at_base"})["ok"])


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--plan":
        import argparse

        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--plan", choices=("base", "v1"), required=True)
        parser.add_argument("--id", default="tra109-v2")
        args = parser.parse_args()
        print(json.dumps(make_plan(args.plan, args.id), indent=2))
    else:
        unittest.main(verbosity=2)
