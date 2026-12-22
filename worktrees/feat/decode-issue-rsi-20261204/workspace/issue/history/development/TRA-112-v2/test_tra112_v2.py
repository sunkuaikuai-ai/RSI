#!/usr/bin/env python3
"""CPU checks by default. Use --gpu for the standalone FlashMLA Wave-2 probe."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shlex
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory


SWITCH = "FLASH_MLA_MODEL1_LDS_Q"
NO_SPLIT = "FLASH_MLA_SPARSE_DECODE_DISABLE_SPLITKV"
STOCK = "flash_fwd_splitkv_mla_fp8_sparse_kernel"
CANDIDATE = "flash_fwd_splitkv_mla_fp8_model1_lds_q_kernel"
SOURCE = "csrc/gfx93/decode/sparse_fp8/splitkv_mla.cuh"
DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "_lanes/TRA-112-v2/flashmla"


def test_dispatch_and_layout(root, scratch):
    source = (root / SOURCE).read_text()
    gate = re.search(r"inline bool use_model1_lds_q\(.*?\n}", source, re.S).group()
    q_fragment = re.search(
        r"const Element\* q_lo = .*?;\n\s*const Element\* q_hi = .*?;",
        source, re.S,
    ).group()
    assert "use_model1_lds_q(params, enabled) && current_device_is_gfx938()" in source
    assert "MODEL_TYPE == ModelType::MODEL1 && NUM_HEADS == 64 && HAVE_TOPK_LENGTH" in source

    # Compile the production admission predicate and Q read addresses. Model the
    # writes independently from lds_direct_copy_q's wave/half layout.
    cpp = scratch / "dispatch_layout.cpp"
    cpp.write_text("""
#include <array>
#include <cassert>
#include <cstring>

struct SparseAttnDecodeParams {
    int b = 24, s_q = 1, h_q = 64, topk = 128, extra_topk = 512, num_sm_parts = 64;
    const void *topk_length = this, *extra_kv = this, *extra_indices = this,
               *extra_topk_length = this, *lse_accum = this;
};
""" + gate + """
int main() {
    for (int b = 0; b <= 40; ++b) {
        SparseAttnDecodeParams p;
        p.b = b;
        assert(use_model1_lds_q(p, "1") == (b >= 24 && b <= 30));
    }
    for (const char* value : {static_cast<const char*>(nullptr), "", "0", "true", "01"}) {
        assert(!use_model1_lds_q(SparseAttnDecodeParams{}, value));
    }
    for (auto field : {&SparseAttnDecodeParams::topk_length, &SparseAttnDecodeParams::extra_kv,
                       &SparseAttnDecodeParams::extra_indices, &SparseAttnDecodeParams::extra_topk_length,
                       &SparseAttnDecodeParams::lse_accum}) {
        SparseAttnDecodeParams p;
        p.*field = nullptr;
        assert(!use_model1_lds_q(p, "1"));
    }
    for (auto field : {&SparseAttnDecodeParams::s_q, &SparseAttnDecodeParams::h_q,
                       &SparseAttnDecodeParams::topk, &SparseAttnDecodeParams::extra_topk,
                       &SparseAttnDecodeParams::num_sm_parts}) {
        SparseAttnDecodeParams p;
        p.*field *= 2;
        assert(!use_model1_lds_q(p, "1"));
    }
    using Element = int;
    constexpr int BLOCK_M = 16, HEAD_DIM_K = 512;
    std::array<Element, BLOCK_M * HEAD_DIM_K> q_lds{};
    for (int half = 0; half < 2; ++half) {
        for (int block = 0; block < 2; ++block) {
            for (int wave = 0; wave < 4; ++wave) {
                for (int lane = 0; lane < 64; ++lane) {
                    for (int i = 0; i < 8; ++i) {
                        int dst = (((half * 2 + block) * 4 + wave) * 64 + lane) * 8 + i;
                        int head = lane % 16;
                        int dim = block * 256 + wave * 64 + (lane / 16) * 16 + half * 8 + i;
                        q_lds.at(dst) = head * HEAD_DIM_K + dim;
                    }
                }
            }
        }
    }
    const Element* s_q = q_lds.data();
    for (int k = 0; k < 8; ++k) {
        for (int lane_idx = 0; lane_idx < 64; ++lane_idx) {
""" + q_fragment + """
            int expected = (lane_idx % 16) * HEAD_DIM_K + k * 64 + (lane_idx / 16) * 16;
            for (int i = 0; i < 8; ++i) {
                assert(q_lo[i] == expected + i);
                assert(q_hi[i] == expected + 8 + i);
            }
        }
    }
    // The FP32 pair store must cover each output element exactly once.
    std::array<int, BLOCK_M * HEAD_DIM_K> written{};
    for (int wave = 0; wave < 4; ++wave) {
        for (int lane = 0; lane < 64; ++lane) {
            for (int n = 0; n < 4; ++n) {
                for (int i = 0; i < 4; ++i) {
                    int row = lane % 16;
                    int col = (lane / 16) * 2 + n * 128 + (wave % 2) * 8 + (wave / 2) * 64 + i * 16;
                    assert(col % 2 == 0 && col + 1 < HEAD_DIM_K);
                    assert(++written.at(row * HEAD_DIM_K + col) == 1);
                    assert(++written.at(row * HEAD_DIM_K + col + 1) == 1);
                }
            }
        }
    }
    for (int count : written) assert(count == 1);
}
""")
    exe = cpp.with_suffix("")
    subprocess.run([*shlex.split(os.environ.get("CXX", "c++")), "-std=c++17", "-Wall", "-Wextra",
                    "-Werror", str(cpp), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
    print("PASS CPU admission, all 8,192 Q values, and all 8,192 FP32 output coordinates", flush=True)


def test_trace(path):
    groups = defaultdict(list)
    with gzip.open(path, "rt") as stream:
        for event in json.load(stream)["traceEvents"]:
            if event.get("cat") == "kernel":
                groups[event["args"]["correlation"]].append(event)
    admitted = 0
    for cid, events in sorted(groups.items()):
        producers = [e for e in events if STOCK in e["name"]]
        routing = [e for e in events if "sbtopk::gatherTopK" in e["name"]]
        if len(producers) != 40:
            continue
        assert len(routing) == 40
        streams = defaultdict(list)
        for event in sorted(events, key=lambda e: e["ts"]):
            streams[event["args"]["stream"]].append(event["name"])
        routing_sorts = []
        for names in streams.values():
            for i, name in enumerate(names):
                if "sbtopk::gatherTopK" not in name:
                    continue
                assert "uniform_and_transform" in names[i - 1]
                assert "bitonicSortKVInPlace" in names[i + 1]
                assert "FillFunctor<float>" in names[i + 2]
                assert "FillFunctor<int>" in names[i + 3]
                assert "internode_ll::dispatch" in names[i + 4]
                routing_sorts.append(names[i + 1])
        assert len(routing_sorts) == 40
        assert sum("adaptive_topk_kernel" in e["name"] for e in events) == 8
        print(f"PASS trace correlation={cid} producer={sum(e['dur'] for e in producers):.3f} us "
              f"routing_gather={sum(e['dur'] for e in routing):.3f} us "
              f"routing_sort={sum(e['dur'] for e in events if e['name'] in routing_sorts):.3f} us")
        admitted += 1
    assert admitted == 6, admitted


@dataclass(frozen=True)
class Case:
    name: str
    rows: int = 24
    heads: int = 64
    queries: int = 1
    extra_width: int = 512
    extra_lengths: bool = True
    no_split: bool = False

    @property
    def admits_candidate(self):
        return (24 <= self.rows <= 30 and self.heads == 64 and self.queries == 1
                and self.extra_width == 512 and self.extra_lengths and not self.no_split)


CASES = (
    Case("b24"),
    Case("b30", rows=30),
    Case("b23", rows=23),
    Case("h32", heads=32),
    Case("sq2", queries=2),
    Case("swa_only", extra_width=0, extra_lengths=False),
    Case("k2048", extra_width=2048),
    Case("static_extra_length", extra_lengths=False),
    Case("explicit_no_split", no_split=True),
)


def fixture(torch, quant, case, device="cuda"):
    # A 32K compressed bank models the 128K/C4 cache footprint.
    def pack(page_size, total, dense):
        values = torch.randn((total // page_size, page_size, 1, 512),
                             dtype=torch.bfloat16, device=device) * 0.25
        cache = quant.quantize_k_cache(values, quant.FP8KVCacheLayout.MODEL1_FP8Sparse)
        return cache.contiguous().view(torch.uint8) if dense else cache.view(torch.uint8)

    def selectors(width, capacity):
        rows = torch.stack([torch.randperm(capacity)[:width] for _ in range(case.rows * case.queries)])
        return rows.reshape(case.rows, case.queries, width).to(device=device, dtype=torch.int32)

    row = torch.arange(case.rows, device=device, dtype=torch.int32)
    main_ids = selectors(128, 512)
    extra_ids = selectors(case.extra_width, 32768) if case.extra_width else None
    main_lens = torch.empty_like(row)
    extra_lens = torch.empty_like(row) if case.extra_lengths else None
    small_page, large_page = (32, 64) if case.rows == 24 else (64, 32)
    q = torch.randn((case.rows, case.queries, case.heads, 512), dtype=torch.bfloat16, device=device)
    sink = torch.linspace(-3, 12, case.heads, device=device)
    sink[0], sink[1] = -float("inf"), float("inf")
    args = dict(q=q, k_cache=pack(small_page, 512, True), block_table=None,
                cache_seqlens=None, head_dim_v=512, softmax_scale=512 ** -0.5,
                is_fp8_kvcache=True, indices=main_ids, topk_length=main_lens,
                attn_sink=sink, extra_k_cache=pack(large_page, 32768, False) if case.extra_width else None,
                extra_indices_in_kvcache=extra_ids, extra_topk_length=extra_lens)

    def fill(phase):
        if phase == 0:
            main_lens.fill_(128)
            if extra_lens is not None:
                extra_lens.fill_(case.extra_width)
            return
        main_lens.copy_((row * 65) % 129)
        main_ids[-1, :, 0] = -1
        if extra_ids is not None:
            extra_ids[-1, :, 8] = -1
        if extra_lens is not None:
            extra_lens.copy_((case.extra_width - row * 127 - 1) % (case.extra_width + 1))
            extra_lens[0] = 0
        q.mul_(0.5)

    return args, fill


def capture(torch, run, enabled, case):
    os.environ[SWITCH] = str(int(enabled))
    os.environ[NO_SPLIT] = str(int(case.no_split))
    warmup = torch.cuda.Stream()
    warmup.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup):
        run()
    torch.cuda.current_stream().wait_stream(warmup)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = run()
    return graph, outputs


def profile_graph(torch, graph, path, expected, repeats=8):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA]) as profile:
        for _ in range(repeats):
            graph.replay()
        torch.cuda.synchronize()
    profile.export_chrome_trace(str(path))
    events = json.loads(path.read_text())["traceEvents"]
    producers = [e for e in events if e.get("cat") == "kernel"
                 and (STOCK in e["name"] or CANDIDATE in e["name"])]
    assert len(producers) == repeats and all(expected in e["name"] for e in producers), path
    return statistics.median(e["dur"] for e in producers)


def time_graph(torch, graph, repeats=60):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(8):
        graph.replay()
    samples = []
    for _ in range(5):
        start.record()
        for _ in range(repeats):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / repeats)
    return statistics.median(samples)


def test_graph_case(torch, native, quant, case, profile_dir, fresh_planner):
    args, fill = fixture(torch, quant, case)
    use_fresh_plan = fresh_planner is not None and case.admits_candidate

    def run():
        meta = native.get_mla_metadata()[0]
        if use_fresh_plan:
            plan = torch.empty((64, 8), dtype=torch.int32, device="cuda")
            splits = torch.empty((case.rows + 1,), dtype=torch.int32, device="cuda")
            fresh_planner._fresh_native_plan[(1,)](
                args["topk_length"], args["extra_topk_length"], plan, splits, case.rows, True,
                *fresh_planner._plan_lanes(case.rows), num_warps=1)
            meta.tile_scheduler_metadata, meta.num_splits = plan, splits
        out, lse = native.flash_mla_with_kvcache(tile_scheduler_metadata=meta, **args)
        return out, lse, meta.tile_scheduler_metadata, meta.num_splits

    def assert_equal(actual, expected, label):
        for i, field in ((0, "output"), (1, "LSE"), (3, "split prefix")):
            a, b = actual[i], expected[i]
            assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)), (label, field)
        plan, ref_plan = actual[2], expected[2]
        active = ref_plan[:, 0] < case.rows
        assert torch.equal(plan[:, 0] < case.rows, active), (label, "active partitions")
        assert torch.equal(plan[active, :7], ref_plan[active, :7]), (label, "plan")

    fill(0)
    captures = [capture(torch, run, enabled, case) for enabled in (False, True)]
    for phase in (0, 1):
        if phase == 1:
            fill(1)
        os.environ[SWITCH] = "0"
        expected = run()
        os.environ[SWITCH] = "1"
        assert_equal(run(), expected, f"{case.name}/{phase}/eager")
        for enabled, (graph, outputs) in enumerate(captures):
            # The captured function must stay selected even after changing the host switch.
            os.environ[SWITCH] = str(1 - enabled)
            graph.replay()
            assert_equal(outputs, expected, f"{case.name}/{phase}/graph/{enabled}")
        output, lse, _, prefix = expected
        assert torch.isfinite(output).all()
        assert (output[:, :, 1, :] == 0).all()
        if phase == 1 and case.extra_lengths:
            assert (output[0] == 0).all() and torch.isposinf(lse[0]).all()
        print(f"PASS GPU {case.name} phase={phase} splits={dict(Counter(prefix.diff().tolist()))}", flush=True)
        if case.admits_candidate:
            base, candidate = (time_graph(torch, graph) for graph, _ in captures)
            print(f"  unprofiled standalone replay median base={base:.3f} us candidate={candidate:.3f} us",
                  flush=True)
        if phase == 0 or case.admits_candidate:
            times = []
            for enabled, (graph, _) in enumerate(captures):
                expected_kernel = CANDIDATE if enabled and case.admits_candidate else STOCK
                os.environ[SWITCH] = str(1 - enabled)
                times.append(profile_graph(torch, graph, profile_dir / f"{case.name}-{phase}-{enabled}.json",
                                           expected_kernel))
            print(f"  producer medians base={times[0]:.3f} us candidate={times[1]:.3f} us "
                  f"scaled_40x_delta={(times[0] - times[1]) * 40 / 1000:.3f} ms", flush=True)


def device_probe(args, root, profile_dir):
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(root), str(root / "tests")]
    import torch
    import quant
    from flash_mla import flash_mla_interface as native

    extension = Path(native.flash_mla_cuda.__file__).resolve()
    assert extension.parent == root / "flash_mla", extension
    assert torch.version.hip and torch.cuda.device_count() == 1, "Expose one GPU to the probe"
    props = torch.cuda.get_device_properties(0)
    assert props.gcnArchName.split(":")[0] == "gfx938" and props.multi_processor_count == 64, props
    print(f"extension={extension} sha256={sha256(extension.read_bytes()).hexdigest()} "
          f"torch={torch.__version__} device={props}", flush=True)
    planner = None
    if args.adapter_root:
        sys.path.insert(0, str(args.adapter_root.resolve()))
        from hcu_adapter.kernels import mla_native_plan_triton as planner
        print(f"planner={planner.__file__}", flush=True)
    torch.manual_seed(112)
    with torch.inference_mode():
        for case in CASES:
            test_graph_case(torch, native, quant, case, profile_dir, planner)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flashmla-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--trace", type=Path, help="Check attribution in the supplied rank-0 trace")
    parser.add_argument("--gpu", action="store_true", help="Run the isolated gfx938 device probe")
    parser.add_argument("--profile-dir", type=Path, help="Retain GPU replay traces here")
    parser.add_argument("--adapter-root", type=Path, help="Use Adapter's fresh planner for B24/B30")
    args = parser.parse_args()
    root = args.flashmla_root.resolve()
    work = root / "build"
    work.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="test-tra112-v2-", dir=work) as tmp:
        scratch = Path(tmp)
        test_dispatch_and_layout(root, scratch)
        if args.trace:
            test_trace(args.trace)
        if args.gpu:
            profile_dir = args.profile_dir or scratch
            profile_dir.mkdir(parents=True, exist_ok=True)
            device_probe(args, root, profile_dir)
    print("PASS TRA-112-v2 " + ("CPU and GPU" if args.gpu else "CPU checks"), flush=True)


if __name__ == "__main__":
    main()
