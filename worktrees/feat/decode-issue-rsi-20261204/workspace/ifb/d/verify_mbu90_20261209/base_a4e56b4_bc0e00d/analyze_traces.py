#!/usr/bin/env python3
"""Parse 8-rank Decode Torch Profiler traces (validate_hot.py 27.475ms methodology)
and extract dp0 per-module kernel breakdown + comparison against prior TRA-108+TRA-109-v2 record."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import re
from statistics import mean, median
import sys

NORMALIZED_HBM_MS = 27.475
ROWS_RE = re.compile(r"_generation_\d+\((\d+)\)")
DEEPEP_RE = re.compile(r"deep_ep::internode_ll::(?:dispatch|combine)<")


def parse_rank_trace(path_str: str) -> tuple[int, dict]:
    path = Path(path_str)
    rank = int(path.name.split("_")[0][2:])
    with gzip.open(path, "rt") as src:
        events = json.load(src)["traceEvents"]

    kernels: dict[int, list[dict]] = defaultdict(list)
    launches: dict[int, float] = {}
    annotations: list[dict] = []

    for event in events:
        args = event.get("args", {})
        if event.get("cat") == "kernel" and args.get("correlation") is not None:
            kernels[args["correlation"]].append(event)
        if event.get("name") == "hipGraphLaunch" and event.get("ph") == "X":
            launches[args.get("correlation")] = event["ts"]
        if event.get("cat") == "user_annotation" and "generation_" in event.get("name", ""):
            annotations.append(event)

    target_graphs = []
    for correlation, group in kernels.items():
        if correlation not in launches:
            continue
        ops = sorted(
            (ev for ev in group if DEEPEP_RE.search(ev["name"])),
            key=lambda ev: ev["ts"],
        )
        if len(ops) != 160 or any(
            ("dispatch<" if i % 4 < 2 else "combine<") not in ev["name"]
            for i, ev in enumerate(ops)
        ):
            continue
        start = min(ev["ts"] for ev in group)
        end = max(ev["ts"] + ev["dur"] for ev in group)
        launch = launches[correlation]
        descriptor = next(
            (ev["name"] for ev in annotations if ev["ts"] <= launch <= ev["ts"] + ev["dur"]),
            None,
        )
        row_match = ROWS_RE.search(descriptor or "")
        rows = int(row_match[1]) if row_match else None

        dispatch = sorted(
            (ev for ev in group if "deep_ep::internode_ll::dispatch<" in ev["name"]),
            key=lambda ev: ev["ts"],
        )
        shared = sorted(
            (ev for ev in group if "at::native::swiglu_clamp_quant_kernel" in ev["name"]),
            key=lambda ev: ev["ts"],
        )
        shared_other_stream = (
            sum(
                gate.get("args", {}).get("stream") != recv.get("args", {}).get("stream")
                for gate, recv in zip(shared, dispatch[1::2])
            )
            if len(shared) == 40
            else 0
        )
        shared_before_dispatch = (
            sum(gate["ts"] < send["ts"] for gate, send in zip(shared, dispatch[::2]))
            if len(shared) == 40
            else 0
        )

        # Kernel counts/ms inside this target graph
        triton_smm = [ev["dur"] for ev in group if ev["name"] == "scaled_mm_kernel"]
        grouped_int8 = [ev["dur"] for ev in group if ev["name"] == "_grouped_int8"]
        router_mt = [ev["dur"] for ev in group if "MT64x16x32" in ev["name"]]
        gather_topk = [ev["dur"] for ev in group if "gatherTopK" in ev["name"]]
        flashmla_prod = [ev["dur"] for ev in group if "flash_fwd_splitkv_mla_fp8_sparse_kernel" in ev["name"]]
        flashmla_comb = [ev["dur"] for ev in group if "flash_fwd_mla_combine_kernel" in ev["name"]]
        # Capture all Tensile/hipBLASLt Cijk_ kernels that are NOT router MT64x16x32
        cijk_i8 = [
            ev["dur"] for ev in group
            if ev["name"].startswith("Cijk_") and ("I8" in ev["name"] or "S8" in ev["name"])
        ]
        cijk_non_router = [
            ev["dur"] for ev in group
            if ev["name"].startswith("Cijk_") and "MT64x16x32" not in ev["name"]
        ]

        target_graphs.append({
            "duration_ms": (end - start) / 1000.0,
            "correlation": correlation,
            "descriptor": descriptor,
            "rows": rows,
            "num_kernels": len(group),
            "shared_gate_calls": len(shared),
            "shared_gate_other_stream": shared_other_stream,
            "shared_gate_before_dispatch": shared_before_dispatch,
            "triton_scaled_mm_count": len(triton_smm),
            "triton_scaled_mm_ms": sum(triton_smm) / 1000.0,
            "cijk_i8_count": len(cijk_i8),
            "cijk_i8_ms": sum(cijk_i8) / 1000.0,
            "cijk_non_router_count": len(cijk_non_router),
            "cijk_non_router_ms": sum(cijk_non_router) / 1000.0,
            "router_mt64x16x32_count": len(router_mt),
            "router_mt64x16x32_ms": sum(router_mt) / 1000.0,
            "gather_topk_count": len(gather_topk),
            "gather_topk_ms": sum(gather_topk) / 1000.0,
            "flashmla_producer_count": len(flashmla_prod),
            "flashmla_producer_ms": sum(flashmla_prod) / 1000.0,
            "flashmla_combine_count": len(flashmla_comb),
            "flashmla_combine_ms": sum(flashmla_comb) / 1000.0,
            "grouped_int8_count": len(grouped_int8),
            "grouped_int8_ms": sum(grouped_int8) / 1000.0,
        })

    assert target_graphs, f"no complete target graph on DP{rank}: {path}"
    target_graphs.sort(key=lambda x: x["correlation"])
    dp_ms = median(x["duration_ms"] for x in target_graphs)
    return rank, {
        "file": str(path),
        "median_ms": dp_ms,
        "min_ms": min(x["duration_ms"] for x in target_graphs),
        "max_ms": max(x["duration_ms"] for x in target_graphs),
        "modeled_mbu_pct": (NORMALIZED_HBM_MS * 100.0) / dp_ms,
        "target_graphs": target_graphs,
    }


def classify_kernel(name: str) -> str:
    if "DEEPGEMM_W4A8" in name:
        return "deepgemm_w4a8"
    if name == "scaled_mm_kernel":
        return "scaled_mm_triton"
    if name.startswith("Cijk_") and "MT64x16x32" in name:
        return "router_mt64x16x32"
    if name.startswith("Cijk_") and ("I8" in name or "S8" in name or "Int8" in name):
        return "scaled_mm_hipblaslt_int8"
    if name.startswith("Cijk_"):
        return "other_cijk_gemm"
    if "flash_fwd_splitkv_mla_fp8_sparse_kernel" in name or "flash_fwd_splitkv_mla_fp8_model1" in name:
        return "flashmla_producer"
    if "flash_fwd_mla_combine_kernel" in name:
        return "flashmla_combine"
    if "deep_ep::internode_ll::combine<" in name:
        return "deepep_combine"
    if "deep_ep::internode_ll::dispatch<" in name:
        return "deepep_dispatch"
    if "gatherTopK" in name:
        return "gather_topk"
    if "bitonicSortKVInPlace" in name:
        return "bitonic_sort"
    if "fp4_paged_logits" in name:
        return "fp4_paged_logits"
    if name == "_grouped_int8":
        return "grouped_int8_wo_a"
    if name in ("_boundary_partials", "_mix_reduce") or "mhc" in name.lower():
        return "mhc"
    if "swiglu_clamp_quant_kernel" in name:
        return "shared_swiglu"
    if any(tok in name for tok in ("per_token_dynamic_quant", "exact_rms_int8", "rms_norm_kernel", "_clamped_int8", "_per_token_quant_int8", "fusedDeepseekV4QNormRope")):
        return "quant_and_norm"
    return "other"


def dp0_detailed_breakdown(dp0_info: dict) -> dict:
    """Inspect the median-duration target graph on dp0 in full detail."""
    path = Path(dp0_info["file"])
    graphs = dp0_info["target_graphs"]
    # Pick the graph whose duration is closest to dp0 median_ms
    med_ms = dp0_info["median_ms"]
    med_graph = min(graphs, key=lambda g: abs(g["duration_ms"] - med_ms))
    corr = med_graph["correlation"]

    with gzip.open(path, "rt") as src:
        events = json.load(src)["traceEvents"]

    ks = [
        ev for ev in events
        if ev.get("cat") == "kernel" and ev.get("args", {}).get("correlation") == corr
    ]
    start = min(ev["ts"] for ev in ks)
    end = max(ev["ts"] + ev["dur"] for ev in ks)
    span_ms = (end - start) / 1000.0

    by_name: dict[str, list] = defaultdict(lambda: [0, 0.0, set()])
    by_module: dict[str, list] = defaultdict(lambda: [0, 0.0])

    for ev in ks:
        name = ev["name"]
        dur_ms = ev["dur"] / 1000.0
        stream = ev.get("args", {}).get("stream")
        by_name[name][0] += 1
        by_name[name][1] += dur_ms
        by_name[name][2].add(stream)
        mod = classify_kernel(name)
        by_module[mod][0] += 1
        by_module[mod][1] += dur_ms

    top_kernels = [
        {
            "name": name,
            "module": classify_kernel(name),
            "count": cnt,
            "total_ms": round(ms, 4),
            "streams": sorted(s for s in streams if s is not None),
        }
        for name, (cnt, ms, streams) in sorted(by_name.items(), key=lambda x: -x[1][1])[:50]
    ]

    all_gemm_and_mhc = [
        {
            "name": name,
            "module": classify_kernel(name),
            "count": cnt,
            "total_ms": round(ms, 4),
            "streams": sorted(s for s in streams if s is not None),
        }
        for name, (cnt, ms, streams) in sorted(by_name.items(), key=lambda x: -x[1][1])
        if name.startswith("Cijk_")
        or "scaled_mm" in name
        or "mhc" in name.lower()
        or name in ("_boundary_partials", "_mix_reduce", "_grouped_int8")
        or "int8" in name.lower()
        or "gemm" in name.lower()
        or "hipblas" in name.lower()
    ]

    modules_summary = {
        mod: {"count": cnt, "total_ms": round(ms, 4)}
        for mod, (cnt, ms) in sorted(by_module.items(), key=lambda x: -x[1][1])
    }
    # Derived combined totals
    flashmla_ms = modules_summary.get("flashmla_producer", {}).get("total_ms", 0.0) + modules_summary.get("flashmla_combine", {}).get("total_ms", 0.0)
    flashmla_cnt = modules_summary.get("flashmla_producer", {}).get("count", 0) + modules_summary.get("flashmla_combine", {}).get("count", 0)
    scaled_mm_all_ms = modules_summary.get("scaled_mm_triton", {}).get("total_ms", 0.0) + modules_summary.get("scaled_mm_hipblaslt_int8", {}).get("total_ms", 0.0)
    scaled_mm_all_cnt = modules_summary.get("scaled_mm_triton", {}).get("count", 0) + modules_summary.get("scaled_mm_hipblaslt_int8", {}).get("count", 0)

    return {
        "file": str(path),
        "correlation": corr,
        "descriptor": med_graph["descriptor"],
        "rows": med_graph["rows"],
        "graph_span_ms": round(span_ms, 4),
        "sum_kernel_dur_ms": round(sum(v[1] for v in by_name.values()), 4),
        "num_kernels": len(ks),
        "modules": modules_summary,
        "derived": {
            "scaled_mm_total_count": scaled_mm_all_cnt,
            "scaled_mm_total_ms": round(scaled_mm_all_ms, 4),
            "scaled_mm_triton_count": modules_summary.get("scaled_mm_triton", {}).get("count", 0),
            "scaled_mm_triton_ms": modules_summary.get("scaled_mm_triton", {}).get("total_ms", 0.0),
            "scaled_mm_hipblaslt_int8_count": modules_summary.get("scaled_mm_hipblaslt_int8", {}).get("count", 0),
            "scaled_mm_hipblaslt_int8_ms": modules_summary.get("scaled_mm_hipblaslt_int8", {}).get("total_ms", 0.0),
            "router_mt64x16x32_count": modules_summary.get("router_mt64x16x32", {}).get("count", 0),
            "router_mt64x16x32_ms": modules_summary.get("router_mt64x16x32", {}).get("total_ms", 0.0),
            "gather_topk_count": modules_summary.get("gather_topk", {}).get("count", 0),
            "gather_topk_ms": modules_summary.get("gather_topk", {}).get("total_ms", 0.0),
            "flashmla_producer_ms": modules_summary.get("flashmla_producer", {}).get("total_ms", 0.0),
            "flashmla_combine_ms": modules_summary.get("flashmla_combine", {}).get("total_ms", 0.0),
            "flashmla_total_count": flashmla_cnt,
            "flashmla_total_ms": round(flashmla_ms, 4),
            "grouped_int8_wo_a_ms": modules_summary.get("grouped_int8_wo_a", {}).get("total_ms", 0.0),
            "mhc_count": modules_summary.get("mhc", {}).get("count", 0),
            "mhc_ms": modules_summary.get("mhc", {}).get("total_ms", 0.0),
            "deepgemm_w4a8_ms": modules_summary.get("deepgemm_w4a8", {}).get("total_ms", 0.0),
            "deepep_dispatch_ms": modules_summary.get("deepep_dispatch", {}).get("total_ms", 0.0),
            "deepep_combine_ms": modules_summary.get("deepep_combine", {}).get("total_ms", 0.0),
            "fp4_paged_logits_ms": modules_summary.get("fp4_paged_logits", {}).get("total_ms", 0.0),
        },
        "gemm_and_mhc_kernels": all_gemm_and_mhc,
        "top_50_kernels": top_kernels,
    }


def analyze_trace_dir(trace_paths: list[Path]) -> dict:
    with ProcessPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(parse_rank_trace, [str(p) for p in sorted(trace_paths)]))
    per_rank = {rank: info for rank, info in sorted(results)}
    assert set(per_rank.keys()) == set(range(8)), f"Expected 8 ranks 0..7, got {sorted(per_rank.keys())}"

    all_graphs = [g for info in per_rank.values() for g in info["target_graphs"]]
    all_durations = [g["duration_ms"] for g in all_graphs]
    pooled_median_ms = median(all_durations)
    pooled_mbu_pct = (NORMALIZED_HBM_MS * 100.0) / pooled_median_ms

    by_rows: dict[int, list[dict]] = defaultdict(list)
    for rank, info in per_rank.items():
        for g in info["target_graphs"]:
            if g["rows"] is not None:
                by_rows[g["rows"]].append({"rank": rank, **g})

    row_summary = {}
    for rows, items in sorted(by_rows.items()):
        med = median(x["duration_ms"] for x in items)
        row_summary[str(rows)] = {
            "graphs": len(items),
            "ranks": sorted({x["rank"] for x in items}),
            "median_ms": round(med, 5),
            "modeled_mbu_pct": round((NORMALIZED_HBM_MS * 100.0) / med, 4),
            "min_ms": round(min(x["duration_ms"] for x in items), 5),
            "max_ms": round(max(x["duration_ms"] for x in items), 5),
            "median_triton_scaled_mm_count": median(x["triton_scaled_mm_count"] for x in items),
            "median_triton_scaled_mm_ms": round(median(x["triton_scaled_mm_ms"] for x in items), 4),
            "median_cijk_i8_count": median(x["cijk_i8_count"] for x in items),
            "median_cijk_i8_ms": round(median(x["cijk_i8_ms"] for x in items), 4),
            "median_router_mt64x16x32_ms": round(median(x["router_mt64x16x32_ms"] for x in items), 4),
            "median_gather_topk_ms": round(median(x["gather_topk_ms"] for x in items), 4),
            "median_flashmla_producer_ms": round(median(x["flashmla_producer_ms"] for x in items), 4),
            "median_flashmla_combine_ms": round(median(x["flashmla_combine_ms"] for x in items), 4),
            "median_grouped_int8_ms": round(median(x["grouped_int8_ms"] for x in items), 4),
        }

    shared_overlap = {
        "total_graphs": len(all_graphs),
        "total_layers_expected": len(all_graphs) * 40,
        "shared_gate_calls": sum(g["shared_gate_calls"] for g in all_graphs),
        "shared_gate_other_stream": sum(g["shared_gate_other_stream"] for g in all_graphs),
        "shared_gate_before_dispatch": sum(g["shared_gate_before_dispatch"] for g in all_graphs),
    }

    dp0_detail = dp0_detailed_breakdown(per_rank[0])

    return {
        "normalized_hbm_time_ms": NORMALIZED_HBM_MS,
        "total_target_graphs": len(all_graphs),
        "median_target_graph_ms": pooled_median_ms,
        "modeled_mbu_pct": pooled_mbu_pct,
        "min_target_graph_ms": min(all_durations),
        "max_target_graph_ms": max(all_durations),
        "shared_overlap_verification": shared_overlap,
        "by_rows": row_summary,
        "ranks": {str(r): info for r, info in per_rank.items()},
        "dp0_breakdown": dp0_detail,
    }


def load_bench(path: Path) -> dict:
    data = json.loads(path.read_text())
    keys = (
        "completed", "failed", "total_input_tokens", "total_output_tokens",
        "duration", "request_throughput", "output_throughput", "total_token_throughput",
        "mean_ttft_ms", "median_ttft_ms", "p95_ttft_ms", "p99_ttft_ms",
        "mean_tpot_ms", "median_tpot_ms", "p95_tpot_ms", "p99_tpot_ms",
        "mean_itl_ms", "median_itl_ms", "p95_itl_ms", "p99_itl_ms",
        "mean_e2el_ms", "median_e2el_ms", "p95_e2el_ms", "p99_e2el_ms",
    )
    return {k: data.get(k) for k in keys if k in data}


def main() -> None:
    out_dir = Path(sys.argv[1]).resolve()
    prof_dir = out_dir / "torch_profiler"
    new_traces = sorted(prof_dir.glob("dp*.pt.trace.json.gz"))
    assert len(new_traces) == 8, f"Expected 8 traces in {prof_dir}, found {len(new_traces)}"

    new_analysis = analyze_trace_dir(new_traces)

    # Also analyze prior TRA-108 aux + TRA-109-v2 record traces for apples-to-apples dp0 breakdown
    prior_tg_path = Path(
        "/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/"
        "worktrees/feat/decode-issue-rsi-20261204/workspace/ifb/d/rsipod_live/"
        "20261208_082236_W4iWQE/item25-verify/tra109-v2-tra112-v2.6nSMXg/"
        "joint-runtime/stack/candidate/target-graph.json"
    )
    prior_comp_path = prior_tg_path.parents[1] / "comparison.json"
    prior_analysis = None
    prior_bench = None
    if prior_tg_path.is_file():
        prior_tg = json.loads(prior_tg_path.read_text())
        prior_trace_paths = [Path(prior_tg["ranks"][str(r)]["file"]) for r in range(8)]
        if all(p.is_file() for p in prior_trace_paths):
            prior_analysis = analyze_trace_dir(prior_trace_paths)
    if prior_comp_path.is_file():
        prior_bench = json.loads(prior_comp_path.read_text()).get("candidate", {}).get("bench")

    rounds = {}
    for rname in ("round0_profile", "round1_clean", "round2_clean"):
        rfile = out_dir / rname / "bench_result.json"
        if rfile.is_file():
            rounds[rname] = load_bench(rfile)

    clean_rounds = [rounds[k] for k in ("round1_clean", "round2_clean") if k in rounds]
    clean_agg = {}
    if clean_rounds:
        for metric in ("mean_tpot_ms", "p95_tpot_ms", "p99_tpot_ms", "mean_itl_ms", "p95_itl_ms", "p99_itl_ms", "output_throughput", "duration"):
            vals = [r[metric] for r in clean_rounds if metric in r and r[metric] is not None]
            if vals:
                clean_agg[metric] = {
                    "mean": round(mean(vals), 4),
                    "min": round(min(vals), 4),
                    "max": round(max(vals), 4),
                    "values": [round(v, 4) for v in vals],
                }

    summary = {
        "experiment": "base_a4e56b4_bc0e00d",
        "repos": {
            "vllm_hcu": "a4e56b4",
            "adapter_das": "bc0e00d",
        },
        "config": {
            "host": "nmz10",
            "container": "vllm_033_1204_test_laibao",
            "port": 6543,
            "HCU_DSV41_LL_SHARED_OVERLAP": "aux",
            "VLLM_MOE_ROUTING_SIMULATION_STRATEGY": "uniform_random",
            "workload": "128K/1024/C64/N96 (seed=0, synthetic_acceptance_rates=[0.6]*5)",
        },
        "benchmarks": rounds,
        "clean_unprofiled_aggregate": clean_agg,
        "profiler": new_analysis,
        "prior_record_tra108_aux_plus_tra109_v2": {
            "bench": prior_bench,
            "median_target_graph_ms": prior_analysis["median_target_graph_ms"] if prior_analysis else 59.69251,
            "modeled_mbu_pct": prior_analysis["modeled_mbu_pct"] if prior_analysis else 46.02755,
            "by_rows": prior_analysis["by_rows"] if prior_analysis else None,
            "dp0_breakdown": prior_analysis["dp0_breakdown"] if prior_analysis else None,
        },
    }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("=== NEW BASELINE TARGET GRAPH SUMMARY ===")
    print(f"Total complete target graphs: {new_analysis['total_target_graphs']} (8 ranks)")
    print(f"Pooled median Target Graph: {new_analysis['median_target_graph_ms']:.3f} ms (min={new_analysis['min_target_graph_ms']:.3f}, max={new_analysis['max_target_graph_ms']:.3f})")
    print(f"Modeled MBU (27.475 / ms): {new_analysis['modeled_mbu_pct']:.3f}%")
    print("Shared overlap:", new_analysis["shared_overlap_verification"])
    print("By rows:", json.dumps(new_analysis["by_rows"], indent=2))
    print("\n=== DP0 DERIVED MODULE BREAKDOWN ===")
    print("NEW:", json.dumps(new_analysis["dp0_breakdown"]["derived"], indent=2))
    if prior_analysis:
        print("PRIOR (TRA-108 aux + TRA-109-v2):", json.dumps(prior_analysis["dp0_breakdown"]["derived"], indent=2))
    print("\n=== DP0 ALL GEMM & MHC KERNELS (NEW) ===")
    for k in new_analysis["dp0_breakdown"]["gemm_and_mhc_kernels"]:
        print(f"  {k['total_ms']:7.4f} ms | {k['count']:4d}x | {k['module']:25s} | {k['name'][:100]}")


if __name__ == "__main__":
    main()
