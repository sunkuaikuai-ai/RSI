#!/usr/bin/env python3
"""Measure exact TRA-109-v3.1 + TRA-121 + TRA-114-v2 baselines on nmz30 HCU[7]."""
import sys
import time
from importlib import import_module
import torch
import triton

LANE = "/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/_lanes/TRA-109-v5"
sys.path.insert(0, f"{LANE}/adapter-das")
sys.path.insert(0, f"{LANE}/vllm-hcu")
sys.path.insert(0, f"{LANE}/vllm-hcu/adapter_extension/src")

from hcu_adapter.kernels import dsv41_grouped_int8_triton as woa_mod
from hcu_adapter.kernels import router_stagger_triton as router_mod
from hcu_adapter.kernels.mla_decode_rope_tiles_triton import _mask_copy_inverse_rope_heads
from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm

device = torch.device("cuda:0")


def bench_graph_40l(fn, *, reps=40, warmup=5, iters=30):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(iters):
        s.record()
        g.replay()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    ts.sort()
    med_ms = ts[len(ts) // 2]
    return med_ms, med_ms * 1000.0 / reps


@torch.inference_mode()
def main():
    print("=== Baseline WO-A & MaskCopy+InvRoPE (40L Cold-L2) ===")
    # 4 weights x 32 MiB = 128 MiB >> 8 MiB L2
    ws = [torch.randint(-128, 128, (8192, 4096), dtype=torch.int8, device=device) for _ in range(4)]
    wss = [torch.rand((8192, 1), dtype=torch.float32, device=device) * 0.02 + 0.001 for _ in range(4)]
    cs = torch.randn((512, 64), dtype=torch.float32, device=device)

    for m in [1, 6, 12, 18, 24, 30, 42, 48, 64]:
        res = torch.randn((m, 64, 512), dtype=torch.bfloat16, device=device)
        out_rope = torch.empty((m, 64, 512), dtype=torch.bfloat16, device=device)
        main_l = torch.ones((m,), dtype=torch.int32, device=device)
        pos = torch.arange(m, dtype=torch.int64, device=device)
        x = out_rope.view(m, 8, 4096)

        idx_state = [0]
        def run_mask():
            _mask_copy_inverse_rope_heads[(m, 4)](
                res, out_rope, main_l, None, pos, cs, 64, False, 16, 1,
                num_warps=4, enable_fp_fusion=False,
            )

        def run_woa_q():
            i = idx_state[0] % 4
            idx_state[0] += 1
            return woa_mod.grouped_projection_quantized(x, ws[i], wss[i])

        def run_mask_woa_q():
            _mask_copy_inverse_rope_heads[(m, 4)](
                res, out_rope, main_l, None, pos, cs, 64, False, 16, 1,
                num_warps=4, enable_fp_fusion=False,
            )
            i = idx_state[0] % 4
            idx_state[0] += 1
            return woa_mod.grouped_projection_quantized(x, ws[i], wss[i])

        def run_woa_bf16():
            i = idx_state[0] % 4
            idx_state[0] += 1
            return woa_mod.grouped_projection(x, ws[i], wss[i])

        ms_m, us_m = bench_graph_40l(run_mask)
        if m <= 48:
            ms_wq, us_wq = bench_graph_40l(run_woa_q)
            ms_mwq, us_mwq = bench_graph_40l(run_mask_woa_q)
        else:
            ms_wq, us_wq = 0.0, 0.0
            ms_mwq, us_mwq = 0.0, 0.0
        ms_wb, us_wb = bench_graph_40l(run_woa_bf16)
        print(f"M={m:2d} | MaskCopy={ms_m:.3f}ms ({us_m:.2f}us) | WOA_Q={ms_wq:.3f}ms ({us_wq:.2f}us) | Mask+WOA_Q={ms_mwq:.3f}ms ({us_mwq:.2f}us) | WOA_BF16={ms_wb:.3f}ms ({us_wb:.2f}us)")

    print("\n=== Baseline Router Solo vs Wave-3 Dual-Stream Contention ===")
    lightop_fuse = import_module("lightop").fuse_silu_mul_clamp_quant
    main_stream = torch.cuda.Stream()
    aux_stream = torch.cuda.Stream()
    # 8 weights x 3.93 MB = 31.4 MB >> 8 MB L2
    r_ws = [torch.randn((384, 5120), dtype=torch.bfloat16, device=device) for _ in range(8)]
    ws_up = [torch.randint(-64, 64, (4608, 5120), dtype=torch.int8, device=device) for _ in range(4)]
    sw_up = torch.ones((4608, 1), dtype=torch.float32, device=device)
    ws_dn = [torch.randint(-64, 64, (5120, 2304), dtype=torch.int8, device=device) for _ in range(4)]
    sw_dn = torch.ones((5120, 1), dtype=torch.float32, device=device)

    for m in [18, 24, 30, 48]:
        a_r = torch.randn((m, 5120), dtype=torch.bfloat16, device=device)
        r_idx = [0]
        def run_r():
            i = r_idx[0] % 8
            r_idx[0] += 1
            return router_mod.project(a_r, r_ws[i])

        ms_r_solo, us_r_solo = bench_graph_40l(run_r)

        a_mlp = torch.randint(-64, 64, (m, 5120), dtype=torch.int8, device=device)
        sa_mlp = torch.ones((m, 1), dtype=torch.float32, device=device)
        q_act = torch.empty((m, 2304), dtype=torch.int8, device=device)
        qs_act = torch.empty((m, 1), dtype=torch.float32, device=device)

        with torch.cuda.stream(aux_stream):
            for _ in range(3):
                up = try_scaled_mm(a_mlp, ws_up[0], sa_mlp, sw_up)
                lightop_fuse(up, 10.0, output=q_act, scales=qs_act)
                _ = try_scaled_mm(q_act, ws_dn[0], qs_act, sw_dn)
        with torch.cuda.stream(main_stream):
            for _ in range(3):
                run_r()
        torch.cuda.synchronize()

        # Simulate Wave-3: each layer on aux runs SharedGateUp+swiglu+SharedDown,
        # while on main stream, a ~6.4 us delay (or pre-op) happens before Router!
        # Let's test exact Wave-3 per-layer overlap and 5x40L overlap inside 160L Aux window
        g_aux_head = torch.cuda.CUDAGraph()
        with torch.cuda.stream(aux_stream):
            torch.cuda.synchronize()
            with torch.cuda.graph(g_aux_head, stream=aux_stream):
                for l in range(40):
                    idx = l % 4
                    up = try_scaled_mm(a_mlp, ws_up[idx], sa_mlp, sw_up)
                    lightop_fuse(up, 10.0, output=q_act, scales=qs_act)
                    _ = try_scaled_mm(q_act, ws_dn[idx], qs_act, sw_dn)
        g_aux160 = torch.cuda.CUDAGraph()
        with torch.cuda.stream(aux_stream):
            torch.cuda.synchronize()
            with torch.cuda.graph(g_aux160, stream=aux_stream):
                for l in range(160):
                    idx = l % 4
                    up = try_scaled_mm(a_mlp, ws_up[idx], sa_mlp, sw_up)
                    lightop_fuse(up, 10.0, output=q_act, scales=qs_act)
                    _ = try_scaled_mm(q_act, ws_dn[idx], qs_act, sw_dn)
        g_r40 = torch.cuda.CUDAGraph()
        with torch.cuda.stream(main_stream):
            torch.cuda.synchronize()
            with torch.cuda.graph(g_r40, stream=main_stream):
                for l in range(40):
                    router_mod.project(a_r, r_ws[l % 8])
        torch.cuda.synchronize()

        ev_t0 = torch.cuda.Event(enable_timing=True)
        ev_act = torch.cuda.Event(enable_timing=True)
        ev_done = torch.cuda.Event(enable_timing=True)
        rs = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
        re = [torch.cuda.Event(enable_timing=True) for _ in range(5)]

        # AuxSolo
        ts_aux_s = []
        for _ in range(10):
            with torch.cuda.stream(aux_stream):
                ev_act.record(aux_stream)
                g_aux160.replay()
                ev_done.record(aux_stream)
            torch.cuda.synchronize()
            ts_aux_s.append(ev_act.elapsed_time(ev_done))
        ts_aux_s.sort()
        aux_solo = ts_aux_s[len(ts_aux_s) // 2]

        # Concurrent
        samples = []
        for _ in range(10):
            torch.cuda.synchronize()
            with torch.cuda.stream(main_stream):
                ev_t0.record(main_stream)
            with torch.cuda.stream(aux_stream):
                aux_stream.wait_event(ev_t0)
                g_aux_head.replay()
                ev_act.record(aux_stream)
                g_aux160.replay()
                ev_done.record(aux_stream)
            with torch.cuda.stream(main_stream):
                main_stream.wait_event(ev_act)
                for k in range(5):
                    rs[k].record(main_stream)
                    g_r40.replay()
                    re[k].record(main_stream)
                main_stream.wait_event(ev_done)
            torch.cuda.synchronize()
            r_avg = sum(rs[k].elapsed_time(re[k]) for k in range(5)) / 5.0
            aux_c = ev_act.elapsed_time(ev_done)
            samples.append((r_avg, aux_c))
        samples.sort(key=lambda x: x[0])
        r_conc, aux_conc = samples[len(samples) // 2]
        print(f"M={m:2d} | RouterSolo={ms_r_solo:.3f}ms ({us_r_solo:.2f}us) | RouterConc={r_conc:.3f}ms ({r_conc*1000/40:.2f}us) | AuxSolo160={aux_solo:.3f}ms -> AuxConc160={aux_conc:.3f}ms")

if __name__ == "__main__":
    main()
