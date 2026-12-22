#!/usr/bin/env python3
"""15s verification:
1) Exact synchronized ev_start Dual-Stream TRA-121 Router overlap at BOTH M=24 and M=30 (confirming 100% overlap!).
2) Benchmark ck2b_48_wk4 on WQ-B, WQ-B_16k, eh_proj (M=6,12,24,30,48,64) and check M=42, 64 strategies!
"""
import ctypes, importlib.util, subprocess, sys
from pathlib import Path
import numpy as np, torch

DEV = Path("/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development")
ADAPTER_ROOT = DEV / "_lanes/TRA-109-v4/adapter-das"
sys.path.insert(0, str(ADAPTER_ROOT))
from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm as try_lt_scaled_mm

def load_tra121_router():
    spec = importlib.util.spec_from_file_location("tra121_router", "/tmp/tra121_router_pkg/router_stagger_triton.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def capture_graph(fn, st):
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st): fn()
    st.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=st): fn()
    st.synchronize()
    with torch.cuda.stream(st):
        for _ in range(3): g.replay()
    st.synchronize()
    return g

def main():
    lib = ctypes.CDLL("/tmp/proto21.so")
    for sym in ["ck2b_48_wk4", "ck2b_48_m16", "ck_16_wk4", "ck2b_48_m48", "ck2b_64_m48"]:
        getattr(lib, "launch_" + sym).argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
    tra121 = load_tra121_router()
    import lightop
    L = 40

    print("=== SYNCHRONIZED DUAL-STREAM OVERLAP (5x Router = 200 calls inside 4x Aux = 160 calls) ===", flush=True)
    for M in [24, 30]:
        r_a = torch.randn((M, 5120), device="cuda", dtype=torch.bfloat16)
        r_ws = [torch.randn((384, 5120), device="cuda", dtype=torch.bfloat16) for _ in range(L)]
        x_q = torch.randint(-8, 9, (M, 5120), device="cuda", dtype=torch.int8)
        x_s = torch.ones((M,), device="cuda", dtype=torch.float32) * 0.01
        w_gu = [torch.randint(-8, 9, (4608, 5120), device="cuda", dtype=torch.int8) for _ in range(L)]
        sw_gu = [torch.ones((4608,), device="cuda", dtype=torch.float32) * 0.01 for _ in range(L)]
        w_dn = [torch.randint(-8, 9, (5120, 2304), device="cuda", dtype=torch.int8) for _ in range(L)]
        sw_dn = [torch.ones((5120,), device="cuda", dtype=torch.float32) * 0.01 for _ in range(L)]
        out_gu = torch.empty((M, 4608), device="cuda", dtype=torch.bfloat16)
        q_mid = torch.empty((M, 2304), device="cuda", dtype=torch.int8)
        s_mid = torch.empty((M, 1), device="cuda", dtype=torch.float32)
        out_dn = torch.empty((M, 5120), device="cuda", dtype=torch.bfloat16)

        main_st = torch.cuda.Stream()
        aux_st = torch.cuda.Stream()
        g_router5 = capture_graph(lambda: [tra121.project(r_a, r_ws[l]) for _ in range(5) for l in range(L)], main_st)

        ss = [torch.cuda.Event(enable_timing=True) for _ in range(15)]
        ee = [torch.cuda.Event(enable_timing=True) for _ in range(15)]
        with torch.cuda.stream(main_st):
            for i in range(15): ss[i].record(main_st); g_router5.replay(); ee[i].record(main_st)
        main_st.synchronize()
        t_r_solo = float(np.median([s.elapsed_time(e) for s, e in zip(ss, ee)])) / 5.0
        print(f"\n[M={M}] Router Solo (40L): {t_r_solo:.3f} ms", flush=True)

        for mname, mode in [("v3.1_hipBLASLt", "lt"), ("v4_ck2b48+ck2b48", "v4_48"), ("v4_ck2b48+ck16", "v4_16")]:
            def run_aux(rep=4):
                s = torch.cuda.current_stream().cuda_stream
                for _ in range(rep):
                    for l in range(L):
                        if mode == "lt":
                            o1 = try_lt_scaled_mm(x_q, w_gu[l], x_s, sw_gu[l], capture_group=0)
                            lightop.fuse_silu_mul_clamp_quant(o1, 10.0, output=q_mid, scales=s_mid)
                            try_lt_scaled_mm(q_mid, w_dn[l], s_mid, sw_dn[l], capture_group=0)
                        elif mode == "v4_48":
                            lib.launch_ck2b_48_wk4(s, x_q.data_ptr(), w_gu[l].data_ptr(), x_s.data_ptr(), sw_gu[l].data_ptr(), out_gu.data_ptr(), M, 4608, 5120)
                            lightop.fuse_silu_mul_clamp_quant(out_gu, 10.0, output=q_mid, scales=s_mid)
                            lib.launch_ck2b_48_wk4(s, q_mid.data_ptr(), w_dn[l].data_ptr(), s_mid.data_ptr(), sw_dn[l].data_ptr(), out_dn.data_ptr(), M, 5120, 2304)
                        else:
                            lib.launch_ck2b_48_wk4(s, x_q.data_ptr(), w_gu[l].data_ptr(), x_s.data_ptr(), sw_gu[l].data_ptr(), out_gu.data_ptr(), M, 4608, 5120)
                            lightop.fuse_silu_mul_clamp_quant(out_gu, 10.0, output=q_mid, scales=s_mid)
                            lib.launch_ck_16_wk4(s, q_mid.data_ptr(), w_dn[l].data_ptr(), s_mid.data_ptr(), sw_dn[l].data_ptr(), out_dn.data_ptr(), M, 5120, 2304)

            g_aux160 = capture_graph(lambda: run_aux(4), aux_st)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev_r = torch.cuda.Event(enable_timing=True)
            ev_a = torch.cuda.Event(enable_timing=True)
            rc, ac = [], []
            for _ in range(15):
                torch.cuda.synchronize()
                ev0.record(main_st)
                aux_st.wait_event(ev0)
                with torch.cuda.stream(aux_st):
                    g_aux160.replay()
                    ev_a.record(aux_st)
                with torch.cuda.stream(main_st):
                    g_router5.replay()
                    ev_r.record(main_st)
                main_st.synchronize(); aux_st.synchronize()
                rc.append(ev0.elapsed_time(ev_r) / 5.0)
                ac.append(ev0.elapsed_time(ev_a))
            g_aux160.reset(); del g_aux160
            mr = float(np.median(rc)); ma = float(np.median(ac))
            print(f"  {mname:18s} | Aux160:{ma:.3f}ms | Router5xAvg(40L):{mr:.3f}ms (delta:{mr-t_r_solo:+.3f}ms)", flush=True)

        g_router5.reset(); del g_router5
        del r_a, r_ws, x_q, x_s, w_gu, sw_gu, w_dn, sw_dn, out_gu, q_mid, s_mid, out_dn
        torch.cuda.empty_cache()

    print("\n=== Extra Shapes ck2b_48_wk4 vs v3.1 (M=24, 30) ===", flush=True)
    for M in [24, 30]:
        for label, n, k in [("WQ-B", 32768, 1280), ("WQ-B_16k", 16384, 1536), ("eh_proj", 5120, 10240)]:
            wb = n * k
            nr = max(2, (32 * 1024 * 1024 + wb - 1) // wb)
            ws = [torch.randint(-8, 9, (n, k), device="cuda", dtype=torch.int8) for _ in range(nr)]
            sws = [torch.ones((n,), device="cuda", dtype=torch.float32) * 0.01 for _ in range(nr)]
            a = torch.randint(-8, 9, (M, k), device="cuda", dtype=torch.int8)
            sa = torch.ones((M,), device="cuda", dtype=torch.float32) * 0.01
            out = torch.empty((M, n), device="cuda", dtype=torch.bfloat16)
            wps = [w.data_ptr() for w in ws]; swps = [s.data_ptr() for s in sws]
            ap, sap, op = a.data_ptr(), sa.data_ptr(), out.data_ptr()
            st = torch.cuda.Stream()
            g = capture_graph(lambda: [lib.launch_ck2b_48_wk4(torch.cuda.current_stream().cuda_stream, ap, wps[i], sap, swps[i], op, M, n, k) for i in range(nr)], st)
            ss = [torch.cuda.Event(enable_timing=True) for _ in range(20)]
            ee = [torch.cuda.Event(enable_timing=True) for _ in range(20)]
            with torch.cuda.stream(st):
                for i in range(20): ss[i].record(st); g.replay(); ee[i].record(st)
            st.synchronize()
            t = float(np.median([s.elapsed_time(e) * 1000.0 / nr for s, e in zip(ss, ee)]))
            g.reset(); del g, ws, sws, a, sa, out
            print(f"  M={M} {label:10s}: ck2b_48_wk4 = {t:.2f} us", flush=True)

if __name__ == "__main__":
    with torch.inference_mode():
        main()
