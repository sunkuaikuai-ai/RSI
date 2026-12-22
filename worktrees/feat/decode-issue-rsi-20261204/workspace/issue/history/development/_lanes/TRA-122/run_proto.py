import os, sys, subprocess, torch, deepgemm

LANE = "/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/_lanes/TRA-122"
sys.path.insert(0, f"{LANE}/vllm-hcu/adapter_extension/src")
from hcu_vllm_das.moe.clamped_int8_triton import clamped_int8_2304

# Compile proto_tra122.cu into a standalone .so via aicc directly (~5s)
so_path = f"{LANE}/proto_tra122.so"
torch_dir = os.path.dirname(torch.__file__)
py_inc = subprocess.check_output(["python3-config", "--includes"], text=True).strip().split()
cmd = [
    "/opt/dtk/bin/aicc", "-O3", "-fPIC", "-shared", "-std=c++17", "-w",
    "--offload-arch=gfx938", "-mcode-object-version=5", "-fno-gpu-rdc",
    "-D__HIP_PLATFORM_HCC__=1", "-DUSE_ROCM=1", "-DCUDA_HAS_FP16=1",
    "-DHIP_ENABLE_WARP_SYNC_BUILTINS", "-DTORCH_API_INCLUDE_EXTENSION_H",
    "-DTORCH_EXTENSION_NAME=proto_tra122", "-D_GLIBCXX_USE_CXX11_ABI=1",
    "-mllvm", "-support-768-vgprs=true",
    f"-I{torch_dir}/include", f"-I{torch_dir}/include/torch/csrc/api/include",
    f"-I{torch_dir}/include/THH", "-I/opt/dtk/include",
    *py_inc,
    "-x", "hip", f"{LANE}/proto_tra122.cu",
    f"-L{torch_dir}/lib", "-L/opt/dtk/lib", "-L/opt/dtk/hip/lib",
    "-lc10", "-ltorch", "-ltorch_cpu", "-ltorch_python", "-lamdhip64", "-lc10_hip", "-ltorch_hip",
    "-o", so_path,
]
print("Compiling proto_tra122.so ...")
subprocess.check_call(cmd)
print("Compiled OK!")

import importlib.util
spec = importlib.util.spec_from_file_location("proto_tra122", so_path)
proto = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proto)

# Inspect VGPRs of proto_tra122.so
subprocess.run(["python3", f"{LANE}/inspect_obj.py", so_path], check=False)

torch.manual_seed(42)
device = torch.device("cuda:0")
E, M_pad, K13, N13, K2, N2 = 48, 2048, 5120, 4608, 2304, 5120

a1 = torch.randint(-127, 127, (E, M_pad, K13), dtype=torch.int8, device=device)
a1_scale = torch.rand((E, M_pad, 1), dtype=torch.float32, device=device) * 0.05 + 0.01

w13_raw = torch.randint(-128, 127, (E, N13, K13 // 2), dtype=torch.int8, device=device)
w13 = deepgemm.pack_w4a8_moe_hipc_weight(w13_raw)
w13_n32 = deepgemm.view_w4a8_moe_hipc_weight_n32_layout(w13)
w13_scale = torch.rand((E, N13, 1), dtype=torch.float32, device=device) * 0.01 + 0.001

w2_raw = torch.randint(-128, 127, (E, N2, K2 // 2), dtype=torch.int8, device=device)
w2 = deepgemm.pack_w4a8_moe_hipc_weight(w2_raw)
w2_n32 = deepgemm.view_w4a8_moe_hipc_weight_n32_layout(w2)
w2_scale = torch.rand((E, N2, 1), dtype=torch.float32, device=device) * 0.01 + 0.001

gateup_ref = torch.empty((E, M_pad, N13), dtype=torch.bfloat16, device=device)
gateup_tst = torch.empty_like(gateup_ref)
ws_act     = torch.empty((E, M_pad, K2), dtype=torch.bfloat16, device=device)
mid_i8_ref = torch.empty((E, M_pad, K2), dtype=torch.int8, device=device)
mid_i8_tst = torch.empty_like(mid_i8_ref)
mid_s_tst  = torch.empty((E, M_pad, 1), dtype=torch.float32, device=device)
out_ref    = torch.empty((E, M_pad, N2), dtype=torch.bfloat16, device=device)
out_tst    = torch.empty_like(out_ref)

row_amax = torch.zeros((E * M_pad,), dtype=torch.int32, device=device)
tile_done = torch.zeros((E * (M_pad // 16),), dtype=torch.int32, device=device)
atomic_state = torch.zeros((2,), dtype=torch.int32, device=device)

# Distributions
gen = torch.Generator(device="cpu").manual_seed(1234)
idx_u = torch.randint(0, E, (180,), generator=gen)
c_u = torch.bincount(idx_u, minlength=E).to(torch.int32).to(device)
c_sk = c_u.clone()
c_sk[0] = 18; c_sk[7] = 20; c_sk[19] = 17; c_sk[33] = 22
dists = {
    "all4": torch.full((E,), 4, dtype=torch.int32, device=device),
    "uniform_3p75": c_u,
    "skewed_4hot": c_sk,
    "all16": torch.full((E,), 16, dtype=torch.int32, device=device),
}

# 1. STRICT L1 PARITY CHECK FIRST!
print("\n=== L1 NUMERICAL PARITY CHECK ===")
cfg_stock = {"MODE": 1162, "PERSISTENT_MULTIPLIER": 8}
for dname, counts in dists.items():
    deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((a1, a1_scale), (w13_n32, w13_scale), gateup_ref, counts, 16, config=cfg_stock)
    mq_ref, ms_ref = clamped_int8_2304(gateup_ref, counts, masked=True, expected_m=16, output=mid_i8_ref)
    deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((mq_ref, ms_ref), (w2_n32, w2_scale), out_ref, counts, 16, config=cfg_stock)
    torch.cuda.synchronize()

    row_idx = torch.arange(M_pad, device=device)[None, :]
    live = row_idx < counts[:, None]

    # Check directA pure W13 (variant 1: BM16 N_LOOP=1, variant 3: BM16 N_LOOP=2, variant 6: BM32 N_LOOP=2)
    for v, vname in [(1, "BM16_NL1"), (3, "BM16_NL2"), (5, "BM32_NL1"), (6, "BM32_NL2")]:
        gateup_tst.zero_()
        proto.run_directA_gemm(a1, w13, gateup_tst, a1_scale, w13_scale, counts, atomic_state, v, 256)
        torch.cuda.synchronize()
        diff = (gateup_ref[live].float() - gateup_tst[live].float()).abs().max().item()
        exact = torch.equal(gateup_ref[live].view(torch.uint16), gateup_tst[live].view(torch.uint16))
        st = atomic_state.tolist()
        print(f"  W13 {dname:12s} {vname:10s}: max_abs_err={diff:.6g} bit_exact={exact} state={st}")

    # Check fused W13 + SiLU-Clamp + Quant (variant 0: BM16, variant 3: BM32)
    for v, vname in [(0, "FUSED_BM16"), (3, "FUSED_BM32")]:
        mid_i8_tst.fill_(111)
        mid_s_tst.fill_(-1.0)
        proto.run_fused_w13(a1, w13, ws_act, mid_i8_tst, mid_s_tst, a1_scale, w13_scale, counts, row_amax, tile_done, atomic_state, 10.0, v, 256)
        torch.cuda.synchronize()
        q_exact = torch.equal(mq_ref[live], mid_i8_tst[live])
        q_diff = (mq_ref[live].int() - mid_i8_tst[live].int()).abs().max().item()
        s_diff = (ms_ref[live] - mid_s_tst[live]).abs().max().item()
        s_exact = torch.equal(ms_ref[live].view(torch.int32), mid_s_tst[live].view(torch.int32))
        ra_nz = int((row_amax != 0).sum())
        td_nz = int((tile_done != 0).sum())
        st = atomic_state.tolist()
        print(f"  FUSED {dname:12s} {vname:10s}: q_diff={q_diff} q_exact={q_exact} s_diff={s_diff:.3e} s_exact={s_exact} reset=({ra_nz},{td_nz},{st})")

    # Check W2 directA
    for v, vname in [(1, "BM16_NL1"), (3, "BM16_NL2"), (6, "BM32_NL2")]:
        out_tst.zero_()
        proto.run_directA_gemm(mq_ref, w2, out_tst, ms_ref, w2_scale, counts, atomic_state, v, 256)
        torch.cuda.synchronize()
        diff = (out_ref[live].float() - out_tst[live].float()).abs().max().item()
        exact = torch.equal(out_ref[live].view(torch.uint16), out_tst[live].view(torch.uint16))
        print(f"  W2  {dname:12s} {vname:10s}: max_abs_err={diff:.6g} bit_exact={exact}")

# 2. COLD-L2 HIP GRAPH BENCHMARK!
def bench_graph(fn, warmup=5, iters=30):
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        g.replay()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000.0 / iters

print("\n=== BENCHMARK: W13 PURE vs FUSED (us, HIP Graph Cold-L2) ===")
for dname in ["all4", "uniform_3p75", "skewed_4hot", "all16"]:
    c = dists[dname]
    st_w13 = bench_graph(lambda: deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((a1, a1_scale), (w13_n32, w13_scale), gateup_ref, c, 16, config=cfg_stock))
    st_cq  = bench_graph(lambda: clamped_int8_2304(gateup_ref, c, masked=True, expected_m=16, output=mid_i8_ref))
    print(f"\n[{dname}] Stock W13={st_w13:.2f}us + CQ={st_cq:.2f}us = {st_w13+st_cq:.2f}us")
    for v, vname in [(0, "BM16_NL1_SLC_st"), (1, "BM16_NL1_SLC_at"), (2, "BM16_NL1_nSL_at"), (3, "BM16_NL2_SLC_at"), (4, "BM16_NL2_nSL_at"), (5, "BM32_NL1_SLC_at"), (6, "BM32_NL2_SLC_at")]:
        row_res = []
        for gblks in [192, 256, 320, 384, 512]:
            us = bench_graph(lambda vv=v, gb=gblks: proto.run_directA_gemm(a1, w13, gateup_tst, a1_scale, w13_scale, c, atomic_state, vv, gb), warmup=3, iters=20)
            row_res.append(f"g{gblks}={us:6.2f}")
        print(f"  Pure  {vname:16s}: " + " ".join(row_res))
    for v, vname in [(0, "FUSED_BM16_SLC_at"), (1, "FUSED_BM16_nSL_at"), (2, "FUSED_BM16_SLC_st"), (3, "FUSED_BM32_SLC_at")]:
        row_res = []
        for gblks in [192, 256, 320, 384, 512]:
            us = bench_graph(lambda vv=v, gb=gblks: proto.run_fused_w13(a1, w13, ws_act, mid_i8_tst, mid_s_tst, a1_scale, w13_scale, c, row_amax, tile_done, atomic_state, 10.0, vv, gb), warmup=3, iters=20)
            row_res.append(f"g{gblks}={us:6.2f}")
        print(f"  Fused {vname:16s}: " + " ".join(row_res))

print("\n=== BENCHMARK: W2 (us, HIP Graph Cold-L2) ===")
for dname in ["all4", "uniform_3p75", "skewed_4hot", "all16"]:
    c = dists[dname]
    st_w2 = bench_graph(lambda: deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((mid_i8_ref, mid_s_tst), (w2_n32, w2_scale), out_ref, c, 16, config=cfg_stock))
    print(f"\n[{dname}] Stock W2={st_w2:.2f}us")
    for v, vname in [(0, "BM16_NL1_SLC_st"), (1, "BM16_NL1_SLC_at"), (2, "BM16_NL1_nSL_at"), (3, "BM16_NL2_SLC_at"), (4, "BM16_NL2_nSL_at"), (5, "BM32_NL1_SLC_at"), (6, "BM32_NL2_SLC_at")]:
        row_res = []
        for gblks in [192, 256, 320, 384, 512]:
            us = bench_graph(lambda vv=v, gb=gblks: proto.run_directA_gemm(mid_i8_ref, w2, out_tst, mid_s_tst, w2_scale, c, atomic_state, vv, gb), warmup=3, iters=20)
            row_res.append(f"g{gblks}={us:6.2f}")
        print(f"  W2    {vname:16s}: " + " ".join(row_res))
