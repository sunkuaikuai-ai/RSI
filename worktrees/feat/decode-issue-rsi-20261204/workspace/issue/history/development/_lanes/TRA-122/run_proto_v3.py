import os, sys, subprocess, importlib.util, torch, deepgemm

LANE = "/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/_lanes/TRA-122"
sys.path.insert(0, f"{LANE}/vllm-hcu/adapter_extension/src")
from hcu_vllm_das.moe.clamped_int8_triton import clamped_int8_2304

so_path = f"{LANE}/proto_v3.so"
torch_dir = os.path.dirname(torch.__file__)
py_inc = subprocess.check_output(["python3-config", "--includes"], text=True).strip().split()
cmd = [
    "/opt/dtk/bin/aicc", "-O3", "-fPIC", "-shared", "-std=c++17", "-w",
    "--offload-arch=gfx938", "-mcode-object-version=5", "-fno-gpu-rdc",
    "-D__HIP_PLATFORM_HCC__=1", "-DUSE_ROCM=1", "-DCUDA_HAS_FP16=1",
    "-DHIP_ENABLE_WARP_SYNC_BUILTINS", "-DTORCH_API_INCLUDE_EXTENSION_H",
    "-DTORCH_EXTENSION_NAME=proto_v3", "-D_GLIBCXX_USE_CXX11_ABI=1",
    "-mllvm", "-support-768-vgprs=true",
    f"-I{torch_dir}/include", f"-I{torch_dir}/include/torch/csrc/api/include",
    f"-I{torch_dir}/include/THH", "-I/opt/dtk/include", *py_inc,
    "-x", "hip", f"{LANE}/proto_v3.cu",
    f"-L{torch_dir}/lib", "-L/opt/dtk/lib", "-L/opt/dtk/hip/lib",
    "-lc10", "-ltorch", "-ltorch_cpu", "-ltorch_python", "-lamdhip64", "-lc10_hip", "-ltorch_hip",
    "-o", so_path,
]
print("Compiling proto_v3.so ...")
subprocess.check_call(cmd)
print("Compiled OK!")
subprocess.run(["python3", f"{LANE}/inspect_any.py", so_path], check=False)

spec = importlib.util.spec_from_file_location("proto_v3", so_path)
p3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p3)

torch.manual_seed(42)
device = torch.device("cuda:0")
E, M_pad, K13, N13, K2, N2 = 48, 2048, 5120, 4608, 2304, 5120

a1 = torch.randint(-127, 127, (E, M_pad, K13), dtype=torch.int8, device=device)
a1_scale = torch.rand((E, M_pad, 1), dtype=torch.float32, device=device) * 0.05 + 0.01
w13 = deepgemm.pack_w4a8_moe_hipc_weight(torch.randint(-128, 127, (E, N13, K13 // 2), dtype=torch.int8, device=device))
w13_n32 = deepgemm.view_w4a8_moe_hipc_weight_n32_layout(w13)
w13_scale = torch.rand((E, N13, 1), dtype=torch.float32, device=device) * 0.01 + 0.001

w2 = deepgemm.pack_w4a8_moe_hipc_weight(torch.randint(-128, 127, (E, N2, K2 // 2), dtype=torch.int8, device=device))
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
row_amax   = torch.zeros((E * M_pad,), dtype=torch.int32, device=device)
tile_done  = torch.zeros((E * (M_pad // 16),), dtype=torch.int32, device=device)

gen = torch.Generator(device="cpu").manual_seed(1234)
c_u = torch.bincount(torch.randint(0, E, (180,), generator=gen), minlength=E).to(torch.int32).to(device)
c_sk = c_u.clone(); c_sk[0] = 18; c_sk[7] = 20; c_sk[19] = 17; c_sk[33] = 22
dists = {
    "all4": torch.full((E,), 4, dtype=torch.int32, device=device),
    "uniform_3p75": c_u,
    "skewed_4hot": c_sk,
    "all16": torch.full((E,), 16, dtype=torch.int32, device=device),
}
cfg_stock = {"MODE": 1162, "PERSISTENT_MULTIPLIER": 8}

print("\n=== L1 BIT-EXACT PARITY CHECK ===")
for dname in ["skewed_4hot", "all16"]:
    c = dists[dname]
    deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((a1, a1_scale), (w13_n32, w13_scale), gateup_ref, c, 16, config=cfg_stock)
    mq_ref, ms_ref = clamped_int8_2304(gateup_ref, c, masked=True, expected_m=16, output=mid_i8_ref)
    deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((mq_ref, ms_ref), (w2_n32, w2_scale), out_ref, c, 16, config=cfg_stock)
    torch.cuda.synchronize()
    live = torch.arange(M_pad, device=device)[None, :] < c[:, None]
    for cid, name in [(0,"P_4W_NL1"), (1,"P_8W_NL1"), (3,"P_4W_NL2"), (4,"P_8W_NL2"), (5,"P_32_8W_NL1"), (7,"P_32_8W_NL2")]:
        gateup_tst.zero_()
        p3.run_v3(a1, w13, gateup_tst, mid_i8_tst, mid_s_tst, a1_scale, w13_scale, c, row_amax, tile_done, 10.0, cid, 256)
        torch.cuda.synchronize()
        ok = torch.equal(gateup_ref[live].view(torch.uint16), gateup_tst[live].view(torch.uint16))
        if not ok:
            diff = (gateup_ref[live].float() - gateup_tst[live].float()).abs().max().item()
            print(f"  FAIL W13 {dname} {name}: diff={diff}")
    for cid, name in [(10,"F_4W_NL2"), (12,"F_8W_NL2"), (14,"F_32_4W_NL2"), (15,"F_32_8W_NL2")]:
        mid_i8_tst.fill_(77); mid_s_tst.fill_(-1.0)
        p3.run_v3(a1, w13, ws_act, mid_i8_tst, mid_s_tst, a1_scale, w13_scale, c, row_amax, tile_done, 10.0, cid, 256)
        torch.cuda.synchronize()
        qe = torch.equal(mq_ref[live], mid_i8_tst[live])
        se = torch.equal(ms_ref[live].view(torch.int32), mid_s_tst[live].view(torch.int32))
        rst = (int((row_amax!=0).sum()), int((tile_done!=0).sum()))
        if not (qe and se and rst == (0,0)):
            print(f"  FAIL FUS {dname} {name}: qe={qe} se={se} rst={rst}")
    for cid, name in [(0,"W2_4W_NL1"), (1,"W2_8W_NL1"), (3,"W2_4W_NL2"), (4,"W2_8W_NL2"), (5,"W2_32_8W_NL1")]:
        out_tst.zero_()
        p3.run_v3(mq_ref, w2, out_tst, mid_i8_tst, mid_s_tst, ms_ref, w2_scale, c, row_amax, tile_done, 10.0, cid, 256)
        torch.cuda.synchronize()
        ok = torch.equal(out_ref[live].view(torch.uint16), out_tst[live].view(torch.uint16))
        if not ok:
            diff = (out_ref[live].float() - out_tst[live].float()).abs().max().item()
            print(f"  FAIL W2 {dname} {name}: diff={diff}")
print("Parity checks finished!")

def bench_graph(fn, warmup=5, iters=30):
    fn(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize()
    for _ in range(warmup): g.replay()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(iters): g.replay()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000.0 / iters

print("\n=== BENCHMARK W13 (PURE + FUSED) ===")
for dname in ["all4", "uniform_3p75", "skewed_4hot", "all16"]:
    c = dists[dname]
    st_w13 = bench_graph(lambda: deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((a1, a1_scale), (w13_n32, w13_scale), gateup_ref, c, 16, config=cfg_stock))
    st_cq  = bench_graph(lambda: clamped_int8_2304(gateup_ref, c, masked=True, expected_m=16, output=mid_i8_ref))
    print(f"\n[{dname}] Stock W13={st_w13:.2f}us + CQ={st_cq:.2f}us = {st_w13+st_cq:.2f}us")
    for cid, name, grids in [
        (1,  "P_8W_NL1_SLC",    [128, 192, 256, 384, 864]),
        (3,  "P_4W_NL2_SLC",    [192, 256, 384, 512, 864]),
        (4,  "P_8W_NL2_SLC",    [128, 192, 256, 432]),
        (10, "F_4W_NL2_SLC",    [192, 256, 384, 512, 864]),
        (11, "F_4W_NL2_nSL",    [192, 256, 384, 512, 864]),
        (12, "F_8W_NL2_SLC",    [128, 192, 256, 432]),
        (13, "F_8W_NL2_nSL",    [128, 192, 256, 432]),
        (14, "F_32_4W_NL2_SLC", [192, 256, 384, 512, 864]),
        (15, "F_32_8W_NL2_SLC", [128, 192, 256, 432]),
    ]:
        out_t = gateup_tst if cid < 10 else ws_act
        res = [f"g{gb}={bench_graph(lambda cc=cid, g=gb, ot=out_t: p3.run_v3(a1, w13, ot, mid_i8_tst, mid_s_tst, a1_scale, w13_scale, c, row_amax, tile_done, 10.0, cc, g), 3, 25):6.2f}" for gb in grids]
        print(f"  {name:16s}: " + " ".join(res))

print("\n=== BENCHMARK W2 ===")
for dname in ["all4", "uniform_3p75", "skewed_4hot", "all16"]:
    c = dists[dname]
    st_w2 = bench_graph(lambda: deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((mid_i8_ref, mid_s_tst), (w2_n32, w2_scale), out_ref, c, 16, config=cfg_stock))
    print(f"\n[{dname}] Stock W2={st_w2:.2f}us")
    for cid, name, grids in [
        (0, "W2_4W_NL1_SLC",    [192, 256, 384, 512]),
        (1, "W2_8W_NL1_SLC",    [128, 192, 256, 384, 960]),
        (2, "W2_8W_NL1_nSL",    [128, 192, 256, 384, 960]),
        (3, "W2_4W_NL2_SLC",    [192, 256, 384, 512, 960]),
        (4, "W2_8W_NL2_SLC",    [128, 192, 256, 480]),
        (5, "W2_32_8W_NL1_SLC", [128, 192, 256, 384, 960]),
        (6, "W2_32_4W_NL2_SLC", [192, 256, 384, 512, 960]),
        (7, "W2_32_8W_NL2_SLC", [128, 192, 256, 480]),
    ]:
        res = [f"g{gb}={bench_graph(lambda cc=cid, g=gb: p3.run_v3(mid_i8_ref, w2, out_tst, mid_i8_tst, mid_s_tst, mid_s_tst, w2_scale, c, row_amax, tile_done, 10.0, cc, g), 3, 25):6.2f}" for gb in grids]
        print(f"  {name:16s}: " + " ".join(res))
