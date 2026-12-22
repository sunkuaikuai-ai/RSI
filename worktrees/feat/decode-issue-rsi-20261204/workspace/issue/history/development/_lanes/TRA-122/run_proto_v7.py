import os, sys, subprocess, importlib.util, torch, deepgemm

LANE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{LANE}/vllm-hcu/adapter_extension/src")
from hcu_vllm_das.moe.clamped_int8_triton import clamped_int8_2304

so_path = f"{LANE}/proto_v7.so"
torch_dir = os.path.dirname(torch.__file__)
py_inc = subprocess.check_output(["python3-config", "--includes"], text=True).strip().split()
cmd = [
    "/opt/dtk/bin/aicc", "-O3", "-fPIC", "-shared", "-std=c++17", "-w",
    "--offload-arch=gfx938", "-mcode-object-version=5", "-fno-gpu-rdc",
    "-D__HIP_PLATFORM_HCC__=1", "-DUSE_ROCM=1", "-DCUDA_HAS_FP16=1",
    "-DHIP_ENABLE_WARP_SYNC_BUILTINS", "-DTORCH_API_INCLUDE_EXTENSION_H",
    "-DTORCH_EXTENSION_NAME=proto_v7", "-D_GLIBCXX_USE_CXX11_ABI=1",
    "-mllvm", "-support-768-vgprs=true",
    f"-I{torch_dir}/include", f"-I{torch_dir}/include/torch/csrc/api/include",
    f"-I{torch_dir}/include/THH", "-I/opt/dtk/include", *py_inc,
    "-x", "hip", f"{LANE}/proto_v7.cu",
    f"-L{torch_dir}/lib", "-L/opt/dtk/lib", "-L/opt/dtk/hip/lib",
    "-lc10", "-ltorch", "-ltorch_cpu", "-ltorch_python", "-lamdhip64", "-lc10_hip", "-ltorch_hip",
    "-o", so_path,
]
print("Compiling proto_v7.so ...")
subprocess.check_call(cmd)
subprocess.run(["python3", f"{LANE}/inspect_any.py", so_path], check=False)

spec = importlib.util.spec_from_file_location("proto_v7", so_path)
p7 = importlib.util.module_from_spec(spec); spec.loader.exec_module(p7)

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
c_edge = torch.zeros((E,), dtype=torch.int32, device=device)
c_edge[0] = 0; c_edge[1] = 1; c_edge[2] = 16; c_edge[3] = 17; c_edge[4] = 32; c_edge[5] = 33; c_edge[6] = 65
dists = {
    "all4": torch.full((E,), 4, dtype=torch.int32, device=device),
    "uniform_3p75": c_u,
    "skewed_4hot": c_sk,
    "all16": torch.full((E,), 16, dtype=torch.int32, device=device),
    "all24": torch.full((E,), 24, dtype=torch.int32, device=device),
}
cfg_stock = {"MODE": 1162, "PERSISTENT_MULTIPLIER": 8}

print("\n=== L1 BIT-EXACT PARITY CHECK (incl edge 0,1,16,17,32,33,65) ===")
all_ok = True
for dname, c in [("skewed_4hot", c_sk), ("edge", c_edge), ("all24", dists["all24"])]:
    deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((a1, a1_scale), (w13_n32, w13_scale), gateup_ref, c, 16, config=cfg_stock)
    mq_ref, ms_ref = clamped_int8_2304(gateup_ref, c, masked=True, expected_m=16, output=mid_i8_ref)
    deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((mq_ref, ms_ref), (w2_n32, w2_scale), out_ref, c, 16, config=cfg_stock)
    torch.cuda.synchronize()
    live = torch.arange(M_pad, device=device)[None, :] < c[:, None]
    for cid in [0, 1, 2, 3, 4]:
        gateup_tst.zero_()
        p7.run_v7(a1, w13, gateup_tst, mid_i8_tst, mid_s_tst, a1_scale, w13_scale, c, row_amax, tile_done, 10.0, cid, 256)
        torch.cuda.synchronize()
        if not torch.equal(gateup_ref[live].view(torch.uint16), gateup_tst[live].view(torch.uint16)):
            all_ok = False; print(f"  FAIL W13 cid={cid} {dname}")
        out_tst.zero_()
        p7.run_v7(mq_ref, w2, out_tst, mid_i8_tst, mid_s_tst, ms_ref, w2_scale, c, row_amax, tile_done, 10.0, cid, 256)
        torch.cuda.synchronize()
        if not torch.equal(out_ref[live].view(torch.uint16), out_tst[live].view(torch.uint16)):
            all_ok = False; print(f"  FAIL W2 cid={cid} {dname}")
    for cid in [10, 11, 12, 13]:
        mid_i8_tst.fill_(77); mid_s_tst.fill_(-1.0)
        p7.run_v7(a1, w13, ws_act, mid_i8_tst, mid_s_tst, a1_scale, w13_scale, c, row_amax, tile_done, 10.0, cid, 256)
        torch.cuda.synchronize()
        qe = torch.equal(mq_ref[live], mid_i8_tst[live])
        se = torch.equal(ms_ref[live].view(torch.int32), mid_s_tst[live].view(torch.int32))
        rst = (int((row_amax!=0).sum()), int((tile_done!=0).sum()))
        if not (qe and se and rst == (0,0)):
            all_ok = False; print(f"  FAIL F7 cid={cid} {dname}: qe={qe} se={se} rst={rst}")
print(f"Parity ALL BIT-EXACT: {all_ok}")

def bg(fn, warmup=5, iters=30):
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

print("\n=== BENCHMARK V7 (SCAT_SLC + ADAPT32 + WARP_PAIR FUSED + FULL E2E) ===")
for dname in ["all4", "uniform_3p75", "skewed_4hot", "all16", "all24"]:
    c = dists[dname]
    st_w13 = bg(lambda: deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((a1, a1_scale), (w13_n32, w13_scale), gateup_ref, c, 16, config=cfg_stock))
    st_cq  = bg(lambda: clamped_int8_2304(gateup_ref, c, masked=True, expected_m=16, output=mid_i8_ref))
    st_w2  = bg(lambda: deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((mid_i8_ref, mid_s_tst), (w2_n32, w2_scale), out_ref, c, 16, config=cfg_stock))
    def e2e_stock():
        deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((a1, a1_scale), (w13_n32, w13_scale), gateup_ref, c, 16, config=cfg_stock)
        mq, ms = clamped_int8_2304(gateup_ref, c, masked=True, expected_m=16, output=mid_i8_ref)
        deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((mq, ms), (w2_n32, w2_scale), out_ref, c, 16, config=cfg_stock)
    st_e2e = bg(e2e_stock)
    print(f"\n[{dname}] Stock: W13={st_w13:.2f} CQ={st_cq:.2f} W2={st_w2:.2f} | E2E={st_e2e:.2f}us ({st_e2e*0.04:.2f}ms/40L)")

    # W13 variants
    for cid, name, grids in [
        (0,  "P_16_8W2_sSLC",   [128, 256]),
        (1,  "P_16_4W2_sSLC",   [192, 256]),
        (3,  "P_AD32_8W1_sSLC", [128, 192, 256, 384]),
        (10, "F_16_8W2_qL2",    [128, 256]),
        (11, "F_16_8W2_qSLC",   [128, 256]),
        (12, "F_AD32_WP_qL2",   [128, 192, 256, 384]),
        (13, "F_AD32_WP_qSLC",  [128, 192, 256, 384]),
    ]:
        ot = gateup_tst if cid < 10 else ws_act
        res = [f"g{gb}={bg(lambda cc=cid, g=gb, o=ot: p7.run_v7(a1, w13, o, mid_i8_tst, mid_s_tst, a1_scale, w13_scale, c, row_amax, tile_done, 10.0, cc, g), 3, 25):6.2f}" for gb in grids]
        print(f"  W13 {name:16s}: " + " ".join(res))

    # W2 variants
    for cid, name, grids in [
        (0, "W2_16_8W2_sSLC",  [128, 256, 480]),
        (1, "W2_16_4W2_sSLC",  [192, 256, 384]),
        (2, "W2_16_8W1_sSLC",  [128, 256, 384]),
        (3, "W2_AD32_8W1_sSLC",[128, 192, 256, 384]),
    ]:
        res = [f"g{gb}={bg(lambda cc=cid, g=gb: p7.run_v7(mid_i8_ref, w2, out_tst, mid_i8_tst, mid_s_tst, mid_s_tst, w2_scale, c, row_amax, tile_done, 10.0, cc, g), 3, 25):6.2f}" for gb in grids]
        print(f"  W2  {name:16s}: " + " ".join(res))

    # Full E2E combos (ONE HIP Graph!)
    combos = [
        ("E2E P_16_8W2 + CQ_triton + W2_AD32(g256)",  lambda: (p7.run_v7(a1, w13, gateup_tst, mid_i8_tst, mid_s_tst, a1_scale, w13_scale, c, row_amax, tile_done, 10.0, 0, 128), clamped_int8_2304(gateup_tst, c, masked=True, expected_m=16, output=mid_i8_tst), p7.run_v7(mid_i8_tst, w2, out_tst, mid_i8_tst, mid_s_tst, mid_s_tst, w2_scale, c, row_amax, tile_done, 10.0, 3, 256))),
        ("E2E P_AD32   + CQ_triton + W2_AD32(g256)",  lambda: (p7.run_v7(a1, w13, gateup_tst, mid_i8_tst, mid_s_tst, a1_scale, w13_scale, c, row_amax, tile_done, 10.0, 3, 256), clamped_int8_2304(gateup_tst, c, masked=True, expected_m=16, output=mid_i8_tst), p7.run_v7(mid_i8_tst, w2, out_tst, mid_i8_tst, mid_s_tst, mid_s_tst, w2_scale, c, row_amax, tile_done, 10.0, 3, 256))),
        ("E2E F_16_8W2(qSLC)       + W2_AD32(g256)",  lambda: (p7.run_v7(a1, w13, ws_act, mid_i8_tst, mid_s_tst, a1_scale, w13_scale, c, row_amax, tile_done, 10.0, 11, 256), p7.run_v7(mid_i8_tst, w2, out_tst, mid_i8_tst, mid_s_tst, mid_s_tst, w2_scale, c, row_amax, tile_done, 10.0, 3, 256))),
        ("E2E F_AD32_WP(qL2,g256)  + W2_AD32(g256)",  lambda: (p7.run_v7(a1, w13, ws_act, mid_i8_tst, mid_s_tst, a1_scale, w13_scale, c, row_amax, tile_done, 10.0, 12, 256), p7.run_v7(mid_i8_tst, w2, out_tst, mid_i8_tst, mid_s_tst, mid_s_tst, w2_scale, c, row_amax, tile_done, 10.0, 3, 256))),
        ("E2E F_AD32_WP(qSLC,g256) + W2_AD32(g256)",  lambda: (p7.run_v7(a1, w13, ws_act, mid_i8_tst, mid_s_tst, a1_scale, w13_scale, c, row_amax, tile_done, 10.0, 13, 256), p7.run_v7(mid_i8_tst, w2, out_tst, mid_i8_tst, mid_s_tst, mid_s_tst, w2_scale, c, row_amax, tile_done, 10.0, 3, 256))),
        ("E2E F_AD32_WP(qL2,g128)  + W2_16_4W(g256)", lambda: (p7.run_v7(a1, w13, ws_act, mid_i8_tst, mid_s_tst, a1_scale, w13_scale, c, row_amax, tile_done, 10.0, 12, 128), p7.run_v7(mid_i8_tst, w2, out_tst, mid_i8_tst, mid_s_tst, mid_s_tst, w2_scale, c, row_amax, tile_done, 10.0, 1, 256))),
    ]
    for cname, fn in combos:
        t = bg(fn, 3, 25)
        sav = st_e2e - t
        print(f"  >>> {cname:42s}: {t:6.2f}us ({t*0.04:5.2f}ms/40L) | save={sav:+6.2f}us ({sav*0.04:+5.2f}ms/40L)")
