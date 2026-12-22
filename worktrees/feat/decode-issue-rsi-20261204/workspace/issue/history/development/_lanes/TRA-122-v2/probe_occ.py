#!/usr/bin/env python3
"""Check exact occupancy of TRA-122 kernels and time quant_only alone on HCU[2]."""
import os, sys, statistics
LANE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(LANE, "deepgemm"))
import torch, deepgemm
from torch.utils.cpp_extension import load_inline

dev = torch.device("cuda:0")

def bench_graph(fn, warmup=5, iters=30, rounds=5):
    for _ in range(3): fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    for _ in range(warmup): g.replay()
    torch.cuda.synchronize()
    vals = []
    for _ in range(rounds):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(iters): g.replay()
        e.record()
        torch.cuda.synchronize()
        vals.append(s.elapsed_time(e) * 1000.0 / iters)
    return statistics.median(vals)

# 1. Measure occupancy vs VGPR / SGPR / LDS on gfx938
src = r"""
#include <torch/extension.h>
#include <hip/hip_runtime.h>
template<int T, int MIN_WG> __global__ void __launch_bounds__(T, MIN_WG) kd(int* o) {
    volatile int x = threadIdx.x;
    if (x < 0) o[0] = x;
}
// Force specific VGPR count via inline asm clobber? Or probe via hipModuleOccupancyMaxActiveBlocksPerMultiprocessor!
int occ_for(int threads, int min_wg, int lds) {
    int blk = 0;
    if (threads == 256 && min_wg == 3) (void)hipOccupancyMaxActiveBlocksPerMultiprocessor(&blk, kd<256, 3>, 256, lds);
    if (threads == 256 && min_wg == 4) (void)hipOccupancyMaxActiveBlocksPerMultiprocessor(&blk, kd<256, 4>, 256, lds);
    if (threads == 512 && min_wg == 3) (void)hipOccupancyMaxActiveBlocksPerMultiprocessor(&blk, kd<512, 3>, 512, lds);
    if (threads == 512 && min_wg == 2) (void)hipOccupancyMaxActiveBlocksPerMultiprocessor(&blk, kd<512, 2>, 512, lds);
    return blk;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("occ_for", &occ_for); }
"""
m_occ = load_inline("occ_probe_v3", cpp_sources="", cuda_sources=src, verbose=False)
print("Dummy occupancy (T=256,LDS=10768):", m_occ.occ_for(256, 3, 10768))

# 2. Load actual fatbin and use hipModuleLoadData + hipModuleOccupancyMaxActiveBlocksPerMultiprocessor!
import subprocess, tempfile
so_path = deepgemm.op.__file__
with tempfile.TemporaryDirectory() as d:
    fb, co = d + "/fb", d + "/co"
    subprocess.check_call(["/opt/dtk/aillvm/bin/llvm-objcopy", f"--dump-section=.hip_fatbin={fb}", so_path])
    tgts = subprocess.check_output(["/opt/dtk/aillvm/bin/clang-offload-bundler", "-type=o", f"-input={fb}", "-list"], text=True).splitlines()
    tgt = [t for t in tgts if "gfx938" in t][0]
    subprocess.check_call(["/opt/dtk/aillvm/bin/clang-offload-bundler", "-type=o", f"-input={fb}", f"-targets={tgt}", f"-output={co}", "-unbundle"])
    notes = subprocess.check_output(["/opt/dtk/aillvm/bin/llvm-readelf", "--notes", co], text=True)
    kern_names = []
    for blk in notes.split("- .args:")[1:]:
        for l in blk.splitlines():
            if ".name:" in l and ("adapt32" in l or "quant_only" in l):
                kern_names.append(l.split(":", 1)[1].strip())
    co_bytes = open(co, "rb").read()

src2 = r"""
#include <torch/extension.h>
#include <hip/hip_runtime.h>
std::vector<int> mod_occ(py::bytes data, std::vector<std::string> names) {
    std::string buf = data;
    hipModule_t mod;
    (void)hipModuleLoadData(&mod, buf.data());
    std::vector<int> out;
    for (auto& n : names) {
        hipFunction_t fn;
        hipError_t e = hipModuleGetFunction(&fn, mod, n.c_str());
        if (e != hipSuccess) { out.push_back(-1); continue; }
        int blk = 0;
        int thr = (n.find("quant_only") != std::string::npos || n.find("Li4") != std::string::npos) ? 256 : 512;
        (void)hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(&blk, fn, thr, 0);
        out.push_back(blk);
    }
    (void)hipModuleUnload(mod);
    return out;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("mod_occ", &mod_occ); }
"""
m_mod = load_inline("mod_occ_probe", cpp_sources="", cuda_sources=src2, verbose=False)
occs = m_mod.mod_occ(co_bytes, kern_names)
for n, o in zip(kern_names, occs):
    dem = subprocess.check_output(["c++filt", n], text=True).strip()
    print(f"  Actual CU occupancy = {o} blocks/CU | {dem}")

# 3. Also compare W13_fused vs W13_pure on m24_144routes & skewed_4hot
E, M_pad, K13, N13, K2, N2 = 48, 2048, 5120, 4608, 2304, 5120
torch.manual_seed(42)
a1 = torch.randint(-127, 127, (E, M_pad, K13), dtype=torch.int8, device=dev)
a1_s = torch.rand((E, M_pad, 1), dtype=torch.float32, device=dev) * 0.05 + 0.01
w13 = deepgemm.view_w4a8_moe_hipc_weight_n32_layout(deepgemm.pack_w4a8_moe_hipc_weight(torch.randint(-128, 127, (E, N13, K13 // 2), dtype=torch.int8, device=dev)))
w13_s = torch.rand((E, N13, 1), dtype=torch.float32, device=dev) * 0.01 + 0.001
gu = torch.empty((E, M_pad, N13), dtype=torch.bfloat16, device=dev)
ws = torch.empty((E, M_pad, K2), dtype=torch.bfloat16, device=dev)
mi = torch.empty((E, M_pad, K2), dtype=torch.int8, device=dev)
ms = torch.empty((E, M_pad, 1), dtype=torch.float32, device=dev)
ra = torch.zeros((E * M_pad,), dtype=torch.int32, device=dev)
gen = torch.Generator(device="cpu").manual_seed(1234)
c_u = torch.bincount(torch.randint(0, E, (180,), generator=gen), minlength=E).to(torch.int32).to(dev)
c_sk4 = c_u.clone()
for idx, val in zip([0, 7, 19, 33], [18, 20, 17, 22]): c_sk4[idx] = val
c_m24 = torch.bincount(torch.randint(0, E, (144,), generator=gen), minlength=E).to(torch.int32).to(dev)

for dn, c in [("m24_144routes", c_m24), ("uniform_3p75", c_u), ("skewed_4hot", c_sk4)]:
    t_f1 = bench_graph(lambda: deepgemm.m_grouped_w4a8_gemm_nt_masked_silu_clamp_quant_hipc((a1, a1_s), (w13, w13_s), mi, ms, ws, ra, c, 16, clamp_limit=10.0, mode=1))
    t_p1326 = bench_graph(lambda: deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((a1, a1_s), (w13, w13_s), gu, c, 16, config={"MODE": 1326}))
    t_p1325 = bench_graph(lambda: deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((a1, a1_s), (w13, w13_s), gu, c, 16, config={"MODE": 1325}))
    print(f"W13 {dn:14s}: Fused_4W={t_f1:6.2f}us | Pure_1326={t_p1326:6.2f}us | Pure_1325={t_p1325:6.2f}us")
