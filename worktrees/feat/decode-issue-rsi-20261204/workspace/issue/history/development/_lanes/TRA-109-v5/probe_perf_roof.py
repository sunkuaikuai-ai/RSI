#!/usr/bin/env python3
"""Micro-breakdown probe for WO-A and Router on nmz30 HCU[7]."""
import ctypes
import subprocess
import tempfile
import torch

LANE = "/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/_lanes/TRA-109-v5"

HIP_PROBE = r"""
#include <hip/hip_runtime.h>
#include <cstdint>

template <typename T, int N>
using vec_t = __attribute__((__vector_size__(N * sizeof(T)))) T;
using i32x2 = vec_t<int32_t, 2>;
using i32x4 = vec_t<int32_t, 4>;
using u32x4 = vec_t<uint32_t, 4>;
using bf16x4 = vec_t<int16_t, 4>;
using f32x4 = vec_t<float, 4>;

#define HCU_MMAC_I8(b, a, c) __builtin_hcu_mmac_i32_16x16x32_i8_lit_clamp_lts((b), (a), (c), false, false, false)
#define HCU_MMAC_BF16(b, a, c) __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts((b), (a), (c), false, false)

__device__ __forceinline__ u32x4 make_rsrc_bound(const void* ptr, uint32_t num_bytes) {
    uint64_t p = reinterpret_cast<uint64_t>(ptr);
    u32x4 r;
    r[0] = __builtin_hcu_readfirstlane(static_cast<uint32_t>(p));
    r[1] = __builtin_hcu_readfirstlane(static_cast<uint32_t>(p >> 32)) & 0xFFFFu;
    r[2] = __builtin_hcu_readfirstlane(num_bytes);
    r[3] = 0x00027000u;
    return r;
}
template <bool SLC>
__device__ __forceinline__ u32x4 bload_x4(u32x4 rsrc, int s_off, int v_off) {
    u32x4 dst;
    if constexpr (SLC) asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0 slc\n" : "=v"(dst) : "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
    else asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0\n" : "=v"(dst) : "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
    return dst;
}
__device__ __forceinline__ uint16_t f32_to_bf16_u16(float x) {
    uint16_t b;
    asm volatile("v_cvt_bf16_f32 %0, %1\n\t" : "=v"(b) : "v"(x));
    return b;
}
__device__ __forceinline__ int rd_nobc_256(int r, int c_orig, int sub8) {
    return r * 256 + (c_orig ^ (r & 7)) * 16 + (sub8 ^ ((((r >> 3) ^ (r & 1)) & 1) * 8));
}
__device__ __forceinline__ u32x4 swap64_if(u32x4 v, int flg) {
    return flg ? u32x4{v[2], v[3], v[0], v[1]} : v;
}
template <int REMAIN>
__device__ __forceinline__ void wait_vmcnt() {
    if constexpr (REMAIN == 0) asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
    else if constexpr (REMAIN == 2) asm volatile("s_waitcnt vmcnt(2)\n\t" ::: "memory");
    else if constexpr (REMAIN == 4) asm volatile("s_waitcnt vmcnt(4)\n\t" ::: "memory");
    else asm volatile("s_waitcnt vmcnt(%0)\n\t" :: "i"(REMAIN) : "memory");
}

// Pure bandwidth ceiling test: read 32 MiB via buffer_load_dwordx4 slc across 128 CTAs
__global__ __launch_bounds__(256)
void bw_read_only(const int8_t* __restrict__ W, float* __restrict__ Out) {
    // 128 CTAs (16 * 8), each reads 64 * 4096 = 256 KB (16 steps of 16 KB)
    int cta = blockIdx.x + blockIdx.y * 16;
    const int8_t* wp = W + cta * 262144;
    u32x4 rsrc = make_rsrc_bound(wp, 262144);
    int voff = (threadIdx.x >> 4) * 4096 + (threadIdx.x & 15) * 16;
    uint32_t acc = 0;
    for (int k = 0; k < 16; ++k) {
        u32x4 v0 = bload_x4<true>(rsrc, k * 256, voff);
        u32x4 v1 = bload_x4<true>(rsrc, k * 256 + 16 * 4096, voff);
        u32x4 v2 = bload_x4<true>(rsrc, k * 256 + 32 * 4096, voff);
        u32x4 v3 = bload_x4<true>(rsrc, k * 256 + 48 * 4096, voff);
        wait_vmcnt<0>();
        acc ^= v0[0] ^ v1[0] ^ v2[0] ^ v3[0];
    }
    if (acc == 0xdeadbeefu) Out[cta] = 1.0f;
}

// WO-A GEMM with Split-K=2 + atomic or separate? Wait: test pure WO-A GEMM with Split-K=2 (256 CTAs) vs 128 CTAs!
// AND test A loaded directly into registers (0 LDS barriers for A!)
template <int M_TILES, int N_TILES, int WARPS_N, bool W_SLC, int MIN_WG>
__global__ __launch_bounds__(WARPS_N * 64, MIN_WG)
void woa_reg_a_kernel(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ W,
    const float* __restrict__ SA,
    const float* __restrict__ SW,
    uint16_t* __restrict__ Out,
    int M, int G, int N_g, int K
) {
    constexpr int BM = M_TILES * 16;
    constexpr int BN = WARPS_N * N_TILES * 16;
    constexpr int BLK_TH = WARPS_N * 64;
    constexpr int W_ROWS_PER_ITER = BLK_TH / 16;
    constexpr int W_LOAD_ITERS = BN / W_ROWS_PER_ITER;

    const int tid = threadIdx.x;
    const int wn = __builtin_hcu_readfirstlane(tid >> 6);
    const int lane = tid & 63, lane_id = lane & 15, kgrp = lane >> 4;
    const int cta_n0 = blockIdx.x * BN;
    const int grp = blockIdx.y;
    const int cta_m0 = blockIdx.z * BM;
    if (cta_m0 >= M || cta_n0 >= N_g) return;
    const int valid_m = min(BM, M - cta_m0);

    const int a_stride = G * K;
    const int8_t* A_mg = A + static_cast<int64_t>(cta_m0) * a_stride + static_cast<int64_t>(grp) * K;
    const int8_t* W_gn = W + (static_cast<int64_t>(grp) * N_g + cta_n0) * K;
    const float* SA_m = SA + cta_m0 * G + grp;
    const float* SW_gn = SW + grp * N_g + cta_n0;
    uint16_t* Out_mg = Out + static_cast<int64_t>(cta_m0) * (G * N_g) + grp * N_g;

    __shared__ int8_t s_w[BN * 256];

    i32x4 acc[M_TILES][N_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) acc[mt][nt] = {0, 0, 0, 0};

    const int r_lane = tid >> 4, c_lane = tid & 15, c_half = c_lane >> 3, c_in_128 = c_lane & 7;
    const u32x4 rsrc_w = make_rsrc_bound(W_gn, static_cast<uint32_t>(BN) * K);
    const u32x4 rsrc_a = make_rsrc_bound(A_mg, static_cast<uint32_t>((valid_m - 1) * a_stride + K));

    const int row_k_step = W_ROWS_PER_ITER * K;
    const int w_voff0 = r_lane * K + c_lane * 16;
    const int lds_off0 = r_lane * 256 + c_half * 128 + (c_in_128 ^ (r_lane & 7)) * 16;
    const int row_lds_step = W_ROWS_PER_ITER * 256;
    const int w_rd_row0 = wn * (N_TILES * 16) + lane_id;
    const int sub8 = (kgrp & 1) * 8;

    // For A direct load: each lane needs row = mt*16 + lane_id, k = k_idx*256 + ks*32 + kgrp*8!
    // Wait: kgrp in 0..3 -> 8 bytes per MFMA! Each u32x4 is 16 bytes (kgrp 0,1 together, or load dwordx2!).
    // Even cleaner: load u32x4 from A at kgrp*8? No: k0=0 (bytes 0..31) and k0=1 (bytes 32..63):
    // kgrp=0 reads 0..7 and 32..39! If we use dwordx2 (64-bit load) from A (L2 hit!), 8 dwordx2 per M_TILE!
    u32x4 wr[W_LOAD_ITERS];
    auto wr_lds_flg = [&](int i) __attribute__((always_inline)) -> int {
        int r = r_lane + i * W_ROWS_PER_ITER;
        return ((r >> 3) ^ (r & 1)) & 1;
    };
    auto wr_lds_off = [&](int i) __attribute__((always_inline)) -> int {
        if constexpr (W_ROWS_PER_ITER % 8 == 0) return lds_off0 + i * row_lds_step;
        int r = r_lane + i * W_ROWS_PER_ITER;
        return r * 256 + c_half * 128 + (c_in_128 ^ (r & 7)) * 16;
    };

    const int total_k256 = K >> 8;
    // Prefetch W[0]
    #pragma unroll
    for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, i * row_k_step, w_voff0);

    for (int k_idx = 0; k_idx < total_k256; ++k_idx) {
        const int s_k = k_idx * 256;
        // Load A directly from L2 into af[M_TILES][8] while waiting for W!
        i32x2 af[M_TILES][8];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int mr = mt * 16 + lane_id;
            const int8_t* a_row = A_mg + static_cast<int64_t>(mr) * a_stride + s_k + kgrp * 8;
            if (mr < valid_m) {
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    af[mt][ks] = *reinterpret_cast<const i32x2*>(a_row + ks * 32);
                }
            } else {
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) af[mt][ks] = {0, 0};
            }
        }
        // Wait for W (note: A loads are non-W or finished; wait_vmcnt<0>() ensures BOTH W and A ready!)
        wait_vmcnt<0>();
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i)
            *reinterpret_cast<u32x4*>(&s_w[wr_lds_off(i)]) = swap64_if(wr[i], wr_lds_flg(i));
        __syncthreads();
        if (k_idx + 1 < total_k256) {
            int next_k = (k_idx + 1) * 256;
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, next_k + i * row_k_step, w_voff0);
        }
        // Compute all 8 ks using s_w (ONLY 2 barriers per iter, ZERO LDS for A!)
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int h_off = h * 128;
            int a_base = h * 4;
            #pragma unroll
            for (int g = 0; g < 2; ++g) {
                i32x2 wf[2][N_TILES];
                #pragma unroll
                for (int k0 = 0; k0 < 2; ++k0) {
                    int c_orig = ((g * 2 + k0) << 1) + (kgrp >> 1);
                    int base = rd_nobc_256(w_rd_row0, c_orig, sub8) + h_off;
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt)
                        wf[k0][nt] = *reinterpret_cast<const i32x2*>(&s_w[base + nt * 4096]);
                }
                #pragma unroll
                for (int k0 = 0; k0 < 2; ++k0)
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt)
                        #pragma unroll
                        for (int nt = 0; nt < N_TILES; ++nt)
                            acc[mt][nt] = HCU_MMAC_I8(wf[k0][nt], af[mt][a_base + g * 2 + k0], acc[mt][nt]);
            }
        }
        __syncthreads();
    }

    uint16_t* s_out = reinterpret_cast<uint16_t*>(s_w);
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        int ln = wn * (N_TILES * 16) + nt * 16 + lane_id;
        float sw_val = SW_gn[ln];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int m_local = mt * 16 + kgrp + r * 4;
                if (m_local < valid_m) {
                    s_out[m_local * BN + ln] = f32_to_bf16_u16(
                        (static_cast<float>(acc[mt][nt][r]) * SA_m[m_local * G]) * sw_val);
                }
            }
    }
    __syncthreads();
    constexpr int TH_PER_ROW = BN / 8;
    constexpr int ROWS_PER_STEP = BLK_TH / TH_PER_ROW;
    const int rb = tid / TH_PER_ROW, c8 = (tid % TH_PER_ROW) * 8;
    if (tid < ROWS_PER_STEP * TH_PER_ROW) {
        for (int r = rb; r < valid_m; r += ROWS_PER_STEP) {
            *reinterpret_cast<u32x4*>(&Out_mg[static_cast<int64_t>(r) * (G * N_g) + cta_n0 + c8]) =
                *reinterpret_cast<const u32x4*>(&s_out[r * BN + c8]);
        }
    }
}

extern "C" int run_bw(hipStream_t s, const void* W, void* Out) {
    hipLaunchKernelGGL(bw_read_only, dim3(16, 8), dim3(256), 0, s, (const int8_t*)W, (float*)Out);
    return 0;
}
extern "C" int run_woa_rega(hipStream_t s, int kid, const void* A, const void* W, const void* SA, const void* SW, void* Out, int M) {
    const int G = 8, N_g = 1024, K = 4096;
    if (kid == 0) {
        hipLaunchKernelGGL((woa_reg_a_kernel<1, 1, 4, true, 3>), dim3(N_g / 64, G, 1), dim3(256), 0, s,
                           (const int8_t*)A, (const int8_t*)W, (const float*)SA, (const float*)SW, (uint16_t*)Out, M, G, N_g, K);
    } else if (kid == 1) {
        hipLaunchKernelGGL((woa_reg_a_kernel<2, 1, 4, true, 2>), dim3(N_g / 64, G, 1), dim3(256), 0, s,
                           (const int8_t*)A, (const int8_t*)W, (const float*)SA, (const float*)SW, (uint16_t*)Out, M, G, N_g, K);
    } else if (kid == 2) { // BM=48 (M_TILES=3) or BM=64 (M_TILES=4) -> 1 M-tile for M<=64!!
        hipLaunchKernelGGL((woa_reg_a_kernel<3, 1, 4, true, 1>), dim3(N_g / 64, G, 1), dim3(256), 0, s,
                           (const int8_t*)A, (const int8_t*)W, (const float*)SA, (const float*)SW, (uint16_t*)Out, M, G, N_g, K);
    } else if (kid == 3) { // M_TILES=4 -> BM=64!
        hipLaunchKernelGGL((woa_reg_a_kernel<4, 1, 4, true, 1>), dim3(N_g / 64, G, 1), dim3(256), 0, s,
                           (const int8_t*)A, (const int8_t*)W, (const float*)SA, (const float*)SW, (uint16_t*)Out, M, G, N_g, K);
    }
    return 0;
}
"""

def bench(fn, reps=40, iters=30):
    for _ in range(3): fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps): fn()
    for _ in range(5): g.replay()
    torch.cuda.synchronize()
    es, ee = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(iters):
        es.record(); g.replay(); ee.record(); torch.cuda.synchronize()
        ts.append(es.elapsed_time(ee))
    ts.sort()
    return ts[len(ts)//2]

def main():
    import sys
    sys.path.insert(0, LANE + "/adapter-das")
    from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm
    from hcu_adapter.kernels import dsv41_grouped_int8_triton as ref_mod

    with tempfile.TemporaryDirectory() as d:
        src = d + "/p.hip"; so = d + "/p.so"
        open(src, "w").write(HIP_PROBE)
        p = subprocess.run(["/opt/dtk/bin/hipcc", "-std=c++17", "-O3", "-shared", "-fPIC",
                            "--offload-arch=gfx938", "-mcode-object-version=6", "-Wno-return-type-void-func",
                            "-Rpass-analysis=kernel-resource-usage", src, "-o", so], capture_output=True, text=True)
        print("Compile rc:", p.returncode)
        for line in p.stderr.splitlines():
            if "Function Name:" in line or "VGPRs" in line or "ScratchSize" in line or "Occupancy" in line:
                print(line)
        lib = ctypes.CDLL(so)
        lib.run_bw.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.run_woa_rega.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]

        ws = [torch.randint(-128, 128, (8192, 4096), dtype=torch.int8, device="cuda") for _ in range(4)]
        wss = [torch.rand((8192, 1), dtype=torch.float32, device="cuda") * 0.02 + 0.001 for _ in range(4)]
        dummy = torch.zeros((128,), dtype=torch.float32, device="cuda")

        idx = [0]
        def run_bw():
            i = idx[0] % 4; idx[0] += 1
            lib.run_bw(torch.cuda.current_stream().cuda_stream, ws[i].data_ptr(), dummy.data_ptr())
        ms_bw = bench(run_bw)
        print(f"\nPure 32MiB read-only BW kernel (40L): {ms_bw:.3f}ms ({ms_bw*25:.2f}us/L, {40*33.554432/ms_bw:.1f} GB/s)")

        for m, kid in [(12, 0), (24, 1), (48, 2), (64, 3)]:
            x = torch.randn((m, 8, 4096), dtype=torch.bfloat16, device="cuda")
            xq = torch.randint(-127, 128, (m, 8, 4096), dtype=torch.int8, device="cuda")
            xs = torch.rand((m, 8), dtype=torch.float32, device="cuda") * 0.02 + 0.001
            out = torch.empty((m, 8, 1024), dtype=torch.bfloat16, device="cuda")

            # Parity vs integer ref
            lib.run_woa_rega(torch.cuda.current_stream().cuda_stream, kid, xq.data_ptr(), ws[0].data_ptr(), xs.data_ptr(), wss[0].data_ptr(), out.data_ptr(), m)
            w_sub = ws[0].view(8, 1024, 4096).int()
            acc = (xq.int().unsqueeze(2) * w_sub).sum(-1, dtype=torch.int32)
            ref = ((acc.float() * xs.unsqueeze(-1)) * wss[0].view(8, 1024)).bfloat16()
            assert torch.equal(out, ref), f"Mismatch M={m} kid={kid}!"

            def run_gemm():
                i = idx[0] % 4; idx[0] += 1
                lib.run_woa_rega(torch.cuda.current_stream().cuda_stream, kid, xq.data_ptr(), ws[i].data_ptr(), xs.data_ptr(), wss[i].data_ptr(), out.data_ptr(), m)
            ms_g = bench(run_gemm)

            # Compare with 8x hipBLASLt
            w_groups = [[ws[l].view(8, 1024, 4096)[g] for g in range(8)] for l in range(4)]
            sw_groups = [[wss[l].view(8, 1024, 1)[g] for g in range(8)] for l in range(4)]
            def run_8lt():
                i = idx[0] % 4; idx[0] += 1
                for g in range(8):
                    try_scaled_mm(xq[:, g, :].contiguous(), w_groups[i][g], xs[:, g:g+1].contiguous(), sw_groups[i][g])
            ms_lt = bench(run_8lt)

            # Also time Triton fast_in_quant + s2_quant individually
            codes = torch.empty((m * 8, 4096), dtype=torch.int8, device="cuda")
            scales = torch.empty((m * 8,), dtype=torch.float32, device="cuda")
            def run_inq():
                ref_mod._fast_in_quant_int8[(m * 8,)](x, codes, scales, 4096, 4096, num_warps=4, num_stages=1)
            ms_inq = bench(run_inq)
            print(f"M={m:2d} kid={kid}: reg_a_gemm={ms_g:.3f}ms ({ms_g*25:.2f}us, {40*33.554432/ms_g:.1f} GB/s) | 8x_hipBLASLt={ms_lt:.3f}ms ({ms_lt*25:.2f}us) | triton_in_q={ms_inq:.3f}ms ({ms_inq*25:.2f}us)")

if __name__ == "__main__":
    main()
