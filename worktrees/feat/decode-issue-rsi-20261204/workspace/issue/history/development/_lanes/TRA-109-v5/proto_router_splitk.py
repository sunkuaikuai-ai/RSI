#!/usr/bin/env python3
"""Prototype Single-Launch Self-Resetting Split-K HIP MFMA Router (0 Stage-2 launch!)."""
import ctypes
import subprocess
import tempfile
from importlib import import_module
import torch

LANE = "/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/_lanes/TRA-109-v5"

HIP_SRC = r"""
#include <hip/hip_runtime.h>
#include <cstdint>

template <typename T, int N>
using vec_t = __attribute__((__vector_size__(N * sizeof(T)))) T;
using u32x4 = vec_t<uint32_t, 4>;
using bf16x4 = vec_t<int16_t, 4>;
using f32x4 = vec_t<float, 4>;

#define HCU_MMAC_BF16(b, a, c) \
    __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts((b), (a), (c), false, false)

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
    if constexpr (SLC) {
        asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0 slc\n"
                     : "=v"(dst) : "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
    } else {
        asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0\n"
                     : "=v"(dst) : "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
    }
    return dst;
}

template <int REMAIN>
__device__ __forceinline__ void wait_vmcnt() {
    if constexpr (REMAIN == 0)      asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
    else if constexpr (REMAIN == 1) asm volatile("s_waitcnt vmcnt(1)\n\t" ::: "memory");
    else if constexpr (REMAIN == 2) asm volatile("s_waitcnt vmcnt(2)\n\t" ::: "memory");
    else if constexpr (REMAIN == 3) asm volatile("s_waitcnt vmcnt(3)\n\t" ::: "memory");
    else if constexpr (REMAIN == 4) asm volatile("s_waitcnt vmcnt(4)\n\t" ::: "memory");
    else asm volatile("s_waitcnt vmcnt(%0)\n\t" :: "i"(REMAIN) : "memory");
}

__device__ __forceinline__ int rd_nobc_256b(int r, int c_orig, int sub8) {
    return r * 256 + (c_orig ^ (r & 7)) * 16 + (sub8 ^ ((((r >> 3) ^ (r & 1)) & 1) * 8));
}

__device__ __forceinline__ u32x4 swap64_if(u32x4 v, int flg) {
    return flg ? u32x4{v[2], v[3], v[0], v[1]} : v;
}

// Single-Launch Self-Resetting Split-K BF16->FP32 MFMA kernel.
// WARPS_M = M_TILES (each warp computes 16 rows), WARPS_N = 1, N_TILES = BN/16.
// BLK_TH = WARPS_M * 64 (128 threads for BM=32, 64 threads for BM=16, 256 threads for BM=64!).
// Wait: if BLK_TH == 64 (BM=16), W_ROWS_PER_ITER = 4. If BN=16 -> W_LOAD_ITERS=4; BN=32 -> W_LOAD_ITERS=8.
// With WARPS_M=2 (BM=32, BLK_TH=128): W_ROWS_PER_ITER = 8. BN=16 -> W_LOAD_ITERS=2, BN=32 -> W_LOAD_ITERS=4!
// Each CTA handles 1/SPLIT_K of K=5120 (must be divisible by SPLIT_K * 128).
// Partials: [SPLIT_K, M, N] float32. Done: [num_m_tiles * num_n_tiles] int32 (starts 0, ends 0!).
template <int BM, int BN, int SPLIT_K, bool W_SLC>
__global__ __launch_bounds__((BM / 16) * 64, 2)
void router_splitk_fused_kernel(
    const int16_t* __restrict__ A,
    const int16_t* __restrict__ W,
    float* __restrict__ Partials,
    int32_t* __restrict__ Done,
    float* __restrict__ Out,
    int M, int N, int K
) {
    constexpr int WARPS_M = BM / 16;
    constexpr int N_TILES = BN / 16;
    constexpr int BLK_TH = WARPS_M * 64;
    constexpr int BK = 128; // BF16 elems = 256 bytes
    constexpr int W_ROWS_PER_ITER = BLK_TH / 16;
    constexpr int W_LOAD_ITERS = BN / W_ROWS_PER_ITER;
    constexpr int A_LOAD_ITERS = BM / W_ROWS_PER_ITER;

    const int tid = threadIdx.x;
    const int wm = __builtin_hcu_readfirstlane(tid >> 6);
    const int lane = tid & 63, lane_id = lane & 15, kgrp = lane >> 4;
    const int n_blk = blockIdx.x;
    const int sk = blockIdx.y;
    const int m_blk = blockIdx.z;
    const int cta_n0 = n_blk * BN;
    const int cta_m0 = m_blk * BM;
    if (cta_m0 >= M || cta_n0 >= N) return;
    const int valid_m = min(BM, M - cta_m0);

    const int total_bk = K / BK; // 5120 / 128 = 40
    const int bk_per_split = total_bk / SPLIT_K;
    const int bk_start = sk * bk_per_split;

    const int16_t* A_m = A + static_cast<int64_t>(cta_m0) * K;
    const int16_t* W_n = W + static_cast<int64_t>(cta_n0) * K;

    __shared__ struct {
        alignas(16) uint8_t w[2][BN * 256];
        alignas(16) uint8_t a[2][BM * 256];
    } s;

    f32x4 acc[N_TILES];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) acc[nt] = {0.f, 0.f, 0.f, 0.f};

    const int r_lane = tid >> 4, c_lane = tid & 15, c_half = c_lane >> 3, c_in_128 = c_lane & 7;
    const u32x4 rsrc_w = make_rsrc_bound(W_n, static_cast<uint32_t>(BN) * K * 2);
    const u32x4 rsrc_a = make_rsrc_bound(A_m, static_cast<uint32_t>(valid_m) * K * 2);

    const int row_byte_step = W_ROWS_PER_ITER * K * 2;
    const int voff0 = r_lane * K * 2 + c_lane * 16;
    const int lds_off0 = r_lane * 256 + c_half * 128 + (c_in_128 ^ (r_lane & 7)) * 16;
    const int row_lds_step = W_ROWS_PER_ITER * 256;
    const int sub8 = (kgrp & 1) * 8;
    const int a_rd_row0 = wm * 16 + lane_id;

    auto wr_lds_flg = [&](int i) __attribute__((always_inline)) -> int {
        int r = r_lane + i * W_ROWS_PER_ITER;
        return ((r >> 3) ^ (r & 1)) & 1;
    };
    auto wr_lds_off = [&](int i) __attribute__((always_inline)) -> int {
        if constexpr (W_ROWS_PER_ITER % 8 == 0) return lds_off0 + i * row_lds_step;
        int r = r_lane + i * W_ROWS_PER_ITER;
        return r * 256 + c_half * 128 + (c_in_128 ^ (r & 7)) * 16;
    };
    auto issue = [&](int k_idx, u32x4 (&ar)[A_LOAD_ITERS], u32x4 (&wr)[W_LOAD_ITERS]) __attribute__((always_inline)) {
        int s_bytes = (bk_start + k_idx) * 256;
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            ar[i] = bload_x4<false>(rsrc_a, s_bytes + i * row_byte_step, voff0);
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i)
            wr[i] = bload_x4<W_SLC>(rsrc_w, s_bytes + i * row_byte_step, voff0);
    };
    auto store_buf = [&](int buf, const u32x4 (&ar)[A_LOAD_ITERS], const u32x4 (&wr)[W_LOAD_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            *reinterpret_cast<u32x4*>(&s.a[buf][wr_lds_off(i)]) = swap64_if(ar[i], wr_lds_flg(i));
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i)
            *reinterpret_cast<u32x4*>(&s.w[buf][wr_lds_off(i)]) = swap64_if(wr[i], wr_lds_flg(i));
    };
    auto compute = [&](int buf) __attribute__((always_inline)) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            bf16x4 af[2], wf[2][N_TILES];
            #pragma unroll
            for (int k0 = 0; k0 < 2; ++k0) {
                int c_tot = g * 2 + k0;
                int half_off = (c_tot >> 3) * 128; // c_tot is 0..7 so half_off=0, wait: 16 elems = 32B, 128 elems = 256B = 8*32B!
                // Wait: 8 MFMAs of K=16 across 128 BF16 elements = 256 bytes!
                // Each lane reads 8 bytes (bf16x4) per MFMA; 4 kgrps * 8 bytes = 32 bytes per 16-K!
                // 256 bytes / 32 bytes = 8 MFMAs (c_tot = 0..7)!
                // Wait: in rd_nobc_256b, c_orig is 16-byte chunk index (0..7) and sub8 is 0 or 8!
                // Wait: kgrp in 0..3 -> kgrp>>1 is 0 or 1 -> c_orig = (ks << 1) + (kgrp >> 1), where ks in 0..3!
                int c_orig = (c_tot & 3) * 2 + (kgrp >> 1);
                int h2 = (c_tot >> 2) * 128;
                // Wait! Let's check exact mapping! In proto_router_test.py:
                // WARPS_K=4, KS_SUB=2 -> ks=0..1, c_tot = wk*2 + ks -> 0..7!
                // c_orig = (c_tot & 7),Wait no: in proto_router_test.py:
                // int c_tot = wk * (KS_SUB << 1) + (ks << 1) + (kgrp >> 1);
                // So for 8 MFMAs (m_k = 0..7): c_tot = (m_k << 1) + (kgrp >> 1) in 0..15!
                // half_off = (c_tot >> 3) * 128 (0 for m_k=0..3, 128 for m_k=4..7)!
                // c_orig = c_tot & 7!
                int ct = (c_tot << 1) + (kgrp >> 1);
                int ho = (ct >> 3) * 128;
                int abase = rd_nobc_256b(a_rd_row0, ct & 7, sub8) + ho;
                int wbase = rd_nobc_256b(lane_id, ct & 7, sub8) + ho;
                af[k0] = *reinterpret_cast<const bf16x4*>(&s.a[buf][abase]);
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt)
                    wf[k0][nt] = *reinterpret_cast<const bf16x4*>(&s.w[buf][wbase + nt * 4096]);
            }
            #pragma unroll
            for (int k0 = 0; k0 < 2; ++k0)
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt)
                    acc[nt] = HCU_MMAC_BF16(wf[k0][nt], af[k0], acc[nt]);
        }
    };

    if (bk_per_split > 0) {
        u32x4 ar0[A_LOAD_ITERS], wr0[W_LOAD_ITERS], ar1[A_LOAD_ITERS], wr1[W_LOAD_ITERS];
        issue(0, ar0, wr0);
        if (bk_per_split > 1) { issue(1, ar1, wr1); wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>(); }
        else wait_vmcnt<0>();
        store_buf(0, ar0, wr0);
        __syncthreads();
        int k = 0;
        for (; k + 3 < bk_per_split; k += 2) {
            issue(k + 2, ar0, wr0); compute(0); wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>();
            store_buf(1, ar1, wr1); __syncthreads();
            issue(k + 3, ar1, wr1); compute(1); wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>();
            store_buf(0, ar0, wr0); __syncthreads();
        }
        if (k + 1 < bk_per_split) {
            if (k + 2 < bk_per_split) issue(k + 2, ar0, wr0);
            compute(0);
            if (k + 2 < bk_per_split) wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>(); else wait_vmcnt<0>();
            store_buf(1, ar1, wr1); __syncthreads();
            compute(1);
            if (k + 2 < bk_per_split) { wait_vmcnt<0>(); store_buf(0, ar0, wr0); __syncthreads(); compute(0); }
        } else {
            compute(0);
        }
    }

    // Store partial [sk, m_local + cta_m0, n_local + cta_n0] directly to L2 (glc/release)
    float* p_sk = Partials + (static_cast<int64_t>(sk) * M + cta_m0) * N + cta_n0;
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        int ln = nt * 16 + lane_id;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int mr = wm * 16 + kgrp + r * 4;
            if (mr < valid_m) {
                __hip_atomic_store(&p_sk[static_cast<int64_t>(mr) * N + ln], acc[nt][r],
                                   __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }

    __syncthreads();
    __shared__ int s_is_last;
    if (tid == 0) {
        int tile_id = m_blk * (N / BN) + n_blk;
        int prev = __hip_atomic_fetch_add(&Done[tile_id], 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        int last = (prev == SPLIT_K - 1) ? 1 : 0;
        if (last) {
            __hip_atomic_store(&Done[tile_id], 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        s_is_last = last;
    }
    __syncthreads();
    if (!s_is_last) return;

    // Last CTA reduces partials 0..SPLIT_K-1 deterministically into Out (glc read bypassing L1!)
    const int64_t stride_sk = static_cast<int64_t>(M) * N;
    for (int idx = tid; idx < valid_m * BN; idx += BLK_TH) {
        int mr = idx / BN;
        int ln = idx - mr * BN;
        int64_t off = static_cast<int64_t>(cta_m0 + mr) * N + (cta_n0 + ln);
        float tot = __hip_atomic_load(&Partials[off], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        #pragma unroll
        for (int s_i = 1; s_i < SPLIT_K; ++s_i) {
            tot += __hip_atomic_load(&Partials[s_i * stride_sk + off], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        Out[off] = tot;
    }
}

extern "C" int run_router_sk(hipStream_t s, int kid, const void* A, const void* W, void* P, void* Done, void* Out, int M, int N, int K) {
    if (kid == 0) { // BM=32, BN=32, SPLIT_K=5 -> 12 * 5 = 60 CTAs! 128 threads/CTA!
        dim3 grid(N / 32, 5, (M + 31) / 32);
        hipLaunchKernelGGL((router_splitk_fused_kernel<32, 32, 5, true>), grid, dim3(128), 0, s,
                           (const int16_t*)A, (const int16_t*)W, (float*)P, (int32_t*)Done, (float*)Out, M, N, K);
    } else if (kid == 1) { // BM=32, BN=32, SPLIT_K=8 -> 12 * 8 = 96 CTAs! 128 threads/CTA!
        dim3 grid(N / 32, 8, (M + 31) / 32);
        hipLaunchKernelGGL((router_splitk_fused_kernel<32, 32, 8, true>), grid, dim3(128), 0, s,
                           (const int16_t*)A, (const int16_t*)W, (float*)P, (int32_t*)Done, (float*)Out, M, N, K);
    } else if (kid == 2) { // BM=32, BN=16, SPLIT_K=4 -> 24 * 4 = 96 CTAs! 128 threads/CTA!
        dim3 grid(N / 16, 4, (M + 31) / 32);
        hipLaunchKernelGGL((router_splitk_fused_kernel<32, 16, 4, true>), grid, dim3(128), 0, s,
                           (const int16_t*)A, (const int16_t*)W, (float*)P, (int32_t*)Done, (float*)Out, M, N, K);
    } else if (kid == 3) { // BM=32, BN=16, SPLIT_K=5 -> 24 * 5 = 120 CTAs! 128 threads/CTA!
        dim3 grid(N / 16, 5, (M + 31) / 32);
        hipLaunchKernelGGL((router_splitk_fused_kernel<32, 16, 5, true>), grid, dim3(128), 0, s,
                           (const int16_t*)A, (const int16_t*)W, (float*)P, (int32_t*)Done, (float*)Out, M, N, K);
    } else if (kid == 4) { // BM=16, BN=16, SPLIT_K=4 -> 24 * 4 = 96 CTAs (for M<=16)!
        dim3 grid(N / 16, 4, (M + 15) / 16);
        hipLaunchKernelGGL((router_splitk_fused_kernel<16, 16, 4, true>), grid, dim3(64), 0, s,
                           (const int16_t*)A, (const int16_t*)W, (float*)P, (int32_t*)Done, (float*)Out, M, N, K);
    } else if (kid == 5) { // BM=32, BN=32, SPLIT_K=10 -> 12 * 10 = 120 CTAs!
        dim3 grid(N / 32, 10, (M + 31) / 32);
        hipLaunchKernelGGL((router_splitk_fused_kernel<32, 32, 10, true>), grid, dim3(128), 0, s,
                           (const int16_t*)A, (const int16_t*)W, (float*)P, (int32_t*)Done, (float*)Out, M, N, K);
    } else if (kid == 6) { // BM=32, BN=16, SPLIT_K=8 -> 24 * 8 = 192 CTAs!
        dim3 grid(N / 16, 8, (M + 31) / 32);
        hipLaunchKernelGGL((router_splitk_fused_kernel<32, 16, 8, true>), grid, dim3(128), 0, s,
                           (const int16_t*)A, (const int16_t*)W, (float*)P, (int32_t*)Done, (float*)Out, M, N, K);
    }
    return 0;
}
"""

def main():
    with tempfile.TemporaryDirectory() as d:
        src = d + "/rs.hip"; so = d + "/rs.so"
        open(src, "w").write(HIP_SRC)
        p = subprocess.run(["/opt/dtk/bin/hipcc", "-std=c++17", "-O3", "-shared", "-fPIC",
                            "--offload-arch=gfx938", "-mcode-object-version=6",
                            "-Wno-return-type-void-func",
                            "-Rpass-analysis=kernel-resource-usage", src, "-o", so],
                           capture_output=True, text=True)
        print("Compile rc:", p.returncode)
        print(p.stderr)
        lib = ctypes.CDLL(so)
        lib.run_router_sk.argtypes = [ctypes.c_void_p, ctypes.c_int] + [ctypes.c_void_p]*5 + [ctypes.c_int]*3
        lib.run_router_sk.restype = ctypes.c_int

        done = torch.zeros((256,), dtype=torch.int32, device="cuda")
        partials = torch.empty((10, 64, 384), dtype=torch.float32, device="cuda")

        for kid in range(7):
            for m in [1, 6, 12, 18, 24, 30, 48]:
                a = torch.randn((m, 5120), dtype=torch.bfloat16, device="cuda")
                w = torch.randn((384, 5120), dtype=torch.bfloat16, device="cuda")
                out = torch.empty((m, 384), dtype=torch.float32, device="cuda")
                lib.run_router_sk(torch.cuda.current_stream().cuda_stream, kid, a.data_ptr(), w.data_ptr(), partials.data_ptr(), done.data_ptr(), out.data_ptr(), m, 384, 5120)
                ref = torch.mm(a.float(), w.float().t())
                err = (out - ref).abs().max().item()
                assert err < 1e-2, f"kid={kid} M={m} err={err}"
                assert torch.all(done == 0), f"Done not reset! {done}"
            print(f"kid={kid} parity PASS! (last M=48 err={err:.2e})")

        import sys
        sys.path.insert(0, LANE + "/adapter-das")
        from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm
        lightop_fuse = import_module("lightop").fuse_silu_mul_clamp_quant

        r_ws = [torch.randn((384, 5120), dtype=torch.bfloat16, device="cuda") for _ in range(8)]
        ws_up = [torch.randint(-64, 64, (4608, 5120), dtype=torch.int8, device="cuda") for _ in range(4)]
        sw_up = torch.ones((4608, 1), dtype=torch.float32, device="cuda")
        ws_dn = [torch.randint(-64, 64, (5120, 2304), dtype=torch.int8, device="cuda") for _ in range(4)]
        sw_dn = torch.ones((5120, 1), dtype=torch.float32, device="cuda")

        aux_stream = torch.cuda.Stream(priority=0)
        main_p0 = torch.cuda.Stream(priority=0)

        for m in [18, 24, 30, 48]:
            a_r = torch.randn((m, 5120), dtype=torch.bfloat16, device="cuda")
            y_r = torch.empty((m, 384), dtype=torch.float32, device="cuda")
            a_mlp = torch.randint(-64, 64, (m, 5120), dtype=torch.int8, device="cuda")
            sa_mlp = torch.ones((m, 1), dtype=torch.float32, device="cuda")
            q_act = torch.empty((m, 2304), dtype=torch.int8, device="cuda")
            qs_act = torch.empty((m, 1), dtype=torch.float32, device="cuda")

            with torch.cuda.stream(aux_stream):
                for _ in range(3):
                    up = try_scaled_mm(a_mlp, ws_up[0], sa_mlp, sw_up)
                    lightop_fuse(up, 10.0, output=q_act, scales=qs_act)
                    _ = try_scaled_mm(q_act, ws_dn[0], qs_act, sw_dn)
            torch.cuda.synchronize()

            g_aux_head = torch.cuda.CUDAGraph()
            with torch.cuda.stream(aux_stream):
                with torch.cuda.graph(g_aux_head, stream=aux_stream):
                    for l in range(40):
                        idx = l % 4
                        up = try_scaled_mm(a_mlp, ws_up[idx], sa_mlp, sw_up)
                        lightop_fuse(up, 10.0, output=q_act, scales=qs_act)
                        _ = try_scaled_mm(q_act, ws_dn[idx], qs_act, sw_dn)
            g_aux160 = torch.cuda.CUDAGraph()
            with torch.cuda.stream(aux_stream):
                with torch.cuda.graph(g_aux160, stream=aux_stream):
                    for l in range(160):
                        idx = l % 4
                        up = try_scaled_mm(a_mlp, ws_up[idx], sa_mlp, sw_up)
                        lightop_fuse(up, 10.0, output=q_act, scales=qs_act)
                        _ = try_scaled_mm(q_act, ws_dn[idx], qs_act, sw_dn)
            torch.cuda.synchronize()

            for kid in [0, 1, 2, 3, 5, 6]:
                g_r = torch.cuda.CUDAGraph()
                with torch.cuda.stream(main_p0):
                    s_ptr = main_p0.cuda_stream
                    with torch.cuda.graph(g_r, stream=main_p0):
                        for l in range(40):
                            lib.run_router_sk(s_ptr, kid, a_r.data_ptr(), r_ws[l % 8].data_ptr(), partials.data_ptr(), done.data_ptr(), y_r.data_ptr(), m, 384, 5120)
                torch.cuda.synchronize()

                es, ee = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                ts = []
                for _ in range(10):
                    with torch.cuda.stream(main_p0):
                        es.record(main_p0); g_r.replay(); ee.record(main_p0)
                    torch.cuda.synchronize()
                    ts.append(es.elapsed_time(ee))
                ts.sort()
                solo = ts[5]

                ev_t0 = torch.cuda.Event(enable_timing=True)
                ev_act = torch.cuda.Event(enable_timing=True)
                ev_done = torch.cuda.Event(enable_timing=True)
                rs = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
                re = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
                samples = []
                for _ in range(8):
                    torch.cuda.synchronize()
                    with torch.cuda.stream(main_p0): ev_t0.record(main_p0)
                    with torch.cuda.stream(aux_stream):
                        aux_stream.wait_event(ev_t0)
                        g_aux_head.replay()
                        ev_act.record(aux_stream)
                        g_aux160.replay()
                        ev_done.record(aux_stream)
                    with torch.cuda.stream(main_p0):
                        main_p0.wait_event(ev_act)
                        for k in range(5):
                            rs[k].record(main_p0); g_r.replay(); re[k].record(main_p0)
                        main_p0.wait_event(ev_done)
                    torch.cuda.synchronize()
                    r_avg = sum(rs[k].elapsed_time(re[k]) for k in range(5)) / 5.0
                    aux_c = ev_act.elapsed_time(ev_done)
                    samples.append((r_avg, aux_c))
                samples.sort(key=lambda x: x[0])
                rc, ac = samples[4]
                print(f"M={m:2d} kid={kid} | Solo={solo:.3f}ms ({solo*1000/40:.2f}us) | Conc={rc:.3f}ms ({rc*1000/40:.2f}us) | AuxConc160={ac:.3f}ms")

if __name__ == "__main__":
    main()
