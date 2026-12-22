#!/usr/bin/env python3
"""Proto v21:
1) Measure exact overlapped TRA-121 Router latency (100% temporally inside 120-layer aux_stream window!)
   comparing Solo vs v3.1_hipBLASLt vs TRA-109-v3 Triton Split-K vs TRA-109-v4 (ck2b48+ck2b48 vs ck2b48+ck16)!
2) Test M<=16 (M=6,12) ck2b_48_m16, ck2b_16_m16, ck_16_m16 and M=48 low-VGPR ck2b_48_m48 & h4_m48_64_lowv!
3) Benchmark Draft shapes (eh_proj 5120x10240 at M=6,12,24,30; MarkovHead 129280x256)!
"""
import ctypes, importlib.util, shutil, subprocess, sys
from pathlib import Path
import numpy as np, torch

DEV = Path("/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development")
ADAPTER_ROOT = DEV / "_lanes/TRA-109-v4/adapter-das"
sys.path.insert(0, str(ADAPTER_ROOT))
from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm as try_lt_scaled_mm
from hcu_adapter.kernels.int8_small_m_triton import _int8_gemm_splitk_stage1, _int8_gemm_splitk_stage2

def load_tra121_router():
    tmp_dir = Path("/tmp/tra121_router_pkg")
    spec = importlib.util.spec_from_file_location("tra121_router", str(tmp_dir / "router_stagger_triton.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

HIP_SRC = r'''
#include <hip/hip_runtime.h>
#include <cstdint>

template <typename T, int N>
using vec_t = __attribute__((__vector_size__(N * sizeof(T)))) T;
using i32x2 = vec_t<int32_t, 2>;
using i32x4 = vec_t<int32_t, 4>;
using u32x4 = vec_t<uint32_t, 4>;

#define HCU_MMAC_I8(a, b, c) \
    __builtin_hcu_mmac_i32_16x16x32_i8_lit_clamp_lts((a), (b), (c), false, false, false)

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

__device__ __forceinline__ uint16_t f32_to_bf16_u16(float x) {
    uint16_t b;
    asm volatile("v_cvt_bf16_f32 %0, %1\n\t" : "=v"(b) : "v"(x));
    return b;
}

__device__ __forceinline__ u32x4 swap64_if(u32x4 v, int flg) {
    return flg ? u32x4{v[2], v[3], v[0], v[1]} : v;
}

template <int REMAIN>
__device__ __forceinline__ void wait_vmcnt() {
    static_assert(REMAIN >= 0 && REMAIN <= 24);
    if constexpr (REMAIN == 0)      asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
    else if constexpr (REMAIN == 1) asm volatile("s_waitcnt vmcnt(1)\n\t" ::: "memory");
    else if constexpr (REMAIN == 2) asm volatile("s_waitcnt vmcnt(2)\n\t" ::: "memory");
    else if constexpr (REMAIN == 3) asm volatile("s_waitcnt vmcnt(3)\n\t" ::: "memory");
    else if constexpr (REMAIN == 4) asm volatile("s_waitcnt vmcnt(4)\n\t" ::: "memory");
    else if constexpr (REMAIN == 5) asm volatile("s_waitcnt vmcnt(5)\n\t" ::: "memory");
    else if constexpr (REMAIN == 6) asm volatile("s_waitcnt vmcnt(6)\n\t" ::: "memory");
    else asm volatile("s_waitcnt vmcnt(%0)\n\t" :: "i"(REMAIN) : "memory");
}

__device__ __forceinline__ int rd_nobc_256(int r, int c_orig, int sub8) {
    return r * 256 + (c_orig ^ (r & 7)) * 16 + (sub8 ^ ((((r >> 3) ^ (r & 1)) & 1) * 8));
}

template <int M_TILES, int N_TILES, int WARPS_M, int WARPS_K, bool W_SLC, bool DBL_A>
__global__ __launch_bounds__(WARPS_M * WARPS_K * 64, 1)
void v29_ck_2buf_256(
    const int8_t* __restrict__ A, const int8_t* __restrict__ W,
    const float* __restrict__ SA, const float* __restrict__ SW,
    uint16_t* __restrict__ Out, int M, int N, int K
) {
    constexpr int BM = WARPS_M * M_TILES * 16, BN = N_TILES * 16, BLK_TH = WARPS_M * WARPS_K * 64;
    constexpr int W_ROWS_PER_ITER = BLK_TH / 16, W_LOAD_ITERS = BN / W_ROWS_PER_ITER;
    constexpr int A_LOAD_ITERS = (BM + W_ROWS_PER_ITER - 1) / W_ROWS_PER_ITER, KS_SUB = 8 / WARPS_K;
    constexpr int A_BUFS = DBL_A ? 2 : 1;
    const int tid = threadIdx.x, wid = __builtin_hcu_readfirstlane(tid >> 6);
    const int wm = (WARPS_M == 1) ? 0 : (wid / WARPS_K), wk = (WARPS_M == 1) ? wid : (wid - wm * WARPS_K);
    const int lane = tid & 63, lane_id = lane & 15, kgrp = lane >> 4, cta_n0 = blockIdx.x * BN, warp_m0 = wm * (M_TILES * 16);
    __shared__ struct { alignas(16) int8_t w[2][BN * 256]; alignas(16) int8_t a[A_BUFS][BM * 256]; } s;
    i32x4 acc[M_TILES][N_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) acc[mt][nt] = {0, 0, 0, 0};
    const int r_lane = tid >> 4, c_lane = tid & 15, c_half = c_lane >> 3, c_in_128 = c_lane & 7;
    const int valid_n = min(BN, N - cta_n0);
    const u32x4 rsrc_w = make_rsrc_bound(W + static_cast<int64_t>(cta_n0) * K, static_cast<uint32_t>(valid_n) * K);
    const u32x4 rsrc_a = make_rsrc_bound(A, static_cast<uint32_t>(M) * K);
    const int row_k_step = W_ROWS_PER_ITER * K, w_voff0 = r_lane * K + c_lane * 16;
    const int lds_off0 = r_lane * 256 + c_half * 128 + (c_in_128 ^ (r_lane & 7)) * 16, row_lds_step = W_ROWS_PER_ITER * 256;
    const int a_rd_row0 = warp_m0 + lane_id, sub8 = (kgrp & 1) * 8;
    auto wr_lds_flg = [&](int i) __attribute__((always_inline)) -> int { int r = r_lane + i * W_ROWS_PER_ITER; return ((r >> 3) ^ (r & 1)) & 1; };
    auto wr_lds_off = [&](int i) __attribute__((always_inline)) -> int {
        if constexpr (W_ROWS_PER_ITER % 8 == 0) return lds_off0 + i * row_lds_step;
        int r = r_lane + i * W_ROWS_PER_ITER; return r * 256 + c_half * 128 + (c_in_128 ^ (r & 7)) * 16;
    };
    auto issue = [&](int k_idx, u32x4 (&ar)[A_LOAD_ITERS], u32x4 (&wr)[W_LOAD_ITERS]) __attribute__((always_inline)) {
        int s_k = k_idx * 256;
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, s_k + i * row_k_step, w_voff0);
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, s_k + i * row_k_step, w_voff0);
    };
    auto store_a = [&](int abuf, const u32x4 (&ar)[A_LOAD_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            *reinterpret_cast<u32x4*>(&s.a[abuf][wr_lds_off(i)]) = swap64_if(ar[i], wr_lds_flg(i));
    };
    auto store_w = [&](int buf, const u32x4 (&wr)[W_LOAD_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i)
            *reinterpret_cast<u32x4*>(&s.w[buf][wr_lds_off(i)]) = swap64_if(wr[i], wr_lds_flg(i));
    };
    auto compute = [&](int abuf, int wbuf) __attribute__((always_inline)) {
        i32x2 af[KS_SUB][M_TILES], wf[KS_SUB][N_TILES];
        #pragma unroll
        for (int ks = 0; ks < KS_SUB; ++ks) {
            int c_tot = wk * (KS_SUB << 1) + (ks << 1) + (kgrp >> 1), half_off = (c_tot >> 3) * 128;
            int abase = rd_nobc_256(a_rd_row0, c_tot & 7, sub8) + half_off, wbase = rd_nobc_256(lane_id, c_tot & 7, sub8) + half_off;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) af[ks][mt] = *reinterpret_cast<const i32x2*>(&s.a[abuf][abase + mt * 4096]);
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) wf[ks][nt] = *reinterpret_cast<const i32x2*>(&s.w[wbuf][wbase + nt * 4096]);
        }
        #pragma unroll
        for (int ks = 0; ks < KS_SUB; ++ks)
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) acc[mt][nt] = HCU_MMAC_I8(wf[ks][nt], af[ks][mt], acc[mt][nt]);
    };
    const int total_bk = K >> 8;
    if (total_bk > 0) {
        u32x4 ar0[A_LOAD_ITERS], wr0[W_LOAD_ITERS], ar1[A_LOAD_ITERS], wr1[W_LOAD_ITERS];
        issue(0, ar0, wr0);
        if (total_bk > 1) { issue(1, ar1, wr1); wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>(); } else wait_vmcnt<0>();
        store_a(0, ar0); store_w(0, wr0); __syncthreads();
        int k = 0;
        if constexpr (DBL_A) {
            for (; k + 3 < total_bk; k += 2) {
                issue(k + 2, ar0, wr0); compute(0, 0); wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>(); store_a(1, ar1); store_w(1, wr1); __syncthreads();
                issue(k + 3, ar1, wr1); compute(1, 1); wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>(); store_a(0, ar0); store_w(0, wr0); __syncthreads();
            }
            if (k + 1 < total_bk) {
                if (k + 2 < total_bk) issue(k + 2, ar0, wr0); compute(0, 0);
                if (k + 2 < total_bk) wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>(); else wait_vmcnt<0>();
                store_a(1, ar1); store_w(1, wr1); __syncthreads(); compute(1, 1);
                if (k + 2 < total_bk) { wait_vmcnt<0>(); store_a(0, ar0); store_w(0, wr0); __syncthreads(); compute(0, 0); }
            } else compute(0, 0);
        } else {
            for (; k + 3 < total_bk; k += 2) {
                issue(k + 2, ar0, wr0); compute(0, 0); wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>(); store_w(1, wr1); __syncthreads(); store_a(0, ar1); __syncthreads();
                issue(k + 3, ar1, wr1); compute(0, 1); wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>(); store_w(0, wr0); __syncthreads(); store_a(0, ar0); __syncthreads();
            }
            if (k + 1 < total_bk) {
                if (k + 2 < total_bk) issue(k + 2, ar0, wr0); compute(0, 0);
                if (k + 2 < total_bk) wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>(); else wait_vmcnt<0>();
                store_w(1, wr1); __syncthreads(); store_a(0, ar1); __syncthreads(); compute(0, 1);
                if (k + 2 < total_bk) { wait_vmcnt<0>(); store_w(0, wr0); __syncthreads(); store_a(0, ar0); __syncthreads(); compute(0, 0); }
            } else compute(0, 0);
        }
    }
    int32_t* s_red = reinterpret_cast<int32_t*>(&s.w[0][0]);
    constexpr int TILE_PER_PASS = (WARPS_K * BM * BN * 4 <= sizeof(s.w)) ? M_TILES : 1;
    #pragma unroll
    for (int mt_base = 0; mt_base < M_TILES; mt_base += TILE_PER_PASS) {
        __syncthreads();
        #pragma unroll
        for (int mt_off = 0; mt_off < TILE_PER_PASS; ++mt_off) {
            int mt = mt_base + mt_off;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                int ln = nt * 16 + lane_id;
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    s_red[((wk * (TILE_PER_PASS == M_TILES ? BM : 16)) + (WARPS_M > 1 ? (wm * 16) : (mt_off * 16)) + kgrp + r * 4) * BN + ln] = acc[mt][nt][r];
            }
        }
        __syncthreads();
        const int slice_rows = (TILE_PER_PASS == M_TILES) ? BM : 16;
        uint16_t* s_out = reinterpret_cast<uint16_t*>(&s.a[0][0]);
        for (int idx = tid; idx < slice_rows * BN; idx += BLK_TH) {
            int mr = idx / BN, ln = idx - mr * BN, m_row = (TILE_PER_PASS == M_TILES ? 0 : mt_base * 16) + mr, n_col = cta_n0 + ln;
            if (m_row < M && n_col < N) {
                int32_t tot = 0;
                #pragma unroll
                for (int w = 0; w < WARPS_K; ++w) tot += s_red[(w * slice_rows + mr) * BN + ln];
                s_out[mr * BN + ln] = f32_to_bf16_u16(static_cast<float>(tot) * SA[m_row] * SW[n_col]);
            }
        }
        __syncthreads();
        constexpr int TH_PER_ROW = BN / 8, ROWS_PER_STEP = BLK_TH / TH_PER_ROW;
        const int rb = tid / TH_PER_ROW, c8 = (tid % TH_PER_ROW) * 8;
        for (int mr = rb; mr < slice_rows; mr += ROWS_PER_STEP) {
            int m_row = (TILE_PER_PASS == M_TILES ? 0 : mt_base * 16) + mr;
            if (m_row < M && cta_n0 + c8 + 7 < N)
                *reinterpret_cast<u32x4*>(&Out[static_cast<int64_t>(m_row) * N + cta_n0 + c8]) = *reinterpret_cast<const u32x4*>(&s_out[mr * BN + c8]);
        }
    }
}

template <int M_TILES, int N_TILES>
__global__ __launch_bounds__(256, 1)
void v29_ck_1buf(const int8_t* __restrict__ A, const int8_t* __restrict__ W, const float* __restrict__ SA, const float* __restrict__ SW, uint16_t* __restrict__ Out, int M, int N, int K) {
    constexpr int BM = M_TILES * 16, BN = N_TILES * 16, W_LOAD_ITERS = BN / 16, A_LOAD_ITERS = BM / 16;
    constexpr int SHARED_BYTES = (BN * 256 > BM * 256) ? (BN * 256) : (BM * 256);
    const int tid = threadIdx.x, wk = __builtin_hcu_readfirstlane(tid >> 6), lane = tid & 63, lane_id = lane & 15, kgrp = lane >> 4, cta_n0 = blockIdx.x * BN;
    __shared__ struct { alignas(16) int8_t buf[SHARED_BYTES]; } s;
    int8_t* s_buf = s.buf;
    i32x4 acc[M_TILES][N_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) acc[mt][nt] = {0, 0, 0, 0};
    const int r_lane = tid >> 4, c_lane = tid & 15, c_half = c_lane >> 3, c_in_128 = c_lane & 7;
    const int valid_n = min(BN, N - cta_n0);
    const u32x4 rsrc_w = make_rsrc_bound(W + static_cast<int64_t>(cta_n0) * K, static_cast<uint32_t>(valid_n) * K);
    const u32x4 rsrc_a = make_rsrc_bound(A, static_cast<uint32_t>(M) * K);
    const int row_k_step = 16 * K, w_voff0 = r_lane * K + c_lane * 16, lds_off0 = r_lane * 256 + c_half * 128 + (c_in_128 ^ (r_lane & 7)) * 16;
    const int sub8 = (kgrp & 1) * 8, sub_flg = ((r_lane >> 3) ^ (r_lane & 1)) & 1;
    u32x4 ar[A_LOAD_ITERS], wr[W_LOAD_ITERS]; i32x2 af[M_TILES][2];
    auto store_a = [&]() __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) *reinterpret_cast<u32x4*>(&s_buf[lds_off0 + i * 4096]) = swap64_if(ar[i], sub_flg);
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int c_tot = wk * 4 + (ks << 1) + (kgrp >> 1);
            int base = rd_nobc_256(lane_id, c_tot & 7, sub8) + (c_tot >> 3) * 128;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) af[mt][ks] = *reinterpret_cast<const i32x2*>(&s_buf[base + mt * 4096]);
        }
        __syncthreads();
    };
    auto store_w = [&]() __attribute__((always_inline)) {
        wait_vmcnt<0>();
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) *reinterpret_cast<u32x4*>(&s_buf[lds_off0 + i * 4096]) = swap64_if(wr[i], sub_flg);
        __syncthreads();
    };
    auto compute = [&]() __attribute__((always_inline)) {
        i32x2 wf[2][N_TILES];
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int c_tot = wk * 4 + (ks << 1) + (kgrp >> 1);
            int base = rd_nobc_256(lane_id, c_tot & 7, sub8) + (c_tot >> 3) * 128;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) wf[ks][nt] = *reinterpret_cast<const i32x2*>(&s_buf[base + nt * 4096]);
        }
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks)
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) acc[mt][nt] = HCU_MMAC_I8(wf[ks][nt], af[mt][ks], acc[mt][nt]);
    };
    const int total_k256 = K >> 8;
    if (total_k256 > 0) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, i * row_k_step, w_voff0);
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<true>(rsrc_w, i * row_k_step, w_voff0);
        wait_vmcnt<W_LOAD_ITERS>(); store_a(); store_w();
        for (int k_idx = 1; k_idx < total_k256; ++k_idx) {
            int sk = k_idx * 256;
            #pragma unroll
            for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, sk + i * row_k_step, w_voff0);
            compute();
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<true>(rsrc_w, sk + i * row_k_step, w_voff0);
            __syncthreads(); wait_vmcnt<W_LOAD_ITERS>(); store_a(); store_w();
        }
        compute();
    }
    int32_t* s_red = reinterpret_cast<int32_t*>(s_buf);
    __syncthreads();
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt)
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                s_red[(wk * BM + mt * 16 + kgrp + r * 4) * BN + nt * 16 + lane_id] = acc[mt][nt][r];
    __syncthreads();
    for (int idx = tid; idx < BM * BN; idx += 256) {
        int mr = idx / BN, ln = idx - mr * BN, n_col = cta_n0 + ln;
        if (mr < M && n_col < N) {
            int32_t tot = s_red[mr * BN + ln] + s_red[(BM + mr) * BN + ln] + s_red[(2*BM + mr) * BN + ln] + s_red[(3*BM + mr) * BN + ln];
            Out[static_cast<int64_t>(mr) * N + n_col] = f32_to_bf16_u16(static_cast<float>(tot) * SA[mr] * SW[n_col]);
        }
    }
}

extern "C" {
void launch_ck2b_48_wk4(hipStream_t st, const int8_t* A, const int8_t* W, const float* SA, const float* SW, uint16_t* Out, int M, int N, int K) {
    v29_ck_2buf_256<2, 3, 1, 4, true, false><<<(N + 47)/48, 256, 0, st>>>(A, W, SA, SW, Out, M, N, K);
}
void launch_ck2b_48_m16(hipStream_t st, const int8_t* A, const int8_t* W, const float* SA, const float* SW, uint16_t* Out, int M, int N, int K) {
    v29_ck_2buf_256<1, 3, 1, 4, true, true><<<(N + 47)/48, 256, 0, st>>>(A, W, SA, SW, Out, M, N, K);
}
void launch_ck_16_wk4(hipStream_t st, const int8_t* A, const int8_t* W, const float* SA, const float* SW, uint16_t* Out, int M, int N, int K) {
    v29_ck_1buf<2, 1><<<(N + 15)/16, 256, 0, st>>>(A, W, SA, SW, Out, M, N, K);
}
void launch_ck_16_m16(hipStream_t st, const int8_t* A, const int8_t* W, const float* SA, const float* SW, uint16_t* Out, int M, int N, int K) {
    v29_ck_1buf<1, 1><<<(N + 15)/16, 256, 0, st>>>(A, W, SA, SW, Out, M, N, K);
}
void launch_ck2b_16_m16(hipStream_t st, const int8_t* A, const int8_t* W, const float* SA, const float* SW, uint16_t* Out, int M, int N, int K) {
    v29_ck_2buf_256<1, 1, 1, 4, true, true><<<(N + 15)/16, 256, 0, st>>>(A, W, SA, SW, Out, M, N, K);
}
void launch_ck2b_64_m48(hipStream_t st, const int8_t* A, const int8_t* W, const float* SA, const float* SW, uint16_t* Out, int M, int N, int K) {
    v29_ck_2buf_256<3, 4, 1, 4, true, false><<<(N + 63)/64, 256, 0, st>>>(A, W, SA, SW, Out, M, N, K);
}
void launch_ck2b_48_m48(hipStream_t st, const int8_t* A, const int8_t* W, const float* SA, const float* SW, uint16_t* Out, int M, int N, int K) {
    v29_ck_2buf_256<3, 3, 1, 4, true, false><<<(N + 47)/48, 256, 0, st>>>(A, W, SA, SW, Out, M, N, K);
}
}
'''

def build():
    out = Path("/tmp/proto21.so")
    Path("/tmp/proto21.hip").write_text(HIP_SRC)
    subprocess.run([
        "/opt/dtk/bin/hipcc", "-std=c++17", "-O3", "-shared", "-fPIC",
        "--offload-arch=gfx938", "-mcode-object-version=6", "-D_GLIBCXX_USE_CXX11_ABI=1",
        "/tmp/proto21.hip", "-o", str(out),
    ], check=True)
    lib = ctypes.CDLL(str(out))
    for sym in ["ck2b_48_wk4", "ck2b_48_m16", "ck_16_wk4", "ck_16_m16", "ck2b_16_m16", "ck2b_64_m48", "ck2b_48_m48"]:
        getattr(lib, "launch_" + sym).argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
    return lib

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

def bench_solo(fn, st, n_iters=25):
    g = capture_graph(fn, st)
    ss = [torch.cuda.Event(enable_timing=True) for _ in range(n_iters)]
    ee = [torch.cuda.Event(enable_timing=True) for _ in range(n_iters)]
    with torch.cuda.stream(st):
        for i in range(n_iters): ss[i].record(st); g.replay(); ee[i].record(st)
    st.synchronize()
    med = float(np.median([s.elapsed_time(e) * 1000.0 for s, e in zip(ss, ee)]))
    g.reset(); del g, ss, ee
    return med

def main():
    lib = build()
    tra121 = load_tra121_router()
    import lightop
    L = 40

    # 1. Exact overlapped TRA-121 Router latency benchmark (100% temporally inside 160-layer aux saturation!)
    print("=== OVERLAPPED DUAL-STREAM TRA-121 ROUTER NON-STARVATION BENCHMARK ===", flush=True)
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
        part_v3_gu = torch.empty((4, M, 4608), device="cuda", dtype=torch.int32)
        part_v3_dn = torch.empty((4, M, 5120), device="cuda", dtype=torch.int32)

        main_st = torch.cuda.Stream()
        aux_st = torch.cuda.Stream()

        g_router = capture_graph(lambda: [tra121.project(r_a, r_ws[l]) for l in range(L)], main_st)
        # Warm solo Router
        ss = [torch.cuda.Event(enable_timing=True) for _ in range(25)]
        ee = [torch.cuda.Event(enable_timing=True) for _ in range(25)]
        with torch.cuda.stream(main_st):
            for i in range(25): ss[i].record(main_st); g_router.replay(); ee[i].record(main_st)
        main_st.synchronize()
        t_r_solo = float(np.median([s.elapsed_time(e) for s, e in zip(ss, ee)]))

        def run_triton_v3_sk(a, w, sa, sw, part, out):
            m, k = a.shape; n = w.shape[0]
            bm = 32
            _int8_gemm_splitk_stage1[(2 * (n // 64), 4)](a, w, part, m, n, k, BM=bm, BN=64, BK=128, SPLIT_K=4, num_warps=4, num_stages=2, matrix_instr_nonkdim=16)
            _int8_gemm_splitk_stage2[(m, (n + 255)//256)](part, sa, sw, out, m, n, SPLIT_K=4, BLOCK_N=256, num_warps=4, num_stages=1)

        modes = [
            ("v3.1_hipBLASLt",          "lt"),
            ("v3_TritonSplitK(288/320)", "triton_v3"),
            ("v4_ck2b48+ck2b48(96/107)", "v4_48_48"),
            ("v4_ck2b48+ck16(96/320)",   "v4_48_16"),
        ]
        print(f"\n[M={M}] TRA-121 Router Solo (40L): {t_r_solo:.3f} ms", flush=True)
        for mname, mode in modes:
            def run_aux_40(repeats=1):
                s = torch.cuda.current_stream().cuda_stream
                for _ in range(repeats):
                    for l in range(L):
                        if mode == "lt":
                            o1 = try_lt_scaled_mm(x_q, w_gu[l], x_s, sw_gu[l], capture_group=0)
                            lightop.fuse_silu_mul_clamp_quant(o1, 10.0, output=q_mid, scales=s_mid)
                            try_lt_scaled_mm(q_mid, w_dn[l], s_mid, sw_dn[l], capture_group=0)
                        elif mode == "triton_v3":
                            run_triton_v3_sk(x_q, w_gu[l], x_s, sw_gu[l], part_v3_gu, out_gu)
                            lightop.fuse_silu_mul_clamp_quant(out_gu, 10.0, output=q_mid, scales=s_mid)
                            run_triton_v3_sk(q_mid, w_dn[l], s_mid, sw_dn[l], part_v3_dn, out_dn)
                        elif mode == "v4_48_48":
                            lib.launch_ck2b_48_wk4(s, x_q.data_ptr(), w_gu[l].data_ptr(), x_s.data_ptr(), sw_gu[l].data_ptr(), out_gu.data_ptr(), M, 4608, 5120)
                            lightop.fuse_silu_mul_clamp_quant(out_gu, 10.0, output=q_mid, scales=s_mid)
                            lib.launch_ck2b_48_wk4(s, q_mid.data_ptr(), w_dn[l].data_ptr(), s_mid.data_ptr(), sw_dn[l].data_ptr(), out_dn.data_ptr(), M, 5120, 2304)
                        elif mode == "v4_48_16":
                            lib.launch_ck2b_48_wk4(s, x_q.data_ptr(), w_gu[l].data_ptr(), x_s.data_ptr(), sw_gu[l].data_ptr(), out_gu.data_ptr(), M, 4608, 5120)
                            lightop.fuse_silu_mul_clamp_quant(out_gu, 10.0, output=q_mid, scales=s_mid)
                            lib.launch_ck_16_wk4(s, q_mid.data_ptr(), w_dn[l].data_ptr(), s_mid.data_ptr(), sw_dn[l].data_ptr(), out_dn.data_ptr(), M, 5120, 2304)

            t_aux40 = bench_solo(lambda: run_aux_40(1), aux_st, 20) / 1000.0
            # Capture 4x repeats (=160 layers ~ 6.8 ms) on aux_st so Router runs 100% inside aux_st window!
            g_aux160 = capture_graph(lambda: run_aux_40(4), aux_st)

            r_conc = []
            aux_over = []
            ev_aux0, ev_aux1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ev_r0, ev_r1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            for i in range(20):
                # Launch 160-layer aux saturation FIRST, start router inside it (after ~1 warmup router), verify Router finishes BEFORE Aux!
                with torch.cuda.stream(aux_st):
                    ev_aux0.record(aux_st)
                    g_aux160.replay()
                    ev_aux1.record(aux_st)
                with torch.cuda.stream(main_st):
                    g_router.replay() # step past initial launch slack so Router runs mid-aux!
                    ev_r0.record(main_st)
                    g_router.replay()
                    ev_r1.record(main_st)
                main_st.synchronize()
                aux_st.synchronize()
                r_conc.append(ev_r0.elapsed_time(ev_r1))
                aux_over.append(ev_aux0.elapsed_time(ev_aux1))
            g_aux160.reset(); del g_aux160
            med_r = float(np.median(r_conc))
            med_a160 = float(np.median(aux_over))
            print(f"  {mname:25s} | Aux40:{t_aux40:.3f}ms | Aux160:{med_a160:.3f}ms | RouterUnderAux:{med_r:.3f}ms (vs solo:{med_r-t_r_solo:+.3f}ms)", flush=True)

        g_router.reset(); del g_router
        del r_a, r_ws, x_q, x_s, w_gu, sw_gu, w_dn, sw_dn, out_gu, q_mid, s_mid, out_dn, part_v3_gu, part_v3_dn
        torch.cuda.empty_cache()

    # 2. Quick M=12 (m16 specialized) & M=48 (ck2b_48_m48 & ck2b_64_m48) + Draft eh_proj check
    print("\n=== M=12 & M=48 & Draft Micro-Bench ===", flush=True)
    for M, syms_m in [
        (12, ["ck2b_48_m16", "ck_16_m16", "ck2b_16_m16"]),
        (48, ["ck2b_48_m48", "ck2b_64_m48"]),
    ]:
        print(f"[M={M}]")
        for label, n, k in [("Q/KV-A", 1792, 5120), ("WO-B", 5120, 8192), ("SharedGateUp", 4608, 5120), ("SharedDown", 5120, 2304), ("eh_proj", 5120, 10240)]:
            wb = n * k
            nr = max(2, (32 * 1024 * 1024 + wb - 1) // wb)
            ws = [torch.randint(-8, 9, (n, k), device="cuda", dtype=torch.int8) for _ in range(nr)]
            sws = [torch.ones((n,), device="cuda", dtype=torch.float32) * 0.01 for _ in range(nr)]
            a = torch.randint(-8, 9, (M, k), device="cuda", dtype=torch.int8)
            sa = torch.ones((M,), device="cuda", dtype=torch.float32) * 0.01
            out = torch.empty((M, n), device="cuda", dtype=torch.bfloat16)
            wps = [w.data_ptr() for w in ws]; swps = [s.data_ptr() for s in sws]
            ap, sap, op = a.data_ptr(), sa.data_ptr(), out.data_ptr()
            res = []
            for sym in syms_m:
                fn = getattr(lib, "launch_" + sym)
                t = bench_solo(lambda fn=fn: [fn(torch.cuda.current_stream().cuda_stream, ap, wps[i], sap, swps[i], op, M, n, k) for i in range(nr)], torch.cuda.Stream(), 20) / nr
                res.append((t, sym))
            res.sort()
            print(f"  {label:12s}: " + " | ".join(f"{nm}:{t:.2f}us" for t, nm in res), flush=True)
            del ws, sws, a, sa, out
            torch.cuda.empty_cache()

if __name__ == "__main__":
    with torch.inference_mode():
        main()
