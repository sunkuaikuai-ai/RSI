#!/usr/bin/env python3
"""Proto v13:
1) v21_h4_256: [row][256] LDS + swap64_if -> ds_write_b128 + ds_read2_b64 + WARPS_M x WARPS_N + W(k+1) prefetch BEFORE compute!
   Includes MT=1 (BM=16) specialized configs and Occ=3 target (<=84 VGPRs).
2) v21_2buf_fast: double-buf s_w[2] + single-buf or double-buf s_a at BK=128, ds_write_b128 NO_BC, batched wf, 12..20KB LDS (Occ=3..4).
3) v21_coopk: In-CTA K-split (BN=16 WK=4 BK_SUB=64, BN=32 WK=2 BK_SUB=128) -> ZERO Stage-2 reduction!
4) v21_reduce: 64-th coalesced reduction sweep vs v20_reduce.
"""
import ctypes, subprocess
from pathlib import Path
import numpy as np, torch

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
    else if constexpr (REMAIN == 8) asm volatile("s_waitcnt vmcnt(8)\n\t" ::: "memory");
    else asm volatile("s_waitcnt vmcnt(%0)\n\t" :: "i"(REMAIN) : "memory");
}

template <int REMAIN>
__device__ __forceinline__ void wait_lgkmcnt() {
    if constexpr (REMAIN == 0)      asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
    else if constexpr (REMAIN == 1) asm volatile("s_waitcnt lgkmcnt(1)\n\t" ::: "memory");
    else if constexpr (REMAIN == 2) asm volatile("s_waitcnt lgkmcnt(2)\n\t" ::: "memory");
    else if constexpr (REMAIN == 3) asm volatile("s_waitcnt lgkmcnt(3)\n\t" ::: "memory");
    else if constexpr (REMAIN == 4) asm volatile("s_waitcnt lgkmcnt(4)\n\t" ::: "memory");
    else if constexpr (REMAIN == 5) asm volatile("s_waitcnt lgkmcnt(5)\n\t" ::: "memory");
    else if constexpr (REMAIN == 6) asm volatile("s_waitcnt lgkmcnt(6)\n\t" ::: "memory");
    else if constexpr (REMAIN == 7) asm volatile("s_waitcnt lgkmcnt(7)\n\t" ::: "memory");
}

__device__ __forceinline__ int rd_nobc_128(int r, int c_orig, int sub8) {
    return r * 128 + (c_orig ^ (r & 7)) * 16 + (sub8 ^ ((((r >> 3) ^ (r & 1)) & 1) * 8));
}
__device__ __forceinline__ int rd_nobc_256(int r, int c_orig, int sub8) {
    return r * 256 + (c_orig ^ (r & 7)) * 16 + (sub8 ^ ((((r >> 3) ^ (r & 1)) & 1) * 8));
}

// =========================================================================
// Family 1: v21_h4_256
// Uses [row][256] LDS so h=0 (+0) & h=1 (+128) fold into ds_read2_b64!
// Uses swap64_if -> single ds_write_b128 with 0 LDS bank conflicts!
// Supports WARPS_M x WARPS_N (e.g. 2x2 with MT=1, NT=2 for low VGPR Occ=3)!
// Prefetches W(k+1) before compute_w(k) when PREFETCH_W=true!
// =========================================================================
template <int M_TILES, int N_TILES, int WARPS_M, int WARPS_N, bool W_SLC, bool PREFETCH_W, int MIN_WG>
__global__ __launch_bounds__(WARPS_M * WARPS_N * 64, MIN_WG)
void v21_h4_256(
    const int8_t* __restrict__ A, const int8_t* __restrict__ W,
    const float* __restrict__ SA, const float* __restrict__ SW,
    int32_t* __restrict__ Partial, uint16_t* __restrict__ Out,
    int M, int N, int K, int GSK
) {
    constexpr int BM = WARPS_M * M_TILES * 16;
    constexpr int BN = WARPS_N * N_TILES * 16;
    constexpr int BLK_TH = WARPS_M * WARPS_N * 64;
    constexpr int W_ROWS_PER_ITER = BLK_TH / 16; // 16 for 4W, 8 for 2W
    constexpr int W_LOAD_ITERS = BN / W_ROWS_PER_ITER;
    constexpr int A_LOAD_ITERS = (BM + W_ROWS_PER_ITER - 1) / W_ROWS_PER_ITER;
    constexpr int SHARED_BYTES = (BN * 256 > BM * 256) ? (BN * 256) : (BM * 256);

    const int tid = threadIdx.x;
    const int wid = __builtin_hcu_readfirstlane(tid >> 6);
    const int wm = (WARPS_M == 1) ? 0 : (wid / WARPS_N);
    const int wn = (WARPS_M == 1) ? wid : (wid - wm * WARPS_N);
    const int lane = tid & 63;
    const int lane_id = lane & 15;
    const int kgrp = lane >> 4;
    const int gsk_id = blockIdx.y;
    const int cta_n0 = blockIdx.x * BN;
    const int warp_m0 = wm * (M_TILES * 16);
    const int warp_n0 = cta_n0 + wn * (N_TILES * 16);

    const int total_k256 = K >> 8;
    const int rem_k128 = (K >> 7) & 1;
    const int k_start = (gsk_id * total_k256) / GSK;
    const int k_end = ((gsk_id + 1) * total_k256) / GSK;

    __shared__ struct {
        alignas(16) int8_t buf[SHARED_BYTES];
    } s;
    int8_t* s_buf = s.buf;

    i32x4 acc[M_TILES][N_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) acc[mt][nt] = {0, 0, 0, 0};

    const int r_lane = tid >> 4;       // 0..15 (4W) or 0..7 (2W)
    const int c_lane = tid & 15;       // 0..15
    const int c_half = c_lane >> 3;    // 0..1
    const int c_in_128 = c_lane & 7;   // 0..7
    const int c_byte = c_lane * 16;

    const int valid_n = min(BN, N - cta_n0);
    const u32x4 rsrc_w = make_rsrc_bound(W + static_cast<int64_t>(cta_n0) * K, static_cast<uint32_t>(valid_n) * K);
    const u32x4 rsrc_a = make_rsrc_bound(A, static_cast<uint32_t>(M) * K);

    const int row_k_step = W_ROWS_PER_ITER * K;
    const int w_voff0 = r_lane * K + c_byte;
    const int lds_off0 = r_lane * 256 + c_half * 128 + (c_in_128 ^ (r_lane & 7)) * 16;
    const int row_lds_step = W_ROWS_PER_ITER * 256;

    const int a_rd_row0 = warp_m0 + lane_id;
    const int w_rd_row0 = wn * (N_TILES * 16) + lane_id;
    const int sub8 = (kgrp & 1) * 8;

    u32x4 ar[A_LOAD_ITERS];
    u32x4 wr[W_LOAD_ITERS];
    i32x2 af[M_TILES][8];

    auto wr_lds_flg = [&](int i) __attribute__((always_inline)) -> int {
        int r = r_lane + i * W_ROWS_PER_ITER;
        return ((r >> 3) ^ (r & 1)) & 1;
    };

    auto store_a_read_af = [&]() __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) {
            u32x4 v = swap64_if(ar[i], wr_lds_flg(i));
            *reinterpret_cast<u32x4*>(&s_buf[lds_off0 + i * row_lds_step]) = v;
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c_orig = (ks << 1) + (kgrp >> 1);
            int base = rd_nobc_256(a_rd_row0, c_orig, sub8);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                af[mt][ks]     = *reinterpret_cast<const i32x2*>(&s_buf[base + mt * 4096]);
                af[mt][4 + ks] = *reinterpret_cast<const i32x2*>(&s_buf[base + mt * 4096 + 128]);
            }
        }
        __syncthreads();
    };

    auto store_w_barrier = [&]() __attribute__((always_inline)) {
        if constexpr (W_LOAD_ITERS == 8) {
            wait_vmcnt<6>();
            *reinterpret_cast<u32x4*>(&s_buf[lds_off0 + 0 * row_lds_step]) = swap64_if(wr[0], wr_lds_flg(0));
            *reinterpret_cast<u32x4*>(&s_buf[lds_off0 + 1 * row_lds_step]) = swap64_if(wr[1], wr_lds_flg(1));
            wait_vmcnt<4>();
            *reinterpret_cast<u32x4*>(&s_buf[lds_off0 + 2 * row_lds_step]) = swap64_if(wr[2], wr_lds_flg(2));
            *reinterpret_cast<u32x4*>(&s_buf[lds_off0 + 3 * row_lds_step]) = swap64_if(wr[3], wr_lds_flg(3));
            wait_vmcnt<2>();
            *reinterpret_cast<u32x4*>(&s_buf[lds_off0 + 4 * row_lds_step]) = swap64_if(wr[4], wr_lds_flg(4));
            *reinterpret_cast<u32x4*>(&s_buf[lds_off0 + 5 * row_lds_step]) = swap64_if(wr[5], wr_lds_flg(5));
            wait_vmcnt<0>();
            *reinterpret_cast<u32x4*>(&s_buf[lds_off0 + 6 * row_lds_step]) = swap64_if(wr[6], wr_lds_flg(6));
            *reinterpret_cast<u32x4*>(&s_buf[lds_off0 + 7 * row_lds_step]) = swap64_if(wr[7], wr_lds_flg(7));
        } else if constexpr (W_LOAD_ITERS == 4) {
            wait_vmcnt<2>();
            *reinterpret_cast<u32x4*>(&s_buf[lds_off0 + 0 * row_lds_step]) = swap64_if(wr[0], wr_lds_flg(0));
            *reinterpret_cast<u32x4*>(&s_buf[lds_off0 + 1 * row_lds_step]) = swap64_if(wr[1], wr_lds_flg(1));
            wait_vmcnt<0>();
            *reinterpret_cast<u32x4*>(&s_buf[lds_off0 + 2 * row_lds_step]) = swap64_if(wr[2], wr_lds_flg(2));
            *reinterpret_cast<u32x4*>(&s_buf[lds_off0 + 3 * row_lds_step]) = swap64_if(wr[3], wr_lds_flg(3));
        } else {
            wait_vmcnt<0>();
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i)
                *reinterpret_cast<u32x4*>(&s_buf[lds_off0 + i * row_lds_step]) = swap64_if(wr[i], wr_lds_flg(i));
        }
        __syncthreads();
    };

    auto store_w_only_remain = [&](int remain_after) __attribute__((always_inline)) {
        // When W_LOAD_ITERS are stored before next loads, or with remain_after pending A loads
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i)
            *reinterpret_cast<u32x4*>(&s_buf[lds_off0 + i * row_lds_step]) = swap64_if(wr[i], wr_lds_flg(i));
        __syncthreads();
    };

    // Staggered compute: read h=0, read h=1 into registers via ds_read2_b64 (since +128 apart!)
    // Actually emit explicit staggered compute per half or batched 4!
    auto compute_w = [&]() __attribute__((always_inline)) {
        i32x2 wf0[4][N_TILES], wf1[4][N_TILES];
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c_orig = (ks << 1) + (kgrp >> 1);
            int base = rd_nobc_256(w_rd_row0, c_orig, sub8);
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                wf0[ks][nt] = *reinterpret_cast<const i32x2*>(&s_buf[base + nt * 4096]);
                wf1[ks][nt] = *reinterpret_cast<const i32x2*>(&s_buf[base + nt * 4096 + 128]);
            }
        }
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks)
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt)
                    acc[mt][nt] = HCU_MMAC_I8(wf0[ks][nt], af[mt][ks], acc[mt][nt]);
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks)
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt)
                    acc[mt][nt] = HCU_MMAC_I8(wf1[ks][nt], af[mt][4 + ks], acc[mt][nt]);
    };

    if (k_start < k_end) {
        int s_k0 = k_start * 256;
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, s_k0 + i * row_k_step, w_voff0);
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, s_k0 + i * row_k_step, w_voff0);
        wait_vmcnt<W_LOAD_ITERS>();
        store_a_read_af();
        store_w_barrier();

        for (int k_idx = k_start + 1; k_idx < k_end; ++k_idx) {
            int s_k = k_idx * 256;
            if constexpr (!PREFETCH_W) {
                #pragma unroll
                for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, s_k + i * row_k_step, w_voff0);
                compute_w();
                #pragma unroll
                for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, s_k + i * row_k_step, w_voff0);
                __syncthreads();
                wait_vmcnt<W_LOAD_ITERS>();
                store_a_read_af();
                store_w_barrier();
            } else {
                // PREFETCH_W: read wf0,wf1 FIRST (Wait! Can't overwrite wr until wf is read? wr is already in LDS!)
                // wr IS ALREADY CONSUMED into s_buf before compute_w! So wr[] VGPRs ARE FREE NOW!!
                // Issue BOTH ar AND wr BEFORE compute_w so W(k+1) overlaps ALL 16 MMACs!
                #pragma unroll
                for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, s_k + i * row_k_step, w_voff0);
                #pragma unroll
                for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, s_k + i * row_k_step, w_voff0);
                compute_w();
                __syncthreads();
                wait_vmcnt<W_LOAD_ITERS>();
                store_a_read_af();
                store_w_barrier();
            }
        }
        compute_w();
    }

    if (rem_k128 && (gsk_id == GSK - 1)) {
        __syncthreads();
        int s_k = total_k256 * 256;
        if (c_half == 0) {
            #pragma unroll
            for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, s_k + i * row_k_step, w_voff0);
            wait_vmcnt<0>();
            #pragma unroll
            for (int i = 0; i < A_LOAD_ITERS; ++i)
                *reinterpret_cast<u32x4*>(&s_buf[lds_off0 + i * row_lds_step]) = swap64_if(ar[i], wr_lds_flg(i));
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, s_k + i * row_k_step, w_voff0);
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c_orig = (ks << 1) + (kgrp >> 1);
            int base = rd_nobc_256(a_rd_row0, c_orig, sub8);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                af[mt][ks] = *reinterpret_cast<const i32x2*>(&s_buf[base + mt * 4096]);
        }
        __syncthreads();
        wait_vmcnt<0>();
        if (c_half == 0) store_w_only_remain(0);
        else __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c_orig = (ks << 1) + (kgrp >> 1);
            int base = rd_nobc_256(w_rd_row0, c_orig, sub8);
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                i32x2 wf = *reinterpret_cast<const i32x2*>(&s_buf[base + nt * 4096]);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) acc[mt][nt] = HCU_MMAC_I8(wf, af[mt][ks], acc[mt][nt]);
            }
        }
    }

    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        int n_col = warp_n0 + nt * 16 + lane_id;
        if (n_col < N) {
            float sw_val = (GSK == 1) ? SW[n_col] : 0.0f;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int m_row = warp_m0 + mt * 16 + kgrp + r * 4;
                    if (m_row < M) {
                        if (GSK == 1) Out[static_cast<int64_t>(m_row) * N + n_col] = f32_to_bf16_u16(static_cast<float>(acc[mt][nt][r]) * SA[m_row] * sw_val);
                        else Partial[(static_cast<int64_t>(gsk_id) * M + m_row) * N + n_col] = acc[mt][nt][r];
                    }
                }
        }
    }
}

// =========================================================================
// Family 2: v21_2buf_fast (BK=128, double-buf s_w[2] + DOUBLE or SINGLE s_a,
// single ds_write_b128 via swap64_if, batched wf, 0 vmcnt(0) drain!)
// =========================================================================
template <int M_TILES, int N_TILES, int WARPS_M, int WARPS_N, bool W_SLC, bool DBL_A, int MIN_WG>
__global__ __launch_bounds__(WARPS_M * WARPS_N * 64, MIN_WG)
void v21_2buf_fast(
    const int8_t* __restrict__ A, const int8_t* __restrict__ W,
    const float* __restrict__ SA, const float* __restrict__ SW,
    int32_t* __restrict__ Partial, uint16_t* __restrict__ Out,
    int M, int N, int K, int GSK
) {
    constexpr int BM = WARPS_M * M_TILES * 16;
    constexpr int BN = WARPS_N * N_TILES * 16;
    constexpr int BLK_TH = WARPS_M * WARPS_N * 64;
    constexpr int W_ROWS_PER_ITER = BLK_TH / 8; // 32 (4W), 24 (3W), 16 (2W)
    constexpr int W_LOAD_ITERS = BN / W_ROWS_PER_ITER;
    constexpr int A_LOAD_ITERS = (BM + W_ROWS_PER_ITER - 1) / W_ROWS_PER_ITER;
    constexpr int A_BUFS = DBL_A ? 2 : 1;

    const int tid = threadIdx.x;
    const int wid = __builtin_hcu_readfirstlane(tid >> 6);
    const int wm = (WARPS_M == 1) ? 0 : (wid / WARPS_N);
    const int wn = (WARPS_M == 1) ? wid : (wid - wm * WARPS_N);
    const int lane = tid & 63;
    const int lane_id = lane & 15;
    const int kgrp = lane >> 4;
    const int gsk_id = blockIdx.y;
    const int cta_n0 = blockIdx.x * BN;
    const int warp_m0 = wm * (M_TILES * 16);
    const int warp_n0 = cta_n0 + wn * (N_TILES * 16);

    const int total_bk = K >> 7;
    const int k_start = (gsk_id * total_bk) / GSK;
    const int k_end = ((gsk_id + 1) * total_bk) / GSK;

    __shared__ struct {
        alignas(16) int8_t w[2][BN * 128];
        alignas(16) int8_t a[A_BUFS][BM * 128];
    } s;

    i32x4 acc[M_TILES][N_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) acc[mt][nt] = {0, 0, 0, 0};

    const int r_lane = tid >> 3;
    const int c_lane = tid & 7;
    const int valid_n = min(BN, N - cta_n0);
    const u32x4 rsrc_w = make_rsrc_bound(W + static_cast<int64_t>(cta_n0) * K, static_cast<uint32_t>(valid_n) * K);
    const u32x4 rsrc_a = make_rsrc_bound(A, static_cast<uint32_t>(M) * K);

    const int row_k_step = W_ROWS_PER_ITER * K;
    const int w_voff0 = r_lane * K + c_lane * 16;
    const int lds_off0 = r_lane * 128 + (c_lane ^ (r_lane & 7)) * 16;
    const int row_lds_step = W_ROWS_PER_ITER * 128;

    const int a_rd_row0 = warp_m0 + lane_id;
    const int w_rd_row0 = wn * (N_TILES * 16) + lane_id;
    const int sub8 = (kgrp & 1) * 8;

    auto wr_lds_flg = [&](int i) __attribute__((always_inline)) -> int {
        int r = r_lane + i * W_ROWS_PER_ITER;
        return ((r >> 3) ^ (r & 1)) & 1;
    };

    auto issue = [&](int k_idx, u32x4 (&ar)[A_LOAD_ITERS], u32x4 (&wr)[W_LOAD_ITERS]) __attribute__((always_inline)) {
        int s_k = k_idx * 128;
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, s_k + i * row_k_step, w_voff0);
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, s_k + i * row_k_step, w_voff0);
    };
    auto store_a = [&](int abuf, const u32x4 (&ar)[A_LOAD_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM)
                *reinterpret_cast<u32x4*>(&s.a[abuf][lds_off0 + i * row_lds_step]) = swap64_if(ar[i], wr_lds_flg(i));
    };
    auto store_w = [&](int wbuf, const u32x4 (&wr)[W_LOAD_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i)
            *reinterpret_cast<u32x4*>(&s.w[wbuf][lds_off0 + i * row_lds_step]) = swap64_if(wr[i], wr_lds_flg(i));
    };

    auto compute = [&](int abuf, int wbuf) __attribute__((always_inline)) {
        i32x2 af[4][M_TILES], wf[4][N_TILES];
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c_orig = (ks << 1) + (kgrp >> 1);
            int abase = rd_nobc_128(a_rd_row0, c_orig, sub8);
            int wbase = rd_nobc_128(w_rd_row0, c_orig, sub8);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                af[ks][mt] = *reinterpret_cast<const i32x2*>(&s.a[abuf][abase + mt * 2048]);
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt)
                wf[ks][nt] = *reinterpret_cast<const i32x2*>(&s.w[wbuf][wbase + nt * 2048]);
        }
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks)
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt)
                    acc[mt][nt] = HCU_MMAC_I8(wf[ks][nt], af[ks][mt], acc[mt][nt]);
    };

    if (k_start < k_end) {
        u32x4 ar0[A_LOAD_ITERS], wr0[W_LOAD_ITERS];
        u32x4 ar1[A_LOAD_ITERS], wr1[W_LOAD_ITERS];
        issue(k_start, ar0, wr0);
        if (k_start + 1 < k_end) {
            issue(k_start + 1, ar1, wr1);
            wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>();
        } else {
            wait_vmcnt<0>();
        }
        store_a(0, ar0);
        store_w(0, wr0);
        __syncthreads();

        int k = k_start;
        if constexpr (DBL_A) {
            for (; k + 3 < k_end; k += 2) {
                issue(k + 2, ar0, wr0);
                compute(0, 0);
                wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>();
                store_a(1, ar1);
                store_w(1, wr1);
                __syncthreads();

                issue(k + 3, ar1, wr1);
                compute(1, 1);
                wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>();
                store_a(0, ar0);
                store_w(0, wr0);
                __syncthreads();
            }
            if (k + 1 < k_end) {
                if (k + 2 < k_end) issue(k + 2, ar0, wr0);
                compute(0, 0);
                if (k + 2 < k_end) wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>();
                else wait_vmcnt<0>();
                store_a(1, ar1);
                store_w(1, wr1);
                __syncthreads();
                compute(1, 1);
                if (k + 2 < k_end) {
                    wait_vmcnt<0>();
                    store_a(0, ar0);
                    store_w(0, wr0);
                    __syncthreads();
                    compute(0, 0);
                }
            } else {
                compute(0, 0);
            }
        } else {
            // Single-buffered s_a[0]: compute(0, wbuf) finishes reading s_a[0] before barrier, then write s_a[0] for next!
            for (; k + 3 < k_end; k += 2) {
                issue(k + 2, ar0, wr0);
                compute(0, 0);
                wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>();
                store_w(1, wr1);
                __syncthreads();
                store_a(0, ar1);
                __syncthreads();

                issue(k + 3, ar1, wr1);
                compute(0, 1);
                wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>();
                store_w(0, wr0);
                __syncthreads();
                store_a(0, ar0);
                __syncthreads();
            }
            if (k + 1 < k_end) {
                if (k + 2 < k_end) issue(k + 2, ar0, wr0);
                compute(0, 0);
                if (k + 2 < k_end) wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>();
                else wait_vmcnt<0>();
                store_w(1, wr1);
                __syncthreads();
                store_a(0, ar1);
                __syncthreads();
                compute(0, 1);
                if (k + 2 < k_end) {
                    wait_vmcnt<0>();
                    store_w(0, wr0);
                    __syncthreads();
                    store_a(0, ar0);
                    __syncthreads();
                    compute(0, 0);
                }
            } else {
                compute(0, 0);
            }
        }
    }

    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        int n_col = warp_n0 + nt * 16 + lane_id;
        if (n_col < N) {
            float sw_val = (GSK == 1) ? SW[n_col] : 0.0f;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int m_row = warp_m0 + mt * 16 + kgrp + r * 4;
                    if (m_row < M) {
                        if (GSK == 1) Out[static_cast<int64_t>(m_row) * N + n_col] = f32_to_bf16_u16(static_cast<float>(acc[mt][nt][r]) * SA[m_row] * sw_val);
                        else Partial[(static_cast<int64_t>(gsk_id) * M + m_row) * N + n_col] = acc[mt][nt][r];
                    }
                }
        }
    }
}

// =========================================================================
// Family 3: v21_coopk (In-CTA K-split across WARPS_K warps -> ZERO Stage-2!)
// Each iter processes BK_TOT = WARPS_K * 64 = 256 (for WK=4, BN=16) or 256 (WK=2, BK_SUB=128, BN=32).
// Let's specialize cleanly for WK=2, BK_SUB=128 (BK_TOT=256) and WK=4, BK_SUB=64 (BK_TOT=256)!
// =========================================================================
template <int M_TILES, int N_TILES, int WARPS_K, bool W_SLC, int MIN_WG>
__global__ __launch_bounds__(WARPS_K * 64, MIN_WG)
void v21_coopk(
    const int8_t* __restrict__ A, const int8_t* __restrict__ W,
    const float* __restrict__ SA, const float* __restrict__ SW,
    uint16_t* __restrict__ Out,
    int M, int N, int K
) {
    static_assert(WARPS_K == 2 || WARPS_K == 4);
    constexpr int BK_TOT = 256;
    constexpr int BK_SUB = BK_TOT / WARPS_K; // 128 or 64
    constexpr int BM = M_TILES * 16;
    constexpr int BN = N_TILES * 16;
    constexpr int BLK_TH = WARPS_K * 64;
    constexpr int W_ROWS_PER_ITER = BLK_TH / 16; // 16 for 4W, 8 for 2W
    constexpr int W_LOAD_ITERS = BN / W_ROWS_PER_ITER; // 1 for BN=16 WK=4; 4 for BN=32 WK=2
    constexpr int A_LOAD_ITERS = BM / W_ROWS_PER_ITER; // 2 for BM=32 WK=4; 4 for BM=32 WK=2
    constexpr int KS_SUB = BK_SUB / 32; // 4 for WK=2, 2 for WK=4

    const int tid = threadIdx.x;
    const int wk = __builtin_hcu_readfirstlane(tid >> 6);
    const int lane = tid & 63;
    const int lane_id = lane & 15;
    const int kgrp = lane >> 4;
    const int cta_n0 = blockIdx.x * BN;

    __shared__ struct {
        alignas(16) int8_t w[2][BN * BK_TOT];
        alignas(16) int8_t a[2][BM * BK_TOT];
    } s;

    i32x4 acc[M_TILES][N_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) acc[mt][nt] = {0, 0, 0, 0};

    const int r_lane = tid >> 4;
    const int c_lane = tid & 15;
    const int c_half = c_lane >> 3;
    const int c_in_128 = c_lane & 7;
    const int valid_n = min(BN, N - cta_n0);
    const u32x4 rsrc_w = make_rsrc_bound(W + static_cast<int64_t>(cta_n0) * K, static_cast<uint32_t>(valid_n) * K);
    const u32x4 rsrc_a = make_rsrc_bound(A, static_cast<uint32_t>(M) * K);

    const int row_k_step = W_ROWS_PER_ITER * K;
    const int w_voff0 = r_lane * K + c_lane * 16;
    const int lds_off0 = r_lane * 256 + c_half * 128 + (c_in_128 ^ (r_lane & 7)) * 16;
    const int row_lds_step = W_ROWS_PER_ITER * 256;
    const int sub8 = (kgrp & 1) * 8;
    const int total_bk = K >> 8;

    auto wr_lds_flg = [&](int i) __attribute__((always_inline)) -> int {
        int r = r_lane + i * W_ROWS_PER_ITER;
        return ((r >> 3) ^ (r & 1)) & 1;
    };
    auto issue = [&](int k_idx, u32x4 (&ar)[A_LOAD_ITERS], u32x4 (&wr)[W_LOAD_ITERS]) __attribute__((always_inline)) {
        int s_k = k_idx * 256;
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, s_k + i * row_k_step, w_voff0);
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, s_k + i * row_k_step, w_voff0);
    };
    auto store = [&](int buf, const u32x4 (&ar)[A_LOAD_ITERS], const u32x4 (&wr)[W_LOAD_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            *reinterpret_cast<u32x4*>(&s.a[buf][lds_off0 + i * row_lds_step]) = swap64_if(ar[i], wr_lds_flg(i));
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i)
            *reinterpret_cast<u32x4*>(&s.w[buf][lds_off0 + i * row_lds_step]) = swap64_if(wr[i], wr_lds_flg(i));
    };
    auto compute = [&](int buf) __attribute__((always_inline)) {
        i32x2 af[KS_SUB][M_TILES], wf[KS_SUB][N_TILES];
        const int c_off_wk = wk * (KS_SUB << 1); // 0,4 or 0,2,4,6
        #pragma unroll
        for (int ks = 0; ks < KS_SUB; ++ks) {
            int c_tot = c_off_wk + (ks << 1) + (kgrp >> 1);
            int half_off = (c_tot >> 3) * 128;
            int c_orig = c_tot & 7;
            int abase = rd_nobc_256(lane_id, c_orig, sub8) + half_off;
            int wbase = abase;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                af[ks][mt] = *reinterpret_cast<const i32x2*>(&s.a[buf][abase + mt * 4096]);
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt)
                wf[ks][nt] = *reinterpret_cast<const i32x2*>(&s.w[buf][wbase + nt * 4096]);
        }
        #pragma unroll
        for (int ks = 0; ks < KS_SUB; ++ks)
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt)
                    acc[mt][nt] = HCU_MMAC_I8(wf[ks][nt], af[ks][mt], acc[mt][nt]);
    };

    if (total_bk > 0) {
        u32x4 ar0[A_LOAD_ITERS], wr0[W_LOAD_ITERS];
        u32x4 ar1[A_LOAD_ITERS], wr1[W_LOAD_ITERS];
        issue(0, ar0, wr0);
        if (total_bk > 1) {
            issue(1, ar1, wr1);
            wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>();
        } else wait_vmcnt<0>();
        store(0, ar0, wr0);
        __syncthreads();
        int k = 0;
        for (; k + 3 < total_bk; k += 2) {
            issue(k + 2, ar0, wr0);
            compute(0);
            wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>();
            store(1, ar1, wr1);
            __syncthreads();
            issue(k + 3, ar1, wr1);
            compute(1);
            wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>();
            store(0, ar0, wr0);
            __syncthreads();
        }
        if (k + 1 < total_bk) {
            if (k + 2 < total_bk) issue(k + 2, ar0, wr0);
            compute(0);
            if (k + 2 < total_bk) wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>();
            else wait_vmcnt<0>();
            store(1, ar1, wr1);
            __syncthreads();
            compute(1);
            if (k + 2 < total_bk) {
                wait_vmcnt<0>();
                store(0, ar0, wr0);
                __syncthreads();
                compute(0);
            }
        } else {
            compute(0);
        }
    }

    // In-CTA reduction across WARPS_K via LDS s.a[0][wk][BM * BN] (at most 4*32*32*4 = 16KB!)
    __syncthreads();
    int32_t* s_red = reinterpret_cast<int32_t*>(&s.w[0][0]);
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        int ln = nt * 16 + lane_id;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int m_row = mt * 16 + kgrp + r * 4;
                s_red[(wk * BM + m_row) * BN + ln] = acc[mt][nt][r];
            }
    }
    __syncthreads();
    const int tot_elems = BM * BN;
    for (int idx = tid; idx < tot_elems; idx += BLK_TH) {
        int m_row = idx / BN;
        int ln = idx - m_row * BN;
        int n_col = cta_n0 + ln;
        if (m_row < M && n_col < N) {
            int32_t tot = 0;
            #pragma unroll
            for (int w = 0; w < WARPS_K; ++w) tot += s_red[(w * BM + m_row) * BN + ln];
            Out[static_cast<int64_t>(m_row) * N + n_col] = f32_to_bf16_u16(static_cast<float>(tot) * SA[m_row] * SW[n_col]);
        }
    }
}

template <int GSK, int RED_TH>
__global__ __launch_bounds__(RED_TH)
void v21_reduce(
    const int32_t* __restrict__ Partial, const float* __restrict__ SA, const float* __restrict__ SW,
    uint16_t* __restrict__ Out, int M, int N
) {
    int idx4 = (blockIdx.x * RED_TH + threadIdx.x) * 4;
    int total = M * N;
    if (idx4 + 3 < total && (N & 3) == 0) {
        int m = idx4 / N;
        int n = idx4 - m * N;
        i32x4 sum = {0, 0, 0, 0};
        #pragma unroll
        for (int g = 0; g < GSK; ++g) {
            i32x4 p = *reinterpret_cast<const i32x4*>(&Partial[(static_cast<int64_t>(g) * M + m) * N + n]);
            sum[0] += p[0]; sum[1] += p[1]; sum[2] += p[2]; sum[3] += p[3];
        }
        float sa_v = SA[m];
        const float* swp = SW + n;
        uint16_t out4[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) out4[i] = f32_to_bf16_u16(static_cast<float>(sum[i]) * sa_v * swp[i]);
        *reinterpret_cast<uint64_t*>(&Out[idx4]) = *reinterpret_cast<const uint64_t*>(out4);
    } else {
        for (int i = 0; i < 4; ++i) {
            int idx = idx4 + i;
            if (idx < total) {
                int m = idx / N; int n = idx - m * N;
                int32_t tot = 0;
                for (int g = 0; g < GSK; ++g) tot += Partial[(static_cast<int64_t>(g) * M + m) * N + n];
                Out[idx] = f32_to_bf16_u16(static_cast<float>(tot) * SA[m] * SW[n]);
            }
        }
    }
}

template <int RED_TH>
static void launch_red(hipStream_t st, const int32_t* Partial, const float* SA, const float* SW, uint16_t* Out, int M, int N, int GSK) {
    if (GSK <= 1) return;
    int blocks = ((M * N + 3) / 4 + RED_TH - 1) / RED_TH;
    if (GSK == 2) v21_reduce<2, RED_TH><<<blocks, RED_TH, 0, st>>>(Partial, SA, SW, Out, M, N);
    else if (GSK == 3) v21_reduce<3, RED_TH><<<blocks, RED_TH, 0, st>>>(Partial, SA, SW, Out, M, N);
    else if (GSK == 4) v21_reduce<4, RED_TH><<<blocks, RED_TH, 0, st>>>(Partial, SA, SW, Out, M, N);
}

extern "C" {

#define DEF_H4(TAG, MT, NT, WM, WN, SLC, PF) \
void launch_##TAG(hipStream_t st, const int8_t* A, const int8_t* W, const float* SA, const float* SW, \
                  int32_t* Partial, uint16_t* Out, int M, int N, int K, int GSK) { \
    constexpr int BN = (WN) * (NT) * 16; \
    dim3 g((N + BN - 1) / BN, GSK, 1); \
    v21_h4_256<MT, NT, WM, WN, SLC, PF, 1><<<g, (WM)*(WN)*64, 0, st>>>(A, W, SA, SW, Partial, Out, M, N, K, GSK); \
    launch_red<64>(st, Partial, SA, SW, Out, M, N, GSK); \
}

#define DEF_2B(TAG, MT, NT, WM, WN, SLC, DA) \
void launch_##TAG(hipStream_t st, const int8_t* A, const int8_t* W, const float* SA, const float* SW, \
                  int32_t* Partial, uint16_t* Out, int M, int N, int K, int GSK) { \
    constexpr int BN = (WN) * (NT) * 16; \
    dim3 g((N + BN - 1) / BN, GSK, 1); \
    v21_2buf_fast<MT, NT, WM, WN, SLC, DA, 1><<<g, (WM)*(WN)*64, 0, st>>>(A, W, SA, SW, Partial, Out, M, N, K, GSK); \
    launch_red<64>(st, Partial, SA, SW, Out, M, N, GSK); \
}

#define DEF_CK(TAG, MT, NT, WK, SLC) \
void launch_##TAG(hipStream_t st, const int8_t* A, const int8_t* W, const float* SA, const float* SW, \
                  int32_t* Partial, uint16_t* Out, int M, int N, int K, int GSK) { \
    (void)Partial; (void)GSK; \
    constexpr int BN = (NT) * 16; \
    dim3 g((N + BN - 1) / BN, 1, 1); \
    v21_coopk<MT, NT, WK, SLC, 1><<<g, (WK)*64, 0, st>>>(A, W, SA, SW, Out, M, N, K); \
}

// H4 (BK=256) with Triton 2x2 geometry (MT=1 NT=2 WM=2 WN=2 -> BN=64 BM=32!)
DEF_H4(h4_2x2_64_s0_p0, 1, 2, 2, 2, false, false)
DEF_H4(h4_2x2_64_s0_p1, 1, 2, 2, 2, false, true)
DEF_H4(h4_2x2_64_s1_p1, 1, 2, 2, 2, true,  true)
DEF_H4(h4_2x2_128_p1,   1, 4, 2, 2, false, true)
DEF_H4(h4_1x4_64_p1,    2, 1, 1, 4, true,  true)
// MT=1 specialized (M<=16)
DEF_H4(h4_m16_64_s0,    1, 2, 1, 2, false, true)
DEF_H4(h4_m16_64_4w,    1, 1, 1, 4, false, true)
DEF_H4(h4_m16_128_4w,   1, 2, 1, 4, false, true)

// 2BUF (BK=128) with Occ=3..4!
DEF_2B(2b_2x2_64_sa1,   1, 2, 2, 2, true,  false)
DEF_2B(2b_2x2_64_sa1_0, 1, 2, 2, 2, false, false)
DEF_2B(2b_2x2_32_sa2,   1, 1, 2, 2, true,  true)
DEF_2B(2b_2x2_32_sa2_0, 1, 1, 2, 2, false, true)
DEF_2B(2b_1x2_32_sa2,   2, 1, 1, 2, true,  true)
DEF_2B(2b_1x3_48_sa2,   2, 1, 1, 3, true,  true)
DEF_2B(2b_1x2_16_sa2,   2, 1, 1, 1, true,  true)

// In-CTA CoopK (GSK=1 only!)
DEF_CK(ck_16_wk4,       2, 1, 4, true)
DEF_CK(ck_16_wk4_s0,    2, 1, 4, false)
DEF_CK(ck_32_wk2,       2, 2, 2, true)
}
'''

SYMS = [
    "h4_2x2_64_s0_p0", "h4_2x2_64_s0_p1", "h4_2x2_64_s1_p1", "h4_2x2_128_p1", "h4_1x4_64_p1",
    "h4_m16_64_s0", "h4_m16_64_4w", "h4_m16_128_4w",
    "2b_2x2_64_sa1", "2b_2x2_64_sa1_0", "2b_2x2_32_sa2", "2b_2x2_32_sa2_0",
    "2b_1x2_32_sa2", "2b_1x3_48_sa2", "2b_1x2_16_sa2",
    "ck_16_wk4", "ck_16_wk4_s0", "ck_32_wk2",
]

def build():
    out = Path("/tmp/proto13.so")
    src = Path("/tmp/proto13.hip")
    src.write_text(HIP_SRC)
    cmd = [
        "/opt/dtk/bin/hipcc", "-std=c++17", "-O3", "-shared", "-fPIC",
        "--offload-arch=gfx938", "-mcode-object-version=6", "-D_GLIBCXX_USE_CXX11_ABI=1",
        "-Rpass-analysis=kernel-resource-usage",
        str(src), "-o", str(out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    cur = None; info = {}
    for line in res.stderr.splitlines():
        if "Function Name:" in line:
            cur = line.split("Function Name:", 1)[1].split(" ")[1][:56]; info[cur] = {}
        elif cur:
            for k in ("VGPRs", "VGPRs Spill", "LDS Size", "Occupancy"):
                s = line.strip()
                if s.startswith(k + ":"): info[cur][k] = s.split(":", 1)[1].split("[")[0].strip()
    print("=== Resource Usage ===")
    for fn, d in info.items():
        if "v21_" in fn and "reduce" not in fn:
            print(f"{fn:56s} -> {d}")
    lib = ctypes.CDLL(str(out))
    for sym in SYMS:
        fn = getattr(lib, "launch_" + sym)
        fn.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
    return lib

def bench_graph(fn, n_calls, n_warmup=5, n_iters=30):
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st): fn()
    st.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=st): fn()
    st.synchronize()
    with torch.cuda.stream(st):
        for _ in range(n_warmup): g.replay()
    st.synchronize()
    ss = [torch.cuda.Event(enable_timing=True) for _ in range(n_iters)]
    ee = [torch.cuda.Event(enable_timing=True) for _ in range(n_iters)]
    with torch.cuda.stream(st):
        for i in range(n_iters): ss[i].record(st); g.replay(); ee[i].record(st)
    st.synchronize()
    med = float(np.median([s.elapsed_time(e) * 1000.0 / n_calls for s, e in zip(ss, ee)]))
    g.reset(); del g, ss, ee
    return med

def main():
    lib = build()
    partial = torch.empty((8, 64, 36864), device="cuda", dtype=torch.int32)
    stp = torch.cuda.current_stream().cuda_stream

    print("\n=== V21 Parity Check (M=12 & M=30) ===")
    for pm in [12, 30]:
        for (pn, pk) in [(1792, 5120), (4096, 1280)]:
            pa = torch.randint(-64, 65, (pm, pk), device="cuda", dtype=torch.int8)
            pw = torch.randint(-64, 65, (pn, pk), device="cuda", dtype=torch.int8)
            psa = torch.rand((pm,), device="cuda", dtype=torch.float32) * 0.05 + 0.01
            psw = torch.rand((pn,), device="cuda", dtype=torch.float32) * 0.05 + 0.01
            pref = ((pa.float() @ pw.t().float()) * psa[:, None] * psw[None, :]).to(torch.bfloat16)
            pout = torch.empty((pm, pn), device="cuda", dtype=torch.bfloat16)
            for sym in SYMS:
                if "m16" in sym and pm > 16: continue
                if "ck_" in sym: gsks = [1]
                elif pn >= 16384: gsks = [1]
                else: gsks = [1, 3]
                for g in gsks:
                    pout.zero_()
                    getattr(lib, "launch_" + sym)(stp, pa.data_ptr(), pw.data_ptr(), psa.data_ptr(), psw.data_ptr(),
                                                  partial.data_ptr(), pout.data_ptr(), pm, pn, pk, g)
                    torch.cuda.synchronize()
                    diff = (pout.float() - pref.float()).abs().max().item()
                    assert diff <= 0.125, f"FAIL {sym} M={pm} g={g} ({pn},{pk}) diff={diff}"
            del pa, pw, psa, psw, pref, pout
    torch.cuda.empty_cache()
    print("Parity PASSED across ALL V21 variants!", flush=True)

    for M in [30, 12]:
        print(f"\n=== Cold-L2 HIP Graph Benchmark (M={M}) ===")
        shapes = [
            ("Q/KV-A",       1792,   5120, [1, 2, 3]),
            ("WQ-B",        32768,   1280, [1]),
            ("WO-B",         5120,   8192, [1, 2, 3]),
            ("SharedGateUp", 4608,   5120, [1, 2, 3]),
            ("SharedDown",   5120,   2304, [1, 2]),
            ("IndexerWQB",   4096,   1280, [1, 2]),
            ("EngramWKV",   25600,   6144, [1]),
            ("WQ-B_16k",    16384,   1536, [1]),
            ("LMHead",     129280,   5120, [1]),
        ]
        for label, n, k, gsks in shapes:
            wb = n * k
            nr = 1 if wb >= 64 * 1024 * 1024 else max(2, (32 * 1024 * 1024 + wb - 1) // wb)
            ws = [torch.randint(-8, 9, (n, k), device="cuda", dtype=torch.int8) for _ in range(nr)]
            sws = [torch.ones((n,), device="cuda", dtype=torch.float32) * 0.01 for _ in range(nr)]
            a = torch.randint(-8, 9, (M, k), device="cuda", dtype=torch.int8)
            sa = torch.ones((M,), device="cuda", dtype=torch.float32) * 0.01
            out = torch.empty((M, n), device="cuda", dtype=torch.bfloat16)
            wps = [w.data_ptr() for w in ws]; swps = [s.data_ptr() for s in sws]
            ap, sap, pp, op = a.data_ptr(), sa.data_ptr(), partial.data_ptr(), out.data_ptr()
            res = []
            for sym in SYMS:
                if M <= 16:
                    if not ("m16" in sym): continue
                else:
                    if "m16" in sym: continue
                if n >= 16384 and ("32_" in sym or "16_" in sym or "48_" in sym): continue
                for g in gsks:
                    if "ck_" in sym and g > 1: continue
                    if g > 1 and ("128_" in sym): continue
                    fn = getattr(lib, "launch_" + sym)
                    def run_one(fn=fn, g=g):
                        s = torch.cuda.current_stream().cuda_stream
                        for idx in range(nr):
                            fn(s, ap, wps[idx], sap, swps[idx], pp, op, M, n, k, g)
                    t = bench_graph(run_one, nr, 4, 20)
                    res.append((t, f"{sym}_g{g}"))
            res.sort()
            print(f"{label:12s} ({n:6d},{k:4d}): " + " | ".join(f"{nm}:{t:.2f}us" for t, nm in res[:5]), flush=True)
            del ws, sws, a, sa, out
            torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
