#!/usr/bin/env python3
"""Proto v17:
1) v25_h4_ck: Single-buffer BK=256 In-CTA Split-K (8..12KB LDS -> Occ=4, ZERO Stage-2!):
   - 2x1x2 (BM=32, BN=32 or 48, WK=2, WM=2)
   - 1x1x4 (BM=32, BN=16 or 32 or 48, WK=4, 64K/warp -> 8 VGPRs af!)
2) v25_h4_256_midpf: ds_read2_b64 (g=0,1) + mid-compute wr prefetch + epi_x4!
3) M=48 fast configs (h4_m48_32 / ck_m48 / h4_m48_64_g1_g2_g3)!
4) Measure lightop.fuse_silu_mul_clamp_quant([1, M, 4608]) standalone!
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
    else if constexpr (REMAIN == 6) asm volatile("s_waitcnt vmcnt(6)\n\t" ::: "memory");
    else asm volatile("s_waitcnt vmcnt(%0)\n\t" :: "i"(REMAIN) : "memory");
}

__device__ __forceinline__ int rd_nobc_256(int r, int c_orig, int sub8) {
    return r * 256 + (c_orig ^ (r & 7)) * 16 + (sub8 ^ ((((r >> 3) ^ (r & 1)) & 1) * 8));
}

// =========================================================================
// Kernel 1: v25_h4_ck (Single-buffer BK=256 In-CTA Split-K across WARPS_K warps!)
// WARPS_M * WARPS_K warps total (WARPS_N = 1).
// For WK=2: each warp does 128B half (ks=0..3). For WK=4: each warp does 64B quarter (ks=0..1).
// LDS = max(BM*256, BN*256) = 8KB..12KB -> Occ=4! ZERO Stage-2!
// =========================================================================
template <int M_TILES, int N_TILES, int WARPS_M, int WARPS_K, bool W_SLC, int PREFETCH, int MIN_WG>
__global__ __launch_bounds__(WARPS_M * WARPS_K * 64, MIN_WG)
void v25_h4_ck(
    const int8_t* __restrict__ A, const int8_t* __restrict__ W,
    const float* __restrict__ SA, const float* __restrict__ SW,
    uint16_t* __restrict__ Out, int M, int N, int K
) {
    static_assert(WARPS_K == 2 || WARPS_K == 4);
    constexpr int BM = WARPS_M * M_TILES * 16;
    constexpr int BN = N_TILES * 16;
    constexpr int BLK_TH = WARPS_M * WARPS_K * 64;
    constexpr int W_ROWS_PER_ITER = BLK_TH / 16;
    constexpr int W_LOAD_ITERS = (BN + W_ROWS_PER_ITER - 1) / W_ROWS_PER_ITER;
    constexpr int A_LOAD_ITERS = (BM + W_ROWS_PER_ITER - 1) / W_ROWS_PER_ITER;
    constexpr int SHARED_BYTES = (BN * 256 > BM * 256) ? (BN * 256) : (BM * 256);
    constexpr int KS_SUB = 8 / WARPS_K; // 4 (WK=2) or 2 (WK=4)

    const int tid = threadIdx.x;
    const int wid = __builtin_hcu_readfirstlane(tid >> 6);
    const int wm = (WARPS_M == 1) ? 0 : (wid / WARPS_K);
    const int wk = (WARPS_M == 1) ? wid : (wid - wm * WARPS_K);
    const int lane = tid & 63, lane_id = lane & 15, kgrp = lane >> 4;
    const int cta_n0 = blockIdx.x * BN;
    const int warp_m0 = wm * (M_TILES * 16);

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

    const int row_k_step = W_ROWS_PER_ITER * K;
    const int w_voff0 = r_lane * K + c_lane * 16;
    const int lds_off0 = r_lane * 256 + c_half * 128 + (c_in_128 ^ (r_lane & 7)) * 16;
    const int row_lds_step = W_ROWS_PER_ITER * 256;
    const int a_rd_row0 = warp_m0 + lane_id;
    const int sub8 = (kgrp & 1) * 8;

    u32x4 ar[A_LOAD_ITERS], wr[W_LOAD_ITERS];
    i32x2 af[M_TILES][KS_SUB];

    auto wr_lds_flg = [&](int i) __attribute__((always_inline)) -> int {
        int r = r_lane + i * W_ROWS_PER_ITER;
        return ((r >> 3) ^ (r & 1)) & 1;
    };
    auto wr_lds_off = [&](int i) __attribute__((always_inline)) -> int {
        if constexpr (W_ROWS_PER_ITER % 8 == 0) return lds_off0 + i * row_lds_step;
        int r = r_lane + i * W_ROWS_PER_ITER;
        return r * 256 + c_half * 128 + (c_in_128 ^ (r & 7)) * 16;
    };

    auto store_a_read_af = [&]() __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM)
                *reinterpret_cast<u32x4*>(&s_buf[wr_lds_off(i)]) = swap64_if(ar[i], wr_lds_flg(i));
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < KS_SUB; ++ks) {
            int c_tot = wk * (KS_SUB << 1) + (ks << 1) + (kgrp >> 1);
            int half_off = (c_tot >> 3) * 128;
            int base = rd_nobc_256(a_rd_row0, c_tot & 7, sub8) + half_off;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                af[mt][ks] = *reinterpret_cast<const i32x2*>(&s_buf[base + mt * 4096]);
        }
        __syncthreads();
    };
    auto store_w_barrier = [&]() __attribute__((always_inline)) {
        if constexpr (W_LOAD_ITERS == 4) {
            wait_vmcnt<2>();
            *reinterpret_cast<u32x4*>(&s_buf[wr_lds_off(0)]) = swap64_if(wr[0], wr_lds_flg(0));
            *reinterpret_cast<u32x4*>(&s_buf[wr_lds_off(1)]) = swap64_if(wr[1], wr_lds_flg(1));
            wait_vmcnt<0>();
            *reinterpret_cast<u32x4*>(&s_buf[wr_lds_off(2)]) = swap64_if(wr[2], wr_lds_flg(2));
            *reinterpret_cast<u32x4*>(&s_buf[wr_lds_off(3)]) = swap64_if(wr[3], wr_lds_flg(3));
        } else {
            wait_vmcnt<0>();
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i)
                if (BN % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BN)
                    *reinterpret_cast<u32x4*>(&s_buf[wr_lds_off(i)]) = swap64_if(wr[i], wr_lds_flg(i));
        }
        __syncthreads();
    };
    auto compute_w = [&]() __attribute__((always_inline)) {
        i32x2 wf[KS_SUB][N_TILES];
        #pragma unroll
        for (int ks = 0; ks < KS_SUB; ++ks) {
            int c_tot = wk * (KS_SUB << 1) + (ks << 1) + (kgrp >> 1);
            int half_off = (c_tot >> 3) * 128;
            int base = rd_nobc_256(lane_id, c_tot & 7, sub8) + half_off;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt)
                wf[ks][nt] = *reinterpret_cast<const i32x2*>(&s_buf[base + nt * 4096]);
        }
        #pragma unroll
        for (int ks = 0; ks < KS_SUB; ++ks)
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt)
                    acc[mt][nt] = HCU_MMAC_I8(wf[ks][nt], af[mt][ks], acc[mt][nt]);
    };

    const int total_k256 = K >> 8;
    const int rem_k128 = (K >> 7) & 1;
    if (total_k256 > 0) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, i * row_k_step, w_voff0);
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, i * row_k_step, w_voff0);
        wait_vmcnt<W_LOAD_ITERS>();
        store_a_read_af();
        store_w_barrier();
        for (int k_idx = 1; k_idx < total_k256; ++k_idx) {
            int s_k = k_idx * 256;
            #pragma unroll
            for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, s_k + i * row_k_step, w_voff0);
            if constexpr (PREFETCH == 1) {
                #pragma unroll
                for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, s_k + i * row_k_step, w_voff0);
                compute_w();
            } else {
                compute_w();
                #pragma unroll
                for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, s_k + i * row_k_step, w_voff0);
            }
            __syncthreads();
            wait_vmcnt<W_LOAD_ITERS>();
            store_a_read_af();
            store_w_barrier();
        }
        compute_w();
    }
    if (rem_k128) {
        __syncthreads();
        int s_k = total_k256 * 256;
        if (c_half == 0) {
            #pragma unroll
            for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, s_k + i * row_k_step, w_voff0);
            wait_vmcnt<0>();
            #pragma unroll
            for (int i = 0; i < A_LOAD_ITERS; ++i)
                if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM)
                    *reinterpret_cast<u32x4*>(&s_buf[wr_lds_off(i)]) = swap64_if(ar[i], wr_lds_flg(i));
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, s_k + i * row_k_step, w_voff0);
        }
        __syncthreads();
        if (wk < 2) {
            #pragma unroll
            for (int ks = 0; ks < KS_SUB; ++ks) {
                int c_orig = wk * (KS_SUB << 1) + (ks << 1) + (kgrp >> 1);
                int base = rd_nobc_256(a_rd_row0, c_orig, sub8);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt)
                    af[mt][ks] = *reinterpret_cast<const i32x2*>(&s_buf[base + mt * 4096]);
            }
        }
        __syncthreads();
        wait_vmcnt<0>();
        if (c_half == 0) {
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i)
                if (BN % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BN)
                    *reinterpret_cast<u32x4*>(&s_buf[wr_lds_off(i)]) = swap64_if(wr[i], wr_lds_flg(i));
        }
        __syncthreads();
        if (wk < 2) {
            #pragma unroll
            for (int ks = 0; ks < KS_SUB; ++ks) {
                int c_orig = wk * (KS_SUB << 1) + (ks << 1) + (kgrp >> 1);
                int base = rd_nobc_256(lane_id, c_orig, sub8);
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    i32x2 wf = *reinterpret_cast<const i32x2*>(&s_buf[base + nt * 4096]);
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) acc[mt][nt] = HCU_MMAC_I8(wf, af[mt][ks], acc[mt][nt]);
                }
            }
        }
    }

    // In-CTA K-reduction across WARPS_K using s_buf (process per-wm slice or full if fits!)
    int32_t* s_red = reinterpret_cast<int32_t*>(s_buf);
    constexpr int TILE_PER_PASS = (WARPS_K * BM * BN * 4 <= SHARED_BYTES) ? M_TILES : 1;
    // Notice for BM=32, BN=16, WK=4: 4*32*16*4 = 8192 <= 8192 (full!)
    // For BM=32, BN=32, WK=2: 2*32*32*4 = 8192 <= 8192 (full!)
    // For BM=32, BN=48, WK=2: 2*32*48*4 = 12288 <= 12288 (full!)
    // For BM=32, BN=32, WK=4: 4*16*32*4 = 8192 <= 8192 (mt=0, then mt=1!)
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
                for (int r = 0; r < 4; ++r) {
                    int mr = (WARPS_M > 1 ? (wm * 16) : (mt_off * 16)) + kgrp + r * 4;
                    s_red[((wk * (TILE_PER_PASS == M_TILES ? BM : 16)) + mr) * BN + ln] = acc[mt][nt][r];
                }
            }
        }
        __syncthreads();
        const int slice_rows = (TILE_PER_PASS == M_TILES) ? BM : 16;
        const int tot_elems = slice_rows * BN;
        for (int idx = tid; idx < tot_elems; idx += BLK_TH) {
            int mr = idx / BN, ln = idx - mr * BN;
            int m_row = (TILE_PER_PASS == M_TILES ? 0 : mt_base * 16) + mr;
            int n_col = cta_n0 + ln;
            if (m_row < M && n_col < N) {
                int32_t tot = 0;
                #pragma unroll
                for (int w = 0; w < WARPS_K; ++w) tot += s_red[(w * slice_rows + mr) * BN + ln];
                Out[static_cast<int64_t>(m_row) * N + n_col] = f32_to_bf16_u16(static_cast<float>(tot) * SA[m_row] * SW[n_col]);
            }
        }
    }
}

// =========================================================================
// Kernel 2: v25_h4_256_fast (2-ks batched ds_read2_b64 + mid-compute W prefetch + coalesced epi_x4)
// =========================================================================
template <int M_TILES, int N_TILES, int WARPS_M, int WARPS_N, bool W_SLC, int MIN_WG>
__global__ __launch_bounds__(WARPS_M * WARPS_N * 64, MIN_WG)
void v25_h4_256_fast(
    const int8_t* __restrict__ A, const int8_t* __restrict__ W,
    const float* __restrict__ SA, const float* __restrict__ SW,
    int32_t* __restrict__ Partial, uint16_t* __restrict__ Out,
    int M, int N, int K, int GSK
) {
    constexpr int BM = WARPS_M * M_TILES * 16;
    constexpr int BN = WARPS_N * N_TILES * 16;
    constexpr int BLK_TH = WARPS_M * WARPS_N * 64;
    constexpr int W_ROWS_PER_ITER = BLK_TH / 16;
    constexpr int W_LOAD_ITERS = BN / W_ROWS_PER_ITER;
    constexpr int A_LOAD_ITERS = (BM + W_ROWS_PER_ITER - 1) / W_ROWS_PER_ITER;
    constexpr int SHARED_BYTES = (BN * 256 > BM * 256) ? (BN * 256) : (BM * 256);

    const int tid = threadIdx.x;
    const int wid = __builtin_hcu_readfirstlane(tid >> 6);
    const int wm = (WARPS_M == 1) ? 0 : (wid / WARPS_N);
    const int wn = (WARPS_M == 1) ? wid : (wid - wm * WARPS_N);
    const int lane = tid & 63, lane_id = lane & 15, kgrp = lane >> 4;
    const int gsk_id = blockIdx.y;
    const int cta_n0 = blockIdx.x * BN;
    const int warp_m0 = wm * (M_TILES * 16);

    const int total_k256 = K >> 8;
    const int k_start = (gsk_id * total_k256) / GSK;
    const int k_end = ((gsk_id + 1) * total_k256) / GSK;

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

    const int row_k_step = W_ROWS_PER_ITER * K;
    const int w_voff0 = r_lane * K + c_lane * 16;
    const int lds_off0 = r_lane * 256 + c_half * 128 + (c_in_128 ^ (r_lane & 7)) * 16;
    const int row_lds_step = W_ROWS_PER_ITER * 256;
    const int a_rd_row0 = warp_m0 + lane_id, w_rd_row0 = wn * (N_TILES * 16) + lane_id;
    const int sub8 = (kgrp & 1) * 8;
    const int sub_flg = ((r_lane >> 3) ^ (r_lane & 1)) & 1;

    u32x4 ar[A_LOAD_ITERS], wr[W_LOAD_ITERS];
    i32x2 af[M_TILES][8];

    auto store_a_read_af = [&]() __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            *reinterpret_cast<u32x4*>(&s_buf[lds_off0 + i * row_lds_step]) = swap64_if(ar[i], sub_flg);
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
        if constexpr (W_LOAD_ITERS == 4) {
            wait_vmcnt<2>();
            *reinterpret_cast<u32x4*>(&s_buf[lds_off0 + 0 * row_lds_step]) = swap64_if(wr[0], sub_flg);
            *reinterpret_cast<u32x4*>(&s_buf[lds_off0 + 1 * row_lds_step]) = swap64_if(wr[1], sub_flg);
            wait_vmcnt<0>();
            *reinterpret_cast<u32x4*>(&s_buf[lds_off0 + 2 * row_lds_step]) = swap64_if(wr[2], sub_flg);
            *reinterpret_cast<u32x4*>(&s_buf[lds_off0 + 3 * row_lds_step]) = swap64_if(wr[3], sub_flg);
        } else {
            wait_vmcnt<0>();
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i)
                *reinterpret_cast<u32x4*>(&s_buf[lds_off0 + i * row_lds_step]) = swap64_if(wr[i], sub_flg);
        }
        __syncthreads();
    };
    // 2-ks pair with ds_read2_b64 (both halves!) -> only 8 VGPRs per pass!
    auto compute_pair = [&](int g) __attribute__((always_inline)) {
        i32x2 wf0[2][N_TILES], wf1[2][N_TILES];
        #pragma unroll
        for (int k0 = 0; k0 < 2; ++k0) {
            int ks = g * 2 + k0;
            int c_orig = (ks << 1) + (kgrp >> 1);
            int base = rd_nobc_256(w_rd_row0, c_orig, sub8);
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                wf0[k0][nt] = *reinterpret_cast<const i32x2*>(&s_buf[base + nt * 4096]);
                wf1[k0][nt] = *reinterpret_cast<const i32x2*>(&s_buf[base + nt * 4096 + 128]);
            }
        }
        #pragma unroll
        for (int k0 = 0; k0 < 2; ++k0)
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    acc[mt][nt] = HCU_MMAC_I8(wf0[k0][nt], af[mt][g * 2 + k0], acc[mt][nt]);
                    acc[mt][nt] = HCU_MMAC_I8(wf1[k0][nt], af[mt][4 + g * 2 + k0], acc[mt][nt]);
                }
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
            #pragma unroll
            for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, s_k + i * row_k_step, w_voff0);
            compute_pair(0);
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, s_k + i * row_k_step, w_voff0);
            compute_pair(1);
            __syncthreads();
            wait_vmcnt<W_LOAD_ITERS>();
            store_a_read_af();
            store_w_barrier();
        }
        compute_pair(0);
        compute_pair(1);
    }

    // Coalesced epilogue
    __syncthreads();
    uint16_t* s_out = reinterpret_cast<uint16_t*>(s_buf);
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        int ln = wn * (N_TILES * 16) + nt * 16 + lane_id;
        int n_col = cta_n0 + ln;
        float sw_val = (n_col < N) ? SW[n_col] : 0.0f;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int m_row = warp_m0 + mt * 16 + kgrp + r * 4;
                if (m_row < M) s_out[m_row * BN + ln] = f32_to_bf16_u16(static_cast<float>(acc[mt][nt][r]) * SA[m_row] * sw_val);
            }
    }
    __syncthreads();
    constexpr int TH_PER_ROW = BN / 8;
    constexpr int ROWS_PER_STEP = BLK_TH / TH_PER_ROW;
    const int rb = tid / TH_PER_ROW, c8 = (tid % TH_PER_ROW) * 8;
    for (int r = rb; r < M; r += ROWS_PER_STEP) {
        if (cta_n0 + c8 + 7 < N)
            *reinterpret_cast<u32x4*>(&Out[static_cast<int64_t>(r) * N + cta_n0 + c8]) = *reinterpret_cast<const u32x4*>(&s_out[r * BN + c8]);
    }
}

extern "C" {
#define DEF_CK(TAG, MT, NT, WM, WK, SLC, PF) \
void launch_##TAG(hipStream_t st, const int8_t* A, const int8_t* W, const float* SA, const float* SW, \
                  int32_t* Partial, uint16_t* Out, int M, int N, int K) { \
    (void)Partial; \
    constexpr int BN = (NT) * 16; \
    dim3 g((N + BN - 1) / BN, 1, 1); \
    v25_h4_ck<MT, NT, WM, WK, SLC, PF, 1><<<g, (WM)*(WK)*64, 0, st>>>(A, W, SA, SW, Out, M, N, K); \
}
#define DEF_H4F(TAG, MT, NT, WM, WN, SLC) \
void launch_##TAG(hipStream_t st, const int8_t* A, const int8_t* W, const float* SA, const float* SW, \
                  int32_t* Partial, uint16_t* Out, int M, int N, int K) { \
    constexpr int BN = (WN) * (NT) * 16; \
    dim3 g((N + BN - 1) / BN, 1, 1); \
    v25_h4_256_fast<MT, NT, WM, WN, SLC, 1><<<g, (WM)*(WN)*64, 0, st>>>(A, W, SA, SW, Partial, Out, M, N, K, 1); \
}

// Single-buffer BK=256 In-CTA Split-K (ZERO Stage-2!)
DEF_CK(ck_16_wk4,       2, 1, 1, 4, true,  0)
DEF_CK(ck_16_wk4_pf,    2, 1, 1, 4, true,  1)
DEF_CK(ck_32_wk4,       2, 2, 1, 4, true,  0)
DEF_CK(ck_32_wk4_s0,    2, 2, 1, 4, false, 0)
DEF_CK(ck_32_2x1x2,     1, 2, 2, 2, true,  0)
DEF_CK(ck_48_2x1x2,     1, 3, 2, 2, true,  0)
DEF_CK(ck_48_1x1x4,     2, 3, 1, 4, true,  0)
// 2-ks pair mid-prefetch H4
DEF_H4F(h4f_64_s0,      1, 2, 2, 2, false)
DEF_H4F(h4f_64_s1,      1, 2, 2, 2, true)
// M=48 In-CTA Split-K
DEF_CK(ck_m48_32_wk4,   3, 2, 1, 4, true,  0)
DEF_CK(ck_m48_64_wk4,   3, 4, 1, 4, true,  0)
}
'''

SYMS = [
    "ck_16_wk4", "ck_16_wk4_pf", "ck_32_wk4", "ck_32_wk4_s0", "ck_32_2x1x2", "ck_48_2x1x2", "ck_48_1x1x4",
    "h4f_64_s0", "h4f_64_s1", "ck_m48_32_wk4", "ck_m48_64_wk4",
]

def build():
    out = Path("/tmp/proto17.so")
    Path("/tmp/proto17.hip").write_text(HIP_SRC)
    res = subprocess.run([
        "/opt/dtk/bin/hipcc", "-std=c++17", "-O3", "-shared", "-fPIC",
        "--offload-arch=gfx938", "-mcode-object-version=6", "-D_GLIBCXX_USE_CXX11_ABI=1",
        "-Rpass-analysis=kernel-resource-usage",
        "/tmp/proto17.hip", "-o", str(out),
    ], capture_output=True, text=True, check=True)
    cur = None
    for line in res.stderr.splitlines():
        if "Function Name:" in line:
            cur = line.split("Function Name:", 1)[1].split(" ")[1][:60]
        elif cur:
            s = line.strip()
            for k in ("VGPRs:", "VGPRs Spill:", "Occupancy:", "LDS Size:"):
                if k in s: print(f"  {cur:60s} | {s.split('[-Rpass', 1)[0].strip()}")
    lib = ctypes.CDLL(str(out))
    for sym in SYMS:
        getattr(lib, "launch_" + sym).argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
    return lib

def bench_graph(fn, n_calls, n_warmup=5, n_iters=25):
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
    partial = torch.empty((1,), device="cuda", dtype=torch.int32)
    stp = torch.cuda.current_stream().cuda_stream

    print("\n=== V25 Parity Check (M=30 & M=48) ===")
    for pm, m48 in [(30, False), (48, True)]:
        for (pn, pk) in [(4608, 1280), (1792, 5120)]:
            pa = torch.randint(-64, 65, (pm, pk), device="cuda", dtype=torch.int8)
            pw = torch.randint(-64, 65, (pn, pk), device="cuda", dtype=torch.int8)
            psa = torch.rand((pm,), device="cuda", dtype=torch.float32) * 0.05 + 0.01
            psw = torch.rand((pn,), device="cuda", dtype=torch.float32) * 0.05 + 0.01
            pref = ((pa.float() @ pw.t().float()) * psa[:, None] * psw[None, :]).to(torch.bfloat16)
            pout = torch.empty((pm, pn), device="cuda", dtype=torch.bfloat16)
            for sym in SYMS:
                if ("m48" in sym) != m48: continue
                if ("48_" in sym or "m48_64" in sym) and pn % 48 != 0 and pn == 1792: pass
                pout.zero_()
                getattr(lib, "launch_" + sym)(stp, pa.data_ptr(), pw.data_ptr(), psa.data_ptr(), psw.data_ptr(),
                                              partial.data_ptr(), pout.data_ptr(), pm, pn, pk)
                torch.cuda.synchronize()
                diff = (pout.float() - pref.float()).abs().max().item()
                assert diff <= 0.125, f"FAIL {sym} M={pm} ({pn},{pk}) diff={diff}"
            del pa, pw, psa, psw, pref, pout
    torch.cuda.empty_cache()
    print("Parity PASSED!", flush=True)

    for M in [24, 30, 48]:
        print(f"\n=== Cold-L2 HIP Graph Benchmark (M={M}) ===")
        for label, n, k in [
            ("Q/KV-A",       1792,   5120),
            ("WQ-B",        32768,   1280),
            ("WO-B",         5120,   8192),
            ("SharedGateUp", 4608,   5120),
            ("SharedDown",   5120,   2304),
            ("IndexerWQB",   4096,   1280),
            ("EngramWKV",   25600,   6144),
            ("WQ-B_16k",    16384,   1536),
            ("LMHead",     129280,   5120),
        ]:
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
                if (M > 32) != ("m48" in sym): continue
                if n >= 16384 and "ck_" in sym and "m48_64" not in sym: continue
                fn = getattr(lib, "launch_" + sym)
                def run_one(fn=fn):
                    s = torch.cuda.current_stream().cuda_stream
                    for idx in range(nr): fn(s, ap, wps[idx], sap, swps[idx], pp, op, M, n, k)
                t = bench_graph(run_one, nr, 4, 20)
                res.append((t, sym))
            res.sort()
            print(f"{label:12s} ({n:6d},{k:4d}): " + " | ".join(f"{nm}:{t:.2f}us" for t, nm in res[:5]), flush=True)
            del ws, sws, a, sa, out
            torch.cuda.empty_cache()

    try:
        import lightop
        print("\n=== lightop.fuse_silu_mul_clamp_quant [1, M, 4608] ===")
        for M in [24, 30]:
            xs = [torch.randn((1, M, 4608), device="cuda", dtype=torch.bfloat16) for _ in range(40)]
            q = torch.empty((1, M, 2304), device="cuda", dtype=torch.int8)
            qs = torch.empty((1, M), device="cuda", dtype=torch.float32)
            t = bench_graph(lambda: [lightop.fuse_silu_mul_clamp_quant(x, q, qs, 10.0, 1.0, 0.0) for x in xs], 40, 5, 25)
            print(f"  M={M}: {t:.2f} us/call ({t*40/1000:.3f} ms/40L)")
    except Exception as e:
        print("lightop err:", e)

if __name__ == "__main__":
    main()
