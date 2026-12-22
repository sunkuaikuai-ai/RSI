#!/usr/bin/env python3
"""Proto v5: V10_PEELED (0 branches, peeled 3-barrier, staggered vmcnt) + V11_COOP_K4 (Tensile-style 4-warp cooperative BK128/256, 1-barrier dbl-buf)."""
import ctypes, re, subprocess, sys, tempfile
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

template <int REMAIN>
__device__ __forceinline__ void wait_vmcnt() {
    if constexpr (REMAIN == 0)      asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
    else if constexpr (REMAIN == 1) asm volatile("s_waitcnt vmcnt(1)\n\t" ::: "memory");
    else if constexpr (REMAIN == 2) asm volatile("s_waitcnt vmcnt(2)\n\t" ::: "memory");
    else if constexpr (REMAIN == 3) asm volatile("s_waitcnt vmcnt(3)\n\t" ::: "memory");
    else if constexpr (REMAIN == 4) asm volatile("s_waitcnt vmcnt(4)\n\t" ::: "memory");
    else if constexpr (REMAIN == 5) asm volatile("s_waitcnt vmcnt(5)\n\t" ::: "memory");
    else if constexpr (REMAIN == 6) asm volatile("s_waitcnt vmcnt(6)\n\t" ::: "memory");
    else if constexpr (REMAIN == 7) asm volatile("s_waitcnt vmcnt(7)\n\t" ::: "memory");
    else if constexpr (REMAIN == 8) asm volatile("s_waitcnt vmcnt(8)\n\t" ::: "memory");
}

// =========================================================================
// V10_PEELED: Zero branches inside inner loop, peeled iter 0, staggered vmcnt!
// BM % W_ROWS_PER_ITER == 0 (when BM=32 and BLK_TH=256 -> W_ROWS_PER_ITER=16 -> A_LOAD_ITERS=2 exact!)
// =========================================================================
template <int M_TILES, int N_TILES, int WARPS_N, bool W_SLC, int MIN_WG>
__global__ __launch_bounds__(WARPS_N * 64, MIN_WG)
void gemm_v10_peeled(
    const int8_t* __restrict__ A, const int8_t* __restrict__ W,
    const float* __restrict__ SA, const float* __restrict__ SW,
    int32_t* __restrict__ Partial, uint16_t* __restrict__ Out,
    int M, int N, int K, int GSK
) {
    constexpr int BM = M_TILES * 16;
    constexpr int BN = WARPS_N * N_TILES * 16;
    constexpr int BLK_TH = WARPS_N * 64;
    constexpr int W_ROWS_PER_ITER = BLK_TH / 16;
    constexpr int W_LOAD_ITERS = BN / W_ROWS_PER_ITER;
    constexpr int A_LOAD_ITERS = (BM + W_ROWS_PER_ITER - 1) / W_ROWS_PER_ITER;
    constexpr int SHARED_BYTES = (BN * 256 > BM * 256) ? (BN * 256) : (BM * 256);

    const int tid = threadIdx.x;
    const int wn = __builtin_hcu_readfirstlane(tid >> 6);
    const int lane = tid & 63;
    const int lane_id = lane & 15;
    const int kgrp = lane >> 4;
    const int gsk_id = blockIdx.y;
    const int cta_n0 = blockIdx.x * BN;
    const int warp_n0 = cta_n0 + wn * (N_TILES * 16);

    const int total_k256 = K >> 8;
    const int rem_k128 = (K >> 7) & 1;
    const int k_start = (gsk_id * total_k256) / GSK;
    const int k_end = ((gsk_id + 1) * total_k256) / GSK;

    __shared__ u32x4 s_buf_raw[(SHARED_BYTES + 15) / 16];
    int8_t* s_buf = reinterpret_cast<int8_t*>(s_buf_raw);

    i32x4 acc[M_TILES][N_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) acc[mt][nt] = {0, 0, 0, 0};

    const int r_lane = tid >> 4;
    const int c_lane = tid & 15;
    const int c_half = c_lane >> 3;
    const int c_in_128 = c_lane & 7;
    const int c_byte = c_lane * 16;

    const int valid_n = min(BN, N - cta_n0);
    const u32x4 rsrc_w = make_rsrc_bound(W + static_cast<int64_t>(cta_n0) * K, static_cast<uint32_t>(valid_n) * K);
    const u32x4 rsrc_a = make_rsrc_bound(A, static_cast<uint32_t>(M) * K);

    const int row_k_step = W_ROWS_PER_ITER * K;
    const int w_voff0 = r_lane * K + c_byte;
    const int w_lds0 = c_half * (BN * 128) + r_lane * 128 + (c_in_128 ^ (r_lane & 7)) * 16;
    const int a_lds0 = c_half * (BM * 128) + r_lane * 128 + (c_in_128 ^ (r_lane & 7)) * 16;
    const int row_lds_step = W_ROWS_PER_ITER * 128;

    const int w_rd_row = wn * (N_TILES * 16) + lane_id;
    const int sub8 = (kgrp & 1) * 8;

    if (k_start < k_end) {
        u32x4 a_reg[A_LOAD_ITERS];
        u32x4 w_reg[W_LOAD_ITERS];
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            a_reg[i] = bload_x4<false>(rsrc_a, k_start * 256 + i * row_k_step, w_voff0);
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i)
            w_reg[i] = bload_x4<W_SLC>(rsrc_w, k_start * 256 + i * row_k_step, w_voff0);

        wait_vmcnt<W_LOAD_ITERS>();
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            if constexpr (BM % W_ROWS_PER_ITER == 0)
                *reinterpret_cast<u32x4*>(&s_buf[a_lds0 + i * row_lds_step]) = a_reg[i];
            else if (i * W_ROWS_PER_ITER + r_lane < BM)
                *reinterpret_cast<u32x4*>(&s_buf[a_lds0 + i * row_lds_step]) = a_reg[i];
        __syncthreads();

        i32x2 af[M_TILES][8];
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int c_orig = (ks << 1) + (kgrp >> 1);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    int mr = mt * 16 + lane_id;
                    af[mt][h * 4 + ks] = *reinterpret_cast<const i32x2*>(&s_buf[h * (BM * 128) + mr * 128 + (c_orig ^ (mr & 7)) * 16 + sub8]);
                }
            }
        __syncthreads();

        // Staggered vmcnt store W!
        if constexpr (W_LOAD_ITERS == 8) {
            wait_vmcnt<6>();
            *reinterpret_cast<u32x4*>(&s_buf[w_lds0 + 0 * row_lds_step]) = w_reg[0];
            *reinterpret_cast<u32x4*>(&s_buf[w_lds0 + 1 * row_lds_step]) = w_reg[1];
            wait_vmcnt<4>();
            *reinterpret_cast<u32x4*>(&s_buf[w_lds0 + 2 * row_lds_step]) = w_reg[2];
            *reinterpret_cast<u32x4*>(&s_buf[w_lds0 + 3 * row_lds_step]) = w_reg[3];
            wait_vmcnt<2>();
            *reinterpret_cast<u32x4*>(&s_buf[w_lds0 + 4 * row_lds_step]) = w_reg[4];
            *reinterpret_cast<u32x4*>(&s_buf[w_lds0 + 5 * row_lds_step]) = w_reg[5];
            wait_vmcnt<0>();
            *reinterpret_cast<u32x4*>(&s_buf[w_lds0 + 6 * row_lds_step]) = w_reg[6];
            *reinterpret_cast<u32x4*>(&s_buf[w_lds0 + 7 * row_lds_step]) = w_reg[7];
        } else if constexpr (W_LOAD_ITERS == 4) {
            wait_vmcnt<2>();
            *reinterpret_cast<u32x4*>(&s_buf[w_lds0 + 0 * row_lds_step]) = w_reg[0];
            *reinterpret_cast<u32x4*>(&s_buf[w_lds0 + 1 * row_lds_step]) = w_reg[1];
            wait_vmcnt<0>();
            *reinterpret_cast<u32x4*>(&s_buf[w_lds0 + 2 * row_lds_step]) = w_reg[2];
            *reinterpret_cast<u32x4*>(&s_buf[w_lds0 + 3 * row_lds_step]) = w_reg[3];
        } else {
            wait_vmcnt<0>();
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i)
                *reinterpret_cast<u32x4*>(&s_buf[w_lds0 + i * row_lds_step]) = w_reg[i];
        }
        __syncthreads();

        for (int k_idx = k_start + 1; k_idx < k_end; ++k_idx) {
            const int s_k = k_idx * 256;
            // Issue A_nxt BEFORE compute so A_nxt hides under compute!
            #pragma unroll
            for (int i = 0; i < A_LOAD_ITERS; ++i)
                a_reg[i] = bload_x4<false>(rsrc_a, s_k + i * row_k_step, w_voff0);

            #pragma unroll
            for (int h = 0; h < 2; ++h)
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    int c_orig = (ks << 1) + (kgrp >> 1);
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        int nr = w_rd_row + nt * 16;
                        i32x2 wf = *reinterpret_cast<const i32x2*>(&s_buf[h * (BN * 128) + nr * 128 + (c_orig ^ (nr & 7)) * 16 + sub8]);
                        #pragma unroll
                        for (int mt = 0; mt < M_TILES; ++mt) acc[mt][nt] = HCU_MMAC_I8(wf, af[mt][h * 4 + ks], acc[mt][nt]);
                    }
                }

            // Issue W_cur immediately after compute + wait for A_nxt!
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i)
                w_reg[i] = bload_x4<W_SLC>(rsrc_w, s_k + i * row_k_step, w_voff0);

            __syncthreads();
            wait_vmcnt<W_LOAD_ITERS>();
            #pragma unroll
            for (int i = 0; i < A_LOAD_ITERS; ++i)
                if constexpr (BM % W_ROWS_PER_ITER == 0)
                    *reinterpret_cast<u32x4*>(&s_buf[a_lds0 + i * row_lds_step]) = a_reg[i];
                else if (i * W_ROWS_PER_ITER + r_lane < BM)
                    *reinterpret_cast<u32x4*>(&s_buf[a_lds0 + i * row_lds_step]) = a_reg[i];
            __syncthreads();

            #pragma unroll
            for (int h = 0; h < 2; ++h)
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    int c_orig = (ks << 1) + (kgrp >> 1);
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        int mr = mt * 16 + lane_id;
                        af[mt][h * 4 + ks] = *reinterpret_cast<const i32x2*>(&s_buf[h * (BM * 128) + mr * 128 + (c_orig ^ (mr & 7)) * 16 + sub8]);
                    }
                }
            __syncthreads();

            if constexpr (W_LOAD_ITERS == 8) {
                wait_vmcnt<6>();
                *reinterpret_cast<u32x4*>(&s_buf[w_lds0 + 0 * row_lds_step]) = w_reg[0];
                *reinterpret_cast<u32x4*>(&s_buf[w_lds0 + 1 * row_lds_step]) = w_reg[1];
                wait_vmcnt<4>();
                *reinterpret_cast<u32x4*>(&s_buf[w_lds0 + 2 * row_lds_step]) = w_reg[2];
                *reinterpret_cast<u32x4*>(&s_buf[w_lds0 + 3 * row_lds_step]) = w_reg[3];
                wait_vmcnt<2>();
                *reinterpret_cast<u32x4*>(&s_buf[w_lds0 + 4 * row_lds_step]) = w_reg[4];
                *reinterpret_cast<u32x4*>(&s_buf[w_lds0 + 5 * row_lds_step]) = w_reg[5];
                wait_vmcnt<0>();
                *reinterpret_cast<u32x4*>(&s_buf[w_lds0 + 6 * row_lds_step]) = w_reg[6];
                *reinterpret_cast<u32x4*>(&s_buf[w_lds0 + 7 * row_lds_step]) = w_reg[7];
            } else if constexpr (W_LOAD_ITERS == 4) {
                wait_vmcnt<2>();
                *reinterpret_cast<u32x4*>(&s_buf[w_lds0 + 0 * row_lds_step]) = w_reg[0];
                *reinterpret_cast<u32x4*>(&s_buf[w_lds0 + 1 * row_lds_step]) = w_reg[1];
                wait_vmcnt<0>();
                *reinterpret_cast<u32x4*>(&s_buf[w_lds0 + 2 * row_lds_step]) = w_reg[2];
                *reinterpret_cast<u32x4*>(&s_buf[w_lds0 + 3 * row_lds_step]) = w_reg[3];
            } else {
                wait_vmcnt<0>();
                #pragma unroll
                for (int i = 0; i < W_LOAD_ITERS; ++i)
                    *reinterpret_cast<u32x4*>(&s_buf[w_lds0 + i * row_lds_step]) = w_reg[i];
            }
            __syncthreads();
        }

        // Last compute
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int c_orig = (ks << 1) + (kgrp >> 1);
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    int nr = w_rd_row + nt * 16;
                    i32x2 wf = *reinterpret_cast<const i32x2*>(&s_buf[h * (BN * 128) + nr * 128 + (c_orig ^ (nr & 7)) * 16 + sub8]);
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) acc[mt][nt] = HCU_MMAC_I8(wf, af[mt][h * 4 + ks], acc[mt][nt]);
                }
            }
    }
    if (rem_k128 && (gsk_id == GSK - 1)) {
        __syncthreads();
        int s_k = total_k256 * 256;
        i32x2 a_tail[M_TILES][4];
        u32x4 w_tail[W_LOAD_ITERS];
        if (c_half == 0) {
            u32x4 a_ld[A_LOAD_ITERS];
            #pragma unroll
            for (int i = 0; i < A_LOAD_ITERS; ++i) a_ld[i] = bload_x4<false>(rsrc_a, s_k + i * row_k_step, w_voff0);
            asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
            #pragma unroll
            for (int i = 0; i < A_LOAD_ITERS; ++i)
                if (i * W_ROWS_PER_ITER + r_lane < BM)
                    *reinterpret_cast<u32x4*>(&s_buf[a_lds0 + i * row_lds_step]) = a_ld[i];
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i) w_tail[i] = bload_x4<W_SLC>(rsrc_w, s_k + i * row_k_step, w_voff0);
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c_orig = (ks << 1) + (kgrp >> 1);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int mr = mt * 16 + lane_id;
                a_tail[mt][ks] = *reinterpret_cast<const i32x2*>(&s_buf[mr * 128 + (c_orig ^ (mr & 7)) * 16 + sub8]);
            }
        }
        __syncthreads();
        asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
        if (c_half == 0) {
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i) *reinterpret_cast<u32x4*>(&s_buf[w_lds0 + i * row_lds_step]) = w_tail[i];
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c_orig = (ks << 1) + (kgrp >> 1);
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                int nr = w_rd_row + nt * 16;
                i32x2 wf = *reinterpret_cast<const i32x2*>(&s_buf[nr * 128 + (c_orig ^ (nr & 7)) * 16 + sub8]);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) acc[mt][nt] = HCU_MMAC_I8(wf, a_tail[mt][ks], acc[mt][nt]);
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
                    int m_row = mt * 16 + kgrp + r * 4;
                    if (m_row < M) {
                        if (GSK == 1) Out[static_cast<int64_t>(m_row) * N + n_col] = f32_to_bf16_u16(static_cast<float>(acc[mt][nt][r]) * SA[m_row] * sw_val);
                        else Partial[(static_cast<int64_t>(gsk_id) * M + m_row) * N + n_col] = acc[mt][nt][r];
                    }
                }
        }
    }
}

// =========================================================================
// V11_COOP_K4: Cooperative 4-warp intra-BK=128 double-buffered GEMM! (Tensile MTxx_32_128 style!)
// All 4 warps cooperatively load ONE shared 128B tile of W (BN*128) & A (BM*128) into double buffer,
// then warp wk=0..3 executes ks=wk only, and reduces in LDS ONCE at the end!
// ONLY 1 __syncthreads() per K=128, ZERO redundant A loads, ZERO Stage-2 when GSK=1!
// =========================================================================
template <int M_TILES, int N_TILES, bool W_SLC, int MIN_WG>
__global__ __launch_bounds__(256, MIN_WG)
void gemm_v11_coop_k4(
    const int8_t* __restrict__ A, const int8_t* __restrict__ W,
    const float* __restrict__ SA, const float* __restrict__ SW,
    int32_t* __restrict__ Partial, uint16_t* __restrict__ Out,
    int M, int N, int K, int GSK
) {
    constexpr int BM = M_TILES * 16;
    constexpr int BN = N_TILES * 16; // ALL warps cover FULL BN in N and split BK=128 into 4 ks steps!
    constexpr int W_ROWS_PER_ITER = 256 / 8; // 32 rows per load!
    constexpr int W_LOAD_ITERS = BN / W_ROWS_PER_ITER;
    constexpr int A_LOAD_ITERS = (BM + W_ROWS_PER_ITER - 1) / W_ROWS_PER_ITER;
    static_assert(BN % 32 == 0);

    const int tid = threadIdx.x;
    const int wk = __builtin_hcu_readfirstlane(tid >> 6); // 0..3
    const int lane = tid & 63;
    const int lane_id = lane & 15;
    const int kgrp = lane >> 4;
    const int gsk_id = blockIdx.y;
    const int cta_n0 = blockIdx.x * BN;

    const int total_k128 = K >> 7;
    const int k_start = (gsk_id * total_k128) / GSK;
    const int k_end = ((gsk_id + 1) * total_k128) / GSK;

    __shared__ union {
        struct {
            alignas(16) int8_t w[2][BN * 128];
            alignas(16) int8_t a[2][BM * 128];
        } d;
        alignas(16) int32_t red[4][M_TILES][N_TILES][64][4];
    } s;

    i32x4 acc[M_TILES][N_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) acc[mt][nt] = {0, 0, 0, 0};

    const int r_lane = tid >> 3; // 0..31
    const int c_lane = tid & 7;  // 0..7
    const int valid_n = min(BN, N - cta_n0);
    const u32x4 rsrc_w = make_rsrc_bound(W + static_cast<int64_t>(cta_n0) * K, static_cast<uint32_t>(valid_n) * K);
    const u32x4 rsrc_a = make_rsrc_bound(A, static_cast<uint32_t>(M) * K);

    const int row_k_step = W_ROWS_PER_ITER * K;
    const int w_voff0 = r_lane * K + c_lane * 16;
    const int w_lds0 = r_lane * 128 + (c_lane ^ (r_lane & 7)) * 16;
    const int row_lds_step = W_ROWS_PER_ITER * 128;

    // Notice each warp wk ONLY computes c_orig = (wk << 1) + (kgrp >> 1)!!
    const int c_orig = (wk << 1) + (kgrp >> 1);
    const int sub8 = (kgrp & 1) * 8;
    const int a_rd_off0 = lane_id * 128 + (c_orig ^ (lane_id & 7)) * 16 + sub8;
    const int w_rd_off0 = lane_id * 128 + (c_orig ^ (lane_id & 7)) * 16 + sub8;

    auto issue = [&](int k_idx, u32x4 (&wr)[W_LOAD_ITERS], u32x4 (&ar)[A_LOAD_ITERS]) __attribute__((always_inline)) {
        int s_k = k_idx * 128;
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, s_k + i * row_k_step, w_voff0);
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, s_k + i * row_k_step, w_voff0);
    };
    auto store = [&](int buf, const u32x4 (&wr)[W_LOAD_ITERS], const u32x4 (&ar)[A_LOAD_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i)
            *reinterpret_cast<u32x4*>(&s.d.w[buf][w_lds0 + i * row_lds_step]) = wr[i];
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            if constexpr (BM % W_ROWS_PER_ITER == 0)
                *reinterpret_cast<u32x4*>(&s.d.a[buf][w_lds0 + i * row_lds_step]) = ar[i];
            else if (i * W_ROWS_PER_ITER + r_lane < BM)
                *reinterpret_cast<u32x4*>(&s.d.a[buf][w_lds0 + i * row_lds_step]) = ar[i];
    };
    auto compute = [&](int buf) __attribute__((always_inline)) {
        i32x2 a_frag[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            a_frag[mt] = *reinterpret_cast<const i32x2*>(&s.d.a[buf][a_rd_off0 + mt * (16 * 128)]);
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            i32x2 w_frag = *reinterpret_cast<const i32x2*>(&s.d.w[buf][w_rd_off0 + nt * (16 * 128)]);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) acc[mt][nt] = HCU_MMAC_I8(w_frag, a_frag[mt], acc[mt][nt]);
        }
    };

    if (k_start < k_end) {
        u32x4 wr[W_LOAD_ITERS], ar[A_LOAD_ITERS];
        issue(k_start, wr, ar);
        asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
        store(0, wr, ar);
        __syncthreads();
        int buf = 0;
        for (int k_idx = k_start + 1; k_idx < k_end; ++k_idx) {
            issue(k_idx, wr, ar);
            compute(buf);
            asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
            store(buf ^ 1, wr, ar);
            __syncthreads();
            buf ^= 1;
        }
        compute(buf);
    }

    __syncthreads();
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt)
            #pragma unroll
            for (int r = 0; r < 4; ++r) s.red[wk][mt][nt][lane][r] = acc[mt][nt][r];
    __syncthreads();

    if (wk == 0) {
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            int n_col = cta_n0 + nt * 16 + lane_id;
            if (n_col < N) {
                float sw_val = (GSK == 1) ? SW[n_col] : 0.0f;
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt)
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        int m_row = mt * 16 + kgrp + r * 4;
                        if (m_row < M) {
                            int32_t sum = acc[mt][nt][r] + s.red[1][mt][nt][lane][r] + s.red[2][mt][nt][lane][r] + s.red[3][mt][nt][lane][r];
                            if (GSK == 1) Out[static_cast<int64_t>(m_row) * N + n_col] = f32_to_bf16_u16(static_cast<float>(sum) * SA[m_row] * sw_val);
                            else Partial[(static_cast<int64_t>(gsk_id) * M + m_row) * N + n_col] = sum;
                        }
                    }
            }
        }
    }
}

// =========================================================================
// V12_COOP_K4_256: Cooperative 4-warp intra-BK=256 (s_w = BN*256, s_a = BM*256)!
// Wait: each warp wk computes ks = wk*2, wk*2+1 (2 MMACs/pair)!
// For BN=32: s_w = 8KB, s_a = 8KB -> DOUBLE BUFFERED (32KB, 2 CTA/CU) OR SINGLE (16KB, 4 CTA/CU)!
// For BN=64: s_w = 16KB, s_a = 8KB -> 24KB single OR BN=96 (24+8=32KB)!
// =========================================================================
template <int M_TILES, int N_TILES, bool W_SLC, int MIN_WG>
__global__ __launch_bounds__(256, MIN_WG)
void gemm_v12_coop256(
    const int8_t* __restrict__ A, const int8_t* __restrict__ W,
    const float* __restrict__ SA, const float* __restrict__ SW,
    int32_t* __restrict__ Partial, uint16_t* __restrict__ Out,
    int M, int N, int K, int GSK
) {
    constexpr int BM = M_TILES * 16;
    constexpr int BN = N_TILES * 16;
    constexpr int W_ROWS_PER_ITER = 256 / 16; // 16 rows per load!
    constexpr int W_LOAD_ITERS = BN / W_ROWS_PER_ITER;
    constexpr int A_LOAD_ITERS = (BM + W_ROWS_PER_ITER - 1) / W_ROWS_PER_ITER;
    static_assert(BN % 16 == 0);

    const int tid = threadIdx.x;
    const int wk = __builtin_hcu_readfirstlane(tid >> 6);
    const int lane = tid & 63;
    const int lane_id = lane & 15;
    const int kgrp = lane >> 4;
    const int gsk_id = blockIdx.y;
    const int cta_n0 = blockIdx.x * BN;

    const int total_k256 = K >> 8;
    const int rem_k128 = (K >> 7) & 1;
    const int k_start = (gsk_id * total_k256) / GSK;
    const int k_end = ((gsk_id + 1) * total_k256) / GSK;

    __shared__ union {
        struct {
            alignas(16) int8_t w[2][BN * 128]; // half0, half1
            alignas(16) int8_t a[2][BM * 128];
        } s;
        alignas(16) int32_t red[4][M_TILES][N_TILES][64][4];
    } u;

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
    const int w_lds0 = r_lane * 128 + (c_in_128 ^ (r_lane & 7)) * 16;
    const int row_lds_step = W_ROWS_PER_ITER * 128;

    // wk=0: h=0, ks=0,1 -> c_orig=0,2 -> even!
    // wk=1: h=0, ks=2,3 -> c_orig=4,6 -> even!
    // wk=2: h=1, ks=0,1; wk=3: h=1, ks=2,3!
    const int my_h = wk >> 1;
    const int my_c0 = ((wk & 1) * 4) + (kgrp >> 1);
    const int my_c1 = my_c0 + 2;
    const int sub8 = (kgrp & 1) * 8;
    const int rd_off0 = lane_id * 128 + (my_c0 ^ (lane_id & 7)) * 16 + sub8;
    const int rd_off1 = lane_id * 128 + (my_c1 ^ (lane_id & 7)) * 16 + sub8;

    auto issue = [&](int s_k, u32x4 (&wr)[W_LOAD_ITERS], u32x4 (&ar)[A_LOAD_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, s_k + i * row_k_step, w_voff0);
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, s_k + i * row_k_step, w_voff0);
    };
    auto store = [&](const u32x4 (&wr)[W_LOAD_ITERS], const u32x4 (&ar)[A_LOAD_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) *reinterpret_cast<u32x4*>(&u.s.w[c_half][w_lds0 + i * row_lds_step]) = wr[i];
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            if constexpr (BM % W_ROWS_PER_ITER == 0)
                *reinterpret_cast<u32x4*>(&u.s.a[c_half][w_lds0 + i * row_lds_step]) = ar[i];
            else if (i * W_ROWS_PER_ITER + r_lane < BM)
                *reinterpret_cast<u32x4*>(&u.s.a[c_half][w_lds0 + i * row_lds_step]) = ar[i];
    };
    auto compute = [&]() __attribute__((always_inline)) {
        i32x2 a0[M_TILES], a1[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            a0[mt] = *reinterpret_cast<const i32x2*>(&u.s.a[my_h][rd_off0 + mt * 2048]);
            a1[mt] = *reinterpret_cast<const i32x2*>(&u.s.a[my_h][rd_off1 + mt * 2048]);
        }
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            i32x2 w0 = *reinterpret_cast<const i32x2*>(&u.s.w[my_h][rd_off0 + nt * 2048]);
            i32x2 w1 = *reinterpret_cast<const i32x2*>(&u.s.w[my_h][rd_off1 + nt * 2048]);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                acc[mt][nt] = HCU_MMAC_I8(w0, a0[mt], acc[mt][nt]);
                acc[mt][nt] = HCU_MMAC_I8(w1, a1[mt], acc[mt][nt]);
            }
        }
    };

    if (k_start < k_end) {
        u32x4 wr[W_LOAD_ITERS], ar[A_LOAD_ITERS];
        issue(k_start * 256, wr, ar);
        asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
        store(wr, ar);
        __syncthreads();
        for (int k_idx = k_start + 1; k_idx < k_end; ++k_idx) {
            issue(k_idx * 256, wr, ar);
            compute();
            __syncthreads();
            asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
            store(wr, ar);
            __syncthreads();
        }
        compute();
    }
    if (rem_k128 && (gsk_id == GSK - 1)) {
        __syncthreads();
        int s_k = total_k256 * 256;
        if (c_half == 0) {
            u32x4 wr[W_LOAD_ITERS], ar[A_LOAD_ITERS];
            issue(s_k, wr, ar);
            asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i) *reinterpret_cast<u32x4*>(&u.s.w[0][w_lds0 + i * row_lds_step]) = wr[i];
            #pragma unroll
            for (int i = 0; i < A_LOAD_ITERS; ++i)
                if (i * W_ROWS_PER_ITER + r_lane < BM)
                    *reinterpret_cast<u32x4*>(&u.s.a[0][w_lds0 + i * row_lds_step]) = ar[i];
        }
        __syncthreads();
        // Each warp wk computes ks=wk on half 0!
        int c_t = (wk << 1) + (kgrp >> 1);
        int rd_t = lane_id * 128 + (c_t ^ (lane_id & 7)) * 16 + sub8;
        i32x2 at[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) at[mt] = *reinterpret_cast<const i32x2*>(&u.s.a[0][rd_t + mt * 2048]);
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            i32x2 wt = *reinterpret_cast<const i32x2*>(&u.s.w[0][rd_t + nt * 2048]);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) acc[mt][nt] = HCU_MMAC_I8(wt, at[mt], acc[mt][nt]);
        }
    }

    __syncthreads();
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt)
            #pragma unroll
            for (int r = 0; r < 4; ++r) u.red[wk][mt][nt][lane][r] = acc[mt][nt][r];
    __syncthreads();

    if (wk == 0) {
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            int n_col = cta_n0 + nt * 16 + lane_id;
            if (n_col < N) {
                float sw_val = (GSK == 1) ? SW[n_col] : 0.0f;
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt)
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        int m_row = mt * 16 + kgrp + r * 4;
                        if (m_row < M) {
                            int32_t sum = acc[mt][nt][r] + u.red[1][mt][nt][lane][r] + u.red[2][mt][nt][lane][r] + u.red[3][mt][nt][lane][r];
                            if (GSK == 1) Out[static_cast<int64_t>(m_row) * N + n_col] = f32_to_bf16_u16(static_cast<float>(sum) * SA[m_row] * sw_val);
                            else Partial[(static_cast<int64_t>(gsk_id) * M + m_row) * N + n_col] = sum;
                        }
                    }
            }
        }
    }
}

template <int GSK>
__global__ __launch_bounds__(256)
void gsk_red(const int32_t* P, const float* SA, const float* SW, uint16_t* Out, int M, int N) {
    int col = blockIdx.x * 256 + threadIdx.x;
    int row = blockIdx.y;
    if (col >= N || row >= M) return;
    int64_t idx = static_cast<int64_t>(row) * N + col, st = static_cast<int64_t>(M) * N;
    int32_t s = 0;
    #pragma unroll
    for (int i = 0; i < GSK; ++i) s += P[i * st + idx];
    Out[idx] = f32_to_bf16_u16(static_cast<float>(s) * SA[row] * SW[col]);
}

extern "C" void run_p5(int kind, int M, int N, int K, int GSK,
                       const int8_t* A, const int8_t* W, const float* SA, const float* SW,
                       int32_t* P, uint16_t* Out, void* st) {
    auto s = static_cast<hipStream_t>(st);
    // V10_PEELED: 0=(128,S0), 1=(128,S1), 2=(64,S0), 3=(64,S1)
    // V11_COOP_K4: 4=(BN32,S0), 5=(BN64,S0), 6=(BN64,S1), 7=(BN96,S0)
    // V12_COOP256: 8=(BN32,S0), 9=(BN32,S1), 10=(BN64,S0), 11=(BN96,S0), 12=(BN128,S0)
    if (kind == 0)  hipLaunchKernelGGL((gemm_v10_peeled<2, 2, 4, false, 1>), dim3((N+127)/128, GSK), dim3(256), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK);
    if (kind == 1)  hipLaunchKernelGGL((gemm_v10_peeled<2, 2, 4, true,  1>), dim3((N+127)/128, GSK), dim3(256), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK);
    if (kind == 2)  hipLaunchKernelGGL((gemm_v10_peeled<2, 1, 4, false, 1>), dim3((N+63)/64,   GSK), dim3(256), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK);
    if (kind == 3)  hipLaunchKernelGGL((gemm_v10_peeled<2, 1, 4, true,  1>), dim3((N+63)/64,   GSK), dim3(256), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK);
    if (kind == 4)  hipLaunchKernelGGL((gemm_v11_coop_k4<2, 2, false, 1>),   dim3((N+31)/32,   GSK), dim3(256), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK);
    if (kind == 5)  hipLaunchKernelGGL((gemm_v11_coop_k4<2, 4, false, 1>),   dim3((N+63)/64,   GSK), dim3(256), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK);
    if (kind == 6)  hipLaunchKernelGGL((gemm_v11_coop_k4<2, 4, true,  1>),   dim3((N+63)/64,   GSK), dim3(256), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK);
    if (kind == 7)  hipLaunchKernelGGL((gemm_v11_coop_k4<2, 6, false, 1>),   dim3((N+95)/96,   GSK), dim3(256), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK);
    if (kind == 8)  hipLaunchKernelGGL((gemm_v12_coop256<2, 2, false, 1>),   dim3((N+31)/32,   GSK), dim3(256), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK);
    if (kind == 9)  hipLaunchKernelGGL((gemm_v12_coop256<2, 2, true,  1>),   dim3((N+31)/32,   GSK), dim3(256), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK);
    if (kind == 10) hipLaunchKernelGGL((gemm_v12_coop256<2, 4, false, 1>),   dim3((N+63)/64,   GSK), dim3(256), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK);
    if (kind == 11) hipLaunchKernelGGL((gemm_v12_coop256<2, 6, false, 1>),   dim3((N+95)/96,   GSK), dim3(256), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK);
    if (kind == 12) hipLaunchKernelGGL((gemm_v12_coop256<2, 8, false, 1>),   dim3((N+127)/128, GSK), dim3(256), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK);
    if (GSK == 2) hipLaunchKernelGGL((gsk_red<2>), dim3((N+255)/256, M), dim3(256), 0, s, P, SA, SW, Out, M, N);
    if (GSK == 3) hipLaunchKernelGGL((gsk_red<3>), dim3((N+255)/256, M), dim3(256), 0, s, P, SA, SW, Out, M, N);
    if (GSK == 4) hipLaunchKernelGGL((gsk_red<4>), dim3((N+255)/256, M), dim3(256), 0, s, P, SA, SW, Out, M, N);
}
'''

tmpd = tempfile.mkdtemp(prefix="p5_")
src_p = Path(tmpd) / "p5.hip"
so_p = Path(tmpd) / "p5.so"
src_p.write_text(HIP_SRC)
res = subprocess.run(["/opt/dtk/bin/hipcc", "-std=c++17", "-O3", "--offload-arch=gfx938", "-mcode-object-version=6", "-D_GLIBCXX_USE_CXX11_ABI=1", "-Rpass-analysis=kernel-resource-usage", "-shared", "-fPIC", str(src_p), "-o", str(so_p)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
if res.returncode != 0: print(res.stdout); sys.exit(1)
for b in res.stdout.split("remark: Function Name: ")[1:]:
    fn = b.splitlines()[0].split()[0]
    v = re.search(r"VGPRs:\s*(\d+)", b).group(1)
    sp = re.search(r"VGPRs Spill:\s*(\d+)", b).group(1)
    occ = re.search(r"Occupancy.*:\s*(\d+)", b).group(1)
    lds = re.search(r"LDS Size.*:\s*(\d+)", b).group(1)
    if "gemm_v" in fn:
        print(f"  {fn[:48]:48s}: VGPR={v:3s} Spill={sp} Occ={occ} LDS={lds}")

lib = ctypes.CDLL(str(so_p))
lib.run_p5.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]

def bench_graph(fn, n_calls, n_warmup=4, n_iters=30):
    st = torch.cuda.Stream()
    with torch.cuda.stream(st): fn(st)
    st.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=st): fn(st)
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
    g.reset()
    return med

P = torch.empty(4 * 32 * 129280, dtype=torch.int32, device="cuda")
st = torch.cuda.Stream()
for kk in (1280, 768):
    a = torch.randint(-8, 9, (30, kk), device="cuda", dtype=torch.int8)
    w = torch.randint(-8, 9, (288, kk), device="cuda", dtype=torch.int8) # 288 tests BN=96 & remainder
    sa = torch.rand((30,), device="cuda", dtype=torch.float32) * 0.02 + 0.001
    sw = torch.rand((288,), device="cuda", dtype=torch.float32) * 0.02 + 0.001
    out = torch.empty((30, 288), device="cuda", dtype=torch.bfloat16)
    ref = ((a.float() @ w.float().t()) * sa.reshape(30, 1) * sw.reshape(1, 288)).bfloat16()
    for kind in range(13):
        for g in (1, 2, 3):
            out.zero_()
            with torch.cuda.stream(st):
                lib.run_p5(kind, 30, 288, kk, g, a.data_ptr(), w.data_ptr(), sa.data_ptr(), sw.data_ptr(), P.data_ptr(), out.data_ptr(), st.cuda_stream)
            st.synchronize()
            assert torch.equal(out, ref), f"FAIL kind={kind} kk={kk} g={g}"
print("All V10_PEELED / V11_COOP / V12_COOP256 Parity PASSED!", flush=True)

KNAMES = {
    0: "V10p(128,S0)", 1: "V10p(128,S1)", 2: "V10p(64,S0)", 3: "V10p(64,S1)",
    4: "K4(32,S0)", 5: "K4(64,S0)", 6: "K4(64,S1)", 7: "K4(96,S0)",
    8: "K256(32,S0)", 9: "K256(32,S1)", 10: "K256(64,S0)", 11: "K256(96,S0)", 12: "K256(128,S0)",
}

for label, n, k, gsks in [
    ("LMHead",     129280, 5120, [1]),
    ("WQ-B",        32768, 1280, [1]),
    ("WO-B",         5120, 8192, [1, 2, 3, 4]),
    ("SharedGateUp", 4608, 5120, [1, 2, 3, 4]),
    ("SharedDown",   5120, 2304, [1, 2, 3]),
    ("Q/KV-A",       1792, 5120, [1, 2, 3, 4]),
    ("IndexerWQB",   4096, 1280, [1, 2, 3]),
]:
    wb = n * k
    nr = 1 if wb >= 64 * 1024 * 1024 else max(2, (32 * 1024 * 1024 + wb - 1) // wb)
    ws = [torch.randint(-8, 9, (n, k), device="cuda", dtype=torch.int8) for _ in range(nr)]
    sws = [torch.rand((n,), device="cuda", dtype=torch.float32) * 0.02 + 0.001 for _ in range(nr)]
    a = torch.randint(-8, 9, (30, k), device="cuda", dtype=torch.int8)
    sa = torch.rand((30,), device="cuda", dtype=torch.float32) * 0.02 + 0.001
    out = torch.empty((30, n), device="cuda", dtype=torch.bfloat16)

    cands = [0,1,2,3,5,7,10,12] if n >= 16384 else list(range(2, 12))
    res_k = []
    for kd in cands:
        for g in gsks:
            t = bench_graph(lambda s, kd=kd, g=g: [lib.run_p5(kd, 30, n, k, g, a.data_ptr(), w.data_ptr(), sa.data_ptr(), sw.data_ptr(), P.data_ptr(), out.data_ptr(), s.cuda_stream) for w, sw in zip(ws, sws)], nr, 3, 25)
            res_k.append((t, f"{KNAMES[kd]}g{g}"))
    res_k.sort()
    bt, bn = res_k[0]
    print(f"{label:12s}: Best={bt:6.2f}us({(wb/(bt*1e-6))/1e9:.0f}GB/s {bn}) | 2nd={res_k[1][1]}:{res_k[1][0]:.2f} | 3rd={res_k[2][1]}:{res_k[2][0]:.2f}", flush=True)
    del ws, sws
    torch.cuda.empty_cache()
