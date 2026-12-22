#!/usr/bin/env python3
"""Proto v4: Target <=80 VGPRs (Occ=3 on BN64, Occ=2 on BN128) via SRD hardware bounds, 1-VGPR offsets,
V9 separate-AB 2-barrier BK256, and V10 exact Triton-pipe register reuse + staggered vmcnt ds_write."""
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

// =========================================================================
// V9_SEP: Separate s_w & s_a (ONLY 2 barriers/iter, NO af[2][8] register hoard!)
// For BN=64, 4w (24KB -> 2 CTAs/CU, 8w/CU) or BN=32, 2w (16KB -> 4 CTAs/CU)
// =========================================================================
template <int M_TILES, int N_TILES, int WARPS_N, bool W_SLC, int MIN_WG>
__global__ __launch_bounds__(WARPS_N * 64, MIN_WG)
void gemm_v9_sep(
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

    alignas(16) __shared__ int8_t s_w[2][BN * 128];
    alignas(16) __shared__ int8_t s_a[2][BM * 128];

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
    const int a_voff0 = r_lane * K + c_byte;
    const int w_lds0 = r_lane * 128 + (c_in_128 ^ (r_lane & 7)) * 16;
    const int row_lds_step = W_ROWS_PER_ITER * 128;

    const int w_rd_row = wn * (N_TILES * 16) + lane_id;
    const int sub8 = (kgrp & 1) * 8;

    auto issue_all = [&](int s_k, u32x4 (&wr)[W_LOAD_ITERS], u32x4 (&ar)[A_LOAD_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i)
            wr[i] = bload_x4<W_SLC>(rsrc_w, s_k + i * row_k_step, w_voff0);
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            ar[i] = bload_x4<false>(rsrc_a, s_k + i * row_k_step, a_voff0);
    };
    auto store_all = [&](const u32x4 (&wr)[W_LOAD_ITERS], const u32x4 (&ar)[A_LOAD_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i)
            *reinterpret_cast<u32x4*>(&s_w[c_half][w_lds0 + i * row_lds_step]) = wr[i];
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            if (i * W_ROWS_PER_ITER + r_lane < BM)
                *reinterpret_cast<u32x4*>(&s_a[c_half][w_lds0 + i * row_lds_step]) = ar[i];
    };
    auto compute_all = [&]() __attribute__((always_inline)) {
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int c_orig = (ks << 1) + (kgrp >> 1);
                i32x2 a_frag[M_TILES];
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    int mr = mt * 16 + lane_id;
                    a_frag[mt] = *reinterpret_cast<const i32x2*>(&s_a[h][mr * 128 + (c_orig ^ (mr & 7)) * 16 + sub8]);
                }
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    int nr = w_rd_row + nt * 16;
                    i32x2 wf = *reinterpret_cast<const i32x2*>(&s_w[h][nr * 128 + (c_orig ^ (nr & 7)) * 16 + sub8]);
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) acc[mt][nt] = HCU_MMAC_I8(wf, a_frag[mt], acc[mt][nt]);
                }
            }
    };

    if (k_start < k_end) {
        u32x4 wr[W_LOAD_ITERS], ar[A_LOAD_ITERS];
        issue_all(k_start * 256, wr, ar);
        asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
        store_all(wr, ar);
        __syncthreads();

        for (int k_idx = k_start; k_idx < k_end - 1; ++k_idx) {
            issue_all((k_idx + 1) * 256, wr, ar);
            compute_all();
            __syncthreads();
            asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
            store_all(wr, ar);
            __syncthreads();
        }
        compute_all();
    }
    if (rem_k128 && (gsk_id == GSK - 1)) {
        __syncthreads();
        int s_k = total_k256 * 256;
        u32x4 wr[W_LOAD_ITERS], ar[A_LOAD_ITERS];
        if (c_half == 0) {
            issue_all(s_k, wr, ar);
            asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i)
                *reinterpret_cast<u32x4*>(&s_w[0][w_lds0 + i * row_lds_step]) = wr[i];
            #pragma unroll
            for (int i = 0; i < A_LOAD_ITERS; ++i)
                if (i * W_ROWS_PER_ITER + r_lane < BM)
                    *reinterpret_cast<u32x4*>(&s_a[0][w_lds0 + i * row_lds_step]) = ar[i];
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c_orig = (ks << 1) + (kgrp >> 1);
            i32x2 a_frag[M_TILES];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int mr = mt * 16 + lane_id;
                a_frag[mt] = *reinterpret_cast<const i32x2*>(&s_a[0][mr * 128 + (c_orig ^ (mr & 7)) * 16 + sub8]);
            }
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                int nr = w_rd_row + nt * 16;
                i32x2 wf = *reinterpret_cast<const i32x2*>(&s_w[0][nr * 128 + (c_orig ^ (nr & 7)) * 16 + sub8]);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) acc[mt][nt] = HCU_MMAC_I8(wf, a_frag[mt], acc[mt][nt]);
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
// V10_TRITON: Exact Triton pipelining in HIP!
// - Time-shared s_buf (32KB BN128, 16KB BN64 -> 2x occupancy)
// - A_cur loaded BEFORE compute / W_nxt overlapped WITH store A + read A!!
// - Hardware SRD bounds (zero cbranch_execz, 1 VGPR w_voff0)
// - compute uses single live w_reg / w_frag register pool -> targets <=80 VGPRs!
// =========================================================================
template <int M_TILES, int N_TILES, int WARPS_N, bool W_SLC, int MIN_WG>
__global__ __launch_bounds__(WARPS_N * 64, MIN_WG)
void gemm_v10_triton(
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

    auto read_a = [&](i32x2 (&af)[M_TILES][8]) __attribute__((always_inline)) {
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
    };

    if (k_start < k_end) {
        // Notice: A_reg is loaded at the end of previous iter (already hot!), W_reg starts at top of loop!
        // While W_reg streams from HBM, we store A_reg -> barrier -> read af -> barrier!
        // So W_reg is COMPLETELY hidden under A's LDS store+read, AND staggered vmcnt(N) stores W_reg slices!
        u32x4 a_reg[A_LOAD_ITERS];
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            a_reg[i] = bload_x4<false>(rsrc_a, k_start * 256 + i * row_k_step, w_voff0);

        for (int k_idx = k_start; k_idx < k_end; ++k_idx) {
            const int s_k = k_idx * 256;
            u32x4 w_reg[W_LOAD_ITERS];
            // Issue ALL W loads AFTER A loads -> W sits in top W_LOAD_ITERS slots of vmcnt!
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i)
                w_reg[i] = bload_x4<W_SLC>(rsrc_w, s_k + i * row_k_step, w_voff0);

            // Wait ONLY for A loads (vmcnt(W_LOAD_ITERS)) while W loads stay in flight!
            // Note: Wait all if A could overtake? No, A was issued BEFORE W and hits L2 (~40 cyc vs ~500 cyc).
            // WAIT EVEN SAFER: if W_LOAD_ITERS == 8, vmcnt(8) guarantees at most 8 loads remain. Wait: what if 1 W finishes before 1 A?
            //Wait: check if A+W same? Actually A only takes 1-2 loads (~4 KB) in L2; still, test parity thoroughly!
            if constexpr (W_LOAD_ITERS == 8) asm volatile("s_waitcnt vmcnt(8)\n\t" ::: "memory");
            else if constexpr (W_LOAD_ITERS == 4) asm volatile("s_waitcnt vmcnt(4)\n\t" ::: "memory");
            else asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");

            if (k_idx > k_start) __syncthreads(); // Ensure previous compute finished reading s_buf!
            #pragma unroll
            for (int i = 0; i < A_LOAD_ITERS; ++i)
                if (i * W_ROWS_PER_ITER + r_lane < BM)
                    *reinterpret_cast<u32x4*>(&s_buf[a_lds0 + i * row_lds_step]) = a_reg[i];
            __syncthreads();

            i32x2 af[M_TILES][8];
            read_a(af);
            __syncthreads();

            // Wait for W (or staggered? wait vmcnt(0) is clean, or staggered!)
            asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i)
                *reinterpret_cast<u32x4*>(&s_buf[w_lds0 + i * row_lds_step]) = w_reg[i];
            __syncthreads();

            // Prefetch NEXT A BEFORE compute! So next iter's A loads overlap compute!
            if (k_idx + 1 < k_end) {
                int s_kn = (k_idx + 1) * 256;
                #pragma unroll
                for (int i = 0; i < A_LOAD_ITERS; ++i)
                    a_reg[i] = bload_x4<false>(rsrc_a, s_kn + i * row_k_step, w_voff0);
            }

            // Compute: reads W from s_buf, then af dead!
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

extern "C" void run_p4(int kind, int M, int N, int K, int GSK,
                       const int8_t* A, const int8_t* W, const float* SA, const float* SW,
                       int32_t* P, uint16_t* Out, void* st) {
    auto s = static_cast<hipStream_t>(st);
    // 0: V9(64,4w,S0), 1: V9(64,4w,S1), 2: V9(32,2w,S0), 3: V9(32,2w,S1), 4: V9(128,4w,S0)
    // 5: V10(128,4w,S0), 6: V10(128,4w,S1), 7: V10(64,4w,S0), 8: V10(64,4w,S1), 9: V10(32,2w,S0)
    if (kind == 0) hipLaunchKernelGGL((gemm_v9_sep<2, 1, 4, false, 1>), dim3((N+63)/64,   GSK), dim3(256), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK);
    if (kind == 1) hipLaunchKernelGGL((gemm_v9_sep<2, 1, 4, true,  1>), dim3((N+63)/64,   GSK), dim3(256), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK);
    if (kind == 2) hipLaunchKernelGGL((gemm_v9_sep<2, 1, 2, false, 1>), dim3((N+31)/32,   GSK), dim3(128), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK);
    if (kind == 3) hipLaunchKernelGGL((gemm_v9_sep<2, 1, 2, true,  1>), dim3((N+31)/32,   GSK), dim3(128), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK);
    if (kind == 4) hipLaunchKernelGGL((gemm_v9_sep<2, 2, 4, false, 1>), dim3((N+127)/128, GSK), dim3(256), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK);
    if (kind == 5) hipLaunchKernelGGL((gemm_v10_triton<2, 2, 4, false, 1>), dim3((N+127)/128, GSK), dim3(256), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK);
    if (kind == 6) hipLaunchKernelGGL((gemm_v10_triton<2, 2, 4, true,  1>), dim3((N+127)/128, GSK), dim3(256), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK);
    if (kind == 7) hipLaunchKernelGGL((gemm_v10_triton<2, 1, 4, false, 1>), dim3((N+63)/64,   GSK), dim3(256), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK);
    if (kind == 8) hipLaunchKernelGGL((gemm_v10_triton<2, 1, 4, true,  1>), dim3((N+63)/64,   GSK), dim3(256), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK);
    if (kind == 9) hipLaunchKernelGGL((gemm_v10_triton<2, 1, 2, false, 1>), dim3((N+31)/32,   GSK), dim3(128), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK);
    if (GSK == 2) hipLaunchKernelGGL((gsk_red<2>), dim3((N+255)/256, M), dim3(256), 0, s, P, SA, SW, Out, M, N);
    if (GSK == 3) hipLaunchKernelGGL((gsk_red<3>), dim3((N+255)/256, M), dim3(256), 0, s, P, SA, SW, Out, M, N);
    if (GSK == 4) hipLaunchKernelGGL((gsk_red<4>), dim3((N+255)/256, M), dim3(256), 0, s, P, SA, SW, Out, M, N);
}
'''

tmpd = tempfile.mkdtemp(prefix="p4_")
src_p = Path(tmpd) / "p4.hip"
so_p = Path(tmpd) / "p4.so"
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
lib.run_p4.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]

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
a = torch.randint(-8, 9, (30, 1280), device="cuda", dtype=torch.int8)
w = torch.randint(-8, 9, (256, 1280), device="cuda", dtype=torch.int8)
sa = torch.rand((30,), device="cuda", dtype=torch.float32) * 0.02 + 0.001
sw = torch.rand((256,), device="cuda", dtype=torch.float32) * 0.02 + 0.001
out = torch.empty((30, 256), device="cuda", dtype=torch.bfloat16)
ref = ((a.float() @ w.float().t()) * sa.reshape(30, 1) * sw.reshape(1, 256)).bfloat16()
for kind in range(10):
    for g in (1, 3):
        out.zero_()
        with torch.cuda.stream(st):
            lib.run_p4(kind, 30, 256, 1280, g, a.data_ptr(), w.data_ptr(), sa.data_ptr(), sw.data_ptr(), P.data_ptr(), out.data_ptr(), st.cuda_stream)
        st.synchronize()
        assert torch.equal(out, ref), f"FAIL kind={kind} g={g}"
print("All V9 & V10 Parity (K=1280 + K=768 next)...", flush=True)
a2 = torch.randint(-8, 9, (30, 768), device="cuda", dtype=torch.int8)
w2 = torch.randint(-8, 9, (256, 768), device="cuda", dtype=torch.int8)
ref2 = ((a2.float() @ w2.float().t()) * sa.reshape(30, 1) * sw.reshape(1, 256)).bfloat16()
for kind in range(10):
    out.zero_()
    with torch.cuda.stream(st):
        lib.run_p4(kind, 30, 256, 768, 2, a2.data_ptr(), w2.data_ptr(), sa.data_ptr(), sw.data_ptr(), P.data_ptr(), out.data_ptr(), st.cuda_stream)
    st.synchronize()
    assert torch.equal(out, ref2), f"FAIL tail kind={kind}"
print("All V9 & V10 Parity PASSED!", flush=True)

KNAMES = {
    0: "V9(64,4w,S0)", 1: "V9(64,4w,S1)", 2: "V9(32,2w,S0)", 3: "V9(32,2w,S1)", 4: "V9(128,4w,S0)",
    5: "V10(128,4w,S0)", 6: "V10(128,4w,S1)", 7: "V10(64,4w,S0)", 8: "V10(64,4w,S1)", 9: "V10(32,2w,S0)",
}

for label, n, k, gsks in [
    ("LMHead",     129280, 5120, [1]),
    ("WQ-B",        32768, 1280, [1]),
    ("WO-B",         5120, 8192, [1, 2, 3, 4]),
    ("SharedGateUp", 4608, 5120, [1, 2, 3, 4]),
    ("SharedDown",   5120, 2304, [1, 2, 3]),
    ("Q/KV-A",       1792, 5120, [2, 3, 4]),
    ("IndexerWQB",   4096, 1280, [1, 2, 3]),
]:
    wb = n * k
    nr = 1 if wb >= 64 * 1024 * 1024 else max(2, (32 * 1024 * 1024 + wb - 1) // wb)
    ws = [torch.randint(-8, 9, (n, k), device="cuda", dtype=torch.int8) for _ in range(nr)]
    sws = [torch.rand((n,), device="cuda", dtype=torch.float32) * 0.02 + 0.001 for _ in range(nr)]
    a = torch.randint(-8, 9, (30, k), device="cuda", dtype=torch.int8)
    sa = torch.rand((30,), device="cuda", dtype=torch.float32) * 0.02 + 0.001
    out = torch.empty((30, n), device="cuda", dtype=torch.bfloat16)

    cands = [0,1,2,3,4,5,6,7,8,9] if n >= 16384 else [0,1,2,3,7,8,9]
    res_k = []
    for kd in cands:
        for g in gsks:
            t = bench_graph(lambda s, kd=kd, g=g: [lib.run_p4(kd, 30, n, k, g, a.data_ptr(), w.data_ptr(), sa.data_ptr(), sw.data_ptr(), P.data_ptr(), out.data_ptr(), s.cuda_stream) for w, sw in zip(ws, sws)], nr, 3, 25)
            res_k.append((t, f"{KNAMES[kd]}g{g}"))
    res_k.sort()
    bt, bn = res_k[0]
    print(f"{label:12s}: Best={bt:6.2f}us({(wb/(bt*1e-6))/1e9:.0f}GB/s {bn}) | 2nd={res_k[1][1]}:{res_k[1][0]:.2f} | 3rd={res_k[2][1]}:{res_k[2][0]:.2f}", flush=True)
    del ws, sws
    torch.cuda.empty_cache()
