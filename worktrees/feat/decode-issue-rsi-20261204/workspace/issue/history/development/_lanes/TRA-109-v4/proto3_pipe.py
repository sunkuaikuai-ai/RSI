#!/usr/bin/env python3
"""Proto v3: True GSK PureW_Roof, V7_SLIM (<=80 VGPRs, zero-gap W prefetch), V8_FAST_SEM (0 Stage-2)."""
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

__device__ __forceinline__ u32x4 make_rsrc(const void* ptr) {
    uint64_t p = reinterpret_cast<uint64_t>(ptr);
    u32x4 r;
    r[0] = __builtin_hcu_readfirstlane(static_cast<uint32_t>(p));
    r[1] = __builtin_hcu_readfirstlane(static_cast<uint32_t>(p >> 32)) & 0xFFFFu;
    r[2] = 0x80000000u;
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

// True physical HBM roof for GEMM strided W access (continuous 2-ahead prefetch, zero mid-loop drain!)
template <int BN, int WARPS, bool SLC>
__global__ __launch_bounds__(WARPS * 64)
void pure_w_true_roof(const int8_t* __restrict__ W, uint64_t* __restrict__ sink, int N, int K, int GSK) {
    constexpr int BLK_TH = WARPS * 64;
    constexpr int ROWS_PER_ITER = BLK_TH / 16; // 16 threads = 256B row burst
    constexpr int ITERS = BN / ROWS_PER_ITER;
    const int tid = threadIdx.x;
    const int cta_n0 = blockIdx.x * BN;
    const int gsk_id = blockIdx.y;
    const int r_lane = tid >> 4;
    const int c_lane = tid & 15;
    const int total_k256 = K >> 8;
    const int k_start = (gsk_id * total_k256) / GSK;
    const int k_end = ((gsk_id + 1) * total_k256) / GSK;
    const int cnt = k_end - k_start;

    const u32x4 rsrc_w = make_rsrc(W + static_cast<int64_t>(cta_n0) * K);
    const int voff0 = r_lane * K + c_lane * 16;
    const bool valid_base = (cta_n0 + r_lane < N);
    uint32_t acc = 0;

    if (cnt > 0) {
        u32x4 v0[ITERS], v1[ITERS];
        #pragma unroll
        for (int i = 0; i < ITERS; ++i) {
            int vo = (cta_n0 + i * ROWS_PER_ITER + r_lane < N) ? (voff0 + i * ROWS_PER_ITER * K) : 0;
            v0[i] = bload_x4<SLC>(rsrc_w, k_start * 256, vo);
        }
        for (int k = k_start + 1; k < k_end; ++k) {
            int s_k = k * 256;
            #pragma unroll
            for (int i = 0; i < ITERS; ++i) {
                int vo = (cta_n0 + i * ROWS_PER_ITER + r_lane < N) ? (voff0 + i * ROWS_PER_ITER * K) : 0;
                v1[i] = bload_x4<SLC>(rsrc_w, s_k, vo);
            }
            if constexpr (ITERS == 2) asm volatile("s_waitcnt vmcnt(2)\n\t" ::: "memory");
            else if constexpr (ITERS == 4) asm volatile("s_waitcnt vmcnt(4)\n\t" ::: "memory");
            else if constexpr (ITERS == 8) asm volatile("s_waitcnt vmcnt(8)\n\t" ::: "memory");
            else asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
            #pragma unroll
            for (int i = 0; i < ITERS; ++i) { acc ^= v0[i][0]; v0[i] = v1[i]; }
        }
        asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
        #pragma unroll
        for (int i = 0; i < ITERS; ++i) acc ^= v0[i][0];
    }
    (void)valid_base;
    if (acc == 0xdeadbeefu) *sink = acc;
}

// =========================================================================
// V7_SLIM: Low-VGPR Time-Shared BK=256 (<=80 VGPR for BN64 -> Occ=3!)
// Overlaps W(k+1) across compute(k) AND stores/barriers via 2-slot w_reg when K>=512!
// Supports fast vectorized Semaphore Split-K (ZERO Stage-2 kernel launch)!
// =========================================================================
template <int M_TILES, int N_TILES, int WARPS_N, bool W_SLC, bool USE_SEM, bool DBL_W_REG, int MIN_WG>
__global__ __launch_bounds__(WARPS_N * 64, MIN_WG)
void gemm_v7_slim(
    const int8_t* __restrict__ A, const int8_t* __restrict__ W,
    const float* __restrict__ SA, const float* __restrict__ SW,
    int32_t* __restrict__ Partial, uint32_t* __restrict__ Sem, uint16_t* __restrict__ Out,
    int M, int N, int K, int GSK
) {
    constexpr int BM = M_TILES * 16;
    constexpr int BN = WARPS_N * N_TILES * 16;
    constexpr int BLK_TH = WARPS_N * 64;
    constexpr int W_ROWS_PER_ITER = BLK_TH / 16; // >= 8 when WARPS_N >= 2 -> multiple of 8!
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
    __shared__ int s_is_last;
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

    const u32x4 rsrc_a = make_rsrc(A);
    const u32x4 rsrc_w = make_rsrc(W + static_cast<int64_t>(cta_n0) * K);

    // Slim 1-VGPR base offsets! Since W_ROWS_PER_ITER is 8, 16, or 32 (multiple of 8),
    // (r_lane + i * W_ROWS_PER_ITER) & 7 == r_lane & 7! So c_swiz is identical across i!
    const int w_voff0 = r_lane * K + c_byte;
    const int w_lds0 = c_half * (BN * 128) + r_lane * 128 + (c_in_128 ^ (r_lane & 7)) * 16;
    const int row_k_step = W_ROWS_PER_ITER * K;
    const int row_lds_step = W_ROWS_PER_ITER * 128;
    const int n_rem = N - cta_n0; // uniform SGPR!

    const int a_voff0 = r_lane * K + c_byte;
    const int a_lds0 = c_half * (BM * 128) + r_lane * 128 + (c_in_128 ^ (r_lane & 7)) * 16;

    const int w_rd_row = wn * (N_TILES * 16) + lane_id;
    const int sub8 = (kgrp & 1) * 8;

    auto issue_w = [&](int s_k, u32x4 (&w_reg)[W_LOAD_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) {
            int r = i * W_ROWS_PER_ITER + r_lane;
            int vo = (r < n_rem) ? (w_voff0 + i * row_k_step) : 0;
            w_reg[i] = bload_x4<W_SLC>(rsrc_w, s_k, vo);
        }
    };
    auto issue_a = [&](int s_k, u32x4 (&a_reg)[A_LOAD_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) {
            int m = i * W_ROWS_PER_ITER + r_lane;
            a_reg[i] = (m < M) ? bload_x4<false>(rsrc_a, s_k, a_voff0 + i * row_k_step) : u32x4{0, 0, 0, 0};
        }
    };
    auto store_a = [&](const u32x4 (&a_reg)[A_LOAD_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) {
            if (i * W_ROWS_PER_ITER + r_lane < BM)
                *reinterpret_cast<u32x4*>(&s_buf[a_lds0 + i * row_lds_step]) = a_reg[i];
        }
    };
    auto store_w = [&](const u32x4 (&w_reg)[W_LOAD_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) {
            *reinterpret_cast<u32x4*>(&s_buf[w_lds0 + i * row_lds_step]) = w_reg[i];
        }
    };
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
    auto compute_w = [&](const i32x2 (&af)[M_TILES][8]) __attribute__((always_inline)) {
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
    };

    if (k_start < k_end) {
        u32x4 w0[W_LOAD_ITERS], a0[A_LOAD_ITERS];
        i32x2 af[M_TILES][8];
        issue_w(k_start * 256, w0);
        issue_a(k_start * 256, a0);
        asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
        store_a(a0);
        if constexpr (WARPS_N > 1) __syncthreads();
        else asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
        read_a(af);
        if constexpr (WARPS_N > 1) __syncthreads();
        else asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
        store_w(w0);
        if constexpr (WARPS_N > 1) __syncthreads();
        else asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");

        if constexpr (DBL_W_REG) {
            u32x4 w1[W_LOAD_ITERS], a1[A_LOAD_ITERS];
            if (k_start + 1 < k_end) {
                issue_w((k_start + 1) * 256, w1);
                issue_a((k_start + 1) * 256, a1);
            }
            for (int k_idx = k_start; k_idx < k_end - 1; ++k_idx) {
                u32x4 w2[W_LOAD_ITERS], a2[A_LOAD_ITERS];
                compute_w(af);
                asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
                if (k_idx + 2 < k_end) {
                    // Start k+2 HBM fetch BEFORE barriers + store_a + read_a + store_w!
                    issue_w((k_idx + 2) * 256, w2);
                    issue_a((k_idx + 2) * 256, a2);
                }
                if constexpr (WARPS_N > 1) __syncthreads();
                store_a(a1);
                if constexpr (WARPS_N > 1) __syncthreads();
                else asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
                read_a(af);
                if constexpr (WARPS_N > 1) __syncthreads();
                else asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
                store_w(w1);
                if constexpr (WARPS_N > 1) __syncthreads();
                else asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
                if (k_idx + 2 < k_end) {
                    #pragma unroll
                    for (int i = 0; i < W_LOAD_ITERS; ++i) w1[i] = w2[i];
                    #pragma unroll
                    for (int i = 0; i < A_LOAD_ITERS; ++i) a1[i] = a2[i];
                }
            }
            compute_w(af);
        } else {
            for (int k_idx = k_start; k_idx < k_end - 1; ++k_idx) {
                issue_w((k_idx + 1) * 256, w0);
                issue_a((k_idx + 1) * 256, a0);
                compute_w(af);
                if constexpr (WARPS_N > 1) __syncthreads();
                asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
                store_a(a0);
                if constexpr (WARPS_N > 1) __syncthreads();
                else asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
                read_a(af);
                if constexpr (WARPS_N > 1) __syncthreads();
                else asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
                store_w(w0);
                if constexpr (WARPS_N > 1) __syncthreads();
                else asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
            }
            compute_w(af);
        }
    }
    if (rem_k128 && (gsk_id == GSK - 1)) {
        if constexpr (WARPS_N > 1) __syncthreads();
        int s_k = total_k256 * 256;
        i32x2 a_tail[M_TILES][4];
        u32x4 w_tail[W_LOAD_ITERS], a_tail_ld[A_LOAD_ITERS];
        if (c_half == 0) {
            issue_a(s_k, a_tail_ld);
            asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
            #pragma unroll
            for (int i = 0; i < A_LOAD_ITERS; ++i) if (i * W_ROWS_PER_ITER + r_lane < BM)
                *reinterpret_cast<u32x4*>(&s_buf[a_lds0 + i * row_lds_step]) = a_tail_ld[i];
            issue_w(s_k, w_tail);
        }
        asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
        if constexpr (WARPS_N > 1) __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c_orig = (ks << 1) + (kgrp >> 1);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int mr = mt * 16 + lane_id;
                a_tail[mt][ks] = *reinterpret_cast<const i32x2*>(&s_buf[mr * 128 + (c_orig ^ (mr & 7)) * 16 + sub8]);
            }
        }
        if constexpr (WARPS_N > 1) __syncthreads();
        asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
        if (c_half == 0) {
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i) *reinterpret_cast<u32x4*>(&s_buf[w_lds0 + i * row_lds_step]) = w_tail[i];
        }
        if constexpr (WARPS_N > 1) __syncthreads();
        else asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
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

    if constexpr (USE_SEM) {
        if (GSK > 1) {
            __syncthreads();
            __threadfence(); // Flush Partial stores to L2/HBM before atomic signal!
            if (tid == 0) {
                uint32_t old = atomicInc(&Sem[blockIdx.x], static_cast<uint32_t>(GSK - 1));
                s_is_last = (old == static_cast<uint32_t>(GSK - 1)) ? 1 : 0;
            }
            __syncthreads();
            if (s_is_last) {
                // Invalidate L1 once before coalesced int4 reads of Partial
                asm volatile("buffer_wbinvl1_vol\n\t" ::: "memory");
                const int64_t stride = static_cast<int64_t>(M) * N;
                // Each CTA owns BN columns (BN is multiple of 32/64/128), M rows -> vectorize 4 cols (int4) per thread!
                constexpr int VEC_COLS = BN / 4;
                const int total_vec = M * VEC_COLS;
                for (int idx = tid; idx < total_vec; idx += BLK_TH) {
                    int m_row = idx / VEC_COLS;
                    int vc = idx % VEC_COLS;
                    int n_col = cta_n0 + vc * 4;
                    if (n_col + 3 < N) {
                        int64_t g_idx = static_cast<int64_t>(m_row) * N + n_col;
                        i32x4 sum = {0, 0, 0, 0};
                        for (int s = 0; s < GSK; ++s) {
                            i32x4 p = *reinterpret_cast<const i32x4*>(&Partial[s * stride + g_idx]);
                            sum[0] += p[0]; sum[1] += p[1]; sum[2] += p[2]; sum[3] += p[3];
                        }
                        float sa_v = SA[m_row];
                        const float* swp = &SW[n_col];
                        uint16_t* op = &Out[g_idx];
                        op[0] = f32_to_bf16_u16(static_cast<float>(sum[0]) * sa_v * swp[0]);
                        op[1] = f32_to_bf16_u16(static_cast<float>(sum[1]) * sa_v * swp[1]);
                        op[2] = f32_to_bf16_u16(static_cast<float>(sum[2]) * sa_v * swp[2]);
                        op[3] = f32_to_bf16_u16(static_cast<float>(sum[3]) * sa_v * swp[3]);
                    } else {
                        for (int c = 0; c < 4 && n_col + c < N; ++c) {
                            int64_t g_idx = static_cast<int64_t>(m_row) * N + n_col + c;
                            int32_t sum = 0;
                            for (int s = 0; s < GSK; ++s) sum += Partial[s * stride + g_idx];
                            Out[g_idx] = f32_to_bf16_u16(static_cast<float>(sum) * SA[m_row] * SW[n_col + c]);
                        }
                    }
                }
            }
        }
    }
}

template <int GSK>
__global__ __launch_bounds__(256)
void gsk_red(const int32_t* P, const float* SA, const float* SW, uint16_t* Out, int M, int N) {
    int col = (blockIdx.x * 256 + threadIdx.x);
    int row = blockIdx.y;
    if (col >= N || row >= M) return;
    int64_t idx = static_cast<int64_t>(row) * N + col, st = static_cast<int64_t>(M) * N;
    int32_t s = 0;
    #pragma unroll
    for (int i = 0; i < GSK; ++i) s += P[i * st + idx];
    Out[idx] = f32_to_bf16_u16(static_cast<float>(s) * SA[row] * SW[col]);
}

extern "C" void run_true_roof(int mode, const int8_t* W, uint64_t* sink, int N, int K, int GSK, void* st) {
    auto s = static_cast<hipStream_t>(st);
    // mode 0: BN=64 SLC=0, 1: BN=64 SLC=1, 2: BN=32 SLC=0, 3: BN=128 SLC=0
    if (mode == 0) hipLaunchKernelGGL((pure_w_true_roof<64,  4, false>), dim3((N+63)/64,   GSK), dim3(256), 0, s, W, sink, N, K, GSK);
    if (mode == 1) hipLaunchKernelGGL((pure_w_true_roof<64,  4, true>),  dim3((N+63)/64,   GSK), dim3(256), 0, s, W, sink, N, K, GSK);
    if (mode == 2) hipLaunchKernelGGL((pure_w_true_roof<32,  2, false>), dim3((N+31)/32,   GSK), dim3(128), 0, s, W, sink, N, K, GSK);
    if (mode == 3) hipLaunchKernelGGL((pure_w_true_roof<128, 4, false>), dim3((N+127)/128, GSK), dim3(256), 0, s, W, sink, N, K, GSK);
}

extern "C" void run_v7(int kind, int M, int N, int K, int GSK,
                       const int8_t* A, const int8_t* W, const float* SA, const float* SW,
                       int32_t* P, uint32_t* Sem, uint16_t* Out, void* st) {
    auto s = static_cast<hipStream_t>(st);
    bool use_sem = (kind >= 10);
    int k0 = kind % 10;
    // k0:
    // 0: BN64 (4w, NT1) S0 DBL=0
    // 1: BN64 (4w, NT1) S1 DBL=0
    // 2: BN64 (4w, NT1) S0 DBL=1
    // 3: BN64 (4w, NT1) S1 DBL=1
    // 4: BN128(4w, NT2) S0 DBL=0
    // 5: BN128(4w, NT2) S1 DBL=0
    // 6: BN32 (2w, NT1) S0 DBL=0
    // 7: BN32 (2w, NT1) S0 DBL=1
    if (!use_sem) {
        if (k0 == 0) hipLaunchKernelGGL((gemm_v7_slim<2, 1, 4, false, false, false, 1>), dim3((N+63)/64,   GSK), dim3(256), 0, s, A, W, SA, SW, P, Sem, Out, M, N, K, GSK);
        if (k0 == 1) hipLaunchKernelGGL((gemm_v7_slim<2, 1, 4, true,  false, false, 1>), dim3((N+63)/64,   GSK), dim3(256), 0, s, A, W, SA, SW, P, Sem, Out, M, N, K, GSK);
        if (k0 == 2) hipLaunchKernelGGL((gemm_v7_slim<2, 1, 4, false, false, true,  1>), dim3((N+63)/64,   GSK), dim3(256), 0, s, A, W, SA, SW, P, Sem, Out, M, N, K, GSK);
        if (k0 == 3) hipLaunchKernelGGL((gemm_v7_slim<2, 1, 4, true,  false, true,  1>), dim3((N+63)/64,   GSK), dim3(256), 0, s, A, W, SA, SW, P, Sem, Out, M, N, K, GSK);
        if (k0 == 4) hipLaunchKernelGGL((gemm_v7_slim<2, 2, 4, false, false, false, 1>), dim3((N+127)/128, GSK), dim3(256), 0, s, A, W, SA, SW, P, Sem, Out, M, N, K, GSK);
        if (k0 == 5) hipLaunchKernelGGL((gemm_v7_slim<2, 2, 4, true,  false, false, 1>), dim3((N+127)/128, GSK), dim3(256), 0, s, A, W, SA, SW, P, Sem, Out, M, N, K, GSK);
        if (k0 == 6) hipLaunchKernelGGL((gemm_v7_slim<2, 1, 2, false, false, false, 1>), dim3((N+31)/32,   GSK), dim3(128), 0, s, A, W, SA, SW, P, Sem, Out, M, N, K, GSK);
        if (k0 == 7) hipLaunchKernelGGL((gemm_v7_slim<2, 1, 2, false, false, true,  1>), dim3((N+31)/32,   GSK), dim3(128), 0, s, A, W, SA, SW, P, Sem, Out, M, N, K, GSK);
        if (GSK == 2) hipLaunchKernelGGL((gsk_red<2>), dim3((N+255)/256, M), dim3(256), 0, s, P, SA, SW, Out, M, N);
        if (GSK == 3) hipLaunchKernelGGL((gsk_red<3>), dim3((N+255)/256, M), dim3(256), 0, s, P, SA, SW, Out, M, N);
        if (GSK == 4) hipLaunchKernelGGL((gsk_red<4>), dim3((N+255)/256, M), dim3(256), 0, s, P, SA, SW, Out, M, N);
    } else {
        if (k0 == 0) hipLaunchKernelGGL((gemm_v7_slim<2, 1, 4, false, true,  false, 1>), dim3((N+63)/64,   GSK), dim3(256), 0, s, A, W, SA, SW, P, Sem, Out, M, N, K, GSK);
        if (k0 == 2) hipLaunchKernelGGL((gemm_v7_slim<2, 1, 4, false, true,  true,  1>), dim3((N+63)/64,   GSK), dim3(256), 0, s, A, W, SA, SW, P, Sem, Out, M, N, K, GSK);
        if (k0 == 6) hipLaunchKernelGGL((gemm_v7_slim<2, 1, 2, false, true,  false, 1>), dim3((N+31)/32,   GSK), dim3(128), 0, s, A, W, SA, SW, P, Sem, Out, M, N, K, GSK);
        if (k0 == 7) hipLaunchKernelGGL((gemm_v7_slim<2, 1, 2, false, true,  true,  1>), dim3((N+31)/32,   GSK), dim3(128), 0, s, A, W, SA, SW, P, Sem, Out, M, N, K, GSK);
    }
}
'''

tmpd = tempfile.mkdtemp(prefix="p3_")
src_p = Path(tmpd) / "p3.hip"
so_p = Path(tmpd) / "p3.so"
src_p.write_text(HIP_SRC)
res = subprocess.run(["/opt/dtk/bin/hipcc", "-std=c++17", "-O3", "--offload-arch=gfx938", "-mcode-object-version=6", "-D_GLIBCXX_USE_CXX11_ABI=1", "-Rpass-analysis=kernel-resource-usage", "-shared", "-fPIC", str(src_p), "-o", str(so_p)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
if res.returncode != 0: print(res.stdout); sys.exit(1)
for b in res.stdout.split("remark: Function Name: ")[1:]:
    fn = b.splitlines()[0].split()[0]
    v = re.search(r"VGPRs:\s*(\d+)", b).group(1)
    sp = re.search(r"VGPRs Spill:\s*(\d+)", b).group(1)
    occ = re.search(r"Occupancy.*:\s*(\d+)", b).group(1)
    lds = re.search(r"LDS Size.*:\s*(\d+)", b).group(1)
    if "gemm_v7" in fn:
        print(f"  {fn[:48]:48s}: VGPR={v:3s} Spill={sp} Occ={occ} LDS={lds}")

lib = ctypes.CDLL(str(so_p))
lib.run_true_roof.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
lib.run_v7.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]

def bench_graph(fn, n_calls, n_warmup=4, n_iters=35):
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
Sem = torch.zeros(129280, dtype=torch.uint32, device="cuda")
sink = torch.zeros(1, dtype=torch.uint64, device="cuda")
st = torch.cuda.Stream()

# Parity + 5-step varying Graph replay test for SEM!
a = torch.randint(-8, 9, (30, 768), device="cuda", dtype=torch.int8)
w = torch.randint(-8, 9, (256, 768), device="cuda", dtype=torch.int8)
sa = torch.rand((30,), device="cuda", dtype=torch.float32) * 0.02 + 0.001
sw = torch.rand((256,), device="cuda", dtype=torch.float32) * 0.02 + 0.001
out = torch.empty((30, 256), device="cuda", dtype=torch.bfloat16)
ref = ((a.float() @ w.float().t()) * sa.reshape(30, 1) * sw.reshape(1, 256)).bfloat16()
for kind in [0, 1, 2, 3, 4, 5, 6, 7, 10, 12, 16, 17]:
    for g in (1, 3):
        out.zero_()
        with torch.cuda.stream(st):
            lib.run_v7(kind, 30, 256, 768, g, a.data_ptr(), w.data_ptr(), sa.data_ptr(), sw.data_ptr(), P.data_ptr(), Sem.data_ptr(), out.data_ptr(), st.cuda_stream)
        st.synchronize()
        assert torch.equal(out, ref), f"FAIL kind={kind} g={g}"

# 5-step varying replay for SEM kind=12 g=3
g_sem = torch.cuda.CUDAGraph()
with torch.cuda.graph(g_sem, stream=st):
    lib.run_v7(12, 30, 256, 768, 3, a.data_ptr(), w.data_ptr(), sa.data_ptr(), sw.data_ptr(), P.data_ptr(), Sem.data_ptr(), out.data_ptr(), st.cuda_stream)
st.synchronize()
for step_i in range(5):
    a.random_(-10, 11)
    w.random_(-10, 11)
    sa.uniform_(0.002, 0.03)
    sw.uniform_(0.002, 0.03)
    ref_i = ((a.float() @ w.float().t()) * sa.reshape(30, 1) * sw.reshape(1, 256)).bfloat16()
    with torch.cuda.stream(st): g_sem.replay()
    st.synchronize()
    assert torch.equal(out, ref_i), f"GRAPH REPLAY FAIL step={step_i}"
g_sem.reset()
print("All V7 + SEM 5-step Varying Graph Replay Parity PASSED!", flush=True)

KNAMES = {
    0: "V7(64,S0,D0)", 1: "V7(64,S1,D0)", 2: "V7(64,S0,D1)", 3: "V7(64,S1,D1)",
    4: "V7(128,S0,D0)", 5: "V7(128,S1,D0)", 6: "V7(32,S0,D0)", 7: "V7(32,S0,D1)",
    10: "SEM(64,S0,D0)", 12: "SEM(64,S0,D1)", 16: "SEM(32,S0,D0)", 17: "SEM(32,S0,D1)",
}

for label, n, k, rgsks, gsks in [
    ("LMHead",     129280, 5120, [1],       [1]),
    ("WQ-B",        32768, 1280, [1, 2],    [1]),
    ("WO-B",         5120, 8192, [1, 3, 4], [1, 2, 3, 4]),
    ("SharedGateUp", 4608, 5120, [1, 3, 4], [1, 2, 3, 4]),
    ("SharedDown",   5120, 2304, [1, 3, 4], [1, 2, 3]),
    ("Q/KV-A",       1792, 5120, [2, 4, 8], [2, 3, 4]),
    ("IndexerWQB",   4096, 1280, [1, 2, 4], [1, 2, 3]),
]:
    wb = n * k
    nr = 1 if wb >= 64 * 1024 * 1024 else max(2, (32 * 1024 * 1024 + wb - 1) // wb)
    ws = [torch.randint(-8, 9, (n, k), device="cuda", dtype=torch.int8) for _ in range(nr)]
    sws = [torch.rand((n,), device="cuda", dtype=torch.float32) * 0.02 + 0.001 for _ in range(nr)]
    a = torch.randint(-8, 9, (30, k), device="cuda", dtype=torch.int8)
    sa = torch.rand((30,), device="cuda", dtype=torch.float32) * 0.02 + 0.001
    out = torch.empty((30, n), device="cuda", dtype=torch.bfloat16)

    best_r = 1e18; best_rn = ""
    for rm, rmn in [(0,"BN64_S0"),(1,"BN64_S1"),(2,"BN32_S0"),(3,"BN128_S0")]:
        for rg in rgsks:
            t = bench_graph(lambda s, rm=rm, rg=rg: [lib.run_true_roof(rm, w.data_ptr(), sink.data_ptr(), n, k, rg, s.cuda_stream) for w in ws], nr, 3, 25)
            if t < best_r: best_r = t; best_rn = f"{rmn}g{rg}"

    cands = [0,1,2,3,6,7] if n < 16384 else [0,1,2,3,4,5]
    if max(gsks) > 1:
        cands += [10, 12, 16, 17]
    res_k = []
    for kd in cands:
        for g in gsks:
            if kd >= 10 and g == 1: continue
            t = bench_graph(lambda s, kd=kd, g=g: [lib.run_v7(kd, 30, n, k, g, a.data_ptr(), w.data_ptr(), sa.data_ptr(), sw.data_ptr(), P.data_ptr(), Sem.data_ptr(), out.data_ptr(), s.cuda_stream) for w, sw in zip(ws, sws)], nr, 3, 25)
            res_k.append((t, f"{KNAMES[kd]}g{g}"))
    res_k.sort()
    bt, bn = res_k[0]
    print(f"{label:12s}: TrueRoof={best_r:6.2f}us({(wb/(best_r*1e-6))/1e9:.0f}GB/s {best_rn}) | Best={bt:6.2f}us({(wb/(bt*1e-6))/1e9:.0f}GB/s {bn}) | 2nd={res_k[1][1]}:{res_k[1][0]:.2f} | 3rd={res_k[2][1]}:{res_k[2][0]:.2f}", flush=True)
    del ws, sws
    torch.cuda.empty_cache()
