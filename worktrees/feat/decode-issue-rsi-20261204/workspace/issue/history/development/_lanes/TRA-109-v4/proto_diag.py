#!/usr/bin/env python3
"""Diagnostic: measure strided W read roof, double-buffered 1-barrier LDS (V5), direct-L1-A (V6), and 4-warp BN64 V4."""
import ctypes
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HIP_SRC = r'''
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdint>

template <typename T, int N>
using vec_t = __attribute__((__vector_size__(N * sizeof(T)))) T;
using i32x2 = vec_t<int32_t, 2>;
using i32x4 = vec_t<int32_t, 4>;
using u32x4 = vec_t<uint32_t, 4>;
using u32x2 = vec_t<uint32_t, 2>;

#define HCU_MMAC_I8(a, b, c) \
    __builtin_hcu_mmac_i32_16x16x32_i8_lit_clamp_lts((a), (b), (c), false, false, false)

__device__ __forceinline__ u32x4 make_rsrc(const void* ptr) {
    uint64_t p = reinterpret_cast<uint64_t>(ptr);
    u32x4 r;
    r[0] = __builtin_hcu_readfirstlane(static_cast<uint32_t>(p));
    r[1] = __builtin_hcu_readfirstlane(static_cast<uint32_t>(p >> 32)) + 0x00800000u;
    r[2] = 0x80000000u;
    r[3] = 0x00020000u;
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

__device__ __forceinline__ i32x2 bload_x2_l1(u32x4 rsrc, int s_off, int v_off) {
    i32x2 dst;
    asm volatile("buffer_load_dwordx2 %0, %1, %2, %3 offen offset:0\n"
                 : "=v"(dst) : "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
    return dst;
}

__device__ __forceinline__ uint16_t f32_to_bf16_u16(float x) {
    uint16_t b;
    asm volatile("v_cvt_bf16_f32 %0, %1\n\t" : "=v"(b) : "v"(x));
    return b;
}

// 1) Pure strided W read kernel (no LDS, no MMAC, exact GEMM W access pattern!)
template <int BN, int WARPS, int UNROLL_K, bool SLC>
__global__ __launch_bounds__(WARPS * 64)
void pure_w_read_gemm(const int8_t* __restrict__ W, uint64_t* __restrict__ sink, int N, int K, int GSK) {
    constexpr int BLK_TH = WARPS * 64;
    constexpr int ROWS_PER_ITER = BLK_TH / 8;
    constexpr int ITERS = BN / ROWS_PER_ITER;
    const int tid = threadIdx.x;
    const int cta_n0 = blockIdx.x * BN;
    const int gsk_id = blockIdx.y;
    const int r_lane = tid >> 3;
    const int c_lane = tid & 7;
    const int total_k128 = K >> 7;
    const int k_start = (gsk_id * total_k128) / GSK;
    const int k_end = ((gsk_id + 1) * total_k128) / GSK;

    const u32x4 rsrc_w = make_rsrc(W + static_cast<int64_t>(cta_n0) * K);
    int voff[ITERS];
    #pragma unroll
    for (int i = 0; i < ITERS; ++i) {
        int r = i * ROWS_PER_ITER + r_lane;
        voff[i] = (cta_n0 + r < N) ? (r * K + c_lane * 16) : 0;
    }
    uint32_t acc = 0;
    for (int k = k_start; k < k_end; k += UNROLL_K) {
        u32x4 v[UNROLL_K][ITERS];
        #pragma unroll
        for (int u = 0; u < UNROLL_K; ++u) {
            if (k + u < k_end) {
                int s_k = (k + u) * 128;
                #pragma unroll
                for (int i = 0; i < ITERS; ++i) v[u][i] = bload_x4<SLC>(rsrc_w, s_k, voff[i]);
            }
        }
        asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
        #pragma unroll
        for (int u = 0; u < UNROLL_K; ++u)
            if (k + u < k_end)
                #pragma unroll
                for (int i = 0; i < ITERS; ++i) acc ^= v[u][i][0];
    }
    if (acc == 0xdeadbeefu) *sink = acc;
}

// 2) V5: Double-buffered LDS (1 barrier per K=128 iter, zero HBM idle gap!)
template <int M_TILES, int N_TILES, int WARPS_N, bool W_SLC, int MIN_WG>
__global__ __launch_bounds__(WARPS_N * 64, MIN_WG)
void gemm_v5_dbl_lds(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ W,
    const float* __restrict__ SA,
    const float* __restrict__ SW,
    int32_t* __restrict__ Partial,
    uint16_t* __restrict__ Out,
    int M, int N, int K, int GSK
) {
    constexpr int BM = M_TILES * 16;
    constexpr int BN = WARPS_N * N_TILES * 16;
    constexpr int BLK_TH = WARPS_N * 64;
    constexpr int W_ROWS_PER_ITER = BLK_TH / 8;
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

    const int total_k128 = K >> 7;
    const int k_start = (gsk_id * total_k128) / GSK;
    const int k_end = ((gsk_id + 1) * total_k128) / GSK;

    __shared__ struct {
        alignas(16) int8_t w[2][BN * 128];
        alignas(16) int8_t a[2][BM * 128];
    } s;

    i32x4 acc[M_TILES][N_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt)
            acc[mt][nt] = {0, 0, 0, 0};

    const int r_lane = tid >> 3;
    const int c_lane = tid & 7;
    const int c_byte = c_lane * 16;
    const u32x4 rsrc_a = make_rsrc(A);
    const u32x4 rsrc_w = make_rsrc(W + static_cast<int64_t>(cta_n0) * K);

    int w_voff[W_LOAD_ITERS], w_lds_off[W_LOAD_ITERS];
    #pragma unroll
    for (int i = 0; i < W_LOAD_ITERS; ++i) {
        int r = i * W_ROWS_PER_ITER + r_lane;
        w_voff[i] = (cta_n0 + r < N) ? (r * K + c_byte) : 0;
        w_lds_off[i] = r * 128 + (c_lane ^ (r & 7)) * 16;
    }
    int a_voff[A_LOAD_ITERS], a_lds_off[A_LOAD_ITERS];
    bool a_load_valid[A_LOAD_ITERS];
    #pragma unroll
    for (int i = 0; i < A_LOAD_ITERS; ++i) {
        int m = i * W_ROWS_PER_ITER + r_lane;
        a_load_valid[i] = (m < M);
        a_voff[i] = (m < M) ? (m * K + c_byte) : 0;
        a_lds_off[i] = m * 128 + (c_lane ^ (m & 7)) * 16;
    }
    const int w_rd_row = wn * (N_TILES * 16) + lane_id;
    const int sub8 = (kgrp & 1) * 8;

    auto issue = [&](int k_idx, u32x4 (&w_reg)[W_LOAD_ITERS], u32x4 (&a_reg)[A_LOAD_ITERS]) __attribute__((always_inline)) {
        int s_k = k_idx * 128;
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) w_reg[i] = bload_x4<W_SLC>(rsrc_w, s_k, w_voff[i]);
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) a_reg[i] = a_load_valid[i] ? bload_x4<false>(rsrc_a, s_k, a_voff[i]) : u32x4{0, 0, 0, 0};
    };
    auto store = [&](int buf, const u32x4 (&w_reg)[W_LOAD_ITERS], const u32x4 (&a_reg)[A_LOAD_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) *reinterpret_cast<u32x4*>(&s.w[buf][w_lds_off[i]]) = w_reg[i];
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) {
            int m = i * W_ROWS_PER_ITER + r_lane;
            if (m < BM) *reinterpret_cast<u32x4*>(&s.a[buf][a_lds_off[i]]) = a_reg[i];
        }
    };
    auto compute = [&](int buf) __attribute__((always_inline)) {
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c_orig = (ks << 1) + (kgrp >> 1);
            i32x2 a_frag[M_TILES];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int mr = mt * 16 + lane_id;
                int c_swiz = c_orig ^ (mr & 7);
                a_frag[mt] = *reinterpret_cast<const i32x2*>(&s.a[buf][mr * 128 + c_swiz * 16 + sub8]);
            }
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                int nr = w_rd_row + nt * 16;
                int c_swiz = c_orig ^ (nr & 7);
                i32x2 w_frag = *reinterpret_cast<const i32x2*>(&s.w[buf][nr * 128 + c_swiz * 16 + sub8]);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) acc[mt][nt] = HCU_MMAC_I8(w_frag, a_frag[mt], acc[mt][nt]);
            }
        }
    };

    if (k_start < k_end) {
        u32x4 w_cur[W_LOAD_ITERS], a_cur[A_LOAD_ITERS];
        issue(k_start, w_cur, a_cur);
        asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
        store(0, w_cur, a_cur);
        __syncthreads();

        int buf = 0;
        for (int k_idx = k_start; k_idx < k_end - 1; ++k_idx) {
            issue(k_idx + 1, w_cur, a_cur);
            compute(buf);
            asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
            store(buf ^ 1, w_cur, a_cur);
            __syncthreads();
            buf ^= 1;
        }
        compute(buf);
    }

    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        int n_col = warp_n0 + nt * 16 + lane_id;
        if (n_col < N) {
            float sw_val = (GSK == 1) ? SW[n_col] : 0.0f;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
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
}

// 3) V6: Direct L1 A (NO s_a LDS! NO barriers for A!) + Double-buffered W (only 16KB for BN64 -> 4 CTAs/CU!)
template <int M_TILES, int N_TILES, int WARPS_N, bool W_SLC, int MIN_WG>
__global__ __launch_bounds__(WARPS_N * 64, MIN_WG)
void gemm_v6_direct_a_dbl_w(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ W,
    const float* __restrict__ SA,
    const float* __restrict__ SW,
    int32_t* __restrict__ Partial,
    uint16_t* __restrict__ Out,
    int M, int N, int K, int GSK
) {
    constexpr int BM = M_TILES * 16;
    constexpr int BN = WARPS_N * N_TILES * 16;
    constexpr int BLK_TH = WARPS_N * 64;
    constexpr int W_ROWS_PER_ITER = BLK_TH / 8;
    constexpr int W_LOAD_ITERS = BN / W_ROWS_PER_ITER;

    const int tid = threadIdx.x;
    const int wn = __builtin_hcu_readfirstlane(tid >> 6);
    const int lane = tid & 63;
    const int lane_id = lane & 15;
    const int kgrp = lane >> 4;
    const int gsk_id = blockIdx.y;
    const int cta_n0 = blockIdx.x * BN;
    const int warp_n0 = cta_n0 + wn * (N_TILES * 16);

    const int total_k128 = K >> 7;
    const int k_start = (gsk_id * total_k128) / GSK;
    const int k_end = ((gsk_id + 1) * total_k128) / GSK;

    __shared__ alignas(16) int8_t s_w_buf[2][BN * 128];

    i32x4 acc[M_TILES][N_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt)
            acc[mt][nt] = {0, 0, 0, 0};

    const int r_lane = tid >> 3;
    const int c_lane = tid & 7;
    const u32x4 rsrc_a = make_rsrc(A);
    const u32x4 rsrc_w = make_rsrc(W + static_cast<int64_t>(cta_n0) * K);

    int w_voff[W_LOAD_ITERS], w_lds_off[W_LOAD_ITERS];
    #pragma unroll
    for (int i = 0; i < W_LOAD_ITERS; ++i) {
        int r = i * W_ROWS_PER_ITER + r_lane;
        w_voff[i] = (cta_n0 + r < N) ? (r * K + c_lane * 16) : 0;
        w_lds_off[i] = r * 128 + (c_lane ^ (r & 7)) * 16;
    }
    int a_voff[M_TILES];
    bool a_valid[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int mr = mt * 16 + lane_id;
        a_valid[mt] = (mr < M);
        a_voff[mt] = a_valid[mt] ? (mr * K + kgrp * 8) : 0;
    }

    const int w_rd_row = wn * (N_TILES * 16) + lane_id;
    const int sub8 = (kgrp & 1) * 8;

    auto issue_w = [&](int k_idx, u32x4 (&w_reg)[W_LOAD_ITERS]) __attribute__((always_inline)) {
        int s_k = k_idx * 128;
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) w_reg[i] = bload_x4<W_SLC>(rsrc_w, s_k, w_voff[i]);
    };
    auto issue_a_frags = [&](int k_idx, i32x2 (&af)[M_TILES][4]) __attribute__((always_inline)) {
        int s_k = k_idx * 128;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                af[mt][ks] = a_valid[mt] ? bload_x2_l1(rsrc_a, s_k + ks * 32, a_voff[mt]) : i32x2{0, 0};
            }
        }
    };

    if (k_start < k_end) {
        u32x4 w0[W_LOAD_ITERS], w1[W_LOAD_ITERS];
        i32x2 af0[M_TILES][4], af1[M_TILES][4];
        issue_w(k_start, w0);
        issue_a_frags(k_start, af0);
        asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) *reinterpret_cast<u32x4*>(&s_w_buf[0][w_lds_off[i]]) = w0[i];
        __syncthreads();

        int buf = 0;
        for (int k_idx = k_start; k_idx < k_end - 1; ++k_idx) {
            issue_w(k_idx + 1, w1);
            issue_a_frags(k_idx + 1, af1);
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int c_orig = (ks << 1) + (kgrp >> 1);
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    int nr = w_rd_row + nt * 16;
                    int c_swiz = c_orig ^ (nr & 7);
                    i32x2 wf = *reinterpret_cast<const i32x2*>(&s_w_buf[buf][nr * 128 + c_swiz * 16 + sub8]);
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) acc[mt][nt] = HCU_MMAC_I8(wf, af0[mt][ks], acc[mt][nt]);
                }
            }
            asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i) *reinterpret_cast<u32x4*>(&s_w_buf[buf ^ 1][w_lds_off[i]]) = w1[i];
            __syncthreads();
            buf ^= 1;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) af0[mt][ks] = af1[mt][ks];
        }
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c_orig = (ks << 1) + (kgrp >> 1);
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                int nr = w_rd_row + nt * 16;
                int c_swiz = c_orig ^ (nr & 7);
                i32x2 wf = *reinterpret_cast<const i32x2*>(&s_w_buf[buf][nr * 128 + c_swiz * 16 + sub8]);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) acc[mt][nt] = HCU_MMAC_I8(wf, af0[mt][ks], acc[mt][nt]);
            }
        }
    }

    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        int n_col = warp_n0 + nt * 16 + lane_id;
        if (n_col < N) {
            float sw_val = (GSK == 1) ? SW[n_col] : 0.0f;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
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

extern "C" void run_roof(int mode, const int8_t* W, uint64_t* sink, int N, int K, int GSK, void* st) {
    auto s = static_cast<hipStream_t>(st);
    if (mode == 0) hipLaunchKernelGGL((pure_w_read_gemm<128, 4, 2, true>), dim3((N+127)/128, GSK), dim3(256), 0, s, W, sink, N, K, GSK);
    if (mode == 1) hipLaunchKernelGGL((pure_w_read_gemm<128, 4, 2, false>), dim3((N+127)/128, GSK), dim3(256), 0, s, W, sink, N, K, GSK);
    if (mode == 2) hipLaunchKernelGGL((pure_w_read_gemm<64, 4, 2, true>), dim3((N+63)/64, GSK), dim3(256), 0, s, W, sink, N, K, GSK);
    if (mode == 3) hipLaunchKernelGGL((pure_w_read_gemm<64, 4, 2, false>), dim3((N+63)/64, GSK), dim3(256), 0, s, W, sink, N, K, GSK);
}

extern "C" void run_v5v6(int kind, int M, int N, int K, int GSK,
                         const int8_t* A, const int8_t* W, const float* SA, const float* SW,
                         int32_t* P, uint16_t* Out, void* st) {
    auto s = static_cast<hipStream_t>(st);
    // kind 0: V5(NT1,WN4,BN64,SLC0), 1: V5(NT1,WN4,BN64,SLC1), 2: V5(NT2,WN2,BN64,SLC0)
    // kind 3: V6(NT1,WN4,BN64,SLC0), 4: V6(NT1,WN4,BN64,SLC1), 5: V6(NT2,WN4,BN128,SLC0), 6: V6(NT2,WN4,BN128,SLC1)
    if (kind == 0) hipLaunchKernelGGL((gemm_v5_dbl_lds<2, 1, 4, false, 1>), dim3((N+63)/64, GSK), dim3(256), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK);
    if (kind == 1) hipLaunchKernelGGL((gemm_v5_dbl_lds<2, 1, 4, true,  1>), dim3((N+63)/64, GSK), dim3(256), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK);
    if (kind == 2) hipLaunchKernelGGL((gemm_v5_dbl_lds<2, 2, 2, false, 1>), dim3((N+63)/64, GSK), dim3(128), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK);
    if (kind == 3) hipLaunchKernelGGL((gemm_v6_direct_a_dbl_w<2, 1, 4, false, 1>), dim3((N+63)/64, GSK), dim3(256), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK);
    if (kind == 4) hipLaunchKernelGGL((gemm_v6_direct_a_dbl_w<2, 1, 4, true,  1>), dim3((N+63)/64, GSK), dim3(256), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK);
    if (kind == 5) hipLaunchKernelGGL((gemm_v6_direct_a_dbl_w<2, 2, 4, false, 1>), dim3((N+127)/128, GSK), dim3(256), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK);
    if (kind == 6) hipLaunchKernelGGL((gemm_v6_direct_a_dbl_w<2, 2, 4, true,  1>), dim3((N+127)/128, GSK), dim3(256), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK);
    if (GSK == 2) hipLaunchKernelGGL((gsk_red<2>), dim3((N+255)/256, M), dim3(256), 0, s, P, SA, SW, Out, M, N);
    if (GSK == 3) hipLaunchKernelGGL((gsk_red<3>), dim3((N+255)/256, M), dim3(256), 0, s, P, SA, SW, Out, M, N);
    if (GSK == 4) hipLaunchKernelGGL((gsk_red<4>), dim3((N+255)/256, M), dim3(256), 0, s, P, SA, SW, Out, M, N);
}
'''

tmpd = tempfile.mkdtemp(prefix="pdiag_")
src_p = Path(tmpd) / "pd.hip"
so_p = Path(tmpd) / "pd.so"
src_p.write_text(HIP_SRC.replace("__shared__ alignas(16) int8_t s_w_buf[2][BN * 128];", "alignas(16) __shared__ int8_t s_w_buf[2][BN * 128];"))
cmd = ["/opt/dtk/bin/hipcc", "-std=c++17", "-O3", "--offload-arch=gfx938", "-mcode-object-version=6", "-D_GLIBCXX_USE_CXX11_ABI=1", "-Rpass-analysis=kernel-resource-usage", "-shared", "-fPIC", str(src_p), "-o", str(so_p)]
res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
if res.returncode != 0:
    print(res.stdout)
    sys.exit(1)
_blocks = res.stdout.split("remark: Function Name: ")
for b in _blocks[1:]:
    fn = b.splitlines()[0].split()[0]
    v = re.search(r"VGPRs:\s*(\d+)", b).group(1)
    sp = re.search(r"VGPRs Spill:\s*(\d+)", b).group(1)
    occ = re.search(r"Occupancy.*:\s*(\d+)", b).group(1)
    lds = re.search(r"LDS Size.*:\s*(\d+)", b).group(1)
    if "gemm_" in fn:
        print(f"  {fn[:42]:42s}: VGPR={v:3s} Spill={sp} Occ={occ} LDS={lds}")

lib = ctypes.CDLL(str(so_p))
lib.run_roof.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
lib.run_v5v6.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]

def bench_graph(fn, n_calls, n_warmup=5, n_iters=40):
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
sink = torch.zeros(1, dtype=torch.uint64, device="cuda")

# Parity for V5 & V6 at M=30
a = torch.randint(-8, 9, (30, 768), device="cuda", dtype=torch.int8)
w = torch.randint(-8, 9, (256, 768), device="cuda", dtype=torch.int8)
sa = torch.rand((30,), device="cuda", dtype=torch.float32) * 0.02 + 0.001
sw = torch.rand((256,), device="cuda", dtype=torch.float32) * 0.02 + 0.001
out = torch.empty((30, 256), device="cuda", dtype=torch.bfloat16)
ref = ((a.float() @ w.float().t()) * sa.reshape(30, 1) * sw.reshape(1, 256)).bfloat16()
st = torch.cuda.Stream()
for kind in range(7):
    for gsk in (1, 2):
        out.zero_()
        with torch.cuda.stream(st):
            lib.run_v5v6(kind, 30, 256, 768, gsk, a.data_ptr(), w.data_ptr(), sa.data_ptr(), sw.data_ptr(), P.data_ptr(), out.data_ptr(), st.cuda_stream)
        st.synchronize()
        assert torch.equal(out, ref), f"FAIL kind={kind} gsk={gsk}"
print("V5 & V6 Parity PASSED!", flush=True)

for label, n, k, gsks in [
    ("Q/KV-A",       1792, 5120, [1, 3, 4]),
    ("WQ-B",        32768, 1280, [1]),
    ("WO-B",         5120, 8192, [1, 2, 3]),
    ("SharedGateUp", 4608, 5120, [1, 2, 3]),
    ("SharedDown",   5120, 2304, [1, 2, 3]),
    ("LMHead",     129280, 5120, [1]),
]:
    wb = n * k
    nr = 1 if wb >= 64 * 1024 * 1024 else max(2, (32 * 1024 * 1024 + wb - 1) // wb)
    ws = [torch.randint(-8, 9, (n, k), device="cuda", dtype=torch.int8) for _ in range(nr)]
    sws = [torch.rand((n,), device="cuda", dtype=torch.float32) * 0.02 + 0.001 for _ in range(nr)]
    a = torch.randint(-8, 9, (30, k), device="cuda", dtype=torch.int8)
    sa = torch.rand((30,), device="cuda", dtype=torch.float32) * 0.02 + 0.001
    out = torch.empty((30, n), device="cuda", dtype=torch.bfloat16)

    # Pure W read roof
    best_r = 1e18
    for mode in (0, 1, 2, 3):
        for g in gsks:
            t = bench_graph(lambda s, m=mode, g=g: [lib.run_roof(m, w.data_ptr(), sink.data_ptr(), n, k, g, s.cuda_stream) for w in ws], nr, 4, 30)
            if t < best_r: best_r = t
    rbw = (wb / (best_r * 1e-6)) / 1e9

    res_k = []
    for kind, kname in [(0,"V5(BN64,4w,S0)"),(1,"V5(BN64,4w,S1)"),(2,"V5(BN64,2w,S0)"),(3,"V6(BN64,4w,S0)"),(4,"V6(BN64,4w,S1)"),(5,"V6(BN128,4w,S0)"),(6,"V6(BN128,4w,S1)")]:
        for g in gsks:
            t = bench_graph(lambda s, kd=kind, g=g: [lib.run_v5v6(kd, 30, n, k, g, a.data_ptr(), w.data_ptr(), sa.data_ptr(), sw.data_ptr(), P.data_ptr(), out.data_ptr(), s.cuda_stream) for w, sw in zip(ws, sws)], nr, 4, 30)
            res_k.append((t, f"{kname}g{g}"))
    res_k.sort()
    bt, bn = res_k[0]
    bw = (wb / (bt * 1e-6)) / 1e9
    print(f"{label:12s} ({n:6d},{k:4d}): PureW_Roof={best_r:6.2f}us ({rbw:6.1f} GB/s) | Best={bt:6.2f}us ({bw:6.1f} GB/s) [{bn}] | 2nd={res_k[1][1]}:{res_k[1][0]:.2f}", flush=True)
    del ws, sws
    torch.cuda.empty_cache()
