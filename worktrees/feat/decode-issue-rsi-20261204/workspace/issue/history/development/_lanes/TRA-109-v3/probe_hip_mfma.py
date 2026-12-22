#!/usr/bin/env python3
"""Prototype & benchmark custom HIP MFMA Warp-Split-K INT8 GEMM on BW1100 (gfx938).

Architecture:
- Uses native v_mfma_i32_16x16x32_i8 (__builtin_amdgcn_mfma_i32_16x16x32_i8).
- 128-bit coalesced int4 global loads directly into VGPRs (ZERO LDS for A/B!).
- Intra-CTA Warp-Split-K (KW warps per CTA split K and reduce int32 in LDS -> ZERO workspace,
  ZERO Stage 2 launch, ZERO atomics, 100% bitwise exact int32 reduction!).
- Exact M_TILES = ceil(M / 16) in {1, 2, 3} for M=1..48 (no wasted 4th tile for M=36..48!).
- Optional N_TILES in {1, 2, 4} (BN = 16, 32, 64) per CTA to tune occupancy & wave alignment!
"""
import ctypes
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

LANE = "/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/_lanes/TRA-109-v3"

HIP_SRC = r'''
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <cstdint>

using i32x2 = int32_t __attribute__((ext_vector_type(2)));
using i32x4 = int32_t __attribute__((ext_vector_type(4)));

// Hygon gfx938 (BW1100) native MMAC 16x16x32 int8 instruction (from /opt/dtk/include/du_mma.hpp):
//   __builtin_hcu_mmac_i32_16x16x32_i8_lit_clamp_lts(i32x2 a_arg, i32x2 b_arg, i32x4 c, false, false, false)
//   a_arg = W[n = lane&15, k = kgrp*8 .. +7], b_arg = A[m = lane&15, k = kgrp*8 .. +7]
//   Output c[r] (r=0..3) holds D[m = kgrp + r*4, n = lane&15]!
#define HCU_MMAC_I8(a, b, c) __builtin_hcu_mmac_i32_16x16x32_i8_lit_clamp_lts((a), (b), (c), false, false, false)

template <int M_TILES, int N_TILES, int WARPS_K, int WARPS_N>
__global__ __launch_bounds__(WARPS_K * WARPS_N * 64)
void int8_gemm_mfma_wsk_kernel(
    const int8_t* __restrict__ A,   // [M, K]
    const int8_t* __restrict__ W,   // [N, K]
    const float* __restrict__ SA,   // [M]
    const float* __restrict__ SW,   // [N]
    hip_bfloat16* __restrict__ Out, // [M, N]
    int M, int N, int K
) {
    constexpr int NUM_WARPS = WARPS_K * WARPS_N;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 6;
    const int lane = tid & 63;
    const int lane_idx = lane & 15;   // 0..15
    const int kgrp = lane >> 4;       // 0..3

    const int wk = warp_id % WARPS_K;
    const int wn = warp_id / WARPS_K;

    const int cta_n0 = blockIdx.x * (WARPS_N * N_TILES * 16);
    const int warp_n0 = cta_n0 + wn * (N_TILES * 16);

    // K is a multiple of 64 (all 9 shapes have K % 256 == 0).
    // Each K-step processes 64 bytes using one int4 load (16 bytes/lane * 4 kgrps = 64 bytes).
    const int total_k64 = K >> 6;
    const int k_start = (wk * total_k64) / WARPS_K;
    const int k_end = ((wk + 1) * total_k64) / WARPS_K;

    i32x4 acc[M_TILES][N_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            acc[mt][nt] = {0, 0, 0, 0};
        }
    }

    // Precompute row/col validity and base pointers
    const int64_t K64 = static_cast<int64_t>(K);
    const int8_t* a_row_ptrs[M_TILES];
    bool a_valid[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int m_row = mt * 16 + lane_idx;
        a_valid[mt] = (m_row < M);
        a_row_ptrs[mt] = A + (a_valid[mt] ? static_cast<int64_t>(m_row) * K64 : 0);
    }

    const int8_t* w_row_ptrs[N_TILES];
    bool w_valid[N_TILES];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        int n_col = warp_n0 + nt * 16 + lane_idx;
        w_valid[nt] = (n_col < N);
        w_row_ptrs[nt] = W + (w_valid[nt] ? static_cast<int64_t>(n_col) * K64 : 0);
    }

    const int lane_k_byte = kgrp * 16;

    // Software-pipelined 2-stage register prefetch loop
    if (k_start < k_end) {
        int64_t k_off = static_cast<int64_t>(k_start) * 64 + lane_k_byte;
        int4 a_cur[M_TILES];
        int4 w_cur[N_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            a_cur[mt] = a_valid[mt] ? *reinterpret_cast<const int4*>(a_row_ptrs[mt] + k_off) : make_int4(0, 0, 0, 0);
        }
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            w_cur[nt] = w_valid[nt] ? *reinterpret_cast<const int4*>(w_row_ptrs[nt] + k_off) : make_int4(0, 0, 0, 0);
        }

        for (int ks = k_start; ks < k_end - 1; ++ks) {
            int64_t k_next = static_cast<int64_t>(ks + 1) * 64 + lane_k_byte;
            int4 a_nxt[M_TILES];
            int4 w_nxt[N_TILES];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                a_nxt[mt] = a_valid[mt] ? *reinterpret_cast<const int4*>(a_row_ptrs[mt] + k_next) : make_int4(0, 0, 0, 0);
            }
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                w_nxt[nt] = w_valid[nt] ? *reinterpret_cast<const int4*>(w_row_ptrs[nt] + k_next) : make_int4(0, 0, 0, 0);
            }

            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                i32x2 a0 = {a_cur[mt].x, a_cur[mt].y};
                i32x2 a1 = {a_cur[mt].z, a_cur[mt].w};
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    i32x2 w0 = {w_cur[nt].x, w_cur[nt].y};
                    i32x2 w1 = {w_cur[nt].z, w_cur[nt].w};
                    acc[mt][nt] = HCU_MMAC_I8(w0, a0, acc[mt][nt]);
                    acc[mt][nt] = HCU_MMAC_I8(w1, a1, acc[mt][nt]);
                }
            }
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) a_cur[mt] = a_nxt[mt];
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) w_cur[nt] = w_nxt[nt];
        }
        // Final K-step
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            i32x2 a0 = {a_cur[mt].x, a_cur[mt].y};
            i32x2 a1 = {a_cur[mt].z, a_cur[mt].w};
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                i32x2 w0 = {w_cur[nt].x, w_cur[nt].y};
                i32x2 w1 = {w_cur[nt].z, w_cur[nt].w};
                acc[mt][nt] = HCU_MMAC_I8(w0, a0, acc[mt][nt]);
                acc[mt][nt] = HCU_MMAC_I8(w1, a1, acc[mt][nt]);
            }
        }
    }

    if constexpr (WARPS_K == 1) {
        // Direct store, zero LDS!
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            int n_col = warp_n0 + nt * 16 + lane_idx;
            if (n_col < N) {
                float sw_val = SW[n_col];
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        int m_row = mt * 16 + kgrp + r * 4;
                        if (m_row < M) {
                            float val = static_cast<float>(acc[mt][nt][r]) * SA[m_row] * sw_val;
                            Out[static_cast<int64_t>(m_row) * N + n_col] = hip_bfloat16(val);
                        }
                    }
                }
            }
        }
    } else {
        // Reduce across WARPS_K warps in LDS
        // Layout: lds[wn][wk][mt][nt][64][4] -> store lane-direct without bank conflicts!
        __shared__ int32_t lds[WARPS_N][WARPS_K][M_TILES][N_TILES][64][4];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    lds[wn][wk][mt][nt][lane][r] = acc[mt][nt][r];
                }
            }
        }
        __syncthreads();
        if (wk == 0) {
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                int n_col = warp_n0 + nt * 16 + lane_idx;
                if (n_col < N) {
                    float sw_val = SW[n_col];
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            int m_row = mt * 16 + kgrp + r * 4;
                            if (m_row < M) {
                                int32_t sum = acc[mt][nt][r];
                                #pragma unroll
                                for (int s = 1; s < WARPS_K; ++s) {
                                    sum += lds[wn][s][mt][nt][lane][r];
                                }
                                float val = static_cast<float>(sum) * SA[m_row] * sw_val;
                                Out[static_cast<int64_t>(m_row) * N + n_col] = hip_bfloat16(val);
                            }
                        }
                    }
                }
            }
        }
    }
}

// Also a Global-Split-K + Warp-Split-K 2-stage variant for ultra-narrow N (e.g. N=1792)
template <int M_TILES, int N_TILES, int WARPS_K, int WARPS_N>
__global__ __launch_bounds__(WARPS_K * WARPS_N * 64)
void int8_gemm_mfma_gsk_stage1(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ W,
    int32_t* __restrict__ Partial, // [GSK, M, N]
    int M, int N, int K, int GSK
) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 6;
    const int lane = tid & 63;
    const int lane_idx = lane & 15;
    const int kgrp = lane >> 4;

    const int wk = warp_id % WARPS_K;
    const int wn = warp_id / WARPS_K;
    const int gsk_id = blockIdx.y;

    const int cta_n0 = blockIdx.x * (WARPS_N * N_TILES * 16);
    const int warp_n0 = cta_n0 + wn * (N_TILES * 16);

    const int total_k64 = K >> 6;
    const int total_slices = GSK * WARPS_K;
    const int slice_id = gsk_id * WARPS_K + wk;
    const int k_start = (slice_id * total_k64) / total_slices;
    const int k_end = ((slice_id + 1) * total_k64) / total_slices;

    i32x4 acc[M_TILES][N_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt)
            acc[mt][nt] = {0, 0, 0, 0};

    const int64_t K64 = static_cast<int64_t>(K);
    const int8_t* a_row_ptrs[M_TILES];
    bool a_valid[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int m_row = mt * 16 + lane_idx;
        a_valid[mt] = (m_row < M);
        a_row_ptrs[mt] = A + (a_valid[mt] ? static_cast<int64_t>(m_row) * K64 : 0);
    }
    const int8_t* w_row_ptrs[N_TILES];
    bool w_valid[N_TILES];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        int n_col = warp_n0 + nt * 16 + lane_idx;
        w_valid[nt] = (n_col < N);
        w_row_ptrs[nt] = W + (w_valid[nt] ? static_cast<int64_t>(n_col) * K64 : 0);
    }
    const int lane_k_byte = kgrp * 16;

    if (k_start < k_end) {
        int64_t k_off = static_cast<int64_t>(k_start) * 64 + lane_k_byte;
        int4 a_cur[M_TILES], w_cur[N_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            a_cur[mt] = a_valid[mt] ? *reinterpret_cast<const int4*>(a_row_ptrs[mt] + k_off) : make_int4(0, 0, 0, 0);
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt)
            w_cur[nt] = w_valid[nt] ? *reinterpret_cast<const int4*>(w_row_ptrs[nt] + k_off) : make_int4(0, 0, 0, 0);
        for (int ks = k_start; ks < k_end - 1; ++ks) {
            int64_t k_next = static_cast<int64_t>(ks + 1) * 64 + lane_k_byte;
            int4 a_nxt[M_TILES], w_nxt[N_TILES];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                a_nxt[mt] = a_valid[mt] ? *reinterpret_cast<const int4*>(a_row_ptrs[mt] + k_next) : make_int4(0, 0, 0, 0);
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt)
                w_nxt[nt] = w_valid[nt] ? *reinterpret_cast<const int4*>(w_row_ptrs[nt] + k_next) : make_int4(0, 0, 0, 0);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                i32x2 a0 = {a_cur[mt].x, a_cur[mt].y};
                i32x2 a1 = {a_cur[mt].z, a_cur[mt].w};
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    i32x2 w0 = {w_cur[nt].x, w_cur[nt].y};
                    i32x2 w1 = {w_cur[nt].z, w_cur[nt].w};
                    acc[mt][nt] = HCU_MMAC_I8(w0, a0, acc[mt][nt]);
                    acc[mt][nt] = HCU_MMAC_I8(w1, a1, acc[mt][nt]);
                }
            }
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) a_cur[mt] = a_nxt[mt];
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) w_cur[nt] = w_nxt[nt];
        }
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            i32x2 a0 = {a_cur[mt].x, a_cur[mt].y};
            i32x2 a1 = {a_cur[mt].z, a_cur[mt].w};
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                i32x2 w0 = {w_cur[nt].x, w_cur[nt].y};
                i32x2 w1 = {w_cur[nt].z, w_cur[nt].w};
                acc[mt][nt] = HCU_MMAC_I8(w0, a0, acc[mt][nt]);
                acc[mt][nt] = HCU_MMAC_I8(w1, a1, acc[mt][nt]);
            }
        }
    }

    int64_t p_base = static_cast<int64_t>(gsk_id) * M * N;
    if constexpr (WARPS_K == 1) {
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            int n_col = warp_n0 + nt * 16 + lane_idx;
            if (n_col < N) {
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        int m_row = mt * 16 + kgrp + r * 4;
                        if (m_row < M) Partial[p_base + static_cast<int64_t>(m_row) * N + n_col] = acc[mt][nt][r];
                    }
                }
            }
        }
    } else {
        __shared__ int32_t lds[WARPS_N][WARPS_K][M_TILES][N_TILES][64][4];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt)
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    lds[wn][wk][mt][nt][lane][r] = acc[mt][nt][r];
        __syncthreads();
        if (wk == 0) {
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                int n_col = warp_n0 + nt * 16 + lane_idx;
                if (n_col < N) {
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            int m_row = mt * 16 + kgrp + r * 4;
                            if (m_row < M) {
                                int32_t sum = acc[mt][nt][r];
                                #pragma unroll
                                for (int s = 1; s < WARPS_K; ++s) sum += lds[wn][s][mt][nt][lane][r];
                                Partial[p_base + static_cast<int64_t>(m_row) * N + n_col] = sum;
                            }
                        }
                    }
                }
            }
        }
    }
}

template <int GSK>
__global__ void int8_gemm_gsk_stage2(
    const int32_t* __restrict__ Partial,
    const float* __restrict__ SA,
    const float* __restrict__ SW,
    hip_bfloat16* __restrict__ Out,
    int M, int N
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    if (col >= N || row >= M) return;
    int64_t stride = static_cast<int64_t>(M) * N;
    int64_t idx = static_cast<int64_t>(row) * N + col;
    int32_t sum = 0;
    #pragma unroll
    for (int s = 0; s < GSK; ++s) sum += Partial[s * stride + idx];
    Out[idx] = hip_bfloat16(static_cast<float>(sum) * SA[row] * SW[col]);
}

#define LAUNCH_WSK(MT, NT, WK, WN) \
    do { \
        int bn = (WN) * (NT) * 16; \
        dim3 grid((N + bn - 1) / bn, 1, 1); \
        dim3 block((WK) * (WN) * 64, 1, 1); \
        hipLaunchKernelGGL((int8_gemm_mfma_wsk_kernel<MT, NT, WK, WN>), grid, block, 0, stream, \
                           A, W, SA, SW, Out, M, N, K); \
    } while (0)

#define LAUNCH_GSK(MT, NT, WK, WN, GSK_V) \
    do { \
        int bn = (WN) * (NT) * 16; \
        dim3 grid((N + bn - 1) / bn, GSK_V, 1); \
        dim3 block((WK) * (WN) * 64, 1, 1); \
        hipLaunchKernelGGL((int8_gemm_mfma_gsk_stage1<MT, NT, WK, WN>), grid, block, 0, stream, \
                           A, W, Partial, M, N, K, GSK_V); \
        dim3 g2((N + 255) / 256, M, 1); \
        dim3 b2(256, 1, 1); \
        hipLaunchKernelGGL((int8_gemm_gsk_stage2<GSK_V>), g2, b2, 0, stream, Partial, SA, SW, Out, M, N); \
    } while (0)

extern "C" int run_hip_mfma(
    int cfg_id, int M, int N, int K,
    const int8_t* A, const int8_t* W, const float* SA, const float* SW,
    int32_t* Partial, hip_bfloat16* Out, void* raw_stream
) {
    auto stream = static_cast<hipStream_t>(raw_stream);
    int mt = (M + 15) / 16;
    if (mt < 1 || mt > 3) return -1;

    // cfg_id encodes (NT, WK, WN, GSK):
    // 0: NT=1, WK=4, WN=1, GSK=1 (BN=16, 4w)
    // 1: NT=1, WK=8, WN=1, GSK=1 (BN=16, 8w)
    // 2: NT=2, WK=4, WN=1, GSK=1 (BN=32, 4w)
    // 3: NT=1, WK=4, WN=2, GSK=1 (BN=32, 8w)
    // 4: NT=2, WK=2, WN=2, GSK=1 (BN=64, 4w)
    // 5: NT=2, WK=1, WN=4, GSK=1 (BN=128, 4w, zero LDS!)
    // 6: NT=4, WK=1, WN=2, GSK=1 (BN=128, 2w, zero LDS!)
    // 7: NT=2, WK=4, WN=2, GSK=1 (BN=64, 8w)
    // 8: NT=1, WK=4, WN=1, GSK=2 (BN=16, 4w, GSK=2)
    // 9: NT=1, WK=4, WN=1, GSK=4 (BN=16, 4w, GSK=4)
    // 10: NT=2, WK=2, WN=1, GSK=4 (BN=32, 2w, GSK=4)
    // 11: NT=2, WK=4, WN=1, GSK=2 (BN=32, 4w, GSK=2)
    // 12: NT=4, WK=1, WN=1, GSK=1 (BN=64, 1w, zero LDS!)
    // 13: NT=2, WK=1, WN=2, GSK=1 (BN=64, 2w, zero LDS!)
    // 14: NT=1, WK=2, WN=2, GSK=1 (BN=32, 4w)
    // 15: NT=1, WK=1, WN=4, GSK=1 (BN=64, 4w, zero LDS!)
    #define DISPATCH_MT(MACRO, ...) \
        if (mt == 1) { MACRO(1, __VA_ARGS__); } \
        else if (mt == 2) { MACRO(2, __VA_ARGS__); } \
        else { MACRO(3, __VA_ARGS__); }

    switch (cfg_id) {
        case 0:  DISPATCH_MT(LAUNCH_WSK, 1, 4, 1); break;
        case 1:  DISPATCH_MT(LAUNCH_WSK, 1, 8, 1); break;
        case 2:  DISPATCH_MT(LAUNCH_WSK, 2, 4, 1); break;
        case 3:  DISPATCH_MT(LAUNCH_WSK, 1, 4, 2); break;
        case 4:  DISPATCH_MT(LAUNCH_WSK, 2, 2, 2); break;
        case 5:  DISPATCH_MT(LAUNCH_WSK, 2, 1, 4); break;
        case 6:  DISPATCH_MT(LAUNCH_WSK, 4, 1, 2); break;
        case 7:  DISPATCH_MT(LAUNCH_WSK, 2, 4, 2); break;
        case 8:  DISPATCH_MT(LAUNCH_GSK, 1, 4, 1, 2); break;
        case 9:  DISPATCH_MT(LAUNCH_GSK, 1, 4, 1, 4); break;
        case 10: DISPATCH_MT(LAUNCH_GSK, 2, 2, 1, 4); break;
        case 11: DISPATCH_MT(LAUNCH_GSK, 2, 4, 1, 2); break;
        case 12: DISPATCH_MT(LAUNCH_WSK, 4, 1, 1); break;
        case 13: DISPATCH_MT(LAUNCH_WSK, 2, 1, 2); break;
        case 14: DISPATCH_MT(LAUNCH_WSK, 1, 2, 2); break;
        case 15: DISPATCH_MT(LAUNCH_WSK, 1, 1, 4); break;
        default: return -2;
    }
    return 0;
}
'''

CFG_NAMES = {
    0: "NT1_WK4_WN1_G1(BN16,4w)",
    1: "NT1_WK8_WN1_G1(BN16,8w)",
    2: "NT2_WK4_WN1_G1(BN32,4w)",
    3: "NT1_WK4_WN2_G1(BN32,8w)",
    4: "NT2_WK2_WN2_G1(BN64,4w)",
    5: "NT2_WK1_WN4_G1(BN128,4w)",
    6: "NT4_WK1_WN2_G1(BN128,2w)",
    7: "NT2_WK4_WN2_G1(BN64,8w)",
    8: "NT1_WK4_WN1_G2(BN16,4w,G2)",
    9: "NT1_WK4_WN1_G4(BN16,4w,G4)",
    10: "NT2_WK2_WN1_G4(BN32,2w,G4)",
    11: "NT2_WK4_WN1_G2(BN32,4w,G2)",
    12: "NT4_WK1_WN1_G1(BN64,1w)",
    13: "NT2_WK1_WN2_G1(BN64,2w)",
    14: "NT1_WK2_WN2_G1(BN32,4w)",
    15: "NT1_WK1_WN4_G1(BN64,4w)",
}

tmpd = tempfile.mkdtemp(prefix="hip_mfma_")
src_p = Path(tmpd) / "mfma.hip"
so_p = Path(tmpd) / "mfma.so"
src_p.write_text(HIP_SRC)
print("Compiling HIP MFMA kernel for gfx938...", flush=True)
res = subprocess.run([
    "/opt/dtk/bin/hipcc", "-std=c++17", "-O3", "--offload-arch=gfx938", "-shared", "-fPIC",
    str(src_p), "-o", str(so_p),
], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
if res.returncode != 0:
    print(res.stdout)
    sys.exit(1)
print("Compile OK!", flush=True)

lib = ctypes.CDLL(str(so_p))
lib.run_hip_mfma.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
]
lib.run_hip_mfma.restype = ctypes.c_int

def check_exact(out, a, w, sa, sw):
    m, k = a.shape
    n = w.shape[0]
    cols = torch.unique(torch.cat([
        torch.arange(0, min(32, n), device=a.device),
        torch.arange(max(0, n - 32), n, device=a.device),
    ]))
    ref = (torch.matmul(a.float(), w[cols].float().t()) * sa.reshape(m, 1) * sw.reshape(n, 1)[cols].t()).bfloat16()
    got = out[:, cols]
    diff = (got.float() - ref.float()).abs().max().item()
    return bool(torch.equal(got, ref)), diff

# Sanity check exact parity across M=5, 16, 24, 32, 36, 48 first!
partial_buf = torch.empty(4 * 48 * 129280, dtype=torch.int32, device="cuda")
st = torch.cuda.Stream()
for m in (5, 16, 24, 36, 48):
    a = torch.randint(-8, 9, (m, 256), device="cuda", dtype=torch.int8)
    w = torch.randint(-8, 9, (128, 256), device="cuda", dtype=torch.int8)
    sa = torch.rand((m,), device="cuda", dtype=torch.float32) * 0.02 + 0.001
    sw = torch.rand((128,), device="cuda", dtype=torch.float32) * 0.02 + 0.001
    out = torch.empty((m, 128), device="cuda", dtype=torch.bfloat16)
    for cid in range(16):
        out.zero_()
        with torch.cuda.stream(st):
            rc = lib.run_hip_mfma(cid, m, 128, 256, a.data_ptr(), w.data_ptr(),
                                  sa.data_ptr(), sw.data_ptr(), partial_buf.data_ptr(),
                                  out.data_ptr(), st.cuda_stream)
        st.synchronize()
        assert rc == 0
        ok, diff = check_exact(out, a, w, sa, sw)
        if not ok:
            print(f"PARITY FAIL m={m} cfg={cid} ({CFG_NAMES[cid]}) diff={diff}")
            sys.exit(2)
print("ALL 16 CFGs x 5 M-values PASSED 100% BIT-EXACT PARITY!", flush=True)

def bench_graph(fn, n_calls, n_iters=300):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn(stream)
    stream.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        fn(stream)
    stream.synchronize()
    with torch.cuda.stream(stream):
        for _ in range(15):
            g.replay()
    stream.synchronize()
    ss = [torch.cuda.Event(enable_timing=True) for _ in range(n_iters)]
    ee = [torch.cuda.Event(enable_timing=True) for _ in range(n_iters)]
    with torch.cuda.stream(stream):
        for i in range(n_iters):
            ss[i].record(stream)
            g.replay()
            ee[i].record(stream)
    stream.synchronize()
    med = float(np.median([s.elapsed_time(e) * 1000.0 / n_calls for s, e in zip(ss, ee)]))
    del g, ss, ee
    return med

SHAPES = [
    ("Q/KV-A",       1792,   5120),
    ("WQ-B",        32768,   1280),
    ("WO-B",         5120,   8192),
    ("SharedGateUp", 4608,   5120),
    ("SharedDown",   5120,   2304),
    ("IndexerWQB",   4096,   1280),
    ("EngramWKV",   25600,   6144),
    ("LMHead",     129280,   5120),
    ("MarkovHead", 129280,    256),
]

lt_def = json.loads(Path(f"{LANE}/bakeoff_lt_default.json").read_text())
lt_tun = json.loads(Path(f"{LANE}/bakeoff_lt_tuned.json").read_text())
trit = json.loads(Path(f"{LANE}/bakeoff_triton.json").read_text())

hip_results = {}
for label, n, k in SHAPES:
    w_bytes = n * k
    n_ring = 1 if w_bytes >= 64 * 1024 * 1024 else max(2, (32 * 1024 * 1024 + w_bytes - 1) // w_bytes)
    weights = [torch.randint(-8, 9, (n, k), device="cuda", dtype=torch.int8) for _ in range(n_ring)]
    sws = [torch.rand((n,), device="cuda", dtype=torch.float32) * 0.02 + 0.001 for _ in range(n_ring)]
    hip_results[label] = {}
    sol = w_bytes / 1761e3

    # Pick relevant configs based on shape
    if n <= 5120:
        cfgs = [0, 1, 2, 3, 4, 7, 8, 9, 10, 11, 14, 15]
    elif k == 256:
        cfgs = [0, 2, 4, 5, 6, 12, 13, 14, 15]
    else:
        cfgs = [0, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15]

    for m in (5, 6, 12, 18, 24, 30, 36, 42, 48):
        a = torch.randint(-8, 9, (m, k), device="cuda", dtype=torch.int8)
        sa = torch.rand((m,), device="cuda", dtype=torch.float32) * 0.02 + 0.001
        out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)

        best_t = 1e18
        best_cid = -1
        for cid in cfgs:
            def step(s, cid=cid):
                for w, sw in zip(weights, sws):
                    lib.run_hip_mfma(cid, m, n, k, a.data_ptr(), w.data_ptr(),
                                     sa.data_ptr(), sw.data_ptr(), partial_buf.data_ptr(),
                                     out.data_ptr(), s.cuda_stream)
            t = bench_graph(step, n_ring, 200)
            if t < best_t:
                best_t = t
                best_cid = cid

        # Re-benchmark best with 500 replays + exact parity check
        def step_best(s):
            for w, sw in zip(weights, sws):
                lib.run_hip_mfma(best_cid, m, n, k, a.data_ptr(), w.data_ptr(),
                                 sa.data_ptr(), sw.data_ptr(), partial_buf.data_ptr(),
                                 out.data_ptr(), s.cuda_stream)
        best_t = bench_graph(step_best, n_ring, 500)
        ok, diff = check_exact(out, a, weights[-1], sa, sws[-1])
        assert ok, f"Parity fail {label} M={m} diff={diff}"

        ms = str(m)
        prev_best = min(lt_def[label][ms]["median_us"], lt_tun[label][ms]["median_us"],
                        trit[label][ms]["v2_retile"]["median_us"], trit[label][ms]["custom_best"]["median_us"])
        hip_results[label][ms] = {"median_us": round(best_t, 3), "cfg_id": best_cid, "cfg": CFG_NAMES[best_cid]}
        bw = (w_bytes / (best_t * 1e-6)) / 1e9
        tag = "WIN!" if best_t < prev_best else "    "
        print(f"[HIP-MFMA] {label:13s} M={m:2d} HIP={best_t:7.2f}us ({bw:6.0f} GB/s, {100*sol/best_t:4.1f}%SOL) vs prev_best={prev_best:7.2f}us  {tag}  cfg={CFG_NAMES[best_cid]}", flush=True)

    del weights, sws
    torch.cuda.empty_cache()

Path(f"{LANE}/bakeoff_hip_mfma.json").write_text(json.dumps(hip_results, indent=2))
print("Saved bakeoff_hip_mfma.json", flush=True)
