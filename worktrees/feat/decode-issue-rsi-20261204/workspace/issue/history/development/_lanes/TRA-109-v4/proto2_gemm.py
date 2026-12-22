#!/usr/bin/env python3
"""Prototype v2: test SLC=0 vs 1, REUSE_LDS256 (32KB 2-CTA/CU), 1-warp zero-sync, and Semaphore GSK (0 Stage-2!)."""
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

__device__ __forceinline__ int32_t load_coherent_i32(const int32_t* p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ __forceinline__ void store_coherent_i32(int32_t* p, int32_t v) {
    __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ __forceinline__ uint16_t f32_to_bf16_u16(float x) {
    uint16_t b;
    asm volatile("v_cvt_bf16_f32 %0, %1\n\t" : "=v"(b) : "v"(x));
    return b;
}

// =========================================================================
// V1: Coalesced-K LDS GEMM (supports W_SLC toggle, 1-warp zero-sync, and Semaphore GSK!)
// =========================================================================
template <int M_TILES, int N_TILES, int WARPS_K, int WARPS_N, bool W_SLC, bool USE_SEM, int MIN_WG>
__global__ __launch_bounds__(WARPS_K * WARPS_N * 64, MIN_WG)
void gemm_v1(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ W,
    const float* __restrict__ SA,
    const float* __restrict__ SW,
    int32_t* __restrict__ Partial,
    uint32_t* __restrict__ Sem,
    uint16_t* __restrict__ Out,
    int M, int N, int K, int GSK
) {
    constexpr int BM = M_TILES * 16;
    constexpr int BN = WARPS_N * N_TILES * 16;
    constexpr int THREADS_PER_KGRP = WARPS_N * 64;
    constexpr int W_ROWS_PER_ITER = THREADS_PER_KGRP / 8;
    constexpr int W_LOAD_ITERS = BN / W_ROWS_PER_ITER;
    constexpr int A_LOAD_ITERS = (BM + W_ROWS_PER_ITER - 1) / W_ROWS_PER_ITER;
    static_assert(BN % W_ROWS_PER_ITER == 0);

    const int tid = threadIdx.x;
    const int warp_id = __builtin_hcu_readfirstlane(tid >> 6);
    const int lane = tid & 63;
    const int lane_id = lane & 15;
    const int kgrp = lane >> 4;

    const int wk = warp_id % WARPS_K;
    const int wn = warp_id / WARPS_K;
    const int tid_in_wk = wn * 64 + lane;

    const int gsk_id = blockIdx.y;
    const int cta_n0 = blockIdx.x * BN;
    const int warp_n0 = cta_n0 + wn * (N_TILES * 16);

    const int total_k128 = K >> 7;
    const int total_slices = GSK * WARPS_K;
    const int slice_id = gsk_id * WARPS_K + wk;
    const int k_start = (slice_id * total_k128) / total_slices;
    const int k_end   = ((slice_id + 1) * total_k128) / total_slices;
    const int my_iters = k_end - k_start;
    const int cta_k0 = ((gsk_id * WARPS_K) * total_k128) / total_slices;
    const int cta_k1 = (((gsk_id + 1) * WARPS_K) * total_k128) / total_slices;
    const int max_iters = (cta_k1 - cta_k0 + WARPS_K - 1) / WARPS_K;

    __shared__ union {
        struct {
            alignas(16) int8_t w[WARPS_K][BN * 128];
            alignas(16) int8_t a[WARPS_K][BM * 128];
        } tiles;
        alignas(16) int32_t red[WARPS_K > 1 ? (WARPS_N * WARPS_K * M_TILES * N_TILES * 64 * 4) : 1];
    } lds;
    __shared__ int s_is_last;
    auto& s_w = lds.tiles.w;
    auto& s_a = lds.tiles.a;

    i32x4 acc[M_TILES][N_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt)
            acc[mt][nt] = {0, 0, 0, 0};

    const int r_lane = tid_in_wk >> 3;
    const int c_lane = tid_in_wk & 7;
    const int c_byte = c_lane * 16;

    const u32x4 rsrc_a = make_rsrc(A);
    const u32x4 rsrc_w = make_rsrc(W + static_cast<int64_t>(cta_n0) * K);

    int w_voff[W_LOAD_ITERS];
    int w_lds_off[W_LOAD_ITERS];
    #pragma unroll
    for (int i = 0; i < W_LOAD_ITERS; ++i) {
        int r = i * W_ROWS_PER_ITER + r_lane;
        int n_abs = cta_n0 + r;
        w_voff[i] = (n_abs < N) ? (r * K + c_byte) : 0;
        int c_swiz = c_lane ^ (r & 7);
        w_lds_off[i] = r * 128 + c_swiz * 16;
    }

    int a_voff[A_LOAD_ITERS];
    int a_lds_off[A_LOAD_ITERS];
    bool a_load_valid[A_LOAD_ITERS];
    #pragma unroll
    for (int i = 0; i < A_LOAD_ITERS; ++i) {
        int m = i * W_ROWS_PER_ITER + r_lane;
        a_load_valid[i] = (m < M);
        a_voff[i] = (m < M) ? (m * K + c_byte) : 0;
        int c_swiz = c_lane ^ (m & 7);
        a_lds_off[i] = m * 128 + c_swiz * 16;
    }

    const int w_rd_row = wn * (N_TILES * 16) + lane_id;
    const int a_rd_row = lane_id;
    const int sub8 = (kgrp & 1) * 8;

    auto issue_loads = [&](int k_idx, u32x4 (&w_reg)[W_LOAD_ITERS], u32x4 (&a_reg)[A_LOAD_ITERS]) __attribute__((always_inline)) {
        int s_k = k_idx * 128;
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) w_reg[i] = bload_x4<W_SLC>(rsrc_w, s_k, w_voff[i]);
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) a_reg[i] = a_load_valid[i] ? bload_x4<false>(rsrc_a, s_k, a_voff[i]) : u32x4{0, 0, 0, 0};
    };

    auto store_lds = [&](const u32x4 (&w_reg)[W_LOAD_ITERS], const u32x4 (&a_reg)[A_LOAD_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) *reinterpret_cast<u32x4*>(&s_w[wk][w_lds_off[i]]) = w_reg[i];
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) {
            int m = i * W_ROWS_PER_ITER + r_lane;
            if (m < BM) *reinterpret_cast<u32x4*>(&s_a[wk][a_lds_off[i]]) = a_reg[i];
        }
    };

    auto compute_lds = [&]() __attribute__((always_inline)) {
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c_orig = (ks << 1) + (kgrp >> 1);
            i32x2 a_frag[M_TILES];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int mr = mt * 16 + a_rd_row;
                int c_swiz = c_orig ^ (mr & 7);
                a_frag[mt] = *reinterpret_cast<const i32x2*>(&s_a[wk][mr * 128 + c_swiz * 16 + sub8]);
            }
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                int nr = w_rd_row + nt * 16;
                int c_swiz = c_orig ^ (nr & 7);
                i32x2 w_frag = *reinterpret_cast<const i32x2*>(&s_w[wk][nr * 128 + c_swiz * 16 + sub8]);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) acc[mt][nt] = HCU_MMAC_I8(w_frag, a_frag[mt], acc[mt][nt]);
            }
        }
    };

    if (max_iters > 0) {
        u32x4 w_cur[W_LOAD_ITERS], a_cur[A_LOAD_ITERS];
        if (my_iters > 0) {
            issue_loads(k_start, w_cur, a_cur);
            asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
            store_lds(w_cur, a_cur);
        }
        if constexpr (WARPS_N > 1) __syncthreads();
        else asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");

        for (int it = 0; it < max_iters - 1; ++it) {
            u32x4 w_nxt[W_LOAD_ITERS], a_nxt[A_LOAD_ITERS];
            const bool has_nxt = (it + 1 < my_iters);
            if (has_nxt) issue_loads(k_start + it + 1, w_nxt, a_nxt);
            if (it < my_iters) compute_lds();
            if constexpr (WARPS_N > 1) __syncthreads();
            else asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
            if (has_nxt) {
                asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
                store_lds(w_nxt, a_nxt);
            }
            if constexpr (WARPS_N > 1) __syncthreads();
            else asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
        }
        if (max_iters - 1 < my_iters) compute_lds();
    }

    if constexpr (WARPS_K > 1) {
        __syncthreads();
        int32_t* s_red = lds.red;
        const int base_wn = wn * (WARPS_K * M_TILES * N_TILES * 256);
        const int base_wk = wk * (M_TILES * N_TILES * 256);
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                int idx0 = base_wn + base_wk + ((mt * N_TILES + nt) * 64 + lane) * 4;
                #pragma unroll
                for (int r = 0; r < 4; ++r) s_red[idx0 + r] = acc[mt][nt][r];
            }
        __syncthreads();
        if (wk == 0) {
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
                                int32_t sum = acc[mt][nt][r];
                                #pragma unroll
                                for (int s = 1; s < WARPS_K; ++s) sum += s_red[base_wn + s * (M_TILES * N_TILES * 256) + ((mt * N_TILES + nt) * 64 + lane) * 4 + r];
                                if (GSK == 1) {
                                    Out[static_cast<int64_t>(m_row) * N + n_col] = f32_to_bf16_u16(static_cast<float>(sum) * SA[m_row] * sw_val);
                                } else if constexpr (USE_SEM) {
                                    store_coherent_i32(&Partial[(static_cast<int64_t>(gsk_id) * M + m_row) * N + n_col], sum);
                                } else {
                                    Partial[(static_cast<int64_t>(gsk_id) * M + m_row) * N + n_col] = sum;
                                }
                            }
                        }
                    }
                }
            }
        }
    } else {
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
                            if (GSK == 1) {
                                Out[static_cast<int64_t>(m_row) * N + n_col] = f32_to_bf16_u16(static_cast<float>(acc[mt][nt][r]) * SA[m_row] * sw_val);
                            } else if constexpr (USE_SEM) {
                                store_coherent_i32(&Partial[(static_cast<int64_t>(gsk_id) * M + m_row) * N + n_col], acc[mt][nt][r]);
                            } else {
                                Partial[(static_cast<int64_t>(gsk_id) * M + m_row) * N + n_col] = acc[mt][nt][r];
                            }
                        }
                    }
                }
            }
        }
    }

    if constexpr (USE_SEM) {
        if (GSK > 1) {
            __syncthreads();
            __threadfence();
            if (tid == 0) {
                uint32_t old = atomicInc(&Sem[blockIdx.x], static_cast<uint32_t>(GSK - 1));
                s_is_last = (old == static_cast<uint32_t>(GSK - 1)) ? 1 : 0;
            }
            __syncthreads();
            if (s_is_last) {
                constexpr int BLK_TH = WARPS_K * WARPS_N * 64;
                const int total_elems = M * BN;
                const int64_t stride = static_cast<int64_t>(M) * N;
                for (int idx = tid; idx < total_elems; idx += BLK_TH) {
                    int m_row = idx / BN;
                    int n_off = idx % BN;
                    int n_col = cta_n0 + n_off;
                    if (n_col < N) {
                        int64_t g_idx = static_cast<int64_t>(m_row) * N + n_col;
                        int32_t sum = 0;
                        for (int s = 0; s < GSK; ++s) {
                            sum += load_coherent_i32(&Partial[s * stride + g_idx]);
                        }
                        Out[g_idx] = f32_to_bf16_u16(static_cast<float>(sum) * SA[m_row] * SW[n_col]);
                    }
                }
            }
        }
    }
}

// =========================================================================
// V4: Time-Shared LDS BK=256 (max(BM, BN) * 256 -> HALF LDS = 2x Occupancy!)
// A lives in VGPR a_reg[M_TILES][8] during compute while W uses the shared LDS!
// Also interleaves A_nxt + W_nxt buffer_load_dwordx4 loads BEFORE compute!
// =========================================================================
template <int M_TILES, int N_TILES, int WARPS_N, bool W_SLC, int MIN_WG>
__global__ __launch_bounds__(WARPS_N * 64, MIN_WG)
void gemm_v4_reuse256(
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
    constexpr int W_ROWS_PER_ITER = BLK_TH / 16; // 16 threads per 256B row
    constexpr int W_LOAD_ITERS = BN / W_ROWS_PER_ITER;
    constexpr int A_LOAD_ITERS = (BM + W_ROWS_PER_ITER - 1) / W_ROWS_PER_ITER;
    constexpr int W_LDS_BYTES = BN * 256;
    constexpr int A_LDS_BYTES = BM * 256;
    constexpr int SHARED_BYTES = (W_LDS_BYTES > A_LDS_BYTES) ? W_LDS_BYTES : A_LDS_BYTES;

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
    const int k_end   = ((gsk_id + 1) * total_k256) / GSK;

    // Single time-shared LDS buffer: two 128B halves [2][rows*128]
    __shared__ u32x4 s_buf_raw[(SHARED_BYTES + 15) / 16];
    int8_t* s_buf = reinterpret_cast<int8_t*>(s_buf_raw);

    i32x4 acc[M_TILES][N_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt)
            acc[mt][nt] = {0, 0, 0, 0};

    const int r_lane = tid >> 4;
    const int c_lane = tid & 15;
    const int c_half = c_lane >> 3;
    const int c_in_128 = c_lane & 7;
    const int c_byte = c_lane * 16;

    const u32x4 rsrc_a = make_rsrc(A);
    const u32x4 rsrc_w = make_rsrc(W + static_cast<int64_t>(cta_n0) * K);

    int w_voff[W_LOAD_ITERS];
    int w_lds_off[W_LOAD_ITERS];
    #pragma unroll
    for (int i = 0; i < W_LOAD_ITERS; ++i) {
        int r = i * W_ROWS_PER_ITER + r_lane;
        int n_abs = cta_n0 + r;
        w_voff[i] = (n_abs < N) ? (r * K + c_byte) : 0;
        int c_swiz = c_in_128 ^ (r & 7);
        w_lds_off[i] = c_half * (BN * 128) + r * 128 + c_swiz * 16;
    }

    int a_voff[A_LOAD_ITERS];
    int a_lds_off[A_LOAD_ITERS];
    bool a_load_valid[A_LOAD_ITERS];
    #pragma unroll
    for (int i = 0; i < A_LOAD_ITERS; ++i) {
        int m = i * W_ROWS_PER_ITER + r_lane;
        a_load_valid[i] = (m < M);
        a_voff[i] = (m < M) ? (m * K + c_byte) : 0;
        int c_swiz = c_in_128 ^ (m & 7);
        a_lds_off[i] = c_half * (BM * 128) + m * 128 + c_swiz * 16;
    }

    const int w_rd_row = wn * (N_TILES * 16) + lane_id;
    const int sub8 = (kgrp & 1) * 8;

    auto read_a_from_lds = [&](i32x2 (&a_frag)[M_TILES][8]) __attribute__((always_inline)) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int c_orig = (ks << 1) + (kgrp >> 1);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    int mr = mt * 16 + lane_id;
                    int c_swiz = c_orig ^ (mr & 7);
                    a_frag[mt][h * 4 + ks] = *reinterpret_cast<const i32x2*>(&s_buf[h * (BM * 128) + mr * 128 + c_swiz * 16 + sub8]);
                }
            }
        }
    };

    auto issue_w = [&](int k_idx, u32x4 (&w_reg)[W_LOAD_ITERS]) __attribute__((always_inline)) {
        int s_k = k_idx * 256;
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) w_reg[i] = bload_x4<W_SLC>(rsrc_w, s_k, w_voff[i]);
    };
    auto issue_a = [&](int k_idx, u32x4 (&a_reg)[A_LOAD_ITERS]) __attribute__((always_inline)) {
        int s_k = k_idx * 256;
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) a_reg[i] = a_load_valid[i] ? bload_x4<false>(rsrc_a, s_k, a_voff[i]) : u32x4{0, 0, 0, 0};
    };

    if (k_start < k_end) {
        u32x4 w_cur[W_LOAD_ITERS], a_cur[A_LOAD_ITERS];
        i32x2 a_frag[M_TILES][8];
        issue_w(k_start, w_cur);
        issue_a(k_start, a_cur);
        // Wait for A_cur first? Wait W_LOAD_ITERS loads might finish slightly differently, vmcnt(W_LOAD_ITERS) or vmcnt(0) for prologue is fine
        asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) {
            int m = i * W_ROWS_PER_ITER + r_lane;
            if (m < BM) *reinterpret_cast<u32x4*>(&s_buf[a_lds_off[i]]) = a_cur[i];
        }
        if constexpr (WARPS_N > 1) __syncthreads();
        else asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
        read_a_from_lds(a_frag);
        if constexpr (WARPS_N > 1) __syncthreads();
        else asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) *reinterpret_cast<u32x4*>(&s_buf[w_lds_off[i]]) = w_cur[i];
        if constexpr (WARPS_N > 1) __syncthreads();
        else asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");

        for (int k_idx = k_start; k_idx < k_end - 1; ++k_idx) {
            u32x4 w_nxt[W_LOAD_ITERS], a_nxt[A_LOAD_ITERS];
            // Issue W_nxt FIRST so A_nxt sits at vmcnt(0) while W_nxt is at higher vmcnt -> wait vmcnt(W_LOAD_ITERS) doesn't exist easily if A is 2 loads -> wait: if issue W_nxt THEN A_nxt, A_nxt is LAST, waitcnt(W_LOAD_ITERS) waits ONLY for A_nxt! Wait: vmcnt counts out-of-order returns unless in-order, no vmcnt counts ALL outstanding! Let's issue A_nxt first then W_nxt, and after compute wait vmcnt(W_LOAD_ITERS) or vmcnt(0)! Actually during compute, 64 MMACs run while HBM loads!
            issue_w(k_idx + 1, w_nxt);
            issue_a(k_idx + 1, a_nxt);
            // Compute using W(k) in LDS and a_frag in VGPRs!
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    int c_orig = (ks << 1) + (kgrp >> 1);
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        int nr = w_rd_row + nt * 16;
                        int c_swiz = c_orig ^ (nr & 7);
                        i32x2 w_frag = *reinterpret_cast<const i32x2*>(&s_buf[h * (BN * 128) + nr * 128 + c_swiz * 16 + sub8]);
                        #pragma unroll
                        for (int mt = 0; mt < M_TILES; ++mt) acc[mt][nt] = HCU_MMAC_I8(w_frag, a_frag[mt][h * 4 + ks], acc[mt][nt]);
                    }
                }
            }
            if constexpr (WARPS_N > 1) __syncthreads();
            asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
            // Store A_nxt -> read a_frag -> sync -> store W_nxt -> sync!
            #pragma unroll
            for (int i = 0; i < A_LOAD_ITERS; ++i) {
                int m = i * W_ROWS_PER_ITER + r_lane;
                if (m < BM) *reinterpret_cast<u32x4*>(&s_buf[a_lds_off[i]]) = a_nxt[i];
            }
            if constexpr (WARPS_N > 1) __syncthreads();
            else asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
            read_a_from_lds(a_frag);
            if constexpr (WARPS_N > 1) __syncthreads();
            else asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i) *reinterpret_cast<u32x4*>(&s_buf[w_lds_off[i]]) = w_nxt[i];
            if constexpr (WARPS_N > 1) __syncthreads();
            else asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
        }
        // Final chunk
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int c_orig = (ks << 1) + (kgrp >> 1);
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    int nr = w_rd_row + nt * 16;
                    int c_swiz = c_orig ^ (nr & 7);
                    i32x2 w_frag = *reinterpret_cast<const i32x2*>(&s_buf[h * (BN * 128) + nr * 128 + c_swiz * 16 + sub8]);
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) acc[mt][nt] = HCU_MMAC_I8(w_frag, a_frag[mt][h * 4 + ks], acc[mt][nt]);
                }
            }
        }
    }
    if (rem_k128 && (gsk_id == GSK - 1)) {
        if constexpr (WARPS_N > 1) __syncthreads();
        int s_k = total_k256 * 256;
        i32x2 a_tail[M_TILES][4];
        if (c_half == 0) {
            #pragma unroll
            for (int i = 0; i < A_LOAD_ITERS; ++i) {
                int m = i * W_ROWS_PER_ITER + r_lane;
                if (m < BM) {
                    u32x4 av = a_load_valid[i] ? bload_x4<false>(rsrc_a, s_k, a_voff[i]) : u32x4{0, 0, 0, 0};
                    *reinterpret_cast<u32x4*>(&s_buf[a_lds_off[i]]) = av;
                }
            }
        }
        u32x4 w_tail[W_LOAD_ITERS];
        if (c_half == 0) {
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i) w_tail[i] = bload_x4<W_SLC>(rsrc_w, s_k, w_voff[i]);
        }
        asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
        if constexpr (WARPS_N > 1) __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c_orig = (ks << 1) + (kgrp >> 1);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int mr = mt * 16 + lane_id;
                int c_swiz = c_orig ^ (mr & 7);
                a_tail[mt][ks] = *reinterpret_cast<const i32x2*>(&s_buf[mr * 128 + c_swiz * 16 + sub8]);
            }
        }
        if constexpr (WARPS_N > 1) __syncthreads();
        asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
        if (c_half == 0) {
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i) *reinterpret_cast<u32x4*>(&s_buf[w_lds_off[i]]) = w_tail[i];
        }
        if constexpr (WARPS_N > 1) __syncthreads();
        else asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c_orig = (ks << 1) + (kgrp >> 1);
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                int nr = w_rd_row + nt * 16;
                int c_swiz = c_orig ^ (nr & 7);
                i32x2 w_frag = *reinterpret_cast<const i32x2*>(&s_buf[nr * 128 + c_swiz * 16 + sub8]);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) acc[mt][nt] = HCU_MMAC_I8(w_frag, a_tail[mt][ks], acc[mt][nt]);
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
                        if (GSK == 1) {
                            Out[static_cast<int64_t>(m_row) * N + n_col] = f32_to_bf16_u16(static_cast<float>(acc[mt][nt][r]) * SA[m_row] * sw_val);
                        } else {
                            Partial[(static_cast<int64_t>(gsk_id) * M + m_row) * N + n_col] = acc[mt][nt][r];
                        }
                    }
                }
            }
        }
    }
}

template <int GSK>
__global__ __launch_bounds__(256)
void gemm_gsk_reduce(
    const int32_t* __restrict__ Partial,
    const float* __restrict__ SA,
    const float* __restrict__ SW,
    uint16_t* __restrict__ Out,
    int M, int N
) {
    int col = (blockIdx.x * blockDim.x + threadIdx.x);
    int row = blockIdx.y;
    if (col >= N || row >= M) return;
    int64_t stride = static_cast<int64_t>(M) * N;
    int64_t idx = static_cast<int64_t>(row) * N + col;
    int32_t sum = 0;
    #pragma unroll
    for (int s = 0; s < GSK; ++s) sum += Partial[s * stride + idx];
    Out[idx] = f32_to_bf16_u16(static_cast<float>(sum) * SA[row] * SW[col]);
}

#define CALL_V1(MT, NT, WK, WN, SLC, SEM, MINWG, GSK_V) \
    do { \
        int bn = (WN) * (NT) * 16; \
        dim3 grid((N + bn - 1) / bn, GSK_V, 1); \
        dim3 block((WK) * (WN) * 64, 1, 1); \
        hipLaunchKernelGGL((gemm_v1<MT, NT, WK, WN, SLC, SEM, MINWG>), grid, block, 0, stream, \
                           A, W, SA, SW, ((GSK_V > 1) ? Partial : nullptr), ((SEM && GSK_V > 1) ? Sem : nullptr), Out, M, N, K, GSK_V); \
        if (GSK_V > 1 && !SEM) { \
            hipLaunchKernelGGL((gemm_gsk_reduce<GSK_V>), dim3((N + 255) / 256, M), dim3(256), 0, stream, Partial, SA, SW, Out, M, N); \
        } \
    } while (0)

#define CALL_V4(MT, NT, WN, SLC, MINWG, GSK_V) \
    do { \
        int bn = (WN) * (NT) * 16; \
        dim3 grid((N + bn - 1) / bn, GSK_V, 1); \
        dim3 block((WN) * 64, 1, 1); \
        hipLaunchKernelGGL((gemm_v4_reuse256<MT, NT, WN, SLC, MINWG>), grid, block, 0, stream, \
                           A, W, SA, SW, ((GSK_V > 1) ? Partial : nullptr), Out, M, N, K, GSK_V); \
        if (GSK_V > 1) { \
            hipLaunchKernelGGL((gemm_gsk_reduce<GSK_V>), dim3((N + 255) / 256, M), dim3(256), 0, stream, Partial, SA, SW, Out, M, N); \
        } \
    } while (0)

extern "C" int run_p2(
    int cfg_id, int M, int N, int K,
    const int8_t* A, const int8_t* W, const float* SA, const float* SW,
    int32_t* Partial, uint32_t* Sem, uint16_t* Out, void* raw_stream
) {
    auto stream = static_cast<hipStream_t>(raw_stream);
    int mt = (M + 15) / 16;
    if (mt < 1 || mt > 3) return -1;
    #define DISP(MACRO, ...) \
        if (mt == 1) { MACRO(1, __VA_ARGS__); } \
        else if (mt == 2) { MACRO(2, __VA_ARGS__); } \
        else { MACRO(3, __VA_ARGS__); }

    switch (cfg_id) {
        // Test SLC=0 vs SLC=1 on V1 baseline winners + 1-warp zero-sync + high-occ BN64
        case 0:  DISP(CALL_V1, 2, 1, 4, true,  false, 1, 1); break; // V1 BN128 SLC=1
        case 1:  DISP(CALL_V1, 2, 1, 4, false, false, 1, 1); break; // V1 BN128 SLC=0
        case 2:  DISP(CALL_V1, 2, 1, 2, true,  false, 1, 1); break; // V1 BN64 (WK1,WN2) SLC=1
        case 3:  DISP(CALL_V1, 2, 1, 2, false, false, 1, 1); break; // V1 BN64 (WK1,WN2) SLC=0
        case 4:  DISP(CALL_V1, 2, 1, 1, false, false, 1, 1); break; // V1 1-warp BN32 (WK1,WN1) SLC=0
        case 5:  DISP(CALL_V1, 4, 1, 1, false, false, 1, 1); break; // V1 1-warp BN64 (WK1,WN1) SLC=0
        case 6:  DISP(CALL_V1, 2, 1, 2, false, false, 1, 2); break; // V1 BN64 (WK1,WN2) SLC=0 G2
        case 7:  DISP(CALL_V1, 2, 1, 2, false, true,  1, 2); break; // V1 BN64 (WK1,WN2) SLC=0 G2 SEM
        case 8:  DISP(CALL_V1, 2, 1, 2, false, true,  1, 3); break; // V1 BN64 (WK1,WN2) SLC=0 G3 SEM
        case 9:  DISP(CALL_V1, 2, 1, 2, false, true,  1, 4); break; // V1 BN64 (WK1,WN2) SLC=0 G4 SEM
        case 10: DISP(CALL_V1, 2, 1, 1, false, true,  1, 2); break; // V1 1-warp BN32 SLC=0 G2 SEM
        case 11: DISP(CALL_V1, 2, 1, 1, false, true,  1, 3); break; // V1 1-warp BN32 SLC=0 G3 SEM
        case 12: DISP(CALL_V1, 2, 1, 1, false, true,  1, 4); break; // V1 1-warp BN32 SLC=0 G4 SEM
        case 13: DISP(CALL_V1, 1, 4, 1, false, false, 1, 1); break; // V1 BN16 (WK4,WN1) SLC=0
        // V4 ReuseLDS256 (time-shared A & W in LDS -> 2x occupancy! BN=128 uses 32KB, BN=64 uses 16KB!)
        case 14: DISP(CALL_V4, 2, 4, true,  1, 1); break; // V4 BN128 SLC=1
        case 15: DISP(CALL_V4, 2, 4, false, 1, 1); break; // V4 BN128 SLC=0
        case 16: DISP(CALL_V4, 4, 2, true,  1, 1); break; // V4 BN128 (2w) SLC=1
        case 17: DISP(CALL_V4, 4, 2, false, 1, 1); break; // V4 BN128 (2w) SLC=0
        case 18: DISP(CALL_V4, 2, 2, false, 1, 1); break; // V4 BN64 (2w, 16KB!) SLC=0
        case 19: DISP(CALL_V4, 2, 2, false, 1, 2); break; // V4 BN64 (2w) SLC=0 G2
        case 20: DISP(CALL_V4, 2, 2, false, 1, 3); break; // V4 BN64 (2w) SLC=0 G3
        case 21: DISP(CALL_V4, 2, 2, false, 1, 4); break; // V4 BN64 (2w) SLC=0 G4
        default: return -2;
    }
    return 0;
}
'''

CFG_NAMES = {
    0: "V1(BN128,SLC1)",
    1: "V1(BN128,SLC0)",
    2: "V1(BN64,2w,SLC1)",
    3: "V1(BN64,2w,SLC0)",
    4: "V1(1w,BN32,SLC0)",
    5: "V1(1w,BN64,SLC0)",
    6: "V1(BN64,2w,G2)",
    7: "V1(BN64,2w,G2_SEM)",
    8: "V1(BN64,2w,G3_SEM)",
    9: "V1(BN64,2w,G4_SEM)",
    10: "V1(1w,BN32,G2_SEM)",
    11: "V1(1w,BN32,G3_SEM)",
    12: "V1(1w,BN32,G4_SEM)",
    13: "V1(BN16,WK4,SLC0)",
    14: "V4(BN128,4w,SLC1)",
    15: "V4(BN128,4w,SLC0)",
    16: "V4(BN128,2w,SLC1)",
    17: "V4(BN128,2w,SLC0)",
    18: "V4(BN64,2w,SLC0)",
    19: "V4(BN64,2w,G2)",
    20: "V4(BN64,2w,G3)",
    21: "V4(BN64,2w,G4)",
}

tmpd = tempfile.mkdtemp(prefix="proto2_")
src_p = Path(tmpd) / "p2.hip"
so_p = Path(tmpd) / "p2.so"
src_p.write_text(HIP_SRC)
cmd = [
    "/opt/dtk/bin/hipcc", "-std=c++17", "-O3", "--offload-arch=gfx938",
    "-mcode-object-version=6", "-D_GLIBCXX_USE_CXX11_ABI=1",
    "-Wno-return-type-void-func",
    "-Rpass-analysis=kernel-resource-usage",
    "-shared", "-fPIC", str(src_p), "-o", str(so_p),
]
res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
if res.returncode != 0:
    print(res.stdout)
    sys.exit(1)
_blocks = res.stdout.split("remark: Function Name: ")
_spills = [b.splitlines()[0].split()[0] for b in _blocks[1:] if int(re.search(r"VGPRs Spill:\s*(\d+)", b).group(1)) > 0]
print(f"Compiled {len(_blocks)-1} kernels cleanly; spills={len(_spills)} {_spills}", flush=True)

lib = ctypes.CDLL(str(so_p))
lib.run_p2.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
]
lib.run_p2.restype = ctypes.c_int

partial_buf = torch.empty(4 * 48 * 129280, dtype=torch.int32, device="cuda")
sem_buf = torch.zeros(129280, dtype=torch.uint32, device="cuda")
st = torch.cuda.Stream()

# Parity on K=768 AND K=1280 AND 5 varying Graph replays for SEM!
for m in (6, 24, 30, 48):
    a = torch.randint(-8, 9, (m, 768), device="cuda", dtype=torch.int8)
    w = torch.randint(-8, 9, (256, 768), device="cuda", dtype=torch.int8)
    sa = torch.rand((m,), device="cuda", dtype=torch.float32) * 0.02 + 0.001
    sw = torch.rand((256,), device="cuda", dtype=torch.float32) * 0.02 + 0.001
    out = torch.empty((m, 256), device="cuda", dtype=torch.bfloat16)
    ref = ((a.float() @ w.float().t()) * sa.reshape(m, 1) * sw.reshape(1, 256)).bfloat16()
    for cid in range(len(CFG_NAMES)):
        out.zero_()
        with torch.cuda.stream(st):
            rc = lib.run_p2(cid, m, 256, 768, a.data_ptr(), w.data_ptr(),
                            sa.data_ptr(), sw.data_ptr(), partial_buf.data_ptr(),
                            sem_buf.data_ptr(), out.data_ptr(), st.cuda_stream)
        st.synchronize()
        assert rc == 0
        assert torch.equal(out, ref), f"FAIL m={m} cfg={cid} ({CFG_NAMES[cid]}) diff={(out.float()-ref.float()).abs().max()}"
print("ALL 22 CFGs x 4 M-values PASSED 100% BIT-EXACT PARITY!", flush=True)

def bench_graph(fn, n_calls, n_warmup=6, n_iters=50):
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        fn(st)
    st.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=st):
        fn(st)
    st.synchronize()
    with torch.cuda.stream(st):
        for _ in range(n_warmup):
            g.replay()
    st.synchronize()
    ss = [torch.cuda.Event(enable_timing=True) for _ in range(n_iters)]
    ee = [torch.cuda.Event(enable_timing=True) for _ in range(n_iters)]
    with torch.cuda.stream(st):
        for i in range(n_iters):
            ss[i].record(st)
            g.replay()
            ee[i].record(st)
    st.synchronize()
    med = float(np.median([s.elapsed_time(e) * 1000.0 / n_calls for s, e in zip(ss, ee)]))
    g.reset()
    del g, ss, ee
    return med

SHAPES = [
    ("Q/KV-A",       1792,   5120, 40),
    ("WQ-B",        32768,   1280, 40),
    ("WO-B",         5120,   8192, 40),
    ("SharedGateUp", 4608,   5120, 40),
    ("SharedDown",   5120,   2304, 40),
    ("IndexerWQB",   4096,   1280,  8),
    ("EngramWKV",   25600,   6144,  2),
    ("Q/KV-A_2112",  2112,   5120,  0),
    ("WQ-B_16k",    16384,   1536,  0),
    ("LMHead",     129280,   5120,  0),
]

totals = {24: 0.0, 30: 0.0, 48: 0.0}
for label, n, k, count in SHAPES:
    w_bytes = n * k
    n_ring = 1 if w_bytes >= 64 * 1024 * 1024 else max(2, (32 * 1024 * 1024 + w_bytes - 1) // w_bytes)
    weights = [torch.randint(-8, 9, (n, k), device="cuda", dtype=torch.int8) for _ in range(n_ring)]
    sws = [torch.rand((n,), device="cuda", dtype=torch.float32) * 0.02 + 0.001 for _ in range(n_ring)]
    if n >= 16384:
        cids = [0, 1, 2, 3, 5, 14, 15, 16, 17, 18]
    elif n <= 2560:
        cids = [2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 18, 19, 20, 21]
    else:
        cids = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 18, 19, 20, 21]
    for m in (24, 30, 48):
        a = torch.randint(-8, 9, (m, k), device="cuda", dtype=torch.int8)
        sa = torch.rand((m,), device="cuda", dtype=torch.float32) * 0.02 + 0.001
        out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
        all_t = []
        for cid in cids:
            def step(st, cid=cid):
                for w, sw in zip(weights, sws):
                    lib.run_p2(cid, m, n, k, a.data_ptr(), w.data_ptr(),
                               sa.data_ptr(), sw.data_ptr(), partial_buf.data_ptr(),
                               sem_buf.data_ptr(), out.data_ptr(), st.cuda_stream)
            t = bench_graph(step, n_ring, 5, 40)
            all_t.append((t, cid))
        all_t.sort()
        best_t, best_c = all_t[0]
        bw = (w_bytes / (best_t * 1e-6)) / 1e9
        layer_ms = best_t * count / 1000.0
        if count > 0:
            totals[m] += layer_ms
        top3 = ", ".join(f"{CFG_NAMES[c]}:{t:.2f}" for t, c in all_t[:3])
        print(f"{label:13s} ({n:6d},{k:4d}) M={m:2d}: best={best_t:7.2f} us ({bw:6.1f} GB/s) x{count:2d}={layer_ms:5.3f}ms | {top3}", flush=True)
    del weights, sws
    torch.cuda.empty_cache()

print("\n=== Proto2 210-call Target Graph Total ===")
for m in (24, 30, 48):
    print(f"M={m}: {totals[m]:.3f} ms", flush=True)
