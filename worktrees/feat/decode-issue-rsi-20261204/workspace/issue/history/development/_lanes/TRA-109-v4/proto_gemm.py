#!/usr/bin/env python3
"""Prototype & benchmark gfx938 native HIP MMAC W8A8 GEMM architectures on HCU[6]."""
import ctypes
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

__device__ __forceinline__ uint16_t f32_to_bf16_u16(float x) {
    uint16_t b;
    asm volatile("v_cvt_bf16_f32 %0, %1\n\t" : "=v"(b) : "v"(x));
    return b;
}

// =========================================================================
// Kernel 0: Pure HBM read roof (buffer_load_dwordx4 slc)
// =========================================================================
__global__ __launch_bounds__(256)
void bench_read_roof_kernel(const int8_t* __restrict__ W, uint64_t bytes, uint64_t* __restrict__ sink) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int n_blocks = gridDim.x;
    const u32x4 rsrc = make_rsrc(W);
    uint64_t acc = 0;
    const uint64_t total_vec = bytes >> 4;
    const uint64_t stride = static_cast<uint64_t>(n_blocks) * 256;
    for (uint64_t idx = static_cast<uint64_t>(bid) * 256 + tid; idx < total_vec; idx += stride) {
        uint64_t byte_off = idx << 4;
        uint32_t hi = static_cast<uint32_t>(byte_off >> 31);
        int s_off = static_cast<int>(hi) * 0x40000000; // avoid int32 wrap
        int v_off = static_cast<int>(byte_off & 0x7FFFFFFFull);
        u32x4 v = bload_x4<true>(rsrc, 0, static_cast<int>(byte_off));
        acc += v[0];
    }
    if (acc == 0xdeadbeefULL) *sink = acc;
}

// =========================================================================
// Variant 1: Coalesced-K buffer_load_dwordx4<SLC> -> Swizzled LDS (W & A)
// Supports intra-CTA WARPS_K (zero Stage-2!) AND optional Global Split-K (GSK)
// =========================================================================
template <int M_TILES, int N_TILES, int WARPS_K, int WARPS_N, int BK_STEPS, int MIN_WG>
__global__ __launch_bounds__(WARPS_K * WARPS_N * 64, MIN_WG)
void int8_gemm_lds_v1(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ W,
    const float* __restrict__ SA,
    const float* __restrict__ SW,
    int32_t* __restrict__ Partial, // nullptr when GSK==1
    uint16_t* __restrict__ Out,    // [M, N] bf16
    int M, int N, int K, int GSK
) {
    constexpr int BM = M_TILES * 16;
    constexpr int BN = WARPS_N * N_TILES * 16;
    constexpr int BK = 128; // 128 bytes = exact HBM/L2 cache line
    constexpr int THREADS_PER_KGRP = WARPS_N * 64;
    constexpr int W_ROWS_PER_ITER = THREADS_PER_KGRP / 8; // 8 threads per 128B row
    constexpr int W_LOAD_ITERS = BN / W_ROWS_PER_ITER;
    constexpr int A_LOAD_ITERS = (BM + W_ROWS_PER_ITER - 1) / W_ROWS_PER_ITER;

    static_assert(BN % W_ROWS_PER_ITER == 0);
    static_assert(BK == 128);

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

    // LDS for W and A per wk-group, unioned with intra-CTA reduction buffer!
    // Swizzled 128B rows: chunk_swiz = chunk ^ (row & 7)
    __shared__ union {
        struct {
            alignas(16) int8_t w[WARPS_K][BN * 128];
            alignas(16) int8_t a[WARPS_K][BM * 128];
        } tiles;
        alignas(16) int32_t red[WARPS_K > 1 ? (WARPS_N * WARPS_K * M_TILES * N_TILES * 64 * 4) : 1];
    } lds;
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

    // Precompute MMAC ds_read offsets
    const int w_rd_row = wn * (N_TILES * 16) + lane_id;
    const int a_rd_row = lane_id;
    const int sub8 = (kgrp & 1) * 8;

    auto issue_loads = [&](int k_idx, u32x4 (&w_reg)[W_LOAD_ITERS], u32x4 (&a_reg)[A_LOAD_ITERS]) __attribute__((always_inline)) {
        int s_k = k_idx * 128;
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) {
            w_reg[i] = bload_x4<true>(rsrc_w, s_k, w_voff[i]);
        }
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) {
            a_reg[i] = a_load_valid[i] ? bload_x4<false>(rsrc_a, s_k, a_voff[i]) : u32x4{0, 0, 0, 0};
        }
    };

    auto store_lds = [&](const u32x4 (&w_reg)[W_LOAD_ITERS], const u32x4 (&a_reg)[A_LOAD_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) {
            *reinterpret_cast<u32x4*>(&s_w[wk][w_lds_off[i]]) = w_reg[i];
        }
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) {
            int m = i * W_ROWS_PER_ITER + r_lane;
            if (m < BM) {
                *reinterpret_cast<u32x4*>(&s_a[wk][a_lds_off[i]]) = a_reg[i];
            }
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
                for (int mt = 0; mt < M_TILES; ++mt) {
                    acc[mt][nt] = HCU_MMAC_I8(w_frag, a_frag[mt], acc[mt][nt]);
                }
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
        if constexpr (WARPS_N > 1) {
            __syncthreads();
        } else {
            asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
        }

        for (int it = 0; it < max_iters - 1; ++it) {
            u32x4 w_nxt[W_LOAD_ITERS], a_nxt[A_LOAD_ITERS];
            const bool has_nxt = (it + 1 < my_iters);
            if (has_nxt) issue_loads(k_start + it + 1, w_nxt, a_nxt);
            if (it < my_iters) compute_lds();
            if constexpr (WARPS_N > 1) __syncthreads();
            if (has_nxt) {
                asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
                store_lds(w_nxt, a_nxt);
            }
            if constexpr (WARPS_N > 1) {
                __syncthreads();
            } else {
                asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
            }
        }
        if (max_iters - 1 < my_iters) compute_lds();
    }

    // Intra-CTA K reduction across WARPS_K using LDS (reuse s_w memory? Or separate tiny buffer)
    if constexpr (WARPS_K > 1) {
        // Wait for compute_lds before reusing LDS
        __syncthreads();
        int32_t* s_red = lds.red;
        // Layout: [wn][wk][mt][nt][64][4]
        const int base_wn = wn * (WARPS_K * M_TILES * N_TILES * 256);
        const int base_wk = wk * (M_TILES * N_TILES * 256);
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                int idx0 = base_wn + base_wk + ((mt * N_TILES + nt) * 64 + lane) * 4;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    s_red[idx0 + r] = acc[mt][nt][r];
                }
            }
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
                                for (int s = 1; s < WARPS_K; ++s) {
                                    int idx_s = base_wn + s * (M_TILES * N_TILES * 256) + ((mt * N_TILES + nt) * 64 + lane) * 4 + r;
                                    sum += s_red[idx_s];
                                }
                                if (GSK == 1) {
                                    float val = static_cast<float>(sum) * SA[m_row] * sw_val;
                                    Out[static_cast<int64_t>(m_row) * N + n_col] = f32_to_bf16_u16(val);
                                } else {
                                    int64_t p_off = (static_cast<int64_t>(gsk_id) * M + m_row) * N + n_col;
                                    Partial[p_off] = sum;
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
                                float val = static_cast<float>(acc[mt][nt][r]) * SA[m_row] * sw_val;
                                Out[static_cast<int64_t>(m_row) * N + n_col] = f32_to_bf16_u16(val);
                            } else {
                                int64_t p_off = (static_cast<int64_t>(gsk_id) * M + m_row) * N + n_col;
                                Partial[p_off] = acc[mt][nt][r];
                            }
                        }
                    }
                }
            }
        }
    }
}

// =========================================================================
// Variant 2: Direct-VGPR 100% Coalesced 128B loads (SLC) -> ds_bpermute (ZERO LDS for W!)
// Only A uses tiny LDS (BM * 128 bytes * WARPS_K) -> maximizes CU occupancy!
// =========================================================================
template <int M_TILES, int N_TILES, int WARPS_K, int WARPS_N, int MIN_WG>
__global__ __launch_bounds__(WARPS_K * WARPS_N * 64, MIN_WG)
void int8_gemm_bperm_v2(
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
    constexpr int THREADS_PER_KGRP = WARPS_N * 64;
    constexpr int A_ROWS_PER_ITER = THREADS_PER_KGRP / 8;
    constexpr int A_LOAD_ITERS = (BM + A_ROWS_PER_ITER - 1) / A_ROWS_PER_ITER;
    constexpr int W_WARP_LOADS = N_TILES * 2;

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
        alignas(16) int8_t a[WARPS_K][BM * 128];
        alignas(16) int32_t red[WARPS_K > 1 ? WARPS_N : 1][WARPS_K][M_TILES][N_TILES][64][4];
    } lds2;
    auto& s_a = lds2.a;

    i32x4 acc[M_TILES][N_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt)
            acc[mt][nt] = {0, 0, 0, 0};

    const u32x4 rsrc_a = make_rsrc(A);
    const u32x4 rsrc_w = make_rsrc(W + static_cast<int64_t>(warp_n0) * K);

    const int r_w = lane >> 3;
    const int c_w = lane & 7;
    int w_voff[W_WARP_LOADS];
    #pragma unroll
    for (int i = 0; i < W_WARP_LOADS; ++i) {
        int r_rel = i * 8 + r_w;
        int n_abs = warp_n0 + r_rel;
        w_voff[i] = (n_abs < N) ? (r_rel * K + c_w * 16) : 0;
    }

    const int r_lane = tid_in_wk >> 3;
    const int c_lane = tid_in_wk & 7;
    const int c_byte = c_lane * 16;
    int a_voff[A_LOAD_ITERS];
    int a_lds_off[A_LOAD_ITERS];
    bool a_load_valid[A_LOAD_ITERS];
    #pragma unroll
    for (int i = 0; i < A_LOAD_ITERS; ++i) {
        int m = i * A_ROWS_PER_ITER + r_lane;
        a_load_valid[i] = (m < M);
        a_voff[i] = (m < M) ? (m * K + c_byte) : 0;
        int c_swiz = c_lane ^ (m & 7);
        a_lds_off[i] = m * 128 + c_swiz * 16;
    }

    const int sub8 = (kgrp & 1) * 8;
    const bool use_hi_w = (lane & 8) != 0;
    const bool use_hi_dw = (kgrp & 1) != 0;

    auto issue_loads = [&](int k_idx, u32x4 (&w_reg)[W_WARP_LOADS], u32x4 (&a_reg)[A_LOAD_ITERS]) __attribute__((always_inline)) {
        int s_k = k_idx * 128;
        #pragma unroll
        for (int i = 0; i < W_WARP_LOADS; ++i) {
            w_reg[i] = bload_x4<true>(rsrc_w, s_k, w_voff[i]);
        }
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) {
            a_reg[i] = a_load_valid[i] ? bload_x4<false>(rsrc_a, s_k, a_voff[i]) : u32x4{0, 0, 0, 0};
        }
    };

    auto store_a_lds = [&](const u32x4 (&a_reg)[A_LOAD_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) {
            int m = i * A_ROWS_PER_ITER + r_lane;
            if (m < BM) *reinterpret_cast<u32x4*>(&s_a[wk][a_lds_off[i]]) = a_reg[i];
        }
    };

    auto compute = [&](const u32x4 (&w_reg)[W_WARP_LOADS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c_orig = (ks << 1) + (kgrp >> 1);
            int src_addr = ((lane & 7) * 8 + c_orig) * 4;
            i32x2 a_frag[M_TILES];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int mr = mt * 16 + lane_id;
                int c_swiz = c_orig ^ (mr & 7);
                a_frag[mt] = *reinterpret_cast<const i32x2*>(&s_a[wk][mr * 128 + c_swiz * 16 + sub8]);
            }
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const u32x4& wlo = w_reg[nt * 2];
                const u32x4& whi = w_reg[nt * 2 + 1];
                int32_t p0 = __builtin_amdgcn_ds_bpermute(src_addr, static_cast<int32_t>(wlo[0]));
                int32_t p1 = __builtin_amdgcn_ds_bpermute(src_addr, static_cast<int32_t>(wlo[1]));
                int32_t p2 = __builtin_amdgcn_ds_bpermute(src_addr, static_cast<int32_t>(wlo[2]));
                int32_t p3 = __builtin_amdgcn_ds_bpermute(src_addr, static_cast<int32_t>(wlo[3]));
                int32_t q0 = __builtin_amdgcn_ds_bpermute(src_addr, static_cast<int32_t>(whi[0]));
                int32_t q1 = __builtin_amdgcn_ds_bpermute(src_addr, static_cast<int32_t>(whi[1]));
                int32_t q2 = __builtin_amdgcn_ds_bpermute(src_addr, static_cast<int32_t>(whi[2]));
                int32_t q3 = __builtin_amdgcn_ds_bpermute(src_addr, static_cast<int32_t>(whi[3]));
                int32_t lo_f0 = use_hi_dw ? p2 : p0;
                int32_t lo_f1 = use_hi_dw ? p3 : p1;
                int32_t hi_f0 = use_hi_dw ? q2 : q0;
                int32_t hi_f1 = use_hi_dw ? q3 : q1;
                i32x2 wf;
                wf[0] = use_hi_w ? hi_f0 : lo_f0;
                wf[1] = use_hi_w ? hi_f1 : lo_f1;
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    acc[mt][nt] = HCU_MMAC_I8(wf, a_frag[mt], acc[mt][nt]);
                }
            }
        }
    };

    if (max_iters > 0) {
        u32x4 w_cur[W_WARP_LOADS], a_cur[A_LOAD_ITERS];
        if (my_iters > 0) {
            issue_loads(k_start, w_cur, a_cur);
            asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
            store_a_lds(a_cur);
        }
        if constexpr (WARPS_N > 1) __syncthreads();
        else asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");

        for (int it = 0; it < max_iters - 1; ++it) {
            u32x4 w_nxt[W_WARP_LOADS], a_nxt[A_LOAD_ITERS];
            const bool has_nxt = (it + 1 < my_iters);
            if (has_nxt) issue_loads(k_start + it + 1, w_nxt, a_nxt);
            if (it < my_iters) compute(w_cur);
            if constexpr (WARPS_N > 1) __syncthreads();
            if (has_nxt) {
                asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
                store_a_lds(a_nxt);
                #pragma unroll
                for (int i = 0; i < W_WARP_LOADS; ++i) w_cur[i] = w_nxt[i];
            }
            if constexpr (WARPS_N > 1) __syncthreads();
            else asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
        }
        if (max_iters - 1 < my_iters) compute(w_cur);
    }

    if constexpr (WARPS_K > 1) {
        __syncthreads();
        auto& s_red = lds2.red;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt)
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    s_red[wn][wk][mt][nt][lane][r] = acc[mt][nt][r];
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
                                for (int s = 1; s < WARPS_K; ++s) sum += s_red[wn][s][mt][nt][lane][r];
                                if (GSK == 1) {
                                    Out[static_cast<int64_t>(m_row) * N + n_col] = f32_to_bf16_u16(static_cast<float>(sum) * SA[m_row] * sw_val);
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
                            } else {
                                Partial[(static_cast<int64_t>(gsk_id) * M + m_row) * N + n_col] = acc[mt][nt][r];
                            }
                        }
                    }
                }
            }
        }
    }
}

// =========================================================================
// Variant 3: V1_LDS with 256B K-tile (BK=256) to issue 2x HBM prefetch per iter
// =========================================================================
template <int M_TILES, int N_TILES, int WARPS_K, int WARPS_N, int MIN_WG>
__global__ __launch_bounds__(WARPS_K * WARPS_N * 64, MIN_WG)
void int8_gemm_lds256_v3(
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
    constexpr int THREADS_PER_KGRP = WARPS_N * 64;
    constexpr int W_ROWS_PER_ITER = THREADS_PER_KGRP / 16; // 16 threads per 256B row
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

    const int total_k256 = K >> 8;
    const int rem_k128 = (K >> 7) & 1;
    const int total_slices = GSK * WARPS_K;
    const int slice_id = gsk_id * WARPS_K + wk;
    const int k_start = (slice_id * total_k256) / total_slices;
    const int k_end   = ((slice_id + 1) * total_k256) / total_slices;
    const int my_iters = k_end - k_start;
    const int cta_k0 = ((gsk_id * WARPS_K) * total_k256) / total_slices;
    const int cta_k1 = (((gsk_id + 1) * WARPS_K) * total_k256) / total_slices;
    const int max_iters = (cta_k1 - cta_k0 + WARPS_K - 1) / WARPS_K;

    __shared__ union {
        struct {
            alignas(16) int8_t w[WARPS_K][2][BN * 128];
            alignas(16) int8_t a[WARPS_K][2][BM * 128];
        } tiles;
        alignas(16) int32_t red[WARPS_K > 1 ? (WARPS_N * WARPS_K * M_TILES * N_TILES * 64 * 4) : 1];
    } lds3;
    auto& s_w = lds3.tiles.w;
    auto& s_a = lds3.tiles.a;

    i32x4 acc[M_TILES][N_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt)
            acc[mt][nt] = {0, 0, 0, 0};

    const int r_lane = tid_in_wk >> 4;
    const int c_lane = tid_in_wk & 15;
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
        int c_swiz = c_in_128 ^ (m & 7);
        a_lds_off[i] = m * 128 + c_swiz * 16;
    }

    const int w_rd_row = wn * (N_TILES * 16) + lane_id;
    const int a_rd_row = lane_id;
    const int sub8 = (kgrp & 1) * 8;

    auto issue_loads = [&](int k_idx, u32x4 (&w_reg)[W_LOAD_ITERS], u32x4 (&a_reg)[A_LOAD_ITERS]) __attribute__((always_inline)) {
        int s_k = k_idx * 256;
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) w_reg[i] = bload_x4<true>(rsrc_w, s_k, w_voff[i]);
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) a_reg[i] = a_load_valid[i] ? bload_x4<false>(rsrc_a, s_k, a_voff[i]) : u32x4{0, 0, 0, 0};
    };

    auto store_lds = [&](const u32x4 (&w_reg)[W_LOAD_ITERS], const u32x4 (&a_reg)[A_LOAD_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) *reinterpret_cast<u32x4*>(&s_w[wk][c_half][w_lds_off[i]]) = w_reg[i];
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) {
            int m = i * W_ROWS_PER_ITER + r_lane;
            if (m < BM) *reinterpret_cast<u32x4*>(&s_a[wk][c_half][a_lds_off[i]]) = a_reg[i];
        }
    };

    auto compute_lds = [&]() __attribute__((always_inline)) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int c_orig = (ks << 1) + (kgrp >> 1);
                i32x2 a_frag[M_TILES];
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    int mr = mt * 16 + a_rd_row;
                    int c_swiz = c_orig ^ (mr & 7);
                    a_frag[mt] = *reinterpret_cast<const i32x2*>(&s_a[wk][h][mr * 128 + c_swiz * 16 + sub8]);
                }
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    int nr = w_rd_row + nt * 16;
                    int c_swiz = c_orig ^ (nr & 7);
                    i32x2 w_frag = *reinterpret_cast<const i32x2*>(&s_w[wk][h][nr * 128 + c_swiz * 16 + sub8]);
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) acc[mt][nt] = HCU_MMAC_I8(w_frag, a_frag[mt], acc[mt][nt]);
                }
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
            if (has_nxt) {
                asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
                store_lds(w_nxt, a_nxt);
            }
            if constexpr (WARPS_N > 1) __syncthreads();
            else asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
        }
        if (max_iters - 1 < my_iters) compute_lds();
    }
    if (rem_k128) {
        if constexpr (WARPS_N > 1) __syncthreads();
        if (slice_id == total_slices - 1) {
            int s_k = total_k256 * 256;
            if (c_half == 0) {
                #pragma unroll
                for (int i = 0; i < W_LOAD_ITERS; ++i) {
                    u32x4 wv = bload_x4<true>(rsrc_w, s_k, w_voff[i]);
                    *reinterpret_cast<u32x4*>(&s_w[wk][0][w_lds_off[i]]) = wv;
                }
                #pragma unroll
                for (int i = 0; i < A_LOAD_ITERS; ++i) {
                    int m = i * W_ROWS_PER_ITER + r_lane;
                    if (m < BM) {
                        u32x4 av = a_load_valid[i] ? bload_x4<false>(rsrc_a, s_k, a_voff[i]) : u32x4{0, 0, 0, 0};
                        *reinterpret_cast<u32x4*>(&s_a[wk][0][a_lds_off[i]]) = av;
                    }
                }
            }
            asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\t" ::: "memory");
        }
        if constexpr (WARPS_N > 1) __syncthreads();
        if (slice_id == total_slices - 1) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int c_orig = (ks << 1) + (kgrp >> 1);
                i32x2 a_frag[M_TILES];
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    int mr = mt * 16 + a_rd_row;
                    int c_swiz = c_orig ^ (mr & 7);
                    a_frag[mt] = *reinterpret_cast<const i32x2*>(&s_a[wk][0][mr * 128 + c_swiz * 16 + sub8]);
                }
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    int nr = w_rd_row + nt * 16;
                    int c_swiz = c_orig ^ (nr & 7);
                    i32x2 w_frag = *reinterpret_cast<const i32x2*>(&s_w[wk][0][nr * 128 + c_swiz * 16 + sub8]);
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) acc[mt][nt] = HCU_MMAC_I8(w_frag, a_frag[mt], acc[mt][nt]);
                }
            }
        }
    }

    if constexpr (WARPS_K > 1) {
        __syncthreads();
        auto& s_red = lds3.red;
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
                                for (int s = 1; s < WARPS_K; ++s) {
                                    int idx_s = base_wn + s * (M_TILES * N_TILES * 256) + ((mt * N_TILES + nt) * 64 + lane) * 4 + r;
                                    sum += s_red[idx_s];
                                }
                                if (GSK == 1) Out[static_cast<int64_t>(m_row) * N + n_col] = f32_to_bf16_u16(static_cast<float>(sum) * SA[m_row] * sw_val);
                                else Partial[(static_cast<int64_t>(gsk_id) * M + m_row) * N + n_col] = sum;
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
                            if (GSK == 1) Out[static_cast<int64_t>(m_row) * N + n_col] = f32_to_bf16_u16(static_cast<float>(acc[mt][nt][r]) * SA[m_row] * sw_val);
                            else Partial[(static_cast<int64_t>(gsk_id) * M + m_row) * N + n_col] = acc[mt][nt][r];
                        }
                    }
                }
            }
        }
    }
}

template <int GSK>
__global__ __launch_bounds__(256)
void int8_gemm_gsk_reduce(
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

extern "C" void run_roof(const int8_t* W, uint64_t bytes, uint64_t* sink, void* raw_stream) {
    hipLaunchKernelGGL(bench_read_roof_kernel, dim3(256), dim3(256), 0, static_cast<hipStream_t>(raw_stream), W, bytes, sink);
}

#define CALL_V1(MT, NT, WK, WN, MINWG, GSK_V) \
    do { \
        int bn = (WN) * (NT) * 16; \
        dim3 grid((N + bn - 1) / bn, GSK_V, 1); \
        dim3 block((WK) * (WN) * 64, 1, 1); \
        hipLaunchKernelGGL((int8_gemm_lds_v1<MT, NT, WK, WN, 1, MINWG>), grid, block, 0, stream, \
                           A, W, SA, SW, (GSK_V > 1 ? Partial : nullptr), Out, M, N, K, GSK_V); \
        if (GSK_V > 1) { \
            hipLaunchKernelGGL((int8_gemm_gsk_reduce<GSK_V>), dim3((N + 255) / 256, M), dim3(256), 0, stream, Partial, SA, SW, Out, M, N); \
        } \
    } while (0)

#define CALL_V2(MT, NT, WK, WN, MINWG, GSK_V) \
    do { \
        int bn = (WN) * (NT) * 16; \
        dim3 grid((N + bn - 1) / bn, GSK_V, 1); \
        dim3 block((WK) * (WN) * 64, 1, 1); \
        hipLaunchKernelGGL((int8_gemm_bperm_v2<MT, NT, WK, WN, MINWG>), grid, block, 0, stream, \
                           A, W, SA, SW, (GSK_V > 1 ? Partial : nullptr), Out, M, N, K, GSK_V); \
        if (GSK_V > 1) { \
            hipLaunchKernelGGL((int8_gemm_gsk_reduce<GSK_V>), dim3((N + 255) / 256, M), dim3(256), 0, stream, Partial, SA, SW, Out, M, N); \
        } \
    } while (0)

#define CALL_V3(MT, NT, WK, WN, MINWG, GSK_V) \
    do { \
        int bn = (WN) * (NT) * 16; \
        dim3 grid((N + bn - 1) / bn, GSK_V, 1); \
        dim3 block((WK) * (WN) * 64, 1, 1); \
        hipLaunchKernelGGL((int8_gemm_lds256_v3<MT, NT, WK, WN, MINWG>), grid, block, 0, stream, \
                           A, W, SA, SW, (GSK_V > 1 ? Partial : nullptr), Out, M, N, K, GSK_V); \
        if (GSK_V > 1) { \
            hipLaunchKernelGGL((int8_gemm_gsk_reduce<GSK_V>), dim3((N + 255) / 256, M), dim3(256), 0, stream, Partial, SA, SW, Out, M, N); \
        } \
    } while (0)

extern "C" int run_proto(
    int cfg_id, int M, int N, int K,
    const int8_t* A, const int8_t* W, const float* SA, const float* SW,
    int32_t* Partial, uint16_t* Out, void* raw_stream
) {
    auto stream = static_cast<hipStream_t>(raw_stream);
    int mt = (M + 15) / 16;
    if (mt < 1 || mt > 4) return -1;
    #define DISPATCH_MT(MACRO, ...) \
        if (mt == 1) { MACRO(1, __VA_ARGS__); } \
        else if (mt == 2) { MACRO(2, __VA_ARGS__); } \
        else if (mt == 3) { MACRO(3, __VA_ARGS__); } \
        else { MACRO(4, __VA_ARGS__); }

    switch (cfg_id) {
        // V1 (LDS_W + LDS_A, BK=128)
        case 0:  DISPATCH_MT(CALL_V1, 2, 1, 2, 2, 1); break; // BN=32, 2w (WK=1, WN=2)
        case 1:  DISPATCH_MT(CALL_V1, 2, 2, 2, 2, 1); break; // BN=64, 4w (WK=2, WN=2)
        case 2:  DISPATCH_MT(CALL_V1, 2, 4, 1, 1, 1); break; // BN=32, 4w (WK=4, WN=1)
        case 3:  DISPATCH_MT(CALL_V1, 1, 4, 2, 2, 1); break; // BN=32, 8w (WK=4, WN=2)
        case 4:  DISPATCH_MT(CALL_V1, 2, 1, 4, 2, 1); break; // BN=128, 4w (WK=1, WN=4)
        case 5:  DISPATCH_MT(CALL_V1, 4, 1, 2, 1, 1); break; // BN=128, 2w (WK=1, WN=2)
        case 6:  DISPATCH_MT(CALL_V1, 2, 2, 4, 1, 1); break; // BN=128, 8w (WK=2, WN=4)
        case 7:  DISPATCH_MT(CALL_V1, 1, 4, 1, 2, 1); break; // BN=16, 4w (WK=4, WN=1)
        case 8:  DISPATCH_MT(CALL_V1, 2, 1, 2, 2, 2); break; // BN=32, 2w, GSK=2
        case 9:  DISPATCH_MT(CALL_V1, 2, 2, 2, 2, 2); break; // BN=64, 4w, GSK=2
        case 10: DISPATCH_MT(CALL_V1, 2, 2, 2, 1, 3); break; // BN=64, 4w, GSK=3
        case 11: DISPATCH_MT(CALL_V1, 2, 2, 2, 1, 4); break; // BN=64, 4w, GSK=4
        case 12: DISPATCH_MT(CALL_V1, 4, 2, 2, 1, 1); break; // BN=128, 4w (WK=2, WN=2)
        case 13: DISPATCH_MT(CALL_V1, 4, 1, 4, 1, 1); break; // BN=256, 4w (WK=1, WN=4)
        // V2 (BPERM_W + LDS_A, BK=128, 0 LDS for W)
        case 14: DISPATCH_MT(CALL_V2, 2, 2, 2, 1, 1); break; // BN=64, 4w (WK=2, WN=2)
        case 15: DISPATCH_MT(CALL_V2, 2, 1, 4, 1, 1); break; // BN=128, 4w (WK=1, WN=4)
        case 16: DISPATCH_MT(CALL_V2, 4, 1, 2, 1, 1); break; // BN=128, 2w (WK=1, WN=2)
        case 17: DISPATCH_MT(CALL_V2, 2, 4, 1, 1, 1); break; // BN=32, 4w (WK=4, WN=1)
        case 18: DISPATCH_MT(CALL_V2, 2, 2, 2, 1, 2); break; // BN=64, 4w, GSK=2
        // V3 (LDS256_W + LDS256_A, BK=256)
        case 19: DISPATCH_MT(CALL_V3, 2, 1, 2, 1, 1); break; // BN=32, 2w (WK=1, WN=2)
        case 20: DISPATCH_MT(CALL_V3, 2, 2, 2, 1, 1); break; // BN=64, 4w (WK=2, WN=2)
        case 21: DISPATCH_MT(CALL_V3, 2, 1, 4, 1, 1); break; // BN=128, 4w (WK=1, WN=4)
        case 22: DISPATCH_MT(CALL_V3, 1, 2, 2, 1, 1); break; // BN=32, 4w (WK=2, WN=2)
        default: return -2;
    }
    return 0;
}
'''

CFG_NAMES = {
    0: "V1_LDS(NT2,WK1,WN2,BN32)",
    1: "V1_LDS(NT2,WK2,WN2,BN64)",
    2: "V1_LDS(NT2,WK4,WN1,BN32)",
    3: "V1_LDS(NT1,WK4,WN2,BN32)",
    4: "V1_LDS(NT2,WK1,WN4,BN128)",
    5: "V1_LDS(NT4,WK1,WN2,BN128)",
    6: "V1_LDS(NT2,WK2,WN4,BN128)",
    7: "V1_LDS(NT1,WK4,WN1,BN16)",
    8: "V1_LDS(NT2,WK1,WN2,BN32,G2)",
    9: "V1_LDS(NT2,WK2,WN2,BN64,G2)",
    10: "V1_LDS(NT2,WK2,WN2,BN64,G3)",
    11: "V1_LDS(NT2,WK2,WN2,BN64,G4)",
    12: "V1_LDS(NT4,WK2,WN2,BN128)",
    13: "V1_LDS(NT4,WK1,WN4,BN256)",
    14: "V2_BPERM(NT2,WK2,WN2,BN64)",
    15: "V2_BPERM(NT2,WK1,WN4,BN128)",
    16: "V2_BPERM(NT4,WK1,WN2,BN128)",
    17: "V2_BPERM(NT2,WK4,WN1,BN32)",
    18: "V2_BPERM(NT2,WK2,WN2,BN64,G2)",
    19: "V3_LDS256(NT2,WK1,WN2,BN32)",
    20: "V3_LDS256(NT2,WK2,WN2,BN64)",
    21: "V3_LDS256(NT2,WK1,WN4,BN128)",
    22: "V3_LDS256(NT1,WK2,WN2,BN32)",
}

tmpd = tempfile.mkdtemp(prefix="proto_gemm_")
src_p = Path(tmpd) / "proto.hip"
so_p = Path(tmpd) / "proto.so"
src_p.write_text(HIP_SRC)

print("Compiling proto.hip with COV=6 & resource usage...", flush=True)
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
import re as _re
_blocks = res.stdout.split("remark: Function Name: ")
_spills = []
for _b in _blocks[1:]:
    _fn = _b.splitlines()[0].split()[0]
    _v = int(_re.search(r"VGPRs:\s*(\d+)", _b).group(1))
    _sp = int(_re.search(r"VGPRs Spill:\s*(\d+)", _b).group(1))
    _sc = int(_re.search(r"ScratchSize.*:\s*(\d+)", _b).group(1))
    if _sp > 0 or _sc > 0:
        _spills.append(f"{_fn} VGPR={_v} Spill={_sp} Scratch={_sc}")
print(f"Compiled {len(_blocks)-1} kernels cleanly; spills={len(_spills)}" + (("\n  " + "\n  ".join(_spills)) if _spills else ""), flush=True)

lib = ctypes.CDLL(str(so_p))
lib.run_roof.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p]
lib.run_proto.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
]
lib.run_proto.restype = ctypes.c_int

def bench_graph(fn, n_calls, n_warmup=15, n_iters=300):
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

# 1. Measure HBM Read Roof (512 MB)
roof_buf = torch.empty((512 * 1024 * 1024,), dtype=torch.int8, device="cuda")
sink = torch.zeros((1,), dtype=torch.int64, device="cuda")
t_roof = bench_graph(lambda st: lib.run_roof(roof_buf.data_ptr(), roof_buf.numel(), sink.data_ptr(), st.cuda_stream), 1, 10, 100)
print(f"\nHCU[6] Pure Read Roof (512 MB buffer_load_dwordx4 slc): {t_roof:.2f} us = {(roof_buf.numel() / (t_roof * 1e-6)) / 1e9:.1f} GB/s", flush=True)
del roof_buf
torch.cuda.empty_cache()

# 2. Parity test across all 17 configs
partial_buf = torch.empty(4 * 48 * 129280, dtype=torch.int32, device="cuda")
st = torch.cuda.Stream()
for m in (6, 24, 30, 48, 64):
    a = torch.randint(-8, 9, (m, 768), device="cuda", dtype=torch.int8)
    w = torch.randint(-8, 9, (256, 768), device="cuda", dtype=torch.int8)
    sa = torch.rand((m,), device="cuda", dtype=torch.float32) * 0.02 + 0.001
    sw = torch.rand((256,), device="cuda", dtype=torch.float32) * 0.02 + 0.001
    out = torch.empty((m, 256), device="cuda", dtype=torch.bfloat16)
    ref = ((a.float() @ w.float().t()) * sa.reshape(m, 1) * sw.reshape(1, 256)).bfloat16()
    for cid in range(len(CFG_NAMES)):
        out.zero_()
        with torch.cuda.stream(st):
            rc = lib.run_proto(cid, m, 256, 768, a.data_ptr(), w.data_ptr(),
                               sa.data_ptr(), sw.data_ptr(), partial_buf.data_ptr(),
                               out.data_ptr(), st.cuda_stream)
        st.synchronize()
        assert rc == 0, f"rc={rc} for cfg {cid}"
        assert torch.equal(out, ref), f"PARITY FAIL m={m} cfg={cid} ({CFG_NAMES[cid]}) diff={(out.float()-ref.float()).abs().max()}"
print(f"ALL {len(CFG_NAMES)} CFGs x 5 M-values (K=768 tail check) PASSED 100% BIT-EXACT PARITY!", flush=True)

# 3. Benchmark on all target + variant shapes at M=24, 30, 48
SHAPES = [
    ("Q/KV-A",       1792,   5120),
    ("Q/KV-A_2112",  2112,   5120),
    ("WQ-B",        32768,   1280),
    ("WQ-B_16k",    16384,   1536),
    ("WO-B",         5120,   8192),
    ("SharedGateUp", 4608,   5120),
    ("SharedDown",   5120,   2304),
    ("IndexerWQB",   4096,   1280),
    ("EngramWKV",   25600,   6144),
    ("LMHead",     129280,   5120),
]

for label, n, k in SHAPES:
    w_bytes = n * k
    n_ring = 1 if w_bytes >= 64 * 1024 * 1024 else max(2, (32 * 1024 * 1024 + w_bytes - 1) // w_bytes)
    weights = [torch.randint(-8, 9, (n, k), device="cuda", dtype=torch.int8) for _ in range(n_ring)]
    sws = [torch.rand((n,), device="cuda", dtype=torch.float32) * 0.02 + 0.001 for _ in range(n_ring)]
    if n >= 16384:
        cids = [1, 4, 5, 6, 12, 13, 14, 15, 16, 20, 21]
    elif n <= 2560:
        cids = [0, 1, 2, 3, 7, 8, 9, 10, 11, 14, 17, 18, 19, 20, 22]
    else:
        cids = [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22]
    for m in (24, 30, 48):
        a = torch.randint(-8, 9, (m, k), device="cuda", dtype=torch.int8)
        sa = torch.rand((m,), device="cuda", dtype=torch.float32) * 0.02 + 0.001
        out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
        best_t = 1e18
        best_c = -1
        all_t = []
        for cid in cids:
            def step(st, cid=cid):
                for w, sw in zip(weights, sws):
                    lib.run_proto(cid, m, n, k, a.data_ptr(), w.data_ptr(),
                                  sa.data_ptr(), sw.data_ptr(), partial_buf.data_ptr(),
                                  out.data_ptr(), st.cuda_stream)
            t = bench_graph(step, n_ring, 5, 50)
            all_t.append((t, cid))
            if t < best_t:
                best_t = t
                best_c = cid
        all_t.sort()
        top3 = ", ".join(f"{CFG_NAMES[c]}:{t:.2f}" for t, c in all_t[:3])
        bw = (w_bytes / (best_t * 1e-6)) / 1e9
        print(f"{label:13s} ({n:6d},{k:4d}) M={m:2d}: best={best_t:7.2f} us ({bw:6.1f} GB/s) | {top3}", flush=True)
    del weights, sws
    torch.cuda.empty_cache()
