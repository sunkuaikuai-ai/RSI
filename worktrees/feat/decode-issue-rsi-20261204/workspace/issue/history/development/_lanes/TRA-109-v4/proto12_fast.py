#!/usr/bin/env python3
"""Proto v12: 1) V19_H4 (8-VGPR wf per 128B half -> Occ=3 on BN=64 & Occ=2 on BN=128, 0 spills);
2) V20_DTL (DirectToLDS double-buffered W, 0 wr VGPRs, 0 vmcnt(0) drain);
3) V20_2BUF_X4 (buffer_load_dwordx4 double-buffered s_w[2] NO_BC, 0 vmcnt(0) drain)."""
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

template <bool SLC>
__device__ __forceinline__ void bload_lds(uint32_t m0_off, u32x4 rsrc, int s_off, int v_off) {
    asm volatile("s_mov_b32 m0, %0\n\t" :: "s"(m0_off) : "m0");
    if constexpr (SLC) {
        asm volatile("buffer_load_dword %0, %1, %2 offen slc lds\n\t"
                     :: "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
    } else {
        asm volatile("buffer_load_dword %0, %1, %2 offen lds\n\t"
                     :: "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
    }
}

__device__ __forceinline__ uint16_t f32_to_bf16_u16(float x) {
    uint16_t b;
    asm volatile("v_cvt_bf16_f32 %0, %1\n\t" : "=v"(b) : "v"(x));
    return b;
}

template <int REMAIN>
__device__ __forceinline__ void wait_vmcnt() {
    static_assert(REMAIN >= 0 && REMAIN <= 24);
    if constexpr (REMAIN == 0)       asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
    else if constexpr (REMAIN == 1)  asm volatile("s_waitcnt vmcnt(1)\n\t" ::: "memory");
    else if constexpr (REMAIN == 2)  asm volatile("s_waitcnt vmcnt(2)\n\t" ::: "memory");
    else if constexpr (REMAIN == 3)  asm volatile("s_waitcnt vmcnt(3)\n\t" ::: "memory");
    else if constexpr (REMAIN == 4)  asm volatile("s_waitcnt vmcnt(4)\n\t" ::: "memory");
    else if constexpr (REMAIN == 5)  asm volatile("s_waitcnt vmcnt(5)\n\t" ::: "memory");
    else if constexpr (REMAIN == 6)  asm volatile("s_waitcnt vmcnt(6)\n\t" ::: "memory");
    else if constexpr (REMAIN == 8)  asm volatile("s_waitcnt vmcnt(8)\n\t" ::: "memory");
    else if constexpr (REMAIN == 12) asm volatile("s_waitcnt vmcnt(12)\n\t" ::: "memory");
    else if constexpr (REMAIN == 16) asm volatile("s_waitcnt vmcnt(16)\n\t" ::: "memory");
    else if constexpr (REMAIN == 20) asm volatile("s_waitcnt vmcnt(20)\n\t" ::: "memory");
    else asm volatile("s_waitcnt vmcnt(%0)\n\t" :: "i"(REMAIN) : "memory");
}

__device__ __forceinline__ int rd64_off_nobc(int r, int c_orig, int sub8) {
    return r * 128 + (c_orig ^ (r & 7)) * 16 + (sub8 ^ ((((r >> 3) ^ (r & 1)) & 1) * 8));
}
__device__ __forceinline__ int rd64_off_bc(int r, int c_orig, int sub8) {
    return r * 128 + (c_orig ^ (r & 7)) * 16 + sub8;
}

// =========================================================================
// Family 1: V20_H4 (Batch 4 ks per 128B half -> 8 VGPRs for wf on BN=64, 16 on BN=128!)
// Plus ZERO extra rem_k128 VGPR bloat when we reuse ar/wr!
// =========================================================================
template <int M_TILES, int N_TILES, int WARPS_N, bool W_SLC, bool W_NOBC, int MIN_WG>
__global__ __launch_bounds__(WARPS_N * 64, MIN_WG)
void v20_h4_256(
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

    __shared__ struct {
        alignas(16) int8_t buf[SHARED_BYTES];
    } s;
    int8_t* s_buf = s.buf;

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
    const int w_rd_row = wn * (N_TILES * 16) + lane_id;
    const int sub8 = (kgrp & 1) * 8;

    const int col_swiz = (c_in_128 ^ (r_lane & 7)) * 16;
    const int a_lds0 = c_half * (BM * 128) + r_lane * 128 + col_swiz;
    const int sub_bit = (((r_lane >> 3) ^ (r_lane & 1)) & 1) * 8;
    const int w_lds_lo = c_half * (BN * 128) + r_lane * 128 + col_swiz + (W_NOBC ? sub_bit : 0);
    const int w_lds_hi = w_lds_lo ^ 8;
    const int row_lds_step = W_ROWS_PER_ITER * 128;

    u32x4 ar[A_LOAD_ITERS];
    u32x4 wr[W_LOAD_ITERS];
    i32x2 af[M_TILES][8];

    auto store_a_read_af = [&]() __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            *reinterpret_cast<u32x4*>(&s_buf[a_lds0 + i * row_lds_step]) = ar[i];
        __syncthreads();
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int c_orig = (ks << 1) + (kgrp >> 1);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    int mr = mt * 16 + lane_id;
                    af[mt][h * 4 + ks] = *reinterpret_cast<const i32x2*>(&s_buf[h * (BM * 128) + rd64_off_bc(mr, c_orig, sub8)]);
                }
            }
        __syncthreads();
    };

    auto store_w_staggered = [&]() __attribute__((always_inline)) {
        auto stw = [&](int i) __attribute__((always_inline)) {
            if constexpr (!W_NOBC) {
                *reinterpret_cast<u32x4*>(&s_buf[w_lds_lo + i * row_lds_step]) = wr[i];
            } else {
                const uint64_t* p64 = reinterpret_cast<const uint64_t*>(&wr[i]);
                *reinterpret_cast<uint64_t*>(&s_buf[w_lds_lo + i * row_lds_step]) = p64[0];
                *reinterpret_cast<uint64_t*>(&s_buf[w_lds_hi + i * row_lds_step]) = p64[1];
            }
        };
        if constexpr (W_LOAD_ITERS == 8) {
            wait_vmcnt<6>(); stw(0); stw(1);
            wait_vmcnt<4>(); stw(2); stw(3);
            wait_vmcnt<2>(); stw(4); stw(5);
            wait_vmcnt<0>(); stw(6); stw(7);
        } else if constexpr (W_LOAD_ITERS == 4) {
            wait_vmcnt<2>(); stw(0); stw(1);
            wait_vmcnt<0>(); stw(2); stw(3);
        } else {
            wait_vmcnt<0>();
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i) stw(i);
        }
        __syncthreads();
    };

    auto w_off = [&](int h, int nr, int c_orig) __attribute__((always_inline)) -> int {
        return h * (BN * 128) + (W_NOBC ? rd64_off_nobc(nr, c_orig, sub8) : rd64_off_bc(nr, c_orig, sub8));
    };

    auto compute_w = [&]() __attribute__((always_inline)) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            i32x2 wf[4][N_TILES];
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int c_orig = (ks << 1) + (kgrp >> 1);
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt)
                    wf[ks][nt] = *reinterpret_cast<const i32x2*>(&s_buf[w_off(h, w_rd_row + nt * 16, c_orig)]);
            }
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks)
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt)
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt)
                        acc[mt][nt] = HCU_MMAC_I8(wf[ks][nt], af[mt][h * 4 + ks], acc[mt][nt]);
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
        store_w_staggered();

        for (int k_idx = k_start + 1; k_idx < k_end; ++k_idx) {
            int s_k = k_idx * 256;
            #pragma unroll
            for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, s_k + i * row_k_step, w_voff0);
            compute_w();
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, s_k + i * row_k_step, w_voff0);
            __syncthreads();
            wait_vmcnt<W_LOAD_ITERS>();
            store_a_read_af();
            store_w_staggered();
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
                *reinterpret_cast<u32x4*>(&s_buf[(r_lane + i * W_ROWS_PER_ITER) * 128 + (c_in_128 ^ (r_lane & 7)) * 16]) = ar[i];
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, s_k + i * row_k_step, w_voff0);
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c_orig = (ks << 1) + (kgrp >> 1);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int mr = mt * 16 + lane_id;
                af[mt][ks] = *reinterpret_cast<const i32x2*>(&s_buf[rd64_off_bc(mr, c_orig, sub8)]);
            }
        }
        __syncthreads();
        wait_vmcnt<0>();
        if (c_half == 0) {
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i)
                *reinterpret_cast<u32x4*>(&s_buf[(r_lane + i * W_ROWS_PER_ITER) * 128 + (c_in_128 ^ (r_lane & 7)) * 16]) = wr[i];
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c_orig = (ks << 1) + (kgrp >> 1);
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                int nr = w_rd_row + nt * 16;
                i32x2 wf = *reinterpret_cast<const i32x2*>(&s_buf[rd64_off_bc(nr, c_orig, sub8)]);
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
// Family 2: V20_DTL (DirectToLDS buffer_load_dword lds, BK=128, double-buf s_w[2] + s_a[2], ZERO vmcnt(0) drain!)
// Notice: ZERO wr VGPRs, ZERO A staging VGPRs -> ~40-50 VGPRs -> Occ = 4 waves/SIMD!
// =========================================================================
template <int M_TILES, int N_TILES, int WARPS_N, bool W_SLC, int MIN_WG>
__global__ __launch_bounds__(WARPS_N * 64, MIN_WG)
void v20_dtl_128(
    const int8_t* __restrict__ A, const int8_t* __restrict__ W,
    const float* __restrict__ SA, const float* __restrict__ SW,
    int32_t* __restrict__ Partial, uint16_t* __restrict__ Out,
    int M, int N, int K, int GSK
) {
    constexpr int BM = M_TILES * 16;
    constexpr int BN = WARPS_N * N_TILES * 16;
    constexpr int BLK_TH = WARPS_N * 64;
    constexpr int ROWS_PER_LOAD = BLK_TH / 32; // 4B per thread -> 32 threads = 128B row -> 8 rows (4W) or 4 rows (2W)
    constexpr int W_ITERS = BN / ROWS_PER_LOAD;
    constexpr int A_ITERS = BM / ROWS_PER_LOAD;
    constexpr int LD_PER_K = W_ITERS + A_ITERS;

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
        for (int nt = 0; nt < N_TILES; ++nt) acc[mt][nt] = {0, 0, 0, 0};

    const int r_lane = tid >> 5;   // 0..7 (4W) or 0..3 (2W)
    const int c4 = tid & 31;       // 0..31 (4B chunks = 128B)
    const int valid_n = min(BN, N - cta_n0);
    const u32x4 rsrc_w = make_rsrc_bound(W + static_cast<int64_t>(cta_n0) * K, static_cast<uint32_t>(valid_n) * K);
    const u32x4 rsrc_a = make_rsrc_bound(A, static_cast<uint32_t>(M) * K);

    const int voff0 = r_lane * K + c4 * 4;
    const int row_k_step = ROWS_PER_LOAD * K;
    const uint32_t w_base0 = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&s.w[0][0])) + wn * 256;
    const uint32_t w_base1 = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&s.w[1][0])) + wn * 256;
    const uint32_t a_base0 = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&s.a[0][0])) + wn * 256;
    const uint32_t a_base1 = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&s.a[1][0])) + wn * 256;

    const int w_rd_row = wn * (N_TILES * 16) + lane_id;
    const int sub8 = (kgrp & 1) * 8;
    const int c_col0 = (kgrp >> 1) * 16 + sub8; // linear layout!

    auto issue_dtl = [&](int buf, int k_idx) __attribute__((always_inline)) {
        const uint32_t wb = (buf == 0) ? w_base0 : w_base1;
        const uint32_t ab = (buf == 0) ? a_base0 : a_base1;
        int s_k = k_idx * 128;
        #pragma unroll
        for (int i = 0; i < A_ITERS; ++i)
            bload_lds<false>(ab + i * (BLK_TH * 4), rsrc_a, s_k + i * row_k_step, voff0);
        #pragma unroll
        for (int i = 0; i < W_ITERS; ++i)
            bload_lds<W_SLC>(wb + i * (BLK_TH * 4), rsrc_w, s_k + i * row_k_step, voff0);
        asm volatile("s_mov_b32 m0, -1\n\t" ::: "m0");
    };

    auto compute = [&](int buf) __attribute__((always_inline)) {
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int col_b = ks * 32 + c_col0;
            i32x2 af[M_TILES], wf[N_TILES];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                af[mt] = *reinterpret_cast<const i32x2*>(&s.a[buf][(mt * 16 + lane_id) * 128 + col_b]);
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt)
                wf[nt] = *reinterpret_cast<const i32x2*>(&s.w[buf][(w_rd_row + nt * 16) * 128 + col_b]);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt)
                    acc[mt][nt] = HCU_MMAC_I8(wf[nt], af[mt], acc[mt][nt]);
        }
    };

    if (k_start < k_end) {
        issue_dtl(0, k_start);
        if (k_start + 1 < k_end) issue_dtl(1, k_start + 1);
        if (k_start + 1 < k_end) wait_vmcnt<LD_PER_K>();
        else wait_vmcnt<0>();
        __syncthreads();

        int k = k_start;
        for (; k + 3 < k_end; k += 2) {
            compute(0);
            __syncthreads();
            issue_dtl(0, k + 2);
            wait_vmcnt<LD_PER_K>();
            __syncthreads();

            compute(1);
            __syncthreads();
            issue_dtl(1, k + 3);
            wait_vmcnt<LD_PER_K>();
            __syncthreads();
        }
        if (k + 1 < k_end) {
            compute(0);
            if (k + 2 < k_end) {
                __syncthreads();
                issue_dtl(0, k + 2);
                wait_vmcnt<LD_PER_K>();
            } else {
                wait_vmcnt<0>();
            }
            __syncthreads();
            compute(1);
            if (k + 2 < k_end) {
                wait_vmcnt<0>();
                __syncthreads();
                compute(0);
            }
        } else {
            compute(0);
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
// Family 3: V20_2BUF_X4 (buffer_load_dwordx4 with 2 LDS buffers s_w[2] + NO_BC=1, 0 vmcnt(0) drain!)
// Wait: A is 4KB (BK=128) or 8KB (BK=256), double-buffered too!
// Clean even/odd unroll WITHOUT any 'if (k+3<k_end)' inside loop -> ZERO v_mov_b64 bloat!
// =========================================================================
template <int M_TILES, int N_TILES, int WARPS_N, int BK, bool W_SLC, int MIN_WG>
__global__ __launch_bounds__(WARPS_N * 64, MIN_WG)
void v20_2buf_x4(
    const int8_t* __restrict__ A, const int8_t* __restrict__ W,
    const float* __restrict__ SA, const float* __restrict__ SW,
    int32_t* __restrict__ Partial, uint16_t* __restrict__ Out,
    int M, int N, int K, int GSK
) {
    static_assert(BK == 128);
    constexpr int BM = M_TILES * 16;
    constexpr int BN = WARPS_N * N_TILES * 16;
    constexpr int BLK_TH = WARPS_N * 64;
    constexpr int W_ROWS_PER_ITER = BLK_TH / 8; // 32 (4W) or 16 (2W)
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

    const int total_bk = K / BK;
    const int k_start = (gsk_id * total_bk) / GSK;
    const int k_end = ((gsk_id + 1) * total_bk) / GSK;

    __shared__ struct {
        alignas(16) int8_t w[2][BN * 128];
        alignas(16) int8_t a[2][BM * 128];
    } s;

    i32x4 acc[M_TILES][N_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) acc[mt][nt] = {0, 0, 0, 0};

    const int r_lane = tid >> 3; // 0..31 (4W) or 0..15 (2W)
    const int c_lane = tid & 7;  // 0..7
    const int valid_n = min(BN, N - cta_n0);
    const u32x4 rsrc_w = make_rsrc_bound(W + static_cast<int64_t>(cta_n0) * K, static_cast<uint32_t>(valid_n) * K);
    const u32x4 rsrc_a = make_rsrc_bound(A, static_cast<uint32_t>(M) * K);

    const int row_k_step = W_ROWS_PER_ITER * K;
    const int w_voff0 = r_lane * K + c_lane * 16;
    const int col_swiz = (c_lane ^ (r_lane & 7)) * 16;
    const int sub_bit = (((r_lane >> 3) ^ (r_lane & 1)) & 1) * 8;
    const int w_lds_lo = r_lane * 128 + col_swiz + sub_bit;
    const int w_lds_hi = w_lds_lo ^ 8;
    const int row_lds_step = W_ROWS_PER_ITER * 128;

    const int w_rd_row = wn * (N_TILES * 16) + lane_id;
    const int sub8 = (kgrp & 1) * 8;

    auto issue = [&](int k_idx, u32x4 (&ar)[A_LOAD_ITERS], u32x4 (&wr)[W_LOAD_ITERS]) __attribute__((always_inline)) {
        int s_k = k_idx * 128;
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, s_k + i * row_k_step, w_voff0);
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, s_k + i * row_k_step, w_voff0);
    };
    auto store = [&](int buf, const u32x4 (&ar)[A_LOAD_ITERS], const u32x4 (&wr)[W_LOAD_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) {
            const uint64_t* p64 = reinterpret_cast<const uint64_t*>(&ar[i]);
            *reinterpret_cast<uint64_t*>(&s.a[buf][w_lds_lo + i * row_lds_step]) = p64[0];
            *reinterpret_cast<uint64_t*>(&s.a[buf][w_lds_hi + i * row_lds_step]) = p64[1];
        }
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) {
            const uint64_t* p64 = reinterpret_cast<const uint64_t*>(&wr[i]);
            *reinterpret_cast<uint64_t*>(&s.w[buf][w_lds_lo + i * row_lds_step]) = p64[0];
            *reinterpret_cast<uint64_t*>(&s.w[buf][w_lds_hi + i * row_lds_step]) = p64[1];
        }
    };
    auto compute = [&](int buf) __attribute__((always_inline)) {
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c_orig = (ks << 1) + (kgrp >> 1);
            i32x2 af[M_TILES], wf[N_TILES];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                af[mt] = *reinterpret_cast<const i32x2*>(&s.a[buf][rd64_off_nobc(mt * 16 + lane_id, c_orig, sub8)]);
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt)
                wf[nt] = *reinterpret_cast<const i32x2*>(&s.w[buf][rd64_off_nobc(w_rd_row + nt * 16, c_orig, sub8)]);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt)
                    acc[mt][nt] = HCU_MMAC_I8(wf[nt], af[mt], acc[mt][nt]);
        }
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
        store(0, ar0, wr0);
        __syncthreads();

        int k = k_start;
        for (; k + 3 < k_end; k += 2) {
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
        if (k + 1 < k_end) {
            if (k + 2 < k_end) issue(k + 2, ar0, wr0);
            compute(0);
            if (k + 2 < k_end) wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>();
            else wait_vmcnt<0>();
            store(1, ar1, wr1);
            __syncthreads();
            compute(1);
            if (k + 2 < k_end) {
                wait_vmcnt<0>();
                store(0, ar0, wr0);
                __syncthreads();
                compute(0);
            }
        } else {
            compute(0);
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
void v20_reduce(
    const int32_t* __restrict__ Partial, const float* __restrict__ SA, const float* __restrict__ SW,
    uint16_t* __restrict__ Out, int M, int N
) {
    int idx4 = (blockIdx.x * 256 + threadIdx.x) * 4;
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

extern "C" {
static void launch_red(hipStream_t st, const int32_t* Partial, const float* SA, const float* SW, uint16_t* Out, int M, int N, int GSK) {
    if (GSK <= 1) return;
    int blocks = ((M * N + 3) / 4 + 255) / 256;
    if (GSK == 2) v20_reduce<2><<<blocks, 256, 0, st>>>(Partial, SA, SW, Out, M, N);
    else if (GSK == 3) v20_reduce<3><<<blocks, 256, 0, st>>>(Partial, SA, SW, Out, M, N);
    else if (GSK == 4) v20_reduce<4><<<blocks, 256, 0, st>>>(Partial, SA, SW, Out, M, N);
    else if (GSK == 5) v20_reduce<5><<<blocks, 256, 0, st>>>(Partial, SA, SW, Out, M, N);
    else if (GSK == 6) v20_reduce<6><<<blocks, 256, 0, st>>>(Partial, SA, SW, Out, M, N);
}

#define DEF_H4(TAG, MT, NT, WN, SLC, NBC) \
void launch_##TAG(hipStream_t st, const int8_t* A, const int8_t* W, const float* SA, const float* SW, \
                  int32_t* Partial, uint16_t* Out, int M, int N, int K, int GSK) { \
    constexpr int BN = (WN) * (NT) * 16; \
    dim3 g((N + BN - 1) / BN, GSK, 1); \
    v20_h4_256<MT, NT, WN, SLC, NBC, 1><<<g, (WN)*64, 0, st>>>(A, W, SA, SW, Partial, Out, M, N, K, GSK); \
    launch_red(st, Partial, SA, SW, Out, M, N, GSK); \
}

#define DEF_DTL(TAG, MT, NT, WN, SLC) \
void launch_##TAG(hipStream_t st, const int8_t* A, const int8_t* W, const float* SA, const float* SW, \
                  int32_t* Partial, uint16_t* Out, int M, int N, int K, int GSK) { \
    constexpr int BN = (WN) * (NT) * 16; \
    dim3 g((N + BN - 1) / BN, GSK, 1); \
    v20_dtl_128<MT, NT, WN, SLC, 1><<<g, (WN)*64, 0, st>>>(A, W, SA, SW, Partial, Out, M, N, K, GSK); \
    launch_red(st, Partial, SA, SW, Out, M, N, GSK); \
}

#define DEF_2B(TAG, MT, NT, WN, SLC) \
void launch_##TAG(hipStream_t st, const int8_t* A, const int8_t* W, const float* SA, const float* SW, \
                  int32_t* Partial, uint16_t* Out, int M, int N, int K, int GSK) { \
    constexpr int BN = (WN) * (NT) * 16; \
    dim3 g((N + BN - 1) / BN, GSK, 1); \
    v20_2buf_x4<MT, NT, WN, 128, SLC, 1><<<g, (WN)*64, 0, st>>>(A, W, SA, SW, Partial, Out, M, N, K, GSK); \
    launch_red(st, Partial, SA, SW, Out, M, N, GSK); \
}

DEF_H4(h4_64_nobc,  2, 1, 4, false, true)
DEF_H4(h4_64_bc,    2, 1, 4, false, false)
DEF_H4(h4_128_nobc, 2, 2, 4, false, true)
DEF_H4(h4_128_bc,   2, 2, 4, false, false)

DEF_DTL(dtl_64_s0,  2, 1, 4, false)
DEF_DTL(dtl_64_s1,  2, 1, 4, true)
DEF_DTL(dtl_128_s0, 2, 2, 4, false)
DEF_DTL(dtl_32_2w,  2, 1, 2, false)

DEF_2B(2b_64_4w,    2, 1, 4, false)
DEF_2B(2b_128_4w,   2, 2, 4, false)
DEF_2B(2b_32_2w,    2, 1, 2, false)
DEF_2B(2b_64_2w,    2, 2, 2, false)
}
'''

SYMS = [
    "h4_64_nobc", "h4_64_bc", "h4_128_nobc", "h4_128_bc",
    "dtl_64_s0", "dtl_64_s1", "dtl_128_s0", "dtl_32_2w",
    "2b_64_4w", "2b_128_4w", "2b_32_2w", "2b_64_2w",
]

def build():
    out = Path("/tmp/proto12.so")
    src = Path("/tmp/proto12.hip")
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
            cur = line.split("Function Name:", 1)[1].split(" ")[1][:52]; info[cur] = {}
        elif cur:
            for k in ("VGPRs", "VGPRs Spill", "LDS Size", "Occupancy"):
                s = line.strip()
                if s.startswith(k + ":"): info[cur][k] = s.split(":", 1)[1].split("[")[0].strip()
    print("=== Resource Usage ===")
    for fn, d in info.items():
        if "v20_" in fn and "reduce" not in fn:
            print(f"{fn:52s} -> {d}")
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
    M = 30
    partial = torch.empty((8, 64, 36864), device="cuda", dtype=torch.int32)

    print("\n=== V20 Parity Check (M=30) ===")
    for (pn, pk) in [(1792, 5120), (32768, 1280)]:
        pa = torch.randint(-64, 65, (M, pk), device="cuda", dtype=torch.int8)
        pw = torch.randint(-64, 65, (pn, pk), device="cuda", dtype=torch.int8)
        psa = torch.rand((M,), device="cuda", dtype=torch.float32) * 0.05 + 0.01
        psw = torch.rand((pn,), device="cuda", dtype=torch.float32) * 0.05 + 0.01
        pref = ((pa.float() @ pw.t().float()) * psa[:, None] * psw[None, :]).to(torch.bfloat16)
        pout = torch.empty((M, pn), device="cuda", dtype=torch.bfloat16)
        stp = torch.cuda.current_stream().cuda_stream
        for sym in SYMS:
            for g in ([1, 3] if pn < 16384 else [1]):
                pout.zero_()
                getattr(lib, "launch_" + sym)(stp, pa.data_ptr(), pw.data_ptr(), psa.data_ptr(), psw.data_ptr(),
                                              partial.data_ptr(), pout.data_ptr(), M, pn, pk, g)
                torch.cuda.synchronize()
                diff = (pout.float() - pref.float()).abs().max().item()
                assert diff <= 0.125, f"FAIL {sym} g={g} ({pn},{pk}) diff={diff}"
        del pa, pw, psa, psw, pref, pout
    torch.cuda.empty_cache()
    print("Parity PASSED across all V20 variants (including DTL & 2BUF_X4)!", flush=True)

    print("\n=== Cold-L2 HIP Graph Benchmark (M=30) ===")
    for label, n, k, gsks in [
        ("Q/KV-A",       1792,   5120, [1, 2, 3, 4, 6]),
        ("WQ-B",        32768,   1280, [1]),
        ("WO-B",         5120,   8192, [1, 2, 3, 4]),
        ("SharedGateUp", 4608,   5120, [1, 2, 3, 4]),
        ("SharedDown",   5120,   2304, [1, 2, 3, 4]),
        ("IndexerWQB",   4096,   1280, [1, 2, 3]),
        ("EngramWKV",   25600,   6144, [1]),
        ("WQ-B_16k",    16384,   1536, [1]),
        ("LMHead",     129280,   5120, [1]),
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
            for g in gsks:
                if g > 1 and ("128" in sym and "2w" not in sym and n > 6000): continue
                fn = getattr(lib, "launch_" + sym)
                t = bench_graph(lambda f=fn, gg=g: [f(torch.cuda.current_stream().cuda_stream, ap, wp, sap, swp, pp, op, M, n, k, gg) for wp, swp in zip(wps, swps)], nr, 5, 30)
                bw = (wb / (t * 1e-6)) / 1e9
                res.append((t, bw, f"{sym}_g{g}"))
        res.sort()
        print(f"{label:12s} ({n:6d},{k:4d}): " + " | ".join(f"{vn}:{t:.2f}us({bw:.0f})" for t, bw, vn in res[:5]), flush=True)
        del ws, sws, a, sa, out; torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
