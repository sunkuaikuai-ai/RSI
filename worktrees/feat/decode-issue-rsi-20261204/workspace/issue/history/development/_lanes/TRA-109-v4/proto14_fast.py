#!/usr/bin/env python3
"""Proto v14:
1) v22_h4_256: Lower VGPRs from 95/111 -> <=82 (Occ=3!) by streaming wf one half (or 2-ks chunk) at a time!
   Also test h4_2x2_32 (BN=32, BK=256, 4W, GSK=1, 8KB LDS Occ=4) and h4_1x3_48 (BN=48, 3W).
2) v22_ck_16_sa1: ck_16_wk4 with single-buffered s_a (16KB LDS -> Occ=4 vs 24KB Occ=2!).
3) v22_ck_32_k128: BM=32, BN=32, WARPS_K=4, BK_SUB=32, BK_TOT=128 (16KB LDS Occ=4, KS_SUB=1).
4) Stage-1 only timing vs Stage-1+Reduce timing on Split-K shapes + fixed M=12 filter + M=24, 30, 48!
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

__device__ __forceinline__ int rd_nobc_128(int r, int c_orig, int sub8) {
    return r * 128 + (c_orig ^ (r & 7)) * 16 + (sub8 ^ ((((r >> 3) ^ (r & 1)) & 1) * 8));
}
__device__ __forceinline__ int rd_nobc_256(int r, int c_orig, int sub8) {
    return r * 256 + (c_orig ^ (r & 7)) * 16 + (sub8 ^ ((((r >> 3) ^ (r & 1)) & 1) * 8));
}

// =========================================================================
// Family 1: v22_h4_256 (Low-VGPR Occ=3..4! WF_MODE: 0=per-half wf[4][NT] (16 VGPRs), 1=2-ks wf[2][NT] (8 VGPRs))
// Also PREFETCH_W=1 issues wr before compute_w!
// =========================================================================
template <int M_TILES, int N_TILES, int WARPS_M, int WARPS_N, bool W_SLC, int PREFETCH_MODE, int WF_MODE, int MIN_WG>
__global__ __launch_bounds__(WARPS_M * WARPS_N * 64, MIN_WG)
void v22_h4_256(
    const int8_t* __restrict__ A, const int8_t* __restrict__ W,
    const float* __restrict__ SA, const float* __restrict__ SW,
    int32_t* __restrict__ Partial, uint16_t* __restrict__ Out,
    int M, int N, int K, int GSK
) {
    constexpr int BM = WARPS_M * M_TILES * 16;
    constexpr int BN = WARPS_N * N_TILES * 16;
    constexpr int BLK_TH = WARPS_M * WARPS_N * 64;
    constexpr int W_ROWS_PER_ITER = BLK_TH / 16; // 16 for 4W, 12 for 3W, 8 for 2W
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
    auto wr_lds_off = [&](int i) __attribute__((always_inline)) -> int {
        if constexpr (W_ROWS_PER_ITER % 8 == 0) {
            return lds_off0 + i * row_lds_step;
        } else {
            int r = r_lane + i * W_ROWS_PER_ITER;
            return r * 256 + c_half * 128 + (c_in_128 ^ (r & 7)) * 16;
        }
    };

    auto store_a_read_af = [&]() __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM)
                *reinterpret_cast<u32x4*>(&s_buf[wr_lds_off(i)]) = swap64_if(ar[i], wr_lds_flg(i));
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
            *reinterpret_cast<u32x4*>(&s_buf[wr_lds_off(0)]) = swap64_if(wr[0], wr_lds_flg(0));
            *reinterpret_cast<u32x4*>(&s_buf[wr_lds_off(1)]) = swap64_if(wr[1], wr_lds_flg(1));
            wait_vmcnt<4>();
            *reinterpret_cast<u32x4*>(&s_buf[wr_lds_off(2)]) = swap64_if(wr[2], wr_lds_flg(2));
            *reinterpret_cast<u32x4*>(&s_buf[wr_lds_off(3)]) = swap64_if(wr[3], wr_lds_flg(3));
            wait_vmcnt<2>();
            *reinterpret_cast<u32x4*>(&s_buf[wr_lds_off(4)]) = swap64_if(wr[4], wr_lds_flg(4));
            *reinterpret_cast<u32x4*>(&s_buf[wr_lds_off(5)]) = swap64_if(wr[5], wr_lds_flg(5));
            wait_vmcnt<0>();
            *reinterpret_cast<u32x4*>(&s_buf[wr_lds_off(6)]) = swap64_if(wr[6], wr_lds_flg(6));
            *reinterpret_cast<u32x4*>(&s_buf[wr_lds_off(7)]) = swap64_if(wr[7], wr_lds_flg(7));
        } else if constexpr (W_LOAD_ITERS == 4) {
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
                *reinterpret_cast<u32x4*>(&s_buf[wr_lds_off(i)]) = swap64_if(wr[i], wr_lds_flg(i));
        }
        __syncthreads();
    };

    auto compute_half = [&](int h_off, int a_base) __attribute__((always_inline)) {
        if constexpr (WF_MODE == 0) {
            i32x2 wf[4][N_TILES];
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int c_orig = (ks << 1) + (kgrp >> 1);
                int base = rd_nobc_256(w_rd_row0, c_orig, sub8) + h_off;
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt)
                    wf[ks][nt] = *reinterpret_cast<const i32x2*>(&s_buf[base + nt * 4096]);
            }
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks)
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt)
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt)
                        acc[mt][nt] = HCU_MMAC_I8(wf[ks][nt], af[mt][a_base + ks], acc[mt][nt]);
        } else {
            #pragma unroll
            for (int g = 0; g < 2; ++g) {
                i32x2 wf[2][N_TILES];
                #pragma unroll
                for (int k0 = 0; k0 < 2; ++k0) {
                    int ks = g * 2 + k0;
                    int c_orig = (ks << 1) + (kgrp >> 1);
                    int base = rd_nobc_256(w_rd_row0, c_orig, sub8) + h_off;
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt)
                        wf[k0][nt] = *reinterpret_cast<const i32x2*>(&s_buf[base + nt * 4096]);
                }
                #pragma unroll
                for (int k0 = 0; k0 < 2; ++k0)
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt)
                        #pragma unroll
                        for (int nt = 0; nt < N_TILES; ++nt)
                            acc[mt][nt] = HCU_MMAC_I8(wf[k0][nt], af[mt][a_base + g * 2 + k0], acc[mt][nt]);
            }
        }
    };

    auto compute_w_split = [&]() __attribute__((always_inline)) {
        compute_half(0, 0);
        compute_half(128, 4);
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
            if constexpr (PREFETCH_MODE == 0) {
                #pragma unroll
                for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, s_k + i * row_k_step, w_voff0);
                compute_w_split();
                #pragma unroll
                for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, s_k + i * row_k_step, w_voff0);
            } else if constexpr (PREFETCH_MODE == 1) {
                // Issue W half-way: ar before h=0, wr during h=1!
                #pragma unroll
                for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, s_k + i * row_k_step, w_voff0);
                compute_half(0, 0);
                #pragma unroll
                for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, s_k + i * row_k_step, w_voff0);
                compute_half(128, 4);
            } else {
                // Issue BOTH ar and wr BEFORE h=0!
                #pragma unroll
                for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, s_k + i * row_k_step, w_voff0);
                #pragma unroll
                for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, s_k + i * row_k_step, w_voff0);
                compute_w_split();
            }
            __syncthreads();
            wait_vmcnt<W_LOAD_ITERS>();
            store_a_read_af();
            store_w_barrier();
        }
        compute_w_split();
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
                if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM)
                    *reinterpret_cast<u32x4*>(&s_buf[wr_lds_off(i)]) = swap64_if(ar[i], wr_lds_flg(i));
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
        if (c_half == 0) {
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i)
                *reinterpret_cast<u32x4*>(&s_buf[wr_lds_off(i)]) = swap64_if(wr[i], wr_lds_flg(i));
        }
        __syncthreads();
        compute_half(0, 0);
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
// Family 2: v22_ck_16_sa1 (BN=16, WK=4, BK_TOT=256, SINGLE s_a -> 16KB LDS = Occ=4!)
// =========================================================================
template <int M_TILES, int N_TILES, int WARPS_K, bool W_SLC, bool DBL_A, int MIN_WG>
__global__ __launch_bounds__(WARPS_K * 64, MIN_WG)
void v22_ck_256(
    const int8_t* __restrict__ A, const int8_t* __restrict__ W,
    const float* __restrict__ SA, const float* __restrict__ SW,
    uint16_t* __restrict__ Out,
    int M, int N, int K
) {
    constexpr int BK_TOT = 256;
    constexpr int BK_SUB = BK_TOT / WARPS_K;
    constexpr int BM = M_TILES * 16;
    constexpr int BN = N_TILES * 16;
    constexpr int BLK_TH = WARPS_K * 64;
    constexpr int W_ROWS_PER_ITER = BLK_TH / 16;
    constexpr int W_LOAD_ITERS = BN / W_ROWS_PER_ITER;
    constexpr int A_LOAD_ITERS = BM / W_ROWS_PER_ITER;
    constexpr int KS_SUB = BK_SUB / 32;
    constexpr int A_BUFS = DBL_A ? 2 : 1;

    const int tid = threadIdx.x;
    const int wk = __builtin_hcu_readfirstlane(tid >> 6);
    const int lane = tid & 63;
    const int lane_id = lane & 15;
    const int kgrp = lane >> 4;
    const int cta_n0 = blockIdx.x * BN;

    __shared__ struct {
        alignas(16) int8_t w[2][BN * BK_TOT];
        alignas(16) int8_t a[A_BUFS][BM * BK_TOT];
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
    auto store_a = [&](int abuf, const u32x4 (&ar)[A_LOAD_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            *reinterpret_cast<u32x4*>(&s.a[abuf][lds_off0 + i * row_lds_step]) = swap64_if(ar[i], wr_lds_flg(i));
    };
    auto store_w = [&](int wbuf, const u32x4 (&wr)[W_LOAD_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i)
            *reinterpret_cast<u32x4*>(&s.w[wbuf][lds_off0 + i * row_lds_step]) = swap64_if(wr[i], wr_lds_flg(i));
    };
    auto compute = [&](int abuf, int wbuf) __attribute__((always_inline)) {
        i32x2 af[KS_SUB][M_TILES], wf[KS_SUB][N_TILES];
        const int c_off_wk = wk * (KS_SUB << 1);
        #pragma unroll
        for (int ks = 0; ks < KS_SUB; ++ks) {
            int c_tot = c_off_wk + (ks << 1) + (kgrp >> 1);
            int half_off = (c_tot >> 3) * 128;
            int c_orig = c_tot & 7;
            int base = rd_nobc_256(lane_id, c_orig, sub8) + half_off;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                af[ks][mt] = *reinterpret_cast<const i32x2*>(&s.a[abuf][base + mt * 4096]);
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt)
                wf[ks][nt] = *reinterpret_cast<const i32x2*>(&s.w[wbuf][base + nt * 4096]);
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
        store_a(0, ar0);
        store_w(0, wr0);
        __syncthreads();
        int k = 0;
        if constexpr (DBL_A) {
            for (; k + 3 < total_bk; k += 2) {
                issue(k + 2, ar0, wr0);
                compute(0, 0);
                wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>();
                store_a(1, ar1); store_w(1, wr1);
                __syncthreads();
                issue(k + 3, ar1, wr1);
                compute(1, 1);
                wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>();
                store_a(0, ar0); store_w(0, wr0);
                __syncthreads();
            }
            if (k + 1 < total_bk) {
                if (k + 2 < total_bk) issue(k + 2, ar0, wr0);
                compute(0, 0);
                if (k + 2 < total_bk) wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>();
                else wait_vmcnt<0>();
                store_a(1, ar1); store_w(1, wr1);
                __syncthreads();
                compute(1, 1);
                if (k + 2 < total_bk) {
                    wait_vmcnt<0>();
                    store_a(0, ar0); store_w(0, wr0);
                    __syncthreads();
                    compute(0, 0);
                }
            } else compute(0, 0);
        } else {
            for (; k + 3 < total_bk; k += 2) {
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
            if (k + 1 < total_bk) {
                if (k + 2 < total_bk) issue(k + 2, ar0, wr0);
                compute(0, 0);
                if (k + 2 < total_bk) wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>();
                else wait_vmcnt<0>();
                store_w(1, wr1);
                __syncthreads();
                store_a(0, ar1);
                __syncthreads();
                compute(0, 1);
                if (k + 2 < total_bk) {
                    wait_vmcnt<0>();
                    store_w(0, wr0);
                    __syncthreads();
                    store_a(0, ar0);
                    __syncthreads();
                    compute(0, 0);
                }
            } else compute(0, 0);
        }
    }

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

// =========================================================================
// Family 3: v22_ck_k128 (BM=16|32, BN=32, WARPS_K=4, BK_SUB=32, BK_TOT=128)
// 16KB LDS -> Occ=4, 1 bload_x4 A + 1 bload_x4 W, KS_SUB=1!
// =========================================================================
template <int M_TILES, int N_TILES, bool W_SLC, int MIN_WG>
__global__ __launch_bounds__(256, MIN_WG)
void v22_ck_k128(
    const int8_t* __restrict__ A, const int8_t* __restrict__ W,
    const float* __restrict__ SA, const float* __restrict__ SW,
    uint16_t* __restrict__ Out,
    int M, int N, int K
) {
    constexpr int WARPS_K = 4;
    constexpr int BK_TOT = 128;
    constexpr int BM = M_TILES * 16;
    constexpr int BN = N_TILES * 16;
    constexpr int W_ROWS_PER_ITER = 32; // 256 / 8
    constexpr int W_LOAD_ITERS = BN / W_ROWS_PER_ITER; // 1 for BN=32, 2 for BN=64
    constexpr int A_LOAD_ITERS = (BM + W_ROWS_PER_ITER - 1) / W_ROWS_PER_ITER;

    const int tid = threadIdx.x;
    const int wk = __builtin_hcu_readfirstlane(tid >> 6);
    const int lane = tid & 63;
    const int lane_id = lane & 15;
    const int kgrp = lane >> 4;
    const int cta_n0 = blockIdx.x * BN;

    __shared__ struct {
        alignas(16) int8_t w[2][BN * 128];
        alignas(16) int8_t a[2][BM * 128];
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
    const int sub8 = (kgrp & 1) * 8;
    const int c_orig_wk = (wk << 1) + (kgrp >> 1);
    const int rd_base = rd_nobc_128(lane_id, c_orig_wk, sub8);
    const int total_bk = K >> 7;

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
    auto store = [&](int buf, const u32x4 (&ar)[A_LOAD_ITERS], const u32x4 (&wr)[W_LOAD_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM)
                *reinterpret_cast<u32x4*>(&s.a[buf][lds_off0 + i * row_lds_step]) = swap64_if(ar[i], wr_lds_flg(i));
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i)
            *reinterpret_cast<u32x4*>(&s.w[buf][lds_off0 + i * row_lds_step]) = swap64_if(wr[i], wr_lds_flg(i));
    };
    auto compute = [&](int buf) __attribute__((always_inline)) {
        i32x2 af[M_TILES], wf[N_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) af[mt] = *reinterpret_cast<const i32x2*>(&s.a[buf][rd_base + mt * 2048]);
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) wf[nt] = *reinterpret_cast<const i32x2*>(&s.w[buf][rd_base + nt * 2048]);
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) acc[mt][nt] = HCU_MMAC_I8(wf[nt], af[mt], acc[mt][nt]);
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
            issue(k + 2, ar0, wr0); compute(0);
            wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>();
            store(1, ar1, wr1); __syncthreads();
            issue(k + 3, ar1, wr1); compute(1);
            wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>();
            store(0, ar0, wr0); __syncthreads();
        }
        if (k + 1 < total_bk) {
            if (k + 2 < total_bk) issue(k + 2, ar0, wr0);
            compute(0);
            if (k + 2 < total_bk) wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>();
            else wait_vmcnt<0>();
            store(1, ar1, wr1); __syncthreads(); compute(1);
            if (k + 2 < total_bk) { wait_vmcnt<0>(); store(0, ar0, wr0); __syncthreads(); compute(0); }
        } else compute(0);
    }

    int32_t* s_red = reinterpret_cast<int32_t*>(&s.w[0][0]);
    static_assert(sizeof(s) >= WARPS_K * 16 * BN * 4);
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        __syncthreads();
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            int ln = nt * 16 + lane_id;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int m_in_tile = kgrp + r * 4;
                s_red[(wk * 16 + m_in_tile) * BN + ln] = acc[mt][nt][r];
            }
        }
        __syncthreads();
        const int tot_elems = 16 * BN;
        for (int idx = tid; idx < tot_elems; idx += 256) {
            int m_in_tile = idx / BN;
            int ln = idx - m_in_tile * BN;
            int m_row = mt * 16 + m_in_tile;
            int n_col = cta_n0 + ln;
            if (m_row < M && n_col < N) {
                int32_t tot = 0;
                #pragma unroll
                for (int w = 0; w < WARPS_K; ++w) tot += s_red[(w * 16 + m_in_tile) * BN + ln];
                Out[static_cast<int64_t>(m_row) * N + n_col] = f32_to_bf16_u16(static_cast<float>(tot) * SA[m_row] * SW[n_col]);
            }
        }
    }
}

// Re-include best v21_2buf_fast for M=24,30,48 (32_2x2)
template <int M_TILES, int N_TILES, int WARPS_M, int WARPS_N, bool W_SLC, int MIN_WG>
__global__ __launch_bounds__(WARPS_M * WARPS_N * 64, MIN_WG)
void v22_2buf_32(
    const int8_t* __restrict__ A, const int8_t* __restrict__ W,
    const float* __restrict__ SA, const float* __restrict__ SW,
    int32_t* __restrict__ Partial, uint16_t* __restrict__ Out,
    int M, int N, int K, int GSK
) {
    constexpr int BM = WARPS_M * M_TILES * 16;
    constexpr int BN = WARPS_N * N_TILES * 16;
    constexpr int BLK_TH = WARPS_M * WARPS_N * 64;
    constexpr int W_ROWS_PER_ITER = BLK_TH / 8;
    constexpr int W_LOAD_ITERS = BN / W_ROWS_PER_ITER;
    constexpr int A_LOAD_ITERS = BM / W_ROWS_PER_ITER;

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
        alignas(16) int8_t a[2][BM * 128];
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
    auto store = [&](int buf, const u32x4 (&ar)[A_LOAD_ITERS], const u32x4 (&wr)[W_LOAD_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            *reinterpret_cast<u32x4*>(&s.a[buf][lds_off0 + i * row_lds_step]) = swap64_if(ar[i], wr_lds_flg(i));
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i)
            *reinterpret_cast<u32x4*>(&s.w[buf][lds_off0 + i * row_lds_step]) = swap64_if(wr[i], wr_lds_flg(i));
    };
    auto compute = [&](int buf) __attribute__((always_inline)) {
        i32x2 af[4][M_TILES], wf[4][N_TILES];
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c_orig = (ks << 1) + (kgrp >> 1);
            int abase = rd_nobc_128(a_rd_row0, c_orig, sub8);
            int wbase = rd_nobc_128(w_rd_row0, c_orig, sub8);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) af[ks][mt] = *reinterpret_cast<const i32x2*>(&s.a[buf][abase + mt * 2048]);
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) wf[ks][nt] = *reinterpret_cast<const i32x2*>(&s.w[buf][wbase + nt * 2048]);
        }
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks)
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) acc[mt][nt] = HCU_MMAC_I8(wf[ks][nt], af[ks][mt], acc[mt][nt]);
    };

    if (k_start < k_end) {
        u32x4 ar0[A_LOAD_ITERS], wr0[W_LOAD_ITERS];
        u32x4 ar1[A_LOAD_ITERS], wr1[W_LOAD_ITERS];
        issue(k_start, ar0, wr0);
        if (k_start + 1 < k_end) { issue(k_start + 1, ar1, wr1); wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>(); }
        else wait_vmcnt<0>();
        store(0, ar0, wr0); __syncthreads();
        int k = k_start;
        for (; k + 3 < k_end; k += 2) {
            issue(k + 2, ar0, wr0); compute(0); wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>(); store(1, ar1, wr1); __syncthreads();
            issue(k + 3, ar1, wr1); compute(1); wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>(); store(0, ar0, wr0); __syncthreads();
        }
        if (k + 1 < k_end) {
            if (k + 2 < k_end) issue(k + 2, ar0, wr0);
            compute(0);
            if (k + 2 < k_end) wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>(); else wait_vmcnt<0>();
            store(1, ar1, wr1); __syncthreads(); compute(1);
            if (k + 2 < k_end) { wait_vmcnt<0>(); store(0, ar0, wr0); __syncthreads(); compute(0); }
        } else compute(0);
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

template <int GSK, int RED_TH>
__global__ __launch_bounds__(RED_TH)
void v22_reduce(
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
    if (GSK == 2) v22_reduce<2, RED_TH><<<blocks, RED_TH, 0, st>>>(Partial, SA, SW, Out, M, N);
    else if (GSK == 3) v22_reduce<3, RED_TH><<<blocks, RED_TH, 0, st>>>(Partial, SA, SW, Out, M, N);
    else if (GSK == 4) v22_reduce<4, RED_TH><<<blocks, RED_TH, 0, st>>>(Partial, SA, SW, Out, M, N);
}

extern "C" {
#define DEF_H4(TAG, MT, NT, WM, WN, SLC, PM, WM2) \
void launch_##TAG(hipStream_t st, const int8_t* A, const int8_t* W, const float* SA, const float* SW, \
                  int32_t* Partial, uint16_t* Out, int M, int N, int K, int GSK) { \
    constexpr int BN = (WN) * (NT) * 16; \
    dim3 g((N + BN - 1) / BN, GSK, 1); \
    v22_h4_256<MT, NT, WM, WN, SLC, PM, WM2, 1><<<g, (WM)*(WN)*64, 0, st>>>(A, W, SA, SW, Partial, Out, M, N, K, GSK); \
    launch_red<64>(st, Partial, SA, SW, Out, M, N, GSK); \
}

#define DEF_CK(TAG, MT, NT, WK, SLC, DA) \
void launch_##TAG(hipStream_t st, const int8_t* A, const int8_t* W, const float* SA, const float* SW, \
                  int32_t* Partial, uint16_t* Out, int M, int N, int K, int GSK) { \
    (void)Partial; (void)GSK; \
    constexpr int BN = (NT) * 16; \
    dim3 g((N + BN - 1) / BN, 1, 1); \
    v22_ck_256<MT, NT, WK, SLC, DA, 1><<<g, (WK)*64, 0, st>>>(A, W, SA, SW, Out, M, N, K); \
}

#define DEF_CK128(TAG, MT, NT, SLC) \
void launch_##TAG(hipStream_t st, const int8_t* A, const int8_t* W, const float* SA, const float* SW, \
                  int32_t* Partial, uint16_t* Out, int M, int N, int K, int GSK) { \
    (void)Partial; (void)GSK; \
    constexpr int BN = (NT) * 16; \
    dim3 g((N + BN - 1) / BN, 1, 1); \
    v22_ck_k128<MT, NT, SLC, 1><<<g, 256, 0, st>>>(A, W, SA, SW, Out, M, N, K); \
}

#define DEF_2B(TAG, MT, NT, WM, WN, SLC) \
void launch_##TAG(hipStream_t st, const int8_t* A, const int8_t* W, const float* SA, const float* SW, \
                  int32_t* Partial, uint16_t* Out, int M, int N, int K, int GSK) { \
    constexpr int BN = (WN) * (NT) * 16; \
    dim3 g((N + BN - 1) / BN, GSK, 1); \
    v22_2buf_32<MT, NT, WM, WN, SLC, 1><<<g, (WM)*(WN)*64, 0, st>>>(A, W, SA, SW, Partial, Out, M, N, K, GSK); \
    launch_red<64>(st, Partial, SA, SW, Out, M, N, GSK); \
}

// Low-VGPR v22_h4_256 (aim <= 82 VGPRs = Occ=3!)
DEF_H4(h4_2x2_64_w0_p0, 1, 2, 2, 2, false, 0, 0)
DEF_H4(h4_2x2_64_w1_p0, 1, 2, 2, 2, false, 0, 1)
DEF_H4(h4_2x2_64_w1_p1, 1, 2, 2, 2, false, 1, 1)
DEF_H4(h4_2x2_64_w1_p2, 1, 2, 2, 2, false, 2, 1)
DEF_H4(h4_2x2_64_w1_s1, 1, 2, 2, 2, true,  2, 1)
DEF_H4(h4_2x2_32_w0_p2, 1, 1, 2, 2, true,  2, 0)
DEF_H4(h4_1x3_48_w1_p2, 2, 1, 1, 3, true,  2, 1)
DEF_H4(h4_2x2_32_s0_p2, 1, 1, 2, 2, false, 2, 0)

// M<=16 (BM=16)
DEF_H4(h4_m16_64_w0_p2, 1, 1, 1, 4, false, 2, 0)
DEF_H4(h4_m16_64_s1_p2, 1, 1, 1, 4, true,  2, 0)
DEF_CK128(ck128_m16_32, 1, 2, true)

// M<=48 (BM=48 -> MT=3, WM=1? Wait: WM=1 MT=3 WN=4 NT=1 -> BM=48, BN=64!)
DEF_H4(h4_m48_64_w1_p0, 3, 1, 1, 4, false, 0, 1)

// CoopK low-LDS Occ=4
DEF_CK(ck_16_sa1,       2, 1, 4, true,  false)
DEF_CK(ck_16_sa1_s0,    2, 1, 4, false, false)
DEF_CK128(ck128_32_s1,  2, 2, true)
DEF_CK128(ck128_32_s0,  2, 2, false)
DEF_CK128(ck128_64_s1,  2, 4, true)
DEF_2B(2b_2x2_32,       1, 1, 2, 2, true)
}
'''

SYMS = [
    "h4_2x2_64_w0_p0", "h4_2x2_64_w1_p0", "h4_2x2_64_w1_p1", "h4_2x2_64_w1_p2", "h4_2x2_64_w1_s1",
    "h4_2x2_32_w0_p2", "h4_2x2_32_s0_p2", "h4_1x3_48_w1_p2",
    "h4_m16_64_w0_p2", "h4_m16_64_s1_p2", "ck128_m16_32",
    "h4_m48_64_w1_p0",
    "ck_16_sa1", "ck_16_sa1_s0", "ck128_32_s1", "ck128_32_s0", "ck128_64_s1", "2b_2x2_32",
]

def build():
    out = Path("/tmp/proto14.so")
    src = Path("/tmp/proto14.hip")
    src.write_text(HIP_SRC)
    cmd = [
        "/opt/dtk/bin/hipcc", "-std=c++17", "-O3", "-shared", "-fPIC",
        "--offload-arch=gfx938", "-mcode-object-version=6", "-D_GLIBCXX_USE_CXX11_ABI=1",
        "-Rpass-analysis=kernel-resource-usage",
        str(src), "-o", str(out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    print("=== Resource Usage (VGPR / LDS / Spill) ===")
    cur = None
    for line in res.stderr.splitlines():
        if "Function Name:" in line:
            cur = line.split("Function Name:", 1)[1].split(" ")[1][:64]
            if "reduce" in cur or "swap64" in cur: cur = None
        elif cur:
            s = line.strip()
            for k in ("VGPRs:", "VGPRs Spill:", "LDS Size:", "Occupancy:", "ScratchSize:"):
                if k in s:
                    print(f"  {cur:64s} | {s.split('[-Rpass', 1)[0].strip()}")
    lib = ctypes.CDLL(str(out))
    for sym in SYMS:
        fn = getattr(lib, "launch_" + sym)
        fn.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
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
    partial = torch.empty((8, 64, 36864), device="cuda", dtype=torch.int32)
    stp = torch.cuda.current_stream().cuda_stream

    print("\n=== V22 Parity Check (M=12, 30, 48) ===")
    for pm, tag in [(12, "m16"), (30, "std"), (48, "m48")]:
        for (pn, pk) in [(1792, 5120), (4608, 5120)]:
            pa = torch.randint(-64, 65, (pm, pk), device="cuda", dtype=torch.int8)
            pw = torch.randint(-64, 65, (pn, pk), device="cuda", dtype=torch.int8)
            psa = torch.rand((pm,), device="cuda", dtype=torch.float32) * 0.05 + 0.01
            psw = torch.rand((pn,), device="cuda", dtype=torch.float32) * 0.05 + 0.01
            pref = ((pa.float() @ pw.t().float()) * psa[:, None] * psw[None, :]).to(torch.bfloat16)
            pout = torch.empty((pm, pn), device="cuda", dtype=torch.bfloat16)
            for sym in SYMS:
                if "_m16_" in sym and pm > 16: continue
                if "_m48_" in sym and pm <= 32: continue
                if "_m16_" not in sym and "_m48_" not in sym and (pm <= 16 or pm > 32): continue
                for g in ([1] if ("ck" in sym) else [1, 3]):
                    pout.zero_()
                    getattr(lib, "launch_" + sym)(stp, pa.data_ptr(), pw.data_ptr(), psa.data_ptr(), psw.data_ptr(),
                                                  partial.data_ptr(), pout.data_ptr(), pm, pn, pk, g)
                    torch.cuda.synchronize()
                    diff = (pout.float() - pref.float()).abs().max().item()
                    assert diff <= 0.125, f"FAIL {sym} M={pm} g={g} ({pn},{pk}) diff={diff}"
            del pa, pw, psa, psw, pref, pout
    torch.cuda.empty_cache()
    print("Parity PASSED!", flush=True)

    shapes = [
        ("Q/KV-A",       1792,   5120, [1, 2, 3], 40),
        ("WQ-B",        32768,   1280, [1],       40),
        ("WO-B",         5120,   8192, [1, 2, 3], 40),
        ("SharedGateUp", 4608,   5120, [1, 2, 3], 40),
        ("SharedDown",   5120,   2304, [1, 2],    40),
        ("IndexerWQB",   4096,   1280, [1],        8),
        ("EngramWKV",   25600,   6144, [1],        2),
        ("WQ-B_16k",    16384,   1536, [1],        0),
        ("LMHead",     129280,   5120, [1],        0),
    ]
    for M in [24, 30, 12, 48]:
        print(f"\n=== Cold-L2 HIP Graph Benchmark (M={M}) ===")
        tot_210 = 0.0
        for label, n, k, gsks, calls in shapes:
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
                    if "_m16_" not in sym: continue
                elif M <= 32:
                    if "_m16_" in sym or "_m48_" in sym: continue
                else:
                    if "_m48_" not in sym: continue
                if n >= 16384 and ("_32_" in sym or "_16_" in sym or "_48_" in sym or sym.endswith("_32")): continue
                for g in gsks:
                    if g > 1 and ("ck" in sym): continue
                    fn = getattr(lib, "launch_" + sym)
                    def run_one(fn=fn, g=g):
                        s = torch.cuda.current_stream().cuda_stream
                        for idx in range(nr):
                            fn(s, ap, wps[idx], sap, swps[idx], pp, op, M, n, k, g)
                    t = bench_graph(run_one, nr, 4, 20)
                    res.append((t, f"{sym}_g{g}"))
            res.sort()
            if calls and res: tot_210 += res[0][0] * calls / 1000.0
            print(f"{label:12s} ({n:6d},{k:4d}): " + " | ".join(f"{nm}:{t:.2f}us" for t, nm in res[:4]), flush=True)
            del ws, sws, a, sa, out
            torch.cuda.empty_cache()
        if tot_210 > 0:
            print(f"--> M={M} 210-call Target Total: {tot_210:.3f} ms", flush=True)

if __name__ == "__main__":
    main()
