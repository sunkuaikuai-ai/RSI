#!/usr/bin/env python3
"""Proto v16:
1) epi2_x4 (LDS-staged coalesced uint4 16B BF16 store) on h4_256, h4_m48, 2buf_64_sa2, 2buf_32, h4_32, h4_80(5W)!
2) Test Occ=2 (2buf_64_sa2 & h4_256 lb=2) vs Occ=3 on WQ-B & LMHead!
3) Test BN=32 GSK=1 (h4_2x2_32 w0_p0 Occ=4 & 2buf_32 Occ=4) vs BN=80(5W) GSK=1 vs BN=64 GSK=2/3 + vectorized v24_reduce on WO-B & SharedGateUp & Q/KV-A!
4) Isolate v24_reduce standalone cost and optimize M=48 (h4_m48_3x2? no, 3x1 BN=32/64 & 2b_m48)!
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

template <int BM, int BN, int BLK_TH, int M_TILES, int N_TILES>
__device__ __forceinline__ void epilogue_store(
    int tid, int warp_m0, int wn, int lane_id, int kgrp, int cta_n0,
    int M, int N, int GSK, int gsk_id,
    const float* __restrict__ SA, const float* __restrict__ SW,
    int32_t* __restrict__ Partial, uint16_t* __restrict__ Out,
    int8_t* s_raw, i32x4 (&acc)[M_TILES][N_TILES]
) {
    if (GSK == 1) {
        // Stage BF16 (BM * BN * 2 bytes <= LDS size!) in s_raw and coalesced write uint64_t / u32x4!
        __syncthreads();
        uint16_t* s_out = reinterpret_cast<uint16_t*>(s_raw);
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
                    if (m_row < M)
                        s_out[m_row * BN + ln] = f32_to_bf16_u16(static_cast<float>(acc[mt][nt][r]) * SA[m_row] * sw_val);
                }
        }
        __syncthreads();
        if constexpr (BN % 16 == 0 && (BLK_TH % (BN / 8) == 0)) {
            constexpr int TH_PER_ROW = BN / 8; // 8 elem (16B) per thread! e.g. BN=64 -> 8 th/row -> 32 rows/iter! BN=32 -> 4 th/row!
            constexpr int ROWS_PER_STEP = BLK_TH / TH_PER_ROW;
            const int rb = tid / TH_PER_ROW;
            const int c8 = (tid % TH_PER_ROW) * 8;
            for (int r = rb; r < M; r += ROWS_PER_STEP) {
                if (cta_n0 + c8 + 7 < N) {
                    *reinterpret_cast<u32x4*>(&Out[static_cast<int64_t>(r) * N + cta_n0 + c8]) =
                        *reinterpret_cast<const u32x4*>(&s_out[r * BN + c8]);
                } else {
                    for (int k = 0; k < 8 && cta_n0 + c8 + k < N; ++k)
                        Out[static_cast<int64_t>(r) * N + cta_n0 + c8 + k] = s_out[r * BN + c8 + k];
                }
            }
        } else {
            // 4 elems (8B) per thread (handles BN=80: 80/4 = 20 th/row -> 320/20 = 16 rows/iter!)
            constexpr int TH_PER_ROW = BN / 4;
            constexpr int ROWS_PER_STEP = BLK_TH / TH_PER_ROW;
            const int rb = tid / TH_PER_ROW;
            const int c4 = (tid % TH_PER_ROW) * 4;
            for (int r = rb; r < M; r += ROWS_PER_STEP) {
                if (cta_n0 + c4 + 3 < N) {
                    *reinterpret_cast<uint64_t*>(&Out[static_cast<int64_t>(r) * N + cta_n0 + c4]) =
                        *reinterpret_cast<const uint64_t*>(&s_out[r * BN + c4]);
                } else {
                    for (int k = 0; k < 4 && cta_n0 + c4 + k < N; ++k)
                        Out[static_cast<int64_t>(r) * N + cta_n0 + c4 + k] = s_out[r * BN + c4 + k];
                }
            }
        }
    } else {
        // Coalesced int32 Partial write through s_raw? Note BM*BN*4 for 32*64 = 8KB <= 16KB!
        // For BM=48, BN=64: 48*64*4 = 12KB <= 16KB!
        __syncthreads();
        int32_t* s_par = reinterpret_cast<int32_t*>(s_raw);
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            int ln = wn * (N_TILES * 16) + nt * 16 + lane_id;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int m_row = warp_m0 + mt * 16 + kgrp + r * 4;
                    if (m_row < M) s_par[m_row * BN + ln] = acc[mt][nt][r];
                }
        }
        __syncthreads();
        constexpr int TH_PER_ROW = BN / 4; // 4 int32 (16B) per thread
        constexpr int ROWS_PER_STEP = BLK_TH / TH_PER_ROW;
        const int rb = tid / TH_PER_ROW;
        const int c4 = (tid % TH_PER_ROW) * 4;
        for (int r = rb; r < M; r += ROWS_PER_STEP) {
            if (cta_n0 + c4 + 3 < N) {
                *reinterpret_cast<i32x4*>(&Partial[(static_cast<int64_t>(gsk_id) * M + r) * N + cta_n0 + c4]) =
                    *reinterpret_cast<const i32x4*>(&s_par[r * BN + c4]);
            } else {
                for (int k = 0; k < 4 && cta_n0 + c4 + k < N; ++k)
                    Partial[(static_cast<int64_t>(gsk_id) * M + r) * N + cta_n0 + c4 + k] = s_par[r * BN + c4 + k];
            }
        }
    }
}

// =========================================================================
// Kernel 1: v24_h4_256 (BK=256, coalesced epilogue, configurable MAX_WG)
// =========================================================================
template <int M_TILES, int N_TILES, int WARPS_M, int WARPS_N, bool W_SLC, int MIN_WG>
__global__ __launch_bounds__(WARPS_M * WARPS_N * 64, MIN_WG)
void v24_h4_256(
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

    u32x4 ar[A_LOAD_ITERS], wr[W_LOAD_ITERS];
    i32x2 af[M_TILES][8];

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
        if constexpr (M_TILES >= 3) {
            #pragma unroll
            for (int g = 0; g < 2; ++g) {
                i32x2 wf[2][N_TILES];
                #pragma unroll
                for (int k0 = 0; k0 < 2; ++k0) {
                    int c_orig = ((g * 2 + k0) << 1) + (kgrp >> 1);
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
        } else {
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
            compute_half(0, 0); compute_half(128, 4);
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, s_k + i * row_k_step, w_voff0);
            __syncthreads(); wait_vmcnt<W_LOAD_ITERS>();
            store_a_read_af(); store_w_barrier();
        }
        compute_half(0, 0); compute_half(128, 4);
    }

    epilogue_store<BM, BN, BLK_TH, M_TILES, N_TILES>(
        tid, warp_m0, wn, lane_id, kgrp, cta_n0, M, N, GSK, gsk_id, SA, SW, Partial, Out, s_buf, acc
    );
}

// =========================================================================
// Kernel 2: v24_2buf (BK=128, double-buf s.w[2] & s.a[2], 1 barrier/iter, 0 vmcnt(0) drain + coalesced epilogue!)
// =========================================================================
template <int M_TILES, int N_TILES, int WARPS_M, int WARPS_N, bool W_SLC, int MIN_WG>
__global__ __launch_bounds__(WARPS_M * WARPS_N * 64, MIN_WG)
void v24_2buf(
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
    constexpr int A_LOAD_ITERS = (BM + W_ROWS_PER_ITER - 1) / W_ROWS_PER_ITER;

    const int tid = threadIdx.x;
    const int wid = __builtin_hcu_readfirstlane(tid >> 6);
    const int wm = (WARPS_M == 1) ? 0 : (wid / WARPS_N);
    const int wn = (WARPS_M == 1) ? wid : (wid - wm * WARPS_N);
    const int lane = tid & 63, lane_id = lane & 15, kgrp = lane >> 4;
    const int gsk_id = blockIdx.y;
    const int cta_n0 = blockIdx.x * BN;
    const int warp_m0 = wm * (M_TILES * 16);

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

    const int r_lane = tid >> 3, c_lane = tid & 7;
    const int valid_n = min(BN, N - cta_n0);
    const u32x4 rsrc_w = make_rsrc_bound(W + static_cast<int64_t>(cta_n0) * K, static_cast<uint32_t>(valid_n) * K);
    const u32x4 rsrc_a = make_rsrc_bound(A, static_cast<uint32_t>(M) * K);

    const int row_k_step = W_ROWS_PER_ITER * K;
    const int w_voff0 = r_lane * K + c_lane * 16;
    const int lds_off0 = r_lane * 128 + (c_lane ^ (r_lane & 7)) * 16;
    const int row_lds_step = W_ROWS_PER_ITER * 128;
    const int a_rd_row0 = warp_m0 + lane_id, w_rd_row0 = wn * (N_TILES * 16) + lane_id;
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
            if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM)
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
        u32x4 ar0[A_LOAD_ITERS], wr0[W_LOAD_ITERS], ar1[A_LOAD_ITERS], wr1[W_LOAD_ITERS];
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

    epilogue_store<BM, BN, BLK_TH, M_TILES, N_TILES>(
        tid, warp_m0, wn, lane_id, kgrp, cta_n0, M, N, GSK, gsk_id, SA, SW, Partial, Out, &s.w[0][0], acc
    );
}

template <int GSK, int VEC_E, int RED_TH>
__global__ __launch_bounds__(RED_TH)
void v24_reduce(
    const int32_t* __restrict__ Partial, const float* __restrict__ SA, const float* __restrict__ SW,
    uint16_t* __restrict__ Out, int M, int N
) {
    if constexpr (VEC_E == 8) {
        int idx8 = (blockIdx.x * RED_TH + threadIdx.x) * 8;
        int total = M * N;
        if (idx8 + 7 < total && (N & 7) == 0) {
            int m = idx8 / N, n = idx8 - m * N;
            i32x4 s0 = {0, 0, 0, 0}, s1 = {0, 0, 0, 0};
            #pragma unroll
            for (int g = 0; g < GSK; ++g) {
                const int64_t off = (static_cast<int64_t>(g) * M + m) * N + n;
                i32x4 p0 = *reinterpret_cast<const i32x4*>(&Partial[off]);
                i32x4 p1 = *reinterpret_cast<const i32x4*>(&Partial[off + 4]);
                s0[0] += p0[0]; s0[1] += p0[1]; s0[2] += p0[2]; s0[3] += p0[3];
                s1[0] += p1[0]; s1[1] += p1[1]; s1[2] += p1[2]; s1[3] += p1[3];
            }
            float sa_v = SA[m];
            const float* swp = SW + n;
            uint16_t out8[8];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                out8[i]     = f32_to_bf16_u16(static_cast<float>(s0[i]) * sa_v * swp[i]);
                out8[4 + i] = f32_to_bf16_u16(static_cast<float>(s1[i]) * sa_v * swp[4 + i]);
            }
            *reinterpret_cast<u32x4*>(&Out[idx8]) = *reinterpret_cast<const u32x4*>(out8);
        }
    } else {
        int idx4 = (blockIdx.x * RED_TH + threadIdx.x) * 4;
        if (idx4 + 3 < M * N) {
            int m = idx4 / N, n = idx4 - m * N;
            i32x4 sum = {0, 0, 0, 0};
            #pragma unroll
            for (int g = 0; g < GSK; ++g) {
                i32x4 p = *reinterpret_cast<const i32x4*>(&Partial[(static_cast<int64_t>(g) * M + m) * N + n]);
                sum[0] += p[0]; sum[1] += p[1]; sum[2] += p[2]; sum[3] += p[3];
            }
            float sa_v = SA[m]; const float* swp = SW + n; uint16_t out4[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) out4[i] = f32_to_bf16_u16(static_cast<float>(sum[i]) * sa_v * swp[i]);
            *reinterpret_cast<uint64_t*>(&Out[idx4]) = *reinterpret_cast<const uint64_t*>(out4);
        }
    }
}

template <int VEC_E, int RED_TH>
static void launch_red(hipStream_t st, const int32_t* Partial, const float* SA, const float* SW, uint16_t* Out, int M, int N, int GSK) {
    if (GSK <= 1) return;
    int blocks = ((M * N + VEC_E - 1) / VEC_E + RED_TH - 1) / RED_TH;
    if (GSK == 2) v24_reduce<2, VEC_E, RED_TH><<<blocks, RED_TH, 0, st>>>(Partial, SA, SW, Out, M, N);
    else if (GSK == 3) v24_reduce<3, VEC_E, RED_TH><<<blocks, RED_TH, 0, st>>>(Partial, SA, SW, Out, M, N);
    else if (GSK == 4) v24_reduce<4, VEC_E, RED_TH><<<blocks, RED_TH, 0, st>>>(Partial, SA, SW, Out, M, N);
}

extern "C" {
#define DEF_H4(TAG, MT, NT, WM, WN, SLC, MWG, VE, RT) \
void launch_##TAG(hipStream_t st, const int8_t* A, const int8_t* W, const float* SA, const float* SW, \
                  int32_t* Partial, uint16_t* Out, int M, int N, int K, int GSK) { \
    constexpr int BN = (WN) * (NT) * 16; \
    dim3 g((N + BN - 1) / BN, GSK, 1); \
    v24_h4_256<MT, NT, WM, WN, SLC, MWG><<<g, (WM)*(WN)*64, 0, st>>>(A, W, SA, SW, Partial, Out, M, N, K, GSK); \
    launch_red<VE, RT>(st, Partial, SA, SW, Out, M, N, GSK); \
}

#define DEF_2B(TAG, MT, NT, WM, WN, SLC, MWG, VE, RT) \
void launch_##TAG(hipStream_t st, const int8_t* A, const int8_t* W, const float* SA, const float* SW, \
                  int32_t* Partial, uint16_t* Out, int M, int N, int K, int GSK) { \
    constexpr int BN = (WN) * (NT) * 16; \
    dim3 g((N + BN - 1) / BN, GSK, 1); \
    v24_2buf<MT, NT, WM, WN, SLC, MWG><<<g, (WM)*(WN)*64, 0, st>>>(A, W, SA, SW, Partial, Out, M, N, K, GSK); \
    launch_red<VE, RT>(st, Partial, SA, SW, Out, M, N, GSK); \
}

// H4 (BK=256) with coalesced epi + MWG=1..3 + BN=32,64,80
DEF_H4(h4_2x2_64_mw1,  1, 2, 2, 2, false, 1, 8, 64)
DEF_H4(h4_2x2_64_mw3,  1, 2, 2, 2, false, 3, 8, 64)
DEF_H4(h4_2x2_64_s1,   1, 2, 2, 2, true,  1, 8, 64)
DEF_H4(h4_2x2_32_mw1,  1, 1, 2, 2, true,  1, 4, 64)
DEF_H4(h4_2x2_32_s0,   1, 1, 2, 2, false, 1, 4, 64)
DEF_H4(h4_2x5_80_s0,   2, 1, 1, 5, false, 1, 4, 64)
DEF_H4(h4_m48_64_s0,   3, 1, 1, 4, false, 1, 8, 64)

// 2BUF (BK=128) with Occ=2 (64) & Occ=4 (32) + coalesced epi!
DEF_2B(2b_2x2_64_s0,   1, 2, 2, 2, false, 1, 8, 64)
DEF_2B(2b_2x2_64_s1,   1, 2, 2, 2, true,  1, 8, 64)
DEF_2B(2b_2x2_32_s1,   1, 1, 2, 2, true,  1, 4, 64)
DEF_2B(2b_2x2_32_s0,   1, 1, 2, 2, false, 1, 4, 64)
DEF_2B(2b_m48_32_s1,   3, 1, 1, 2, true,  1, 4, 64)

void launch_red8_64(hipStream_t st, const int32_t* Partial, const float* SA, const float* SW, uint16_t* Out, int M, int N, int GSK) {
    launch_red<8, 64>(st, Partial, SA, SW, Out, M, N, GSK);
}
void launch_red8_128(hipStream_t st, const int32_t* Partial, const float* SA, const float* SW, uint16_t* Out, int M, int N, int GSK) {
    launch_red<8, 128>(st, Partial, SA, SW, Out, M, N, GSK);
}
void launch_red4_64(hipStream_t st, const int32_t* Partial, const float* SA, const float* SW, uint16_t* Out, int M, int N, int GSK) {
    launch_red<4, 64>(st, Partial, SA, SW, Out, M, N, GSK);
}
}
'''

SYMS = [
    "h4_2x2_64_mw1", "h4_2x2_64_mw3", "h4_2x2_64_s1", "h4_2x2_32_mw1", "h4_2x2_32_s0", "h4_2x5_80_s0", "h4_m48_64_s0",
    "2b_2x2_64_s0", "2b_2x2_64_s1", "2b_2x2_32_s1", "2b_2x2_32_s0", "2b_m48_32_s1",
]

def build():
    out = Path("/tmp/proto16.so")
    Path("/tmp/proto16.hip").write_text(HIP_SRC)
    res = subprocess.run([
        "/opt/dtk/bin/hipcc", "-std=c++17", "-O3", "-shared", "-fPIC",
        "--offload-arch=gfx938", "-mcode-object-version=6", "-D_GLIBCXX_USE_CXX11_ABI=1",
        "-Rpass-analysis=kernel-resource-usage",
        "/tmp/proto16.hip", "-o", str(out),
    ], capture_output=True, text=True, check=True)
    cur = None
    for line in res.stderr.splitlines():
        if "Function Name:" in line:
            cur = line.split("Function Name:", 1)[1].split(" ")[1][:60]
            if "reduce" in cur: cur = None
        elif cur:
            s = line.strip()
            for k in ("VGPRs:", "VGPRs Spill:", "Occupancy:", "LDS Size:"):
                if k in s: print(f"  {cur:60s} | {s.split('[-Rpass', 1)[0].strip()}")
    lib = ctypes.CDLL(str(out))
    for sym in SYMS:
        getattr(lib, "launch_" + sym).argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
    for rsym in ["red8_64", "red8_128", "red4_64"]:
        getattr(lib, "launch_" + rsym).argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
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

    print("\n=== V24 Parity Check (M=30 & M=48) ===")
    for pm, m48 in [(30, False), (48, True)]:
        for (pn, pk) in [(1792, 5120), (5120, 8192)]:
            pa = torch.randint(-64, 65, (pm, pk), device="cuda", dtype=torch.int8)
            pw = torch.randint(-64, 65, (pn, pk), device="cuda", dtype=torch.int8)
            psa = torch.rand((pm,), device="cuda", dtype=torch.float32) * 0.05 + 0.01
            psw = torch.rand((pn,), device="cuda", dtype=torch.float32) * 0.05 + 0.01
            pref = ((pa.float() @ pw.t().float()) * psa[:, None] * psw[None, :]).to(torch.bfloat16)
            pout = torch.empty((pm, pn), device="cuda", dtype=torch.bfloat16)
            for sym in SYMS:
                if ("m48" in sym) != m48: continue
                if "2x5_80" in sym and pn % 80 != 0: continue
                for g in [1, 3]:
                    pout.zero_()
                    getattr(lib, "launch_" + sym)(stp, pa.data_ptr(), pw.data_ptr(), psa.data_ptr(), psw.data_ptr(),
                                                  partial.data_ptr(), pout.data_ptr(), pm, pn, pk, g)
                    torch.cuda.synchronize()
                    diff = (pout.float() - pref.float()).abs().max().item()
                    assert diff <= 0.125, f"FAIL {sym} M={pm} g={g} ({pn},{pk}) diff={diff}"
            del pa, pw, psa, psw, pref, pout
    torch.cuda.empty_cache()
    print("Parity PASSED!", flush=True)

    # Check isolated reduce timing
    print("\n=== Isolated v24_reduce (M=30, N=5120, GSK=3) ===")
    rsa = torch.ones((30,), device="cuda", dtype=torch.float32) * 0.01
    rsw = torch.ones((5120,), device="cuda", dtype=torch.float32) * 0.01
    rout = torch.empty((30, 5120), device="cuda", dtype=torch.bfloat16)
    for rsym in ["red8_64", "red8_128", "red4_64"]:
        fn = getattr(lib, "launch_" + rsym)
        t = bench_graph(lambda fn=fn: [fn(torch.cuda.current_stream().cuda_stream, partial.data_ptr(), rsa.data_ptr(), rsw.data_ptr(), rout.data_ptr(), 30, 5120, 3) for _ in range(10)], 10, 5, 25)
        print(f"  {rsym}: {t:.2f} us")
    del rsa, rsw, rout

    for M in [30, 48]:
        print(f"\n=== Cold-L2 HIP Graph Benchmark (M={M}) ===")
        for label, n, k, gsks in [
            ("Q/KV-A",       1792,   5120, [1, 2, 3]),
            ("WQ-B",        32768,   1280, [1]),
            ("WO-B",         5120,   8192, [1, 2, 3]),
            ("SharedGateUp", 4608,   5120, [1, 2, 3]),
            ("SharedDown",   5120,   2304, [1, 2]),
            ("IndexerWQB",   4096,   1280, [1]),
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
                if (M > 32) != ("m48" in sym): continue
                if n >= 16384 and ("_32_" in sym or "_80_" in sym): continue
                if "2x5_80" in sym and n % 80 != 0: continue
                for g in gsks:
                    if "2x5_80" in sym and g > 1: continue
                    fn = getattr(lib, "launch_" + sym)
                    def run_one(fn=fn, g=g):
                        s = torch.cuda.current_stream().cuda_stream
                        for idx in range(nr): fn(s, ap, wps[idx], sap, swps[idx], pp, op, M, n, k, g)
                    t = bench_graph(run_one, nr, 4, 20)
                    res.append((t, f"{sym}_g{g}"))
            res.sort()
            print(f"{label:12s} ({n:6d},{k:4d}): " + " | ".join(f"{nm}:{t:.2f}us" for t, nm in res[:5]), flush=True)
            del ws, sws, a, sa, out
            torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
