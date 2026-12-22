#!/usr/bin/env python3
"""Proto v8: Isolate & fix MMAC RAW stalls, unbatched ds_read, LDS bank conflicts, and HBM overlap."""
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

// Write 16B to swizzled LDS, optionally splitting into 2x8B to give 0-way bank conflicts on 16-lane MMAC ds_read_b64
template <bool NO_BC>
__device__ __forceinline__ void store_128_lds(int8_t* base, int r, int c, u32x4 val) {
    int col_off = (c ^ (r & 7)) * 16;
    if constexpr (!NO_BC) {
        *reinterpret_cast<u32x4*>(base + r * 128 + col_off) = val;
    } else {
        int sub = (((r >> 3) ^ (r & 1)) & 1) * 8;
        const uint64_t* p64 = reinterpret_cast<const uint64_t*>(&val);
        *reinterpret_cast<uint64_t*>(base + r * 128 + col_off + sub) = p64[0];
        *reinterpret_cast<uint64_t*>(base + r * 128 + col_off + (sub ^ 8)) = p64[1];
    }
}

template <bool NO_BC>
__device__ __forceinline__ int rd64_off(int r, int c_orig, int sub8) {
    int col_off = (c_orig ^ (r & 7)) * 16;
    if constexpr (!NO_BC) return r * 128 + col_off + sub8;
    else return r * 128 + col_off + (sub8 ^ ((((r >> 3) ^ (r & 1)) & 1) * 8));
}

// =========================================================================
// Family 1: V16_COOP_K4_DBL (4-warp cooperative BK=128, double-buf LDS + 2-ahead HBM PGR!)
// Zero RAW stalls (NT=4,6,8 -> 8,12,16 acc/warp!), batched ds_read (ds_read2st64!), 1 sync/K=128!
// =========================================================================
template <int M_TILES, int N_TILES, bool W_SLC, bool NO_BC, int MIN_WG>
__global__ __launch_bounds__(256, MIN_WG)
void v16_coop_k4_dbl(
    const int8_t* __restrict__ A, const int8_t* __restrict__ W,
    const float* __restrict__ SA, const float* __restrict__ SW,
    int32_t* __restrict__ Partial, uint32_t* __restrict__ Sem,
    uint16_t* __restrict__ Out,
    int M, int N, int K, int GSK
) {
    constexpr int BM = M_TILES * 16;
    constexpr int BN = N_TILES * 16;
    constexpr int W_ROWS_PER_ITER = 32; // 256 / 8
    constexpr int W_LOAD_ITERS = BN / W_ROWS_PER_ITER;
    constexpr int A_LOAD_ITERS = (BM + W_ROWS_PER_ITER - 1) / W_ROWS_PER_ITER;
    static_assert(BN % 32 == 0);

    const int tid = threadIdx.x;
    const int wk = __builtin_hcu_readfirstlane(tid >> 6);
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
        alignas(16) int32_t red[3][(N_TILES >= 6 ? 1 : M_TILES)][N_TILES][64][4];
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

    const int c_orig = (wk << 1) + (kgrp >> 1);
    const int sub8 = (kgrp & 1) * 8;
    const int a_rd_off0 = rd64_off<NO_BC>(lane_id, c_orig, sub8);
    const int w_rd_off0 = rd64_off<NO_BC>(lane_id, c_orig, sub8);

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
            store_128_lds<NO_BC>(s.d.w[buf], r_lane + i * W_ROWS_PER_ITER, c_lane, wr[i]);
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            if constexpr (BM % W_ROWS_PER_ITER == 0)
                store_128_lds<NO_BC>(s.d.a[buf], r_lane + i * W_ROWS_PER_ITER, c_lane, ar[i]);
            else if (i * W_ROWS_PER_ITER + r_lane < BM)
                store_128_lds<NO_BC>(s.d.a[buf], r_lane + i * W_ROWS_PER_ITER, c_lane, ar[i]);
    };
    auto compute = [&](int buf) __attribute__((always_inline)) {
        i32x2 af[M_TILES];
        i32x2 wf[N_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            af[mt] = *reinterpret_cast<const i32x2*>(&s.d.a[buf][a_rd_off0 + mt * (16 * 128)]);
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt)
            wf[nt] = *reinterpret_cast<const i32x2*>(&s.d.w[buf][w_rd_off0 + nt * (16 * 128)]);
        asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt)
                acc[mt][nt] = HCU_MMAC_I8(wf[nt], af[mt], acc[mt][nt]);
    };

    if (k_start < k_end) {
        u32x4 wr0[W_LOAD_ITERS], ar0[A_LOAD_ITERS];
        u32x4 wr1[W_LOAD_ITERS], ar1[A_LOAD_ITERS];
        issue(k_start, wr0, ar0);
        if (k_start + 1 < k_end) issue(k_start + 1, wr1, ar1);
        if (k_start + 1 < k_end) wait_vmcnt<W_LOAD_ITERS + A_LOAD_ITERS>();
        else wait_vmcnt<0>();
        store(0, wr0, ar0);
        __syncthreads();

        int k = k_start;
        for (; k + 2 <= k_end - 1; k += 2) {
            issue(k + 2, wr0, ar0);
            compute(0);
            wait_vmcnt<W_LOAD_ITERS + A_LOAD_ITERS>();
            store(1, wr1, ar1);
            __syncthreads();

            if (k + 3 < k_end) {
                issue(k + 3, wr1, ar1);
                compute(1);
                wait_vmcnt<W_LOAD_ITERS + A_LOAD_ITERS>();
            } else {
                compute(1);
                wait_vmcnt<0>();
            }
            store(0, wr0, ar0);
            __syncthreads();
        }
        if (k == k_end - 2) {
            compute(0);
            wait_vmcnt<0>();
            store(1, wr1, ar1);
            __syncthreads();
            compute(1);
        } else {
            compute(0);
        }
    }

    // Reduce 4 warps in LDS (only wk=1..3 write!)
    if constexpr (N_TILES >= 6) {
        for (int mt = 0; mt < M_TILES; ++mt) {
            __syncthreads();
            if (wk > 0) {
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt)
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) s.red[wk - 1][0][nt][lane][r] = acc[mt][nt][r];
            }
            __syncthreads();
            if (wk == 0) {
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt)
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                        acc[mt][nt][r] += s.red[0][0][nt][lane][r] + s.red[1][0][nt][lane][r] + s.red[2][0][nt][lane][r];
            }
        }
    } else {
        __syncthreads();
        if (wk > 0) {
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt)
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) s.red[wk - 1][mt][nt][lane][r] = acc[mt][nt][r];
        }
        __syncthreads();
        if (wk == 0) {
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt)
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                        acc[mt][nt][r] += s.red[0][mt][nt][lane][r] + s.red[1][mt][nt][lane][r] + s.red[2][mt][nt][lane][r];
        }
    }

    if (wk == 0) {
        if (GSK == 1) {
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                int n_col = cta_n0 + nt * 16 + lane_id;
                if (n_col < N) {
                    float sw_val = SW[n_col];
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt)
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            int m_row = mt * 16 + kgrp + r * 4;
                            if (m_row < M)
                                Out[static_cast<int64_t>(m_row) * N + n_col] = f32_to_bf16_u16(static_cast<float>(acc[mt][nt][r]) * SA[m_row] * sw_val);
                        }
                }
            }
        } else {
            // Fast atomic semaphore Split-K reduction (no Stage-2 launch overhead!)
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                int n_col = cta_n0 + nt * 16 + lane_id;
                if (n_col < N) {
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt)
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            int m_row = mt * 16 + kgrp + r * 4;
                            if (m_row < M)
                                Partial[(static_cast<int64_t>(gsk_id) * M + m_row) * N + n_col] = acc[mt][nt][r];
                        }
                }
            }
            __threadfence();
        }
    }
    if (GSK > 1) {
        __syncthreads();
        if (tid == 0) {
            unsigned int old = atomicAdd(&Sem[blockIdx.x], 1u);
            s.red[0][0][0][0][0] = (old == static_cast<unsigned int>(GSK - 1)) ? 1 : 0;
        }
        __syncthreads();
        if (s.red[0][0][0][0][0]) {
            if (tid == 0) Sem[blockIdx.x] = 0;
            // All 256 threads cooperate to reduce across GSK splits for this N-tile!
            const int total_elems = M * min(BN, N - cta_n0);
            const int valid_w = min(BN, N - cta_n0);
            for (int idx = tid; idx < total_elems; idx += 256) {
                int m_row = idx / valid_w;
                int ln = idx - m_row * valid_w;
                int n_col = cta_n0 + ln;
                int32_t tot = 0;
                for (int g = 0; g < GSK; ++g)
                    tot += Partial[(static_cast<int64_t>(g) * M + m_row) * N + n_col];
                Out[static_cast<int64_t>(m_row) * N + n_col] = f32_to_bf16_u16(static_cast<float>(tot) * SA[m_row] * SW[n_col]);
            }
        }
    }
}

// =========================================================================
// Family 2: V16_COOP_K2_BK64 (BK=64, 4 warps = 2 WN x 2 WK, 1-ahead/2-ahead PGR!)
// Ultra low VGPR & tiny LDS (12KB for BN=64, 20KB for BN=128) -> high occupancy + batched ds_read!
// =========================================================================
template <int M_TILES, int BN, bool W_SLC, bool NO_BC, int MIN_WG>
__global__ __launch_bounds__(256, MIN_WG)
void v16_coop_k2_bk64(
    const int8_t* __restrict__ A, const int8_t* __restrict__ W,
    const float* __restrict__ SA, const float* __restrict__ SW,
    int32_t* __restrict__ Partial, uint32_t* __restrict__ Sem,
    uint16_t* __restrict__ Out,
    int M, int N, int K, int GSK
) {
    constexpr int BM = M_TILES * 16;
    constexpr int WN_WARPS = 2;
    constexpr int WK_WARPS = 2;
    constexpr int NT = (BN / WN_WARPS) / 16;
    constexpr int W_ROWS_PER_ITER = 256 / 4; // 64 rows per load!
    constexpr int W_LOAD_ITERS = BN / W_ROWS_PER_ITER;
    constexpr int A_LOAD_ITERS = 1; // BM <= 64
    static_assert(BN % 64 == 0 && BM <= 64);

    const int tid = threadIdx.x;
    const int warp_id = __builtin_hcu_readfirstlane(tid >> 6);
    const int wn = warp_id >> 1; // 0..1 along N
    const int wk = warp_id & 1;  // 0..1 along K (0..31, 32..63)
    const int lane = tid & 63;
    const int lane_id = lane & 15;
    const int kgrp = lane >> 4;
    const int gsk_id = blockIdx.y;
    const int cta_n0 = blockIdx.x * BN;
    const int warp_n0 = cta_n0 + wn * (NT * 16);

    const int total_k64 = K >> 6;
    const int k_start = (gsk_id * total_k64) / GSK;
    const int k_end = ((gsk_id + 1) * total_k64) / GSK;

    __shared__ union {
        struct {
            alignas(16) int8_t w[2][BN * 64];
            alignas(16) int8_t a[2][BM * 64];
        } d;
        alignas(16) int32_t red[WN_WARPS][M_TILES][NT][64][4];
    } s;

    i32x4 acc[M_TILES][NT];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) acc[mt][nt] = {0, 0, 0, 0};

    const int r_lane = tid >> 2; // 0..63
    const int c_lane = tid & 3;  // 0..3 (each 16B)
    const int valid_n = min(BN, N - cta_n0);
    const u32x4 rsrc_w = make_rsrc_bound(W + static_cast<int64_t>(cta_n0) * K, static_cast<uint32_t>(valid_n) * K);
    const u32x4 rsrc_a = make_rsrc_bound(A, static_cast<uint32_t>(M) * K);

    const int row_k_step = W_ROWS_PER_ITER * K;
    const int w_voff0 = r_lane * K + c_lane * 16;

    // 64B row swizzle: xor c_in_4 (0..3) with (r & 3). If NO_BC, split 8B with (((r >> 2) ^ (r & 1)) & 1)*8?
    // Check 64B stride: rows r and r+2 differ by 128B (same bank!), r and r+1 differ by 64B (16 banks).
    // With (c ^ (r & 3)) * 16 + (((r >> 2) ^ ((r >> 1) & 1)) & 1) * 8 across lane_id=0..15:
    // r&1 covers 64B halves (0 vs 64), r&3 covers 4 slots -> bits (r>>1)&1 and (r>>2)&1 distinguish 4 groups of 4!
    auto store64_lds = [&](int8_t* base, int r, int c, u32x4 val) __attribute__((always_inline)) {
        int col_off = (c ^ (r & 3)) * 16;
        if constexpr (!NO_BC) {
            *reinterpret_cast<u32x4*>(base + r * 64 + col_off) = val;
        } else {
            int sub = (((r >> 2) ^ ((r >> 1) & 1)) & 1) * 8;
            const uint64_t* p64 = reinterpret_cast<const uint64_t*>(&val);
            *reinterpret_cast<uint64_t*>(base + r * 64 + col_off + sub) = p64[0];
            *reinterpret_cast<uint64_t*>(base + r * 64 + col_off + (sub ^ 8)) = p64[1];
        }
    };
    auto rd64_off_bk64 = [&](int r, int c_orig, int s8) __attribute__((always_inline)) -> int {
        int col_off = (c_orig ^ (r & 3)) * 16;
        if constexpr (!NO_BC) return r * 64 + col_off + s8;
        else return r * 64 + col_off + (s8 ^ ((((r >> 2) ^ ((r >> 1) & 1)) & 1) * 8));
    };

    const int c_orig = (wk << 1) + (kgrp >> 1);
    const int sub8 = (kgrp & 1) * 8;
    const int a_rd_off0 = rd64_off_bk64(lane_id, c_orig, sub8);
    const int w_rd_off0 = rd64_off_bk64(wn * (NT * 16) + lane_id, c_orig, sub8);

    auto issue = [&](int k_idx, u32x4 (&wr)[W_LOAD_ITERS], u32x4 (&ar)[A_LOAD_ITERS]) __attribute__((always_inline)) {
        int s_k = k_idx * 64;
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, s_k + i * row_k_step, w_voff0);
        ar[0] = bload_x4<false>(rsrc_a, s_k, w_voff0);
    };
    auto store = [&](int buf, const u32x4 (&wr)[W_LOAD_ITERS], const u32x4 (&ar)[A_LOAD_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i)
            store64_lds(s.d.w[buf], r_lane + i * W_ROWS_PER_ITER, c_lane, wr[i]);
        if (r_lane < BM)
            store64_lds(s.d.a[buf], r_lane, c_lane, ar[0]);
    };
    auto compute = [&](int buf) __attribute__((always_inline)) {
        i32x2 af[M_TILES];
        i32x2 wf[NT];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            af[mt] = *reinterpret_cast<const i32x2*>(&s.d.a[buf][a_rd_off0 + mt * (16 * 64)]);
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            wf[nt] = *reinterpret_cast<const i32x2*>(&s.d.w[buf][w_rd_off0 + nt * (16 * 64)]);
        asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt)
                acc[mt][nt] = HCU_MMAC_I8(wf[nt], af[mt], acc[mt][nt]);
    };

    if (k_start < k_end) {
        u32x4 wr0[W_LOAD_ITERS], ar0[A_LOAD_ITERS];
        u32x4 wr1[W_LOAD_ITERS], ar1[A_LOAD_ITERS];
        issue(k_start, wr0, ar0);
        if (k_start + 1 < k_end) issue(k_start + 1, wr1, ar1);
        if (k_start + 1 < k_end) wait_vmcnt<W_LOAD_ITERS + A_LOAD_ITERS>();
        else wait_vmcnt<0>();
        store(0, wr0, ar0);
        __syncthreads();

        int k = k_start;
        for (; k + 2 <= k_end - 1; k += 2) {
            issue(k + 2, wr0, ar0);
            compute(0);
            wait_vmcnt<W_LOAD_ITERS + A_LOAD_ITERS>();
            store(1, wr1, ar1);
            __syncthreads();

            if (k + 3 < k_end) {
                issue(k + 3, wr1, ar1);
                compute(1);
                wait_vmcnt<W_LOAD_ITERS + A_LOAD_ITERS>();
            } else {
                compute(1);
                wait_vmcnt<0>();
            }
            store(0, wr0, ar0);
            __syncthreads();
        }
        if (k == k_end - 2) {
            compute(0);
            wait_vmcnt<0>();
            store(1, wr1, ar1);
            __syncthreads();
            compute(1);
        } else {
            compute(0);
        }
    }

    __syncthreads();
    if (wk == 1) {
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt)
                #pragma unroll
                for (int r = 0; r < 4; ++r) s.red[wn][mt][nt][lane][r] = acc[mt][nt][r];
    }
    __syncthreads();

    if (wk == 0) {
        i32x4 sum_acc[M_TILES][NT];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt)
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    sum_acc[mt][nt][r] = acc[mt][nt][r] + s.red[wn][mt][nt][lane][r];
        if (GSK == 1) {
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                int n_col = warp_n0 + nt * 16 + lane_id;
                if (n_col < N) {
                    float sw_val = SW[n_col];
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt)
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            int m_row = mt * 16 + kgrp + r * 4;
                            if (m_row < M)
                                Out[static_cast<int64_t>(m_row) * N + n_col] = f32_to_bf16_u16(static_cast<float>(sum_acc[mt][nt][r]) * SA[m_row] * sw_val);
                        }
                }
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                int n_col = warp_n0 + nt * 16 + lane_id;
                if (n_col < N) {
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt)
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            int m_row = mt * 16 + kgrp + r * 4;
                            if (m_row < M)
                                Partial[(static_cast<int64_t>(gsk_id) * M + m_row) * N + n_col] = sum_acc[mt][nt][r];
                        }
                }
            }
            __threadfence();
        }
    }
    if (GSK > 1) {
        __syncthreads();
        if (tid == 0) {
            unsigned int old = atomicAdd(&Sem[blockIdx.x], 1u);
            s.red[0][0][0][0][0] = (old == static_cast<unsigned int>(GSK - 1)) ? 1 : 0;
        }
        __syncthreads();
        if (s.red[0][0][0][0][0]) {
            if (tid == 0) Sem[blockIdx.x] = 0;
            const int valid_w = min(BN, N - cta_n0);
            const int total_elems = M * valid_w;
            for (int idx = tid; idx < total_elems; idx += 256) {
                int m_row = idx / valid_w;
                int ln = idx - m_row * valid_w;
                int n_col = cta_n0 + ln;
                int32_t tot = 0;
                for (int g = 0; g < GSK; ++g)
                    tot += Partial[(static_cast<int64_t>(g) * M + m_row) * N + n_col];
                Out[static_cast<int64_t>(m_row) * N + n_col] = f32_to_bf16_u16(static_cast<float>(tot) * SA[m_row] * SW[n_col]);
            }
        }
    }
}

// =========================================================================
// Family 3: V16_W2_BK64 (2 warps = 128 threads, BK=64, WN=2, NT=2, MT=2 -> 4 acc/warp, ZERO LDS reduction!)
// Smallest CTA footprint (128 threads, 12KB LDS dbl-buf -> up to 4-5 CTAs/CU!)
// =========================================================================
template <int M_TILES, int BN, bool W_SLC, bool NO_BC, int MIN_WG>
__global__ __launch_bounds__(128, MIN_WG)
void v16_w2_bk64(
    const int8_t* __restrict__ A, const int8_t* __restrict__ W,
    const float* __restrict__ SA, const float* __restrict__ SW,
    int32_t* __restrict__ Partial, uint32_t* __restrict__ Sem,
    uint16_t* __restrict__ Out,
    int M, int N, int K, int GSK
) {
    constexpr int BM = M_TILES * 16;
    constexpr int WN_WARPS = 2;
    constexpr int NT = (BN / WN_WARPS) / 16;
    constexpr int W_ROWS_PER_ITER = 128 / 4; // 32 rows/load
    constexpr int W_LOAD_ITERS = BN / W_ROWS_PER_ITER;
    constexpr int A_LOAD_ITERS = (BM + W_ROWS_PER_ITER - 1) / W_ROWS_PER_ITER;

    const int tid = threadIdx.x;
    const int wn = __builtin_hcu_readfirstlane(tid >> 6);
    const int lane = tid & 63;
    const int lane_id = lane & 15;
    const int kgrp = lane >> 4;
    const int gsk_id = blockIdx.y;
    const int cta_n0 = blockIdx.x * BN;
    const int warp_n0 = cta_n0 + wn * (NT * 16);

    const int total_k64 = K >> 6;
    const int k_start = (gsk_id * total_k64) / GSK;
    const int k_end = ((gsk_id + 1) * total_k64) / GSK;

    __shared__ struct {
        alignas(16) int8_t w[2][BN * 64];
        alignas(16) int8_t a[2][BM * 64];
        int done;
    } s;

    i32x4 acc[M_TILES][NT];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) acc[mt][nt] = {0, 0, 0, 0};

    const int r_lane = tid >> 2; // 0..31
    const int c_lane = tid & 3;  // 0..3
    const int valid_n = min(BN, N - cta_n0);
    const u32x4 rsrc_w = make_rsrc_bound(W + static_cast<int64_t>(cta_n0) * K, static_cast<uint32_t>(valid_n) * K);
    const u32x4 rsrc_a = make_rsrc_bound(A, static_cast<uint32_t>(M) * K);
    const int row_k_step = W_ROWS_PER_ITER * K;
    const int w_voff0 = r_lane * K + c_lane * 16;

    auto store64_lds = [&](int8_t* base, int r, int c, u32x4 val) __attribute__((always_inline)) {
        int col_off = (c ^ (r & 3)) * 16;
        if constexpr (!NO_BC) {
            *reinterpret_cast<u32x4*>(base + r * 64 + col_off) = val;
        } else {
            int sub = (((r >> 2) ^ ((r >> 1) & 1)) & 1) * 8;
            const uint64_t* p64 = reinterpret_cast<const uint64_t*>(&val);
            *reinterpret_cast<uint64_t*>(base + r * 64 + col_off + sub) = p64[0];
            *reinterpret_cast<uint64_t*>(base + r * 64 + col_off + (sub ^ 8)) = p64[1];
        }
    };
    auto rd64_off_bk64 = [&](int r, int c_orig, int s8) __attribute__((always_inline)) -> int {
        int col_off = (c_orig ^ (r & 3)) * 16;
        if constexpr (!NO_BC) return r * 64 + col_off + s8;
        else return r * 64 + col_off + (s8 ^ ((((r >> 2) ^ ((r >> 1) & 1)) & 1) * 8));
    };

    const int sub8 = (kgrp & 1) * 8;
    const int c0 = (kgrp >> 1);
    const int c1 = 2 + (kgrp >> 1);
    const int a_rd0 = rd64_off_bk64(lane_id, c0, sub8);
    const int a_rd1 = rd64_off_bk64(lane_id, c1, sub8);
    const int w_rd0 = rd64_off_bk64(wn * (NT * 16) + lane_id, c0, sub8);
    const int w_rd1 = rd64_off_bk64(wn * (NT * 16) + lane_id, c1, sub8);

    auto issue = [&](int k_idx, u32x4 (&wr)[W_LOAD_ITERS], u32x4 (&ar)[A_LOAD_ITERS]) __attribute__((always_inline)) {
        int s_k = k_idx * 64;
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, s_k + i * row_k_step, w_voff0);
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, s_k + i * row_k_step, w_voff0);
    };
    auto store = [&](int buf, const u32x4 (&wr)[W_LOAD_ITERS], const u32x4 (&ar)[A_LOAD_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i)
            store64_lds(s.w[buf], r_lane + i * W_ROWS_PER_ITER, c_lane, wr[i]);
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            if constexpr (BM % W_ROWS_PER_ITER == 0) store64_lds(s.a[buf], r_lane + i * W_ROWS_PER_ITER, c_lane, ar[i]);
            else if (i * W_ROWS_PER_ITER + r_lane < BM) store64_lds(s.a[buf], r_lane + i * W_ROWS_PER_ITER, c_lane, ar[i]);
    };
    auto compute = [&](int buf) __attribute__((always_inline)) {
        i32x2 af0[M_TILES], wf0[NT];
        i32x2 af1[M_TILES], wf1[NT];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) af0[mt] = *reinterpret_cast<const i32x2*>(&s.a[buf][a_rd0 + mt * (16 * 64)]);
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) wf0[nt] = *reinterpret_cast<const i32x2*>(&s.w[buf][w_rd0 + nt * (16 * 64)]);
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) af1[mt] = *reinterpret_cast<const i32x2*>(&s.a[buf][a_rd1 + mt * (16 * 64)]);
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) wf1[nt] = *reinterpret_cast<const i32x2*>(&s.w[buf][w_rd1 + nt * (16 * 64)]);
        asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) acc[mt][nt] = HCU_MMAC_I8(wf0[nt], af0[mt], acc[mt][nt]);
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) acc[mt][nt] = HCU_MMAC_I8(wf1[nt], af1[mt], acc[mt][nt]);
    };

    if (k_start < k_end) {
        u32x4 wr0[W_LOAD_ITERS], ar0[A_LOAD_ITERS];
        u32x4 wr1[W_LOAD_ITERS], ar1[A_LOAD_ITERS];
        issue(k_start, wr0, ar0);
        if (k_start + 1 < k_end) issue(k_start + 1, wr1, ar1);
        if (k_start + 1 < k_end) wait_vmcnt<W_LOAD_ITERS + A_LOAD_ITERS>();
        else wait_vmcnt<0>();
        store(0, wr0, ar0);
        __syncthreads();

        int k = k_start;
        for (; k + 2 <= k_end - 1; k += 2) {
            issue(k + 2, wr0, ar0);
            compute(0);
            wait_vmcnt<W_LOAD_ITERS + A_LOAD_ITERS>();
            store(1, wr1, ar1);
            __syncthreads();

            if (k + 3 < k_end) {
                issue(k + 3, wr1, ar1);
                compute(1);
                wait_vmcnt<W_LOAD_ITERS + A_LOAD_ITERS>();
            } else {
                compute(1);
                wait_vmcnt<0>();
            }
            store(0, wr0, ar0);
            __syncthreads();
        }
        if (k == k_end - 2) {
            compute(0);
            wait_vmcnt<0>();
            store(1, wr1, ar1);
            __syncthreads();
            compute(1);
        } else {
            compute(0);
        }
    }

    if (GSK == 1) {
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int n_col = warp_n0 + nt * 16 + lane_id;
            if (n_col < N) {
                float sw_val = SW[n_col];
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt)
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        int m_row = mt * 16 + kgrp + r * 4;
                        if (m_row < M)
                            Out[static_cast<int64_t>(m_row) * N + n_col] = f32_to_bf16_u16(static_cast<float>(acc[mt][nt][r]) * SA[m_row] * sw_val);
                    }
            }
        }
    } else {
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int n_col = warp_n0 + nt * 16 + lane_id;
            if (n_col < N) {
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt)
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        int m_row = mt * 16 + kgrp + r * 4;
                        if (m_row < M)
                            Partial[(static_cast<int64_t>(gsk_id) * M + m_row) * N + n_col] = acc[mt][nt][r];
                    }
            }
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            unsigned int old = atomicAdd(&Sem[blockIdx.x], 1u);
            s.done = (old == static_cast<unsigned int>(GSK - 1)) ? 1 : 0;
        }
        __syncthreads();
        if (s.done) {
            if (tid == 0) Sem[blockIdx.x] = 0;
            const int valid_w = min(BN, N - cta_n0);
            const int total_elems = M * valid_w;
            for (int idx = tid; idx < total_elems; idx += 128) {
                int m_row = idx / valid_w;
                int ln = idx - m_row * valid_w;
                int n_col = cta_n0 + ln;
                int32_t tot = 0;
                for (int g = 0; g < GSK; ++g)
                    tot += Partial[(static_cast<int64_t>(g) * M + m_row) * N + n_col];
                Out[static_cast<int64_t>(m_row) * N + n_col] = f32_to_bf16_u16(static_cast<float>(tot) * SA[m_row] * SW[n_col]);
            }
        }
    }
}

extern "C" {
#define DEF_K4(TAG, MT, NT, SLC, NBC, MW) \
void launch_k4_##TAG(hipStream_t st, const int8_t* A, const int8_t* W, const float* SA, const float* SW, \
                     int32_t* Partial, uint32_t* Sem, uint16_t* Out, int M, int N, int K, int GSK) { \
    constexpr int BN = (NT) * 16; \
    dim3 grid((N + BN - 1) / BN, GSK, 1); \
    v16_coop_k4_dbl<MT, NT, SLC, NBC, MW><<<grid, 256, 0, st>>>(A, W, SA, SW, Partial, Sem, Out, M, N, K, GSK); \
}

#define DEF_K2(TAG, MT, BN, SLC, NBC, MW) \
void launch_k2_##TAG(hipStream_t st, const int8_t* A, const int8_t* W, const float* SA, const float* SW, \
                     int32_t* Partial, uint32_t* Sem, uint16_t* Out, int M, int N, int K, int GSK) { \
    dim3 grid((N + (BN) - 1) / (BN), GSK, 1); \
    v16_coop_k2_bk64<MT, BN, SLC, NBC, MW><<<grid, 256, 0, st>>>(A, W, SA, SW, Partial, Sem, Out, M, N, K, GSK); \
}

#define DEF_W2(TAG, MT, BN, SLC, NBC, MW) \
void launch_w2_##TAG(hipStream_t st, const int8_t* A, const int8_t* W, const float* SA, const float* SW, \
                     int32_t* Partial, uint32_t* Sem, uint16_t* Out, int M, int N, int K, int GSK) { \
    dim3 grid((N + (BN) - 1) / (BN), GSK, 1); \
    v16_w2_bk64<MT, BN, SLC, NBC, MW><<<grid, 128, 0, st>>>(A, W, SA, SW, Partial, Sem, Out, M, N, K, GSK); \
}

DEF_K4(64_s0_b0, 2, 4, false, false, 1)
DEF_K4(64_s0_b1, 2, 4, false, true,  1)
DEF_K4(64_s1_b1, 2, 4, true,  true,  1)
DEF_K4(96_s0_b1, 2, 6, false, true,  1)
DEF_K4(96_s1_b1, 2, 6, true,  true,  1)
DEF_K4(128_s0_b1, 2, 8, false, true, 1)

DEF_K2(64_s0_b0,  2, 64,  false, false, 1)
DEF_K2(64_s0_b1,  2, 64,  false, true,  1)
DEF_K2(128_s0_b1, 2, 128, false, true,  1)
DEF_K2(128_s1_b1, 2, 128, true,  true,  1)

DEF_W2(64_s0_b0,  2, 64,  false, false, 1)
DEF_W2(64_s0_b1,  2, 64,  false, true,  1)
DEF_W2(64_s1_b1,  2, 64,  true,  true,  1)
}
'''

def build():
    out = Path("/tmp/proto8_fast.so")
    src = Path("/tmp/proto8_fast.hip")
    src.write_text(HIP_SRC)
    cmd = [
        "/opt/dtk/bin/hipcc", "-std=c++17", "-O3", "-shared", "-fPIC",
        "--offload-arch=gfx938", "-mcode-object-version=6", "-D_GLIBCXX_USE_CXX11_ABI=1",
        "-Rpass-analysis=kernel-resource-usage",
        str(src), "-o", str(out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    # Parse resource usage concisely
    cur_fn = None
    info = {}
    for line in res.stderr.splitlines():
        m = re.search(r"Function Name: (\S+)", line)
        if m:
            cur_fn = m.group(1).split("void ")[-1][:50]
            info[cur_fn] = {}
        elif cur_fn:
            for k in ("VGPRs", "SGPRs", "VGPRs Spill", "LDS Size", "Occupancy"):
                if line.strip().startswith(k + ":"):
                    info[cur_fn][k] = line.split(":", 1)[1].strip()
    print("=== Resource Usage ===")
    for fn, d in info.items():
        print(f"{fn:52s} -> {d}")
    lib = ctypes.CDLL(str(out))
    for sym in [
        "launch_k4_64_s0_b0", "launch_k4_64_s0_b1", "launch_k4_64_s1_b1",
        "launch_k4_96_s0_b1", "launch_k4_96_s1_b1", "launch_k4_128_s0_b1",
        "launch_k2_64_s0_b0", "launch_k2_64_s0_b1", "launch_k2_128_s0_b1", "launch_k2_128_s1_b1",
        "launch_w2_64_s0_b0", "launch_w2_64_s0_b1", "launch_w2_64_s1_b1",
    ]:
        fn = getattr(lib, sym)
        fn.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
    return lib

def bench_graph(fn, n_calls, n_warmup=10, n_iters=60):
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        fn()
    st.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=st):
        fn()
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

def main():
    lib = build()
    M = 30
    partial = torch.empty((8, 64, 36864), device="cuda", dtype=torch.int32)
    sem = torch.zeros((8192,), device="cuda", dtype=torch.uint32)

    # First parity check on non-trivial shape & split-k!
    print("\n=== Parity Check (M=30) ===")
    for (n, k) in [(1792, 5120), (4608, 5120), (5120, 2304), (32768, 1280)]:
        a = torch.randint(-64, 65, (M, k), device="cuda", dtype=torch.int8)
        w = torch.randint(-64, 65, (n, k), device="cuda", dtype=torch.int8)
        sa = (torch.rand((M,), device="cuda", dtype=torch.float32) * 0.05 + 0.01)
        sw = (torch.rand((n,), device="cuda", dtype=torch.float32) * 0.05 + 0.01)
        ref = ((a.float() @ w.t().float()) * sa[:, None] * sw[None, :]).to(torch.bfloat16)
        out = torch.empty((M, n), device="cuda", dtype=torch.bfloat16)
        st_ptr = torch.cuda.current_stream().cuda_stream
        for sym, gsk in [
            ("launch_k4_64_s0_b0", 1), ("launch_k4_64_s0_b1", 1), ("launch_k4_64_s0_b1", 4),
            ("launch_k4_96_s0_b1", 1), ("launch_k4_96_s0_b1", 4), ("launch_k4_128_s0_b1", 1),
            ("launch_k2_64_s0_b0", 1), ("launch_k2_64_s0_b1", 1), ("launch_k2_64_s0_b1", 4),
            ("launch_k2_128_s0_b1", 1), ("launch_k2_128_s0_b1", 4),
            ("launch_w2_64_s0_b0", 1), ("launch_w2_64_s0_b1", 1), ("launch_w2_64_s0_b1", 4),
        ]:
            out.zero_()
            getattr(lib, sym)(st_ptr, a.data_ptr(), w.data_ptr(), sa.data_ptr(), sw.data_ptr(),
                              partial.data_ptr(), sem.data_ptr(), out.data_ptr(), M, n, k, gsk)
            torch.cuda.synchronize()
            diff = (out.float() - ref.float()).abs().max().item()
            assert diff <= 0.125, f"FAIL {sym} gsk={gsk} ({n},{k}) diff={diff}"
        print(f"({n},{k}) ALL PASSED exact parity!", flush=True)
        del a, w, sa, sw, ref, out
    torch.cuda.empty_cache()

    SHAPES = [
        ("Q/KV-A",       1792,   5120),
        ("WQ-B",        32768,   1280),
        ("WO-B",         5120,   8192),
        ("SharedGateUp", 4608,   5120),
        ("SharedDown",   5120,   2304),
        ("IndexerWQB",   4096,   1280),
        ("EngramWKV",   25600,   6144),
        ("WQ-B_16k",    16384,   1536),
        ("LMHead",     129280,   5120),
    ]
    VARIANTS = [
        ("k4_64_s0_b0",  "launch_k4_64_s0_b0",  1),
        ("k4_64_s0_b1",  "launch_k4_64_s0_b1",  1),
        ("k4_64_s1_b1",  "launch_k4_64_s1_b1",  1),
        ("k4_64_g2",     "launch_k4_64_s0_b1",  2),
        ("k4_64_g4",     "launch_k4_64_s0_b1",  4),
        ("k4_96_s0_b1",  "launch_k4_96_s0_b1",  1),
        ("k4_96_s1_b1",  "launch_k4_96_s1_b1",  1),
        ("k4_96_g2",     "launch_k4_96_s0_b1",  2),
        ("k4_96_g3",     "launch_k4_96_s0_b1",  3),
        ("k4_128_s0_b1", "launch_k4_128_s0_b1", 1),
        ("k2_64_s0_b0",  "launch_k2_64_s0_b0",  1),
        ("k2_64_s0_b1",  "launch_k2_64_s0_b1",  1),
        ("k2_64_g2",     "launch_k2_64_s0_b1",  2),
        ("k2_64_g4",     "launch_k2_64_s0_b1",  4),
        ("k2_128_s0_b1", "launch_k2_128_s0_b1", 1),
        ("k2_128_s1_b1", "launch_k2_128_s1_b1", 1),
        ("k2_128_g2",    "launch_k2_128_s0_b1", 2),
        ("w2_64_s0_b0",  "launch_w2_64_s0_b0",  1),
        ("w2_64_s0_b1",  "launch_w2_64_s0_b1",  1),
        ("w2_64_s1_b1",  "launch_w2_64_s1_b1",  1),
        ("w2_64_g2",     "launch_w2_64_s0_b1",  2),
        ("w2_64_g4",     "launch_w2_64_s0_b1",  4),
    ]

    print("\n=== Cold-L2 HIP Graph Benchmark (M=30) ===")
    for label, n, k in SHAPES:
        w_bytes = n * k
        n_ring = 1 if w_bytes >= 64 * 1024 * 1024 else max(2, (32 * 1024 * 1024 + w_bytes - 1) // w_bytes)
        weights = [torch.randint(-8, 9, (n, k), device="cuda", dtype=torch.int8) for _ in range(n_ring)]
        sws = [torch.ones((n,), device="cuda", dtype=torch.float32) * 0.01 for _ in range(n_ring)]
        a = torch.randint(-8, 9, (M, k), device="cuda", dtype=torch.int8)
        sa = torch.ones((M,), device="cuda", dtype=torch.float32) * 0.01
        out = torch.empty((M, n), device="cuda", dtype=torch.bfloat16)
        results = []
        for vname, sym, gsk in VARIANTS:
            # Skip huge CTAs on huge N with gsk > 1 to avoid excessive grid
            if n >= 25600 and gsk > 1:
                continue
            fn = getattr(lib, sym)
            w_ptrs = [w.data_ptr() for w in weights]
            sw_ptrs = [s.data_ptr() for s in sws]
            a_ptr, sa_ptr = a.data_ptr(), sa.data_ptr()
            p_ptr, s_ptr, o_ptr = partial.data_ptr(), sem.data_ptr(), out.data_ptr()
            def step():
                st_ptr = torch.cuda.current_stream().cuda_stream
                for wp, swp in zip(w_ptrs, sw_ptrs):
                    fn(st_ptr, a_ptr, wp, sa_ptr, swp, p_ptr, s_ptr, o_ptr, M, n, k, gsk)
            t = bench_graph(step, n_ring, 6, 40)
            bw = (w_bytes / (t * 1e-6)) / 1e9
            results.append((t, bw, vname))
        results.sort()
        top = " | ".join(f"{vn}:{t:.2f}us({bw:.0f})" for t, bw, vn in results[:5])
        print(f"{label:13s} ({n:6d},{k:4d}): {top}", flush=True)
        del weights, sws, a, sa, out
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
