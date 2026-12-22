#!/usr/bin/env python3
"""Proto v6: Test PGR=4 super-chunk (V14_K512 coop-4w) + V13 with L2-swizzled grid & conflict-free LDS + DirectToLds probe."""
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
// V14_PGR: Cooperative 4-warp intra-BK=128 with PGR-way (PGR=2,3,4) W+A prefetch!
// Inside each PGR-chunk batch: issues PGR*128B of W+A IN PARALLEL, overlaps compute of old batch!
// Only waits vmcnt(0) ONCE per PGR*128B!
// =========================================================================
template <int M_TILES, int N_TILES, int PGR, bool W_SLC, int MIN_WG>
__global__ __launch_bounds__(256, MIN_WG)
void gemm_v14_pgr(
    const int8_t* __restrict__ A, const int8_t* __restrict__ W,
    const float* __restrict__ SA, const float* __restrict__ SW,
    int32_t* __restrict__ Partial, uint16_t* __restrict__ Out,
    int M, int N, int K, int GSK
) {
    constexpr int BM = M_TILES * 16;
    constexpr int BN = N_TILES * 16;
    constexpr int W_ROWS_PER_ITER = 32; // 256 / 8
    constexpr int W_LOAD_ITERS = BN / W_ROWS_PER_ITER;
    constexpr int A_LOAD_ITERS = (BM + W_ROWS_PER_ITER - 1) / W_ROWS_PER_ITER;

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
        alignas(16) int32_t red[4][M_TILES][N_TILES][64][4];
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
    const int w_lds0 = r_lane * 128 + (c_lane ^ (r_lane & 7)) * 16;
    const int row_lds_step = W_ROWS_PER_ITER * 128;

    const int c_orig = (wk << 1) + (kgrp >> 1);
    const int sub8 = (kgrp & 1) * 8;
    const int a_rd_off0 = lane_id * 128 + (c_orig ^ (lane_id & 7)) * 16 + sub8;
    const int w_rd_off0 = lane_id * 128 + (c_orig ^ (lane_id & 7)) * 16 + sub8;

    auto issue_one = [&](int k_idx, u32x4 (&wr)[W_LOAD_ITERS], u32x4 (&ar)[A_LOAD_ITERS]) __attribute__((always_inline)) {
        int s_k = k_idx * 128;
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, s_k + i * row_k_step, w_voff0);
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, s_k + i * row_k_step, w_voff0);
    };
    auto store_one = [&](int buf, const u32x4 (&wr)[W_LOAD_ITERS], const u32x4 (&ar)[A_LOAD_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i)
            *reinterpret_cast<u32x4*>(&s.d.w[buf][w_lds0 + i * row_lds_step]) = wr[i];
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            if constexpr (BM % W_ROWS_PER_ITER == 0)
                *reinterpret_cast<u32x4*>(&s.d.a[buf][w_lds0 + i * row_lds_step]) = ar[i];
            else if (i * W_ROWS_PER_ITER + r_lane < BM)
                *reinterpret_cast<u32x4*>(&s.d.a[buf][w_lds0 + i * row_lds_step]) = ar[i];
    };
    auto compute_one = [&](int buf) __attribute__((always_inline)) {
        i32x2 af[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) af[mt] = *reinterpret_cast<const i32x2*>(&s.d.a[buf][a_rd_off0 + mt * 2048]);
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            i32x2 wf = *reinterpret_cast<const i32x2*>(&s.d.w[buf][w_rd_off0 + nt * 2048]);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) acc[mt][nt] = HCU_MMAC_I8(wf, af[mt], acc[mt][nt]);
        }
    };

    const int n_k = k_end - k_start;
    if (n_k > 0) {
        u32x4 wr[PGR][W_LOAD_ITERS], ar[PGR][A_LOAD_ITERS];
        int k = k_start;
        // Load first batch of PGR
        int first_cnt = min(PGR, n_k);
        #pragma unroll
        for (int p = 0; p < PGR; ++p) {
            if (p < first_cnt) issue_one(k + p, wr[p], ar[p]);
        }
        asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
        store_one(0, wr[0], ar[0]);
        __syncthreads();
        int buf = 0;

        // Loop over full PGR batches: while computing chunks 0..PGR-1 of cur batch, prefetch next batch into nxt!
        for (; k + PGR <= k_end; k += PGR) {
            u32x4 wnxt[PGR][W_LOAD_ITERS], anxt[PGR][A_LOAD_ITERS];
            const int nxt_k = k + PGR;
            const int nxt_cnt = min(PGR, k_end - nxt_k);
            // Issue ALL nxt_cnt chunks right now before computing chunk 0..PGR-1!
            #pragma unroll
            for (int p = 0; p < PGR; ++p) {
                if (p < nxt_cnt) issue_one(nxt_k + p, wnxt[p], anxt[p]);
            }
            // Compute & double-buffer-pipeline chunk 0..PGR-2 of current batch (wr[1..PGR-1] are ALREADY in VGPR!)
            #pragma unroll
            for (int p = 0; p < PGR - 1; ++p) {
                store_one(buf ^ 1, wr[p + 1], ar[p + 1]);
                compute_one(buf);
                __syncthreads();
                buf ^= 1;
            }
            // Compute final chunk (PGR-1) of current batch while waiting on nxt batch!
            compute_one(buf);
            if (nxt_cnt > 0) {
                asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
                store_one(buf ^ 1, wnxt[0], anxt[0]);
                __syncthreads();
                buf ^= 1;
                #pragma unroll
                for (int p = 1; p < PGR; ++p) {
                    if (p < nxt_cnt) {
                        #pragma unroll
                        for (int i = 0; i < W_LOAD_ITERS; ++i) wr[p][i] = wnxt[p][i];
                        #pragma unroll
                        for (int i = 0; i < A_LOAD_ITERS; ++i) ar[p][i] = anxt[p][i];
                    }
                }
            }
        }
        // Tail chunks (< PGR) if k_end - k > 0
        int rem = k_end - k;
        if (rem > 0) {
            // Note if we entered tail directly from prologue (n_k < PGR), wr[0..rem-1] are ready;
            // if we came from loop, wr[1..rem-1] and s_buf(0) were just stored!
            for (int p = 0; p < rem - 1; ++p) {
                store_one(buf ^ 1, wr[p + 1], ar[p + 1]);
                compute_one(buf);
                __syncthreads();
                buf ^= 1;
            }
            compute_one(buf);
        }
    }

    __syncthreads();
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt)
            #pragma unroll
            for (int r = 0; r < 4; ++r) s.red[wk][mt][nt][lane][r] = acc[mt][nt][r];
    __syncthreads();

    if (wk == 0) {
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            int n_col = cta_n0 + nt * 16 + lane_id;
            if (n_col < N) {
                float sw_val = (GSK == 1) ? SW[n_col] : 0.0f;
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt)
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        int m_row = mt * 16 + kgrp + r * 4;
                        if (m_row < M) {
                            int32_t sum = acc[mt][nt][r] + s.red[1][mt][nt][lane][r] + s.red[2][mt][nt][lane][r] + s.red[3][mt][nt][lane][r];
                            if (GSK == 1) Out[static_cast<int64_t>(m_row) * N + n_col] = f32_to_bf16_u16(static_cast<float>(sum) * SA[m_row] * sw_val);
                            else Partial[(static_cast<int64_t>(gsk_id) * M + m_row) * N + n_col] = sum;
                        }
                    }
            }
        }
    }
}

// =========================================================================
// V15_DBL_BUF_256: 2-ahead W+A prefetch into TWO BK=256 slots (PGR=2) on BN=64, 4w (or BN=32, 2w)!
// Zero HBM stall between compute and barriers!
// =========================================================================
template <int M_TILES, int N_TILES, int WARPS_N, bool W_SLC, int MIN_WG>
__global__ __launch_bounds__(WARPS_N * 64, MIN_WG)
void gemm_v15_pgr2_256(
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

    auto issue_k = [&](int s_k, u32x4 (&wr)[W_LOAD_ITERS], u32x4 (&ar)[A_LOAD_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, s_k + i * row_k_step, w_voff0);
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, s_k + i * row_k_step, w_voff0);
    };
    auto load_lds_and_read_af = [&](const u32x4 (&ar)[A_LOAD_ITERS], const u32x4 (&wr)[W_LOAD_ITERS], i32x2 (&af)[M_TILES][8]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            if constexpr (BM % W_ROWS_PER_ITER == 0) *reinterpret_cast<u32x4*>(&s_buf[a_lds0 + i * row_lds_step]) = ar[i];
            else if (i * W_ROWS_PER_ITER + r_lane < BM) *reinterpret_cast<u32x4*>(&s_buf[a_lds0 + i * row_lds_step]) = ar[i];
        __syncthreads();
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
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) *reinterpret_cast<u32x4*>(&s_buf[w_lds0 + i * row_lds_step]) = wr[i];
        __syncthreads();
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
        u32x4 wr0[W_LOAD_ITERS], ar0[A_LOAD_ITERS], wr1[W_LOAD_ITERS], ar1[A_LOAD_ITERS];
        i32x2 af[M_TILES][8];
        issue_k(k_start * 256, wr0, ar0);
        if (k_start + 1 < k_end) issue_k((k_start + 1) * 256, wr1, ar1);
        asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
        load_lds_and_read_af(ar0, wr0, af);
        int k = k_start;
        for (; k + 2 <= k_end - 1; k += 2) {
            u32x4 wr2[W_LOAD_ITERS], ar2[A_LOAD_ITERS], wr3[W_LOAD_ITERS], ar3[A_LOAD_ITERS];
            // Issue k+2 and k+3 BEFORE computing k & storing k+1!
            issue_k((k + 2) * 256, wr2, ar2);
            if (k + 3 < k_end) issue_k((k + 3) * 256, wr3, ar3);
            compute_w(af);
            __syncthreads();
            load_lds_and_read_af(ar1, wr1, af);
            compute_w(af);
            __syncthreads();
            asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
            load_lds_and_read_af(ar2, wr2, af);
            if (k + 3 < k_end) {
                #pragma unroll
                for (int i = 0; i < W_LOAD_ITERS; ++i) wr1[i] = wr3[i];
                #pragma unroll
                for (int i = 0; i < A_LOAD_ITERS; ++i) ar1[i] = ar3[i];
            }
        }
        if (k == k_end - 2) {
            compute_w(af);
            __syncthreads();
            load_lds_and_read_af(ar1, wr1, af);
            compute_w(af);
        } else {
            compute_w(af);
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

extern "C" void run_p6(int kind, int M, int N, int K, int GSK,
                       const int8_t* A, const int8_t* W, const float* SA, const float* SW,
                       int32_t* P, uint16_t* Out, void* st) {
    auto s = static_cast<hipStream_t>(st);
    // 0: V14_PGR2(BN64,S0), 1: V14_PGR3(BN64,S0), 2: V14_PGR4(BN64,S0), 3: V14_PGR4(BN32,S0), 4: V14_PGR4(BN96,S0)
    // 5: V14_PGR4(BN64,S1), 6: V14_PGR2(BN128,S0)
    // 7: V15(BN64,S0), 8: V15(BN64,S1), 9: V15(BN128,S0), 10: V15(BN128,S1)
    if (kind == 0)  hipLaunchKernelGGL((gemm_v14_pgr<2, 4, 2, false, 1>), dim3((N+63)/64,   GSK), dim3(256), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK);
    if (kind == 1)  hipLaunchKernelGGL((gemm_v14_pgr<2, 4, 3, false, 1>), dim3((N+63)/64,   GSK), dim3(256), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK);
    if (kind == 2)  hipLaunchKernelGGL((gemm_v14_pgr<2, 4, 4, false, 1>), dim3((N+63)/64,   GSK), dim3(256), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK);
    if (kind == 3)  hipLaunchKernelGGL((gemm_v14_pgr<2, 2, 4, false, 1>), dim3((N+31)/32,   GSK), dim3(256), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK);
    if (kind == 4)  hipLaunchKernelGGL((gemm_v14_pgr<2, 6, 4, false, 1>), dim3((N+95)/96,   GSK), dim3(256), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK);
    if (kind == 5)  hipLaunchKernelGGL((gemm_v14_pgr<2, 4, 4, true,  1>), dim3((N+63)/64,   GSK), dim3(256), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK);
    if (kind == 6)  hipLaunchKernelGGL((gemm_v14_pgr<2, 8, 2, false, 1>), dim3((N+127)/128, GSK), dim3(256), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK);
    if (kind == 7)  hipLaunchKernelGGL((gemm_v15_pgr2_256<2, 1, 4, false, 1>), dim3((N+63)/64,   GSK), dim3(256), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK);
    if (kind == 8)  hipLaunchKernelGGL((gemm_v15_pgr2_256<2, 1, 4, true,  1>), dim3((N+63)/64,   GSK), dim3(256), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK);
    if (kind == 9)  hipLaunchKernelGGL((gemm_v15_pgr2_256<2, 2, 4, false, 1>), dim3((N+127)/128, GSK), dim3(256), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK);
    if (kind == 10) hipLaunchKernelGGL((gemm_v15_pgr2_256<2, 2, 4, true,  1>), dim3((N+127)/128, GSK), dim3(256), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK);
    if (GSK == 2) hipLaunchKernelGGL((gsk_red<2>), dim3((N+255)/256, M), dim3(256), 0, s, P, SA, SW, Out, M, N);
    if (GSK == 3) hipLaunchKernelGGL((gsk_red<3>), dim3((N+255)/256, M), dim3(256), 0, s, P, SA, SW, Out, M, N);
    if (GSK == 4) hipLaunchKernelGGL((gsk_red<4>), dim3((N+255)/256, M), dim3(256), 0, s, P, SA, SW, Out, M, N);
}
'''

tmpd = tempfile.mkdtemp(prefix="p6_")
src_p = Path(tmpd) / "p6.hip"
so_p = Path(tmpd) / "p6.so"
src_p.write_text(HIP_SRC)
res = subprocess.run(["/opt/dtk/bin/hipcc", "-std=c++17", "-O3", "--offload-arch=gfx938", "-mcode-object-version=6", "-Wno-return-type-void-func", "-D_GLIBCXX_USE_CXX11_ABI=1", "-Rpass-analysis=kernel-resource-usage", "-shared", "-fPIC", str(src_p), "-o", str(so_p)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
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
lib.run_p6.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]

def bench_graph(fn, n_calls, n_warmup=4, n_iters=25):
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
for kk in (1280, 768, 256):
    a = torch.randint(-8, 9, (30, kk), device="cuda", dtype=torch.int8)
    w = torch.randint(-8, 9, (288, kk), device="cuda", dtype=torch.int8)
    sa = torch.rand((30,), device="cuda", dtype=torch.float32) * 0.02 + 0.001
    sw = torch.rand((288,), device="cuda", dtype=torch.float32) * 0.02 + 0.001
    out = torch.empty((30, 288), device="cuda", dtype=torch.bfloat16)
    ref = ((a.float() @ w.float().t()) * sa.reshape(30, 1) * sw.reshape(1, 288)).bfloat16()
    for kind in range(11):
        for g in (1, 2, 3):
            out.zero_()
            with torch.cuda.stream(st):
                lib.run_p6(kind, 30, 288, kk, g, a.data_ptr(), w.data_ptr(), sa.data_ptr(), sw.data_ptr(), P.data_ptr(), out.data_ptr(), st.cuda_stream)
            st.synchronize()
            assert torch.equal(out, ref), f"FAIL kind={kind} kk={kk} g={g}"
print("All PGR V14 & V15 Parity (K=1280,768,256; GSK=1,2,3) PASSED!", flush=True)

KNAMES = {
    0: "PGR2(64,S0)", 1: "PGR3(64,S0)", 2: "PGR4(64,S0)", 3: "PGR4(32,S0)", 4: "PGR4(96,S0)",
    5: "PGR4(64,S1)", 6: "PGR2(128,S0)", 7: "V15(64,S0)", 8: "V15(64,S1)", 9: "V15(128,S0)", 10: "V15(128,S1)",
}

for label, n, k, gsks in [
    ("LMHead",     129280, 5120, [1]),
    ("WQ-B",        32768, 1280, [1]),
    ("WO-B",         5120, 8192, [1, 2, 3, 4]),
    ("SharedGateUp", 4608, 5120, [1, 2, 3, 4]),
    ("SharedDown",   5120, 2304, [1, 2, 3]),
    ("Q/KV-A",       1792, 5120, [1, 2, 3, 4]),
    ("IndexerWQB",   4096, 1280, [1, 2]),
]:
    wb = n * k
    nr = 1 if wb >= 64 * 1024 * 1024 else max(2, (32 * 1024 * 1024 + wb - 1) // wb)
    ws = [torch.randint(-8, 9, (n, k), device="cuda", dtype=torch.int8) for _ in range(nr)]
    sws = [torch.rand((n,), device="cuda", dtype=torch.float32) * 0.02 + 0.001 for _ in range(nr)]
    a = torch.randint(-8, 9, (30, k), device="cuda", dtype=torch.int8)
    sa = torch.rand((30,), device="cuda", dtype=torch.float32) * 0.02 + 0.001
    out = torch.empty((30, n), device="cuda", dtype=torch.bfloat16)

    cands = [0,1,2,4,5,6,7,8,9,10] if n >= 16384 else [0,1,2,3,4,5,7,8]
    res_k = []
    for kd in cands:
        for g in gsks:
            t = bench_graph(lambda s, kd=kd, g=g: [lib.run_p6(kd, 30, n, k, g, a.data_ptr(), w.data_ptr(), sa.data_ptr(), sw.data_ptr(), P.data_ptr(), out.data_ptr(), s.cuda_stream) for w, sw in zip(ws, sws)], nr, 3, 25)
            res_k.append((t, f"{KNAMES[kd]}g{g}"))
    res_k.sort()
    bt, bn = res_k[0]
    print(f"{label:12s}: Best={bt:6.2f}us({(wb/(bt*1e-6))/1e9:.0f}GB/s {bn}) | 2nd={res_k[1][1]}:{res_k[1][0]:.2f} | 3rd={res_k[2][1]}:{res_k[2][0]:.2f}", flush=True)
    del ws, sws
    torch.cuda.empty_cache()
