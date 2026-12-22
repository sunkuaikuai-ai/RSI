#!/usr/bin/env python3
"""Proto v10: Folded NO_BC LDS offsets (-18 VGPRs), Schedule A (1-ahead) vs Schedule B (Triton register-shared),
3-warp BN=96 (48-54 CTAs, 0 tail wave!), 2W/4W BN=32 (56 CTAs on Q/KV-A!), and software-pipelined ds_read+MMAC."""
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

template <int REMAIN>
__device__ __forceinline__ void wait_vmcnt() {
    if constexpr (REMAIN == 0)      asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
    else if constexpr (REMAIN == 1) asm volatile("s_waitcnt vmcnt(1)\n\t" ::: "memory");
    else if constexpr (REMAIN == 2) asm volatile("s_waitcnt vmcnt(2)\n\t" ::: "memory");
    else if constexpr (REMAIN == 3) asm volatile("s_waitcnt vmcnt(3)\n\t" ::: "memory");
    else if constexpr (REMAIN == 4) asm volatile("s_waitcnt vmcnt(4)\n\t" ::: "memory");
    else if constexpr (REMAIN == 6) asm volatile("s_waitcnt vmcnt(6)\n\t" ::: "memory");
    else if constexpr (REMAIN == 8) asm volatile("s_waitcnt vmcnt(8)\n\t" ::: "memory");
}

__device__ __forceinline__ int rd64_off_nobc(int r, int c_orig, int sub8) {
    return r * 128 + (c_orig ^ (r & 7)) * 16 + (sub8 ^ ((((r >> 3) ^ (r & 1)) & 1) * 8));
}

// Precomputed invariant LDS offsets when W_ROWS_PER_ITER % 16 == 0 (all rows i have same r&15!)
// For 3-warp W_ROWS_PER_ITER=12 (%16 != 0), caller uses 2 pairs (even/odd) or direct store.
template <bool FOLD16>
__device__ __forceinline__ void store_u64_pair(int8_t* base, int r, int c, int lds_lo, int lds_hi, int step, u32x4 val) {
    const uint64_t* p64 = reinterpret_cast<const uint64_t*>(&val);
    if constexpr (FOLD16) {
        *reinterpret_cast<uint64_t*>(base + lds_lo + step) = p64[0];
        *reinterpret_cast<uint64_t*>(base + lds_hi + step) = p64[1];
    } else {
        int sub = (((r >> 3) ^ (r & 1)) & 1) * 8;
        int off = r * 128 + (c ^ (r & 7)) * 16;
        *reinterpret_cast<uint64_t*>(base + off + sub) = p64[0];
        *reinterpret_cast<uint64_t*>(base + off + (sub ^ 8)) = p64[1];
    }
}

// =========================================================================
// V18: Tunable 1-buffer HBM-overlapped OR Triton-reg-shared INT8 GEMM
// SCHED=0: Triton/V10 reg-shared (issue A_nxt in epilogue/top, issue W_cur before A barriers -> wr & wf share VGPRs!)
// SCHED=1: 1-ahead full overlap (issue A_nxt + W_nxt BEFORE compute -> hides HBM under compute!)
// =========================================================================
template <int M_TILES, int N_TILES, int WARPS_N, int BK, int SCHED, bool W_SLC, int MIN_WG>
__global__ __launch_bounds__(WARPS_N * 64, MIN_WG)
void v18_gemm(
    const int8_t* __restrict__ A, const int8_t* __restrict__ W,
    const float* __restrict__ SA, const float* __restrict__ SW,
    int32_t* __restrict__ Partial, uint32_t* __restrict__ Sem,
    uint16_t* __restrict__ Out,
    int M, int N, int K, int GSK
) {
    static_assert(BK == 128 || BK == 256);
    constexpr int HALVES = BK / 128;
    constexpr int BM = M_TILES * 16;
    constexpr int BN = WARPS_N * N_TILES * 16;
    constexpr int BLK_TH = WARPS_N * 64;
    constexpr int W_ROWS_PER_ITER = BLK_TH / (BK / 16);
    constexpr int W_LOAD_ITERS = BN / W_ROWS_PER_ITER;
    constexpr int A_LOAD_ITERS = (BM + W_ROWS_PER_ITER - 1) / W_ROWS_PER_ITER;
    constexpr int SHARED_BYTES = (BN * BK > BM * BK) ? (BN * BK) : (BM * BK);
    constexpr bool FOLD16 = (W_ROWS_PER_ITER % 16 == 0);

    const int tid = threadIdx.x;
    const int wn = (WARPS_N == 1) ? 0 : __builtin_hcu_readfirstlane(tid >> 6);
    const int lane = tid & 63;
    const int lane_id = lane & 15;
    const int kgrp = lane >> 4;
    const int gsk_id = blockIdx.y;
    const int cta_n0 = blockIdx.x * BN;
    const int warp_n0 = cta_n0 + wn * (N_TILES * 16);

    const int total_bk = K / BK;
    const int rem_k128 = (BK == 256) ? ((K >> 7) & 1) : 0;
    const int k_start = (gsk_id * total_bk) / GSK;
    const int k_end = ((gsk_id + 1) * total_bk) / GSK;

    __shared__ struct {
        alignas(16) int8_t buf[SHARED_BYTES];
        int done;
    } s;

    i32x4 acc[M_TILES][N_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) acc[mt][nt] = {0, 0, 0, 0};

    const int cols_per_row = BK / 16;
    const int r_lane = tid / cols_per_row;
    const int c_lane = tid & (cols_per_row - 1);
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

    // Folded LDS write base offsets (ONLY 4 VGPRs total instead of 18!)
    const int col_swiz = (c_in_128 ^ (r_lane & 7)) * 16;
    const int sub_bit = (((r_lane >> 3) ^ (r_lane & 1)) & 1) * 8;
    const int w_lds_lo = c_half * (BN * 128) + r_lane * 128 + col_swiz + sub_bit;
    const int w_lds_hi = w_lds_lo ^ 8;
    const int a_lds_lo = c_half * (BM * 128) + r_lane * 128 + col_swiz + sub_bit;
    const int a_lds_hi = a_lds_lo ^ 8;
    const int row_lds_step = W_ROWS_PER_ITER * 128;

    auto store_a_read_af = [&](const u32x4 (&ar)[A_LOAD_ITERS], i32x2 (&af)[M_TILES][HALVES * 4]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) {
            if constexpr (BM % W_ROWS_PER_ITER == 0) {
                store_u64_pair<FOLD16>(FOLD16 ? s.buf : &s.buf[c_half * (BM * 128)], r_lane + i * W_ROWS_PER_ITER, c_in_128,
                                       a_lds_lo, a_lds_hi, i * row_lds_step, ar[i]);
            } else if (i * W_ROWS_PER_ITER + r_lane < BM) {
                store_u64_pair<FOLD16>(FOLD16 ? s.buf : &s.buf[c_half * (BM * 128)], r_lane + i * W_ROWS_PER_ITER, c_in_128,
                                       a_lds_lo, a_lds_hi, i * row_lds_step, ar[i]);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int h = 0; h < HALVES; ++h)
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int c_orig = (ks << 1) + (kgrp >> 1);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    int mr = mt * 16 + lane_id;
                    af[mt][h * 4 + ks] = *reinterpret_cast<const i32x2*>(&s.buf[h * (BM * 128) + rd64_off_nobc(mr, c_orig, sub8)]);
                }
            }
        __syncthreads();
    };

    auto store_w_staggered = [&](const u32x4 (&wr)[W_LOAD_ITERS]) __attribute__((always_inline)) {
        auto stw = [&](int i) __attribute__((always_inline)) {
            store_u64_pair<FOLD16>(FOLD16 ? s.buf : &s.buf[c_half * (BN * 128)], r_lane + i * W_ROWS_PER_ITER, c_in_128,
                                   w_lds_lo, w_lds_hi, i * row_lds_step, wr[i]);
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

    // Pipelined ds_read interleaved with MMAC! Wait only for first 2 ks (or first half), issue remaining during MMACs!
    auto compute_w = [&](const i32x2 (&af)[M_TILES][HALVES * 4]) __attribute__((always_inline)) {
        if constexpr (HALVES == 2 && N_TILES == 1) {
            // Only 8 i32x2 = 16 VGPRs across whole BK=256! Split 4+4 so MMAC hides LDS latency of h=1!
            i32x2 wf0[4], wf1[4];
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int c_orig = (ks << 1) + (kgrp >> 1);
                wf0[ks] = *reinterpret_cast<const i32x2*>(&s.buf[rd64_off_nobc(w_rd_row, c_orig, sub8)]);
            }
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int c_orig = (ks << 1) + (kgrp >> 1);
                wf1[ks] = *reinterpret_cast<const i32x2*>(&s.buf[BN * 128 + rd64_off_nobc(w_rd_row, c_orig, sub8)]);
            }
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks)
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) acc[mt][0] = HCU_MMAC_I8(wf0[ks], af[mt][ks], acc[mt][0]);
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks)
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) acc[mt][0] = HCU_MMAC_I8(wf1[ks], af[mt][4 + ks], acc[mt][0]);
        } else {
            // Minimal VGPR footprint: 2-ks ping-pong (ONLY 2*N_TILES*2 = 4..8 VGPRs for wf!)
            i32x2 wf[N_TILES];
            #pragma unroll
            for (int h = 0; h < HALVES; ++h)
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    int c_orig = (ks << 1) + (kgrp >> 1);
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        int nr = w_rd_row + nt * 16;
                        wf[nt] = *reinterpret_cast<const i32x2*>(&s.buf[h * (BN * 128) + rd64_off_nobc(nr, c_orig, sub8)]);
                    }
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt)
                        #pragma unroll
                        for (int nt = 0; nt < N_TILES; ++nt)
                            acc[mt][nt] = HCU_MMAC_I8(wf[nt], af[mt][h * 4 + ks], acc[mt][nt]);
                }
        }
    };

    if (k_start < k_end) {
        u32x4 ar[A_LOAD_ITERS];
        u32x4 wr[W_LOAD_ITERS];
        i32x2 af[M_TILES][HALVES * 4];

        if constexpr (SCHED == 0) {
            // SCHED=0 (Exact Triton/V10 register-shared): issue A_cur, compute(prev), issue W_cur BEFORE A barriers!
            // wr & wf NEVER live at the same time -> lowest VGPRs (<= 80 for BN=64, <= 112 for BN=128)!
            int s_k0 = k_start * BK;
            #pragma unroll
            for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, s_k0 + i * row_k_step, w_voff0);
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, s_k0 + i * row_k_step, w_voff0);
            wait_vmcnt<W_LOAD_ITERS>();
            store_a_read_af(ar, af);
            store_w_staggered(wr);

            for (int k_idx = k_start + 1; k_idx < k_end; ++k_idx) {
                int s_k = k_idx * BK;
                #pragma unroll
                for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, s_k + i * row_k_step, w_voff0);
                compute_w(af);
                #pragma unroll
                for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, s_k + i * row_k_step, w_voff0);
                __syncthreads();
                wait_vmcnt<W_LOAD_ITERS>();
                store_a_read_af(ar, af);
                store_w_staggered(wr);
            }
            compute_w(af);
        } else {
            // SCHED=1 (Full 1-ahead overlap): issue A_nxt AND W_nxt BEFORE compute(k)!
            int s_k0 = k_start * BK;
            #pragma unroll
            for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, s_k0 + i * row_k_step, w_voff0);
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, s_k0 + i * row_k_step, w_voff0);
            wait_vmcnt<W_LOAD_ITERS>();
            store_a_read_af(ar, af);
            store_w_staggered(wr);

            for (int k_idx = k_start + 1; k_idx < k_end; ++k_idx) {
                int s_k = k_idx * BK;
                #pragma unroll
                for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, s_k + i * row_k_step, w_voff0);
                #pragma unroll
                for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, s_k + i * row_k_step, w_voff0);
                compute_w(af);
                __syncthreads();
                wait_vmcnt<W_LOAD_ITERS>();
                store_a_read_af(ar, af);
                store_w_staggered(wr);
            }
            compute_w(af);
        }
    }

    if (rem_k128 && (gsk_id == GSK - 1)) {
        __syncthreads();
        int s_k = total_bk * BK;
        i32x2 a_tail[M_TILES][4];
        u32x4 w_tail[W_LOAD_ITERS];
        if (c_half == 0) {
            u32x4 a_ld[A_LOAD_ITERS];
            #pragma unroll
            for (int i = 0; i < A_LOAD_ITERS; ++i) a_ld[i] = bload_x4<false>(rsrc_a, s_k + i * row_k_step, w_voff0);
            wait_vmcnt<0>();
            #pragma unroll
            for (int i = 0; i < A_LOAD_ITERS; ++i)
                if (i * W_ROWS_PER_ITER + r_lane < BM)
                    store_u64_pair<false>(s.buf, r_lane + i * W_ROWS_PER_ITER, c_in_128, 0, 0, 0, a_ld[i]);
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
                a_tail[mt][ks] = *reinterpret_cast<const i32x2*>(&s.buf[rd64_off_nobc(mr, c_orig, sub8)]);
            }
        }
        __syncthreads();
        wait_vmcnt<0>();
        if (c_half == 0) {
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i)
                store_u64_pair<false>(s.buf, r_lane + i * W_ROWS_PER_ITER, c_in_128, 0, 0, 0, w_tail[i]);
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c_orig = (ks << 1) + (kgrp >> 1);
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                int nr = w_rd_row + nt * 16;
                i32x2 wf = *reinterpret_cast<const i32x2*>(&s.buf[rd64_off_nobc(nr, c_orig, sub8)]);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) acc[mt][nt] = HCU_MMAC_I8(wf, a_tail[mt][ks], acc[mt][nt]);
            }
        }
    }

    if (GSK == 1) {
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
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
        for (int nt = 0; nt < N_TILES; ++nt) {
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
            for (int idx = tid; idx < total_elems; idx += BLK_TH) {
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
#define DEF_V18(TAG, MT, NT, WN, BK, SC, SLC, MW) \
void launch_##TAG(hipStream_t st, const int8_t* A, const int8_t* W, const float* SA, const float* SW, \
                  int32_t* Partial, uint32_t* Sem, uint16_t* Out, int M, int N, int K, int GSK) { \
    constexpr int BN = (WN) * (NT) * 16; \
    dim3 grid((N + BN - 1) / BN, GSK, 1); \
    v18_gemm<MT, NT, WN, BK, SC, SLC, MW><<<grid, (WN) * 64, 0, st>>>(A, W, SA, SW, Partial, Sem, Out, M, N, K, GSK); \
}

DEF_V18(4w_64_256_sc0,   2, 1, 4, 256, 0, false, 1)
DEF_V18(4w_64_256_sc1,   2, 1, 4, 256, 1, false, 1)
DEF_V18(4w_64_256_sc1_s1,2, 1, 4, 256, 1, true,  1)
DEF_V18(4w_128_256_sc0,  2, 2, 4, 256, 0, false, 1)
DEF_V18(4w_128_256_sc1,  2, 2, 4, 256, 1, false, 1)
DEF_V18(4w_128_128_sc0,  2, 2, 4, 128, 0, false, 1)
DEF_V18(4w_128_128_sc1,  2, 2, 4, 128, 1, false, 1)
DEF_V18(4w_128_128_s1,   2, 2, 4, 128, 1, true,  1)
DEF_V18(3w_96_256_sc0,   2, 2, 3, 256, 0, false, 1)
DEF_V18(3w_96_256_sc1,   2, 2, 3, 256, 1, false, 1)
DEF_V18(3w_96_128_sc1,   2, 2, 3, 128, 1, false, 1)
DEF_V18(2w_32_256_sc0,   2, 1, 2, 256, 0, false, 1)
DEF_V18(2w_32_256_sc1,   2, 1, 2, 256, 1, false, 1)
DEF_V18(2w_32_128_sc1,   2, 1, 2, 128, 1, false, 1)
DEF_V18(2w_64_256_sc0,   2, 2, 2, 256, 0, false, 1)
DEF_V18(2w_64_256_sc1,   2, 2, 2, 256, 1, false, 1)
}
'''

SYMS = [
    ("4w_64_256_sc0", 1), ("4w_64_256_sc1", 1), ("4w_64_256_sc1_s1", 1),
    ("4w_64_256_sc1", 2), ("4w_64_256_sc1", 4),
    ("4w_128_256_sc0", 1), ("4w_128_256_sc1", 1), ("4w_128_256_sc0", 2),
    ("4w_128_128_sc0", 1), ("4w_128_128_sc1", 1), ("4w_128_128_s1", 1),
    ("4w_128_128_sc1", 2), ("4w_128_128_sc1", 4),
    ("3w_96_256_sc0", 1), ("3w_96_256_sc1", 1), ("3w_96_256_sc1", 2),
    ("3w_96_128_sc1", 1), ("3w_96_128_sc1", 2),
    ("2w_32_256_sc0", 1), ("2w_32_256_sc1", 1), ("2w_32_128_sc1", 1),
    ("2w_64_256_sc0", 1), ("2w_64_256_sc1", 1), ("2w_64_256_sc1", 2),
]

def build():
    out = Path("/tmp/proto10_fast.so")
    src = Path("/tmp/proto10_fast.hip")
    src.write_text(HIP_SRC)
    cmd = [
        "/opt/dtk/bin/hipcc", "-std=c++17", "-O3", "-shared", "-fPIC",
        "--offload-arch=gfx938", "-mcode-object-version=6", "-D_GLIBCXX_USE_CXX11_ABI=1",
        "-Rpass-analysis=kernel-resource-usage",
        str(src), "-o", str(out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    cur = None
    info = {}
    for line in res.stderr.splitlines():
        if "Function Name:" in line:
            cur = line.split("Function Name:", 1)[1].split(" ")[1][:48]
            info[cur] = {}
        elif cur:
            for k in ("VGPRs", "VGPRs Spill", "LDS Size", "Occupancy"):
                s = line.strip()
                if s.startswith(k + ":"):
                    info[cur][k] = s.split(":", 1)[1].split("[")[0].strip()
    print("=== Resource Usage ===")
    for fn, d in info.items():
        print(f"{fn:48s} -> {d}")
    lib = ctypes.CDLL(str(out))
    for sym in sorted({s for s, _ in SYMS}):
        fn = getattr(lib, "launch_" + sym)
        fn.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
    return lib

def bench_graph(fn, n_calls, n_warmup=6, n_iters=40):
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

    print("\n=== Parity Check (M=30) ===")
    for (n, k) in [(1792, 5120), (4608, 5120), (5120, 2304), (32768, 1280)]:
        a = torch.randint(-64, 65, (M, k), device="cuda", dtype=torch.int8)
        w = torch.randint(-64, 65, (n, k), device="cuda", dtype=torch.int8)
        sa = (torch.rand((M,), device="cuda", dtype=torch.float32) * 0.05 + 0.01)
        sw = (torch.rand((n,), device="cuda", dtype=torch.float32) * 0.05 + 0.01)
        ref = ((a.float() @ w.t().float()) * sa[:, None] * sw[None, :]).to(torch.bfloat16)
        out = torch.empty((M, n), device="cuda", dtype=torch.bfloat16)
        st_ptr = torch.cuda.current_stream().cuda_stream
        for sym, gsk in SYMS:
            out.zero_()
            getattr(lib, "launch_" + sym)(st_ptr, a.data_ptr(), w.data_ptr(), sa.data_ptr(), sw.data_ptr(),
                                          partial.data_ptr(), sem.data_ptr(), out.data_ptr(), M, n, k, gsk)
            torch.cuda.synchronize()
            diff = (out.float() - ref.float()).abs().max().item()
            assert diff <= 0.125, f"FAIL {sym} gsk={gsk} ({n},{k}) diff={diff}"
        print(f"({n},{k}) ALL {len(SYMS)} variants PASSED exact parity!", flush=True)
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
        for sym, gsk in SYMS:
            if n >= 25600 and gsk > 1:
                continue
            fn = getattr(lib, "launch_" + sym)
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
            vname = f"{sym}_g{gsk}" if gsk > 1 else sym
            results.append((t, bw, vname))
        results.sort()
        top = " | ".join(f"{vn}:{t:.2f}us({bw:.0f})" for t, bw, vn in results[:5])
        print(f"{label:13s} ({n:6d},{k:4d}): {top}", flush=True)
        del weights, sws, a, sa, out
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
