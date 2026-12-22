#!/usr/bin/env python3
"""Proto v11b: Fix FOLD16 for 2w_32, set MW=1 (0 spills), test 2-stage Split-K vs Sem vs BN=16/32 GSK=1,
and check Occ=3 (4w_64_256) & Occ=2 (4w_128_256) with 0 spills."""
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
    else if constexpr (REMAIN == 4) asm volatile("s_waitcnt vmcnt(4)\n\t" ::: "memory");
    else if constexpr (REMAIN == 6) asm volatile("s_waitcnt vmcnt(6)\n\t" ::: "memory");
    else if constexpr (REMAIN == 8) asm volatile("s_waitcnt vmcnt(8)\n\t" ::: "memory");
}

__device__ __forceinline__ int rd64_off_nobc(int r, int c_orig, int sub8) {
    return r * 128 + (c_orig ^ (r & 7)) * 16 + (sub8 ^ ((((r >> 3) ^ (r & 1)) & 1) * 8));
}
__device__ __forceinline__ int rd64_off_bc(int r, int c_orig, int sub8) {
    return r * 128 + (c_orig ^ (r & 7)) * 16 + sub8;
}

template <bool FOLD16>
__device__ __forceinline__ void store_u64_nobc(int8_t* base, int r, int c, int lds_lo, int lds_hi, int step, u32x4 val) {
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

template <int M_TILES, int N_TILES, int WARPS_N, int BK, bool W_SLC, bool W_NOBC, int WF_BATCH, int MIN_WG>
__global__ __launch_bounds__(WARPS_N * 64, MIN_WG)
void v19_gemm(
    const int8_t* __restrict__ A, const int8_t* __restrict__ W,
    const float* __restrict__ SA, const float* __restrict__ SW,
    int32_t* __restrict__ Partial, uint32_t* __restrict__ Sem,
    uint16_t* __restrict__ Out,
    int M, int N, int K, int GSK, int use_sem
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
    constexpr bool FOLD8  = (W_ROWS_PER_ITER % 8 == 0);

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

    const int col_swiz = (c_in_128 ^ (r_lane & 7)) * 16;
    const int a_lds0 = c_half * (BM * 128) + r_lane * 128 + col_swiz;
    const int sub_bit = (((r_lane >> 3) ^ (r_lane & 1)) & 1) * 8;
    const int w_lds_lo = c_half * (BN * 128) + r_lane * 128 + col_swiz + (W_NOBC ? sub_bit : 0);
    const int w_lds_hi = w_lds_lo ^ 8;
    const int row_lds_step = W_ROWS_PER_ITER * 128;

    auto store_a_read_af = [&](const u32x4 (&ar)[A_LOAD_ITERS], i32x2 (&af)[M_TILES][HALVES * 4]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) {
            if constexpr (FOLD8) {
                *reinterpret_cast<u32x4*>(&s.buf[a_lds0 + i * row_lds_step]) = ar[i];
            } else {
                int r = r_lane + i * W_ROWS_PER_ITER;
                if (r < BM) *reinterpret_cast<u32x4*>(&s.buf[c_half * (BM * 128) + r * 128 + (c_in_128 ^ (r & 7)) * 16]) = ar[i];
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
                    af[mt][h * 4 + ks] = *reinterpret_cast<const i32x2*>(&s.buf[h * (BM * 128) + rd64_off_bc(mr, c_orig, sub8)]);
                }
            }
        __syncthreads();
    };

    auto store_w_staggered = [&](const u32x4 (&wr)[W_LOAD_ITERS]) __attribute__((always_inline)) {
        auto stw = [&](int i) __attribute__((always_inline)) {
            if constexpr (!W_NOBC) {
                if constexpr (FOLD8) *reinterpret_cast<u32x4*>(&s.buf[w_lds_lo + i * row_lds_step]) = wr[i];
                else {
                    int r = r_lane + i * W_ROWS_PER_ITER;
                    *reinterpret_cast<u32x4*>(&s.buf[c_half * (BN * 128) + r * 128 + (c_in_128 ^ (r & 7)) * 16]) = wr[i];
                }
            } else {
                store_u64_nobc<FOLD16>(FOLD16 ? s.buf : &s.buf[c_half * (BN * 128)],
                                       r_lane + i * W_ROWS_PER_ITER, c_in_128,
                                       w_lds_lo, w_lds_hi, i * row_lds_step, wr[i]);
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

    auto compute_w = [&](const i32x2 (&af)[M_TILES][HALVES * 4]) __attribute__((always_inline)) {
        if constexpr (WF_BATCH == 2) {
            #pragma unroll
            for (int h = 0; h < HALVES; ++h)
                #pragma unroll
                for (int ks0 = 0; ks0 < 4; ks0 += 2) {
                    i32x2 wf[2][N_TILES];
                    #pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        int c_orig = ((ks0 + k) << 1) + (kgrp >> 1);
                        #pragma unroll
                        for (int nt = 0; nt < N_TILES; ++nt)
                            wf[k][nt] = *reinterpret_cast<const i32x2*>(&s.buf[w_off(h, w_rd_row + nt * 16, c_orig)]);
                    }
                    #pragma unroll
                    for (int k = 0; k < 2; ++k)
                        #pragma unroll
                        for (int mt = 0; mt < M_TILES; ++mt)
                            #pragma unroll
                            for (int nt = 0; nt < N_TILES; ++nt)
                                acc[mt][nt] = HCU_MMAC_I8(wf[k][nt], af[mt][h * 4 + ks0 + k], acc[mt][nt]);
                }
        } else {
            #pragma unroll
            for (int h = 0; h < HALVES; ++h)
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    i32x2 wf[N_TILES];
                    int c_orig = (ks << 1) + (kgrp >> 1);
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt)
                        wf[nt] = *reinterpret_cast<const i32x2*>(&s.buf[w_off(h, w_rd_row + nt * 16, c_orig)]);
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
                    *reinterpret_cast<u32x4*>(&s.buf[(r_lane + i * W_ROWS_PER_ITER) * 128 + (c_in_128 ^ ((r_lane + i * W_ROWS_PER_ITER) & 7)) * 16]) = a_ld[i];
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
                a_tail[mt][ks] = *reinterpret_cast<const i32x2*>(&s.buf[rd64_off_bc(mr, c_orig, sub8)]);
            }
        }
        __syncthreads();
        wait_vmcnt<0>();
        if (c_half == 0) {
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i)
                *reinterpret_cast<u32x4*>(&s.buf[(r_lane + i * W_ROWS_PER_ITER) * 128 + (c_in_128 ^ ((r_lane + i * W_ROWS_PER_ITER) & 7)) * 16]) = w_tail[i];
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c_orig = (ks << 1) + (kgrp >> 1);
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                int nr = w_rd_row + nt * 16;
                i32x2 wf = *reinterpret_cast<const i32x2*>(&s.buf[rd64_off_bc(nr, c_orig, sub8)]);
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
        if (use_sem) {
            __threadfence();
            __syncthreads();
            if (tid == 0) s.done = (atomicAdd(&Sem[blockIdx.x], 1u) == static_cast<unsigned int>(GSK - 1)) ? 1 : 0;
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
}

template <int GSK>
__global__ __launch_bounds__(256)
void v19_reduce(
    const int32_t* __restrict__ Partial, const float* __restrict__ SA, const float* __restrict__ SW,
    uint16_t* __restrict__ Out, int M, int N
) {
    // Vectorized 4-col (16B) coalesced reduction when N % 4 == 0!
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
#define DEF_V19(TAG, MT, NT, WN, BK, SLC, NBC, WB, MW) \
void launch_##TAG(hipStream_t st, const int8_t* A, const int8_t* W, const float* SA, const float* SW, \
                  int32_t* Partial, uint32_t* Sem, uint16_t* Out, int M, int N, int K, int GSK, int use_sem) { \
    constexpr int BN = (WN) * (NT) * 16; \
    dim3 g((N + BN - 1) / BN, GSK, 1); \
    v19_gemm<MT, NT, WN, BK, SLC, NBC, WB, MW><<<g, (WN)*64, 0, st>>>(A, W, SA, SW, Partial, Sem, Out, M, N, K, GSK, use_sem); \
    if (GSK > 1 && !use_sem) { \
        int blocks = ((M * N + 3) / 4 + 255) / 256; \
        if (GSK == 2) v19_reduce<2><<<blocks, 256, 0, st>>>(Partial, SA, SW, Out, M, N); \
        else if (GSK == 3) v19_reduce<3><<<blocks, 256, 0, st>>>(Partial, SA, SW, Out, M, N); \
        else if (GSK == 4) v19_reduce<4><<<blocks, 256, 0, st>>>(Partial, SA, SW, Out, M, N); \
        else if (GSK == 5) v19_reduce<5><<<blocks, 256, 0, st>>>(Partial, SA, SW, Out, M, N); \
    } \
}

DEF_V19(64_b2_nobc,  2, 1, 4, 256, false, true,  2, 1)
DEF_V19(64_b1_nobc,  2, 1, 4, 256, false, true,  1, 1)
DEF_V19(64_b1_bc,    2, 1, 4, 256, false, false, 1, 1)
DEF_V19(128_b1_bc,   2, 2, 4, 256, false, false, 1, 1)
DEF_V19(128_b1_nobc, 2, 2, 4, 256, false, true,  1, 1)
DEF_V19(32_2w_nobc,  2, 1, 2, 256, false, true,  2, 1)
DEF_V19(32_2w_bc,    2, 1, 2, 256, false, false, 2, 1)
DEF_V19(16_1w_nobc,  2, 1, 1, 256, false, true,  2, 1)
DEF_V19(16_1w_k128,  2, 1, 1, 128, false, true,  2, 1)
}
'''

SYMS = ["64_b2_nobc", "64_b1_nobc", "64_b1_bc", "128_b1_bc", "128_b1_nobc", "32_2w_nobc", "32_2w_bc", "16_1w_nobc", "16_1w_k128"]

def build():
    out = Path("/tmp/proto11b.so")
    src = Path("/tmp/proto11b.hip")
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
        if "v19_gemm" in fn:
            print(f"{fn:52s} -> {d}")
    lib = ctypes.CDLL(str(out))
    for sym in SYMS:
        fn = getattr(lib, "launch_" + sym)
        fn.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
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
    sem = torch.zeros((8192,), device="cuda", dtype=torch.uint32)

    print("\n=== V19 Parity Check (M=30) ===")
    for (pn, pk) in [(1792, 5120), (4608, 5120)]:
        pa = torch.randint(-64, 65, (M, pk), device="cuda", dtype=torch.int8)
        pw = torch.randint(-64, 65, (pn, pk), device="cuda", dtype=torch.int8)
        psa = torch.rand((M,), device="cuda", dtype=torch.float32) * 0.05 + 0.01
        psw = torch.rand((pn,), device="cuda", dtype=torch.float32) * 0.05 + 0.01
        pref = ((pa.float() @ pw.t().float()) * psa[:, None] * psw[None, :]).to(torch.bfloat16)
        pout = torch.empty((M, pn), device="cuda", dtype=torch.bfloat16)
        stp = torch.cuda.current_stream().cuda_stream
        for sym in SYMS:
            for g, us in [(1, 0), (3, 0), (3, 1)]:
                pout.zero_()
                getattr(lib, "launch_" + sym)(stp, pa.data_ptr(), pw.data_ptr(), psa.data_ptr(), psw.data_ptr(),
                                              partial.data_ptr(), sem.data_ptr(), pout.data_ptr(), M, pn, pk, g, us)
                torch.cuda.synchronize()
                assert (pout.float() - pref.float()).abs().max().item() <= 0.125, f"FAIL {sym} g={g} us={us}"
        del pa, pw, psa, psw, pref, pout
    torch.cuda.empty_cache()
    print("Parity PASSED across all V19 variants!", flush=True)

    print("\n=== Cold-L2 HIP Graph Benchmark (M=30) ===")
    for label, n, k, gsks in [
        ("Q/KV-A",       1792,   5120, [1, 2, 3, 4]),
        ("WQ-B",        32768,   1280, [1]),
        ("WO-B",         5120,   8192, [1, 2, 3, 4]),
        ("SharedGateUp", 4608,   5120, [1, 2, 3, 4]),
        ("SharedDown",   5120,   2304, [1, 2, 3]),
        ("IndexerWQB",   4096,   1280, [1, 2]),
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
        ap, sap, pp, sp, op = a.data_ptr(), sa.data_ptr(), partial.data_ptr(), sem.data_ptr(), out.data_ptr()
        res = []
        for sym in SYMS:
            for g in gsks:
                if g > 1 and ("128_" in sym or "16_" in sym): continue
                for use_sem in ([0] if g == 1 else [0, 1]):
                    fn = getattr(lib, "launch_" + sym)
                    t = bench_graph(lambda f=fn, gg=g, us=use_sem: [f(torch.cuda.current_stream().cuda_stream, ap, wp, sap, swp, pp, sp, op, M, n, k, gg, us) for wp, swp in zip(wps, swps)], nr, 5, 30)
                    bw = (wb / (t * 1e-6)) / 1e9
                    res.append((t, bw, f"{sym}_g{g}_{'sem' if use_sem else '2st'}"))
        res.sort()
        print(f"{label:12s} ({n:6d},{k:4d}): " + " | ".join(f"{vn}:{t:.2f}us({bw:.0f})" for t, bw, vn in res[:5]), flush=True)
        del ws, sws, a, sa, out; torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
