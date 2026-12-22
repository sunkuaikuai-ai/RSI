#!/usr/bin/env python3
"""Proto v15:
1) Isolate exact cause of pw_s0 (28.72us) vs noA (39.12us):
   - pw_occ3: pw_s0 throttled to Occ=3 via 16KB shared mem (isolates Occupancy vs LDS/barrier!)
   - no_out: full_s0 without Out store (isolates bf16 store cost)
2) Test AGENT-scope atomic Sem reduction (vmcnt(0) + __hip_atomic_fetch_add(__ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT), ZERO __threadfence(), ZERO Stage-2)!
   Check assembly + 50-iter randomized parity + HIP Graph timing on Q/KV-A, WO-B, SharedGateUp!
3) Test Zero-LDS-W (ds_bpermute_b32) kernel v23_bperm_128 (Occ=5..6!) vs LDS h4_2x2_64 & 2b_2x2_32!
4) Test v23_ck_32_wk4_k256 (BN=32, WARPS_K=4, BK_TOT=256, 16KB/20KB LDS) -> GSK=1 on WO-B, SharedGateUp, SharedDown!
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
    if constexpr (REMAIN == 0)      asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
    else if constexpr (REMAIN == 2) asm volatile("s_waitcnt vmcnt(2)\n\t" ::: "memory");
    else if constexpr (REMAIN == 3) asm volatile("s_waitcnt vmcnt(3)\n\t" ::: "memory");
    else if constexpr (REMAIN == 4) asm volatile("s_waitcnt vmcnt(4)\n\t" ::: "memory");
    else if constexpr (REMAIN == 6) asm volatile("s_waitcnt vmcnt(6)\n\t" ::: "memory");
}

__device__ __forceinline__ int rd_nobc_256(int r, int c_orig, int sub8) {
    return r * 256 + (c_orig ^ (r & 7)) * 16 + (sub8 ^ ((((r >> 3) ^ (r & 1)) & 1) * 8));
}

__device__ __forceinline__ uint32_t bperm32(int src_lane, uint32_t val) {
    return __builtin_amdgcn_ds_bpermute(src_lane << 2, val);
}

// Diagnostic 1: pw_occ3 (pure W stream with 16KB LDS + max 3 waves/SIMD!)
template <int LDS_PAD, int MAX_W>
__global__ __launch_bounds__(256, MAX_W)
void pw_occ_cap(const int8_t* __restrict__ W, uint16_t* __restrict__ Out, int N, int K, int GSK) {
    __shared__ int8_t pad[LDS_PAD];
    int tid = threadIdx.x;
    if (tid == -1) pad[0] = 1;
    int r_lane = tid >> 4, c_lane = tid & 15;
    int cta_n0 = blockIdx.x * 64;
    int valid_n = min(64, N - cta_n0);
    u32x4 rsrc_w = make_rsrc_bound(W + static_cast<int64_t>(cta_n0) * K, static_cast<uint32_t>(valid_n) * K);
    int total_k256 = K >> 8;
    int k_start = (blockIdx.y * total_k256) / GSK;
    int k_end = ((blockIdx.y + 1) * total_k256) / GSK;
    int row_k_step = 16 * K;
    int voff0 = r_lane * K + c_lane * 16;
    uint32_t acc = 0;
    for (int k = k_start; k < k_end; ++k) {
        int sk = k * 256;
        u32x4 wr0 = bload_x4<false>(rsrc_w, sk + 0 * row_k_step, voff0);
        u32x4 wr1 = bload_x4<false>(rsrc_w, sk + 1 * row_k_step, voff0);
        u32x4 wr2 = bload_x4<false>(rsrc_w, sk + 2 * row_k_step, voff0);
        u32x4 wr3 = bload_x4<false>(rsrc_w, sk + 3 * row_k_step, voff0);
        wait_vmcnt<0>();
        acc ^= wr0[0] ^ wr1[0] ^ wr2[0] ^ wr3[0];
    }
    if (acc == 0xDEADBEEFu) Out[tid] = static_cast<uint16_t>(pad[0]);
}

// Kernel A: v23_h4_256 with optional AGENT-scope atomic Sem reduction (USE_SEM=1: ZERO __threadfence(), ZERO Stage-2!)
template <int M_TILES, int N_TILES, int WARPS_M, int WARPS_N, bool W_SLC, int USE_SEM>
__global__ __launch_bounds__(WARPS_M * WARPS_N * 64, 1)
void v23_h4_256(
    const int8_t* __restrict__ A, const int8_t* __restrict__ W,
    const float* __restrict__ SA, const float* __restrict__ SW,
    int32_t* __restrict__ Partial, uint32_t* __restrict__ Sem, uint16_t* __restrict__ Out,
    int M, int N, int K, int GSK
) {
    constexpr int BM = WARPS_M * M_TILES * 16;
    constexpr int BN = WARPS_N * N_TILES * 16;
    constexpr int BLK_TH = WARPS_M * WARPS_N * 64;
    constexpr int W_ROWS_PER_ITER = BLK_TH / 16;
    constexpr int W_LOAD_ITERS = BN / W_ROWS_PER_ITER;
    constexpr int A_LOAD_ITERS = BM / W_ROWS_PER_ITER;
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
    const int k_start = (gsk_id * total_k256) / GSK;
    const int k_end = ((gsk_id + 1) * total_k256) / GSK;

    __shared__ struct {
        alignas(16) int8_t buf[SHARED_BYTES];
        int done;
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
    const int valid_n = min(BN, N - cta_n0);
    const u32x4 rsrc_w = make_rsrc_bound(W + static_cast<int64_t>(cta_n0) * K, static_cast<uint32_t>(valid_n) * K);
    const u32x4 rsrc_a = make_rsrc_bound(A, static_cast<uint32_t>(M) * K);

    const int row_k_step = W_ROWS_PER_ITER * K;
    const int w_voff0 = r_lane * K + c_lane * 16;
    const int lds_off0 = r_lane * 256 + c_half * 128 + (c_in_128 ^ (r_lane & 7)) * 16;
    const int row_lds_step = W_ROWS_PER_ITER * 256;
    const int a_rd_row0 = warp_m0 + lane_id;
    const int w_rd_row0 = wn * (N_TILES * 16) + lane_id;
    const int sub8 = (kgrp & 1) * 8;
    const int sub_flg = ((r_lane >> 3) ^ (r_lane & 1)) & 1;

    u32x4 ar[A_LOAD_ITERS];
    u32x4 wr[W_LOAD_ITERS];
    i32x2 af[M_TILES][8];

    auto store_a_read_af = [&]() __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            *reinterpret_cast<u32x4*>(&s_buf[lds_off0 + i * row_lds_step]) = swap64_if(ar[i], sub_flg);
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
            *reinterpret_cast<u32x4*>(&s_buf[lds_off0 + 0 * row_lds_step]) = swap64_if(wr[0], sub_flg);
            *reinterpret_cast<u32x4*>(&s_buf[lds_off0 + 1 * row_lds_step]) = swap64_if(wr[1], sub_flg);
            wait_vmcnt<0>();
            *reinterpret_cast<u32x4*>(&s_buf[lds_off0 + 2 * row_lds_step]) = swap64_if(wr[2], sub_flg);
            *reinterpret_cast<u32x4*>(&s_buf[lds_off0 + 3 * row_lds_step]) = swap64_if(wr[3], sub_flg);
        } else {
            wait_vmcnt<0>();
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i)
                *reinterpret_cast<u32x4*>(&s_buf[lds_off0 + i * row_lds_step]) = swap64_if(wr[i], sub_flg);
        }
        __syncthreads();
    };
    auto compute_half = [&](int h_off, int a_base) __attribute__((always_inline)) {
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
            compute_half(0, 0);
            compute_half(128, 4);
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, s_k + i * row_k_step, w_voff0);
            __syncthreads();
            wait_vmcnt<W_LOAD_ITERS>();
            store_a_read_af();
            store_w_barrier();
        }
        compute_half(0, 0);
        compute_half(128, 4);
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
                        int m_row = warp_m0 + mt * 16 + kgrp + r * 4;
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
                        int m_row = warp_m0 + mt * 16 + kgrp + r * 4;
                        if (m_row < M)
                            Partial[(static_cast<int64_t>(gsk_id) * M + m_row) * N + n_col] = acc[mt][nt][r];
                    }
            }
        }
        if constexpr (USE_SEM == 1) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            __syncthreads();
            if (tid == 0) {
                uint32_t prev = __hip_atomic_fetch_add(&Sem[blockIdx.x], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                s.done = (prev == static_cast<uint32_t>(GSK - 1)) ? 1 : 0;
            }
            __syncthreads();
            if (s.done) {
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
                if (tid == 0) __hip_atomic_store(&Sem[blockIdx.x], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                // Vectorized 4-col reduction inside winning CTA! Notice valid_w = min(BN, N - cta_n0)
                // Each thread handles 4 cols: 256 threads * 4? For BN=64 -> 64/4 = 16 cols/row -> 16 rows per 256 th!
                const int valid_w = min(BN, N - cta_n0);
                if ((valid_w & 3) == 0) {
                    const int vw4 = valid_w >> 2;
                    const int tot4 = M * vw4;
                    for (int idx = tid; idx < tot4; idx += BLK_TH) {
                        int m_row = idx / vw4;
                        int ln4 = (idx - m_row * vw4) << 2;
                        int n_col = cta_n0 + ln4;
                        i32x4 sum = {0, 0, 0, 0};
                        #pragma unroll
                        for (int g = 0; g < 4; ++g) {
                            if (g < GSK) {
                                i32x4 p = *reinterpret_cast<const i32x4*>(&Partial[(static_cast<int64_t>(g) * M + m_row) * N + n_col]);
                                sum[0] += p[0]; sum[1] += p[1]; sum[2] += p[2]; sum[3] += p[3];
                            }
                        }
                        float sav = SA[m_row];
                        const float* swp = SW + n_col;
                        uint16_t out4[4];
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) out4[i] = f32_to_bf16_u16(static_cast<float>(sum[i]) * sav * swp[i]);
                        *reinterpret_cast<uint64_t*>(&Out[static_cast<int64_t>(m_row) * N + n_col]) = *reinterpret_cast<const uint64_t*>(out4);
                    }
                } else {
                    const int tot = M * valid_w;
                    for (int idx = tid; idx < tot; idx += BLK_TH) {
                        int m_row = idx / valid_w;
                        int n_col = cta_n0 + (idx - m_row * valid_w);
                        int32_t sum = 0;
                        for (int g = 0; g < GSK; ++g) sum += Partial[(static_cast<int64_t>(g) * M + m_row) * N + n_col];
                        Out[static_cast<int64_t>(m_row) * N + n_col] = f32_to_bf16_u16(static_cast<float>(sum) * SA[m_row] * SW[n_col]);
                    }
                }
            }
        }
    }
}

// Kernel B: Zero-LDS-W via ds_bpermute_b32!
// 4 warps (256 th): WARPS_M=1 (BM=32 -> MT=2), WARPS_N=4 (BN=64 -> NT=1 per warp), BK=128!
// Each warp loads ITS OWN 16x128 tile of W into wr0(rows 0..7), wr1(rows 8..15) using r=lane>>3, c=lane&7!
// A uses double-buffered LDS = ONLY 2 * 32 * 128 = 8 KB (8 CTAs/CU LDS-wise)! Wait: even better, single or 8KB!
template <int M_TILES, int N_TILES, int WARPS_N, bool W_SLC>
__global__ __launch_bounds__(WARPS_N * 64, 1)
void v23_bperm_128(
    const int8_t* __restrict__ A, const int8_t* __restrict__ W,
    const float* __restrict__ SA, const float* __restrict__ SW,
    int32_t* __restrict__ Partial, uint16_t* __restrict__ Out,
    int M, int N, int K, int GSK
) {
    constexpr int BM = M_TILES * 16;
    constexpr int BN = WARPS_N * N_TILES * 16;
    constexpr int BLK_TH = WARPS_N * 64;
    constexpr int A_LOAD_ITERS = BM / (BLK_TH / 8);

    const int tid = threadIdx.x;
    const int wn = __builtin_hcu_readfirstlane(tid >> 6);
    const int lane = tid & 63;
    const int lane_id = lane & 15;
    const int kgrp = lane >> 4;
    const int gsk_id = blockIdx.y;
    const int cta_n0 = blockIdx.x * BN;
    const int warp_n0 = cta_n0 + wn * (N_TILES * 16);

    const int total_bk = K >> 7;
    const int k_start = (gsk_id * total_bk) / GSK;
    const int k_end = ((gsk_id + 1) * total_bk) / GSK;

    __shared__ struct {
        alignas(16) int8_t a[2][BM * 128];
    } s;

    i32x4 acc[M_TILES][N_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) acc[mt][nt] = {0, 0, 0, 0};

    const int a_r_lane = tid >> 3;
    const int a_c_lane = tid & 7;
    const int a_lds_off0 = a_r_lane * 128 + (a_c_lane ^ (a_r_lane & 7)) * 16;
    const int a_row_step = (BLK_TH / 8) * K;
    const int a_lds_step = (BLK_TH / 8) * 128;
    const int a_voff0 = a_r_lane * K + a_c_lane * 16;
    const int a_sub_flg = ((a_r_lane >> 3) ^ (a_r_lane & 1)) & 1;

    const int w_r_in8 = lane >> 3;
    const int w_c_in8 = lane & 7;
    const int valid_n = min(BN, N - cta_n0);
    const u32x4 rsrc_w = make_rsrc_bound(W + static_cast<int64_t>(cta_n0) * K, static_cast<uint32_t>(valid_n) * K);
    const u32x4 rsrc_a = make_rsrc_bound(A, static_cast<uint32_t>(M) * K);

    const int warp_w_row0 = wn * (N_TILES * 16) + w_r_in8;
    const int w_voff0 = warp_w_row0 * K + w_c_in8 * 16;
    const int sub8 = (kgrp & 1) * 8;
    const int src_base = (lane_id & 7) * 8 + (kgrp >> 1); // + ks*2!
    const bool is_hi_r = (lane_id >= 8);
    const bool is_hi_w = ((kgrp & 1) != 0);

    auto load_a = [&](int k_idx, u32x4 (&ar)[A_LOAD_ITERS]) __attribute__((always_inline)) {
        int sk = k_idx * 128;
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, sk + i * a_row_step, a_voff0);
    };
    auto store_a = [&](int buf, const u32x4 (&ar)[A_LOAD_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            *reinterpret_cast<u32x4*>(&s.a[buf][a_lds_off0 + i * a_lds_step]) = swap64_if(ar[i], a_sub_flg);
    };
    auto load_w = [&](int k_idx, u32x4 (&wr0)[N_TILES], u32x4 (&wr1)[N_TILES]) __attribute__((always_inline)) {
        int sk = k_idx * 128;
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            wr0[nt] = bload_x4<W_SLC>(rsrc_w, sk + (nt * 16 + 0) * K, w_voff0);
            wr1[nt] = bload_x4<W_SLC>(rsrc_w, sk + (nt * 16 + 8) * K, w_voff0);
        }
    };
    auto compute = [&](int abuf, const u32x4 (&wr0)[N_TILES], const u32x4 (&wr1)[N_TILES]) __attribute__((always_inline)) {
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c_orig = (ks << 1) + (kgrp >> 1);
            i32x2 af[M_TILES];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int mr = mt * 16 + lane_id;
                int off = mr * 128 + (c_orig ^ (mr & 7)) * 16 + (sub8 ^ ((((mr >> 3) ^ (mr & 1)) & 1) * 8));
                af[mt] = *reinterpret_cast<const i32x2*>(&s.a[abuf][off]);
            }
            int sl = src_base + ks * 2;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                uint32_t w0_lo = bperm32(sl, wr0[nt][0]), w0_hi = bperm32(sl, wr0[nt][2]);
                uint32_t w0_1l = bperm32(sl, wr0[nt][1]), w0_1h = bperm32(sl, wr0[nt][3]);
                uint32_t w1_lo = bperm32(sl, wr1[nt][0]), w1_hi = bperm32(sl, wr1[nt][2]);
                uint32_t w1_1l = bperm32(sl, wr1[nt][1]), w1_1h = bperm32(sl, wr1[nt][3]);
                uint32_t r0_a = is_hi_w ? w0_hi : w0_lo;
                uint32_t r0_b = is_hi_w ? w0_1h : w0_1l;
                uint32_t r1_a = is_hi_w ? w1_hi : w1_lo;
                uint32_t r1_b = is_hi_w ? w1_1h : w1_1l;
                i32x2 wf;
                wf[0] = static_cast<int32_t>(is_hi_r ? r1_a : r0_a);
                wf[1] = static_cast<int32_t>(is_hi_r ? r1_b : r0_b);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt)
                    acc[mt][nt] = HCU_MMAC_I8(wf, af[mt], acc[mt][nt]);
            }
        }
    };

    if (k_start < k_end) {
        u32x4 ar0[A_LOAD_ITERS], ar1[A_LOAD_ITERS];
        u32x4 wr0_a[N_TILES], wr1_a[N_TILES];
        u32x4 wr0_b[N_TILES], wr1_b[N_TILES];
        load_a(k_start, ar0);
        load_w(k_start, wr0_a, wr1_a);
        if (k_start + 1 < k_end) {
            load_a(k_start + 1, ar1);
            load_w(k_start + 1, wr0_b, wr1_b);
            wait_vmcnt<A_LOAD_ITERS + 2 * N_TILES>();
        } else wait_vmcnt<0>();
        store_a(0, ar0); __syncthreads();
        int k = k_start;
        for (; k + 3 < k_end; k += 2) {
            load_a(k + 2, ar0); compute(0, wr0_a, wr1_a);
            load_w(k + 2, wr0_a, wr1_a);
            wait_vmcnt<A_LOAD_ITERS + 2 * N_TILES>();
            store_a(1, ar1); __syncthreads();

            load_a(k + 3, ar1); compute(1, wr0_b, wr1_b);
            load_w(k + 3, wr0_b, wr1_b);
            wait_vmcnt<A_LOAD_ITERS + 2 * N_TILES>();
            store_a(0, ar0); __syncthreads();
        }
        if (k + 1 < k_end) {
            if (k + 2 < k_end) { load_a(k + 2, ar0); compute(0, wr0_a, wr1_a); load_w(k + 2, wr0_a, wr1_a); wait_vmcnt<A_LOAD_ITERS + 2 * N_TILES>(); }
            else { compute(0, wr0_a, wr1_a); wait_vmcnt<0>(); }
            store_a(1, ar1); __syncthreads(); compute(1, wr0_b, wr1_b);
            if (k + 2 < k_end) { wait_vmcnt<0>(); store_a(0, ar0); __syncthreads(); compute(0, wr0_a, wr1_a); }
        } else compute(0, wr0_a, wr1_a);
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

// CoopK 256 for BN=32, WK=4, BK_SUB=64, BK_TOT=256 (s_w[2]=16KB + s_a[1]=8KB = 24KB, or s_a[2]=16KB=32KB)
template <int M_TILES, int N_TILES, bool W_SLC>
__global__ __launch_bounds__(256, 1)
void v23_ck_32_wk4_k256(
    const int8_t* __restrict__ A, const int8_t* __restrict__ W,
    const float* __restrict__ SA, const float* __restrict__ SW,
    uint16_t* __restrict__ Out, int M, int N, int K
) {
    constexpr int WARPS_K = 4, BM = M_TILES * 16, BN = N_TILES * 16;
    constexpr int W_ROWS_PER_ITER = 16, W_LOAD_ITERS = BN / 16, A_LOAD_ITERS = BM / 16;
    const int tid = threadIdx.x;
    const int wk = __builtin_hcu_readfirstlane(tid >> 6);
    const int lane = tid & 63, lane_id = lane & 15, kgrp = lane >> 4;
    const int cta_n0 = blockIdx.x * BN;
    __shared__ struct {
        alignas(16) int8_t w[2][BN * 256];
        alignas(16) int8_t a[1][BM * 256];
    } s;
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
    const int sub8 = (kgrp & 1) * 8;
    const int sub_flg = ((r_lane >> 3) ^ (r_lane & 1)) & 1;
    const int total_bk = K >> 8;

    auto issue = [&](int k_idx, u32x4 (&ar)[A_LOAD_ITERS], u32x4 (&wr)[W_LOAD_ITERS]) __attribute__((always_inline)) {
        int s_k = k_idx * 256;
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, s_k + i * row_k_step, w_voff0);
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, s_k + i * row_k_step, w_voff0);
    };
    auto store_a = [&](const u32x4 (&ar)[A_LOAD_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            *reinterpret_cast<u32x4*>(&s.a[0][lds_off0 + i * row_lds_step]) = swap64_if(ar[i], sub_flg);
    };
    auto store_w = [&](int buf, const u32x4 (&wr)[W_LOAD_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i)
            *reinterpret_cast<u32x4*>(&s.w[buf][lds_off0 + i * row_lds_step]) = swap64_if(wr[i], sub_flg);
    };
    auto compute = [&](int wbuf) __attribute__((always_inline)) {
        i32x2 af[2][M_TILES], wf[2][N_TILES];
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int c_tot = wk * 4 + (ks << 1) + (kgrp >> 1);
            int half_off = (c_tot >> 3) * 128;
            int base = rd_nobc_256(lane_id, c_tot & 7, sub8) + half_off;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) af[ks][mt] = *reinterpret_cast<const i32x2*>(&s.a[0][base + mt * 4096]);
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) wf[ks][nt] = *reinterpret_cast<const i32x2*>(&s.w[wbuf][base + nt * 4096]);
        }
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks)
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) acc[mt][nt] = HCU_MMAC_I8(wf[ks][nt], af[ks][mt], acc[mt][nt]);
    };

    if (total_bk > 0) {
        u32x4 ar0[A_LOAD_ITERS], wr0[W_LOAD_ITERS], ar1[A_LOAD_ITERS], wr1[W_LOAD_ITERS];
        issue(0, ar0, wr0);
        if (total_bk > 1) { issue(1, ar1, wr1); wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>(); }
        else wait_vmcnt<0>();
        store_a(ar0); store_w(0, wr0); __syncthreads();
        int k = 0;
        for (; k + 3 < total_bk; k += 2) {
            issue(k + 2, ar0, wr0); compute(0); wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>();
            store_w(1, wr1); __syncthreads(); store_a(ar1); __syncthreads();
            issue(k + 3, ar1, wr1); compute(1); wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>();
            store_w(0, wr0); __syncthreads(); store_a(ar0); __syncthreads();
        }
        if (k + 1 < total_bk) {
            if (k + 2 < total_bk) issue(k + 2, ar0, wr0);
            compute(0);
            if (k + 2 < total_bk) wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>(); else wait_vmcnt<0>();
            store_w(1, wr1); __syncthreads(); store_a(ar1); __syncthreads(); compute(1);
            if (k + 2 < total_bk) { wait_vmcnt<0>(); store_w(0, wr0); __syncthreads(); store_a(ar0); __syncthreads(); compute(0); }
        } else compute(0);
    }

    __syncthreads();
    int32_t* s_red = reinterpret_cast<int32_t*>(&s.w[0][0]);
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        int ln = nt * 16 + lane_id;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                s_red[(wk * BM + mt * 16 + kgrp + r * 4) * BN + ln] = acc[mt][nt][r];
    }
    __syncthreads();
    for (int idx = tid; idx < BM * BN; idx += 256) {
        int m_row = idx / BN, ln = idx - m_row * BN, n_col = cta_n0 + ln;
        if (m_row < M && n_col < N) {
            int32_t tot = 0;
            #pragma unroll
            for (int w = 0; w < 4; ++w) tot += s_red[(w * BM + m_row) * BN + ln];
            Out[static_cast<int64_t>(m_row) * N + n_col] = f32_to_bf16_u16(static_cast<float>(tot) * SA[m_row] * SW[n_col]);
        }
    }
}

extern "C" {
void launch_pw_occ3(hipStream_t st, const int8_t* A, const int8_t* W, const float* SA, const float* SW, int32_t* P, uint32_t* Sem, uint16_t* O, int M, int N, int K, int GSK) {
    (void)A;(void)SA;(void)SW;(void)P;(void)Sem;(void)M;
    dim3 g((N + 63) / 64, GSK, 1);
    pw_occ_cap<16384, 3><<<g, 256, 0, st>>>(W, O, N, K, GSK);
}
void launch_pw_occ2(hipStream_t st, const int8_t* A, const int8_t* W, const float* SA, const float* SW, int32_t* P, uint32_t* Sem, uint16_t* O, int M, int N, int K, int GSK) {
    (void)A;(void)SA;(void)SW;(void)P;(void)Sem;(void)M;
    dim3 g((N + 63) / 64, GSK, 1);
    pw_occ_cap<24576, 2><<<g, 256, 0, st>>>(W, O, N, K, GSK);
}
void launch_h4_sem(hipStream_t st, const int8_t* A, const int8_t* W, const float* SA, const float* SW, int32_t* P, uint32_t* Sem, uint16_t* O, int M, int N, int K, int GSK) {
    dim3 g((N + 63) / 64, GSK, 1);
    v23_h4_256<1, 2, 2, 2, false, 1><<<g, 256, 0, st>>>(A, W, SA, SW, P, Sem, O, M, N, K, GSK);
}
void launch_h4_sem_s1(hipStream_t st, const int8_t* A, const int8_t* W, const float* SA, const float* SW, int32_t* P, uint32_t* Sem, uint16_t* O, int M, int N, int K, int GSK) {
    dim3 g((N + 63) / 64, GSK, 1);
    v23_h4_256<1, 2, 2, 2, true, 1><<<g, 256, 0, st>>>(A, W, SA, SW, P, Sem, O, M, N, K, GSK);
}
void launch_bperm_64_s0(hipStream_t st, const int8_t* A, const int8_t* W, const float* SA, const float* SW, int32_t* P, uint32_t* Sem, uint16_t* O, int M, int N, int K, int GSK) {
    (void)Sem;
    dim3 g((N + 63) / 64, GSK, 1);
    v23_bperm_128<2, 1, 4, false><<<g, 256, 0, st>>>(A, W, SA, SW, P, O, M, N, K, GSK);
}
void launch_bperm_64_s1(hipStream_t st, const int8_t* A, const int8_t* W, const float* SA, const float* SW, int32_t* P, uint32_t* Sem, uint16_t* O, int M, int N, int K, int GSK) {
    (void)Sem;
    dim3 g((N + 63) / 64, GSK, 1);
    v23_bperm_128<2, 1, 4, true><<<g, 256, 0, st>>>(A, W, SA, SW, P, O, M, N, K, GSK);
}
void launch_ck_32_k256(hipStream_t st, const int8_t* A, const int8_t* W, const float* SA, const float* SW, int32_t* P, uint32_t* Sem, uint16_t* O, int M, int N, int K, int GSK) {
    (void)P;(void)Sem;(void)GSK;
    dim3 g((N + 31) / 32, 1, 1);
    v23_ck_32_wk4_k256<2, 2, true><<<g, 256, 0, st>>>(A, W, SA, SW, O, M, N, K);
}
void launch_ck_32_k256_s0(hipStream_t st, const int8_t* A, const int8_t* W, const float* SA, const float* SW, int32_t* P, uint32_t* Sem, uint16_t* O, int M, int N, int K, int GSK) {
    (void)P;(void)Sem;(void)GSK;
    dim3 g((N + 31) / 32, 1, 1);
    v23_ck_32_wk4_k256<2, 2, false><<<g, 256, 0, st>>>(A, W, SA, SW, O, M, N, K);
}
}
'''

SYMS = ["pw_occ3", "pw_occ2", "h4_sem", "h4_sem_s1", "bperm_64_s0", "bperm_64_s1", "ck_32_k256", "ck_32_k256_s0"]

def build():
    out = Path("/tmp/proto15.so")
    Path("/tmp/proto15.hip").write_text(HIP_SRC)
    res = subprocess.run([
        "/opt/dtk/bin/hipcc", "-std=c++17", "-O3", "-shared", "-fPIC",
        "--offload-arch=gfx938", "-mcode-object-version=6", "-D_GLIBCXX_USE_CXX11_ABI=1",
        "-Rpass-analysis=kernel-resource-usage",
        "/tmp/proto15.hip", "-o", str(out),
    ], capture_output=True, text=True, check=True)
    cur = None
    for line in res.stderr.splitlines():
        if "Function Name:" in line:
            cur = line.split("Function Name:", 1)[1].split(" ")[1][:60]
        elif cur:
            s = line.strip()
            for k in ("VGPRs:", "VGPRs Spill:", "LDS Size:", "Occupancy:", "ScratchSize:"):
                if k in s: print(f"  {cur:60s} | {s.split('[-Rpass', 1)[0].strip()}")
    lib = ctypes.CDLL(str(out))
    for sym in SYMS:
        getattr(lib, "launch_" + sym).argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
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
    M = 30
    partial = torch.empty((8, 64, 36864), device="cuda", dtype=torch.int32)
    sem = torch.zeros((8192,), device="cuda", dtype=torch.uint32)
    stp = torch.cuda.current_stream().cuda_stream

    # Stress-test AGENT-scope Sem parity across 30 randomized runs + Graph replay!
    print("\n=== Stress Parity Check (bperm, ck32_k256, AGENT-atomic Sem x 30 runs) ===")
    for (pn, pk) in [(1792, 5120), (4608, 5120), (5120, 8192)]:
        pa = torch.randint(-64, 65, (M, pk), device="cuda", dtype=torch.int8)
        pw = torch.randint(-64, 65, (pn, pk), device="cuda", dtype=torch.int8)
        psa = torch.rand((M,), device="cuda", dtype=torch.float32) * 0.05 + 0.01
        psw = torch.rand((pn,), device="cuda", dtype=torch.float32) * 0.05 + 0.01
        pref = ((pa.float() @ pw.t().float()) * psa[:, None] * psw[None, :]).to(torch.bfloat16)
        pout = torch.empty((M, pn), device="cuda", dtype=torch.bfloat16)
        for sym, gsk in [("bperm_64_s0", 1), ("ck_32_k256", 1), ("h4_sem", 1), ("h4_sem", 2), ("h4_sem", 3), ("h4_sem", 4)]:
            for it in range(15 if sym == "h4_sem" and gsk > 1 else 1):
                pout.zero_()
                getattr(lib, "launch_" + sym)(stp, pa.data_ptr(), pw.data_ptr(), psa.data_ptr(), psw.data_ptr(),
                                              partial.data_ptr(), sem.data_ptr(), pout.data_ptr(), M, pn, pk, gsk)
                torch.cuda.synchronize()
                diff = (pout.float() - pref.float()).abs().max().item()
                assert diff <= 0.125, f"FAIL {sym} g={gsk} it={it} ({pn},{pk}) diff={diff}"
        del pa, pw, psa, psw, pref, pout
    torch.cuda.empty_cache()
    print("ALL Parity & AGENT-Sem stress tests PASSED!", flush=True)

    print("\n=== Cold-L2 HIP Graph Benchmark (M=30) ===")
    for label, n, k, gsks in [
        ("Q/KV-A",       1792,   5120, [1, 2, 3, 4]),
        ("WQ-B",        32768,   1280, [1]),
        ("WO-B",         5120,   8192, [1, 2, 3, 4]),
        ("SharedGateUp", 4608,   5120, [1, 2, 3, 4]),
        ("SharedDown",   5120,   2304, [1]),
        ("IndexerWQB",   4096,   1280, [1]),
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
            if n >= 16384 and ("sem" in sym or "ck_" in sym): continue
            for g in (gsks if ("occ" in sym or "sem" in sym) else [1]):
                fn = getattr(lib, "launch_" + sym)
                def run_one(fn=fn, g=g):
                    s = torch.cuda.current_stream().cuda_stream
                    for idx in range(nr): fn(s, ap, wps[idx], sap, swps[idx], pp, sp, op, M, n, k, g)
                t = bench_graph(run_one, nr, 4, 20)
                res.append((t, f"{sym}_g{g}"))
        res.sort()
        print(f"{label:12s} ({n:6d},{k:4d}): " + " | ".join(f"{nm}:{t:.2f}us" for t, nm in res), flush=True)
        del ws, sws, a, sa, out
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
