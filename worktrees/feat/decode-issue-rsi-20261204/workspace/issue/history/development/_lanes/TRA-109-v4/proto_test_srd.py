#!/usr/bin/env python3
"""Test SRD encoding, full-unrolled PureW roof, V4(BN64,4w / BN32,2w / BN96,3w), and V3(BN64,4w / BN32,2w)."""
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

template <bool NEW_SRD>
__device__ __forceinline__ u32x4 make_rsrc(const void* ptr) {
    uint64_t p = reinterpret_cast<uint64_t>(ptr);
    u32x4 r;
    r[0] = __builtin_hcu_readfirstlane(static_cast<uint32_t>(p));
    uint32_t hi = __builtin_hcu_readfirstlane(static_cast<uint32_t>(p >> 32)) & 0xFFFFu;
    if constexpr (NEW_SRD) {
        r[1] = hi;
        r[2] = 0x80000000u;
        r[3] = 0x00027000u;
    } else {
        r[1] = hi + 0x00800000u;
        r[2] = 0x80000000u;
        r[3] = 0x00020000u;
    }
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

// Pure row-strided W read with software pipelining (no vmcnt(0) stall every 256B!)
template <int BN, int WARPS, bool NEW_SRD, bool SLC, bool CONTIG_256>
__global__ __launch_bounds__(WARPS * 64)
void pure_w_pipe(const int8_t* __restrict__ W, uint64_t* __restrict__ sink, int N, int K, int GSK) {
    constexpr int BLK_TH = WARPS * 64;
    constexpr int K_TH = CONTIG_256 ? 16 : 8;
    constexpr int ROWS_PER_ITER = BLK_TH / K_TH;
    constexpr int ITERS = BN / ROWS_PER_ITER;
    const int tid = threadIdx.x;
    const int cta_n0 = blockIdx.x * BN;
    const int gsk_id = blockIdx.y;
    const int r_lane = tid / K_TH;
    const int c_lane = tid & (K_TH - 1);
    const int total_k256 = K >> 8;
    const int k_start = (gsk_id * total_k256) / GSK;
    const int k_end = ((gsk_id + 1) * total_k256) / GSK;

    const u32x4 rsrc_w = make_rsrc<NEW_SRD>(W + static_cast<int64_t>(cta_n0) * K);
    int voff[ITERS];
    #pragma unroll
    for (int i = 0; i < ITERS; ++i) {
        int r = i * ROWS_PER_ITER + r_lane;
        voff[i] = (cta_n0 + r < N) ? (r * K + c_lane * 16) : 0;
    }
    uint32_t acc = 0;
    for (int k = k_start; k < k_end; ++k) {
        int s_k = k * 256;
        if constexpr (CONTIG_256) {
            u32x4 v[ITERS];
            #pragma unroll
            for (int i = 0; i < ITERS; ++i) v[i] = bload_x4<SLC>(rsrc_w, s_k, voff[i]);
            asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
            #pragma unroll
            for (int i = 0; i < ITERS; ++i) acc ^= v[i][0];
        } else {
            u32x4 v0[ITERS], v1[ITERS];
            #pragma unroll
            for (int i = 0; i < ITERS; ++i) {
                v0[i] = bload_x4<SLC>(rsrc_w, s_k, voff[i]);
                v1[i] = bload_x4<SLC>(rsrc_w, s_k + 128, voff[i]);
            }
            asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
            #pragma unroll
            for (int i = 0; i < ITERS; ++i) acc ^= v0[i][0] ^ v1[i][0];
        }
    }
    if (acc == 0xdeadbeefu) *sink = acc;
}

// V4 ReuseLDS256 with NEW_SRD option & flexible WN/NT (supports BN=32, 64, 96, 128!)
template <int M_TILES, int N_TILES, int WARPS_N, bool NEW_SRD, bool W_SLC, int MIN_WG>
__global__ __launch_bounds__(WARPS_N * 64, MIN_WG)
void gemm_v4(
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

    const u32x4 rsrc_a = make_rsrc<NEW_SRD>(A);
    const u32x4 rsrc_w = make_rsrc<NEW_SRD>(W + static_cast<int64_t>(cta_n0) * K);

    int w_voff[W_LOAD_ITERS], w_lds_off[W_LOAD_ITERS];
    #pragma unroll
    for (int i = 0; i < W_LOAD_ITERS; ++i) {
        int r = i * W_ROWS_PER_ITER + r_lane;
        w_voff[i] = (cta_n0 + r < N) ? (r * K + c_byte) : 0;
        w_lds_off[i] = c_half * (BN * 128) + r * 128 + (c_in_128 ^ (r & 7)) * 16;
    }
    int a_voff[A_LOAD_ITERS], a_lds_off[A_LOAD_ITERS];
    bool a_load_valid[A_LOAD_ITERS];
    #pragma unroll
    for (int i = 0; i < A_LOAD_ITERS; ++i) {
        int m = i * W_ROWS_PER_ITER + r_lane;
        a_load_valid[i] = (m < M);
        a_voff[i] = (m < M) ? (m * K + c_byte) : 0;
        a_lds_off[i] = c_half * (BM * 128) + m * 128 + (c_in_128 ^ (m & 7)) * 16;
    }
    const int w_rd_row = wn * (N_TILES * 16) + lane_id;
    const int sub8 = (kgrp & 1) * 8;

    auto read_a = [&](i32x2 (&af)[M_TILES][8]) __attribute__((always_inline)) {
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
    };

    if (k_start < k_end) {
        u32x4 w_reg[W_LOAD_ITERS], a_reg[A_LOAD_ITERS];
        i32x2 af[M_TILES][8];
        int s_k = k_start * 256;
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) w_reg[i] = bload_x4<W_SLC>(rsrc_w, s_k, w_voff[i]);
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) a_reg[i] = a_load_valid[i] ? bload_x4<false>(rsrc_a, s_k, a_voff[i]) : u32x4{0, 0, 0, 0};
        asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) if (i * W_ROWS_PER_ITER + r_lane < BM) *reinterpret_cast<u32x4*>(&s_buf[a_lds_off[i]]) = a_reg[i];
        if constexpr (WARPS_N > 1) __syncthreads();
        else asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
        read_a(af);
        if constexpr (WARPS_N > 1) __syncthreads();
        else asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) *reinterpret_cast<u32x4*>(&s_buf[w_lds_off[i]]) = w_reg[i];
        if constexpr (WARPS_N > 1) __syncthreads();
        else asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");

        for (int k_idx = k_start; k_idx < k_end - 1; ++k_idx) {
            int s_kn = (k_idx + 1) * 256;
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i) w_reg[i] = bload_x4<W_SLC>(rsrc_w, s_kn, w_voff[i]);
            #pragma unroll
            for (int i = 0; i < A_LOAD_ITERS; ++i) a_reg[i] = a_load_valid[i] ? bload_x4<false>(rsrc_a, s_kn, a_voff[i]) : u32x4{0, 0, 0, 0};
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
            if constexpr (WARPS_N > 1) __syncthreads();
            asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
            #pragma unroll
            for (int i = 0; i < A_LOAD_ITERS; ++i) if (i * W_ROWS_PER_ITER + r_lane < BM) *reinterpret_cast<u32x4*>(&s_buf[a_lds_off[i]]) = a_reg[i];
            if constexpr (WARPS_N > 1) __syncthreads();
            else asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
            read_a(af);
            if constexpr (WARPS_N > 1) __syncthreads();
            else asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i) *reinterpret_cast<u32x4*>(&s_buf[w_lds_off[i]]) = w_reg[i];
            if constexpr (WARPS_N > 1) __syncthreads();
            else asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
        }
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
    }
    if (rem_k128 && (gsk_id == GSK - 1)) {
        if constexpr (WARPS_N > 1) __syncthreads();
        int s_k = total_k256 * 256;
        i32x2 a_tail[M_TILES][4];
        u32x4 w_tail[W_LOAD_ITERS];
        if (c_half == 0) {
            #pragma unroll
            for (int i = 0; i < A_LOAD_ITERS; ++i) if (i * W_ROWS_PER_ITER + r_lane < BM) {
                *reinterpret_cast<u32x4*>(&s_buf[a_lds_off[i]]) = a_load_valid[i] ? bload_x4<false>(rsrc_a, s_k, a_voff[i]) : u32x4{0, 0, 0, 0};
            }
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
                a_tail[mt][ks] = *reinterpret_cast<const i32x2*>(&s_buf[mr * 128 + (c_orig ^ (mr & 7)) * 16 + sub8]);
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

extern "C" void run_roof(int mode, const int8_t* W, uint64_t* sink, int N, int K, int GSK, void* st) {
    auto s = static_cast<hipStream_t>(st);
    // 0: OldSRD+SLC1, 1: OldSRD+SLC0, 2: NewSRD+SLC1, 3: NewSRD+SLC0, 4: NewSRD+SLC0+Contig256, 5: NewSRD+SLC0+BN64+Contig256
    if (mode == 0) hipLaunchKernelGGL((pure_w_pipe<128, 4, false, true,  false>), dim3((N+127)/128, GSK), dim3(256), 0, s, W, sink, N, K, GSK);
    if (mode == 1) hipLaunchKernelGGL((pure_w_pipe<128, 4, false, false, false>), dim3((N+127)/128, GSK), dim3(256), 0, s, W, sink, N, K, GSK);
    if (mode == 2) hipLaunchKernelGGL((pure_w_pipe<128, 4, true,  true,  false>), dim3((N+127)/128, GSK), dim3(256), 0, s, W, sink, N, K, GSK);
    if (mode == 3) hipLaunchKernelGGL((pure_w_pipe<128, 4, true,  false, false>), dim3((N+127)/128, GSK), dim3(256), 0, s, W, sink, N, K, GSK);
    if (mode == 4) hipLaunchKernelGGL((pure_w_pipe<128, 4, true,  false, true>),  dim3((N+127)/128, GSK), dim3(256), 0, s, W, sink, N, K, GSK);
    if (mode == 5) hipLaunchKernelGGL((pure_w_pipe<64,  4, true,  false, true>),  dim3((N+63)/64,   GSK), dim3(256), 0, s, W, sink, N, K, GSK);
}

extern "C" void run_v4x(int kind, int M, int N, int K, int GSK,
                        const int8_t* A, const int8_t* W, const float* SA, const float* SW,
                        int32_t* P, uint16_t* Out, void* st) {
    auto s = static_cast<hipStream_t>(st);
    int bn = 128;
    if (kind <= 1)      { bn = 64;  hipLaunchKernelGGL((gemm_v4<2, 1, 4, true, false, 1>), dim3((N+63)/64, GSK), dim3(256), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK); }
    else if (kind == 2) { bn = 64;  hipLaunchKernelGGL((gemm_v4<2, 1, 4, false, false, 1>), dim3((N+63)/64, GSK), dim3(256), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK); }
    else if (kind == 3) { bn = 64;  hipLaunchKernelGGL((gemm_v4<2, 1, 4, true, true,  1>), dim3((N+63)/64, GSK), dim3(256), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK); }
    else if (kind == 4) { bn = 128; hipLaunchKernelGGL((gemm_v4<2, 2, 4, true, false, 1>), dim3((N+127)/128, GSK), dim3(256), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK); }
    else if (kind == 5) { bn = 128; hipLaunchKernelGGL((gemm_v4<2, 2, 4, false, false, 1>), dim3((N+127)/128, GSK), dim3(256), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK); }
    else if (kind == 6) { bn = 32;  hipLaunchKernelGGL((gemm_v4<2, 1, 2, true, false, 1>), dim3((N+31)/32, GSK), dim3(128), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK); }
    else if (kind == 7) { bn = 32;  hipLaunchKernelGGL((gemm_v4<2, 2, 1, true, false, 1>), dim3((N+31)/32, GSK), dim3(64),  0, s, A, W, SA, SW, P, Out, M, N, K, GSK); }
    else if (kind == 8) { bn = 96;  hipLaunchKernelGGL((gemm_v4<2, 2, 3, true, false, 1>), dim3((N+95)/96, GSK), dim3(192), 0, s, A, W, SA, SW, P, Out, M, N, K, GSK); }
    (void)bn;
    if (GSK == 2) hipLaunchKernelGGL((gsk_red<2>), dim3((N+255)/256, M), dim3(256), 0, s, P, SA, SW, Out, M, N);
    if (GSK == 3) hipLaunchKernelGGL((gsk_red<3>), dim3((N+255)/256, M), dim3(256), 0, s, P, SA, SW, Out, M, N);
    if (GSK == 4) hipLaunchKernelGGL((gsk_red<4>), dim3((N+255)/256, M), dim3(256), 0, s, P, SA, SW, Out, M, N);
}
'''

tmpd = tempfile.mkdtemp(prefix="psrd_")
src_p = Path(tmpd) / "ps.hip"
so_p = Path(tmpd) / "ps.so"
src_p.write_text(HIP_SRC)
res = subprocess.run(["/opt/dtk/bin/hipcc", "-std=c++17", "-O3", "--offload-arch=gfx938", "-mcode-object-version=6", "-D_GLIBCXX_USE_CXX11_ABI=1", "-Rpass-analysis=kernel-resource-usage", "-shared", "-fPIC", str(src_p), "-o", str(so_p)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
if res.returncode != 0: print(res.stdout); sys.exit(1)
for b in res.stdout.split("remark: Function Name: ")[1:]:
    fn = b.splitlines()[0].split()[0]
    v = re.search(r"VGPRs:\s*(\d+)", b).group(1)
    sp = re.search(r"VGPRs Spill:\s*(\d+)", b).group(1)
    occ = re.search(r"Occupancy.*:\s*(\d+)", b).group(1)
    lds = re.search(r"LDS Size.*:\s*(\d+)", b).group(1)
    if "gemm_v4" in fn:
        print(f"  {fn[:42]:42s}: VGPR={v:3s} Spill={sp} Occ={occ} LDS={lds}")

lib = ctypes.CDLL(str(so_p))
lib.run_roof.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
lib.run_v4x.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]

def bench_graph(fn, n_calls, n_warmup=4, n_iters=35):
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
sink = torch.zeros(1, dtype=torch.uint64, device="cuda")
st = torch.cuda.Stream()
# Quick parity on (192, 768) and (256, 768)
a = torch.randint(-8, 9, (30, 768), device="cuda", dtype=torch.int8)
w = torch.randint(-8, 9, (256, 768), device="cuda", dtype=torch.int8)
sa = torch.rand((30,), device="cuda", dtype=torch.float32) * 0.02 + 0.001
sw = torch.rand((256,), device="cuda", dtype=torch.float32) * 0.02 + 0.001
out = torch.empty((30, 256), device="cuda", dtype=torch.bfloat16)
ref = ((a.float() @ w.float().t()) * sa.reshape(30, 1) * sw.reshape(1, 256)).bfloat16()
for k in range(1, 9):
    out.zero_()
    with torch.cuda.stream(st):
        lib.run_v4x(k, 30, 256, 768, 1, a.data_ptr(), w.data_ptr(), sa.data_ptr(), sw.data_ptr(), P.data_ptr(), out.data_ptr(), st.cuda_stream)
    st.synchronize()
    assert torch.equal(out, ref), f"FAIL k={k}"
print("All V4x Parity PASSED!", flush=True)

for label, n, k, gsks in [
    ("LMHead",     129280, 5120, [1]),
    ("WQ-B",        32768, 1280, [1]),
    ("WO-B",         5120, 8192, [1, 3, 4]),
    ("SharedGateUp", 4608, 5120, [1, 3, 4]),
    ("SharedDown",   5120, 2304, [1, 2, 3]),
    ("Q/KV-A",       1792, 5120, [2, 3, 4]),
]:
    wb = n * k
    nr = 1 if wb >= 64 * 1024 * 1024 else max(2, (32 * 1024 * 1024 + wb - 1) // wb)
    ws = [torch.randint(-8, 9, (n, k), device="cuda", dtype=torch.int8) for _ in range(nr)]
    sws = [torch.rand((n,), device="cuda", dtype=torch.float32) * 0.02 + 0.001 for _ in range(nr)]
    a = torch.randint(-8, 9, (30, k), device="cuda", dtype=torch.int8)
    sa = torch.rand((30,), device="cuda", dtype=torch.float32) * 0.02 + 0.001
    out = torch.empty((30, n), device="cuda", dtype=torch.bfloat16)

    roof_s = []
    for mode, mname in [(0,"Old_S1"),(1,"Old_S0"),(2,"New_S1"),(3,"New_S0"),(4,"New_S0_C256"),(5,"New_S0_BN64_C256")]:
        t = bench_graph(lambda s, m=mode: [lib.run_roof(m, w.data_ptr(), sink.data_ptr(), n, k, gsks[0], s.cuda_stream) for w in ws], nr, 3, 25)
        roof_s.append((t, mname))
    roof_s.sort()

    res_k = []
    for kind, kname in [(1,"V4(64,4w,New,S0)"),(2,"V4(64,4w,Old,S0)"),(3,"V4(64,4w,New,S1)"),(4,"V4(128,4w,New,S0)"),(5,"V4(128,4w,Old,S0)"),(6,"V4(32,2w,New)"),(7,"V4(32,1w,New)"),(8,"V4(96,3w,New)")]:
        for g in gsks:
            t = bench_graph(lambda s, kd=kind, g=g: [lib.run_v4x(kd, 30, n, k, g, a.data_ptr(), w.data_ptr(), sa.data_ptr(), sw.data_ptr(), P.data_ptr(), out.data_ptr(), s.cuda_stream) for w, sw in zip(ws, sws)], nr, 3, 25)
            res_k.append((t, f"{kname}g{g}"))
    res_k.sort()
    print(f"{label:12s} ({n:6d},{k:4d}): Roof={roof_s[0][0]:6.2f}us({roof_s[0][1]}, {(wb/(roof_s[0][0]*1e-6))/1e9:.0f}GB/s) vs Old_S0={[x[0] for x in roof_s if x[1]=='Old_S0'][0]:.2f} | BestV4={res_k[0][0]:6.2f}us({(wb/(res_k[0][0]*1e-6))/1e9:.0f}GB/s) [{res_k[0][1]}] | 2nd={res_k[1][1]}:{res_k[1][0]:.2f}", flush=True)
    del ws, sws
    torch.cuda.empty_cache()
