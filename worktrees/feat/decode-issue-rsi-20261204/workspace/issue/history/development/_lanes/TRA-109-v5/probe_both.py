#!/usr/bin/env python3
"""Diagnostic probe for WO-A Split-K/barrier optimization and Router priority/occupancy on HCU[7]."""
import ctypes
import subprocess
import tempfile
from importlib import import_module
import torch

LANE = "/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/_lanes/TRA-109-v5"

HIP_SRC = r"""
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

template <typename T, int N>
using vec_t = __attribute__((__vector_size__(N * sizeof(T)))) T;
using i32x2 = vec_t<int32_t, 2>;
using i32x4 = vec_t<int32_t, 4>;
using u32x4 = vec_t<uint32_t, 4>;
using bf16x4 = vec_t<int16_t, 4>;
using f32x4 = vec_t<float, 4>;

#define HCU_MMAC_I8(b, a, c) __builtin_hcu_mmac_i32_16x16x32_i8_lit_clamp_lts((b), (a), (c), false, false, false)
#define HCU_MMAC_BF16(b, a, c) __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts((b), (a), (c), false, false)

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
    if constexpr (SLC) asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0 slc\n" : "=v"(dst) : "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
    else asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0\n" : "=v"(dst) : "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
    return dst;
}
__device__ __forceinline__ uint16_t f32_to_bf16_u16(float x) {
    uint16_t b;
    asm volatile("v_cvt_bf16_f32 %0, %1\n\t" : "=v"(b) : "v"(x));
    return b;
}
__device__ __forceinline__ float bf16_u16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    __builtin_memcpy(&f, &u, sizeof(float));
    return f;
}
__device__ __forceinline__ int rd_nobc_256(int r, int c_orig, int sub8) {
    return r * 256 + (c_orig ^ (r & 7)) * 16 + (sub8 ^ ((((r >> 3) ^ (r & 1)) & 1) * 8));
}
__device__ __forceinline__ u32x4 swap64_if(u32x4 v, int flg) {
    return flg ? u32x4{v[2], v[3], v[0], v[1]} : v;
}
template <int REMAIN>
__device__ __forceinline__ void wait_vmcnt() {
    if constexpr (REMAIN == 0) asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
    else if constexpr (REMAIN == 2) asm volatile("s_waitcnt vmcnt(2)\n\t" ::: "memory");
    else if constexpr (REMAIN == 4) asm volatile("s_waitcnt vmcnt(4)\n\t" ::: "memory");
    else asm volatile("s_waitcnt vmcnt(%0)\n\t" :: "i"(REMAIN) : "memory");
}
__device__ __forceinline__ float wave_max_f32(float v) {
    v = fmaxf(v, __shfl_xor(v, 1, 64));
    v = fmaxf(v, __shfl_xor(v, 2, 64));
    v = fmaxf(v, __shfl_xor(v, 4, 64));
    v = fmaxf(v, __shfl_xor(v, 8, 64));
    v = fmaxf(v, __shfl_xor(v, 16, 64));
    v = fmaxf(v, __shfl_xor(v, 32, 64));
    return v;
}
__device__ __forceinline__ float4 load_bf16x4_f32(const uint16_t* p) {
    uint64_t raw = *reinterpret_cast<const uint64_t*>(p);
    float4 f;
    f.x = bf16_u16_to_f32(static_cast<uint16_t>(raw & 0xFFFFu));
    f.y = bf16_u16_to_f32(static_cast<uint16_t>((raw >> 16) & 0xFFFFu));
    f.z = bf16_u16_to_f32(static_cast<uint16_t>((raw >> 32) & 0xFFFFu));
    f.w = bf16_u16_to_f32(static_cast<uint16_t>((raw >> 48) & 0xFFFFu));
    return f;
}
__device__ __forceinline__ int32_t quant4_pack(float4 v, float inv) {
    int8_t q[4];
    q[0] = static_cast<int8_t>(fminf(fmaxf(nearbyintf(v.x * inv), -128.0f), 127.0f));
    q[1] = static_cast<int8_t>(fminf(fmaxf(nearbyintf(v.y * inv), -128.0f), 127.0f));
    q[2] = static_cast<int8_t>(fminf(fmaxf(nearbyintf(v.z * inv), -128.0f), 127.0f));
    q[3] = static_cast<int8_t>(fminf(fmaxf(nearbyintf(v.w * inv), -128.0f), 127.0f));
    int32_t packed; __builtin_memcpy(&packed, q, 4); return packed;
}

__global__ __launch_bounds__(256)
void woa_in_quant_k(const uint16_t* __restrict__ X, int8_t* __restrict__ XQ, float* __restrict__ XS) {
    const int m = blockIdx.x, g = blockIdx.y, tid = threadIdx.x;
    const int row = m * 8 + g, col = tid * 16;
    const uint16_t* xp = X + static_cast<int64_t>(row) * 4096 + col;
    const float4 v0 = load_bf16x4_f32(xp), v1 = load_bf16x4_f32(xp + 4);
    const float4 v2 = load_bf16x4_f32(xp + 8), v3 = load_bf16x4_f32(xp + 12);
    float lmax = fmaxf(
        fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))),
        fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w)))
    );
    lmax = fmaxf(lmax, fmaxf(
        fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))),
        fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w)))
    ));
    float wmax = wave_max_f32(lmax);
    __shared__ float s_max[4];
    if ((tid & 63) == 0) s_max[tid >> 6] = wmax;
    __syncthreads();
    float amax = fmaxf(fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3])), 1e-10f);
    if (tid == 0) XS[row] = amax / 127.0f;
    const float inv = 127.0f / amax;
    u32x4 out_q;
    out_q[0] = static_cast<uint32_t>(quant4_pack(v0, inv));
    out_q[1] = static_cast<uint32_t>(quant4_pack(v1, inv));
    out_q[2] = static_cast<uint32_t>(quant4_pack(v2, inv));
    out_q[3] = static_cast<uint32_t>(quant4_pack(v3, inv));
    *reinterpret_cast<u32x4*>(XQ + static_cast<int64_t>(row) * 4096 + col) = out_q;
}

// Separate s_a and s_w, Split-K across CTAs (SPLIT_K = 1, 2, 4), writing INT32 partials when SPLIT_K > 1 or BF16 when SPLIT_K == 1!
// grid = (N_g / BN, G, SPLIT_K) -> 1 M-tile covers all M <= BM!
// Wait: BM = M_TILES * 16 (16, 32, 48, or 64!). For SPLIT_K > 1: Partial is [SPLIT_K, M, G * N_g] int32!
template <int M_TILES, int N_TILES, int WARPS_N, int SPLIT_K, bool W_SLC, int MIN_WG>
__global__ __launch_bounds__(WARPS_N * 64, MIN_WG)
void woa_h4_sk_kernel(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ W,
    const float* __restrict__ SA,
    const float* __restrict__ SW,
    void* __restrict__ Out,
    int M, int G, int N_g, int K
) {
    constexpr int BM = M_TILES * 16;
    constexpr int BN = WARPS_N * N_TILES * 16;
    constexpr int BLK_TH = WARPS_N * 64;
    constexpr int W_ROWS_PER_ITER = BLK_TH / 16;
    constexpr int W_LOAD_ITERS = BN / W_ROWS_PER_ITER;
    constexpr int A_LOAD_ITERS = (BM + W_ROWS_PER_ITER - 1) / W_ROWS_PER_ITER;

    const int tid = threadIdx.x;
    const int wn = __builtin_hcu_readfirstlane(tid >> 6);
    const int lane = tid & 63, lane_id = lane & 15, kgrp = lane >> 4;
    const int cta_n0 = blockIdx.x * BN;
    const int grp = blockIdx.y;
    const int sk = blockIdx.z;
    const int valid_m = min(BM, M);

    const int total_k256 = K >> 8; // 16
    const int k256_per_sk = total_k256 / SPLIT_K;
    const int k256_start = sk * k256_per_sk;

    const int a_stride = G * K;
    const int8_t* A_mg = A + static_cast<int64_t>(grp) * K;
    const int8_t* W_gn = W + (static_cast<int64_t>(grp) * N_g + cta_n0) * K;

    __shared__ struct {
        alignas(16) int8_t w[BN * 256];
        alignas(16) int8_t a[BM * 256];
    } s;

    i32x4 acc[M_TILES][N_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) acc[mt][nt] = {0, 0, 0, 0};

    const int r_lane = tid >> 4, c_lane = tid & 15, c_half = c_lane >> 3, c_in_128 = c_lane & 7;
    const u32x4 rsrc_w = make_rsrc_bound(W_gn, static_cast<uint32_t>(BN) * K);
    const u32x4 rsrc_a = make_rsrc_bound(A_mg, static_cast<uint32_t>((valid_m - 1) * a_stride + K));

    const int row_k_step = W_ROWS_PER_ITER * K, a_row_step = W_ROWS_PER_ITER * a_stride;
    const int w_voff0 = r_lane * K + c_lane * 16, a_voff0 = r_lane * a_stride + c_lane * 16;
    const int lds_off0 = r_lane * 256 + c_half * 128 + (c_in_128 ^ (r_lane & 7)) * 16;
    const int row_lds_step = W_ROWS_PER_ITER * 256;
    const int a_rd_row0 = lane_id, w_rd_row0 = wn * (N_TILES * 16) + lane_id;
    const int sub8 = (kgrp & 1) * 8;

    u32x4 ar[A_LOAD_ITERS], wr[W_LOAD_ITERS];
    auto wr_lds_flg = [&](int i) __attribute__((always_inline)) -> int {
        int r = r_lane + i * W_ROWS_PER_ITER;
        return ((r >> 3) ^ (r & 1)) & 1;
    };
    auto wr_lds_off = [&](int i) __attribute__((always_inline)) -> int {
        if constexpr (W_ROWS_PER_ITER % 8 == 0) return lds_off0 + i * row_lds_step;
        int r = r_lane + i * W_ROWS_PER_ITER;
        return r * 256 + c_half * 128 + (c_in_128 ^ (r & 7)) * 16;
    };

    if (k256_per_sk > 0) {
        int s_k0 = k256_start * 256;
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM)
                ar[i] = bload_x4<false>(rsrc_a, s_k0 + i * a_row_step, a_voff0);
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, s_k0 + i * row_k_step, w_voff0);
        wait_vmcnt<0>();
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM)
                *reinterpret_cast<u32x4*>(&s.a[wr_lds_off(i)]) = swap64_if(ar[i], wr_lds_flg(i));
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i)
            *reinterpret_cast<u32x4*>(&s.w[wr_lds_off(i)]) = swap64_if(wr[i], wr_lds_flg(i));
        __syncthreads();

        for (int k_idx = 1; k_idx < k256_per_sk; ++k_idx) {
            int s_k = (k256_start + k_idx) * 256;
            #pragma unroll
            for (int i = 0; i < A_LOAD_ITERS; ++i)
                if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM)
                    ar[i] = bload_x4<false>(rsrc_a, s_k + i * a_row_step, a_voff0);
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, s_k + i * row_k_step, w_voff0);

            // Compute current tile while next A & W loads fly!
            i32x2 af[M_TILES][8];
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int c_orig = (ks << 1) + (kgrp >> 1);
                int base = rd_nobc_256(a_rd_row0, c_orig, sub8);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    af[mt][ks]     = *reinterpret_cast<const i32x2*>(&s.a[base + mt * 4096]);
                    af[mt][4 + ks] = *reinterpret_cast<const i32x2*>(&s.a[base + mt * 4096 + 128]);
                }
            }
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                #pragma unroll
                for (int g = 0; g < 2; ++g) {
                    i32x2 wf[2][N_TILES];
                    #pragma unroll
                    for (int k0 = 0; k0 < 2; ++k0) {
                        int c_orig = ((g * 2 + k0) << 1) + (kgrp >> 1);
                        int base = rd_nobc_256(w_rd_row0, c_orig, sub8) + h * 128;
                        #pragma unroll
                        for (int nt = 0; nt < N_TILES; ++nt)
                            wf[k0][nt] = *reinterpret_cast<const i32x2*>(&s.w[base + nt * 4096]);
                    }
                    #pragma unroll
                    for (int k0 = 0; k0 < 2; ++k0)
                        #pragma unroll
                        for (int mt = 0; mt < M_TILES; ++mt)
                            #pragma unroll
                            for (int nt = 0; nt < N_TILES; ++nt)
                                acc[mt][nt] = HCU_MMAC_I8(wf[k0][nt], af[mt][h * 4 + g * 2 + k0], acc[mt][nt]);
                }
            }
            __syncthreads();
            wait_vmcnt<0>();
            #pragma unroll
            for (int i = 0; i < A_LOAD_ITERS; ++i)
                if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM)
                    *reinterpret_cast<u32x4*>(&s.a[wr_lds_off(i)]) = swap64_if(ar[i], wr_lds_flg(i));
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i)
                *reinterpret_cast<u32x4*>(&s.w[wr_lds_off(i)]) = swap64_if(wr[i], wr_lds_flg(i));
            __syncthreads();
        }
        // Last tile compute
        i32x2 af[M_TILES][8];
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c_orig = (ks << 1) + (kgrp >> 1);
            int base = rd_nobc_256(a_rd_row0, c_orig, sub8);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                af[mt][ks]     = *reinterpret_cast<const i32x2*>(&s.a[base + mt * 4096]);
                af[mt][4 + ks] = *reinterpret_cast<const i32x2*>(&s.a[base + mt * 4096 + 128]);
            }
        }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            #pragma unroll
            for (int g = 0; g < 2; ++g) {
                i32x2 wf[2][N_TILES];
                #pragma unroll
                for (int k0 = 0; k0 < 2; ++k0) {
                    int c_orig = ((g * 2 + k0) << 1) + (kgrp >> 1);
                    int base = rd_nobc_256(w_rd_row0, c_orig, sub8) + h * 128;
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt)
                        wf[k0][nt] = *reinterpret_cast<const i32x2*>(&s.w[base + nt * 4096]);
                }
                #pragma unroll
                for (int k0 = 0; k0 < 2; ++k0)
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt)
                        #pragma unroll
                        for (int nt = 0; nt < N_TILES; ++nt)
                            acc[mt][nt] = HCU_MMAC_I8(wf[k0][nt], af[mt][h * 4 + g * 2 + k0], acc[mt][nt]);
            }
        }
    }

    if constexpr (SPLIT_K == 1) {
        __syncthreads();
        uint16_t* s_out = reinterpret_cast<uint16_t*>(s.w);
        uint16_t* Out_mg = reinterpret_cast<uint16_t*>(Out) + grp * N_g;
        const float* SA_m = SA + grp;
        const float* SW_gn = SW + grp * N_g + cta_n0;
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            int ln = wn * (N_TILES * 16) + nt * 16 + lane_id;
            float sw_val = SW_gn[ln];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int m_local = mt * 16 + kgrp + r * 4;
                    if (m_local < valid_m)
                        s_out[m_local * BN + ln] = f32_to_bf16_u16((static_cast<float>(acc[mt][nt][r]) * SA_m[m_local * G]) * sw_val);
                }
        }
        __syncthreads();
        constexpr int TH_PER_ROW = BN / 8, ROWS_PER_STEP = BLK_TH / TH_PER_ROW;
        const int rb = tid / TH_PER_ROW, c8 = (tid % TH_PER_ROW) * 8;
        if (tid < ROWS_PER_STEP * TH_PER_ROW) {
            for (int r = rb; r < valid_m; r += ROWS_PER_STEP)
                *reinterpret_cast<u32x4*>(&Out_mg[static_cast<int64_t>(r) * (G * N_g) + cta_n0 + c8]) =
                    *reinterpret_cast<const u32x4*>(&s_out[r * BN + c8]);
        }
    } else {
        int32_t* P_mg = reinterpret_cast<int32_t*>(Out) + static_cast<int64_t>(sk) * M * (G * N_g) + grp * N_g + cta_n0;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                int ln = wn * (N_TILES * 16) + nt * 16 + lane_id;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int m_local = mt * 16 + kgrp + r * 4;
                    if (m_local < valid_m)
                        P_mg[static_cast<int64_t>(m_local) * (G * N_g) + ln] = acc[mt][nt][r];
                }
            }
        }
    }
}

// Fused Split-K Partial Reduce + Dequant + BF16 rounding + Output Quant
// grid = (M,), block = 512. 16 cols per thread!
template <int SPLIT_K>
__global__ __launch_bounds__(512)
void woa_sk_out_quant_k(
    const int32_t* __restrict__ P,
    const float* __restrict__ SA, // [M, 8]
    const float* __restrict__ SW, // [8192]
    int8_t* __restrict__ ZQ,
    float* __restrict__ ZS,
    int M
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int col = tid * 16;
    const int grp = col >> 10; // col / 1024
    const float xs = SA[m * 8 + grp];
    const int64_t stride_sk = static_cast<int64_t>(M) * 8192;
    const int64_t off = static_cast<int64_t>(m) * 8192 + col;

    const i32x4 sw0 = *reinterpret_cast<const i32x4*>(SW + col);
    const i32x4 sw1 = *reinterpret_cast<const i32x4*>(SW + col + 4);
    const i32x4 sw2 = *reinterpret_cast<const i32x4*>(SW + col + 8);
    const i32x4 sw3 = *reinterpret_cast<const i32x4*>(SW + col + 12);
    const float* w0 = reinterpret_cast<const float*>(&sw0);
    const float* w1 = reinterpret_cast<const float*>(&sw1);
    const float* w2 = reinterpret_cast<const float*>(&sw2);
    const float* w3 = reinterpret_cast<const float*>(&sw3);

    i32x4 a0 = *reinterpret_cast<const i32x4*>(P + off);
    i32x4 a1 = *reinterpret_cast<const i32x4*>(P + off + 4);
    i32x4 a2 = *reinterpret_cast<const i32x4*>(P + off + 8);
    i32x4 a3 = *reinterpret_cast<const i32x4*>(P + off + 12);
    #pragma unroll
    for (int s = 1; s < SPLIT_K; ++s) {
        i32x4 b0 = *reinterpret_cast<const i32x4*>(P + s * stride_sk + off);
        i32x4 b1 = *reinterpret_cast<const i32x4*>(P + s * stride_sk + off + 4);
        i32x4 b2 = *reinterpret_cast<const i32x4*>(P + s * stride_sk + off + 8);
        i32x4 b3 = *reinterpret_cast<const i32x4*>(P + s * stride_sk + off + 12);
        a0 += b0; a1 += b1; a2 += b2; a3 += b3;
    }

    auto deq4 = [&](i32x4 a, const float* w) __attribute__((always_inline)) -> float4 {
        float4 r;
        r.x = bf16_u16_to_f32(f32_to_bf16_u16((static_cast<float>(a[0]) * xs) * w[0]));
        r.y = bf16_u16_to_f32(f32_to_bf16_u16((static_cast<float>(a[1]) * xs) * w[1]));
        r.z = bf16_u16_to_f32(f32_to_bf16_u16((static_cast<float>(a[2]) * xs) * w[2]));
        r.w = bf16_u16_to_f32(f32_to_bf16_u16((static_cast<float>(a[3]) * xs) * w[3]));
        return r;
    };
    const float4 v0 = deq4(a0, w0), v1 = deq4(a1, w1), v2 = deq4(a2, w2), v3 = deq4(a3, w3);

    float lmax = fmaxf(
        fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))),
        fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w)))
    );
    lmax = fmaxf(lmax, fmaxf(
        fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))),
        fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w)))
    ));
    float wmax = wave_max_f32(lmax);
    __shared__ float s_max[8];
    if ((tid & 63) == 0) s_max[tid >> 6] = wmax;
    __syncthreads();
    float amax = fmaxf(
        fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3])),
        fmaxf(fmaxf(s_max[4], s_max[5]), fmaxf(s_max[6], s_max[7]))
    );
    if (tid == 0) ZS[m] = amax / 127.0f;
    const float inv = (amax == 0.0f) ? 0.0f : (127.0f / amax);

    u32x4 out_q;
    out_q[0] = static_cast<uint32_t>(quant4_pack(v0, inv));
    out_q[1] = static_cast<uint32_t>(quant4_pack(v1, inv));
    out_q[2] = static_cast<uint32_t>(quant4_pack(v2, inv));
    out_q[3] = static_cast<uint32_t>(quant4_pack(v3, inv));
    *reinterpret_cast<u32x4*>(ZQ + off) = out_q;
}

extern "C" int run_inq(hipStream_t s, const void* X, void* XQ, void* XS, int M) {
    hipLaunchKernelGGL(woa_in_quant_k, dim3(M, 8), dim3(256), 0, s, (const uint16_t*)X, (int8_t*)XQ, (float*)XS);
    return 0;
}

extern "C" int run_woa_test(
    hipStream_t s, int kid,
    const void* XQ, const void* W, const void* XS, const void* SW,
    void* P_or_Out, void* ZQ, void* ZS, int M
) {
    const int G = 8, N_g = 1024, K = 4096;
    if (kid == 0) { // SK=1, h4_64_sep
        if (M <= 16) hipLaunchKernelGGL((woa_h4_sk_kernel<1, 1, 4, 1, true, 3>), dim3(16, 8, 1), dim3(256), 0, s, (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, P_or_Out, M, G, N_g, K);
        else if (M <= 32) hipLaunchKernelGGL((woa_h4_sk_kernel<2, 1, 4, 1, true, 2>), dim3(16, 8, 1), dim3(256), 0, s, (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, P_or_Out, M, G, N_g, K);
        else hipLaunchKernelGGL((woa_h4_sk_kernel<3, 1, 4, 1, true, 1>), dim3(16, 8, 1), dim3(256), 0, s, (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, P_or_Out, M, G, N_g, K);
    } else if (kid == 1) { // SK=2 (256 CTAs) + fused s2 quant!
        if (M <= 16) hipLaunchKernelGGL((woa_h4_sk_kernel<1, 1, 4, 2, true, 3>), dim3(16, 8, 2), dim3(256), 0, s, (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, P_or_Out, M, G, N_g, K);
        else if (M <= 32) hipLaunchKernelGGL((woa_h4_sk_kernel<2, 1, 4, 2, true, 2>), dim3(16, 8, 2), dim3(256), 0, s, (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, P_or_Out, M, G, N_g, K);
        else if (M <= 48) hipLaunchKernelGGL((woa_h4_sk_kernel<3, 1, 4, 2, true, 1>), dim3(16, 8, 2), dim3(256), 0, s, (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, P_or_Out, M, G, N_g, K);
        else hipLaunchKernelGGL((woa_h4_sk_kernel<4, 1, 4, 2, true, 1>), dim3(16, 8, 2), dim3(256), 0, s, (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, P_or_Out, M, G, N_g, K);
        hipLaunchKernelGGL((woa_sk_out_quant_k<2>), dim3(M), dim3(512), 0, s, (const int32_t*)P_or_Out, (const float*)XS, (const float*)SW, (int8_t*)ZQ, (float*)ZS, M);
    } else if (kid == 2) { // SK=4 (512 CTAs) + fused s2 quant!
        if (M <= 16) hipLaunchKernelGGL((woa_h4_sk_kernel<1, 1, 4, 4, true, 3>), dim3(16, 8, 4), dim3(256), 0, s, (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, P_or_Out, M, G, N_g, K);
        else if (M <= 32) hipLaunchKernelGGL((woa_h4_sk_kernel<2, 1, 4, 4, true, 2>), dim3(16, 8, 4), dim3(256), 0, s, (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, P_or_Out, M, G, N_g, K);
        else if (M <= 48) hipLaunchKernelGGL((woa_h4_sk_kernel<3, 1, 4, 4, true, 1>), dim3(16, 8, 4), dim3(256), 0, s, (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, P_or_Out, M, G, N_g, K);
        else hipLaunchKernelGGL((woa_h4_sk_kernel<4, 1, 4, 4, true, 1>), dim3(16, 8, 4), dim3(256), 0, s, (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, P_or_Out, M, G, N_g, K);
        hipLaunchKernelGGL((woa_sk_out_quant_k<4>), dim3(M), dim3(512), 0, s, (const int32_t*)P_or_Out, (const float*)XS, (const float*)SW, (int8_t*)ZQ, (float*)ZS, M);
    }
    return 0;
}
"""

def bench(fn, reps=40, iters=30):
    for _ in range(3): fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps): fn()
    for _ in range(5): g.replay()
    torch.cuda.synchronize()
    es, ee = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(iters):
        es.record(); g.replay(); ee.record(); torch.cuda.synchronize()
        ts.append(es.elapsed_time(ee))
    ts.sort()
    return ts[len(ts)//2]

def main():
    import sys
    sys.path.insert(0, LANE + "/adapter-das")
    from hcu_adapter.kernels import dsv41_grouped_int8_triton as ref_mod
    from hcu_adapter.kernels import router_stagger_triton as r_mod
    from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm
    lightop_fuse = import_module("lightop").fuse_silu_mul_clamp_quant

    with tempfile.TemporaryDirectory() as d:
        src = d + "/pb.hip"; so = d + "/pb.so"
        open(src, "w").write(HIP_SRC)
        p = subprocess.run(["/opt/dtk/bin/hipcc", "-std=c++17", "-O3", "-shared", "-fPIC",
                            "--offload-arch=gfx938", "-mcode-object-version=6", "-Wno-return-type-void-func",
                            "-Rpass-analysis=kernel-resource-usage", src, "-o", so], capture_output=True, text=True)
        print("Compile rc:", p.returncode)
        for l in p.stderr.splitlines():
            if "Function Name:" in l or "VGPRs" in l or "ScratchSize" in l or "Occupancy" in l:
                print(l)
        lib = ctypes.CDLL(so)
        lib.run_inq.argtypes = [ctypes.c_void_p]*4 + [ctypes.c_int]
        lib.run_woa_test.argtypes = [ctypes.c_void_p, ctypes.c_int] + [ctypes.c_void_p]*7 + [ctypes.c_int]

        ws = [torch.randint(-128, 128, (8192, 4096), dtype=torch.int8, device="cuda") for _ in range(4)]
        wss = [torch.rand((8192, 1), dtype=torch.float32, device="cuda") * 0.02 + 0.001 for _ in range(4)]

        print("\n=== WO-A Breakdown & Split-K Bakeoff ===")
        for m in [12, 24, 30, 48, 64]:
            x = torch.randn((m, 8, 4096), dtype=torch.bfloat16, device="cuda")
            xq = torch.empty((m * 8, 4096), dtype=torch.int8, device="cuda")
            xs = torch.empty((m * 8,), dtype=torch.float32, device="cuda")
            zb = torch.empty((m, 8, 1024), dtype=torch.bfloat16, device="cuda")
            part = torch.empty((4, m, 8192), dtype=torch.int32, device="cuda")
            zq = torch.empty((m, 8192), dtype=torch.int8, device="cuda")
            zs = torch.empty((m, 1), dtype=torch.float32, device="cuda")

            # Verify bit-exact parity for SK=2 and SK=4!
            lib.run_inq(torch.cuda.current_stream().cuda_stream, x.data_ptr(), xq.data_ptr(), xs.data_ptr(), m)
            for kid in [1, 2]:
                lib.run_woa_test(torch.cuda.current_stream().cuda_stream, kid, xq.data_ptr(), ws[0].data_ptr(), xs.data_ptr(), wss[0].data_ptr(), part.data_ptr(), zq.data_ptr(), zs.data_ptr(), m)
                if m <= 48:
                    rzq, rzs = ref_mod.grouped_projection_quantized(x, ws[0], wss[0])
                    assert torch.equal(zq, rzq), f"zq mismatch M={m} kid={kid}"
                    assert torch.equal(zs, rzs), f"zs mismatch M={m} kid={kid}"

            idx = [0]
            ms_inq = bench(lambda: lib.run_inq(torch.cuda.current_stream().cuda_stream, x.data_ptr(), xq.data_ptr(), xs.data_ptr(), m))
            def r_k0():
                i = idx[0] % 4; idx[0] += 1
                lib.run_woa_test(torch.cuda.current_stream().cuda_stream, 0, xq.data_ptr(), ws[i].data_ptr(), xs.data_ptr(), wss[i].data_ptr(), zb.data_ptr(), zq.data_ptr(), zs.data_ptr(), m)
            def r_k1():
                i = idx[0] % 4; idx[0] += 1
                lib.run_inq(torch.cuda.current_stream().cuda_stream, x.data_ptr(), xq.data_ptr(), xs.data_ptr(), m)
                lib.run_woa_test(torch.cuda.current_stream().cuda_stream, 1, xq.data_ptr(), ws[i].data_ptr(), xs.data_ptr(), wss[i].data_ptr(), part.data_ptr(), zq.data_ptr(), zs.data_ptr(), m)
            def r_k2():
                i = idx[0] % 4; idx[0] += 1
                lib.run_inq(torch.cuda.current_stream().cuda_stream, x.data_ptr(), xq.data_ptr(), xs.data_ptr(), m)
                lib.run_woa_test(torch.cuda.current_stream().cuda_stream, 2, xq.data_ptr(), ws[i].data_ptr(), xs.data_ptr(), wss[i].data_ptr(), part.data_ptr(), zq.data_ptr(), zs.data_ptr(), m)
            ms_k0 = bench(r_k0)
            ms_k1 = bench(r_k1)
            ms_k2 = bench(r_k2)
            print(f"M={m:2d} | in_q={ms_inq:.3f}ms ({ms_inq*25:.2f}us) | gemm_sk1={ms_k0:.3f}ms ({ms_k0*25:.2f}us) | E2E_sk2={ms_k1:.3f}ms ({ms_k1*25:.2f}us) | E2E_sk4={ms_k2:.3f}ms ({ms_k2*25:.2f}us)")

        print("\n=== Router Eager vs Graph Stream Priority Test (TRA-121 Triton) ===")
        r_ws = [torch.randn((384, 5120), dtype=torch.bfloat16, device="cuda") for _ in range(8)]
        ws_up = [torch.randint(-64, 64, (4608, 5120), dtype=torch.int8, device="cuda") for _ in range(4)]
        sw_up = torch.ones((4608, 1), dtype=torch.float32, device="cuda")
        ws_dn = [torch.randint(-64, 64, (5120, 2304), dtype=torch.int8, device="cuda") for _ in range(4)]
        sw_dn = torch.ones((5120, 1), dtype=torch.float32, device="cuda")

        m = 24
        a_r = torch.randn((m, 5120), dtype=torch.bfloat16, device="cuda")
        a_mlp = torch.randint(-64, 64, (m, 5120), dtype=torch.int8, device="cuda")
        sa_mlp = torch.ones((m, 1), dtype=torch.float32, device="cuda")
        q_act = torch.empty((m, 2304), dtype=torch.int8, device="cuda")
        qs_act = torch.empty((m, 1), dtype=torch.float32, device="cuda")

        aux_s = torch.cuda.Stream(priority=0)
        m_p0 = torch.cuda.Stream(priority=0)
        m_p1 = torch.cuda.Stream(priority=-1)
        print("aux prio:", aux_s.priority, "p0 prio:", m_p0.priority, "p-1 prio:", m_p1.priority)

        # Warmup
        with torch.cuda.stream(aux_s):
            for _ in range(3):
                up = try_scaled_mm(a_mlp, ws_up[0], sa_mlp, sw_up)
                lightop_fuse(up, 10.0, output=q_act, scales=qs_act)
                _ = try_scaled_mm(q_act, ws_dn[0], qs_act, sw_dn)
        with torch.cuda.stream(m_p0):
            for _ in range(3): r_mod.project(a_r, r_ws[0])
        torch.cuda.synchronize()

        g_aux_head = torch.cuda.CUDAGraph()
        with torch.cuda.stream(aux_s):
            with torch.cuda.graph(g_aux_head, stream=aux_s):
                for l in range(40):
                    idx = l % 4
                    up = try_scaled_mm(a_mlp, ws_up[idx], sa_mlp, sw_up)
                    lightop_fuse(up, 10.0, output=q_act, scales=qs_act)
                    _ = try_scaled_mm(q_act, ws_dn[idx], qs_act, sw_dn)
        g_aux160 = torch.cuda.CUDAGraph()
        with torch.cuda.stream(aux_s):
            with torch.cuda.graph(g_aux160, stream=aux_s):
                for l in range(160):
                    idx = l % 4
                    up = try_scaled_mm(a_mlp, ws_up[idx], sa_mlp, sw_up)
                    lightop_fuse(up, 10.0, output=q_act, scales=qs_act)
                    _ = try_scaled_mm(q_act, ws_dn[idx], qs_act, sw_dn)
        torch.cuda.synchronize()

        for tag, ms in [("p0", m_p0), ("p-1", m_p1)]:
            g_r = torch.cuda.CUDAGraph()
            with torch.cuda.stream(ms):
                with torch.cuda.graph(g_r, stream=ms):
                    for l in range(40): r_mod.project(a_r, r_ws[l % 8])
            ev_t0 = torch.cuda.Event(enable_timing=True)
            ev_act = torch.cuda.Event(enable_timing=True)
            ev_done = torch.cuda.Event(enable_timing=True)
            rs = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
            re = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
            samples = []
            for _ in range(8):
                torch.cuda.synchronize()
                with torch.cuda.stream(ms): ev_t0.record(ms)
                with torch.cuda.stream(aux_s):
                    aux_s.wait_event(ev_t0); g_aux_head.replay(); ev_act.record(aux_s); g_aux160.replay(); ev_done.record(aux_s)
                with torch.cuda.stream(ms):
                    ms.wait_event(ev_act)
                    for k in range(5): rs[k].record(ms); g_r.replay(); re[k].record(ms)
                    ms.wait_event(ev_done)
                torch.cuda.synchronize()
                r_avg = sum(rs[k].elapsed_time(re[k]) for k in range(5)) / 5.0
                samples.append((r_avg, ev_act.elapsed_time(ev_done)))
            samples.sort()
            print(f"TRA-121 Triton {tag:3s} (Graph): RouterConc={samples[4][0]:.3f}ms ({samples[4][0]*25:.2f}us) | AuxConc={samples[4][1]:.3f}ms")

            # Also test EAGER 40L Router on ms vs g_aux160!
            samples_e = []
            for _ in range(4):
                torch.cuda.synchronize()
                with torch.cuda.stream(ms): ev_t0.record(ms)
                with torch.cuda.stream(aux_s):
                    aux_s.wait_event(ev_t0); g_aux_head.replay(); ev_act.record(aux_s); g_aux160.replay(); ev_done.record(aux_s)
                with torch.cuda.stream(ms):
                    ms.wait_event(ev_act)
                    rs[0].record(ms)
                    for l in range(40): r_mod.project(a_r, r_ws[l % 8])
                    re[0].record(ms)
                    ms.wait_event(ev_done)
                torch.cuda.synchronize()
                samples_e.append((rs[0].elapsed_time(re[0]), ev_act.elapsed_time(ev_done)))
            samples_e.sort()
            print(f"TRA-121 Triton {tag:3s} (Eager): RouterConc={samples_e[2][0]:.3f}ms ({samples_e[2][0]*25:.2f}us) | AuxConc={samples_e[2][1]:.3f}ms")

if __name__ == "__main__":
    main()
