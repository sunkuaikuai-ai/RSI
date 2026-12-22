#!/usr/bin/env python3
"""Probe v3:
1) WO-A: K128 (<=68 VGPRs, Occ>=2/3, 0 spills!) & MaskCopy+InvRoPE+InQuant timing across M=1..64
2) Router Contention:
   - R0: TRA-121 Triton baseline
   - R1: 1-warp (64th), 0-LDS, <=40 VGPR, bload_x2, self-resetting Split-K (grid=(24, 5/8)=120/192 CTAs)
   - R2: 1-warp (64th), 0-LDS, atomicAdd FP32 + hipMemsetAsync
   - R3: 1-warp (64th), 128B LDS (0 __syncthreads()!), self-resetting Split-K (grid=(24, 5)=120 CTAs)
   - R4: hipExtStreamCreateWithCUMask probe!
"""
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
using u32x2 = vec_t<uint32_t, 2>;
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
template <bool SLC>
__device__ __forceinline__ u32x2 bload_x2(u32x4 rsrc, int s_off, int v_off) {
    u32x2 dst;
    if constexpr (SLC) asm volatile("buffer_load_dwordx2 %0, %1, %2, %3 offen offset:0 slc\n" : "=v"(dst) : "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
    else asm volatile("buffer_load_dwordx2 %0, %1, %2, %3 offen offset:0\n" : "=v"(dst) : "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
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
__device__ __forceinline__ int rd_nobc_128(int r, int c_orig, int sub8) {
    return r * 128 + (c_orig ^ (r & 7)) * 16 + (sub8 ^ (((r >> 3) & 1) * 8));
}
__device__ __forceinline__ int rd_nobc_256(int r, int c_orig, int sub8) {
    return r * 256 + (c_orig ^ (r & 7)) * 16 + (sub8 ^ ((((r >> 3) ^ (r & 1)) & 1) * 8));
}
__device__ __forceinline__ u32x4 swap64_if(u32x4 v, int flg) {
    return flg ? u32x4{v[2], v[3], v[0], v[1]} : v;
}
__device__ __forceinline__ void wait_vmcnt0() {
    asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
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

__global__ __launch_bounds__(512)
void woa_out_quant_bf16_k(const uint16_t* __restrict__ ZB, int8_t* __restrict__ ZQ, float* __restrict__ ZS) {
    const int m = blockIdx.x, tid = threadIdx.x, col = tid * 16;
    const uint16_t* zp = ZB + static_cast<int64_t>(m) * 8192 + col;
    const float4 v0 = load_bf16x4_f32(zp), v1 = load_bf16x4_f32(zp + 4);
    const float4 v2 = load_bf16x4_f32(zp + 8), v3 = load_bf16x4_f32(zp + 12);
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
    *reinterpret_cast<u32x4*>(ZQ + static_cast<int64_t>(m) * 8192 + col) = out_q;
}

// K_STEP = 128 bytes! BN=64, 4 warps (256 th): 32 rows/iter -> W_LOAD_ITERS=2, A_LOAD_ITERS<=2 -> ~16 prefetch VGPRs!
template <int M_TILES, int MIN_WG>
__global__ __launch_bounds__(256, MIN_WG)
void woa_k128_kernel(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ W,
    const float* __restrict__ SA,
    const float* __restrict__ SW,
    uint16_t* __restrict__ Out,
    int M, int G, int N_g, int K
) {
    constexpr int BM = M_TILES * 16;
    constexpr int BN = 64;
    constexpr int BLK_TH = 256;
    constexpr int W_ROWS_PER_ITER = 32; // 256 / 8
    constexpr int W_LOAD_ITERS = 2;     // 64 / 32
    constexpr int A_LOAD_ITERS = (BM + W_ROWS_PER_ITER - 1) / W_ROWS_PER_ITER;

    const int tid = threadIdx.x;
    const int wn = __builtin_hcu_readfirstlane(tid >> 6);
    const int lane = tid & 63, lane_id = lane & 15, kgrp = lane >> 4;
    const int cta_n0 = blockIdx.x * BN;
    const int grp = blockIdx.y;
    const int valid_m = min(BM, M);

    const int a_stride = G * K;
    const int8_t* A_mg = A + static_cast<int64_t>(grp) * K;
    const int8_t* W_gn = W + (static_cast<int64_t>(grp) * N_g + cta_n0) * K;

    __shared__ struct {
        alignas(16) int8_t w[BN * 128];
        alignas(16) int8_t a[BM * 128];
    } s;

    i32x4 acc[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) acc[mt] = {0, 0, 0, 0};

    const int r_lane = tid >> 3, c_lane = tid & 7; // 32 rows x 8 cols (128B!)
    const u32x4 rsrc_w = make_rsrc_bound(W_gn, static_cast<uint32_t>(BN) * K);
    const u32x4 rsrc_a = make_rsrc_bound(A_mg, static_cast<uint32_t>((valid_m - 1) * a_stride + K));

    const int row_k_step = W_ROWS_PER_ITER * K, a_row_step = W_ROWS_PER_ITER * a_stride;
    const int w_voff0 = r_lane * K + c_lane * 16, a_voff0 = r_lane * a_stride + c_lane * 16;
    const int lds_off0 = r_lane * 128 + (c_lane ^ (r_lane & 7)) * 16;
    const int row_lds_step = W_ROWS_PER_ITER * 128; // 4096 bytes -> (r+32) & 7 == r & 7, ((r+32)>>3)&1 == (r>>3)&1!
    const int wr_flg = (r_lane >> 3) & 1;
    const int a_rd_row0 = lane_id, w_rd_row0 = wn * 16 + lane_id;
    const int sub8 = (kgrp & 1) * 8;

    u32x4 ar[A_LOAD_ITERS], wr[W_LOAD_ITERS];

    #pragma unroll
    for (int i = 0; i < A_LOAD_ITERS; ++i)
        if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM)
            ar[i] = bload_x4<false>(rsrc_a, i * a_row_step, a_voff0);
    #pragma unroll
    for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<true>(rsrc_w, i * row_k_step, w_voff0);
    wait_vmcnt0();
    #pragma unroll
    for (int i = 0; i < A_LOAD_ITERS; ++i)
        if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM)
            *reinterpret_cast<u32x4*>(&s.a[lds_off0 + i * row_lds_step]) = swap64_if(ar[i], wr_flg);
    #pragma unroll
    for (int i = 0; i < W_LOAD_ITERS; ++i)
        *reinterpret_cast<u32x4*>(&s.w[lds_off0 + i * row_lds_step]) = swap64_if(wr[i], wr_flg);
    __syncthreads();

    const int num_k = K >> 7; // 32
    for (int k_idx = 1; k_idx < num_k; ++k_idx) {
        int s_k = k_idx * 128;
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM)
                ar[i] = bload_x4<false>(rsrc_a, s_k + i * a_row_step, a_voff0);
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<true>(rsrc_w, s_k + i * row_k_step, w_voff0);

        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            i32x2 af[M_TILES][2];
            i32x2 wf[2];
            #pragma unroll
            for (int k0 = 0; k0 < 2; ++k0) {
                int c_orig = ((g * 2 + k0) << 1) + (kgrp >> 1);
                int a_base = rd_nobc_128(a_rd_row0, c_orig, sub8);
                int w_base = rd_nobc_128(w_rd_row0, c_orig, sub8);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt)
                    af[mt][k0] = *reinterpret_cast<const i32x2*>(&s.a[a_base + mt * 2048]);
                wf[k0] = *reinterpret_cast<const i32x2*>(&s.w[w_base]);
            }
            #pragma unroll
            for (int k0 = 0; k0 < 2; ++k0)
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt)
                    acc[mt] = HCU_MMAC_I8(wf[k0], af[mt][k0], acc[mt]);
        }
        __syncthreads();
        wait_vmcnt0();
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM)
                *reinterpret_cast<u32x4*>(&s.a[lds_off0 + i * row_lds_step]) = swap64_if(ar[i], wr_flg);
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i)
            *reinterpret_cast<u32x4*>(&s.w[lds_off0 + i * row_lds_step]) = swap64_if(wr[i], wr_flg);
        __syncthreads();
    }
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        i32x2 af[M_TILES][2];
        i32x2 wf[2];
        #pragma unroll
        for (int k0 = 0; k0 < 2; ++k0) {
            int c_orig = ((g * 2 + k0) << 1) + (kgrp >> 1);
            int a_base = rd_nobc_128(a_rd_row0, c_orig, sub8);
            int w_base = rd_nobc_128(w_rd_row0, c_orig, sub8);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                af[mt][k0] = *reinterpret_cast<const i32x2*>(&s.a[a_base + mt * 2048]);
            wf[k0] = *reinterpret_cast<const i32x2*>(&s.w[w_base]);
        }
        #pragma unroll
        for (int k0 = 0; k0 < 2; ++k0)
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                acc[mt] = HCU_MMAC_I8(wf[k0], af[mt][k0], acc[mt]);
    }

    __syncthreads();
    uint16_t* s_out = reinterpret_cast<uint16_t*>(s.w);
    uint16_t* Out_mg = Out + grp * N_g;
    const float* SA_m = SA + grp;
    const float* SW_gn = SW + grp * N_g + cta_n0;
    int ln = wn * 16 + lane_id;
    float sw_val = SW_gn[ln];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int m_local = mt * 16 + kgrp + r * 4;
            if (m_local < valid_m)
                s_out[m_local * BN + ln] = f32_to_bf16_u16((static_cast<float>(acc[mt][r]) * SA_m[m_local * G]) * sw_val);
        }
    __syncthreads();
    constexpr int TH_PER_ROW = BN / 8, ROWS_PER_STEP = BLK_TH / TH_PER_ROW;
    const int rb = tid / TH_PER_ROW, c8 = (tid % TH_PER_ROW) * 8;
    if (tid < ROWS_PER_STEP * TH_PER_ROW) {
        for (int r = rb; r < valid_m; r += ROWS_PER_STEP)
            *reinterpret_cast<u32x4*>(&Out_mg[static_cast<int64_t>(r) * (G * N_g) + cta_n0 + c8]) =
                *reinterpret_cast<const u32x4*>(&s_out[r * BN + c8]);
    }
}

// =========================================================================
// ROUTER CONTENTION EXPERIMENTS (1-Warp Zero-LDS & 1-Warp Micro-LDS!)
// =========================================================================
// R1: 1-warp (64 threads), 0-LDS, direct bload_x2 (8B = bf16x4) -> MMAC_BF16!
// grid = (24, SPLIT_K). Self-resetting last-CTA reduce!
template <int M_TILES, int SPLIT_K>
__global__ __launch_bounds__(64)
void router_1w_0lds_sk_kernel(
    const int16_t* __restrict__ A,
    const int16_t* __restrict__ W,
    float* __restrict__ Partials, // [SPLIT_K, M, N]
    int* __restrict__ Done,       // [24] zeroed
    float* __restrict__ Out,      // [M, N]
    int M, int N, int K
) {
    const int lane = threadIdx.x;
    const int lane_id = lane & 15, kgrp = lane >> 4;
    const int nb = blockIdx.x;
    const int sk = blockIdx.y;
    const int cta_n0 = nb * 16;
    const int valid_m = min(M_TILES * 16, M);

    const int k_total_16 = K >> 4; // 320
    const int k16_per_sk = k_total_16 / SPLIT_K;
    const int k16_start = sk * k16_per_sk;
    const int k_off_b = k16_start * 16 * 2;

    const int stride_k_b = K * 2;
    const u32x4 rsrc_a = make_rsrc_bound(A, static_cast<uint32_t>(M) * stride_k_b);
    const u32x4 rsrc_w = make_rsrc_bound(W + static_cast<int64_t>(cta_n0) * K, static_cast<uint32_t>(16) * stride_k_b);

    const int a_voff = lane_id * stride_k_b + kgrp * 8;
    const int w_voff = lane_id * stride_k_b + kgrp * 8;

    f32x4 acc[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) acc[mt] = {0.0f, 0.0f, 0.0f, 0.0f};

    // Unroll 2x K=16 -> K=32 BF16 per loop iter with prefetch!
    u32x2 a_pf[M_TILES], w_pf;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        a_pf[mt] = bload_x2<false>(rsrc_a, k_off_b + mt * 16 * stride_k_b, a_voff);
    }
    w_pf = bload_x2<true>(rsrc_w, k_off_b, w_voff);

    for (int k16 = 1; k16 < k16_per_sk; ++k16) {
        wait_vmcnt0();
        u32x2 a_cur[M_TILES], w_cur = w_pf;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) a_cur[mt] = a_pf[mt];

        int sk_off = k_off_b + k16 * 32;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            a_pf[mt] = bload_x2<false>(rsrc_a, sk_off + mt * 16 * stride_k_b, a_voff);
        }
        w_pf = bload_x2<true>(rsrc_w, sk_off, w_voff);

        bf16x4 wb;
        __builtin_memcpy(&wb, &w_cur, 8);
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            bf16x4 ab;
            __builtin_memcpy(&ab, &a_cur[mt], 8);
            acc[mt] = HCU_MMAC_BF16(wb, ab, acc[mt]);
        }
    }
    wait_vmcnt0();
    {
        bf16x4 wb;
        __builtin_memcpy(&wb, &w_pf, 8);
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            bf16x4 ab;
            __builtin_memcpy(&ab, &a_pf[mt], 8);
            acc[mt] = HCU_MMAC_BF16(wb, ab, acc[mt]);
        }
    }

    const int64_t plane = static_cast<int64_t>(M) * N;
    float* P_base = Partials + static_cast<int64_t>(sk) * plane + cta_n0;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int m_local = mt * 16 + kgrp + r * 4;
            if (m_local < valid_m)
                __hip_atomic_store(&P_base[static_cast<int64_t>(m_local) * N + lane_id], acc[mt][r], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
    __threadfence();
    int prev = 0;
    if (lane == 0) prev = __hip_atomic_fetch_add(&Done[nb], 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    prev = __shfl(prev, 0, 64);
    if (prev == SPLIT_K - 1) {
        if (lane == 0) Done[nb] = 0;
        const int tot_el = M * 16;
        for (int idx = lane; idx < tot_el; idx += 64) {
            int mr = idx >> 4, nc = idx & 15;
            int64_t off = static_cast<int64_t>(mr) * N + cta_n0 + nc;
            float sum = 0.0f;
            #pragma unroll
            for (int s = 0; s < SPLIT_K; ++s)
                sum += __hip_atomic_load(&Partials[static_cast<int64_t>(s) * plane + off], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            Out[off] = sum;
        }
    }
}

// R2: Same 1-warp 0-LDS, directly atomicAdd into zeroed Out!
template <int M_TILES, int SPLIT_K>
__global__ __launch_bounds__(64)
void router_1w_0lds_atomic_kernel(
    const int16_t* __restrict__ A,
    const int16_t* __restrict__ W,
    float* __restrict__ Out,
    int M, int N, int K
) {
    const int lane = threadIdx.x;
    const int lane_id = lane & 15, kgrp = lane >> 4;
    const int cta_n0 = blockIdx.x * 16;
    const int sk = blockIdx.y;
    const int valid_m = min(M_TILES * 16, M);

    const int k_total_16 = K >> 4;
    const int k16_per_sk = k_total_16 / SPLIT_K;
    const int k_off_b = sk * k16_per_sk * 32;
    const int stride_k_b = K * 2;
    const u32x4 rsrc_a = make_rsrc_bound(A, static_cast<uint32_t>(M) * stride_k_b);
    const u32x4 rsrc_w = make_rsrc_bound(W + static_cast<int64_t>(cta_n0) * K, static_cast<uint32_t>(16) * stride_k_b);
    const int voff = lane_id * stride_k_b + kgrp * 8;

    f32x4 acc[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) acc[mt] = {0.0f, 0.0f, 0.0f, 0.0f};

    u32x2 a_pf[M_TILES], w_pf;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        a_pf[mt] = bload_x2<false>(rsrc_a, k_off_b + mt * 16 * stride_k_b, voff);
    }
    w_pf = bload_x2<true>(rsrc_w, k_off_b, voff);

    for (int k16 = 1; k16 < k16_per_sk; ++k16) {
        wait_vmcnt0();
        u32x2 a_cur[M_TILES], w_cur = w_pf;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) a_cur[mt] = a_pf[mt];

        int sk_off = k_off_b + k16 * 32;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            a_pf[mt] = bload_x2<false>(rsrc_a, sk_off + mt * 16 * stride_k_b, voff);
        }
        w_pf = bload_x2<true>(rsrc_w, sk_off, voff);

        bf16x4 wb; __builtin_memcpy(&wb, &w_cur, 8);
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            bf16x4 ab; __builtin_memcpy(&ab, &a_cur[mt], 8);
            acc[mt] = HCU_MMAC_BF16(wb, ab, acc[mt]);
        }
    }
    wait_vmcnt0();
    {
        bf16x4 wb; __builtin_memcpy(&wb, &w_pf, 8);
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            bf16x4 ab; __builtin_memcpy(&ab, &a_pf[mt], 8);
            acc[mt] = HCU_MMAC_BF16(wb, ab, acc[mt]);
        }
    }

    float* Out_n = Out + cta_n0 + lane_id;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int m_local = mt * 16 + kgrp + r * 4;
            if (m_local < valid_m)
                atomicAdd(&Out_n[static_cast<int64_t>(m_local) * N], acc[mt][r]);
        }
    }
}

// R3: 1-warp (64th), tiny LDS (6KB max, 0 __syncthreads()!), bload_x4 (16B!) -> K=64 BF16/iter!
template <int M_TILES, int SPLIT_K>
__global__ __launch_bounds__(64)
void router_1w_lds128_sk_kernel(
    const int16_t* __restrict__ A,
    const int16_t* __restrict__ W,
    float* __restrict__ Partials,
    int* __restrict__ Done,
    float* __restrict__ Out,
    int M, int N, int K
) {
    constexpr int BM = M_TILES * 16;
    const int lane = threadIdx.x;
    const int lane_id = lane & 15, kgrp = lane >> 4;
    const int nb = blockIdx.x, sk = blockIdx.y;
    const int cta_n0 = nb * 16, valid_m = min(BM, M);

    const int k_total_64 = K >> 6; // 80
    const int k64_per_sk = k_total_64 / SPLIT_K;
    const int k_off_b = sk * k64_per_sk * 128;

    __shared__ struct {
        alignas(16) int8_t w[16 * 128];
        alignas(16) int8_t a[BM * 128];
    } s;

    const int stride_k_b = K * 2;
    const u32x4 rsrc_a = make_rsrc_bound(A, static_cast<uint32_t>(M) * stride_k_b);
    const u32x4 rsrc_w = make_rsrc_bound(W + static_cast<int64_t>(cta_n0) * K, static_cast<uint32_t>(16) * stride_k_b);

    // 64 threads = 8 rows x 8 cols (128B per row!). 16 rows = 2 iters of 8!
    const int r_lane = lane >> 3, c_lane = lane & 7;
    const int lds_off0 = r_lane * 128 + (c_lane ^ (r_lane & 7)) * 16;
    const int wr_flg0 = (r_lane >> 3) & 1; // 0 for rows 0..7!
    const int wr_flg1 = ((r_lane + 8) >> 3) & 1; // 1 for rows 8..15!
    const int voff0 = r_lane * stride_k_b + c_lane * 16;
    const int sub8 = (kgrp & 1) * 8;

    f32x4 acc[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) acc[mt] = {0.0f, 0.0f, 0.0f, 0.0f};

    u32x4 ar[M_TILES * 2], wr[2];
    auto issue = [&](int s_b) __attribute__((always_inline)) {
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int rm = mt * 16;
            ar[mt * 2]     = bload_x4<false>(rsrc_a, s_b + rm * stride_k_b, voff0);
            ar[mt * 2 + 1] = bload_x4<false>(rsrc_a, s_b + (rm + 8) * stride_k_b, voff0);
        }
        wr[0] = bload_x4<true>(rsrc_w, s_b, voff0);
        wr[1] = bload_x4<true>(rsrc_w, s_b + 8 * stride_k_b, voff0);
    };
    auto store = [&]() __attribute__((always_inline)) {
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int rm = mt * 16;
            *reinterpret_cast<u32x4*>(&s.a[rm * 128 + lds_off0]) = swap64_if(ar[mt * 2], 0);
            *reinterpret_cast<u32x4*>(&s.a[(rm + 8) * 128 + lds_off0]) = swap64_if(ar[mt * 2 + 1], 1);
        }
        *reinterpret_cast<u32x4*>(&s.w[lds_off0]) = swap64_if(wr[0], 0);
        *reinterpret_cast<u32x4*>(&s.w[8 * 128 + lds_off0]) = swap64_if(wr[1], 1);
        asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
    };
    auto comp = [&]() __attribute__((always_inline)) {
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            #pragma unroll
            for (int k0 = 0; k0 < 2; ++k0) {
                int c_orig = ((g * 2 + k0) << 1) + (kgrp >> 1);
                i32x2 w_raw = *reinterpret_cast<const i32x2*>(&s.w[rd_nobc_128(lane_id, c_orig, sub8)]);
                bf16x4 wb; __builtin_memcpy(&wb, &w_raw, 8);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    i32x2 a_raw = *reinterpret_cast<const i32x2*>(&s.a[mt * 2048 + rd_nobc_128(lane_id, c_orig, sub8)]);
                    bf16x4 ab; __builtin_memcpy(&ab, &a_raw, 8);
                    acc[mt] = HCU_MMAC_BF16(wb, ab, acc[mt]);
                }
            }
        }
    };

    issue(k_off_b);
    wait_vmcnt0();
    store();
    for (int k64 = 1; k64 < k64_per_sk; ++k64) {
        issue(k_off_b + k64 * 128);
        comp();
        wait_vmcnt0();
        store();
    }
    comp();

    const int64_t plane = static_cast<int64_t>(M) * N;
    float* P_base = Partials + static_cast<int64_t>(sk) * plane + cta_n0;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int m_local = mt * 16 + kgrp + r * 4;
            if (m_local < valid_m)
                __hip_atomic_store(&P_base[static_cast<int64_t>(m_local) * N + lane_id], acc[mt][r], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
    __threadfence();
    int prev = 0;
    if (lane == 0) prev = __hip_atomic_fetch_add(&Done[nb], 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    prev = __shfl(prev, 0, 64);
    if (prev == SPLIT_K - 1) {
        if (lane == 0) Done[nb] = 0;
        const int tot_el = M * 16;
        for (int idx = lane; idx < tot_el; idx += 64) {
            int mr = idx >> 4, nc = idx & 15;
            int64_t off = static_cast<int64_t>(mr) * N + cta_n0 + nc;
            float sum = 0.0f;
            #pragma unroll
            for (int s = 0; s < SPLIT_K; ++s)
                sum += __hip_atomic_load(&Partials[static_cast<int64_t>(s) * plane + off], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            Out[off] = sum;
        }
    }
}

extern "C" int run_woa_k128(
    hipStream_t s, const void* X, void* XQ, const void* W, void* XS, const void* SW,
    void* ZB, void* ZQ, void* ZS, int M
) {
    const int G = 8, N_g = 1024, K = 4096;
    hipLaunchKernelGGL(woa_in_quant_k, dim3(M, 8), dim3(256), 0, s, (const uint16_t*)X, (int8_t*)XQ, (float*)XS);
    if (M <= 16) hipLaunchKernelGGL((woa_k128_kernel<1, 4>), dim3(16, 8), dim3(256), 0, s, (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, (uint16_t*)ZB, M, G, N_g, K);
    else if (M <= 32) hipLaunchKernelGGL((woa_k128_kernel<2, 3>), dim3(16, 8), dim3(256), 0, s, (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, (uint16_t*)ZB, M, G, N_g, K);
    else if (M <= 48) hipLaunchKernelGGL((woa_k128_kernel<3, 2>), dim3(16, 8), dim3(256), 0, s, (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, (uint16_t*)ZB, M, G, N_g, K);
    else hipLaunchKernelGGL((woa_k128_kernel<4, 2>), dim3(16, 8), dim3(256), 0, s, (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, (uint16_t*)ZB, M, G, N_g, K);
    hipLaunchKernelGGL(woa_out_quant_bf16_k, dim3(M), dim3(512), 0, s, (const uint16_t*)ZB, (int8_t*)ZQ, (float*)ZS);
    return 0;
}

extern "C" int run_r_v3(hipStream_t s, int kid, const void* A, const void* W, void* Part, void* Done, void* Out, int M) {
    const int N = 384, K = 5120;
    if (kid == 0) { // R1: 0-LDS SPLIT_K=5 (120 CTAs)
        if (M <= 16) hipLaunchKernelGGL((router_1w_0lds_sk_kernel<1, 5>), dim3(24, 5), dim3(64), 0, s, (const int16_t*)A, (const int16_t*)W, (float*)Part, (int*)Done, (float*)Out, M, N, K);
        else if (M <= 32) hipLaunchKernelGGL((router_1w_0lds_sk_kernel<2, 5>), dim3(24, 5), dim3(64), 0, s, (const int16_t*)A, (const int16_t*)W, (float*)Part, (int*)Done, (float*)Out, M, N, K);
        else hipLaunchKernelGGL((router_1w_0lds_sk_kernel<3, 5>), dim3(24, 5), dim3(64), 0, s, (const int16_t*)A, (const int16_t*)W, (float*)Part, (int*)Done, (float*)Out, M, N, K);
    } else if (kid == 1) { // R1: 0-LDS SPLIT_K=8 (192 CTAs)
        if (M <= 16) hipLaunchKernelGGL((router_1w_0lds_sk_kernel<1, 8>), dim3(24, 8), dim3(64), 0, s, (const int16_t*)A, (const int16_t*)W, (float*)Part, (int*)Done, (float*)Out, M, N, K);
        else if (M <= 32) hipLaunchKernelGGL((router_1w_0lds_sk_kernel<2, 8>), dim3(24, 8), dim3(64), 0, s, (const int16_t*)A, (const int16_t*)W, (float*)Part, (int*)Done, (float*)Out, M, N, K);
        else hipLaunchKernelGGL((router_1w_0lds_sk_kernel<3, 8>), dim3(24, 8), dim3(64), 0, s, (const int16_t*)A, (const int16_t*)W, (float*)Part, (int*)Done, (float*)Out, M, N, K);
    } else if (kid == 2) { // R2: 0-LDS atomicAdd SPLIT_K=8 + memset
        (void)hipMemsetAsync(Out, 0, static_cast<size_t>(M) * N * sizeof(float), s);
        if (M <= 16) hipLaunchKernelGGL((router_1w_0lds_atomic_kernel<1, 8>), dim3(24, 8), dim3(64), 0, s, (const int16_t*)A, (const int16_t*)W, (float*)Out, M, N, K);
        else if (M <= 32) hipLaunchKernelGGL((router_1w_0lds_atomic_kernel<2, 8>), dim3(24, 8), dim3(64), 0, s, (const int16_t*)A, (const int16_t*)W, (float*)Out, M, N, K);
        else hipLaunchKernelGGL((router_1w_0lds_atomic_kernel<3, 8>), dim3(24, 8), dim3(64), 0, s, (const int16_t*)A, (const int16_t*)W, (float*)Out, M, N, K);
    } else if (kid == 3) { // R3: 1w micro-LDS SPLIT_K=5 (120 CTAs)
        if (M <= 16) hipLaunchKernelGGL((router_1w_lds128_sk_kernel<1, 5>), dim3(24, 5), dim3(64), 0, s, (const int16_t*)A, (const int16_t*)W, (float*)Part, (int*)Done, (float*)Out, M, N, K);
        else if (M <= 32) hipLaunchKernelGGL((router_1w_lds128_sk_kernel<2, 5>), dim3(24, 5), dim3(64), 0, s, (const int16_t*)A, (const int16_t*)W, (float*)Part, (int*)Done, (float*)Out, M, N, K);
        else hipLaunchKernelGGL((router_1w_lds128_sk_kernel<3, 5>), dim3(24, 5), dim3(64), 0, s, (const int16_t*)A, (const int16_t*)W, (float*)Part, (int*)Done, (float*)Out, M, N, K);
    } else if (kid == 4) { // R3: 1w micro-LDS SPLIT_K=8 (192 CTAs)
        if (M <= 16) hipLaunchKernelGGL((router_1w_lds128_sk_kernel<1, 8>), dim3(24, 8), dim3(64), 0, s, (const int16_t*)A, (const int16_t*)W, (float*)Part, (int*)Done, (float*)Out, M, N, K);
        else if (M <= 32) hipLaunchKernelGGL((router_1w_lds128_sk_kernel<2, 8>), dim3(24, 8), dim3(64), 0, s, (const int16_t*)A, (const int16_t*)W, (float*)Part, (int*)Done, (float*)Out, M, N, K);
        else hipLaunchKernelGGL((router_1w_lds128_sk_kernel<3, 8>), dim3(24, 8), dim3(64), 0, s, (const int16_t*)A, (const int16_t*)W, (float*)Part, (int*)Done, (float*)Out, M, N, K);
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

@torch.inference_mode()
def main():
    import sys
    sys.path.insert(0, LANE + "/adapter-das")
    from hcu_adapter.kernels import dsv41_grouped_int8_triton as ref_mod
    from hcu_adapter.kernels import router_stagger_triton as r_mod
    from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm
    lightop_fuse = import_module("lightop").fuse_silu_mul_clamp_quant

    with tempfile.TemporaryDirectory() as d:
        src = d + "/pb3.hip"; so = d + "/pb3.so"
        open(src, "w").write(HIP_SRC)
        p = subprocess.run(["/opt/dtk/bin/hipcc", "-std=c++17", "-O3", "-shared", "-fPIC",
                            "--offload-arch=gfx938", "-mcode-object-version=6", "-Wno-return-type-void-func",
                            "-Rpass-analysis=kernel-resource-usage", src, "-o", so], capture_output=True, text=True)
        print("Compile rc:", p.returncode)
        if p.returncode != 0:
            print(p.stderr[:1500]); return
        for l in p.stderr.splitlines():
            if "Function Name:" in l or "VGPRs" in l or "ScratchSize" in l or "Occupancy" in l:
                print(l)
        lib = ctypes.CDLL(so)
        lib.run_woa_k128.argtypes = [ctypes.c_void_p]*9 + [ctypes.c_int]
        lib.run_r_v3.argtypes = [ctypes.c_void_p, ctypes.c_int] + [ctypes.c_void_p]*5 + [ctypes.c_int]

        # Check hipExtStreamCreateWithCUMask symbol in libamdhip64
        try:
            hip_rt = ctypes.CDLL("libamdhip64.so")
            print("hipExtStreamCreateWithCUMask exists:", hasattr(hip_rt, "hipExtStreamCreateWithCUMask"))
        except Exception as e:
            print("libamdhip64 err:", e)

        ws = [torch.randint(-128, 128, (8192, 4096), dtype=torch.int8, device="cuda") for _ in range(4)]
        wss = [torch.rand((8192, 1), dtype=torch.float32, device="cuda") * 0.02 + 0.001 for _ in range(4)]
        print("\n=== WO-A K128 E2E Quantized (skipped) ===")
        for m in []:
            x = torch.randn((m, 8, 4096), dtype=torch.bfloat16, device="cuda")
            xq = torch.empty((m * 8, 4096), dtype=torch.int8, device="cuda")
            xs = torch.empty((m * 8,), dtype=torch.float32, device="cuda")
            zb = torch.empty((m, 8, 1024), dtype=torch.bfloat16, device="cuda")
            zq = torch.empty((m, 8192), dtype=torch.int8, device="cuda")
            zs = torch.empty((m, 1), dtype=torch.float32, device="cuda")
            lib.run_woa_k128(torch.cuda.current_stream().cuda_stream, x.data_ptr(), xq.data_ptr(), ws[0].data_ptr(), xs.data_ptr(), wss[0].data_ptr(), zb.data_ptr(), zq.data_ptr(), zs.data_ptr(), m)
            if m <= 48:
                rzq, rzs = ref_mod.grouped_projection_quantized(x, ws[0], wss[0])
                assert torch.equal(zq, rzq), f"K128 zq mismatch M={m}"
                assert torch.equal(zs, rzs), f"K128 zs mismatch M={m}"
            idx = [0]
            def fn_w():
                i = idx[0] % 4; idx[0] += 1
                lib.run_woa_k128(torch.cuda.current_stream().cuda_stream, x.data_ptr(), xq.data_ptr(), ws[i].data_ptr(), xs.data_ptr(), wss[i].data_ptr(), zb.data_ptr(), zq.data_ptr(), zs.data_ptr(), m)
            ms_w = bench(fn_w)
            print(f"M={m:2d} | K128_E2E={ms_w:.3f}ms ({ms_w*25:.2f}us)")

        print("\n=== Router 1-Warp Contention Bakeoff ===")
        r_ws = [torch.randn((384, 5120), dtype=torch.bfloat16, device="cuda") for _ in range(8)]
        ws_up = [torch.randint(-64, 64, (4608, 5120), dtype=torch.int8, device="cuda") for _ in range(4)]
        sw_up = torch.ones((4608, 1), dtype=torch.float32, device="cuda")
        ws_dn = [torch.randint(-64, 64, (5120, 2304), dtype=torch.int8, device="cuda") for _ in range(4)]
        sw_dn = torch.ones((5120, 1), dtype=torch.float32, device="cuda")
        aux_s = torch.cuda.Stream()
        main_s = torch.cuda.Stream()

        for m in [24, 48]:
            a_r = torch.randn((m, 5120), dtype=torch.bfloat16, device="cuda")
            part = torch.zeros((8, m, 384), dtype=torch.float32, device="cuda")
            done = torch.zeros((24,), dtype=torch.int32, device="cuda")
            out = torch.empty((m, 384), dtype=torch.float32, device="cuda")
            ref_r = r_mod.project(a_r, r_ws[0])

            ok_kids = []
            for kid, name in [(0, "1w0lds_sk5"), (1, "1w0lds_sk8"), (2, "1w0lds_atom8"), (3, "1w128lds_sk5"), (4, "1w128lds_sk8")]:
                out.fill_(-999.0)
                lib.run_r_v3(torch.cuda.current_stream().cuda_stream, kid, a_r.data_ptr(), r_ws[0].data_ptr(), part.data_ptr(), done.data_ptr(), out.data_ptr(), m)
                err = (out - ref_r).abs().max().item()
                print(f"Check M={m} kid={kid} ({name}): err={err} out0={out[0,:3].tolist()} ref0={ref_r[0,:3].tolist()} done_sum={done.sum().item()}")
                if err < 2e-2:
                    ok_kids.append((kid, name))

            a_mlp = torch.randint(-64, 64, (m, 5120), dtype=torch.int8, device="cuda")
            sa_mlp = torch.ones((m, 1), dtype=torch.float32, device="cuda")
            q_act = torch.empty((m, 2304), dtype=torch.int8, device="cuda")
            qs_act = torch.empty((m, 1), dtype=torch.float32, device="cuda")
            with torch.cuda.stream(aux_s):
                for _ in range(3):
                    up = try_scaled_mm(a_mlp, ws_up[0], sa_mlp, sw_up)
                    lightop_fuse(up, 10.0, output=q_act, scales=qs_act)
                    _ = try_scaled_mm(q_act, ws_dn[0], qs_act, sw_dn)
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

            for kid, name in ok_kids:
                g_r = torch.cuda.CUDAGraph()
                with torch.cuda.stream(main_s):
                    for l in range(3):
                        lib.run_r_v3(torch.cuda.current_stream().cuda_stream, kid, a_r.data_ptr(), r_ws[0].data_ptr(), part.data_ptr(), done.data_ptr(), out.data_ptr(), m)
                    with torch.cuda.graph(g_r, stream=main_s):
                        for l in range(40):
                            lib.run_r_v3(torch.cuda.current_stream().cuda_stream, kid, a_r.data_ptr(), r_ws[l % 8].data_ptr(), part.data_ptr(), done.data_ptr(), out.data_ptr(), m)
                es, ee = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                ts_s = []
                for _ in range(10):
                    with torch.cuda.stream(main_s):
                        es.record(main_s); g_r.replay(); ee.record(main_s)
                    torch.cuda.synchronize(); ts_s.append(es.elapsed_time(ee))
                ts_s.sort(); solo = ts_s[5]

                ev_t0, ev_act, ev_done = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
                rs = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
                re = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
                cs = []
                for _ in range(8):
                    torch.cuda.synchronize()
                    with torch.cuda.stream(main_s): ev_t0.record(main_s)
                    with torch.cuda.stream(aux_s):
                        aux_s.wait_event(ev_t0); g_aux_head.replay(); ev_act.record(aux_s); g_aux160.replay(); ev_done.record(aux_s)
                    with torch.cuda.stream(main_s):
                        main_s.wait_event(ev_act)
                        for k in range(5): rs[k].record(main_s); g_r.replay(); re[k].record(main_s)
                        main_s.wait_event(ev_done)
                    torch.cuda.synchronize()
                    cs.append((sum(rs[k].elapsed_time(re[k]) for k in range(5))/5.0, ev_act.elapsed_time(ev_done)))
                cs.sort()
                print(f"M={m:2d} {name:12s} | Solo={solo:.3f}ms ({solo*25:.2f}us) | Conc={cs[4][0]:.3f}ms ({cs[4][0]*25:.2f}us) | AuxConc={cs[4][1]:.3f}ms")

if __name__ == "__main__":
    main()
