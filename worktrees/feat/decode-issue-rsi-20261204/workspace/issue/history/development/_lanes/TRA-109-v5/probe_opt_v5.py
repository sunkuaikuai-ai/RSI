#!/usr/bin/env python3
"""Probe v5:
1) WO-A: Mask+InvRoPE+InQuant, per-stage timing, BN64_4w (MIN_WG=1 for M>=42 -> 0 spill!) vs BN32_2w (256 CTAs!)
2) Router Contention:
   - 2-buf LDS + 1-reg prefetch (1 barrier/step!) BK=128 vs BK=64
   - <= 64 CTAs (bn64_sk10=60, bn48_sk8=64, bn32_sk5=60)
   - s_setprio 3 hardware wave priority!
   - 2-stage (no Done atomics) vs 1-launch self-resetting!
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

template <bool HAS_EXTRA, bool WRITE_OUT>
__global__ __launch_bounds__(256)
void woa_mask_rope_in_quant_k(
    const uint16_t* __restrict__ Result,
    uint16_t* __restrict__ Out_bf16,
    const int32_t* __restrict__ Main,
    const int32_t* __restrict__ Extra,
    const int64_t* __restrict__ Positions,
    const float* __restrict__ CS,
    int8_t* __restrict__ XQ,
    float* __restrict__ XS
) {
    const int m = blockIdx.x, g = blockIdx.y, tid = threadIdx.x;
    const int head = g * 8 + (tid >> 5), d0 = (tid & 31) * 16, row_g = m * 8 + g;
    int cnt = Main[m];
    if constexpr (HAS_EXTRA) cnt += Extra[m];
    const bool live = (cnt > 0);
    const int64_t base_h = (static_cast<int64_t>(m) * 64 + head) * 512 + d0;
    const uint16_t* rp = Result + base_h;

    float4 v0 = {0.f, 0.f, 0.f, 0.f}, v1 = {0.f, 0.f, 0.f, 0.f};
    float4 v2 = {0.f, 0.f, 0.f, 0.f}, v3 = {0.f, 0.f, 0.f, 0.f};
    if (d0 < 448) {
        if (live) {
            v0 = load_bf16x4_f32(rp + 0); v1 = load_bf16x4_f32(rp + 4);
            v2 = load_bf16x4_f32(rp + 8); v3 = load_bf16x4_f32(rp + 12);
        }
        if constexpr (WRITE_OUT) {
            u32x4 o0 = {0, 0, 0, 0}, o1 = {0, 0, 0, 0};
            if (live) { o0 = *reinterpret_cast<const u32x4*>(rp); o1 = *reinterpret_cast<const u32x4*>(rp + 8); }
            *reinterpret_cast<u32x4*>(Out_bf16 + base_h) = o0;
            *reinterpret_cast<u32x4*>(Out_bf16 + base_h + 8) = o1;
        }
    } else {
        const int k0 = (d0 - 448) >> 1;
        const int64_t pos = Positions[m];
        const float* cs_row = CS + pos * 64;
        float4 a0 = {0.f, 0.f, 0.f, 0.f}, a1 = {0.f, 0.f, 0.f, 0.f};
        float4 a2 = {0.f, 0.f, 0.f, 0.f}, a3 = {0.f, 0.f, 0.f, 0.f};
        if (live) {
            a0 = load_bf16x4_f32(rp + 0); a1 = load_bf16x4_f32(rp + 4);
            a2 = load_bf16x4_f32(rp + 8); a3 = load_bf16x4_f32(rp + 12);
        }
        auto rot_pair = [&](float a, float b, int p, uint16_t& ev16, uint16_t& od16, float& evf, float& odf) __attribute__((always_inline)) {
            float c = cs_row[k0 + p], s = cs_row[32 + k0 + p];
            ev16 = f32_to_bf16_u16(fmaf(a, c, b * s));
            od16 = f32_to_bf16_u16(fmaf(b, c, -(a * s)));
            evf = bf16_u16_to_f32(ev16); odf = bf16_u16_to_f32(od16);
        };
        uint16_t u[16];
        rot_pair(a0.x, a0.y, 0, u[0], u[1], v0.x, v0.y); rot_pair(a0.z, a0.w, 1, u[2], u[3], v0.z, v0.w);
        rot_pair(a1.x, a1.y, 2, u[4], u[5], v1.x, v1.y); rot_pair(a1.z, a1.w, 3, u[6], u[7], v1.z, v1.w);
        rot_pair(a2.x, a2.y, 4, u[8], u[9], v2.x, v2.y); rot_pair(a2.z, a2.w, 5, u[10], u[11], v2.z, v2.w);
        rot_pair(a3.x, a3.y, 6, u[12], u[13], v3.x, v3.y); rot_pair(a3.z, a3.w, 7, u[14], u[15], v3.z, v3.w);
        if constexpr (WRITE_OUT) {
            *reinterpret_cast<u32x4*>(Out_bf16 + base_h) = *reinterpret_cast<const u32x4*>(&u[0]);
            *reinterpret_cast<u32x4*>(Out_bf16 + base_h + 8) = *reinterpret_cast<const u32x4*>(&u[8]);
        }
    }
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
    if (tid == 0) XS[row_g] = amax / 127.0f;
    const float inv = 127.0f / amax;
    u32x4 out_q;
    out_q[0] = static_cast<uint32_t>(quant4_pack(v0, inv));
    out_q[1] = static_cast<uint32_t>(quant4_pack(v1, inv));
    out_q[2] = static_cast<uint32_t>(quant4_pack(v2, inv));
    out_q[3] = static_cast<uint32_t>(quant4_pack(v3, inv));
    *reinterpret_cast<u32x4*>(XQ + static_cast<int64_t>(row_g) * 4096 + tid * 16) = out_q;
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

template <int M_TILES, int N_TILES, int WARPS_N, int MIN_WG>
__global__ __launch_bounds__(WARPS_N * 64, MIN_WG)
void woa_gemm_k(
    const int8_t* __restrict__ A, const int8_t* __restrict__ W,
    const float* __restrict__ SA, const float* __restrict__ SW,
    uint16_t* __restrict__ Out, int M, int G, int N_g, int K
) {
    constexpr int BM = M_TILES * 16, BN = WARPS_N * N_TILES * 16, BLK_TH = WARPS_N * 64;
    constexpr int W_ROWS_PER_ITER = BLK_TH / 16, W_LOAD_ITERS = BN / W_ROWS_PER_ITER;
    constexpr int A_LOAD_ITERS = (BM + W_ROWS_PER_ITER - 1) / W_ROWS_PER_ITER;

    const int tid = threadIdx.x, wn = __builtin_hcu_readfirstlane(tid >> 6);
    const int lane = tid & 63, lane_id = lane & 15, kgrp = lane >> 4;
    const int cta_n0 = blockIdx.x * BN, grp = blockIdx.y, valid_m = min(BM, M);
    const int a_stride = G * K;
    const int8_t* A_mg = A + static_cast<int64_t>(grp) * K;
    const int8_t* W_gn = W + (static_cast<int64_t>(grp) * N_g + cta_n0) * K;

    __shared__ struct { alignas(16) int8_t w[BN * 256]; alignas(16) int8_t a[BM * 256]; } s;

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
    const int a_rd_row0 = lane_id, w_rd_row0 = wn * (N_TILES * 16) + lane_id, sub8 = (kgrp & 1) * 8;

    auto wr_flg = [&](int i) __attribute__((always_inline)) -> int { int r = r_lane + i * W_ROWS_PER_ITER; return ((r >> 3) ^ (r & 1)) & 1; };
    auto wr_off = [&](int i) __attribute__((always_inline)) -> int {
        if constexpr (W_ROWS_PER_ITER % 8 == 0) return lds_off0 + i * row_lds_step;
        int r = r_lane + i * W_ROWS_PER_ITER; return r * 256 + c_half * 128 + (c_in_128 ^ (r & 7)) * 16;
    };

    u32x4 ar[A_LOAD_ITERS], wr[W_LOAD_ITERS];
    #pragma unroll
    for (int i = 0; i < A_LOAD_ITERS; ++i)
        if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM) ar[i] = bload_x4<false>(rsrc_a, i * a_row_step, a_voff0);
    #pragma unroll
    for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<true>(rsrc_w, i * row_k_step, w_voff0);
    wait_vmcnt0();
    #pragma unroll
    for (int i = 0; i < A_LOAD_ITERS; ++i)
        if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM) *reinterpret_cast<u32x4*>(&s.a[wr_off(i)]) = swap64_if(ar[i], wr_flg(i));
    #pragma unroll
    for (int i = 0; i < W_LOAD_ITERS; ++i) *reinterpret_cast<u32x4*>(&s.w[wr_off(i)]) = swap64_if(wr[i], wr_flg(i));
    __syncthreads();

    auto comp = [&]() __attribute__((always_inline)) {
        i32x2 af[M_TILES][8];
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c_orig = (ks << 1) + (kgrp >> 1), base = rd_nobc_256(a_rd_row0, c_orig, sub8);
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
                    int c_orig = ((g * 2 + k0) << 1) + (kgrp >> 1), base = rd_nobc_256(w_rd_row0, c_orig, sub8) + h * 128;
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) wf[k0][nt] = *reinterpret_cast<const i32x2*>(&s.w[base + nt * 4096]);
                }
                #pragma unroll
                for (int k0 = 0; k0 < 2; ++k0)
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt)
                        #pragma unroll
                        for (int nt = 0; nt < N_TILES; ++nt) acc[mt][nt] = HCU_MMAC_I8(wf[k0][nt], af[mt][h * 4 + g * 2 + k0], acc[mt][nt]);
            }
        }
    };

    const int num_k = K >> 8;
    for (int k_idx = 1; k_idx < num_k; ++k_idx) {
        int s_k = k_idx * 256;
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM) ar[i] = bload_x4<false>(rsrc_a, s_k + i * a_row_step, a_voff0);
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<true>(rsrc_w, s_k + i * row_k_step, w_voff0);
        comp();
        __syncthreads();
        wait_vmcnt0();
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM) *reinterpret_cast<u32x4*>(&s.a[wr_off(i)]) = swap64_if(ar[i], wr_flg(i));
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) *reinterpret_cast<u32x4*>(&s.w[wr_off(i)]) = swap64_if(wr[i], wr_flg(i));
        __syncthreads();
    }
    comp();

    __syncthreads();
    uint16_t* s_out = reinterpret_cast<uint16_t*>(s.w);
    uint16_t* Out_mg = Out + grp * N_g;
    const float* SA_m = SA + grp, *SW_gn = SW + grp * N_g + cta_n0;
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        int ln = wn * (N_TILES * 16) + nt * 16 + lane_id;
        float sw_val = SW_gn[ln];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int m_local = mt * 16 + kgrp + r * 4;
                if (m_local < valid_m) s_out[m_local * BN + ln] = f32_to_bf16_u16((static_cast<float>(acc[mt][nt][r]) * SA_m[m_local * G]) * sw_val);
            }
    }
    __syncthreads();
    constexpr int TH_PER_ROW = BN / 8, ROWS_PER_STEP = BLK_TH / TH_PER_ROW;
    const int rb = tid / TH_PER_ROW, c8 = (tid % TH_PER_ROW) * 8;
    if (tid < ROWS_PER_STEP * TH_PER_ROW) {
        for (int r = rb; r < valid_m; r += ROWS_PER_STEP)
            *reinterpret_cast<u32x4*>(&Out_mg[static_cast<int64_t>(r) * (G * N_g) + cta_n0 + c8]) = *reinterpret_cast<const u32x4*>(&s_out[r * BN + c8]);
    }
}

// =========================================================================
// ROUTER: 2-Buf LDS + 1-Reg Prefetch (1 barrier/step!) + s_setprio option!
// =========================================================================
template <int M_TILES, int N_TILES, int WARPS_N, int SPLIT_K, bool W_SLC, bool SET_PRIO3, bool TWO_STAGE, int MIN_WG>
__global__ __launch_bounds__(WARPS_N * 64, MIN_WG)
void router_2buf1r_128b_sk_kernel(
    const int16_t* __restrict__ A, const int16_t* __restrict__ W,
    float* __restrict__ Partials, int* __restrict__ Done, float* __restrict__ Out,
    int M, int N, int K
) {
    if constexpr (SET_PRIO3) asm volatile("s_setprio 3\n\t");
    constexpr int BM = M_TILES * 16, BN = WARPS_N * N_TILES * 16, BLK_TH = WARPS_N * 64;
    constexpr int W_ROWS_PER_ITER = BLK_TH / 8, W_LOAD_ITERS = BN / W_ROWS_PER_ITER;
    constexpr int A_LOAD_ITERS = (BM + W_ROWS_PER_ITER - 1) / W_ROWS_PER_ITER;

    const int tid = threadIdx.x, wn = __builtin_hcu_readfirstlane(tid >> 6);
    const int lane = tid & 63, lane_id = lane & 15, kgrp = lane >> 4;
    const int nb = blockIdx.x, sk = blockIdx.y, cta_n0 = nb * BN, valid_m = min(BM, M);
    const int k64_per_sk = (K >> 6) / SPLIT_K, k_start_b = sk * k64_per_sk * 128, stride_k_b = K * 2;

    __shared__ struct {
        alignas(16) int8_t w[2][BN * 128];
        alignas(16) int8_t a[2][BM * 128];
    } s;

    const u32x4 rsrc_a = make_rsrc_bound(A, static_cast<uint32_t>(M) * stride_k_b);
    const u32x4 rsrc_w = make_rsrc_bound(W + static_cast<int64_t>(cta_n0) * K, static_cast<uint32_t>(BN) * stride_k_b);
    const int r_lane = tid >> 3, c_lane = tid & 7, row_k_step = W_ROWS_PER_ITER * stride_k_b;
    const int voff0 = r_lane * stride_k_b + c_lane * 16, sub8 = (kgrp & 1) * 8;

    auto wr_off = [&](int i) __attribute__((always_inline)) -> int { int r = r_lane + i * W_ROWS_PER_ITER; return r * 128 + (c_lane ^ (r & 7)) * 16; };
    auto wr_flg = [&](int i) __attribute__((always_inline)) -> int { int r = r_lane + i * W_ROWS_PER_ITER; return (r >> 3) & 1; };

    f32x4 acc[M_TILES][N_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) acc[mt][nt] = {0.0f, 0.0f, 0.0f, 0.0f};

    u32x4 ar[A_LOAD_ITERS], wr[W_LOAD_ITERS];
    auto issue = [&](int s_k) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM) ar[i] = bload_x4<false>(rsrc_a, s_k + i * row_k_step, voff0);
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, s_k + i * row_k_step, voff0);
    };
    auto store = [&](int buf) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM) *reinterpret_cast<u32x4*>(&s.a[buf][wr_off(i)]) = swap64_if(ar[i], wr_flg(i));
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) *reinterpret_cast<u32x4*>(&s.w[buf][wr_off(i)]) = swap64_if(wr[i], wr_flg(i));
    };
    auto comp = [&](int buf) __attribute__((always_inline)) {
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            bf16x4 af[M_TILES][2], wf[2][N_TILES];
            #pragma unroll
            for (int k0 = 0; k0 < 2; ++k0) {
                int c_orig = ((g * 2 + k0) << 1) + (kgrp >> 1);
                int abase = rd_nobc_128(lane_id, c_orig, sub8), wbase = rd_nobc_128(wn * (N_TILES * 16) + lane_id, c_orig, sub8);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) af[mt][k0] = *reinterpret_cast<const bf16x4*>(&s.a[buf][abase + mt * 2048]);
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) wf[k0][nt] = *reinterpret_cast<const bf16x4*>(&s.w[buf][wbase + nt * 2048]);
            }
            #pragma unroll
            for (int k0 = 0; k0 < 2; ++k0)
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt)
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) acc[mt][nt] = HCU_MMAC_BF16(wf[k0][nt], af[mt][k0], acc[mt][nt]);
        }
    };

    issue(k_start_b);
    wait_vmcnt0();
    store(0);
    __syncthreads();
    int buf = 0;
    for (int k64 = 1; k64 < k64_per_sk; ++k64) {
        issue(k_start_b + k64 * 128);
        comp(buf);
        wait_vmcnt0();
        store(buf ^ 1);
        __syncthreads();
        buf ^= 1;
    }
    comp(buf);

    const int64_t plane = static_cast<int64_t>(M) * N;
    float* P_base = Partials + static_cast<int64_t>(sk) * plane + cta_n0;
    if constexpr (TWO_STAGE) {
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                int ln = wn * (N_TILES * 16) + nt * 16 + lane_id;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int m_local = mt * 16 + kgrp + r * 4;
                    if (m_local < valid_m) P_base[static_cast<int64_t>(m_local) * N + ln] = acc[mt][nt][r];
                }
            }
        }
    } else {
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                int ln = wn * (N_TILES * 16) + nt * 16 + lane_id;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int m_local = mt * 16 + kgrp + r * 4;
                    if (m_local < valid_m)
                        __hip_atomic_store(&P_base[static_cast<int64_t>(m_local) * N + ln], acc[mt][nt][r], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
            }
        }
        __syncthreads();
        __threadfence();
        __shared__ int s_last;
        if (tid == 0) {
            int prev = __hip_atomic_fetch_add(&Done[nb], 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            int last = (prev == SPLIT_K - 1) ? 1 : 0;
            if (last) Done[nb] = 0;
            s_last = last;
        }
        __syncthreads();
        if (s_last) {
            const int tot = valid_m * BN;
            for (int idx = tid; idx < tot; idx += BLK_TH) {
                int mr = idx / BN, nc = idx - mr * BN;
                int64_t off = static_cast<int64_t>(mr) * N + cta_n0 + nc;
                float sum = 0.0f;
                #pragma unroll
                for (int s = 0; s < SPLIT_K; ++s)
                    sum += __hip_atomic_load(&Partials[static_cast<int64_t>(s) * plane + off], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                Out[off] = sum;
            }
        }
    }
}

template <int SPLIT_K, bool SET_PRIO3>
__global__ __launch_bounds__(384)
void router_reduce_384_k(const float* __restrict__ Partials, float* __restrict__ Out, int M) {
    if constexpr (SET_PRIO3) asm volatile("s_setprio 3\n\t");
    const int m = blockIdx.x, n = threadIdx.x;
    const int64_t plane = static_cast<int64_t>(M) * 384, off = static_cast<int64_t>(m) * 384 + n;
    float sum = 0.0f;
    #pragma unroll
    for (int s = 0; s < SPLIT_K; ++s) sum += Partials[static_cast<int64_t>(s) * plane + off];
    Out[off] = sum;
}

extern "C" int run_woa_v5(
    hipStream_t s, int kid,
    const void* Res, const void* MainL, const void* Pos, const void* CS,
    const void* X, void* XQ, const void* W, void* XS, const void* SW, void* ZB, void* ZQ, void* ZS, int M
) {
    const int G = 8, N_g = 1024, K = 4096;
    if (kid == 2) {
        hipLaunchKernelGGL((woa_mask_rope_in_quant_k<false, false>), dim3(M, 8), dim3(256), 0, s,
                           (const uint16_t*)Res, nullptr, (const int32_t*)MainL, nullptr, (const int64_t*)Pos, (const float*)CS, (int8_t*)XQ, (float*)XS);
        return 0;
    }
    hipLaunchKernelGGL(woa_in_quant_k, dim3(M, 8), dim3(256), 0, s, (const uint16_t*)X, (int8_t*)XQ, (float*)XS);
    if (kid == 0) { // BN=64, 4w, MIN_WG=1 for M>=42 -> 0 spills!
        if (M <= 16) hipLaunchKernelGGL((woa_gemm_k<1, 1, 4, 3>), dim3(16, 8), dim3(256), 0, s, (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, (uint16_t*)ZB, M, G, N_g, K);
        else if (M <= 32) hipLaunchKernelGGL((woa_gemm_k<2, 1, 4, 2>), dim3(16, 8), dim3(256), 0, s, (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, (uint16_t*)ZB, M, G, N_g, K);
        else if (M <= 48) hipLaunchKernelGGL((woa_gemm_k<3, 1, 4, 1>), dim3(16, 8), dim3(256), 0, s, (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, (uint16_t*)ZB, M, G, N_g, K);
        else hipLaunchKernelGGL((woa_gemm_k<4, 1, 4, 1>), dim3(16, 8), dim3(256), 0, s, (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, (uint16_t*)ZB, M, G, N_g, K);
    } else if (kid == 1) { // BN=32, 2w, grid=(32, 8)=256 CTAs!
        if (M <= 16) hipLaunchKernelGGL((woa_gemm_k<1, 1, 2, 4>), dim3(32, 8), dim3(128), 0, s, (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, (uint16_t*)ZB, M, G, N_g, K);
        else if (M <= 32) hipLaunchKernelGGL((woa_gemm_k<2, 1, 2, 2>), dim3(32, 8), dim3(128), 0, s, (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, (uint16_t*)ZB, M, G, N_g, K);
        else if (M <= 48) hipLaunchKernelGGL((woa_gemm_k<3, 1, 2, 1>), dim3(32, 8), dim3(128), 0, s, (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, (uint16_t*)ZB, M, G, N_g, K);
        else hipLaunchKernelGGL((woa_gemm_k<4, 1, 2, 1>), dim3(32, 8), dim3(128), 0, s, (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, (uint16_t*)ZB, M, G, N_g, K);
    }
    hipLaunchKernelGGL(woa_out_quant_bf16_k, dim3(M), dim3(512), 0, s, (const uint16_t*)ZB, (int8_t*)ZQ, (float*)ZS);
    return 0;
}

extern "C" int run_r_v5(hipStream_t s, int kid, const void* A, const void* W, void* Part, void* Done, void* Out, int M) {
    const int N = 384, K = 5120;
    if (kid == 0) { // bn64_sk10 2buf1r prio0 1-launch (60 CTAs)
        if (M <= 32) hipLaunchKernelGGL((router_2buf1r_128b_sk_kernel<2, 1, 4, 10, true, false, false, 2>), dim3(6, 10), dim3(256), 0, s, (const int16_t*)A, (const int16_t*)W, (float*)Part, (int*)Done, (float*)Out, M, N, K);
        else hipLaunchKernelGGL((router_2buf1r_128b_sk_kernel<3, 1, 4, 10, true, false, false, 2>), dim3(6, 10), dim3(256), 0, s, (const int16_t*)A, (const int16_t*)W, (float*)Part, (int*)Done, (float*)Out, M, N, K);
    } else if (kid == 1) { // bn64_sk10 2buf1r prio3 1-launch (60 CTAs)
        if (M <= 32) hipLaunchKernelGGL((router_2buf1r_128b_sk_kernel<2, 1, 4, 10, true, true, false, 2>), dim3(6, 10), dim3(256), 0, s, (const int16_t*)A, (const int16_t*)W, (float*)Part, (int*)Done, (float*)Out, M, N, K);
        else hipLaunchKernelGGL((router_2buf1r_128b_sk_kernel<3, 1, 4, 10, true, true, false, 2>), dim3(6, 10), dim3(256), 0, s, (const int16_t*)A, (const int16_t*)W, (float*)Part, (int*)Done, (float*)Out, M, N, K);
    } else if (kid == 2) { // bn48_sk8 2buf1r prio3 1-launch (64 CTAs exact!)
        if (M <= 32) hipLaunchKernelGGL((router_2buf1r_128b_sk_kernel<2, 1, 3, 8, true, true, false, 2>), dim3(8, 8), dim3(192), 0, s, (const int16_t*)A, (const int16_t*)W, (float*)Part, (int*)Done, (float*)Out, M, N, K);
        else hipLaunchKernelGGL((router_2buf1r_128b_sk_kernel<3, 1, 3, 8, true, true, false, 2>), dim3(8, 8), dim3(192), 0, s, (const int16_t*)A, (const int16_t*)W, (float*)Part, (int*)Done, (float*)Out, M, N, K);
    } else if (kid == 3) { // bn32_sk5 2buf1r prio3 1-launch (60 CTAs, 2w, 16KB LDS!)
        if (M <= 32) hipLaunchKernelGGL((router_2buf1r_128b_sk_kernel<2, 1, 2, 5, false, true, false, 3>), dim3(12, 5), dim3(128), 0, s, (const int16_t*)A, (const int16_t*)W, (float*)Part, (int*)Done, (float*)Out, M, N, K);
        else hipLaunchKernelGGL((router_2buf1r_128b_sk_kernel<3, 1, 2, 5, false, true, false, 2>), dim3(12, 5), dim3(128), 0, s, (const int16_t*)A, (const int16_t*)W, (float*)Part, (int*)Done, (float*)Out, M, N, K);
    } else if (kid == 4) { // bn64_sk10 2-STAGE prio3!
        if (M <= 32) hipLaunchKernelGGL((router_2buf1r_128b_sk_kernel<2, 1, 4, 10, true, true, true, 2>), dim3(6, 10), dim3(256), 0, s, (const int16_t*)A, (const int16_t*)W, (float*)Part, (int*)Done, (float*)Out, M, N, K);
        else hipLaunchKernelGGL((router_2buf1r_128b_sk_kernel<3, 1, 4, 10, true, true, true, 2>), dim3(6, 10), dim3(256), 0, s, (const int16_t*)A, (const int16_t*)W, (float*)Part, (int*)Done, (float*)Out, M, N, K);
        hipLaunchKernelGGL((router_reduce_384_k<10, true>), dim3(M), dim3(384), 0, s, (const float*)Part, (float*)Out, M);
    } else if (kid == 5) { // bn64_sk10 2-STAGE prio0!
        if (M <= 32) hipLaunchKernelGGL((router_2buf1r_128b_sk_kernel<2, 1, 4, 10, true, false, true, 2>), dim3(6, 10), dim3(256), 0, s, (const int16_t*)A, (const int16_t*)W, (float*)Part, (int*)Done, (float*)Out, M, N, K);
        else hipLaunchKernelGGL((router_2buf1r_128b_sk_kernel<3, 1, 4, 10, true, false, true, 2>), dim3(6, 10), dim3(256), 0, s, (const int16_t*)A, (const int16_t*)W, (float*)Part, (int*)Done, (float*)Out, M, N, K);
        hipLaunchKernelGGL((router_reduce_384_k<10, false>), dim3(M), dim3(384), 0, s, (const float*)Part, (float*)Out, M);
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
        src = d + "/pb5.hip"; so = d + "/pb5.so"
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
        lib.run_woa_v5.argtypes = [ctypes.c_void_p, ctypes.c_int] + [ctypes.c_void_p]*12 + [ctypes.c_int]
        lib.run_r_v5.argtypes = [ctypes.c_void_p, ctypes.c_int] + [ctypes.c_void_p]*5 + [ctypes.c_int]

        ws = [torch.randint(-128, 128, (8192, 4096), dtype=torch.int8, device="cuda") for _ in range(4)]
        wss = [torch.rand((8192, 1), dtype=torch.float32, device="cuda") * 0.02 + 0.001 for _ in range(4)]
        cs = torch.randn((512, 64), dtype=torch.float32, device="cuda")

        print("\n=== WO-A v5 E2E Quantized + MaskRoPEInQ ===")
        for m in [1, 6, 12, 18, 24, 30, 42, 48, 64]:
            res_t = torch.randn((m, 64, 512), dtype=torch.bfloat16, device="cuda")
            main_l = torch.ones((m,), dtype=torch.int32, device="cuda")
            pos = torch.arange(m, dtype=torch.int64, device="cuda")
            x = torch.randn((m, 8, 4096), dtype=torch.bfloat16, device="cuda")
            xq = torch.empty((m * 8, 4096), dtype=torch.int8, device="cuda")
            xs = torch.empty((m * 8,), dtype=torch.float32, device="cuda")
            zb = torch.empty((m, 8, 1024), dtype=torch.bfloat16, device="cuda")
            zq = torch.empty((m, 8192), dtype=torch.int8, device="cuda")
            zs = torch.empty((m, 1), dtype=torch.float32, device="cuda")

            for kid in [0, 1]:
                lib.run_woa_v5(torch.cuda.current_stream().cuda_stream, kid, res_t.data_ptr(), main_l.data_ptr(), pos.data_ptr(), cs.data_ptr(), x.data_ptr(), xq.data_ptr(), ws[0].data_ptr(), xs.data_ptr(), wss[0].data_ptr(), zb.data_ptr(), zq.data_ptr(), zs.data_ptr(), m)
                if m <= 48:
                    rzq, rzs = ref_mod.grouped_projection_quantized(x, ws[0], wss[0])
                    assert torch.equal(zq, rzq), f"v5 zq mismatch M={m} kid={kid}"
                    assert torch.equal(zs, rzs), f"v5 zs mismatch M={m} kid={kid}"

            ms_list = []
            for kid in [0, 1, 2]:
                idx = [0]
                def fn(k=kid, idb=idx):
                    i = idb[0] % 4; idb[0] += 1
                    lib.run_woa_v5(torch.cuda.current_stream().cuda_stream, k, res_t.data_ptr(), main_l.data_ptr(), pos.data_ptr(), cs.data_ptr(), x.data_ptr(), xq.data_ptr(), ws[i].data_ptr(), xs.data_ptr(), wss[i].data_ptr(), zb.data_ptr(), zq.data_ptr(), zs.data_ptr(), m)
                ms_list.append(bench(fn))
            print(f"M={m:2d} | BN64_4w={ms_list[0]:.3f}ms ({ms_list[0]*25:.2f}us) | BN32_2w={ms_list[1]:.3f}ms ({ms_list[1]*25:.2f}us) | MaskRoPEInQ={ms_list[2]:.3f}ms ({ms_list[2]*25:.2f}us)")

        print("\n=== Router 2-Buf 1-Reg & s_setprio 3 Contention Bakeoff ===")
        r_ws = [torch.randn((384, 5120), dtype=torch.bfloat16, device="cuda") for _ in range(8)]
        ws_up = [torch.randint(-64, 64, (4608, 5120), dtype=torch.int8, device="cuda") for _ in range(4)]
        sw_up = torch.ones((4608, 1), dtype=torch.float32, device="cuda")
        ws_dn = [torch.randint(-64, 64, (5120, 2304), dtype=torch.int8, device="cuda") for _ in range(4)]
        sw_dn = torch.ones((5120, 1), dtype=torch.float32, device="cuda")
        aux_s, main_s = torch.cuda.Stream(), torch.cuda.Stream()

        kids = [(0, "bn64_sk10_p0"), (1, "bn64_sk10_p3"), (2, "bn48_sk8_p3"),
                (3, "bn32_sk5_p3"), (4, "bn64_sk10_2s_p3"), (5, "bn64_sk10_2s_p0")]

        for m in [24, 48]:
            a_r = torch.randn((m, 5120), dtype=torch.bfloat16, device="cuda")
            part = torch.empty((16, m, 384), dtype=torch.float32, device="cuda")
            done = torch.zeros((16,), dtype=torch.int32, device="cuda")
            out = torch.empty((m, 384), dtype=torch.float32, device="cuda")
            ref_r = r_mod.project(a_r, r_ws[0])

            for kid, name in kids:
                lib.run_r_v5(torch.cuda.current_stream().cuda_stream, kid, a_r.data_ptr(), r_ws[0].data_ptr(), part.data_ptr(), done.data_ptr(), out.data_ptr(), m)
                err = (out - ref_r).abs().max().item()
                assert err < 1e-3, f"Router {name} M={m} err={err}"

            a_mlp = torch.randint(-64, 64, (m, 5120), dtype=torch.int8, device="cuda")
            sa_mlp = torch.ones((m, 1), dtype=torch.float32, device="cuda")
            q_act = torch.empty((m, 2304), dtype=torch.int8, device="cuda")
            qs_act = torch.empty((m, 1), dtype=torch.float32, device="cuda")
            with torch.cuda.stream(aux_s):
                for _ in range(3):
                    up = try_scaled_mm(a_mlp, ws_up[0], sa_mlp, sw_up); lightop_fuse(up, 10.0, output=q_act, scales=qs_act); try_scaled_mm(q_act, ws_dn[0], qs_act, sw_dn)
            torch.cuda.synchronize()
            g_aux_head = torch.cuda.CUDAGraph()
            with torch.cuda.stream(aux_s):
                with torch.cuda.graph(g_aux_head, stream=aux_s):
                    for l in range(40):
                        idx = l % 4
                        up = try_scaled_mm(a_mlp, ws_up[idx], sa_mlp, sw_up); lightop_fuse(up, 10.0, output=q_act, scales=qs_act); try_scaled_mm(q_act, ws_dn[idx], qs_act, sw_dn)
            g_aux160 = torch.cuda.CUDAGraph()
            with torch.cuda.stream(aux_s):
                with torch.cuda.graph(g_aux160, stream=aux_s):
                    for l in range(160):
                        idx = l % 4
                        up = try_scaled_mm(a_mlp, ws_up[idx], sa_mlp, sw_up); lightop_fuse(up, 10.0, output=q_act, scales=qs_act); try_scaled_mm(q_act, ws_dn[idx], qs_act, sw_dn)
            torch.cuda.synchronize()

            for kid, name in kids:
                g_r = torch.cuda.CUDAGraph()
                with torch.cuda.stream(main_s):
                    for _ in range(3):
                        lib.run_r_v5(torch.cuda.current_stream().cuda_stream, kid, a_r.data_ptr(), r_ws[0].data_ptr(), part.data_ptr(), done.data_ptr(), out.data_ptr(), m)
                    with torch.cuda.graph(g_r, stream=main_s):
                        for l in range(40):
                            lib.run_r_v5(torch.cuda.current_stream().cuda_stream, kid, a_r.data_ptr(), r_ws[l % 8].data_ptr(), part.data_ptr(), done.data_ptr(), out.data_ptr(), m)
                es, ee = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                ts_s = []
                for _ in range(10):
                    with torch.cuda.stream(main_s): es.record(main_s); g_r.replay(); ee.record(main_s)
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
                print(f"M={m:2d} {name:16s} | Solo={solo:.3f}ms ({solo*25:.2f}us) | Conc={cs[4][0]:.3f}ms ({cs[4][0]*25:.2f}us) | AuxConc={cs[4][1]:.3f}ms")

if __name__ == "__main__":
    main()
