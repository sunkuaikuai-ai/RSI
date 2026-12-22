#!/usr/bin/env python3
"""Probe v9:
1) WO-A: zero-cost Z_amax init in in_quant + atomicMax in woa_scoped_k + grid=(M, 8) out_quant vs 1-CTA out_quant
2) Router:
   - stage1 alone vs reduce alone under Gate-4 contention
   - torch.nn.functional.linear (hipBLASLt) baseline under contention
   - Exact Wave-3 Per-Layer Dual-Stream Contention Graph (40L: aux runs SharedGateUp+swiglu+SharedDown 6us before main Router)!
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
__device__ __forceinline__ void unpack_u32x4_bf16(u32x4 raw, float4& lo, float4& hi) {
    lo.x = bf16_u16_to_f32(static_cast<uint16_t>(raw[0] & 0xFFFFu));
    lo.y = bf16_u16_to_f32(static_cast<uint16_t>(raw[0] >> 16));
    lo.z = bf16_u16_to_f32(static_cast<uint16_t>(raw[1] & 0xFFFFu));
    lo.w = bf16_u16_to_f32(static_cast<uint16_t>(raw[1] >> 16));
    hi.x = bf16_u16_to_f32(static_cast<uint16_t>(raw[2] & 0xFFFFu));
    hi.y = bf16_u16_to_f32(static_cast<uint16_t>(raw[2] >> 16));
    hi.z = bf16_u16_to_f32(static_cast<uint16_t>(raw[3] & 0xFFFFu));
    hi.w = bf16_u16_to_f32(static_cast<uint16_t>(raw[3] >> 16));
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
void woa_in_quant_u128_z_k(const uint16_t* __restrict__ X, int8_t* __restrict__ XQ, float* __restrict__ XS, int* __restrict__ ZAmaxBits) {
    const int m = blockIdx.x, g = blockIdx.y, tid = threadIdx.x;
    if (ZAmaxBits && g == 0 && tid == 0) ZAmaxBits[m] = 0;
    const int row = m * 8 + g, col = tid * 16;
    const uint16_t* xp = X + static_cast<int64_t>(row) * 4096 + col;
    float4 v0, v1, v2, v3;
    unpack_u32x4_bf16(*reinterpret_cast<const u32x4*>(xp), v0, v1);
    unpack_u32x4_bf16(*reinterpret_cast<const u32x4*>(xp + 8), v2, v3);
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

// Fast multi-CTA out quant reading pre-computed Z_amax[M]: grid=(M, 8), block=256 (1024/256 = 4 BF16/thread)!
__global__ __launch_bounds__(256)
void woa_out_quant_amax_k(const uint16_t* __restrict__ ZB, const float* __restrict__ ZAmax, int8_t* __restrict__ ZQ, float* __restrict__ ZS) {
    const int m = blockIdx.x, g = blockIdx.y, tid = threadIdx.x;
    const float amax = ZAmax[m];
    if (g == 0 && tid == 0) ZS[m] = amax / 127.0f;
    const float inv = (amax == 0.0f) ? 0.0f : (127.0f / amax);
    const int col = g * 1024 + tid * 4;
    const uint64_t raw = *reinterpret_cast<const uint64_t*>(ZB + static_cast<int64_t>(m) * 8192 + col);
    float4 v;
    v.x = bf16_u16_to_f32(static_cast<uint16_t>(raw & 0xFFFFu));
    v.y = bf16_u16_to_f32(static_cast<uint16_t>((raw >> 16) & 0xFFFFu));
    v.z = bf16_u16_to_f32(static_cast<uint16_t>((raw >> 32) & 0xFFFFu));
    v.w = bf16_u16_to_f32(static_cast<uint16_t>(raw >> 48));
    *reinterpret_cast<int32_t*>(ZQ + static_cast<int64_t>(m) * 8192 + col) = quant4_pack(v, inv);
}

template <int M_TILES, int MIN_WG, bool WRITE_AMAX>
__global__ __launch_bounds__(256, MIN_WG)
void woa_scoped_amax_k(
    const int8_t* __restrict__ A, const int8_t* __restrict__ W,
    const float* __restrict__ SA, const float* __restrict__ SW,
    uint16_t* __restrict__ Out, int* __restrict__ ZAmaxBits,
    int M, int G, int N_g, int K
) {
    constexpr int BM = M_TILES * 16, BN = 64, BLK_TH = 256;
    constexpr int W_ROWS_PER_ITER = 16, W_LOAD_ITERS = 4, A_LOAD_ITERS = (BM + 15) / 16;

    const int tid = threadIdx.x, wn = __builtin_hcu_readfirstlane(tid >> 6);
    const int lane = tid & 63, lane_id = lane & 15, kgrp = lane >> 4;
    const int cta_n0 = blockIdx.x * BN, grp = blockIdx.y, valid_m = min(BM, M);
    const int a_stride = G * K;
    const int8_t* A_mg = A + static_cast<int64_t>(grp) * K;
    const int8_t* W_gn = W + (static_cast<int64_t>(grp) * N_g + cta_n0) * K;

    __shared__ struct { alignas(16) int8_t w[BN * 256]; alignas(16) int8_t a[BM * 256]; } s;

    i32x4 acc[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) acc[mt] = {0, 0, 0, 0};

    const int r_lane = tid >> 4, c_lane = tid & 15, c_half = c_lane >> 3, c_in_128 = c_lane & 7;
    const u32x4 rsrc_w = make_rsrc_bound(W_gn, static_cast<uint32_t>(BN) * K);
    const u32x4 rsrc_a = make_rsrc_bound(A_mg, static_cast<uint32_t>((valid_m - 1) * a_stride + K));
    const int row_k_step = W_ROWS_PER_ITER * K, a_row_step = W_ROWS_PER_ITER * a_stride;
    const int w_voff0 = r_lane * K + c_lane * 16, a_voff0 = r_lane * a_stride + c_lane * 16;
    const int lds_off0 = r_lane * 256 + c_half * 128 + (c_in_128 ^ (r_lane & 7)) * 16;
    const int row_lds_step = W_ROWS_PER_ITER * 256;
    const int a_rd_row0 = lane_id, w_rd_row0 = wn * 16 + lane_id, sub8 = (kgrp & 1) * 8;
    const int wr_flg = ((r_lane >> 3) ^ (r_lane & 1)) & 1;

    u32x4 ar[A_LOAD_ITERS], wr[W_LOAD_ITERS];
    #pragma unroll
    for (int i = 0; i < A_LOAD_ITERS; ++i)
        if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM) ar[i] = bload_x4<false>(rsrc_a, i * a_row_step, a_voff0);
    #pragma unroll
    for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<true>(rsrc_w, i * row_k_step, w_voff0);
    wait_vmcnt0();
    #pragma unroll
    for (int i = 0; i < A_LOAD_ITERS; ++i)
        if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM) *reinterpret_cast<u32x4*>(&s.a[lds_off0 + i * row_lds_step]) = swap64_if(ar[i], wr_flg);
    #pragma unroll
    for (int i = 0; i < W_LOAD_ITERS; ++i) *reinterpret_cast<u32x4*>(&s.w[lds_off0 + i * row_lds_step]) = swap64_if(wr[i], wr_flg);
    __syncthreads();

    auto do_half = [&](int h_off) __attribute__((always_inline)) {
        i32x2 af[M_TILES][4];
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c_orig = (ks << 1) + (kgrp >> 1), base = rd_nobc_256(a_rd_row0, c_orig, sub8) + h_off;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) af[mt][ks] = *reinterpret_cast<const i32x2*>(&s.a[base + mt * 4096]);
        }
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            i32x2 wf[2];
            #pragma unroll
            for (int k0 = 0; k0 < 2; ++k0) {
                int c_orig = ((g * 2 + k0) << 1) + (kgrp >> 1), base = rd_nobc_256(w_rd_row0, c_orig, sub8) + h_off;
                wf[k0] = *reinterpret_cast<const i32x2*>(&s.w[base]);
            }
            #pragma unroll
            for (int k0 = 0; k0 < 2; ++k0)
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) acc[mt] = HCU_MMAC_I8(wf[k0], af[mt][g * 2 + k0], acc[mt]);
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
        do_half(0); do_half(128);
        __syncthreads();
        wait_vmcnt0();
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM) *reinterpret_cast<u32x4*>(&s.a[lds_off0 + i * row_lds_step]) = swap64_if(ar[i], wr_flg);
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) *reinterpret_cast<u32x4*>(&s.w[lds_off0 + i * row_lds_step]) = swap64_if(wr[i], wr_flg);
        __syncthreads();
    }
    do_half(0); do_half(128);

    __syncthreads();
    uint16_t* s_out = reinterpret_cast<uint16_t*>(s.w);
    uint16_t* Out_mg = Out + grp * N_g;
    const float* SA_m = SA + grp, *SW_gn = SW + grp * N_g + cta_n0;
    int ln = wn * 16 + lane_id;
    float sw_val = SW_gn[ln];

    if constexpr (WRITE_AMAX) {
        // Compute wave_max directly inside each warp for row m_local (note: all 4 warps share 4 distinct 16-col chunks of row m_local, 16 lanes each!)
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int m_local = mt * 16 + kgrp + r * 4;
                if (m_local < valid_m) {
                    uint16_t b16 = f32_to_bf16_u16((static_cast<float>(acc[mt][r]) * SA_m[m_local * G]) * sw_val);
                    s_out[m_local * BN + ln] = b16;
                    float av = fabsf(bf16_u16_to_f32(b16));
                    // 16 lanes in same kgrp share m_local! shfl_xor 1,2,4,8 finds warp's row max!
                    av = fmaxf(av, __shfl_xor(av, 1, 64));
                    av = fmaxf(av, __shfl_xor(av, 2, 64));
                    av = fmaxf(av, __shfl_xor(av, 4, 64));
                    av = fmaxf(av, __shfl_xor(av, 8, 64));
                    if (lane_id == 0 && av > 0.0f) {
                        int bits; __builtin_memcpy(&bits, &av, 4);
                        atomicMax(&ZAmaxBits[m_local], bits);
                    }
                }
            }
    } else {
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int m_local = mt * 16 + kgrp + r * 4;
                if (m_local < valid_m) s_out[m_local * BN + ln] = f32_to_bf16_u16((static_cast<float>(acc[mt][r]) * SA_m[m_local * G]) * sw_val);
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

template <int M_TILES, int N_TILES, int WARPS_N, int SPLIT_K, int BK_BF16, bool W_SLC, int MIN_WG>
__global__ __launch_bounds__(WARPS_N * 64, MIN_WG)
void router_stage1_k(
    const int16_t* __restrict__ A, const int16_t* __restrict__ W,
    float* __restrict__ Partials, int M, int N, int K
) {
    asm volatile("s_setprio 3\n\t");
    constexpr int BM = M_TILES * 16, BN = WARPS_N * N_TILES * 16, BLK_TH = WARPS_N * 64;
    constexpr int BK_BYTES = BK_BF16 * 2, TH_PER_ROW = BK_BYTES / 16;
    constexpr int W_ROWS_PER_ITER = BLK_TH / TH_PER_ROW, W_LOAD_ITERS = BN / W_ROWS_PER_ITER;
    constexpr int A_LOAD_ITERS = (BM + W_ROWS_PER_ITER - 1) / W_ROWS_PER_ITER;

    const int tid = threadIdx.x, wn = __builtin_hcu_readfirstlane(tid >> 6);
    const int lane = tid & 63, lane_id = lane & 15, kgrp = lane >> 4;
    const int nb = blockIdx.x, sk = blockIdx.y, cta_n0 = nb * BN, valid_m = min(BM, M);
    const int bk_per_sk = (K / BK_BF16) / SPLIT_K, k_start_b = sk * bk_per_sk * BK_BYTES, stride_k_b = K * 2;

    __shared__ struct {
        alignas(16) int8_t w[2][BN * BK_BYTES];
        alignas(16) int8_t a[2][BM * BK_BYTES];
    } s;

    const u32x4 rsrc_a = make_rsrc_bound(A, static_cast<uint32_t>(M) * stride_k_b);
    const u32x4 rsrc_w = make_rsrc_bound(W + static_cast<int64_t>(cta_n0) * K, static_cast<uint32_t>(BN) * stride_k_b);
    const int r_lane = tid / TH_PER_ROW, c_lane = tid % TH_PER_ROW;
    const int row_k_step = W_ROWS_PER_ITER * stride_k_b, voff0 = r_lane * stride_k_b + c_lane * 16, sub8 = (kgrp & 1) * 8;

    auto wr_off = [&](int i) __attribute__((always_inline)) -> int {
        int r = r_lane + i * W_ROWS_PER_ITER;
        if constexpr (BK_BYTES == 128) return r * 128 + (c_lane ^ (r & 7)) * 16;
        else return r * 256 + (c_lane >> 3) * 128 + ((c_lane & 7) ^ (r & 7)) * 16;
    };
    auto wr_flg = [&](int i) __attribute__((always_inline)) -> int {
        int r = r_lane + i * W_ROWS_PER_ITER;
        if constexpr (BK_BYTES == 128) return (r >> 3) & 1;
        else return ((r >> 3) ^ (r & 1)) & 1;
    };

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
        constexpr int NH = (BK_BYTES == 128) ? 1 : 2;
        #pragma unroll
        for (int h = 0; h < NH; ++h) {
            #pragma unroll
            for (int g = 0; g < 2; ++g) {
                bf16x4 af[M_TILES][2], wf[2][N_TILES];
                #pragma unroll
                for (int k0 = 0; k0 < 2; ++k0) {
                    int c_orig = ((g * 2 + k0) << 1) + (kgrp >> 1);
                    int abase = (BK_BYTES == 128) ? rd_nobc_128(lane_id, c_orig, sub8) : (rd_nobc_256(lane_id, c_orig, sub8) + h * 128);
                    int wbase = (BK_BYTES == 128) ? rd_nobc_128(wn * (N_TILES * 16) + lane_id, c_orig, sub8) : (rd_nobc_256(wn * (N_TILES * 16) + lane_id, c_orig, sub8) + h * 128);
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) af[mt][k0] = *reinterpret_cast<const bf16x4*>(&s.a[buf][abase + mt * 16 * BK_BYTES]);
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) wf[k0][nt] = *reinterpret_cast<const bf16x4*>(&s.w[buf][wbase + nt * 16 * BK_BYTES]);
                }
                #pragma unroll
                for (int k0 = 0; k0 < 2; ++k0)
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt)
                        #pragma unroll
                        for (int nt = 0; nt < N_TILES; ++nt) acc[mt][nt] = HCU_MMAC_BF16(wf[k0][nt], af[mt][k0], acc[mt][nt]);
            }
        }
    };

    issue(k_start_b);
    wait_vmcnt0();
    store(0);
    __syncthreads();
    int buf = 0;
    for (int k_i = 1; k_i < bk_per_sk; ++k_i) {
        issue(k_start_b + k_i * BK_BYTES);
        comp(buf);
        wait_vmcnt0();
        store(buf ^ 1);
        __syncthreads();
        buf ^= 1;
    }
    comp(buf);

    float* P_base = Partials + static_cast<int64_t>(sk) * M * N + cta_n0;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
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

template <int SPLIT_K>
__global__ __launch_bounds__(64)
void router_reduce_64w_k(const float* __restrict__ Partials, float* __restrict__ Out, int M) {
    asm volatile("s_setprio 3\n\t");
    const int m = blockIdx.x, n = blockIdx.y * 64 + threadIdx.x;
    const int64_t plane = static_cast<int64_t>(M) * 384, off = static_cast<int64_t>(m) * 384 + n;
    float sum = 0.0f;
    #pragma unroll
    for (int s = 0; s < SPLIT_K; ++s) sum += Partials[static_cast<int64_t>(s) * plane + off];
    Out[off] = sum;
}

// ~6us dummy kernel to simulate mhc_stage2_dual pre-delay in Wave-3 per-layer dual-stream!
__global__ void delay_6us_k(uint64_t* sink, uint64_t cycles) {
    uint64_t t0 = clock64();
    while (clock64() - t0 < cycles) {}
    if (threadIdx.x == 0 && blockIdx.x == 0 && sink) *sink = t0;
}

extern "C" int run_woa_amax(
    hipStream_t s, const void* X, void* XQ, const void* W, void* XS, const void* SW, void* ZB, void* ZAmax, void* ZQ, void* ZS, int M
) {
    const int G = 8, N_g = 1024, K = 4096;
    hipLaunchKernelGGL(woa_in_quant_u128_z_k, dim3(M, 8), dim3(256), 0, s, (const uint16_t*)X, (int8_t*)XQ, (float*)XS, (int*)ZAmax);
    if (M <= 16) hipLaunchKernelGGL((woa_scoped_amax_k<1, 3, true>), dim3(16, 8), dim3(256), 0, s, (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, (uint16_t*)ZB, (int*)ZAmax, M, G, N_g, K);
    else if (M <= 32) hipLaunchKernelGGL((woa_scoped_amax_k<2, 2, true>), dim3(16, 8), dim3(256), 0, s, (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, (uint16_t*)ZB, (int*)ZAmax, M, G, N_g, K);
    else if (M <= 48) hipLaunchKernelGGL((woa_scoped_amax_k<3, 1, true>), dim3(16, 8), dim3(256), 0, s, (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, (uint16_t*)ZB, (int*)ZAmax, M, G, N_g, K);
    else hipLaunchKernelGGL((woa_scoped_amax_k<4, 1, true>), dim3(16, 8), dim3(256), 0, s, (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, (uint16_t*)ZB, (int*)ZAmax, M, G, N_g, K);
    hipLaunchKernelGGL(woa_out_quant_amax_k, dim3(M, 8), dim3(256), 0, s, (const uint16_t*)ZB, (const float*)ZAmax, (int8_t*)ZQ, (float*)ZS);
    return 0;
}

extern "C" int run_r_v9(hipStream_t s, int kid, const void* A, const void* W, void* Part, void* Out, int M) {
    const int N = 384, K = 5120;
    if (kid == 0) { // bn64_sk16_bk64 noslc
        if (M <= 32) hipLaunchKernelGGL((router_stage1_k<2, 1, 4, 16, 64, false, 2>), dim3(6, 16), dim3(256), 0, s, (const int16_t*)A, (const int16_t*)W, (float*)Part, M, N, K);
        else hipLaunchKernelGGL((router_stage1_k<3, 1, 4, 16, 64, false, 2>), dim3(6, 16), dim3(256), 0, s, (const int16_t*)A, (const int16_t*)W, (float*)Part, M, N, K);
        hipLaunchKernelGGL((router_reduce_64w_k<16>), dim3(M, 6), dim3(64), 0, s, (const float*)Part, (float*)Out, M);
    } else if (kid == 1) { // bn64_sk8_bk128 slc
        if (M <= 32) hipLaunchKernelGGL((router_stage1_k<2, 1, 4, 8, 128, true, 1>), dim3(6, 8), dim3(256), 0, s, (const int16_t*)A, (const int16_t*)W, (float*)Part, M, N, K);
        else hipLaunchKernelGGL((router_stage1_k<3, 1, 4, 8, 128, true, 1>), dim3(6, 8), dim3(256), 0, s, (const int16_t*)A, (const int16_t*)W, (float*)Part, M, N, K);
        hipLaunchKernelGGL((router_reduce_64w_k<8>), dim3(M, 6), dim3(64), 0, s, (const float*)Part, (float*)Out, M);
    } else if (kid == 2) { // bn64_sk10_bk128 slc
        if (M <= 32) hipLaunchKernelGGL((router_stage1_k<2, 1, 4, 10, 128, true, 1>), dim3(6, 10), dim3(256), 0, s, (const int16_t*)A, (const int16_t*)W, (float*)Part, M, N, K);
        else hipLaunchKernelGGL((router_stage1_k<3, 1, 4, 10, 128, true, 1>), dim3(6, 10), dim3(256), 0, s, (const int16_t*)A, (const int16_t*)W, (float*)Part, M, N, K);
        hipLaunchKernelGGL((router_reduce_64w_k<10>), dim3(M, 6), dim3(64), 0, s, (const float*)Part, (float*)Out, M);
    }
    return 0;
}

extern "C" int run_r_s1_only(hipStream_t s, int kid, const void* A, const void* W, void* Part, int M) {
    const int N = 384, K = 5120;
    if (kid == 0) hipLaunchKernelGGL((router_stage1_k<2, 1, 4, 16, 64, false, 2>), dim3(6, 16), dim3(256), 0, s, (const int16_t*)A, (const int16_t*)W, (float*)Part, M, N, K);
    else if (kid == 1) hipLaunchKernelGGL((router_stage1_k<2, 1, 4, 8, 128, true, 1>), dim3(6, 8), dim3(256), 0, s, (const int16_t*)A, (const int16_t*)W, (float*)Part, M, N, K);
    return 0;
}
extern "C" int run_r_red_only(hipStream_t s, int sk, void* Part, void* Out, int M) {
    if (sk == 16) hipLaunchKernelGGL((router_reduce_64w_k<16>), dim3(M, 6), dim3(64), 0, s, (const float*)Part, (float*)Out, M);
    else hipLaunchKernelGGL((router_reduce_64w_k<8>), dim3(M, 6), dim3(64), 0, s, (const float*)Part, (float*)Out, M);
    return 0;
}
extern "C" int run_delay_6us(hipStream_t s, void* sink) {
    hipLaunchKernelGGL(delay_6us_k, dim3(1), dim3(64), 0, s, (uint64_t*)sink, 10000ULL);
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
        src = d + "/pb9.hip"; so = d + "/pb9.so"
        open(src, "w").write(HIP_SRC)
        p = subprocess.run(["/opt/dtk/bin/hipcc", "-std=c++17", "-O3", "-shared", "-fPIC",
                            "--offload-arch=gfx938", "-mcode-object-version=6", "-Wno-return-type-void-func",
                            src, "-o", so], capture_output=True, text=True)
        print("Compile rc:", p.returncode)
        if p.returncode != 0: print(p.stderr[:1500]); return
        lib = ctypes.CDLL(so)
        lib.run_woa_amax.argtypes = [ctypes.c_void_p]*10 + [ctypes.c_int]
        lib.run_r_v9.argtypes = [ctypes.c_void_p, ctypes.c_int] + [ctypes.c_void_p]*4 + [ctypes.c_int]
        lib.run_r_s1_only.argtypes = [ctypes.c_void_p, ctypes.c_int] + [ctypes.c_void_p]*3 + [ctypes.c_int]
        lib.run_r_red_only.argtypes = [ctypes.c_void_p, ctypes.c_int] + [ctypes.c_void_p]*2 + [ctypes.c_int]
        lib.run_delay_6us.argtypes = [ctypes.c_void_p, ctypes.c_void_p]

        ws = [torch.randint(-128, 128, (8192, 4096), dtype=torch.int8, device="cuda") for _ in range(4)]
        wss = [torch.rand((8192, 1), dtype=torch.float32, device="cuda") * 0.02 + 0.001 for _ in range(4)]

        print("\n=== WO-A atomicMax + grid=(M,8) out_quant (M=1..64) ===")
        for m in [1, 6, 12, 18, 24, 30, 42, 48, 64]:
            x = torch.randn((m, 8, 4096), dtype=torch.bfloat16, device="cuda")
            xq = torch.empty((m * 8, 4096), dtype=torch.int8, device="cuda")
            xs = torch.empty((m * 8,), dtype=torch.float32, device="cuda")
            zb = torch.empty((m, 8, 1024), dtype=torch.bfloat16, device="cuda")
            zamax = torch.empty((m,), dtype=torch.int32, device="cuda")
            zq = torch.empty((m, 8192), dtype=torch.int8, device="cuda")
            zs = torch.empty((m, 1), dtype=torch.float32, device="cuda")
            lib.run_woa_amax(torch.cuda.current_stream().cuda_stream, x.data_ptr(), xq.data_ptr(), ws[0].data_ptr(), xs.data_ptr(), wss[0].data_ptr(), zb.data_ptr(), zamax.data_ptr(), zq.data_ptr(), zs.data_ptr(), m)
            if m <= 48:
                rzq, rzs = ref_mod.grouped_projection_quantized(x, ws[0], wss[0])
                assert torch.equal(zq, rzq), f"amax zq mismatch M={m}"
                assert torch.equal(zs, rzs), f"amax zs mismatch M={m}"
            idx = [0]
            def fn_w():
                i = idx[0] % 4; idx[0] += 1
                lib.run_woa_amax(torch.cuda.current_stream().cuda_stream, x.data_ptr(), xq.data_ptr(), ws[i].data_ptr(), xs.data_ptr(), wss[i].data_ptr(), zb.data_ptr(), zamax.data_ptr(), zq.data_ptr(), zs.data_ptr(), m)
            ms_w = bench(fn_w)
            print(f"M={m:2d} | WOA_amax={ms_w:.3f}ms ({ms_w*25:.2f}us)")

        print("\n=== Router Stage1 vs Reduce Breakdown & Wave-3 Per-Layer Dual-Stream (M=24, 48) ===")
        r_ws = [torch.randn((384, 5120), dtype=torch.bfloat16, device="cuda") for _ in range(8)]
        ws_up = [torch.randint(-64, 64, (4608, 5120), dtype=torch.int8, device="cuda") for _ in range(4)]
        sw_up = torch.ones((4608, 1), dtype=torch.float32, device="cuda")
        ws_dn = [torch.randint(-64, 64, (5120, 2304), dtype=torch.int8, device="cuda") for _ in range(4)]
        sw_dn = torch.ones((5120, 1), dtype=torch.float32, device="cuda")
        aux_s, main_s = torch.cuda.Stream(), torch.cuda.Stream()
        sink = torch.zeros((1,), dtype=torch.int64, device="cuda")

        for m in [24, 48]:
            a_r = torch.randn((m, 5120), dtype=torch.bfloat16, device="cuda")
            part = torch.empty((16, m, 384), dtype=torch.float32, device="cuda")
            out = torch.empty((m, 384), dtype=torch.float32, device="cuda")
            a_mlp = torch.randint(-64, 64, (m, 5120), dtype=torch.int8, device="cuda")
            sa_mlp = torch.ones((m, 1), dtype=torch.float32, device="cuda")
            q_act = torch.empty((m, 2304), dtype=torch.int8, device="cuda")
            qs_act = torch.empty((m, 1), dtype=torch.float32, device="cuda")

            # Check F.linear (hipBLASLt BF16 -> FP32) Solo
            idx = [0]
            ms_blas = bench(lambda: torch.mm(a_r, r_ws[0].t(), out_dtype=torch.float32))
            print(f"M={m} torch.mm(out=fp32) Solo={ms_blas:.3f}ms ({ms_blas*25:.2f}us)")

            # Setup Gate-4 aux graphs
            with torch.cuda.stream(aux_s):
                for _ in range(3):
                    up = try_scaled_mm(a_mlp, ws_up[0], sa_mlp, sw_up); lightop_fuse(up, 10.0, output=q_act, scales=qs_act); try_scaled_mm(q_act, ws_dn[0], qs_act, sw_dn)
            torch.cuda.synchronize()
            g_aux_head = torch.cuda.CUDAGraph()
            with torch.cuda.stream(aux_s):
                with torch.cuda.graph(g_aux_head, stream=aux_s):
                    for l in range(40):
                        up = try_scaled_mm(a_mlp, ws_up[l%4], sa_mlp, sw_up); lightop_fuse(up, 10.0, output=q_act, scales=qs_act); try_scaled_mm(q_act, ws_dn[l%4], qs_act, sw_dn)
            g_aux160 = torch.cuda.CUDAGraph()
            with torch.cuda.stream(aux_s):
                with torch.cuda.graph(g_aux160, stream=aux_s):
                    for l in range(160):
                        up = try_scaled_mm(a_mlp, ws_up[l%4], sa_mlp, sw_up); lightop_fuse(up, 10.0, output=q_act, scales=qs_act); try_scaled_mm(q_act, ws_dn[l%4], qs_act, sw_dn)
            torch.cuda.synchronize()

            if m == 24:
                for label, fn_run in [
                    ("s1_bn64_sk16", lambda l: lib.run_r_s1_only(torch.cuda.current_stream().cuda_stream, 0, a_r.data_ptr(), r_ws[l%8].data_ptr(), part.data_ptr(), m)),
                    ("red_sk16", lambda l: lib.run_r_red_only(torch.cuda.current_stream().cuda_stream, 16, part.data_ptr(), out.data_ptr(), m)),
                    ("s1_bn64_sk8", lambda l: lib.run_r_s1_only(torch.cuda.current_stream().cuda_stream, 1, a_r.data_ptr(), r_ws[l%8].data_ptr(), part.data_ptr(), m)),
                    ("red_sk8", lambda l: lib.run_r_red_only(torch.cuda.current_stream().cuda_stream, 8, part.data_ptr(), out.data_ptr(), m)),
                    ("hipBLASLt", lambda l: torch.mm(a_r, r_ws[l%8].t(), out_dtype=torch.float32)),
                ]:
                    g_r = torch.cuda.CUDAGraph()
                    with torch.cuda.stream(main_s):
                        for _ in range(3): fn_run(0)
                        with torch.cuda.graph(g_r, stream=main_s):
                            for l in range(40): fn_run(l)
                    es, ee = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    ts_s = []
                    for _ in range(8):
                        with torch.cuda.stream(main_s): es.record(main_s); g_r.replay(); ee.record(main_s)
                        torch.cuda.synchronize(); ts_s.append(es.elapsed_time(ee))
                    ts_s.sort()
                    ev_t0, ev_act, ev_done = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
                    rs = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
                    re = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
                    cs = []
                    for _ in range(6):
                        torch.cuda.synchronize()
                        with torch.cuda.stream(main_s): ev_t0.record(main_s)
                        with torch.cuda.stream(aux_s): aux_s.wait_event(ev_t0); g_aux_head.replay(); ev_act.record(aux_s); g_aux160.replay(); ev_done.record(aux_s)
                        with torch.cuda.stream(main_s):
                            main_s.wait_event(ev_act)
                            for k in range(5): rs[k].record(main_s); g_r.replay(); re[k].record(main_s)
                            main_s.wait_event(ev_done)
                        torch.cuda.synchronize()
                        cs.append((sum(rs[k].elapsed_time(re[k]) for k in range(5))/5.0, ev_act.elapsed_time(ev_done)))
                    cs.sort()
                    print(f"M=24 {label:14s} | Solo={ts_s[4]*25:.2f}us | Conc={cs[3][0]*25:.2f}us | AuxConc={cs[3][1]:.3f}ms")

            # Wave-3 Exact Per-Layer Contention Graph (40L: mhc_fork -> aux runs SharedGateUp+swiglu+SharedDown, main waits 6us then runs Router -> join!)
            evs = [[torch.cuda.Event() for _ in range(40)] for _ in range(2)]
            for rname, rfn in [
                ("TRA121_Triton", lambda l: r_mod.project(a_r, r_ws[l%8])),
                ("HIP_bn64_sk16", lambda l: lib.run_r_v9(torch.cuda.current_stream().cuda_stream, 0, a_r.data_ptr(), r_ws[l%8].data_ptr(), part.data_ptr(), out.data_ptr(), m)),
                ("HIP_bn64_sk8",  lambda l: lib.run_r_v9(torch.cuda.current_stream().cuda_stream, 1, a_r.data_ptr(), r_ws[l%8].data_ptr(), part.data_ptr(), out.data_ptr(), m)),
                ("HIP_bn64_sk10", lambda l: lib.run_r_v9(torch.cuda.current_stream().cuda_stream, 2, a_r.data_ptr(), r_ws[l%8].data_ptr(), part.data_ptr(), out.data_ptr(), m)),
            ]:
                with torch.cuda.stream(main_s):
                    for _ in range(3): rfn(0)
                torch.cuda.synchronize()
                g_w3 = torch.cuda.CUDAGraph()
                ev_start, ev_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                with torch.cuda.stream(main_s):
                    with torch.cuda.graph(g_w3, stream=main_s):
                        for l in range(40):
                            evs[0][l].record(main_s)
                            with torch.cuda.stream(aux_s):
                                aux_s.wait_event(evs[0][l])
                                up = try_scaled_mm(a_mlp, ws_up[l%4], sa_mlp, sw_up); lightop_fuse(up, 10.0, output=q_act, scales=qs_act); try_scaled_mm(q_act, ws_dn[l%4], qs_act, sw_dn)
                                evs[1][l].record(aux_s)
                            lib.run_delay_6us(torch.cuda.current_stream().cuda_stream, sink.data_ptr())
                            rfn(l)
                            main_s.wait_event(evs[1][l])
                for _ in range(4):
                    with torch.cuda.stream(main_s): g_w3.replay()
                torch.cuda.synchronize()
                tot_w = []
                for _ in range(12):
                    with torch.cuda.stream(main_s):
                        ev_start.record(main_s); g_w3.replay(); ev_end.record(main_s)
                    torch.cuda.synchronize()
                    tot_w.append(ev_start.elapsed_time(ev_end))
                tot_w.sort()
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                    with torch.cuda.stream(main_s): g_w3.replay()
                    torch.cuda.synchronize()
                r_us = 0.0
                for evt in prof.key_averages():
                    if "router" in evt.key.lower():
                        r_us += evt.self_device_time_total
                print(f"Wave3PerLayer M={m:2d} {rname:14s} | Router40L={r_us/1000:.3f}ms ({r_us/40:.2f}us) | DualGraph40L={tot_w[6]:.3f}ms")

if __name__ == "__main__":
    main()
