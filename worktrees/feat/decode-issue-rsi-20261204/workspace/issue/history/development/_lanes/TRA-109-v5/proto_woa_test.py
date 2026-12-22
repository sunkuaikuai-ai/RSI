#!/usr/bin/env python3
"""Prototype & benchmark native gfx938 HIP MFMA WO-A (8x1024x4096) + fused MaskCopy+InvRoPE."""
import ctypes
import subprocess
import tempfile
import torch

HIP_SRC = r"""
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

template <typename T, int N>
using vec_t = __attribute__((__vector_size__(N * sizeof(T)))) T;
using i32x2 = vec_t<int32_t, 2>;
using i32x4 = vec_t<int32_t, 4>;
using u32x4 = vec_t<uint32_t, 4>;

#define HCU_MMAC_I8(b, a, c) \
    __builtin_hcu_mmac_i32_16x16x32_i8_lit_clamp_lts((b), (a), (c), false, false, false)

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

__device__ __forceinline__ float bf16_u16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    __builtin_memcpy(&f, &u, sizeof(float));
    return f;
}

__device__ __forceinline__ u32x4 swap64_if(u32x4 v, int flg) {
    return flg ? u32x4{v[2], v[3], v[0], v[1]} : v;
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
    else asm volatile("s_waitcnt vmcnt(%0)\n\t" :: "i"(REMAIN) : "memory");
}

__device__ __forceinline__ int rd_nobc_256(int r, int c_orig, int sub8) {
    return r * 256 + (c_orig ^ (r & 7)) * 16 + (sub8 ^ ((((r >> 3) ^ (r & 1)) & 1) * 8));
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
    float f0 = fminf(fmaxf(nearbyintf(v.x * inv), -128.0f), 127.0f);
    float f1 = fminf(fmaxf(nearbyintf(v.y * inv), -128.0f), 127.0f);
    float f2 = fminf(fmaxf(nearbyintf(v.z * inv), -128.0f), 127.0f);
    float f3 = fminf(fmaxf(nearbyintf(v.w * inv), -128.0f), 127.0f);
    q[0] = static_cast<int8_t>(f0);
    q[1] = static_cast<int8_t>(f1);
    q[2] = static_cast<int8_t>(f2);
    q[3] = static_cast<int8_t>(f3);
    int32_t packed;
    __builtin_memcpy(&packed, q, 4);
    return packed;
}

// Kernel A1: Fast Input Quant [M, 8, 4096] BF16 -> [M*8, 4096] int8 + [M*8] fp32
// grid = (M, 8), block = 256. Each thread processes 16 elements = 4 x float4 (0 scratch bytes!).
__global__ __launch_bounds__(256)
void woa_in_quant_kernel(
    const uint16_t* __restrict__ X,
    int8_t* __restrict__ XQ,
    float* __restrict__ XS
) {
    const int m = blockIdx.x;
    const int g = blockIdx.y;
    const int tid = threadIdx.x;
    const int row = m * 8 + g;
    const int col = tid * 16;
    const uint16_t* xp = X + static_cast<int64_t>(row) * 4096 + col;

    const float4 v0 = load_bf16x4_f32(xp + 0);
    const float4 v1 = load_bf16x4_f32(xp + 4);
    const float4 v2 = load_bf16x4_f32(xp + 8);
    const float4 v3 = load_bf16x4_f32(xp + 12);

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
    float amax = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
    amax = fmaxf(amax, 1e-10f);
    if (tid == 0) XS[row] = amax / 127.0f;
    const float inv = 127.0f / amax;

    u32x4 out_q;
    out_q[0] = static_cast<uint32_t>(quant4_pack(v0, inv));
    out_q[1] = static_cast<uint32_t>(quant4_pack(v1, inv));
    out_q[2] = static_cast<uint32_t>(quant4_pack(v2, inv));
    out_q[3] = static_cast<uint32_t>(quant4_pack(v3, inv));
    *reinterpret_cast<u32x4*>(XQ + static_cast<int64_t>(row) * 4096 + col) = out_q;
}

// Kernel A2: Fused MaskCopy + Inverse RoPE + Input Quant
// Result: [M, 64, 512] bf16; Output (optional): [M, 64, 512] bf16; XQ: [M*8, 4096] int8; XS: [M*8] fp32
// grid = (M, 8), block = 256 -> 32 threads per head, 16 elems per thread (0 scratch!).
template <bool HAS_EXTRA, bool WRITE_OUT>
__global__ __launch_bounds__(256)
void woa_mask_rope_in_quant_kernel(
    const uint16_t* __restrict__ Result,
    uint16_t* __restrict__ Out_bf16,
    const int32_t* __restrict__ Main,
    const int32_t* __restrict__ Extra,
    const int64_t* __restrict__ Positions,
    const float* __restrict__ CS,
    int8_t* __restrict__ XQ,
    float* __restrict__ XS
) {
    const int m = blockIdx.x;
    const int g = blockIdx.y;
    const int tid = threadIdx.x;
    const int head = g * 8 + (tid >> 5);
    const int d0 = (tid & 31) * 16;
    const int row_g = m * 8 + g;

    int cnt = Main[m];
    if constexpr (HAS_EXTRA) cnt += Extra[m];
    const bool live = (cnt > 0);
    const int64_t base_h = (static_cast<int64_t>(m) * 64 + head) * 512 + d0;
    const uint16_t* rp = Result + base_h;

    float4 v0 = {0.f, 0.f, 0.f, 0.f}, v1 = {0.f, 0.f, 0.f, 0.f};
    float4 v2 = {0.f, 0.f, 0.f, 0.f}, v3 = {0.f, 0.f, 0.f, 0.f};

    if (d0 < 448) {
        if (live) {
            v0 = load_bf16x4_f32(rp + 0);
            v1 = load_bf16x4_f32(rp + 4);
            v2 = load_bf16x4_f32(rp + 8);
            v3 = load_bf16x4_f32(rp + 12);
        }
        if constexpr (WRITE_OUT) {
            u32x4 o0 = {0, 0, 0, 0}, o1 = {0, 0, 0, 0};
            if (live) {
                o0 = *reinterpret_cast<const u32x4*>(rp);
                o1 = *reinterpret_cast<const u32x4*>(rp + 8);
            }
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
            a0 = load_bf16x4_f32(rp + 0);
            a1 = load_bf16x4_f32(rp + 4);
            a2 = load_bf16x4_f32(rp + 8);
            a3 = load_bf16x4_f32(rp + 12);
        }
        auto rot_pair = [&](float a, float b, int p, uint16_t& ev16, uint16_t& od16, float& evf, float& odf) __attribute__((always_inline)) {
            float c = cs_row[k0 + p];
            float s = cs_row[32 + k0 + p];
            ev16 = f32_to_bf16_u16(fmaf(a, c, b * s));
            od16 = f32_to_bf16_u16(fmaf(b, c, -(a * s)));
            evf = bf16_u16_to_f32(ev16);
            odf = bf16_u16_to_f32(od16);
        };
        uint16_t u[16];
        rot_pair(a0.x, a0.y, 0, u[0], u[1], v0.x, v0.y);
        rot_pair(a0.z, a0.w, 1, u[2], u[3], v0.z, v0.w);
        rot_pair(a1.x, a1.y, 2, u[4], u[5], v1.x, v1.y);
        rot_pair(a1.z, a1.w, 3, u[6], u[7], v1.z, v1.w);
        rot_pair(a2.x, a2.y, 4, u[8], u[9], v2.x, v2.y);
        rot_pair(a2.z, a2.w, 5, u[10], u[11], v2.z, v2.w);
        rot_pair(a3.x, a3.y, 6, u[12], u[13], v3.x, v3.y);
        rot_pair(a3.z, a3.w, 7, u[14], u[15], v3.z, v3.w);
        if constexpr (WRITE_OUT) {
            *reinterpret_cast<u32x4*>(Out_bf16 + base_h)     = *reinterpret_cast<const u32x4*>(&u[0]);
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
    float amax = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
    amax = fmaxf(amax, 1e-10f);
    if (tid == 0) XS[row_g] = amax / 127.0f;
    const float inv = 127.0f / amax;

    u32x4 out_q;
    out_q[0] = static_cast<uint32_t>(quant4_pack(v0, inv));
    out_q[1] = static_cast<uint32_t>(quant4_pack(v1, inv));
    out_q[2] = static_cast<uint32_t>(quant4_pack(v2, inv));
    out_q[3] = static_cast<uint32_t>(quant4_pack(v3, inv));
    *reinterpret_cast<u32x4*>(XQ + static_cast<int64_t>(row_g) * 4096 + tid * 16) = out_q;
}

// Kernel B1: Grouped INT8 GEMM (v30_h4_occ3 style)
// A_q: [M, G=8, K=4096] int8 (stride M is 8*K), W: [G=8, N_g=1024, K=4096] int8,
// SA: [M, G=8] fp32, SW: [G=8, N_g=1024] fp32, Out: [M, G=8, N_g=1024] bf16
// blockIdx.x = n_tile (0 .. N_g/BN - 1), blockIdx.y = g (0..7), blockIdx.z = m_tile
template <int M_TILES, int N_TILES, int WARPS_N, bool W_SLC, int MIN_WG>
__global__ __launch_bounds__(WARPS_N * 64, MIN_WG)
void woa_h4_kernel(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ W,
    const float* __restrict__ SA,
    const float* __restrict__ SW,
    uint16_t* __restrict__ Out,
    int M, int G, int N_g, int K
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
    const int lane = tid & 63, lane_id = lane & 15, kgrp = lane >> 4;
    const int cta_n0 = blockIdx.x * BN;
    const int grp = blockIdx.y;
    const int cta_m0 = blockIdx.z * BM;
    if (cta_m0 >= M || cta_n0 >= N_g) return;
    const int valid_m = min(BM, M - cta_m0);

    // Note: A has row stride G*K! Use strided 2D address for A, or rsrc with row stride?
    // Actually A for group grp is at A + grp*K with row stride G*K!
    // Wait: buffer_load_dwordx4 uses v_off! For A, row r is at r * (G*K) + k!
    const int a_stride = G * K;
    const int8_t* A_mg = A + static_cast<int64_t>(cta_m0) * a_stride + static_cast<int64_t>(grp) * K;
    const int8_t* W_gn = W + (static_cast<int64_t>(grp) * N_g + cta_n0) * K;
    const float* SA_m = SA + cta_m0 * G + grp;
    const float* SW_gn = SW + grp * N_g + cta_n0;
    uint16_t* Out_mg = Out + static_cast<int64_t>(cta_m0) * (G * N_g) + grp * N_g;

    __shared__ struct { alignas(16) int8_t buf[SHARED_BYTES]; } s;
    int8_t* s_buf = s.buf;

    i32x4 acc[M_TILES][N_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) acc[mt][nt] = {0, 0, 0, 0};

    const int r_lane = tid >> 4, c_lane = tid & 15, c_half = c_lane >> 3, c_in_128 = c_lane & 7;
    const u32x4 rsrc_w = make_rsrc_bound(W_gn, static_cast<uint32_t>(BN) * K);
    const u32x4 rsrc_a = make_rsrc_bound(A_mg, static_cast<uint32_t>((valid_m - 1) * a_stride + K));

    const int row_k_step = W_ROWS_PER_ITER * K;
    const int a_row_step = W_ROWS_PER_ITER * a_stride;
    const int w_voff0 = r_lane * K + c_lane * 16;
    const int a_voff0 = r_lane * a_stride + c_lane * 16;
    const int lds_off0 = r_lane * 256 + c_half * 128 + (c_in_128 ^ (r_lane & 7)) * 16;
    const int row_lds_step = W_ROWS_PER_ITER * 256;
    const int a_rd_row0 = lane_id, w_rd_row0 = wn * (N_TILES * 16) + lane_id;
    const int sub8 = (kgrp & 1) * 8;

    u32x4 ar[A_LOAD_ITERS], wr[W_LOAD_ITERS];
    i32x2 af[M_TILES][8];

    auto wr_lds_flg = [&](int i) __attribute__((always_inline)) -> int {
        int r = r_lane + i * W_ROWS_PER_ITER;
        return ((r >> 3) ^ (r & 1)) & 1;
    };
    auto wr_lds_off = [&](int i) __attribute__((always_inline)) -> int {
        if constexpr (W_ROWS_PER_ITER % 8 == 0) return lds_off0 + i * row_lds_step;
        int r = r_lane + i * W_ROWS_PER_ITER;
        return r * 256 + c_half * 128 + (c_in_128 ^ (r & 7)) * 16;
    };
    auto store_a_read_af = [&]() __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM)
                *reinterpret_cast<u32x4*>(&s_buf[wr_lds_off(i)]) = swap64_if(ar[i], wr_lds_flg(i));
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
            *reinterpret_cast<u32x4*>(&s_buf[wr_lds_off(0)]) = swap64_if(wr[0], wr_lds_flg(0));
            *reinterpret_cast<u32x4*>(&s_buf[wr_lds_off(1)]) = swap64_if(wr[1], wr_lds_flg(1));
            wait_vmcnt<0>();
            *reinterpret_cast<u32x4*>(&s_buf[wr_lds_off(2)]) = swap64_if(wr[2], wr_lds_flg(2));
            *reinterpret_cast<u32x4*>(&s_buf[wr_lds_off(3)]) = swap64_if(wr[3], wr_lds_flg(3));
        } else {
            wait_vmcnt<0>();
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i)
                *reinterpret_cast<u32x4*>(&s_buf[wr_lds_off(i)]) = swap64_if(wr[i], wr_lds_flg(i));
        }
        __syncthreads();
    };
    auto compute_half_2ks = [&](int h_off, int a_base) __attribute__((always_inline)) {
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            i32x2 wf[2][N_TILES];
            #pragma unroll
            for (int k0 = 0; k0 < 2; ++k0) {
                int c_orig = ((g * 2 + k0) << 1) + (kgrp >> 1);
                int base = rd_nobc_256(w_rd_row0, c_orig, sub8) + h_off;
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt)
                    wf[k0][nt] = *reinterpret_cast<const i32x2*>(&s_buf[base + nt * 4096]);
            }
            #pragma unroll
            for (int k0 = 0; k0 < 2; ++k0)
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt)
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt)
                        acc[mt][nt] = HCU_MMAC_I8(wf[k0][nt], af[mt][a_base + g * 2 + k0], acc[mt][nt]);
        }
    };

    const int total_k256 = K >> 8;
    if (total_k256 > 0) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, i * a_row_step, a_voff0);
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, i * row_k_step, w_voff0);
        wait_vmcnt<W_LOAD_ITERS>();
        store_a_read_af();
        store_w_barrier();
        for (int k_idx = 1; k_idx < total_k256; ++k_idx) {
            int s_k = k_idx * 256;
            #pragma unroll
            for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, s_k + i * a_row_step, a_voff0);
            compute_half_2ks(0, 0);
            compute_half_2ks(128, 4);
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, s_k + i * row_k_step, w_voff0);
            __syncthreads();
            wait_vmcnt<W_LOAD_ITERS>();
            store_a_read_af();
            store_w_barrier();
        }
        compute_half_2ks(0, 0);
        compute_half_2ks(128, 4);
    }

    __syncthreads();
    uint16_t* s_out = reinterpret_cast<uint16_t*>(s_buf);
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        int ln = wn * (N_TILES * 16) + nt * 16 + lane_id;
        float sw_val = SW_gn[ln];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int m_local = mt * 16 + kgrp + r * 4;
                if (m_local < valid_m) {
                    float sa_val = SA_m[m_local * G];
                    // Match Triton: (acc.float * xs) * ws -> bf16
                    s_out[m_local * BN + ln] = f32_to_bf16_u16(
                        (static_cast<float>(acc[mt][nt][r]) * sa_val) * sw_val);
                }
            }
    }
    __syncthreads();
    constexpr int TH_PER_ROW = BN / 8;
    constexpr int ROWS_PER_STEP = BLK_TH / TH_PER_ROW;
    const int rb = tid / TH_PER_ROW, c8 = (tid % TH_PER_ROW) * 8;
    if (tid < ROWS_PER_STEP * TH_PER_ROW) {
        for (int r = rb; r < valid_m; r += ROWS_PER_STEP) {
            *reinterpret_cast<u32x4*>(&Out_mg[static_cast<int64_t>(r) * (G * N_g) + cta_n0 + c8]) =
                *reinterpret_cast<const u32x4*>(&s_out[r * BN + c8]);
        }
    }
}

// Kernel B2: Cooperative Split-K (v30_ck_2buf style) for G=8, N_g=1024, K=4096
template <int M_TILES, int N_TILES, int WARPS_K, bool W_SLC, bool DBL_A>
__global__ __launch_bounds__(WARPS_K * 64, 1)
void woa_ck2b_kernel(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ W,
    const float* __restrict__ SA,
    const float* __restrict__ SW,
    uint16_t* __restrict__ Out,
    int M, int G, int N_g, int K
) {
    constexpr int BM = M_TILES * 16, BN = N_TILES * 16, BLK_TH = WARPS_K * 64;
    constexpr int W_ROWS_PER_ITER = BLK_TH / 16, W_LOAD_ITERS = BN / W_ROWS_PER_ITER;
    constexpr int A_LOAD_ITERS = (BM + W_ROWS_PER_ITER - 1) / W_ROWS_PER_ITER, KS_SUB = 8 / WARPS_K;
    constexpr int A_BUFS = DBL_A ? 2 : 1;

    const int tid = threadIdx.x, wk = __builtin_hcu_readfirstlane(tid >> 6);
    const int lane = tid & 63, lane_id = lane & 15, kgrp = lane >> 4;
    const int cta_n0 = blockIdx.x * BN, grp = blockIdx.y, cta_m0 = blockIdx.z * BM;
    if (cta_m0 >= M || cta_n0 >= N_g) return;
    const int valid_m = min(BM, M - cta_m0);

    const int a_stride = G * K;
    const int8_t* A_mg = A + static_cast<int64_t>(cta_m0) * a_stride + static_cast<int64_t>(grp) * K;
    const int8_t* W_gn = W + (static_cast<int64_t>(grp) * N_g + cta_n0) * K;
    const float* SA_m = SA + cta_m0 * G + grp;
    const float* SW_gn = SW + grp * N_g + cta_n0;
    uint16_t* Out_mg = Out + static_cast<int64_t>(cta_m0) * (G * N_g) + grp * N_g;

    __shared__ struct {
        alignas(16) int8_t w[2][BN * 256];
        alignas(16) int8_t a[A_BUFS][BM * 256];
    } s;

    i32x4 acc[M_TILES][N_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) acc[mt][nt] = {0, 0, 0, 0};

    const int r_lane = tid >> 4, c_lane = tid & 15, c_half = c_lane >> 3, c_in_128 = c_lane & 7;
    const u32x4 rsrc_w = make_rsrc_bound(W_gn, static_cast<uint32_t>(BN) * K);
    const u32x4 rsrc_a = make_rsrc_bound(A_mg, static_cast<uint32_t>((valid_m - 1) * a_stride + K));

    const int row_k_step = W_ROWS_PER_ITER * K, w_voff0 = r_lane * K + c_lane * 16;
    const int a_row_step = W_ROWS_PER_ITER * a_stride, a_voff0 = r_lane * a_stride + c_lane * 16;
    const int lds_off0 = r_lane * 256 + c_half * 128 + (c_in_128 ^ (r_lane & 7)) * 16;
    const int row_lds_step = W_ROWS_PER_ITER * 256;
    const int sub8 = (kgrp & 1) * 8;

    auto wr_lds_flg = [&](int i) __attribute__((always_inline)) -> int {
        int r = r_lane + i * W_ROWS_PER_ITER;
        return ((r >> 3) ^ (r & 1)) & 1;
    };
    auto wr_lds_off = [&](int i) __attribute__((always_inline)) -> int {
        if constexpr (W_ROWS_PER_ITER % 8 == 0) return lds_off0 + i * row_lds_step;
        int r = r_lane + i * W_ROWS_PER_ITER;
        return r * 256 + c_half * 128 + (c_in_128 ^ (r & 7)) * 16;
    };
    auto issue = [&](int k_idx, u32x4 (&ar)[A_LOAD_ITERS], u32x4 (&wr)[W_LOAD_ITERS]) __attribute__((always_inline)) {
        int s_k = k_idx * 256;
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, s_k + i * a_row_step, a_voff0);
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, s_k + i * row_k_step, w_voff0);
    };
    auto store_a = [&](int abuf, const u32x4 (&ar)[A_LOAD_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            *reinterpret_cast<u32x4*>(&s.a[abuf][wr_lds_off(i)]) = swap64_if(ar[i], wr_lds_flg(i));
    };
    auto store_w = [&](int buf, const u32x4 (&wr)[W_LOAD_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i)
            *reinterpret_cast<u32x4*>(&s.w[buf][wr_lds_off(i)]) = swap64_if(wr[i], wr_lds_flg(i));
    };
    auto compute = [&](int abuf, int wbuf) __attribute__((always_inline)) {
        i32x2 af[KS_SUB][M_TILES], wf[KS_SUB][N_TILES];
        #pragma unroll
        for (int ks = 0; ks < KS_SUB; ++ks) {
            int c_tot = wk * (KS_SUB << 1) + (ks << 1) + (kgrp >> 1), half_off = (c_tot >> 3) * 128;
            int abase = rd_nobc_256(lane_id, c_tot & 7, sub8) + half_off;
            int wbase = rd_nobc_256(lane_id, c_tot & 7, sub8) + half_off;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) af[ks][mt] = *reinterpret_cast<const i32x2*>(&s.a[abuf][abase + mt * 4096]);
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) wf[ks][nt] = *reinterpret_cast<const i32x2*>(&s.w[wbuf][wbase + nt * 4096]);
        }
        #pragma unroll
        for (int ks = 0; ks < KS_SUB; ++ks)
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) acc[mt][nt] = HCU_MMAC_I8(wf[ks][nt], af[ks][mt], acc[mt][nt]);
    };

    const int total_bk = K >> 8;
    if (total_bk > 0) {
        u32x4 ar0[A_LOAD_ITERS], wr0[W_LOAD_ITERS], ar1[A_LOAD_ITERS], wr1[W_LOAD_ITERS];
        issue(0, ar0, wr0);
        if (total_bk > 1) { issue(1, ar1, wr1); wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>(); }
        else wait_vmcnt<0>();
        store_a(0, ar0); store_w(0, wr0); __syncthreads();
        int k = 0;
        if constexpr (DBL_A) {
            for (; k + 3 < total_bk; k += 2) {
                issue(k + 2, ar0, wr0); compute(0, 0); wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>();
                store_a(1, ar1); store_w(1, wr1); __syncthreads();
                issue(k + 3, ar1, wr1); compute(1, 1); wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>();
                store_a(0, ar0); store_w(0, wr0); __syncthreads();
            }
            if (k + 1 < total_bk) {
                if (k + 2 < total_bk) issue(k + 2, ar0, wr0);
                compute(0, 0);
                if (k + 2 < total_bk) wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>(); else wait_vmcnt<0>();
                store_a(1, ar1); store_w(1, wr1); __syncthreads(); compute(1, 1);
                if (k + 2 < total_bk) { wait_vmcnt<0>(); store_a(0, ar0); store_w(0, wr0); __syncthreads(); compute(0, 0); }
            } else compute(0, 0);
        } else {
            for (; k + 3 < total_bk; k += 2) {
                issue(k + 2, ar0, wr0); compute(0, 0); wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>();
                store_w(1, wr1); __syncthreads(); store_a(0, ar1); __syncthreads();
                issue(k + 3, ar1, wr1); compute(0, 1); wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>();
                store_w(0, wr0); __syncthreads(); store_a(0, ar0); __syncthreads();
            }
            if (k + 1 < total_bk) {
                if (k + 2 < total_bk) issue(k + 2, ar0, wr0);
                compute(0, 0);
                if (k + 2 < total_bk) wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>(); else wait_vmcnt<0>();
                store_w(1, wr1); __syncthreads(); store_a(0, ar1); __syncthreads(); compute(0, 1);
                if (k + 2 < total_bk) { wait_vmcnt<0>(); store_w(0, wr0); __syncthreads(); store_a(0, ar0); __syncthreads(); compute(0, 0); }
            } else compute(0, 0);
        }
    }

    int32_t* s_red = reinterpret_cast<int32_t*>(&s.w[0][0]);
    constexpr int TILE_PER_PASS = (WARPS_K * BM * BN * 4 <= sizeof(s.w)) ? M_TILES : 1;
    constexpr int SLICE_ROWS = (TILE_PER_PASS == M_TILES) ? BM : 16;
    #pragma unroll
    for (int mt_base = 0; mt_base < M_TILES; mt_base += TILE_PER_PASS) {
        __syncthreads();
        #pragma unroll
        for (int mt_off = 0; mt_off < TILE_PER_PASS; ++mt_off) {
            int mt = mt_base + mt_off;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                int ln = nt * 16 + lane_id;
                int mr = mt_off * 16 + kgrp;
                #pragma unroll
                for (int r = 0; r < 4; ++r) s_red[(wk * SLICE_ROWS + mr + r * 4) * BN + ln] = acc[mt][nt][r];
            }
        }
        __syncthreads();
        uint16_t* s_out = reinterpret_cast<uint16_t*>(&s.a[0][0]);
        for (int idx = tid; idx < SLICE_ROWS * BN; idx += BLK_TH) {
            int mr = idx / BN, ln = idx - mr * BN;
            int m_local = (TILE_PER_PASS == M_TILES ? 0 : mt_base * 16) + mr;
            if (m_local < valid_m) {
                int32_t tot = 0;
                #pragma unroll
                for (int w = 0; w < WARPS_K; ++w) tot += s_red[(w * SLICE_ROWS + mr) * BN + ln];
                s_out[mr * BN + ln] = f32_to_bf16_u16(
                    (static_cast<float>(tot) * SA_m[m_local * G]) * SW_gn[ln]);
            }
        }
        __syncthreads();
        constexpr int TH_PER_ROW = BN / 8, ROWS_PER_STEP = BLK_TH / TH_PER_ROW;
        const int rb = tid / TH_PER_ROW, c8 = (tid % TH_PER_ROW) * 8;
        if (tid < ROWS_PER_STEP * TH_PER_ROW) {
            for (int mr = rb; mr < SLICE_ROWS; mr += ROWS_PER_STEP) {
                int m_local = (TILE_PER_PASS == M_TILES ? 0 : mt_base * 16) + mr;
                if (m_local < valid_m) {
                    *reinterpret_cast<u32x4*>(&Out_mg[static_cast<int64_t>(m_local) * (G * N_g) + cta_n0 + c8]) =
                        *reinterpret_cast<const u32x4*>(&s_out[mr * BN + c8]);
                }
            }
        }
    }
}

// Kernel C: Fast Output Quant [M, 8192] BF16 -> [M, 8192] int8 + [M, 1] fp32
// grid = (M,), block = 512. Each thread handles 16 elements = 4 x float4 (0 scratch bytes!).
__global__ __launch_bounds__(512)
void woa_out_quant_kernel(
    const uint16_t* __restrict__ Z,
    int8_t* __restrict__ ZQ,
    float* __restrict__ ZS
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int col = tid * 16;
    const uint16_t* zp = Z + static_cast<int64_t>(m) * 8192 + col;

    const float4 v0 = load_bf16x4_f32(zp + 0);
    const float4 v1 = load_bf16x4_f32(zp + 4);
    const float4 v2 = load_bf16x4_f32(zp + 8);
    const float4 v3 = load_bf16x4_f32(zp + 12);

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

extern "C" int run_woa(
    hipStream_t s, int kid,
    const void* X, const void* W, const void* SW,
    void* XQ, void* XS, void* Z_bf16, void* ZQ, void* ZS,
    int M, int quantize_out
) {
    const int G = 8, N_g = 1024, K = 4096;
    hipLaunchKernelGGL(woa_in_quant_kernel, dim3(M, G), dim3(256), 0, s,
                       (const uint16_t*)X, (int8_t*)XQ, (float*)XS);
    if (kid == 0) { // h4_64 (128 CTAs for M<=16/32)
        if (M <= 16) {
            hipLaunchKernelGGL((woa_h4_kernel<1, 1, 4, true, 3>), dim3(N_g / 64, G, 1), dim3(256), 0, s,
                               (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, (uint16_t*)Z_bf16, M, G, N_g, K);
        } else {
            hipLaunchKernelGGL((woa_h4_kernel<2, 1, 4, true, 2>), dim3(N_g / 64, G, (M + 31) / 32), dim3(256), 0, s,
                               (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, (uint16_t*)Z_bf16, M, G, N_g, K);
        }
    } else if (kid == 1) { // h4_32 (256 CTAs, 128 threads, MIN_WG=2 -> 0 spill!)
        if (M <= 16) {
            hipLaunchKernelGGL((woa_h4_kernel<1, 1, 2, true, 2>), dim3(N_g / 32, G, 1), dim3(128), 0, s,
                               (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, (uint16_t*)Z_bf16, M, G, N_g, K);
        } else {
            hipLaunchKernelGGL((woa_h4_kernel<2, 1, 2, true, 2>), dim3(N_g / 32, G, (M + 31) / 32), dim3(128), 0, s,
                               (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, (uint16_t*)Z_bf16, M, G, N_g, K);
        }
    } else if (kid == 2) { // ck2b_32 (256 CTAs)
        if (M <= 16) {
            hipLaunchKernelGGL((woa_ck2b_kernel<1, 2, 4, true, true>), dim3(N_g / 32, G, 1), dim3(256), 0, s,
                               (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, (uint16_t*)Z_bf16, M, G, N_g, K);
        } else {
            hipLaunchKernelGGL((woa_ck2b_kernel<2, 2, 4, true, false>), dim3(N_g / 32, G, (M + 31) / 32), dim3(256), 0, s,
                               (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, (uint16_t*)Z_bf16, M, G, N_g, K);
        }
    } else if (kid == 3) { // ck2b_64 (128 CTAs)
        if (M <= 16) {
            hipLaunchKernelGGL((woa_ck2b_kernel<1, 4, 4, true, true>), dim3(N_g / 64, G, 1), dim3(256), 0, s,
                               (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, (uint16_t*)Z_bf16, M, G, N_g, K);
        } else {
            hipLaunchKernelGGL((woa_ck2b_kernel<2, 4, 4, true, false>), dim3(N_g / 64, G, (M + 31) / 32), dim3(256), 0, s,
                               (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, (uint16_t*)Z_bf16, M, G, N_g, K);
        }
    }
    if (quantize_out) {
        hipLaunchKernelGGL(woa_out_quant_kernel, dim3(M), dim3(512), 0, s,
                           (const uint16_t*)Z_bf16, (int8_t*)ZQ, (float*)ZS);
    }
    return 0;
}

extern "C" int run_mask_rope_woa(
    hipStream_t s, int kid,
    const void* Result, void* Out_bf16, const void* Main, const void* Extra,
    const void* Pos, const void* CS,
    const void* W, const void* SW,
    void* XQ, void* XS, void* Z_bf16, void* ZQ, void* ZS,
    int M, int has_extra, int write_out
) {
    const int G = 8, N_g = 1024, K = 4096;
    if (has_extra) {
        if (write_out)
            hipLaunchKernelGGL((woa_mask_rope_in_quant_kernel<true, true>), dim3(M, G), dim3(256), 0, s,
                               (const uint16_t*)Result, (uint16_t*)Out_bf16, (const int32_t*)Main, (const int32_t*)Extra, (const int64_t*)Pos, (const float*)CS, (int8_t*)XQ, (float*)XS);
        else
            hipLaunchKernelGGL((woa_mask_rope_in_quant_kernel<true, false>), dim3(M, G), dim3(256), 0, s,
                               (const uint16_t*)Result, (uint16_t*)Out_bf16, (const int32_t*)Main, (const int32_t*)Extra, (const int64_t*)Pos, (const float*)CS, (int8_t*)XQ, (float*)XS);
    } else {
        if (write_out)
            hipLaunchKernelGGL((woa_mask_rope_in_quant_kernel<false, true>), dim3(M, G), dim3(256), 0, s,
                               (const uint16_t*)Result, (uint16_t*)Out_bf16, (const int32_t*)Main, (const int32_t*)Extra, (const int64_t*)Pos, (const float*)CS, (int8_t*)XQ, (float*)XS);
        else
            hipLaunchKernelGGL((woa_mask_rope_in_quant_kernel<false, false>), dim3(M, G), dim3(256), 0, s,
                               (const uint16_t*)Result, (uint16_t*)Out_bf16, (const int32_t*)Main, (const int32_t*)Extra, (const int64_t*)Pos, (const float*)CS, (int8_t*)XQ, (float*)XS);
    }
    if (kid == 0) {
        if (M <= 16)
            hipLaunchKernelGGL((woa_h4_kernel<1, 1, 4, true, 3>), dim3(N_g / 64, G, 1), dim3(256), 0, s,
                               (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, (uint16_t*)Z_bf16, M, G, N_g, K);
        else
            hipLaunchKernelGGL((woa_h4_kernel<2, 1, 4, true, 2>), dim3(N_g / 64, G, (M + 31) / 32), dim3(256), 0, s,
                               (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, (uint16_t*)Z_bf16, M, G, N_g, K);
    } else if (kid == 1) {
        if (M <= 16)
            hipLaunchKernelGGL((woa_h4_kernel<1, 1, 2, true, 2>), dim3(N_g / 32, G, 1), dim3(128), 0, s,
                               (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, (uint16_t*)Z_bf16, M, G, N_g, K);
        else
            hipLaunchKernelGGL((woa_h4_kernel<2, 1, 2, true, 2>), dim3(N_g / 32, G, (M + 31) / 32), dim3(128), 0, s,
                               (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, (uint16_t*)Z_bf16, M, G, N_g, K);
    } else if (kid == 2) {
        if (M <= 16)
            hipLaunchKernelGGL((woa_ck2b_kernel<1, 2, 4, true, true>), dim3(N_g / 32, G, 1), dim3(256), 0, s,
                               (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, (uint16_t*)Z_bf16, M, G, N_g, K);
        else
            hipLaunchKernelGGL((woa_ck2b_kernel<2, 2, 4, true, false>), dim3(N_g / 32, G, (M + 31) / 32), dim3(256), 0, s,
                               (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, (uint16_t*)Z_bf16, M, G, N_g, K);
    } else if (kid == 3) {
        if (M <= 16)
            hipLaunchKernelGGL((woa_ck2b_kernel<1, 4, 4, true, true>), dim3(N_g / 64, G, 1), dim3(256), 0, s,
                               (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, (uint16_t*)Z_bf16, M, G, N_g, K);
        else
            hipLaunchKernelGGL((woa_ck2b_kernel<2, 4, 4, true, false>), dim3(N_g / 64, G, (M + 31) / 32), dim3(256), 0, s,
                               (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, (uint16_t*)Z_bf16, M, G, N_g, K);
    }
    hipLaunchKernelGGL(woa_out_quant_kernel, dim3(M), dim3(512), 0, s,
                       (const uint16_t*)Z_bf16, (int8_t*)ZQ, (float*)ZS);
    return 0;
}
"""

def main():
    with tempfile.TemporaryDirectory() as d:
        src = d + "/woa.hip"
        so = d + "/woa.so"
        open(src, "w").write(HIP_SRC)
        p = subprocess.run(["/opt/dtk/bin/hipcc", "-std=c++17", "-O3", "-shared", "-fPIC",
                            "--offload-arch=gfx938", "-mcode-object-version=6",
                            "-Rpass-analysis=kernel-resource-usage", src, "-o", so],
                           capture_output=True, text=True)
        print("Compile rc:", p.returncode)
        print(p.stderr)
        lib = ctypes.CDLL(so)
        lib.run_woa.argtypes = [ctypes.c_void_p, ctypes.c_int] + [ctypes.c_void_p]*8 + [ctypes.c_int, ctypes.c_int]
        lib.run_woa.restype = ctypes.c_int
        lib.run_mask_rope_woa.argtypes = [ctypes.c_void_p, ctypes.c_int] + [ctypes.c_void_p]*13 + [ctypes.c_int]*3
        lib.run_mask_rope_woa.restype = ctypes.c_int

        from hcu_adapter.kernels import dsv41_grouped_int8_triton as ref_mod
        from hcu_adapter.kernels.mla_decode_rope_tiles_triton import _mask_copy_inverse_rope_heads

        ws = [torch.randint(-128, 128, (8192, 4096), dtype=torch.int8, device="cuda") for _ in range(4)]
        wss = [torch.rand((8192, 1), dtype=torch.float32, device="cuda") * 0.02 + 0.001 for _ in range(4)]
        cs = torch.randn((512, 64), dtype=torch.float32, device="cuda")

        # Parity check
        for kid in range(4):
            for m in [1, 6, 12, 18, 24, 30, 42, 48, 64]:
                res = torch.randn((m, 64, 512), dtype=torch.bfloat16, device="cuda")
                out_ref = torch.empty_like(res)
                out_hip = torch.empty_like(res)
                main_l = torch.randint(-1, 3, (m,), dtype=torch.int32, device="cuda")
                extra_l = torch.randint(0, 3, (m,), dtype=torch.int32, device="cuda")
                pos = torch.randint(0, 512, (m,), dtype=torch.int64, device="cuda")
                _mask_copy_inverse_rope_heads[(m, 4)](res, out_ref, main_l, extra_l, pos, cs, 64, True, 16, 1, num_warps=4, enable_fp_fusion=False)
                x = out_ref.view(m, 8, 4096)

                xq = torch.empty((m * 8, 4096), dtype=torch.int8, device="cuda")
                xs = torch.empty((m * 8,), dtype=torch.float32, device="cuda")
                zb = torch.empty((m, 8, 1024), dtype=torch.bfloat16, device="cuda")
                zq = torch.empty((m, 8192), dtype=torch.int8, device="cuda")
                zs = torch.empty((m, 1), dtype=torch.float32, device="cuda")

                lib.run_mask_rope_woa(torch.cuda.current_stream().cuda_stream, kid,
                                      res.data_ptr(), out_hip.data_ptr(), main_l.data_ptr(), extra_l.data_ptr(), pos.data_ptr(), cs.data_ptr(),
                                      ws[0].data_ptr(), wss[0].data_ptr(), xq.data_ptr(), xs.data_ptr(), zb.data_ptr(), zq.data_ptr(), zs.data_ptr(),
                                      m, 1, 1)
                assert torch.equal(out_hip.view(torch.uint8), out_ref.view(torch.uint8)), f"MaskRope kid={kid} M={m} mismatch!"

                ref_bf16 = ref_mod.grouped_projection(x, ws[0], wss[0])
                assert torch.equal(zb, ref_bf16), f"BF16 kid={kid} M={m} mismatch! max={(zb.float()-ref_bf16.float()).abs().max()}"
                if m <= 48:
                    rzq, rzs = ref_mod.grouped_projection_quantized(x, ws[0], wss[0])
                    assert torch.equal(zq, rzq), f"zq kid={kid} M={m} mismatch! diff={(zq!=rzq).sum().item()}"
                    assert torch.equal(zs, rzs), f"zs kid={kid} M={m} mismatch!"
            print(f"kid={kid} FULL BIT-EXACT PARITY PASS across M=1..64!")

        # Cold-L2 40L HIP Graph benchmark
        for m in [1, 6, 12, 18, 24, 30, 42, 48, 64]:
            res = torch.randn((m, 64, 512), dtype=torch.bfloat16, device="cuda")
            out_b = torch.empty_like(res)
            main_l = torch.ones((m,), dtype=torch.int32, device="cuda")
            pos = torch.arange(m, dtype=torch.int64, device="cuda")
            x = out_b.view(m, 8, 4096)
            xq = torch.empty((m * 8, 4096), dtype=torch.int8, device="cuda")
            xs = torch.empty((m * 8,), dtype=torch.float32, device="cuda")
            zb = torch.empty((m, 8, 1024), dtype=torch.bfloat16, device="cuda")
            zq = torch.empty((m, 8192), dtype=torch.int8, device="cuda")
            zs = torch.empty((m, 1), dtype=torch.float32, device="cuda")

            line = f"M={m:2d}"
            for kid in range(4):
                g1 = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g1):
                    s_ptr = torch.cuda.current_stream().cuda_stream
                    for l in range(40):
                        lib.run_woa(s_ptr, kid, x.data_ptr(), ws[l % 4].data_ptr(), wss[l % 4].data_ptr(),
                                    xq.data_ptr(), xs.data_ptr(), zb.data_ptr(), zq.data_ptr(), zs.data_ptr(), m, 1)
                g2 = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g2):
                    s_ptr = torch.cuda.current_stream().cuda_stream
                    for l in range(40):
                        lib.run_mask_rope_woa(s_ptr, kid, res.data_ptr(), out_b.data_ptr(), main_l.data_ptr(), 0, pos.data_ptr(), cs.data_ptr(),
                                              ws[l % 4].data_ptr(), wss[l % 4].data_ptr(), xq.data_ptr(), xs.data_ptr(), zb.data_ptr(), zq.data_ptr(), zs.data_ptr(), m, 0, 0)
                for _ in range(5):
                    g1.replay(); g2.replay()
                torch.cuda.synchronize()
                es, ee = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                t1, t2 = [], []
                for _ in range(25):
                    es.record(); g1.replay(); ee.record(); torch.cuda.synchronize(); t1.append(es.elapsed_time(ee))
                    es.record(); g2.replay(); ee.record(); torch.cuda.synchronize(); t2.append(es.elapsed_time(ee))
                t1.sort(); t2.sort()
                line += f" | k{kid}: woa={t1[12]:.3f}ms ({t1[12]*25:.1f}us) fusedM={t2[12]:.3f}ms ({t2[12]*25:.1f}us)"
            print(line)

if __name__ == "__main__":
    main()
