#!/usr/bin/env python3
"""Compare coalesced part[S, M, 32] mHC kernels: S160(BM16/BM32) vs S80(BF16x4 BM16/BM32) + union Stage2."""
import os, sys
LANE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(LANE, "adapter-das"))

import torch
from torch.utils.cpp_extension import load_inline
from hcu_adapter.kernels import mhc_boundary_triton as mb

dev = torch.device("cuda:0")

SRC = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <hip/hip_bf16.h>
#include <hipcub/hipcub.hpp>
#include <cmath>
#include <tuple>

using BF16 = c10::BFloat16;
struct alignas(16) BF16x8 { BF16 value[8]; };
struct alignas(8)  BF16x4 { BF16 value[4]; };
typedef float f32x2 __attribute__((ext_vector_type(2)));
typedef float f32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float fast_rcp_nr(float x) {
    float r = __builtin_amdgcn_rcpf(x);
    return r * (2.0f - x * r);
}
__device__ __forceinline__ float dpp_xor1(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xf, 0xf, true));
}
__device__ __forceinline__ float dpp_xor2(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xf, 0xf, true));
}
__device__ __forceinline__ float dpp_sum4(float v) { v += dpp_xor1(v); v += dpp_xor2(v); return v; }
__device__ __forceinline__ float dpp_max4(float v) { v = fmaxf(v, dpp_xor1(v)); v = fmaxf(v, dpp_xor2(v)); return v; }
__device__ __forceinline__ uint16_t f32_to_bf16_bits(float x) { return __bfloat16_as_ushort(__float2bfloat16(x)); }
__device__ __forceinline__ float bf16_bits_to_f32(uint16_t u) { BF16 b; b.x = u; return float(b); }

__device__ __forceinline__ float post_elem_exact(
    float r0, float r1, float r2, float r3,
    float c0, float c1, float c2, float c3,
    float pk, float xa)
{
    float mx = fmaf(r0, c0, 0.0f);
    mx = fmaf(r1, c1, mx);
    mx = fmaf(r2, c2, mx);
    mx = fmaf(r3, c3, mx);
    {
        #pragma clang fp contract(off)
        return mx + pk * xa;
    }
}

__device__ __forceinline__ float add_bf16_exact(float a, float b) {
    float s;
    {
        #pragma clang fp contract(off)
        s = a + b;
    }
    return bf16_bits_to_f32(f32_to_bf16_bits(s));
}

__device__ __forceinline__ void fma_nofuse(float& acc, float p, float x) {
    #pragma clang fp contract(off)
    acc = acc + p * x;
}

// =========================================================================
// Kernel A/B: S=160 (32 cols/CTA), coalesced part[S=160, M, 32] (n=24 holds sq!)
// =========================================================================
template<bool HAS_POST, bool HAS_ADD, bool HAS_COMBINE, int M_TILES>
__global__ __launch_bounds__(256, 4) void mhc_s1_160_coal(
    const BF16*  __restrict__ x_in,
    const BF16*  __restrict__ xb_in,
    const BF16*  __restrict__ res_in,
    const float* __restrict__ post_in,
    const float* __restrict__ comb_in,
    const float* __restrict__ pre_prev,
    const float* __restrict__ fn_pk160,   // [160, 4, 4, 2, 64, 2]
    BF16*        __restrict__ res_out,
    BF16*        __restrict__ layer_out,
    float*       __restrict__ part_out,   // [160, M, 32] (coalesced writes!)
    int M)
{
    const int cta = blockIdx.x;
    const int m_base = blockIdx.y * (M_TILES * 16);
    const int cur_m = min(M_TILES * 16, M - m_base);
    const int tid = threadIdx.x;
    const int wid = tid >> 6;
    const int lid = tid & 63;
    const int h0 = cta * 32;

    constexpr int M_CAP = M_TILES * 16;
    __shared__ union {
        struct {
            uint32_t s_xt[64][M_CAP + 2];
            float s_post[M_CAP][4];
            float s_comb[M_CAP][16];
            float s_pre[M_CAP][4];
        } a;
        float s_red[4][M_CAP * 24];
    } smem;

    if (tid < cur_m * 4) {
        int mr = tid >> 2, c = tid & 3;
        if constexpr (HAS_POST) smem.a.s_post[mr][c] = post_in[(m_base + mr) * 4 + c];
        if constexpr (HAS_COMBINE) smem.a.s_pre[mr][c] = pre_prev[(m_base + mr) * 4 + c];
    }
    if constexpr (HAS_POST) {
        for (int idx = tid; idx < cur_m * 16; idx += 256) {
            int mr = idx >> 4, c = idx & 15;
            smem.a.s_comb[mr][c] = comb_in[(m_base + mr) * 16 + c];
        }
    }
    __syncthreads();

    for (int m_loc = tid >> 4; m_loc < cur_m; m_loc += 16) {
        const int m = m_base + m_loc;
        const int c2 = tid & 15;
        const int h = h0 + c2 * 2;
        const int64_t off5k = int64_t(m) * 5120 + h;
        const int64_t off20k = int64_t(m) * 20480 + h;

        float sq_local = 0.0f;
        float yf0 = 0.0f, yf1 = 0.0f;
        uint32_t pk0_first = 0u;

        if constexpr (HAS_POST) {
            uint32_t xa_pk = *reinterpret_cast<const uint32_t*>(x_in + off5k);
            float xa0 = bf16_bits_to_f32(uint16_t(xa_pk));
            float xa1 = bf16_bits_to_f32(uint16_t(xa_pk >> 16));
            if constexpr (HAS_ADD) {
                uint32_t xb_pk = *reinterpret_cast<const uint32_t*>(xb_in + off5k);
                xa0 = add_bf16_exact(xa0, bf16_bits_to_f32(uint16_t(xb_pk)));
                xa1 = add_bf16_exact(xa1, bf16_bits_to_f32(uint16_t(xb_pk >> 16)));
            }
            uint32_t rpk0 = *reinterpret_cast<const uint32_t*>(res_in + off20k);
            uint32_t rpk1 = *reinterpret_cast<const uint32_t*>(res_in + off20k + 5120);
            uint32_t rpk2 = *reinterpret_cast<const uint32_t*>(res_in + off20k + 10240);
            uint32_t rpk3 = *reinterpret_cast<const uint32_t*>(res_in + off20k + 15360);
            float r0_0 = bf16_bits_to_f32(uint16_t(rpk0)), r0_1 = bf16_bits_to_f32(uint16_t(rpk0 >> 16));
            float r1_0 = bf16_bits_to_f32(uint16_t(rpk1)), r1_1 = bf16_bits_to_f32(uint16_t(rpk1 >> 16));
            float r2_0 = bf16_bits_to_f32(uint16_t(rpk2)), r2_1 = bf16_bits_to_f32(uint16_t(rpk2 >> 16));
            float r3_0 = bf16_bits_to_f32(uint16_t(rpk3)), r3_1 = bf16_bits_to_f32(uint16_t(rpk3 >> 16));

            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float c0 = smem.a.s_comb[m_loc][0 * 4 + k];
                float c1 = smem.a.s_comb[m_loc][1 * 4 + k];
                float c2v = smem.a.s_comb[m_loc][2 * 4 + k];
                float c3 = smem.a.s_comb[m_loc][3 * 4 + k];
                float pk = smem.a.s_post[m_loc][k];
                float v0 = post_elem_exact(r0_0, r1_0, r2_0, r3_0, c0, c1, c2v, c3, pk, xa0);
                float v1 = post_elem_exact(r0_1, r1_1, r2_1, r3_1, c0, c1, c2v, c3, pk, xa1);
                uint16_t b0 = f32_to_bf16_bits(v0), b1 = f32_to_bf16_bits(v1);
                uint32_t out_pk = uint32_t(b0) | (uint32_t(b1) << 16);
                *reinterpret_cast<uint32_t*>(res_out + off20k + k * 5120) = out_pk;
                smem.a.s_xt[k * 16 + c2][m_loc] = out_pk;
                float xt0 = bf16_bits_to_f32(b0), xt1 = bf16_bits_to_f32(b1);
                sq_local += xt0 * xt0 + xt1 * xt1;
                if constexpr (HAS_COMBINE) {
                    float pr = smem.a.s_pre[m_loc][k];
                    if (k == 0) {
                        #pragma clang fp contract(off)
                        { yf0 = pr * xt0; yf1 = pr * xt1; }
                    } else {
                        fma_nofuse(yf0, pr, xt0);
                        fma_nofuse(yf1, pr, xt1);
                    }
                } else if (k == 0) pk0_first = out_pk;
            }
        }
        if constexpr (HAS_COMBINE) {
            *reinterpret_cast<uint32_t*>(layer_out + off5k) = uint32_t(f32_to_bf16_bits(yf0)) | (uint32_t(f32_to_bf16_bits(yf1)) << 16);
        } else {
            *reinterpret_cast<uint32_t*>(layer_out + off5k) = pk0_first;
        }
        sq_local += __shfl_xor(sq_local, 1, 64);
        sq_local += __shfl_xor(sq_local, 2, 64);
        sq_local += __shfl_xor(sq_local, 4, 64);
        sq_local += __shfl_xor(sq_local, 8, 64);
        if (c2 == 0) {
            part_out[(int64_t(cta) * M + m) * 32 + 24] = sq_local;
        }
    }
    __syncthreads();

    const int lane16 = lid & 15;
    const int grp4 = lid >> 4;
    f32x4 acc0[M_TILES], acc1[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        acc0[mt] = {0.f, 0.f, 0.f, 0.f};
        acc1[mt] = {0.f, 0.f, 0.f, 0.f};
    }
    const float2* wptr = reinterpret_cast<const float2*>(
        fn_pk160 + ((int64_t(cta) * 4 + wid) * 4 * 2) * (64 * 2)) + lid;
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        float2 t0 = wptr[(ks * 2 + 0) * 64];
        float2 t1 = wptr[(ks * 2 + 1) * 64];
        f32x2 b0 = {t0.x, t0.y}, b1 = {t1.x, t1.y};
        const int kp_lds = wid * 16 + ks * 4 + grp4;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int mr = mt * 16 + lane16;
            uint32_t pk = (mr < cur_m) ? smem.a.s_xt[kp_lds][mr] : 0u;
            f32x2 a = {__uint_as_float(pk << 16), __uint_as_float(pk & 0xffff0000u)};
            acc0[mt] = __builtin_hcu_mmac_16x16x8_f32_lit_lts(a, b0, acc0[mt], false, false);
            acc1[mt] = __builtin_hcu_mmac_16x16x8_f32_lit_lts(a, b1, acc1[mt], false, false);
        }
    }
    __syncthreads();
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int mr = mt * 16 + lane16;
        if (mr < cur_m) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) smem.s_red[wid][mr * 24 + grp4 + i * 4] = acc0[mt][i];
            smem.s_red[wid][mr * 24 + 16 + grp4] = acc1[mt][0];
            smem.s_red[wid][mr * 24 + 20 + grp4] = acc1[mt][1];
        }
    }
    __syncthreads();
    // Coalesced write into part_out[(cta * M + m) * 32 + n]!
    for (int idx = tid; idx < cur_m * 24; idx += 256) {
        int mr = idx / 24;
        int n = idx - mr * 24;
        part_out[(int64_t(cta) * M + (m_base + mr)) * 32 + n] =
            smem.s_red[0][idx] + smem.s_red[1][idx] + smem.s_red[2][idx] + smem.s_red[3][idx];
    }
}

// =========================================================================
// Kernel C: S=80 (64 cols/CTA), BF16x4 (8B, zero spill!), coalesced part[80, M, 32]
// =========================================================================
template<bool HAS_POST, bool HAS_ADD, bool HAS_COMBINE, int M_TILES>
__global__ __launch_bounds__(256, 4) void mhc_s1_80_coal(
    const BF16*  __restrict__ x_in,
    const BF16*  __restrict__ xb_in,
    const BF16*  __restrict__ res_in,
    const float* __restrict__ post_in,
    const float* __restrict__ comb_in,
    const float* __restrict__ pre_prev,
    const float* __restrict__ fn_pk80,   // [80, 4, 8, 2, 64, 2]
    BF16*        __restrict__ res_out,
    BF16*        __restrict__ layer_out,
    float*       __restrict__ part_out,  // [80, M, 32]
    int M)
{
    const int cta = blockIdx.x;
    const int m_base = blockIdx.y * (M_TILES * 16);
    const int cur_m = min(M_TILES * 16, M - m_base);
    const int tid = threadIdx.x;
    const int wid = tid >> 6;
    const int lid = tid & 63;
    const int h0 = cta * 64;

    constexpr int M_CAP = M_TILES * 16;
    __shared__ union {
        struct {
            uint32_t s_xt[128][M_CAP + 2];
            float s_post[M_CAP][4];
            float s_comb[M_CAP][16];
            float s_pre[M_CAP][4];
        } a;
        float s_red[4][M_CAP * 24];
    } smem;

    if (tid < cur_m * 4) {
        int mr = tid >> 2, c = tid & 3;
        if constexpr (HAS_POST) smem.a.s_post[mr][c] = post_in[(m_base + mr) * 4 + c];
        if constexpr (HAS_COMBINE) smem.a.s_pre[mr][c] = pre_prev[(m_base + mr) * 4 + c];
    }
    if constexpr (HAS_POST) {
        for (int idx = tid; idx < cur_m * 16; idx += 256) {
            int mr = idx >> 4, c = idx & 15;
            smem.a.s_comb[mr][c] = comb_in[(m_base + mr) * 16 + c];
        }
    }
    __syncthreads();

    // 16 threads per row, each handles 4 cols (BF16x4 = 8 bytes); 16 rows/step
    for (int m_loc = tid >> 4; m_loc < cur_m; m_loc += 16) {
        const int m = m_base + m_loc;
        const int c4 = tid & 15;
        const int h = h0 + c4 * 4;
        const int64_t off5k = int64_t(m) * 5120 + h;
        const int64_t off20k = int64_t(m) * 20480 + h;

        float sq_local = 0.0f;
        float yf0 = 0.0f, yf1 = 0.0f, yf2 = 0.0f, yf3 = 0.0f;
        BF16x4 r0_first;

        if constexpr (HAS_POST) {
            BF16x4 xa_v = *reinterpret_cast<const BF16x4*>(x_in + off5k);
            float xa0 = float(xa_v.value[0]), xa1 = float(xa_v.value[1]), xa2 = float(xa_v.value[2]), xa3 = float(xa_v.value[3]);
            if constexpr (HAS_ADD) {
                BF16x4 xb_v = *reinterpret_cast<const BF16x4*>(xb_in + off5k);
                xa0 = add_bf16_exact(xa0, float(xb_v.value[0]));
                xa1 = add_bf16_exact(xa1, float(xb_v.value[1]));
                xa2 = add_bf16_exact(xa2, float(xb_v.value[2]));
                xa3 = add_bf16_exact(xa3, float(xb_v.value[3]));
            }
            BF16x4 rv0 = *reinterpret_cast<const BF16x4*>(res_in + off20k);
            BF16x4 rv1 = *reinterpret_cast<const BF16x4*>(res_in + off20k + 5120);
            BF16x4 rv2 = *reinterpret_cast<const BF16x4*>(res_in + off20k + 10240);
            BF16x4 rv3 = *reinterpret_cast<const BF16x4*>(res_in + off20k + 15360);

            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float c0 = smem.a.s_comb[m_loc][0 * 4 + k];
                float c1 = smem.a.s_comb[m_loc][1 * 4 + k];
                float c2 = smem.a.s_comb[m_loc][2 * 4 + k];
                float c3 = smem.a.s_comb[m_loc][3 * 4 + k];
                float pk = smem.a.s_post[m_loc][k];
                uint16_t b0 = f32_to_bf16_bits(post_elem_exact(float(rv0.value[0]), float(rv1.value[0]), float(rv2.value[0]), float(rv3.value[0]), c0, c1, c2, c3, pk, xa0));
                uint16_t b1 = f32_to_bf16_bits(post_elem_exact(float(rv0.value[1]), float(rv1.value[1]), float(rv2.value[1]), float(rv3.value[1]), c0, c1, c2, c3, pk, xa1));
                uint16_t b2 = f32_to_bf16_bits(post_elem_exact(float(rv0.value[2]), float(rv1.value[2]), float(rv2.value[2]), float(rv3.value[2]), c0, c1, c2, c3, pk, xa2));
                uint16_t b3 = f32_to_bf16_bits(post_elem_exact(float(rv0.value[3]), float(rv1.value[3]), float(rv2.value[3]), float(rv3.value[3]), c0, c1, c2, c3, pk, xa3));
                BF16x4 out_k;
                out_k.value[0].x = b0; out_k.value[1].x = b1; out_k.value[2].x = b2; out_k.value[3].x = b3;
                *reinterpret_cast<BF16x4*>(res_out + off20k + k * 5120) = out_k;
                smem.a.s_xt[k * 32 + c4 * 2 + 0][m_loc] = uint32_t(b0) | (uint32_t(b1) << 16);
                smem.a.s_xt[k * 32 + c4 * 2 + 1][m_loc] = uint32_t(b2) | (uint32_t(b3) << 16);
                float xt0 = bf16_bits_to_f32(b0), xt1 = bf16_bits_to_f32(b1), xt2 = bf16_bits_to_f32(b2), xt3 = bf16_bits_to_f32(b3);
                sq_local += xt0*xt0 + xt1*xt1 + xt2*xt2 + xt3*xt3;
                if constexpr (HAS_COMBINE) {
                    float pr = smem.a.s_pre[m_loc][k];
                    if (k == 0) {
                        #pragma clang fp contract(off)
                        { yf0 = pr * xt0; yf1 = pr * xt1; yf2 = pr * xt2; yf3 = pr * xt3; }
                    } else {
                        fma_nofuse(yf0, pr, xt0); fma_nofuse(yf1, pr, xt1); fma_nofuse(yf2, pr, xt2); fma_nofuse(yf3, pr, xt3);
                    }
                } else if (k == 0) r0_first = out_k;
            }
        }
        if constexpr (HAS_COMBINE) {
            BF16x4 yv;
            yv.value[0].x = f32_to_bf16_bits(yf0); yv.value[1].x = f32_to_bf16_bits(yf1);
            yv.value[2].x = f32_to_bf16_bits(yf2); yv.value[3].x = f32_to_bf16_bits(yf3);
            *reinterpret_cast<BF16x4*>(layer_out + off5k) = yv;
        } else {
            *reinterpret_cast<BF16x4*>(layer_out + off5k) = r0_first;
        }
        sq_local += __shfl_xor(sq_local, 1, 64);
        sq_local += __shfl_xor(sq_local, 2, 64);
        sq_local += __shfl_xor(sq_local, 4, 64);
        sq_local += __shfl_xor(sq_local, 8, 64);
        if (c4 == 0) part_out[(int64_t(cta) * M + m) * 32 + 24] = sq_local;
    }
    __syncthreads();

    const int lane16 = lid & 15;
    const int grp4 = lid >> 4;
    f32x4 acc0[M_TILES], acc1[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        acc0[mt] = {0.f, 0.f, 0.f, 0.f};
        acc1[mt] = {0.f, 0.f, 0.f, 0.f};
    }
    const float2* wptr = reinterpret_cast<const float2*>(
        fn_pk80 + ((int64_t(cta) * 4 + wid) * 8 * 2) * (64 * 2)) + lid;
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        float2 t0 = wptr[(ks * 2 + 0) * 64];
        float2 t1 = wptr[(ks * 2 + 1) * 64];
        f32x2 b0 = {t0.x, t0.y}, b1 = {t1.x, t1.y};
        const int kp_lds = wid * 32 + ks * 4 + grp4;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int mr = mt * 16 + lane16;
            uint32_t pk = (mr < cur_m) ? smem.a.s_xt[kp_lds][mr] : 0u;
            f32x2 a = {__uint_as_float(pk << 16), __uint_as_float(pk & 0xffff0000u)};
            acc0[mt] = __builtin_hcu_mmac_16x16x8_f32_lit_lts(a, b0, acc0[mt], false, false);
            acc1[mt] = __builtin_hcu_mmac_16x16x8_f32_lit_lts(a, b1, acc1[mt], false, false);
        }
    }
    __syncthreads();
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int mr = mt * 16 + lane16;
        if (mr < cur_m) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) smem.s_red[wid][mr * 24 + grp4 + i * 4] = acc0[mt][i];
            smem.s_red[wid][mr * 24 + 16 + grp4] = acc1[mt][0];
            smem.s_red[wid][mr * 24 + 20 + grp4] = acc1[mt][1];
        }
    }
    __syncthreads();
    for (int idx = tid; idx < cur_m * 24; idx += 256) {
        int mr = idx / 24;
        int n = idx - mr * 24;
        part_out[(int64_t(cta) * M + (m_base + mr)) * 32 + n] =
            smem.s_red[0][idx] + smem.s_red[1][idx] + smem.s_red[2][idx] + smem.s_red[3][idx];
    }
}

// =========================================================================
// Fast Stage 2 Dual reading [SLICES, M, 32] (exact mhc_stage2_cpp pattern!)
// =========================================================================
template<int Threads, int SLICES, bool HAS_NORM, bool EMIT_INT8>
__global__ __launch_bounds__(640) void mhc_stage2_coal(
    const float* __restrict__ part_in,    // [SLICES, M, 32]
    const float* __restrict__ scale_ptr,
    const float* __restrict__ base_ptr,
    const BF16*  __restrict__ layer_in,
    const BF16*  __restrict__ norm_w,
    float*       __restrict__ pre_out,
    float*       __restrict__ post_out,
    float*       __restrict__ comb_out,
    BF16*        __restrict__ y_out,
    int8_t*      __restrict__ q_out,
    float*       __restrict__ q_scales,
    int M, float rms_eps, float hc_eps, float post_mult, float norm_eps, int iters)
{
    const int row = blockIdx.x;
    const int task = HAS_NORM ? blockIdx.y : 1;
    const int tid = threadIdx.x;

    if (task == 0) {
        const int hidden = 5120;
        const int64_t offset = int64_t(row) * hidden;
        constexpr int Chunks = (5120 / 8 + Threads - 1) / Threads;
        BF16x8 src[Chunks], weight[Chunks], rounded[Chunks];
        float sum = 0.f;
        #pragma unroll
        for (int part = 0; part < Chunks; ++part) {
            const int col = (tid + part * Threads) * 8;
            if (col < hidden) {
                src[part] = *reinterpret_cast<const BF16x8*>(layer_in + offset + col);
                weight[part] = *reinterpret_cast<const BF16x8*>(norm_w + col);
                #pragma unroll
                for (int j = 0; j < 8; ++j) { float v = float(src[part].value[j]); sum += v * v; }
            }
        }
        using Reduce = hipcub::BlockReduce<float, 1024>;
        __shared__ union {
            typename Reduce::TempStorage sum_temp;
            typename Reduce::TempStorage max_temp;
        } rtmp;
        __shared__ float inverse_rms, absmax;
        sum = Reduce(rtmp.sum_temp).Reduce(sum, hipcub::Sum{}, Threads);
        if (tid == 0) inverse_rms = rsqrtf(sum / hidden + norm_eps);
        __syncthreads();
        float local_max = 0.f;
        #pragma unroll
        for (int part = 0; part < Chunks; ++part) {
            const int col = (tid + part * Threads) * 8;
            if (col < hidden) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float normalized = float(src[part].value[j]) * inverse_rms * float(weight[part].value[j]);
                    rounded[part].value[j].x = f32_to_bf16_bits(normalized);
                    if constexpr (EMIT_INT8) local_max = fmaxf(local_max, fabsf(float(rounded[part].value[j])));
                }
                *reinterpret_cast<BF16x8*>(y_out + offset + col) = rounded[part];
            }
        }
        if constexpr (EMIT_INT8) {
            float maximum = Reduce(rtmp.max_temp).Reduce(local_max, hipcub::Max{}, Threads);
            if (tid == 0) { absmax = maximum; q_scales[row] = maximum / 127.f; }
            __syncthreads();
            const float inv_scale = absmax == 0.f ? 0.f : 127.f / absmax;
            #pragma unroll
            for (int part = 0; part < Chunks; ++part) {
                const int col = (tid + part * Threads) * 8;
                if (col < hidden) {
                    uint64_t qpack = 0;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float v = std::nearbyint(float(rounded[part].value[j]) * inv_scale);
                        v = (v < -128.f) ? -128.f : ((v > 127.f) ? 127.f : v);
                        qpack |= (uint64_t(static_cast<uint8_t>(static_cast<int8_t>(v))) << (j * 8));
                    }
                    *reinterpret_cast<uint64_t*>(q_out + offset + col) = qpack;
                }
            }
        }
        return;
    }

    constexpr int NGRP = Threads / 32;
    const int grp = tid >> 5;
    const int col = tid & 31;
    __shared__ float s_part[NGRP][25];
    float acc = 0.0f;
    if (col < 25) {
        #pragma unroll
        for (int s = grp; s < SLICES; s += NGRP) {
            acc += part_in[(int64_t(s) * M + row) * 32 + col];
        }
        s_part[grp][col] = acc;
    }
    __syncthreads();
    __shared__ float s_mix[25];
    if (tid < 25) {
        float tot = 0.0f;
        #pragma unroll
        for (int g = 0; g < NGRP; ++g) tot += s_part[g][tid];
        s_mix[tid] = tot;
    }
    __syncthreads();
    if (tid < 16) {
        const float rsqrt_v = rsqrtf(s_mix[24] * (1.0f / 20480.0f) + rms_eps);
        const float s0 = scale_ptr[0], s1 = scale_ptr[1], s2 = scale_ptr[2];
        if (tid < 4) {
            float vp = s_mix[tid] * rsqrt_v * s0 + base_ptr[tid];
            pre_out[row * 4 + tid] = fast_rcp_nr(1.0f + expf(-vp)) + hc_eps;
            float vo = s_mix[4 + tid] * rsqrt_v * s1 + base_ptr[4 + tid];
            post_out[row * 4 + tid] = post_mult * fast_rcp_nr(1.0f + expf(-vo));
        }
        const int r = tid >> 2, c = tid & 3, tlane = c * 4 + r;
        float val = s_mix[8 + tid] * rsqrt_v * s2 + base_ptr[8 + tid];
        float rmax = dpp_max4(val);
        val = expf(val - rmax);
        float rsum = dpp_sum4(val);
        val = val * fast_rcp_nr(rsum) + hc_eps;
        float tv = __shfl(val, tlane, 64);
        float csum = dpp_sum4(tv);
        tv = tv * fast_rcp_nr(csum + hc_eps);
        val = __shfl(tv, tlane, 64);
        for (int it = 1; it < iters; ++it) {
            float rs = dpp_sum4(val);
            val = val * fast_rcp_nr(rs + hc_eps);
            float tv2 = __shfl(val, tlane, 64);
            float cs2 = dpp_sum4(tv2);
            tv2 = tv2 * fast_rcp_nr(cs2 + hc_eps);
            val = __shfl(tv2, tlane, 64);
        }
        comb_out[row * 16 + tid] = val;
    }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
run_var(torch::Tensor res, torch::Tensor fn_pk, torch::Tensor scale, torch::Tensor base,
        torch::Tensor pre_prev, torch::Tensor xa, torch::Tensor xb,
        torch::Tensor post_in, torch::Tensor comb_in, torch::Tensor norm_w,
        double rms_eps, double hc_eps, double post_mult, double norm_eps, int64_t iters,
        int64_t slices, int64_t m_cap)
{
    int M = res.size(0);
    auto opts_f = scale.options(), opts_b = res.options();
    auto res_out = torch::empty_like(res);
    auto layer = torch::empty({M, 5120}, opts_b);
    auto part_out = torch::empty({int(slices), M, 32}, opts_f);
    auto y_out = torch::empty({M, 5120}, opts_b);
    auto q_out = torch::empty({M, 5120}, opts_b.dtype(torch::kInt8));
    auto q_scales = torch::empty({M, 1}, opts_f);
    auto pre = torch::empty({M, 4}, opts_f);
    auto post = torch::empty({M, 4, 1}, opts_f);
    auto comb = torch::empty({M, 4, 4}, opts_f);
    auto s = at::cuda::getCurrentCUDAStream().stream();
    int gy = (M + int(m_cap) - 1) / int(m_cap);

    if (slices == 160) {
        if (m_cap == 16) {
            mhc_s1_160_coal<true, true, true, 1><<<dim3(160, gy), 256, 0, s>>>(
                xa.data_ptr<BF16>(), xb.data_ptr<BF16>(), res.data_ptr<BF16>(),
                post_in.data_ptr<float>(), comb_in.data_ptr<float>(), pre_prev.data_ptr<float>(),
                fn_pk.data_ptr<float>(), res_out.data_ptr<BF16>(), layer.data_ptr<BF16>(),
                part_out.data_ptr<float>(), M);
        } else {
            mhc_s1_160_coal<true, true, true, 2><<<dim3(160, gy), 256, 0, s>>>(
                xa.data_ptr<BF16>(), xb.data_ptr<BF16>(), res.data_ptr<BF16>(),
                post_in.data_ptr<float>(), comb_in.data_ptr<float>(), pre_prev.data_ptr<float>(),
                fn_pk.data_ptr<float>(), res_out.data_ptr<BF16>(), layer.data_ptr<BF16>(),
                part_out.data_ptr<float>(), M);
        }
        if (M < 256) {
            mhc_stage2_coal<640, 160, true, true><<<dim3(M, 2), 640, 0, s>>>(
                part_out.data_ptr<float>(), scale.data_ptr<float>(), base.data_ptr<float>(),
                layer.data_ptr<BF16>(), norm_w.data_ptr<BF16>(),
                pre.data_ptr<float>(), post.data_ptr<float>(), comb.data_ptr<float>(),
                y_out.data_ptr<BF16>(), q_out.data_ptr<int8_t>(), q_scales.data_ptr<float>(),
                M, float(rms_eps), float(hc_eps), float(post_mult), float(norm_eps), int(iters));
        } else {
            mhc_stage2_coal<256, 160, true, true><<<dim3(M, 2), 256, 0, s>>>(
                part_out.data_ptr<float>(), scale.data_ptr<float>(), base.data_ptr<float>(),
                layer.data_ptr<BF16>(), norm_w.data_ptr<BF16>(),
                pre.data_ptr<float>(), post.data_ptr<float>(), comb.data_ptr<float>(),
                y_out.data_ptr<BF16>(), q_out.data_ptr<int8_t>(), q_scales.data_ptr<float>(),
                M, float(rms_eps), float(hc_eps), float(post_mult), float(norm_eps), int(iters));
        }
    } else {
        if (m_cap == 16) {
            mhc_s1_80_coal<true, true, true, 1><<<dim3(80, gy), 256, 0, s>>>(
                xa.data_ptr<BF16>(), xb.data_ptr<BF16>(), res.data_ptr<BF16>(),
                post_in.data_ptr<float>(), comb_in.data_ptr<float>(), pre_prev.data_ptr<float>(),
                fn_pk.data_ptr<float>(), res_out.data_ptr<BF16>(), layer.data_ptr<BF16>(),
                part_out.data_ptr<float>(), M);
        } else {
            mhc_s1_80_coal<true, true, true, 2><<<dim3(80, gy), 256, 0, s>>>(
                xa.data_ptr<BF16>(), xb.data_ptr<BF16>(), res.data_ptr<BF16>(),
                post_in.data_ptr<float>(), comb_in.data_ptr<float>(), pre_prev.data_ptr<float>(),
                fn_pk.data_ptr<float>(), res_out.data_ptr<BF16>(), layer.data_ptr<BF16>(),
                part_out.data_ptr<float>(), M);
        }
        if (M < 256) {
            mhc_stage2_coal<640, 80, true, true><<<dim3(M, 2), 640, 0, s>>>(
                part_out.data_ptr<float>(), scale.data_ptr<float>(), base.data_ptr<float>(),
                layer.data_ptr<BF16>(), norm_w.data_ptr<BF16>(),
                pre.data_ptr<float>(), post.data_ptr<float>(), comb.data_ptr<float>(),
                y_out.data_ptr<BF16>(), q_out.data_ptr<int8_t>(), q_scales.data_ptr<float>(),
                M, float(rms_eps), float(hc_eps), float(post_mult), float(norm_eps), int(iters));
        } else {
            mhc_stage2_coal<256, 80, true, true><<<dim3(M, 2), 256, 0, s>>>(
                part_out.data_ptr<float>(), scale.data_ptr<float>(), base.data_ptr<float>(),
                layer.data_ptr<BF16>(), norm_w.data_ptr<BF16>(),
                pre.data_ptr<float>(), post.data_ptr<float>(), comb.data_ptr<float>(),
                y_out.data_ptr<BF16>(), q_out.data_ptr<int8_t>(), q_scales.data_ptr<float>(),
                M, float(rms_eps), float(hc_eps), float(post_mult), float(norm_eps), int(iters));
        }
    }
    return {res_out, post, comb, y_out, pre, q_out, q_scales};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("run_var", &run_var); }
'''

mod = load_inline("proto_mhc_fast_v3", cpp_sources="", cuda_sources=SRC, extra_cuda_cflags=["-O3"], verbose=False)

def pack_fn(fn, slices):
    ks = 4 if slices == 160 else 8
    fn_pad = torch.zeros((32, 20480), dtype=torch.float32, device=fn.device)
    fn_pad[:24] = fn
    return fn_pad.view(2, 16, 4, slices, ks, 4, 2).permute(3, 2, 4, 0, 5, 1, 6).contiguous()

def bench_graph(fn, reps=40, warmup=10, iters=50):
    for _ in range(3): fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps): fn()
    for _ in range(warmup): g.replay()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(iters): g.replay()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000.0 / (iters * reps)

fns = [torch.randn((24, 20480), dtype=torch.float32, device=dev) * 0.02 for _ in range(8)]
fns160 = [pack_fn(f, 160) for f in fns]
fns80 = [pack_fn(f, 80) for f in fns]
scales = [torch.randn((3,), dtype=torch.float32, device=dev) * 0.1 for _ in range(8)]
bases = [torch.randn((24,), dtype=torch.float32, device=dev) * 0.1 for _ in range(8)]
nws = [torch.randn((5120,), dtype=torch.bfloat16, device=dev) for _ in range(8)]

# Verify parity once at M=24 & M=64 for both 160 & 80
for m in [6, 24, 64]:
    res = torch.randn((m, 4, 5120), dtype=torch.bfloat16, device=dev)
    xa = torch.randn((m, 5120), dtype=torch.bfloat16, device=dev)
    xb = torch.randn((m, 5120), dtype=torch.bfloat16, device=dev)
    post_in = torch.rand((m, 4, 1), dtype=torch.float32, device=dev)
    comb_in = torch.rand((m, 4, 4), dtype=torch.float32, device=dev) * 0.25
    prev = torch.rand((m, 4), dtype=torch.float32, device=dev) * 0.25
    ref = mb.boundary_with_norm(res, fns[0], scales[0], bases[0], prev, xa, post_in, comb_in, x_add=xb, norm_weight=nws[0], norm_eps=1e-6, emit_int8=True)
    for sl, fp in [(160, fns160[0]), (80, fns80[0])]:
        out = mod.run_var(res, fp, scales[0], bases[0], prev, xa, xb, post_in, comb_in, nws[0], 1e-20, 1e-6, 2.0, 1e-6, 20, sl, 16)
        ok = all(torch.equal(out[a].view(torch.uint8) if a!=5 else out[5], ref[a].view(torch.uint8) if a!=5 else ref[5]) for a in [0,3,5,6])
        hc = max((out[1]-ref[1]).abs().max().item(), (out[2]-ref[2]).abs().max().item(), (out[4]-ref[4]).abs().max().item())
        assert ok and hc <= 3.6e-7, f"M={m} sl={sl} FAIL: ok={ok} hc={hc}"
print("PARITY ALL PASS (0 diff bytes, hc<=3.6e-7)!")

for f in fns: mb._pack_fn(f, 32)
for m in [6, 12, 24, 30, 48, 64, 120, 252]:
    ress = [torch.randn((m, 4, 5120), dtype=torch.bfloat16, device=dev) for _ in range(8)]
    xas = [torch.randn((m, 5120), dtype=torch.bfloat16, device=dev) for _ in range(8)]
    xbs = [torch.randn((m, 5120), dtype=torch.bfloat16, device=dev) for _ in range(8)]
    posts = [torch.rand((m, 4, 1), dtype=torch.float32, device=dev) for _ in range(8)]
    combs = [torch.rand((m, 4, 4), dtype=torch.float32, device=dev) * 0.25 for _ in range(8)]
    prevs = [torch.rand((m, 4), dtype=torch.float32, device=dev) * 0.25 for _ in range(8)]
    idx = [0, 0, 0, 0, 0]
    tb = bench_graph(lambda: mb.boundary_with_norm(ress[idx[0]&7], fns[idx[0]&7], scales[idx[0]&7], bases[idx[0]&7], prevs[idx[0]&7], xas[idx[0]&7], posts[idx[0]&7], combs[idx[0]&7], x_add=xbs[idx[0]&7], norm_weight=nws[idx[0]&7], norm_eps=1e-6, emit_int8=True) or idx.__setitem__(0, idx[0]+1))
    t160_16 = bench_graph(lambda: mod.run_var(ress[idx[1]&7], fns160[idx[1]&7], scales[idx[1]&7], bases[idx[1]&7], prevs[idx[1]&7], xas[idx[1]&7], xbs[idx[1]&7], posts[idx[1]&7], combs[idx[1]&7], nws[idx[1]&7], 1e-20, 1e-6, 2.0, 1e-6, 20, 160, 16) or idx.__setitem__(1, idx[1]+1))
    t160_32 = bench_graph(lambda: mod.run_var(ress[idx[2]&7], fns160[idx[2]&7], scales[idx[2]&7], bases[idx[2]&7], prevs[idx[2]&7], xas[idx[2]&7], xbs[idx[2]&7], posts[idx[2]&7], combs[idx[2]&7], nws[idx[2]&7], 1e-20, 1e-6, 2.0, 1e-6, 20, 160, 32) or idx.__setitem__(2, idx[2]+1))
    t80_16 = bench_graph(lambda: mod.run_var(ress[idx[3]&7], fns80[idx[3]&7], scales[idx[3]&7], bases[idx[3]&7], prevs[idx[3]&7], xas[idx[3]&7], xbs[idx[3]&7], posts[idx[3]&7], combs[idx[3]&7], nws[idx[3]&7], 1e-20, 1e-6, 2.0, 1e-6, 20, 80, 16) or idx.__setitem__(3, idx[3]+1))
    t80_32 = bench_graph(lambda: mod.run_var(ress[idx[4]&7], fns80[idx[4]&7], scales[idx[4]&7], bases[idx[4]&7], prevs[idx[4]&7], xas[idx[4]&7], xbs[idx[4]&7], posts[idx[4]&7], combs[idx[4]&7], nws[idx[4]&7], 1e-20, 1e-6, 2.0, 1e-6, 20, 80, 32) or idx.__setitem__(4, idx[4]+1))
    print(f"M={m:3d}: Base={tb:5.2f} | 160/16={t160_16:5.2f}({t160_16*79/1000:.2f}ms) 160/32={t160_32:5.2f}({t160_32*79/1000:.2f}ms) | 80/16={t80_16:5.2f}({t80_16*79/1000:.2f}ms) 80/32={t80_32:5.2f}({t80_32*79/1000:.2f}ms)")
