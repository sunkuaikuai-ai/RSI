#!/usr/bin/env python3
"""Micro-breakdown of Stage1 (S160 256T vs 128T vs S80 vs S320) & Stage2 (task0 vs task1 vs dual) at M=6,12,24,30."""
import os, sys
LANE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(LANE, "adapter-das"))

import torch
from torch.utils.cpp_extension import load_inline
from hcu_adapter.kernels import mhc_boundary_triton as mb, mhc_stage2_cpp as ms2

dev = torch.device("cuda:0")

SRC = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_bf16.h>
#include <hipcub/hipcub.hpp>
#include <cmath>

using BF16 = c10::BFloat16;
struct alignas(16) BF16x8 { BF16 value[8]; };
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
    float r0, float r1, float r2, float r3, float c0, float c1, float c2, float c3, float pk, float xa) {
    float mx = fmaf(r0, c0, 0.0f); mx = fmaf(r1, c1, mx); mx = fmaf(r2, c2, mx); mx = fmaf(r3, c3, mx);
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

// Stage 1: 160 CTAs x 256 threads (Phase A / Phase B / Full)
template<int DO_AB>
__global__ __launch_bounds__(256, 4) void s1_160_256(
    const BF16* __restrict__ x_in, const BF16* __restrict__ xb_in, const BF16* __restrict__ res_in,
    const float* __restrict__ post_in, const float* __restrict__ comb_in, const float* __restrict__ pre_prev,
    const float* __restrict__ fn_pk160, BF16* __restrict__ res_out, BF16* __restrict__ layer_out,
    float* __restrict__ part_out, int M)
{
    const int cta = blockIdx.x, m_base = blockIdx.y * 16, cur_m = min(16, M - m_base);
    const int tid = threadIdx.x, wid = tid >> 6, lid = tid & 63, h0 = cta * 32;
    __shared__ union {
        struct { uint32_t s_xt[64][18]; float s_post[16][4]; float s_comb[16][16]; float s_pre[16][4]; } a;
        float s_red[4][16 * 24];
    } smem;
    if (tid < cur_m * 4) {
        int mr = tid >> 2, c = tid & 3;
        smem.a.s_post[mr][c] = post_in[(m_base + mr) * 4 + c];
        smem.a.s_pre[mr][c] = pre_prev[(m_base + mr) * 4 + c];
    }
    for (int idx = tid; idx < cur_m * 16; idx += 256) smem.a.s_comb[idx >> 4][idx & 15] = comb_in[(m_base + (idx >> 4)) * 16 + (idx & 15)];
    __syncthreads();
    if constexpr (DO_AB & 1) {
        const int m_loc = tid >> 4;
        if (m_loc < cur_m) {
            const int m = m_base + m_loc, c2 = tid & 15, h = h0 + c2 * 2;
            const int64_t off5k = int64_t(m) * 5120 + h, off20k = int64_t(m) * 20480 + h;
            float sq_local = 0.0f, yf0 = 0.0f, yf1 = 0.0f;
            uint32_t xa_pk = *reinterpret_cast<const uint32_t*>(x_in + off5k);
            uint32_t xb_pk = *reinterpret_cast<const uint32_t*>(xb_in + off5k);
            float xa0 = add_bf16_exact(bf16_bits_to_f32(uint16_t(xa_pk)), bf16_bits_to_f32(uint16_t(xb_pk)));
            float xa1 = add_bf16_exact(bf16_bits_to_f32(uint16_t(xa_pk >> 16)), bf16_bits_to_f32(uint16_t(xb_pk >> 16)));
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
                float c0 = smem.a.s_comb[m_loc][k], c1 = smem.a.s_comb[m_loc][4+k], c2v = smem.a.s_comb[m_loc][8+k], c3 = smem.a.s_comb[m_loc][12+k], pk = smem.a.s_post[m_loc][k];
                uint16_t b0 = f32_to_bf16_bits(post_elem_exact(r0_0, r1_0, r2_0, r3_0, c0, c1, c2v, c3, pk, xa0));
                uint16_t b1 = f32_to_bf16_bits(post_elem_exact(r0_1, r1_1, r2_1, r3_1, c0, c1, c2v, c3, pk, xa1));
                uint32_t out_pk = uint32_t(b0) | (uint32_t(b1) << 16);
                *reinterpret_cast<uint32_t*>(res_out + off20k + k * 5120) = out_pk;
                smem.a.s_xt[k * 16 + c2][m_loc] = out_pk;
                float xt0 = bf16_bits_to_f32(b0), xt1 = bf16_bits_to_f32(b1);
                sq_local += xt0*xt0 + xt1*xt1;
                float pr = smem.a.s_pre[m_loc][k];
                if (k == 0) {
                    #pragma clang fp contract(off)
                    { yf0 = pr*xt0; yf1 = pr*xt1; }
                } else { fma_nofuse(yf0, pr, xt0); fma_nofuse(yf1, pr, xt1); }
            }
            *reinterpret_cast<uint32_t*>(layer_out + off5k) = uint32_t(f32_to_bf16_bits(yf0)) | (uint32_t(f32_to_bf16_bits(yf1)) << 16);
            sq_local += __shfl_xor(sq_local, 1, 64); sq_local += __shfl_xor(sq_local, 2, 64);
            sq_local += __shfl_xor(sq_local, 4, 64); sq_local += __shfl_xor(sq_local, 8, 64);
            if (c2 == 0) part_out[(int64_t(cta) * M + m) * 32 + 24] = sq_local;
        }
        __syncthreads();
    }
    if constexpr (DO_AB & 2) {
        const int lane16 = lid & 15, grp4 = lid >> 4;
        f32x4 acc0 = {0.f,0.f,0.f,0.f}, acc1 = {0.f,0.f,0.f,0.f};
        const float2* wptr = reinterpret_cast<const float2*>(fn_pk160 + ((int64_t(cta)*4+wid)*4*2)*(64*2)) + lid;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            float2 t0 = wptr[(ks*2+0)*64], t1 = wptr[(ks*2+1)*64];
            uint32_t pk = (lane16 < cur_m) ? smem.a.s_xt[wid*16 + ks*4 + grp4][lane16] : 0u;
            f32x2 a = {__uint_as_float(pk << 16), __uint_as_float(pk & 0xffff0000u)};
            acc0 = __builtin_hcu_mmac_16x16x8_f32_lit_lts(a, f32x2{t0.x, t0.y}, acc0, false, false);
            acc1 = __builtin_hcu_mmac_16x16x8_f32_lit_lts(a, f32x2{t1.x, t1.y}, acc1, false, false);
        }
        __syncthreads();
        if (lane16 < cur_m) {
            for (int i=0;i<4;++i) smem.s_red[wid][lane16*24 + grp4 + i*4] = acc0[i];
            smem.s_red[wid][lane16*24 + 16 + grp4] = acc1[0];
            smem.s_red[wid][lane16*24 + 20 + grp4] = acc1[1];
        }
        __syncthreads();
        for (int idx = tid; idx < cur_m * 24; idx += 256) {
            int mr = idx / 24, n = idx - mr * 24;
            part_out[(int64_t(cta) * M + (m_base + mr)) * 32 + n] = smem.s_red[0][idx] + smem.s_red[1][idx] + smem.s_red[2][idx] + smem.s_red[3][idx];
        }
    }
}

// Fast 128-thread Stage 1 (2 waves/CTA, same as Triton 320 CTAs * 2 waves!)
__global__ __launch_bounds__(128, 6) void s1_160_128(
    const BF16* __restrict__ x_in, const BF16* __restrict__ xb_in, const BF16* __restrict__ res_in,
    const float* __restrict__ post_in, const float* __restrict__ comb_in, const float* __restrict__ pre_prev,
    const float* __restrict__ fn_pk160, BF16* __restrict__ res_out, BF16* __restrict__ layer_out,
    float* __restrict__ part_out, int M)
{
    const int cta = blockIdx.x, m_base = blockIdx.y * 16, cur_m = min(16, M - m_base);
    const int tid = threadIdx.x, wid = tid >> 6, lid = tid & 63, h0 = cta * 32;
    __shared__ union {
        struct { uint32_t s_xt[64][18]; float s_post[16][4]; float s_comb[16][16]; float s_pre[16][4]; } a;
        float s_red[2][16 * 24];
    } smem;
    if (tid < cur_m * 4) {
        int mr = tid >> 2, c = tid & 3;
        smem.a.s_post[mr][c] = post_in[(m_base + mr) * 4 + c];
        smem.a.s_pre[mr][c] = pre_prev[(m_base + mr) * 4 + c];
    }
    for (int idx = tid; idx < cur_m * 16; idx += 128) smem.a.s_comb[idx >> 4][idx & 15] = comb_in[(m_base + (idx >> 4)) * 16 + (idx & 15)];
    __syncthreads();
    for (int m_loc = tid >> 4; m_loc < cur_m; m_loc += 8) {
        const int m = m_base + m_loc, c2 = tid & 15, h = h0 + c2 * 2;
        const int64_t off5k = int64_t(m) * 5120 + h, off20k = int64_t(m) * 20480 + h;
        float sq_local = 0.0f, yf0 = 0.0f, yf1 = 0.0f;
        uint32_t xa_pk = *reinterpret_cast<const uint32_t*>(x_in + off5k);
        uint32_t xb_pk = *reinterpret_cast<const uint32_t*>(xb_in + off5k);
        float xa0 = add_bf16_exact(bf16_bits_to_f32(uint16_t(xa_pk)), bf16_bits_to_f32(uint16_t(xb_pk)));
        float xa1 = add_bf16_exact(bf16_bits_to_f32(uint16_t(xa_pk >> 16)), bf16_bits_to_f32(uint16_t(xb_pk >> 16)));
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
            float c0 = smem.a.s_comb[m_loc][k], c1 = smem.a.s_comb[m_loc][4+k], c2v = smem.a.s_comb[m_loc][8+k], c3 = smem.a.s_comb[m_loc][12+k], pk = smem.a.s_post[m_loc][k];
            uint16_t b0 = f32_to_bf16_bits(post_elem_exact(r0_0, r1_0, r2_0, r3_0, c0, c1, c2v, c3, pk, xa0));
            uint16_t b1 = f32_to_bf16_bits(post_elem_exact(r0_1, r1_1, r2_1, r3_1, c0, c1, c2v, c3, pk, xa1));
            uint32_t out_pk = uint32_t(b0) | (uint32_t(b1) << 16);
            *reinterpret_cast<uint32_t*>(res_out + off20k + k * 5120) = out_pk;
            smem.a.s_xt[k * 16 + c2][m_loc] = out_pk;
            float xt0 = bf16_bits_to_f32(b0), xt1 = bf16_bits_to_f32(b1);
            sq_local += xt0*xt0 + xt1*xt1;
            float pr = smem.a.s_pre[m_loc][k];
            if (k == 0) {
                #pragma clang fp contract(off)
                { yf0 = pr*xt0; yf1 = pr*xt1; }
            } else { fma_nofuse(yf0, pr, xt0); fma_nofuse(yf1, pr, xt1); }
        }
        *reinterpret_cast<uint32_t*>(layer_out + off5k) = uint32_t(f32_to_bf16_bits(yf0)) | (uint32_t(f32_to_bf16_bits(yf1)) << 16);
        sq_local += __shfl_xor(sq_local, 1, 64); sq_local += __shfl_xor(sq_local, 2, 64);
        sq_local += __shfl_xor(sq_local, 4, 64); sq_local += __shfl_xor(sq_local, 8, 64);
        if (c2 == 0) part_out[(int64_t(cta) * M + m) * 32 + 24] = sq_local;
    }
    __syncthreads();
    const int lane16 = lid & 15, grp4 = lid >> 4;
    f32x4 acc0 = {0.f,0.f,0.f,0.f}, acc1 = {0.f,0.f,0.f,0.f};
    // Wave wid handles streams wid and wid+2 (8 ksteps per wave!)
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        int st = wid * 2 + sub;
        const float2* wptr = reinterpret_cast<const float2*>(fn_pk160 + ((int64_t(cta)*4+st)*4*2)*(64*2)) + lid;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            float2 t0 = wptr[(ks*2+0)*64], t1 = wptr[(ks*2+1)*64];
            uint32_t pk = (lane16 < cur_m) ? smem.a.s_xt[st*16 + ks*4 + grp4][lane16] : 0u;
            f32x2 a = {__uint_as_float(pk << 16), __uint_as_float(pk & 0xffff0000u)};
            acc0 = __builtin_hcu_mmac_16x16x8_f32_lit_lts(a, f32x2{t0.x, t0.y}, acc0, false, false);
            acc1 = __builtin_hcu_mmac_16x16x8_f32_lit_lts(a, f32x2{t1.x, t1.y}, acc1, false, false);
        }
    }
    __syncthreads();
    if (lane16 < cur_m) {
        for (int i=0;i<4;++i) smem.s_red[wid][lane16*24 + grp4 + i*4] = acc0[i];
        smem.s_red[wid][lane16*24 + 16 + grp4] = acc1[0];
        smem.s_red[wid][lane16*24 + 20 + grp4] = acc1[1];
    }
    __syncthreads();
    for (int idx = tid; idx < cur_m * 24; idx += 128) {
        int mr = idx / 24, n = idx - mr * 24;
        part_out[(int64_t(cta) * M + (m_base + mr)) * 32 + n] = smem.s_red[0][idx] + smem.s_red[1][idx];
    }
}

// Standalone RMSNorm+INT8 (task 0 only) vs Sinkhorn (task 1 only)
__global__ __launch_bounds__(640) void s2_task0(
    const BF16* __restrict__ layer_in, const BF16* __restrict__ norm_w,
    BF16* __restrict__ y_out, int8_t* __restrict__ q_out, float* __restrict__ q_scales, float norm_eps)
{
    const int row = blockIdx.x, tid = threadIdx.x;
    const int64_t offset = int64_t(row) * 5120;
    BF16x8 src, weight, rounded;
    float sum = 0.f;
    const int col = tid * 8;
    src = *reinterpret_cast<const BF16x8*>(layer_in + offset + col);
    weight = *reinterpret_cast<const BF16x8*>(norm_w + col);
    #pragma unroll
    for (int j=0;j<8;++j) { float v = float(src.value[j]); sum += v*v; }
    using Reduce = hipcub::BlockReduce<float, 1024>;
    __shared__ union { typename Reduce::TempStorage s; typename Reduce::TempStorage m; } rtmp;
    __shared__ float inv_rms, absmax;
    sum = Reduce(rtmp.s).Reduce(sum, hipcub::Sum{}, 640);
    if (tid == 0) inv_rms = rsqrtf(sum / 5120.f + norm_eps);
    __syncthreads();
    float lmax = 0.f;
    #pragma unroll
    for (int j=0;j<8;++j) {
        rounded.value[j].x = f32_to_bf16_bits(float(src.value[j]) * inv_rms * float(weight.value[j]));
        lmax = fmaxf(lmax, fabsf(float(rounded.value[j])));
    }
    *reinterpret_cast<BF16x8*>(y_out + offset + col) = rounded;
    float maxv = Reduce(rtmp.m).Reduce(lmax, hipcub::Max{}, 640);
    if (tid == 0) { absmax = maxv; q_scales[row] = maxv / 127.f; }
    __syncthreads();
    float inv_s = absmax == 0.f ? 0.f : 127.f / absmax;
    uint64_t qp = 0;
    #pragma unroll
    for (int j=0;j<8;++j) {
        float v = std::nearbyint(float(rounded.value[j]) * inv_s);
        v = (v < -128.f) ? -128.f : ((v > 127.f) ? 127.f : v);
        qp |= (uint64_t(static_cast<uint8_t>(static_cast<int8_t>(v))) << (j*8));
    }
    *reinterpret_cast<uint64_t*>(q_out + offset + col) = qp;
}

__global__ __launch_bounds__(640) void s2_task1(
    const float* __restrict__ part_in, const float* __restrict__ scale_ptr, const float* __restrict__ base_ptr,
    float* __restrict__ pre_out, float* __restrict__ post_out, float* __restrict__ comb_out, int M)
{
    const int row = blockIdx.x, tid = threadIdx.x;
    const int grp = tid >> 5, col = tid & 31;
    __shared__ float s_part[20][25];
    float acc = 0.0f;
    if (col < 25) {
        #pragma unroll
        for (int s = grp; s < 160; s += 20) acc += part_in[(int64_t(s)*M + row)*32 + col];
        s_part[grp][col] = acc;
    }
    __syncthreads();
    __shared__ float s_mix[25];
    if (tid < 25) {
        float tot = 0.f; for (int g=0;g<20;++g) tot += s_part[g][tid]; s_mix[tid] = tot;
    }
    __syncthreads();
    if (tid < 16) {
        const float rsqrt_v = rsqrtf(s_mix[24] * (1.0f / 20480.0f) + 1e-20f);
        if (tid < 4) {
            pre_out[row*4+tid] = fast_rcp_nr(1.f+expf(-(s_mix[tid]*rsqrt_v*scale_ptr[0]+base_ptr[tid]))) + 1e-6f;
            post_out[row*4+tid] = 2.f * fast_rcp_nr(1.f+expf(-(s_mix[4+tid]*rsqrt_v*scale_ptr[1]+base_ptr[4+tid])));
        }
        const int r = tid>>2, c = tid&3, tl = c*4+r;
        float val = s_mix[8+tid]*rsqrt_v*scale_ptr[2]+base_ptr[8+tid];
        float rmax = dpp_max4(val); val = expf(val - rmax); val = val * fast_rcp_nr(dpp_sum4(val)) + 1e-6f;
        float tv = __shfl(val, tl, 64); tv = tv * fast_rcp_nr(dpp_sum4(tv) + 1e-6f); val = __shfl(tv, tl, 64);
        for (int it=1;it<20;++it) {
            val = val * fast_rcp_nr(dpp_sum4(val) + 1e-6f);
            float tv2 = __shfl(val, tl, 64); tv2 = tv2 * fast_rcp_nr(dpp_sum4(tv2) + 1e-6f); val = __shfl(tv2, tl, 64);
        }
        comb_out[row*16+tid] = val;
    }
}

void launch(int kind, torch::Tensor res, torch::Tensor fn_pk160, torch::Tensor scale, torch::Tensor base,
            torch::Tensor pre_prev, torch::Tensor xa, torch::Tensor xb, torch::Tensor post_in, torch::Tensor comb_in,
            torch::Tensor norm_w, torch::Tensor res_out, torch::Tensor layer, torch::Tensor part_out,
            torch::Tensor y_out, torch::Tensor q_out, torch::Tensor q_scales,
            torch::Tensor pre, torch::Tensor post, torch::Tensor comb)
{
    int M = res.size(0), gy = (M + 15) / 16;
    auto s = at::cuda::getCurrentCUDAStream().stream();
    if (kind == 0) {
        s1_160_256<1><<<dim3(160, gy), 256, 0, s>>>(xa.data_ptr<BF16>(), xb.data_ptr<BF16>(), res.data_ptr<BF16>(), post_in.data_ptr<float>(), comb_in.data_ptr<float>(), pre_prev.data_ptr<float>(), fn_pk160.data_ptr<float>(), res_out.data_ptr<BF16>(), layer.data_ptr<BF16>(), part_out.data_ptr<float>(), M);
    } else if (kind == 1) {
        s1_160_256<2><<<dim3(160, gy), 256, 0, s>>>(xa.data_ptr<BF16>(), xb.data_ptr<BF16>(), res.data_ptr<BF16>(), post_in.data_ptr<float>(), comb_in.data_ptr<float>(), pre_prev.data_ptr<float>(), fn_pk160.data_ptr<float>(), res_out.data_ptr<BF16>(), layer.data_ptr<BF16>(), part_out.data_ptr<float>(), M);
    } else if (kind == 2) {
        s1_160_256<3><<<dim3(160, gy), 256, 0, s>>>(xa.data_ptr<BF16>(), xb.data_ptr<BF16>(), res.data_ptr<BF16>(), post_in.data_ptr<float>(), comb_in.data_ptr<float>(), pre_prev.data_ptr<float>(), fn_pk160.data_ptr<float>(), res_out.data_ptr<BF16>(), layer.data_ptr<BF16>(), part_out.data_ptr<float>(), M);
    } else if (kind == 3) {
        s1_160_128<<<dim3(160, gy), 128, 0, s>>>(xa.data_ptr<BF16>(), xb.data_ptr<BF16>(), res.data_ptr<BF16>(), post_in.data_ptr<float>(), comb_in.data_ptr<float>(), pre_prev.data_ptr<float>(), fn_pk160.data_ptr<float>(), res_out.data_ptr<BF16>(), layer.data_ptr<BF16>(), part_out.data_ptr<float>(), M);
    } else if (kind == 4) {
        s2_task0<<<M, 640, 0, s>>>(layer.data_ptr<BF16>(), norm_w.data_ptr<BF16>(), y_out.data_ptr<BF16>(), q_out.data_ptr<int8_t>(), q_scales.data_ptr<float>(), 1e-6f);
    } else if (kind == 5) {
        s2_task1<<<M, 640, 0, s>>>(part_out.data_ptr<float>(), scale.data_ptr<float>(), base.data_ptr<float>(), pre.data_ptr<float>(), post.data_ptr<float>(), comb.data_ptr<float>(), M);
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("launch", &launch); }
'''

mod = load_inline("proto_mhc_brk_v1", cpp_sources="", cuda_sources=SRC, extra_cuda_cflags=["-O3"], verbose=False)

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
fns160 = [(torch.zeros((32, 20480), dtype=torch.float32, device=dev).scatter_(0, torch.arange(24, device=dev)[:, None].expand(24, 20480), f)).view(2, 16, 4, 160, 4, 4, 2).permute(3, 2, 4, 0, 5, 1, 6).contiguous() for f in fns]
scales = [torch.randn((3,), dtype=torch.float32, device=dev) * 0.1 for _ in range(8)]
bases = [torch.randn((24,), dtype=torch.float32, device=dev) * 0.1 for _ in range(8)]
nws = [torch.randn((5120,), dtype=torch.bfloat16, device=dev) for _ in range(8)]

for m in [6, 12, 24, 30]:
    ress = [torch.randn((m, 4, 5120), dtype=torch.bfloat16, device=dev) for _ in range(8)]
    xas = [torch.randn((m, 5120), dtype=torch.bfloat16, device=dev) for _ in range(8)]
    xbs = [torch.randn((m, 5120), dtype=torch.bfloat16, device=dev) for _ in range(8)]
    posts = [torch.rand((m, 4, 1), dtype=torch.float32, device=dev) for _ in range(8)]
    combs = [torch.rand((m, 4, 4), dtype=torch.float32, device=dev) * 0.25 for _ in range(8)]
    prevs = [torch.rand((m, 4), dtype=torch.float32, device=dev) * 0.25 for _ in range(8)]
    ro = torch.empty_like(ress[0]); li = torch.empty((m, 5120), dtype=torch.bfloat16, device=dev)
    po = torch.empty((160, m, 32), dtype=torch.float32, device=dev)
    yo = torch.empty((m, 5120), dtype=torch.bfloat16, device=dev)
    qo = torch.empty((m, 5120), dtype=torch.int8, device=dev); qs = torch.empty((m, 1), dtype=torch.float32, device=dev)
    preo = torch.empty((m, 4), dtype=torch.float32, device=dev); posto = torch.empty((m, 4, 1), dtype=torch.float32, device=dev); combo = torch.empty((m, 4, 4), dtype=torch.float32, device=dev)
    vals = []
    for k in range(6):
        idx = [0]
        def step(k=k, idx=idx):
            i = idx[0] & 7; idx[0] += 1
            mod.launch(k, ress[i], fns160[i], scales[i], bases[i], prevs[i], xas[i], xbs[i], posts[i], combs[i], nws[i], ro, li, po, yo, qo, qs, preo, posto, combo)
        vals.append(bench_graph(step))
    idx = [0]
    def e128():
        i = idx[0] & 7; idx[0] += 1
        mod.launch(3, ress[i], fns160[i], scales[i], bases[i], prevs[i], xas[i], xbs[i], posts[i], combs[i], nws[i], ro, li, po, yo, qo, qs, preo, posto, combo)
        mod.launch(4, ress[i], fns160[i], scales[i], bases[i], prevs[i], xas[i], xbs[i], posts[i], combs[i], nws[i], ro, li, po, yo, qo, qs, preo, posto, combo)
    t128_dual = bench_graph(lambda: (mod.launch(3, ress[0], fns160[0], scales[0], bases[0], prevs[0], xas[0], xbs[0], posts[0], combs[0], nws[0], ro, li, po, yo, qo, qs, preo, posto, combo), mod.launch(4, ress[0], fns160[0], scales[0], bases[0], prevs[0], xas[0], xbs[0], posts[0], combs[0], nws[0], ro, li, po, yo, qo, qs, preo, posto, combo)))
    print(f"M={m:2d}: 256_PhA={vals[0]:5.2f} 256_PhB={vals[1]:5.2f} 256_Full={vals[2]:5.2f} | 128_Full={vals[3]:5.2f} | S2_T0={vals[4]:5.2f} S2_T1={vals[5]:5.2f}")
