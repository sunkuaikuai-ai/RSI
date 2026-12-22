#!/usr/bin/env python3
"""Prototype & benchmark Approach A (1-kernel grid=(M,)) vs Approach B (2-kernel Stage1(64)+Stage2(M,2)) for mHC."""
import os, sys, statistics
LANE = os.path.dirname(os.path.abspath(__file__))
DEV = os.path.dirname(os.path.dirname(LANE))
sys.path.insert(0, os.path.join(LANE, "adapter-das"))

import torch
import triton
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

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float x) {
    return __bfloat16_as_ushort(__float2bfloat16(x));
}
__device__ __forceinline__ float bf16_bits_to_f32(uint16_t u) {
    BF16 b; b.x = u; return float(b);
}

// =========================================================================
// Approach A: Single-Kernel 1-CTA-per-Token (grid=(M,), block=640)
//   - Zero cross-CTA barrier, zero intermediate part_mix/part_sq/layer alloc!
//   - fn_packed layout: [24, 4, 2, 640, 4] FP32 (coalesced float4 per thread)
// =========================================================================
template<bool HAS_POST, bool HAS_ADD, bool HAS_COMBINE, bool HAS_NORM, bool EMIT_INT8>
__global__ __launch_bounds__(640, 1) void mhc_1k_token_kernel(
    const BF16* __restrict__ x_in,       // [M, 5120]
    const BF16* __restrict__ xb_in,      // [M, 5120]
    const BF16* __restrict__ res_in,     // [M, 4, 5120]
    const float* __restrict__ post_in,   // [M, 4]
    const float* __restrict__ comb_in,   // [M, 16]
    const float* __restrict__ pre_prev,  // [M, 4]
    const float* __restrict__ fn_pk,     // [24, 4, 2, 640, 4]
    const float* __restrict__ scale_ptr, // [3]
    const float* __restrict__ base_ptr,  // [24]
    const BF16*  __restrict__ norm_w,    // [5120]
    BF16*        __restrict__ res_out,   // [M, 4, 5120]
    BF16*        __restrict__ y_out,     // [M, 5120]
    int8_t*      __restrict__ q_out,     // [M, 5120]
    float*       __restrict__ q_scales,  // [M, 1]
    float*       __restrict__ pre_out,   // [M, 4]
    float*       __restrict__ post_out,  // [M, 4]
    float*       __restrict__ comb_out,  // [M, 16]
    int M, float rms_eps, float hc_eps, float post_mult, float norm_eps, int iters)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int col = tid * 8;
    const int64_t off5k = int64_t(row) * 5120 + col;
    const int64_t off20k = int64_t(row) * 20480 + col;

    float xt[4][8];
    BF16x8 layer_v;
    if constexpr (HAS_POST) {
        BF16x8 xa_v = *reinterpret_cast<const BF16x8*>(x_in + off5k);
        float xa_f[8];
        if constexpr (HAS_ADD) {
            BF16x8 xb_v = *reinterpret_cast<const BF16x8*>(xb_in + off5k);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                xa_f[j] = bf16_bits_to_f32(f32_to_bf16_bits(__fadd_rn(float(xa_v.value[j]), float(xb_v.value[j]))));
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) xa_f[j] = float(xa_v.value[j]);
        }
        BF16x8 r_v[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) r_v[k] = *reinterpret_cast<const BF16x8*>(res_in + off20k + k * 5120);
        float pk[4];
        float ck[4][4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            pk[k] = post_in[row * 4 + k];
            #pragma unroll
            for (int j = 0; j < 4; ++j) ck[k][j] = comb_in[row * 16 + j * 4 + k];
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            BF16x8 ob;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float mx = fmaf(float(r_v[0].value[j]), ck[k][0], 0.0f);
                mx = fmaf(float(r_v[1].value[j]), ck[k][1], mx);
                mx = fmaf(float(r_v[2].value[j]), ck[k][2], mx);
                mx = fmaf(float(r_v[3].value[j]), ck[k][3], mx);
                float v = __fadd_rn(mx, __fmul_rn(xa_f[j], pk[k]));
                ob.value[j].x = f32_to_bf16_bits(v);
                xt[k][j] = float(ob.value[j]);
            }
            *reinterpret_cast<BF16x8*>(res_out + off20k + k * 5120) = ob;
            if constexpr (!HAS_COMBINE) {
                if (k == 0) layer_v = ob;
            }
        }
    } else {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            BF16x8 r_v = *reinterpret_cast<const BF16x8*>(res_in + off20k + k * 5120);
            #pragma unroll
            for (int j = 0; j < 8; ++j) xt[k][j] = float(r_v.value[j]);
            if constexpr (!HAS_COMBINE) {
                if (k == 0) layer_v = r_v;
            }
        }
    }

    if constexpr (HAS_COMBINE) {
        float pp[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) pp[k] = pre_prev[row * 4 + k];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float yf = __fmul_rn(pp[0], xt[0][j]);
            yf = __fadd_rn(yf, __fmul_rn(pp[1], xt[1][j]));
            yf = __fadd_rn(yf, __fmul_rn(pp[2], xt[2][j]));
            yf = __fadd_rn(yf, __fmul_rn(pp[3], xt[3][j]));
            layer_v.value[j].x = f32_to_bf16_bits(yf);
        }
    }

    // Exact RMSNorm + INT8 using layer_v directly in registers!
    using Reduce = hipcub::BlockReduce<float, 1024>;
    __shared__ typename Reduce::TempStorage sum_temp;
    __shared__ typename Reduce::TempStorage max_temp;
    __shared__ float inverse_rms;
    __shared__ float absmax;

    if constexpr (HAS_NORM) {
        float sum = 0.0f;
        BF16x8 w_v = *reinterpret_cast<const BF16x8*>(norm_w + col);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = float(layer_v.value[j]);
            sum += v * v;
        }
        sum = Reduce(sum_temp).Reduce(sum, hipcub::Sum{}, 640);
        if (tid == 0) inverse_rms = rsqrtf(sum / 5120.0f + norm_eps);
        __syncthreads();

        float local_max = 0.0f;
        BF16x8 rounded;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float normalized = float(layer_v.value[j]) * inverse_rms * float(w_v.value[j]);
            rounded.value[j].x = f32_to_bf16_bits(normalized);
            if constexpr (EMIT_INT8) local_max = fmaxf(local_max, fabsf(float(rounded.value[j])));
        }
        *reinterpret_cast<BF16x8*>(y_out + off5k) = rounded;
        if constexpr (EMIT_INT8) {
            float maximum = Reduce(max_temp).Reduce(local_max, hipcub::Max{}, 640);
            if (tid == 0) {
                absmax = maximum;
                q_scales[row] = maximum / 127.0f;
            }
            __syncthreads();
            const float inv_scale = absmax == 0.0f ? 0.0f : 127.0f / absmax;
            uint64_t qpack = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float v = std::nearbyint(float(rounded.value[j]) * inv_scale);
                v = (v < -128.0f) ? -128.0f : ((v > 127.0f) ? 127.0f : v);
                qpack |= (uint64_t(static_cast<uint8_t>(static_cast<int8_t>(v))) << (j * 8));
            }
            *reinterpret_cast<uint64_t*>(q_out + off5k) = qpack;
        }
    } else {
        *reinterpret_cast<BF16x8*>(y_out + off5k) = layer_v;
    }

    // Now mHC dot product over 24 rows x 4 streams x 8 cols per thread!
    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) sq += xt[k][j] * xt[k][j];
    }

    const float4* fn4 = reinterpret_cast<const float4*>(fn_pk);
    float acc[24];
    #pragma unroll
    for (int n = 0; n < 24; ++n) acc[n] = 0.0f;

    #pragma unroll 4
    for (int n = 0; n < 24; ++n) {
        float a = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int64_t base0 = (int64_t(n * 4 + k) * 2) * 640 + tid;
            float4 w0 = fn4[base0];
            float4 w1 = fn4[base0 + 640];
            a = fmaf(xt[k][0], w0.x, a);
            a = fmaf(xt[k][1], w0.y, a);
            a = fmaf(xt[k][2], w0.z, a);
            a = fmaf(xt[k][3], w0.w, a);
            a = fmaf(xt[k][4], w1.x, a);
            a = fmaf(xt[k][5], w1.y, a);
            a = fmaf(xt[k][6], w1.z, a);
            a = fmaf(xt[k][7], w1.w, a);
        }
        acc[n] = a;
    }

    // Warp reduction -> 10 warps in LDS -> wave0 Sinkhorn
    __shared__ float s_warp[10][25];
    const int wid = tid >> 6;
    const int lid = tid & 63;
    #pragma unroll
    for (int n = 0; n < 24; ++n) {
        float v = acc[n];
        #pragma unroll
        for (int d = 32; d > 0; d >>= 1) v += __shfl_xor(v, d, 64);
        if (lid == 0) s_warp[wid][n] = v;
    }
    {
        float v = sq;
        #pragma unroll
        for (int d = 32; d > 0; d >>= 1) v += __shfl_xor(v, d, 64);
        if (lid == 0) s_warp[wid][24] = v;
    }
    __syncthreads();

    __shared__ float s_mix[25];
    if (tid < 25) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 10; ++w) tot += s_warp[w][tid];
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

// =========================================================================
// Approach B: 2-Kernel Native HIP (Stage1 grid=(64,1,1), block=320 -> Stage2)
//   - fn_pk64 layout: [64, 24, 320] FP32 (ZERO padding = 1.97 MB total!)
//   - Reads fn ONCE across ALL M tokens!
// =========================================================================
template<bool HAS_POST, bool HAS_ADD, bool HAS_COMBINE>
__global__ __launch_bounds__(320, 1) void mhc_2k_stage1_kernel(
    const BF16* __restrict__ x_in,
    const BF16* __restrict__ xb_in,
    const BF16* __restrict__ res_in,
    const float* __restrict__ post_in,
    const float* __restrict__ comb_in,
    const float* __restrict__ pre_prev,
    const float* __restrict__ fn_pk64,  // [64, 24, 320]
    BF16*        __restrict__ res_out,
    BF16*        __restrict__ layer_out,
    float*       __restrict__ part_mix, // [64, M, 24]
    float*       __restrict__ part_sq,  // [64, M]
    int M)
{
    const int cta = blockIdx.x;
    const int tid = threadIdx.x; // 0..319
    const int k = tid / 80;      // 0..3
    const int h_loc = tid - k * 80; // 0..79
    const int h = cta * 80 + h_loc;

    float w[24];
    const float* w_base = fn_pk64 + int64_t(cta) * (24 * 320) + tid;
    #pragma unroll
    for (int n = 0; n < 24; ++n) {
        // streaming load via __ldg or normal load (each CTA loads 30 KB unique slice!)
        w[n] = w_base[n * 320];
    }

    __shared__ float s_res[4][81];
    __shared__ float s_xa[81];
    __shared__ float s_post[4];
    __shared__ float s_comb[16];
    __shared__ float s_pre[4];
    __shared__ float s_red[5][25];

    const int wid = tid >> 6;
    const int lid = tid & 63;

    for (int m = 0; m < M; ++m) {
        if constexpr (HAS_POST) {
            s_res[k][h_loc] = float(res_in[int64_t(m) * 20480 + k * 5120 + h]);
            if (tid < 80) {
                float xaf = float(x_in[int64_t(m) * 5120 + h]);
                if constexpr (HAS_ADD) {
                    float xbf = float(xb_in[int64_t(m) * 5120 + h]);
                    xaf = bf16_bits_to_f32(f32_to_bf16_bits(__fadd_rn(xaf, xbf)));
                }
                s_xa[h_loc] = xaf;
            }
            if (tid < 4) s_post[tid] = post_in[m * 4 + tid];
            if (tid < 16) s_comb[tid] = comb_in[m * 16 + tid];
            if constexpr (HAS_COMBINE) {
                if (tid < 4) s_pre[tid] = pre_prev[m * 4 + tid];
            }
            __syncthreads();

            float r0 = s_res[0][h_loc], r1 = s_res[1][h_loc], r2 = s_res[2][h_loc], r3 = s_res[3][h_loc];
            float xa = s_xa[h_loc];
            float mx = fmaf(r0, s_comb[0 * 4 + k], 0.0f);
            mx = fmaf(r1, s_comb[1 * 4 + k], mx);
            mx = fmaf(r2, s_comb[2 * 4 + k], mx);
            mx = fmaf(r3, s_comb[3 * 4 + k], mx);
            float v = __fadd_rn(mx, __fmul_rn(xa, s_post[k]));
            uint16_t vb_bits = f32_to_bf16_bits(v);
            BF16 vb; vb.x = vb_bits;
            res_out[int64_t(m) * 20480 + k * 5120 + h] = vb;
            float xt = float(vb);

            if (tid < 80) {
                if constexpr (HAS_COMBINE) {
                    float yf = 0.0f;
                    #pragma unroll
                    for (int kk = 0; kk < 4; ++kk) {
                        float mkk = fmaf(r0, s_comb[0 * 4 + kk], 0.0f);
                        mkk = fmaf(r1, s_comb[1 * 4 + kk], mkk);
                        mkk = fmaf(r2, s_comb[2 * 4 + kk], mkk);
                        mkk = fmaf(r3, s_comb[3 * 4 + kk], mkk);
                        float xtk = bf16_bits_to_f32(f32_to_bf16_bits(__fadd_rn(mkk, __fmul_rn(xa, s_post[kk]))));
                        yf = __fadd_rn(yf, __fmul_rn(s_pre[kk], xtk));
                    }
                    BF16 yb; yb.x = f32_to_bf16_bits(yf);
                    layer_out[int64_t(m) * 5120 + h] = yb;
                } else {
                    layer_out[int64_t(m) * 5120 + h] = vb;
                }
            }

            float sq = xt * xt;
            #pragma unroll
            for (int d = 32; d > 0; d >>= 1) sq += __shfl_xor(sq, d, 64);
            if (lid == 0) s_red[wid][24] = sq;

            #pragma unroll
            for (int n = 0; n < 24; ++n) {
                float p = xt * w[n];
                #pragma unroll
                for (int d = 32; d > 0; d >>= 1) p += __shfl_xor(p, d, 64);
                if (lid == 0) s_red[wid][n] = p;
            }
            __syncthreads();
            if (tid < 24) {
                part_mix[(int64_t(cta) * M + m) * 24 + tid] =
                    s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid] + s_red[4][tid];
            } else if (tid == 24) {
                part_sq[int64_t(cta) * M + m] =
                    s_red[0][24] + s_red[1][24] + s_red[2][24] + s_red[3][24] + s_red[4][24];
            }
            __syncthreads();
        } else {
            float xt = float(res_in[int64_t(m) * 20480 + k * 5120 + h]);
            if constexpr (HAS_COMBINE) {
                s_res[k][h_loc] = xt;
                if (tid < 4) s_pre[tid] = pre_prev[m * 4 + tid];
                __syncthreads();
                if (tid < 80) {
                    float yf = __fmul_rn(s_pre[0], s_res[0][h_loc]);
                    yf = __fadd_rn(yf, __fmul_rn(s_pre[1], s_res[1][h_loc]));
                    yf = __fadd_rn(yf, __fmul_rn(s_pre[2], s_res[2][h_loc]));
                    yf = __fadd_rn(yf, __fmul_rn(s_pre[3], s_res[3][h_loc]));
                    BF16 yb; yb.x = f32_to_bf16_bits(yf);
                    layer_out[int64_t(m) * 5120 + h] = yb;
                }
            } else {
                if (tid < 80) {
                    BF16 yb; yb.x = f32_to_bf16_bits(xt);
                    layer_out[int64_t(m) * 5120 + h] = yb;
                }
            }
            float sq = xt * xt;
            #pragma unroll
            for (int d = 32; d > 0; d >>= 1) sq += __shfl_xor(sq, d, 64);
            if (lid == 0) s_red[wid][24] = sq;
            #pragma unroll
            for (int n = 0; n < 24; ++n) {
                float p = xt * w[n];
                #pragma unroll
                for (int d = 32; d > 0; d >>= 1) p += __shfl_xor(p, d, 64);
                if (lid == 0) s_red[wid][n] = p;
            }
            __syncthreads();
            if (tid < 24) {
                part_mix[(int64_t(cta) * M + m) * 24 + tid] =
                    s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid] + s_red[4][tid];
            } else if (tid == 24) {
                part_sq[int64_t(cta) * M + m] =
                    s_red[0][24] + s_red[1][24] + s_red[2][24] + s_red[3][24] + s_red[4][24];
            }
            __syncthreads();
        }
    }
}

template<int Threads, int SLICES, bool HAS_NORM, bool EMIT_INT8>
__global__ __launch_bounds__(1024) void mhc_2k_stage2_kernel(
    const float* __restrict__ part_mix, const float* __restrict__ part_sq,
    const float* __restrict__ scale_ptr, const float* __restrict__ base_ptr,
    const BF16* __restrict__ layer_in, const BF16* __restrict__ norm_w,
    float* __restrict__ pre_out, float* __restrict__ post_out, float* __restrict__ comb_out,
    BF16* __restrict__ y_out, int8_t* __restrict__ q_out, float* __restrict__ q_scales,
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
        __shared__ typename Reduce::TempStorage sum_temp, max_temp;
        __shared__ float inverse_rms, absmax;
        sum = Reduce(sum_temp).Reduce(sum, hipcub::Sum{}, Threads);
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
                    rounded[part].value[j].x = __bfloat16_as_ushort(__float2bfloat16(normalized));
                    if constexpr (EMIT_INT8) local_max = fmaxf(local_max, fabsf(float(rounded[part].value[j])));
                }
                *reinterpret_cast<BF16x8*>(y_out + offset + col) = rounded[part];
            }
        }
        if constexpr (EMIT_INT8) {
            float maximum = Reduce(max_temp).Reduce(local_max, hipcub::Max{}, Threads);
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
    const int grp = tid >> 5, col = tid & 31;
    __shared__ float s_part[NGRP][25];
    float acc = 0.0f;
    if (col < 24) {
        #pragma unroll
        for (int s = grp; s < SLICES; s += NGRP) acc += part_mix[(int64_t(s) * M + row) * 24 + col];
        s_part[grp][col] = acc;
    } else if (col == 24) {
        #pragma unroll
        for (int s = grp; s < SLICES; s += NGRP) acc += part_sq[int64_t(s) * M + row];
        s_part[grp][24] = acc;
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
run_1k(torch::Tensor res, torch::Tensor fn_pk, torch::Tensor scale, torch::Tensor base,
       torch::Tensor pre_prev, torch::Tensor xa, torch::Tensor xb,
       torch::Tensor post_in, torch::Tensor comb_in, torch::Tensor norm_w,
       double rms_eps, double hc_eps, double post_mult, double norm_eps, int64_t iters, bool has_add)
{
    int M = res.size(0);
    auto opts_f = scale.options();
    auto opts_b = res.options();
    auto res_out = torch::empty_like(res);
    auto y_out = torch::empty({M, 5120}, opts_b);
    auto q_out = torch::empty({M, 5120}, opts_b.dtype(torch::kInt8));
    auto q_scales = torch::empty({M, 1}, opts_f);
    auto pre = torch::empty({M, 4}, opts_f);
    auto post = torch::empty({M, 4, 1}, opts_f);
    auto comb = torch::empty({M, 4, 4}, opts_f);
    auto s = at::cuda::getCurrentCUDAStream().stream();
    if (has_add) {
        mhc_1k_token_kernel<true, true, true, true, true><<<M, 640, 0, s>>>(
            xa.data_ptr<BF16>(), xb.data_ptr<BF16>(), res.data_ptr<BF16>(),
            post_in.data_ptr<float>(), comb_in.data_ptr<float>(), pre_prev.data_ptr<float>(),
            fn_pk.data_ptr<float>(), scale.data_ptr<float>(), base.data_ptr<float>(),
            norm_w.data_ptr<BF16>(), res_out.data_ptr<BF16>(), y_out.data_ptr<BF16>(),
            q_out.data_ptr<int8_t>(), q_scales.data_ptr<float>(),
            pre.data_ptr<float>(), post.data_ptr<float>(), comb.data_ptr<float>(),
            M, float(rms_eps), float(hc_eps), float(post_mult), float(norm_eps), int(iters));
    } else {
        mhc_1k_token_kernel<true, false, true, true, true><<<M, 640, 0, s>>>(
            xa.data_ptr<BF16>(), nullptr, res.data_ptr<BF16>(),
            post_in.data_ptr<float>(), comb_in.data_ptr<float>(), pre_prev.data_ptr<float>(),
            fn_pk.data_ptr<float>(), scale.data_ptr<float>(), base.data_ptr<float>(),
            norm_w.data_ptr<BF16>(), res_out.data_ptr<BF16>(), y_out.data_ptr<BF16>(),
            q_out.data_ptr<int8_t>(), q_scales.data_ptr<float>(),
            pre.data_ptr<float>(), post.data_ptr<float>(), comb.data_ptr<float>(),
            M, float(rms_eps), float(hc_eps), float(post_mult), float(norm_eps), int(iters));
    }
    return {res_out, post, comb, y_out, pre, q_out, q_scales};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
run_2k(torch::Tensor res, torch::Tensor fn_pk64, torch::Tensor scale, torch::Tensor base,
       torch::Tensor pre_prev, torch::Tensor xa, torch::Tensor xb,
       torch::Tensor post_in, torch::Tensor comb_in, torch::Tensor norm_w,
       double rms_eps, double hc_eps, double post_mult, double norm_eps, int64_t iters, bool has_add)
{
    int M = res.size(0);
    auto opts_f = scale.options();
    auto opts_b = res.options();
    auto res_out = torch::empty_like(res);
    auto layer = torch::empty({M, 5120}, opts_b);
    auto mix = torch::empty({64, M, 24}, opts_f);
    auto sq = torch::empty({64, M}, opts_f);
    auto y_out = torch::empty({M, 5120}, opts_b);
    auto q_out = torch::empty({M, 5120}, opts_b.dtype(torch::kInt8));
    auto q_scales = torch::empty({M, 1}, opts_f);
    auto pre = torch::empty({M, 4}, opts_f);
    auto post = torch::empty({M, 4, 1}, opts_f);
    auto comb = torch::empty({M, 4, 4}, opts_f);
    auto s = at::cuda::getCurrentCUDAStream().stream();
    if (has_add) {
        mhc_2k_stage1_kernel<true, true, true><<<64, 320, 0, s>>>(
            xa.data_ptr<BF16>(), xb.data_ptr<BF16>(), res.data_ptr<BF16>(),
            post_in.data_ptr<float>(), comb_in.data_ptr<float>(), pre_prev.data_ptr<float>(),
            fn_pk64.data_ptr<float>(), res_out.data_ptr<BF16>(), layer.data_ptr<BF16>(),
            mix.data_ptr<float>(), sq.data_ptr<float>(), M);
    } else {
        mhc_2k_stage1_kernel<true, false, true><<<64, 320, 0, s>>>(
            xa.data_ptr<BF16>(), nullptr, res.data_ptr<BF16>(),
            post_in.data_ptr<float>(), comb_in.data_ptr<float>(), pre_prev.data_ptr<float>(),
            fn_pk64.data_ptr<float>(), res_out.data_ptr<BF16>(), layer.data_ptr<BF16>(),
            mix.data_ptr<float>(), sq.data_ptr<float>(), M);
    }
    mhc_2k_stage2_kernel<640, 64, true, true><<<dim3(M, 2), 640, 0, s>>>(
        mix.data_ptr<float>(), sq.data_ptr<float>(), scale.data_ptr<float>(), base.data_ptr<float>(),
        layer.data_ptr<BF16>(), norm_w.data_ptr<BF16>(),
        pre.data_ptr<float>(), post.data_ptr<float>(), comb.data_ptr<float>(),
        y_out.data_ptr<BF16>(), q_out.data_ptr<int8_t>(), q_scales.data_ptr<float>(),
        M, float(rms_eps), float(hc_eps), float(post_mult), float(norm_eps), int(iters));
    return {res_out, post, comb, y_out, pre, q_out, q_scales};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run_1k", &run_1k);
    m.def("run_2k", &run_2k);
}
'''

mod = load_inline("proto_mhc_v2_ext", cpp_sources="", cuda_sources=SRC, extra_cuda_cflags=["-O3"], verbose=False)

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
fns_1k = [f.view(24, 4, 640, 2, 4).permute(0, 1, 3, 2, 4).contiguous() for f in fns]
fns_2k = [f.view(24, 4, 64, 80).permute(2, 0, 1, 3).contiguous() for f in fns]
scales = [torch.randn((3,), dtype=torch.float32, device=dev) * 0.1 for _ in range(8)]
bases = [torch.randn((24,), dtype=torch.float32, device=dev) * 0.1 for _ in range(8)]
nws = [torch.randn((5120,), dtype=torch.bfloat16, device=dev) for _ in range(8)]

# Verify L1 parity first on M=24!
m = 24
res = torch.randn((m, 4, 5120), dtype=torch.bfloat16, device=dev)
xa = torch.randn((m, 5120), dtype=torch.bfloat16, device=dev)
xb = torch.randn((m, 5120), dtype=torch.bfloat16, device=dev)
post_in = torch.rand((m, 4, 1), dtype=torch.float32, device=dev)
comb_in = torch.rand((m, 4, 4), dtype=torch.float32, device=dev) * 0.25
prev = torch.rand((m, 4), dtype=torch.float32, device=dev) * 0.25
ref = mb.boundary_with_norm(res, fns[0], scales[0], bases[0], prev, xa, post_in, comb_in, x_add=xb, norm_weight=nws[0], norm_eps=1e-6, emit_int8=True)
out1 = mod.run_1k(res, fns_1k[0], scales[0], bases[0], prev, xa, xb, post_in, comb_in, nws[0], 1e-20, 1e-6, 2.0, 1e-6, 20, True)
out2 = mod.run_2k(res, fns_2k[0], scales[0], bases[0], prev, xa, xb, post_in, comb_in, nws[0], 1e-20, 1e-6, 2.0, 1e-6, 20, True)

for tag, out in [("1K", out1), ("2K", out2)]:
    r_ok = torch.equal(out[0].view(torch.uint8), ref[0].view(torch.uint8))
    y_ok = torch.equal(out[3].view(torch.uint8), ref[3].view(torch.uint8))
    q_ok = torch.equal(out[5], ref[5])
    qs_ok = torch.equal(out[6].view(torch.uint8), ref[6].view(torch.uint8))
    ep = (out[1] - ref[1]).abs().max().item()
    ec = (out[2] - ref[2]).abs().max().item()
    er = (out[4] - ref[4]).abs().max().item()
    print(f"{tag} parity M=24: res={r_ok} y={y_ok} q={q_ok} qs={qs_ok} | max_err=({ep:.2e}, {ec:.2e}, {er:.2e})")

for f in fns: mb._pack_fn(f, 32)
for m in [6, 12, 24, 30, 48, 64]:
    ress = [torch.randn((m, 4, 5120), dtype=torch.bfloat16, device=dev) for _ in range(8)]
    xas = [torch.randn((m, 5120), dtype=torch.bfloat16, device=dev) for _ in range(8)]
    xbs = [torch.randn((m, 5120), dtype=torch.bfloat16, device=dev) for _ in range(8)]
    posts = [torch.rand((m, 4, 1), dtype=torch.float32, device=dev) for _ in range(8)]
    combs = [torch.rand((m, 4, 4), dtype=torch.float32, device=dev) * 0.25 for _ in range(8)]
    prevs = [torch.rand((m, 4), dtype=torch.float32, device=dev) * 0.25 for _ in range(8)]
    i0 = [0]; i1 = [0]; i2 = [0]
    tb = bench_graph(lambda: mb.boundary_with_norm(ress[i0[0]&7], fns[i0[0]&7], scales[i0[0]&7], bases[i0[0]&7], prevs[i0[0]&7], xas[i0[0]&7], posts[i0[0]&7], combs[i0[0]&7], x_add=xbs[i0[0]&7], norm_weight=nws[i0[0]&7], norm_eps=1e-6, emit_int8=True) or i0.__setitem__(0, i0[0]+1))
    t1 = bench_graph(lambda: mod.run_1k(ress[i1[0]&7], fns_1k[i1[0]&7], scales[i1[0]&7], bases[i1[0]&7], prevs[i1[0]&7], xas[i1[0]&7], xbs[i1[0]&7], posts[i1[0]&7], combs[i1[0]&7], nws[i1[0]&7], 1e-20, 1e-6, 2.0, 1e-6, 20, True) or i1.__setitem__(0, i1[0]+1))
    t2 = bench_graph(lambda: mod.run_2k(ress[i2[0]&7], fns_2k[i2[0]&7], scales[i2[0]&7], bases[i2[0]&7], prevs[i2[0]&7], xas[i2[0]&7], xbs[i2[0]&7], posts[i2[0]&7], combs[i2[0]&7], nws[i2[0]&7], 1e-20, 1e-6, 2.0, 1e-6, 20, True) or i2.__setitem__(0, i2[0]+1))
    print(f"M={m:3d}: Base={tb:5.2f}us ({tb*79/1000:.3f}ms) | 1K={t1:5.2f}us ({t1*79/1000:.3f}ms) | 2K={t2:5.2f}us ({t2*79/1000:.3f}ms)")
