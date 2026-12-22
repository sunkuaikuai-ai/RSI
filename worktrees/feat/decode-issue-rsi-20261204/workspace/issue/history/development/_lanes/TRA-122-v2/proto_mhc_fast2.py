#!/usr/bin/env python3
"""Benchmark & verify low-VGPR HCU MMAC Stage1 + fast Stage2 (dual vs merged) on gfx938."""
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

// =========================================================================
// Low-VGPR Stage 1: grid = (160, cdiv(M, M_CAP), 1), block = 256 (4 waves)
// Each CTA handles 32 cols x 4 streams (128 K-elements) for up to M_CAP rows.
// Phase A: 16 threads per row (2 cols = 1 uint32 BF16x2 per thread -> 16 rows/step).
//   Streams computed in register-lean loop; exact fmaf(c,r) + __fadd_rn(__fmul_rn(post, x))!
// Phase B: 4 waves x MMAC 16x16x8_f32 (loads fn only after Phase A, <= 44 VGPRs!)
// =========================================================================
template<bool HAS_POST, bool HAS_ADD, bool HAS_COMBINE, int M_TILES>
__global__ __launch_bounds__(256, 4) void mhc_stage1_mmac(
    const BF16*  __restrict__ x_in,       // [M, 5120]
    const BF16*  __restrict__ xb_in,      // [M, 5120]
    const BF16*  __restrict__ res_in,     // [M, 4, 5120]
    const float* __restrict__ post_in,    // [M, 4]
    const float* __restrict__ comb_in,    // [M, 16]
    const float* __restrict__ pre_prev,   // [M, 4]
    const float* __restrict__ fn_pk160,   // [160, 4, 4, 2, 64, 2]
    BF16*        __restrict__ res_out,    // [M, 4, 5120]
    BF16*        __restrict__ layer_out,  // [M, 5120]
    float*       __restrict__ part_out,   // [M, 25, 160]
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

    // Phase A: 16 threads per row (c2 = tid & 15 -> 2 cols per thread; 16 rows in parallel!)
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
                float xb0 = bf16_bits_to_f32(uint16_t(xb_pk));
                float xb1 = bf16_bits_to_f32(uint16_t(xb_pk >> 16));
                xa0 = bf16_bits_to_f32(f32_to_bf16_bits(__fadd_rn(xa0, xb0)));
                xa1 = bf16_bits_to_f32(f32_to_bf16_bits(__fadd_rn(xa1, xb1)));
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

                // Match _mhc_post_5120 exact K-order +0 accumulator FMA then IEEE mul/add for post*x!
                float m0 = fmaf(r0_0, c0, 0.0f);
                m0 = fmaf(r1_0, c1, m0);
                m0 = fmaf(r2_0, c2v, m0);
                m0 = fmaf(r3_0, c3, m0);
                float v0 = __fadd_rn(m0, __fmul_rn(pk, xa0));

                float m1 = fmaf(r0_1, c0, 0.0f);
                m1 = fmaf(r1_1, c1, m1);
                m1 = fmaf(r2_1, c2v, m1);
                m1 = fmaf(r3_1, c3, m1);
                float v1 = __fadd_rn(m1, __fmul_rn(pk, xa1));

                uint16_t b0 = f32_to_bf16_bits(v0);
                uint16_t b1 = f32_to_bf16_bits(v1);
                uint32_t out_pk = uint32_t(b0) | (uint32_t(b1) << 16);
                *reinterpret_cast<uint32_t*>(res_out + off20k + k * 5120) = out_pk;
                smem.a.s_xt[k * 16 + c2][m_loc] = out_pk;

                float xt0 = bf16_bits_to_f32(b0);
                float xt1 = bf16_bits_to_f32(b1);
                sq_local += xt0 * xt0 + xt1 * xt1;
                if constexpr (HAS_COMBINE) {
                    float pr = smem.a.s_pre[m_loc][k];
                    if (k == 0) {
                        yf0 = __fmul_rn(pr, xt0);
                        yf1 = __fmul_rn(pr, xt1);
                    } else {
                        yf0 = __fadd_rn(yf0, __fmul_rn(pr, xt0));
                        yf1 = __fadd_rn(yf1, __fmul_rn(pr, xt1));
                    }
                } else if (k == 0) {
                    pk0_first = out_pk;
                }
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t out_pk = *reinterpret_cast<const uint32_t*>(res_in + off20k + k * 5120);
                smem.a.s_xt[k * 16 + c2][m_loc] = out_pk;
                float xt0 = bf16_bits_to_f32(uint16_t(out_pk));
                float xt1 = bf16_bits_to_f32(uint16_t(out_pk >> 16));
                sq_local += xt0 * xt0 + xt1 * xt1;
                if constexpr (HAS_COMBINE) {
                    float pr = smem.a.s_pre[m_loc][k];
                    if (k == 0) {
                        yf0 = __fmul_rn(pr, xt0);
                        yf1 = __fmul_rn(pr, xt1);
                    } else {
                        yf0 = __fadd_rn(yf0, __fmul_rn(pr, xt0));
                        yf1 = __fadd_rn(yf1, __fmul_rn(pr, xt1));
                    }
                } else if (k == 0) {
                    pk0_first = out_pk;
                }
            }
        }

        if constexpr (HAS_COMBINE) {
            uint32_t y_pk = uint32_t(f32_to_bf16_bits(yf0)) | (uint32_t(f32_to_bf16_bits(yf1)) << 16);
            *reinterpret_cast<uint32_t*>(layer_out + off5k) = y_pk;
        } else {
            *reinterpret_cast<uint32_t*>(layer_out + off5k) = pk0_first;
        }

        sq_local += __shfl_xor(sq_local, 1, 64);
        sq_local += __shfl_xor(sq_local, 2, 64);
        sq_local += __shfl_xor(sq_local, 4, 64);
        sq_local += __shfl_xor(sq_local, 8, 64);
        if (c2 == 0) {
            part_out[(int64_t(m) * 25 + 24) * 160 + cta] = sq_local;
        }
    }
    __syncthreads();

    // Phase B: stream weights directly in k-loop to keep VGPRs ultra low!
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
        f32x2 b0 = {t0.x, t0.y};
        f32x2 b1 = {t1.x, t1.y};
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
    __syncthreads(); // ensure s_xt reads finish before union aliasing with s_red!

    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int mr = mt * 16 + lane16;
        if (mr < cur_m) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                smem.s_red[wid][mr * 24 + grp4 + i * 4] = acc0[mt][i];
            }
            smem.s_red[wid][mr * 24 + 16 + grp4] = acc1[mt][0];
            smem.s_red[wid][mr * 24 + 20 + grp4] = acc1[mt][1];
        }
    }
    __syncthreads();

    for (int idx = tid; idx < cur_m * 24; idx += 256) {
        int mr = idx / 24;
        int n = idx - mr * 24;
        float tot = smem.s_red[0][idx] + smem.s_red[1][idx] + smem.s_red[2][idx] + smem.s_red[3][idx];
        part_out[(int64_t(m_base + mr) * 25 + n) * 160 + cta] = tot;
    }
}

// =========================================================================
// Stage 2 Variants:
//  (A) Dual grid=(M, 2), block=640 (or 256 at M>=256)
//  (B) Merged grid=(M, 1), block=640 (single CTA does RMSNorm+INT8 + Sinkhorn!)
// =========================================================================
template<int Threads, bool HAS_NORM, bool EMIT_INT8>
__global__ __launch_bounds__(640) void mhc_stage2_merged(
    const float* __restrict__ part_in,    // [M, 25, 160]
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
    const int tid = threadIdx.x;

    // 1. Reduce 160 slices first? Or interleave? Let's overlap loads!
    __shared__ float s_red[25][16];
    __shared__ float s_mix[25];

    if (tid < 400) {
        const int out_i = tid >> 4;
        const int sub = tid & 15;
        const float* row_p = part_in + (int64_t(row) * 25 + out_i) * 160;
        float acc = 0.0f;
        #pragma unroll
        for (int t = 0; t < 10; ++t) acc += row_p[t * 16 + sub];
        s_red[out_i][sub] = acc;
    }

    if constexpr (HAS_NORM) {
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
        // s_red is ALREADY populated because Reduce did __syncthreads()!
        if (tid < 25) {
            float tot = 0.0f;
            #pragma unroll
            for (int s = 0; s < 16; ++s) tot += s_red[tid][s];
            s_mix[tid] = tot;
        }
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
            float maximum = Reduce(max_temp).Reduce(local_max, hipcub::Max{}, Threads);
            if (tid == 0) { absmax = maximum; q_scales[row] = maximum / 127.f; }
            __syncthreads();
            // Launch Sinkhorn on warp 0 concurrently? No, write q_out for ALL 640 threads, THEN Sinkhorn on 16 lanes (0.4us)!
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
        } else {
            __syncthreads();
        }
    } else {
        __syncthreads();
        if (tid < 25) {
            float tot = 0.0f;
            #pragma unroll
            for (int s = 0; s < 16; ++s) tot += s_red[tid][s];
            s_mix[tid] = tot;
        }
        __syncthreads();
    }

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

// Fast separate Stage 2 dual kernel too
template<int Threads, bool HAS_NORM, bool EMIT_INT8>
__global__ __launch_bounds__(640) void mhc_stage2_dual(
    const float* __restrict__ part_in,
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
                    rounded[part].value[j].x = f32_to_bf16_bits(normalized);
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

    __shared__ float s_red[25][16];
    __shared__ float s_mix[25];
    if (tid < 400) {
        const int out_i = tid >> 4;
        const int sub = tid & 15;
        const float* row_p = part_in + (int64_t(row) * 25 + out_i) * 160;
        float acc = 0.0f;
        #pragma unroll
        for (int t = 0; t < 10; ++t) acc += row_p[t * 16 + sub];
        s_red[out_i][sub] = acc;
    }
    __syncthreads();
    if (tid < 25) {
        float tot = 0.0f;
        #pragma unroll
        for (int s = 0; s < 16; ++s) tot += s_red[tid][s];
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

void run_stage1_only(
    torch::Tensor res, torch::Tensor fn_pk160, torch::Tensor pre_prev,
    torch::Tensor xa, torch::Tensor xb, torch::Tensor post_in, torch::Tensor comb_in,
    torch::Tensor res_out, torch::Tensor layer, torch::Tensor part_out, bool has_add)
{
    int M = res.size(0);
    auto s = at::cuda::getCurrentCUDAStream().stream();
    if (M <= 16) {
        if (has_add) {
            mhc_stage1_mmac<true, true, true, 1><<<dim3(160, 1), 256, 0, s>>>(
                xa.data_ptr<BF16>(), xb.data_ptr<BF16>(), res.data_ptr<BF16>(),
                post_in.data_ptr<float>(), comb_in.data_ptr<float>(), pre_prev.data_ptr<float>(),
                fn_pk160.data_ptr<float>(), res_out.data_ptr<BF16>(), layer.data_ptr<BF16>(),
                part_out.data_ptr<float>(), M);
        } else {
            mhc_stage1_mmac<true, false, true, 1><<<dim3(160, 1), 256, 0, s>>>(
                xa.data_ptr<BF16>(), nullptr, res.data_ptr<BF16>(),
                post_in.data_ptr<float>(), comb_in.data_ptr<float>(), pre_prev.data_ptr<float>(),
                fn_pk160.data_ptr<float>(), res_out.data_ptr<BF16>(), layer.data_ptr<BF16>(),
                part_out.data_ptr<float>(), M);
        }
    } else {
        int gy = (M + 31) / 32;
        if (has_add) {
            mhc_stage1_mmac<true, true, true, 2><<<dim3(160, gy), 256, 0, s>>>(
                xa.data_ptr<BF16>(), xb.data_ptr<BF16>(), res.data_ptr<BF16>(),
                post_in.data_ptr<float>(), comb_in.data_ptr<float>(), pre_prev.data_ptr<float>(),
                fn_pk160.data_ptr<float>(), res_out.data_ptr<BF16>(), layer.data_ptr<BF16>(),
                part_out.data_ptr<float>(), M);
        } else {
            mhc_stage1_mmac<true, false, true, 2><<<dim3(160, gy), 256, 0, s>>>(
                xa.data_ptr<BF16>(), nullptr, res.data_ptr<BF16>(),
                post_in.data_ptr<float>(), comb_in.data_ptr<float>(), pre_prev.data_ptr<float>(),
                fn_pk160.data_ptr<float>(), res_out.data_ptr<BF16>(), layer.data_ptr<BF16>(),
                part_out.data_ptr<float>(), M);
        }
    }
}

void run_stage2_only(
    torch::Tensor part_out, torch::Tensor scale, torch::Tensor base,
    torch::Tensor layer, torch::Tensor norm_w,
    torch::Tensor pre, torch::Tensor post, torch::Tensor comb,
    torch::Tensor y_out, torch::Tensor q_out, torch::Tensor q_scales,
    double rms_eps, double hc_eps, double post_mult, double norm_eps, int64_t iters, bool merged)
{
    int M = layer.size(0);
    auto s = at::cuda::getCurrentCUDAStream().stream();
    if (merged && M < 256) {
        mhc_stage2_merged<640, true, true><<<M, 640, 0, s>>>(
            part_out.data_ptr<float>(), scale.data_ptr<float>(), base.data_ptr<float>(),
            layer.data_ptr<BF16>(), norm_w.data_ptr<BF16>(),
            pre.data_ptr<float>(), post.data_ptr<float>(), comb.data_ptr<float>(),
            y_out.data_ptr<BF16>(), q_out.data_ptr<int8_t>(), q_scales.data_ptr<float>(),
            M, float(rms_eps), float(hc_eps), float(post_mult), float(norm_eps), int(iters));
    } else if (M < 256) {
        mhc_stage2_dual<640, true, true><<<dim3(M, 2), 640, 0, s>>>(
            part_out.data_ptr<float>(), scale.data_ptr<float>(), base.data_ptr<float>(),
            layer.data_ptr<BF16>(), norm_w.data_ptr<BF16>(),
            pre.data_ptr<float>(), post.data_ptr<float>(), comb.data_ptr<float>(),
            y_out.data_ptr<BF16>(), q_out.data_ptr<int8_t>(), q_scales.data_ptr<float>(),
            M, float(rms_eps), float(hc_eps), float(post_mult), float(norm_eps), int(iters));
    } else {
        mhc_stage2_dual<256, true, true><<<dim3(M, 2), 256, 0, s>>>(
            part_out.data_ptr<float>(), scale.data_ptr<float>(), base.data_ptr<float>(),
            layer.data_ptr<BF16>(), norm_w.data_ptr<BF16>(),
            pre.data_ptr<float>(), post.data_ptr<float>(), comb.data_ptr<float>(),
            y_out.data_ptr<BF16>(), q_out.data_ptr<int8_t>(), q_scales.data_ptr<float>(),
            M, float(rms_eps), float(hc_eps), float(post_mult), float(norm_eps), int(iters));
    }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
run_e2e(torch::Tensor res, torch::Tensor fn_pk160, torch::Tensor scale, torch::Tensor base,
        torch::Tensor pre_prev, torch::Tensor xa, torch::Tensor xb,
        torch::Tensor post_in, torch::Tensor comb_in, torch::Tensor norm_w,
        double rms_eps, double hc_eps, double post_mult, double norm_eps, int64_t iters, bool has_add, bool merged)
{
    int M = res.size(0);
    auto opts_f = scale.options();
    auto opts_b = res.options();
    auto res_out = torch::empty_like(res);
    auto layer = torch::empty({M, 5120}, opts_b);
    auto part_out = torch::empty({M, 25, 160}, opts_f);
    auto y_out = torch::empty({M, 5120}, opts_b);
    auto q_out = torch::empty({M, 5120}, opts_b.dtype(torch::kInt8));
    auto q_scales = torch::empty({M, 1}, opts_f);
    auto pre = torch::empty({M, 4}, opts_f);
    auto post = torch::empty({M, 4, 1}, opts_f);
    auto comb = torch::empty({M, 4, 4}, opts_f);
    run_stage1_only(res, fn_pk160, pre_prev, xa, xb, post_in, comb_in, res_out, layer, part_out, has_add);
    run_stage2_only(part_out, scale, base, layer, norm_w, pre, post, comb, y_out, q_out, q_scales, rms_eps, hc_eps, post_mult, norm_eps, iters, merged);
    return {res_out, post, comb, y_out, pre, q_out, q_scales};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run_stage1_only", &run_stage1_only);
    m.def("run_stage2_only", &run_stage2_only);
    m.def("run_e2e", &run_e2e);
}
'''

mod = load_inline("proto_mhc_fast_v2", cpp_sources="", cuda_sources=SRC, extra_cuda_cflags=["-O3"], verbose=False)

def pack_fn_160(fn):
    fn_pad = torch.zeros((32, 20480), dtype=torch.float32, device=fn.device)
    fn_pad[:24] = fn
    return fn_pad.view(2, 16, 4, 160, 4, 4, 2).permute(3, 2, 4, 0, 5, 1, 6).contiguous()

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
fns_160 = [pack_fn_160(f) for f in fns]
scales = [torch.randn((3,), dtype=torch.float32, device=dev) * 0.1 for _ in range(8)]
bases = [torch.randn((24,), dtype=torch.float32, device=dev) * 0.1 for _ in range(8)]
nws = [torch.randn((5120,), dtype=torch.bfloat16, device=dev) for _ in range(8)]

for m in [1, 6, 12, 24, 30, 48, 64, 120, 252]:
    res = torch.randn((m, 4, 5120), dtype=torch.bfloat16, device=dev)
    xa = torch.randn((m, 5120), dtype=torch.bfloat16, device=dev)
    xb = torch.randn((m, 5120), dtype=torch.bfloat16, device=dev)
    post_in = torch.rand((m, 4, 1), dtype=torch.float32, device=dev)
    comb_in = torch.rand((m, 4, 4), dtype=torch.float32, device=dev) * 0.25
    prev = torch.rand((m, 4), dtype=torch.float32, device=dev) * 0.25
    ref = mb.boundary_with_norm(res, fns[0], scales[0], bases[0], prev, xa, post_in, comb_in, x_add=xb, norm_weight=nws[0], norm_eps=1e-6, emit_int8=True)
    for merged in [False, True]:
        out = mod.run_e2e(res, fns_160[0], scales[0], bases[0], prev, xa, xb, post_in, comb_in, nws[0], 1e-20, 1e-6, 2.0, 1e-6, 20, True, merged)
        r_ok = torch.equal(out[0].view(torch.uint8), ref[0].view(torch.uint8))
        y_ok = torch.equal(out[3].view(torch.uint8), ref[3].view(torch.uint8))
        q_ok = torch.equal(out[5], ref[5])
        qs_ok = torch.equal(out[6].view(torch.uint8), ref[6].view(torch.uint8))
        ep = (out[1] - ref[1]).abs().max().item()
        ec = (out[2] - ref[2]).abs().max().item()
        er = (out[4] - ref[4]).abs().max().item()
        if not (r_ok and y_ok and q_ok and qs_ok) or ep > 3.6e-7 or ec > 3.6e-7 or er > 3.6e-7:
            print(f"M={m:3d} merged={merged} FAIL: r={r_ok} y={y_ok} q={q_ok} qs={qs_ok} hc=({ep:.2e},{ec:.2e},{er:.2e})")
            break
    else:
        print(f"M={m:3d}: BIT-EXACT PARITY PASS (dual & merged), hc<=({ep:.2e},{ec:.2e},{er:.2e})")

for f in fns: mb._pack_fn(f, 32)
for m in [6, 12, 24, 30, 48, 64, 120, 252]:
    ress = [torch.randn((m, 4, 5120), dtype=torch.bfloat16, device=dev) for _ in range(8)]
    xas = [torch.randn((m, 5120), dtype=torch.bfloat16, device=dev) for _ in range(8)]
    xbs = [torch.randn((m, 5120), dtype=torch.bfloat16, device=dev) for _ in range(8)]
    posts = [torch.rand((m, 4, 1), dtype=torch.float32, device=dev) for _ in range(8)]
    combs = [torch.rand((m, 4, 4), dtype=torch.float32, device=dev) * 0.25 for _ in range(8)]
    prevs = [torch.rand((m, 4), dtype=torch.float32, device=dev) * 0.25 for _ in range(8)]
    ro = torch.empty_like(ress[0]); li = torch.empty((m, 5120), dtype=torch.bfloat16, device=dev)
    po = torch.empty((m, 25, 160), dtype=torch.float32, device=dev)
    yo = torch.empty((m, 5120), dtype=torch.bfloat16, device=dev)
    qo = torch.empty((m, 5120), dtype=torch.int8, device=dev); qs = torch.empty((m, 1), dtype=torch.float32, device=dev)
    preo = torch.empty((m, 4), dtype=torch.float32, device=dev); posto = torch.empty((m, 4, 1), dtype=torch.float32, device=dev); combo = torch.empty((m, 4, 4), dtype=torch.float32, device=dev)
    i0, i1, i2, i3, i4 = [0], [0], [0], [0], [0]
    tb = bench_graph(lambda: mb.boundary_with_norm(ress[i0[0]&7], fns[i0[0]&7], scales[i0[0]&7], bases[i0[0]&7], prevs[i0[0]&7], xas[i0[0]&7], posts[i0[0]&7], combs[i0[0]&7], x_add=xbs[i0[0]&7], norm_weight=nws[i0[0]&7], norm_eps=1e-6, emit_int8=True) or i0.__setitem__(0, i0[0]+1))
    ts1 = bench_graph(lambda: mod.run_stage1_only(ress[i1[0]&7], fns_160[i1[0]&7], prevs[i1[0]&7], xas[i1[0]&7], xbs[i1[0]&7], posts[i1[0]&7], combs[i1[0]&7], ro, li, po, True) or i1.__setitem__(0, i1[0]+1))
    ts2_m = bench_graph(lambda: mod.run_stage2_only(po, scales[i2[0]&7], bases[i2[0]&7], li, nws[i2[0]&7], preo, posto, combo, yo, qo, qs, 1e-20, 1e-6, 2.0, 1e-6, 20, True) or i2.__setitem__(0, i2[0]+1))
    td = bench_graph(lambda: mod.run_e2e(ress[i3[0]&7], fns_160[i3[0]&7], scales[i3[0]&7], bases[i3[0]&7], prevs[i3[0]&7], xas[i3[0]&7], xbs[i3[0]&7], posts[i3[0]&7], combs[i3[0]&7], nws[i3[0]&7], 1e-20, 1e-6, 2.0, 1e-6, 20, True, False) or i3.__setitem__(0, i3[0]+1))
    tm = bench_graph(lambda: mod.run_e2e(ress[i4[0]&7], fns_160[i4[0]&7], scales[i4[0]&7], bases[i4[0]&7], prevs[i4[0]&7], xas[i4[0]&7], xbs[i4[0]&7], posts[i4[0]&7], combs[i4[0]&7], nws[i4[0]&7], 1e-20, 1e-6, 2.0, 1e-6, 20, True, True) or i4.__setitem__(0, i4[0]+1))
    print(f"M={m:3d}: Base={tb:5.2f}us ({tb*79/1000:.3f}ms) | S1={ts1:5.2f} S2m={ts2_m:5.2f} | E2E_dual={td:5.2f}us ({td*79/1000:.3f}ms) E2E_merged={tm:5.2f}us ({tm*79/1000:.3f}ms)")
