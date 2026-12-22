#!/usr/bin/env python3
"""Ablate mHC Stage1 (Split vs Fused S=80 vs S=160 BM16 vs BM32) + Stage2, verifying 0-byte parity."""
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

// -------------------------------------------------------------------------
// Variant 1: Fused Stage 1 S=80 (64 cols/CTA, 256 threads = 4 waves, BM=32)
// Phase A: 8 threads/row (BF16x8 = 16 bytes coalesced!) -> 32 rows in 1 shot!
// Phase B: 4 waves x 8 MMAC 16x16x8_f32 (streamed b0/b1, low VGPRs)
// -------------------------------------------------------------------------
template<bool HAS_POST, bool HAS_ADD, bool HAS_COMBINE, int M_TILES, int DO_AB>
__global__ __launch_bounds__(256, 4) void mhc_s1_80(
    const BF16*  __restrict__ x_in,
    const BF16*  __restrict__ xb_in,
    const BF16*  __restrict__ res_in,
    const float* __restrict__ post_in,
    const float* __restrict__ comb_in,
    const float* __restrict__ pre_prev,
    const float* __restrict__ fn_pk80,  // [80, 4_waves, 8_ks, 2_ntiles, 64, 2]
    BF16*        __restrict__ res_out,
    BF16*        __restrict__ layer_out,
    float*       __restrict__ part_out, // [M, 25, 80]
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
            uint32_t s_xt[128][M_CAP + 2]; // 128 pairs = 4 streams * 32 pairs -> 16.4 KB for M_CAP=32!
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

    if constexpr (DO_AB & 1) {
        // 8 threads per row (c8 = (tid & 7) * 8 -> 64 cols); 256/8 = 32 rows at once!
        const int m_loc = tid >> 3;
        if (m_loc < cur_m) {
            const int m = m_base + m_loc;
            const int c8 = tid & 7;
            const int h = h0 + c8 * 8;
            const int64_t off5k = int64_t(m) * 5120 + h;
            const int64_t off20k = int64_t(m) * 20480 + h;

            float sq_local = 0.0f;
            float yf[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
            BF16x8 r0_first;

            if constexpr (HAS_POST) {
                BF16x8 xa_v = *reinterpret_cast<const BF16x8*>(x_in + off5k);
                float xa_f[8];
                if constexpr (HAS_ADD) {
                    BF16x8 xb_v = *reinterpret_cast<const BF16x8*>(xb_in + off5k);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) xa_f[j] = add_bf16_exact(float(xa_v.value[j]), float(xb_v.value[j]));
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) xa_f[j] = float(xa_v.value[j]);
                }
                BF16x8 rv0 = *reinterpret_cast<const BF16x8*>(res_in + off20k);
                BF16x8 rv1 = *reinterpret_cast<const BF16x8*>(res_in + off20k + 5120);
                BF16x8 rv2 = *reinterpret_cast<const BF16x8*>(res_in + off20k + 10240);
                BF16x8 rv3 = *reinterpret_cast<const BF16x8*>(res_in + off20k + 15360);

                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float c0 = smem.a.s_comb[m_loc][0 * 4 + k];
                    float c1 = smem.a.s_comb[m_loc][1 * 4 + k];
                    float c2 = smem.a.s_comb[m_loc][2 * 4 + k];
                    float c3 = smem.a.s_comb[m_loc][3 * 4 + k];
                    float pk = smem.a.s_post[m_loc][k];
                    float pr = smem.a.s_pre[m_loc][k];
                    BF16x8 out_k;
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        int j0 = p * 2, j1 = p * 2 + 1;
                        float v0 = post_elem_exact(float(rv0.value[j0]), float(rv1.value[j0]), float(rv2.value[j0]), float(rv3.value[j0]), c0, c1, c2, c3, pk, xa_f[j0]);
                        float v1 = post_elem_exact(float(rv0.value[j1]), float(rv1.value[j1]), float(rv2.value[j1]), float(rv3.value[j1]), c0, c1, c2, c3, pk, xa_f[j1]);
                        uint16_t b0 = f32_to_bf16_bits(v0), b1 = f32_to_bf16_bits(v1);
                        out_k.value[j0].x = b0; out_k.value[j1].x = b1;
                        smem.a.s_xt[k * 32 + c8 * 4 + p][m_loc] = uint32_t(b0) | (uint32_t(b1) << 16);
                        float xt0 = bf16_bits_to_f32(b0), xt1 = bf16_bits_to_f32(b1);
                        sq_local += xt0 * xt0 + xt1 * xt1;
                        if constexpr (HAS_COMBINE) {
                            if (k == 0) {
                                #pragma clang fp contract(off)
                                { yf[j0] = pr * xt0; yf[j1] = pr * xt1; }
                            } else {
                                fma_nofuse(yf[j0], pr, xt0);
                                fma_nofuse(yf[j1], pr, xt1);
                            }
                        }
                    }
                    *reinterpret_cast<BF16x8*>(res_out + off20k + k * 5120) = out_k;
                    if constexpr (!HAS_COMBINE) if (k == 0) r0_first = out_k;
                }
            }
            if constexpr (HAS_COMBINE) {
                BF16x8 yv;
                #pragma unroll
                for (int j = 0; j < 8; ++j) yv.value[j].x = f32_to_bf16_bits(yf[j]);
                *reinterpret_cast<BF16x8*>(layer_out + off5k) = yv;
            } else {
                *reinterpret_cast<BF16x8*>(layer_out + off5k) = r0_first;
            }
            sq_local += __shfl_xor(sq_local, 1, 64);
            sq_local += __shfl_xor(sq_local, 2, 64);
            sq_local += __shfl_xor(sq_local, 4, 64);
            if (c8 == 0) part_out[(int64_t(m) * 25 + 24) * 80 + cta] = sq_local;
        }
        __syncthreads();
    }

    if constexpr (DO_AB & 2) {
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
            f32x2 b0 = {t0.x, t0.y};
            f32x2 b1 = {t1.x, t1.y};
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
            part_out[(int64_t(m_base + mr) * 25 + n) * 80 + cta] =
                smem.s_red[0][idx] + smem.s_red[1][idx] + smem.s_red[2][idx] + smem.s_red[3][idx];
        }
    }
}

// -------------------------------------------------------------------------
// Variant 2: Fast S=160 fixed #pragma fp contract(off) with M_CAP=16 (BM=16 -> 36 VGPR)
// and S=80 Stage2!
// -------------------------------------------------------------------------
template<int Threads, int SLICES, bool HAS_NORM, bool EMIT_INT8>
__global__ __launch_bounds__(640) void mhc_stage2_s(
    const float* __restrict__ part_in,    // [M, 25, SLICES]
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

    // SLICES = 80: 25 outputs x 16 threads = 400 threads, 5 floats/thread
    __shared__ float s_red[25][16];
    __shared__ float s_mix[25];
    constexpr int TSTEPS = SLICES / 16;
    if (tid < 400) {
        const int out_i = tid >> 4;
        const int sub = tid & 15;
        const float* row_p = part_in + (int64_t(row) * 25 + out_i) * SLICES;
        float acc = 0.0f;
        #pragma unroll
        for (int t = 0; t < TSTEPS; ++t) acc += row_p[t * 16 + sub];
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

void ablate_s1(torch::Tensor res, torch::Tensor fn_pk80, torch::Tensor pre_prev,
               torch::Tensor xa, torch::Tensor xb, torch::Tensor post_in, torch::Tensor comb_in,
               torch::Tensor res_out, torch::Tensor layer, torch::Tensor part_out,
               int64_t m_cap, int64_t do_ab)
{
    int M = res.size(0);
    auto s = at::cuda::getCurrentCUDAStream().stream();
    int gy = (M + int(m_cap) - 1) / int(m_cap);
    auto launch = [&](auto mt_tag, auto ab_tag) {
        constexpr int MT = decltype(mt_tag)::value;
        constexpr int AB = decltype(ab_tag)::value;
        mhc_s1_80<true, true, true, MT, AB><<<dim3(80, gy), 256, 0, s>>>(
            xa.data_ptr<BF16>(), xb.data_ptr<BF16>(), res.data_ptr<BF16>(),
            post_in.data_ptr<float>(), comb_in.data_ptr<float>(), pre_prev.data_ptr<float>(),
            fn_pk80.data_ptr<float>(), res_out.data_ptr<BF16>(), layer.data_ptr<BF16>(),
            part_out.data_ptr<float>(), M);
    };
    if (m_cap == 16) {
        if (do_ab == 1) launch(std::integral_constant<int,1>{}, std::integral_constant<int,1>{});
        else if (do_ab == 2) launch(std::integral_constant<int,1>{}, std::integral_constant<int,2>{});
        else launch(std::integral_constant<int,1>{}, std::integral_constant<int,3>{});
    } else {
        if (do_ab == 1) launch(std::integral_constant<int,2>{}, std::integral_constant<int,1>{});
        else if (do_ab == 2) launch(std::integral_constant<int,2>{}, std::integral_constant<int,2>{});
        else launch(std::integral_constant<int,2>{}, std::integral_constant<int,3>{});
    }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
run_80(torch::Tensor res, torch::Tensor fn_pk80, torch::Tensor scale, torch::Tensor base,
       torch::Tensor pre_prev, torch::Tensor xa, torch::Tensor xb,
       torch::Tensor post_in, torch::Tensor comb_in, torch::Tensor norm_w,
       double rms_eps, double hc_eps, double post_mult, double norm_eps, int64_t iters, int64_t m_cap)
{
    int M = res.size(0);
    auto opts_f = scale.options(), opts_b = res.options();
    auto res_out = torch::empty_like(res);
    auto layer = torch::empty({M, 5120}, opts_b);
    auto part_out = torch::empty({M, 25, 80}, opts_f);
    auto y_out = torch::empty({M, 5120}, opts_b);
    auto q_out = torch::empty({M, 5120}, opts_b.dtype(torch::kInt8));
    auto q_scales = torch::empty({M, 1}, opts_f);
    auto pre = torch::empty({M, 4}, opts_f);
    auto post = torch::empty({M, 4, 1}, opts_f);
    auto comb = torch::empty({M, 4, 4}, opts_f);
    ablate_s1(res, fn_pk80, pre_prev, xa, xb, post_in, comb_in, res_out, layer, part_out, m_cap, 3);
    auto s = at::cuda::getCurrentCUDAStream().stream();
    if (M < 256) {
        mhc_stage2_s<640, 80, true, true><<<dim3(M, 2), 640, 0, s>>>(
            part_out.data_ptr<float>(), scale.data_ptr<float>(), base.data_ptr<float>(),
            layer.data_ptr<BF16>(), norm_w.data_ptr<BF16>(),
            pre.data_ptr<float>(), post.data_ptr<float>(), comb.data_ptr<float>(),
            y_out.data_ptr<BF16>(), q_out.data_ptr<int8_t>(), q_scales.data_ptr<float>(),
            M, float(rms_eps), float(hc_eps), float(post_mult), float(norm_eps), int(iters));
    } else {
        mhc_stage2_s<256, 80, true, true><<<dim3(M, 2), 256, 0, s>>>(
            part_out.data_ptr<float>(), scale.data_ptr<float>(), base.data_ptr<float>(),
            layer.data_ptr<BF16>(), norm_w.data_ptr<BF16>(),
            pre.data_ptr<float>(), post.data_ptr<float>(), comb.data_ptr<float>(),
            y_out.data_ptr<BF16>(), q_out.data_ptr<int8_t>(), q_scales.data_ptr<float>(),
            M, float(rms_eps), float(hc_eps), float(post_mult), float(norm_eps), int(iters));
    }
    return {res_out, post, comb, y_out, pre, q_out, q_scales};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("ablate_s1", &ablate_s1);
    m.def("run_80", &run_80);
}
'''

mod = load_inline("proto_mhc_ablate_v1", cpp_sources="", cuda_sources=SRC, extra_cuda_cflags=["-O3"], verbose=False)

def pack_fn_80(fn):
    fn_pad = torch.zeros((32, 20480), dtype=torch.float32, device=fn.device)
    fn_pad[:24] = fn
    # 5120 = 80 * 64 = 80 * (8_ks * 4_grp4 * 2_kpair)
    return fn_pad.view(2, 16, 4, 80, 8, 4, 2).permute(3, 2, 4, 0, 5, 1, 6).contiguous()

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
fns_80 = [pack_fn_80(f) for f in fns]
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
    out = mod.run_80(res, fns_80[0], scales[0], bases[0], prev, xa, xb, post_in, comb_in, nws[0], 1e-20, 1e-6, 2.0, 1e-6, 20, 32 if m > 16 else 16)
    r_ok = torch.equal(out[0].view(torch.uint8), ref[0].view(torch.uint8))
    y_ok = torch.equal(out[3].view(torch.uint8), ref[3].view(torch.uint8))
    q_ok = torch.equal(out[5], ref[5])
    qs_ok = torch.equal(out[6].view(torch.uint8), ref[6].view(torch.uint8))
    ep = (out[1] - ref[1]).abs().max().item()
    ec = (out[2] - ref[2]).abs().max().item()
    er = (out[4] - ref[4]).abs().max().item()
    print(f"M={m:3d} S80 parity: res={r_ok} y={y_ok} q={q_ok} qs={qs_ok} | hc=({ep:.2e},{ec:.2e},{er:.2e})")

for f in fns: mb._pack_fn(f, 32)
for m in [6, 12, 24, 30, 48, 64, 120, 252]:
    ress = [torch.randn((m, 4, 5120), dtype=torch.bfloat16, device=dev) for _ in range(8)]
    xas = [torch.randn((m, 5120), dtype=torch.bfloat16, device=dev) for _ in range(8)]
    xbs = [torch.randn((m, 5120), dtype=torch.bfloat16, device=dev) for _ in range(8)]
    posts = [torch.rand((m, 4, 1), dtype=torch.float32, device=dev) for _ in range(8)]
    combs = [torch.rand((m, 4, 4), dtype=torch.float32, device=dev) * 0.25 for _ in range(8)]
    prevs = [torch.rand((m, 4), dtype=torch.float32, device=dev) * 0.25 for _ in range(8)]
    ro = torch.empty_like(ress[0]); li = torch.empty((m, 5120), dtype=torch.bfloat16, device=dev)
    po = torch.empty((m, 25, 80), dtype=torch.float32, device=dev)
    i0, i1, i2, i3, i4, i5 = [0], [0], [0], [0], [0], [0]
    tb = bench_graph(lambda: mb.boundary_with_norm(ress[i0[0]&7], fns[i0[0]&7], scales[i0[0]&7], bases[i0[0]&7], prevs[i0[0]&7], xas[i0[0]&7], posts[i0[0]&7], combs[i0[0]&7], x_add=xbs[i0[0]&7], norm_weight=nws[i0[0]&7], norm_eps=1e-6, emit_int8=True) or i0.__setitem__(0, i0[0]+1))
    ta = bench_graph(lambda: mod.ablate_s1(ress[i1[0]&7], fns_80[i1[0]&7], prevs[i1[0]&7], xas[i1[0]&7], xbs[i1[0]&7], posts[i1[0]&7], combs[i1[0]&7], ro, li, po, 32, 1) or i1.__setitem__(0, i1[0]+1))
    tbm = bench_graph(lambda: mod.ablate_s1(ress[i2[0]&7], fns_80[i2[0]&7], prevs[i2[0]&7], xas[i2[0]&7], xbs[i2[0]&7], posts[i2[0]&7], combs[i2[0]&7], ro, li, po, 32, 2) or i2.__setitem__(0, i2[0]+1))
    t16 = bench_graph(lambda: mod.run_80(ress[i3[0]&7], fns_80[i3[0]&7], scales[i3[0]&7], bases[i3[0]&7], prevs[i3[0]&7], xas[i3[0]&7], xbs[i3[0]&7], posts[i3[0]&7], combs[i3[0]&7], nws[i3[0]&7], 1e-20, 1e-6, 2.0, 1e-6, 20, 16) or i3.__setitem__(0, i3[0]+1))
    t32 = bench_graph(lambda: mod.run_80(ress[i4[0]&7], fns_80[i4[0]&7], scales[i4[0]&7], bases[i4[0]&7], prevs[i4[0]&7], xas[i4[0]&7], xbs[i4[0]&7], posts[i4[0]&7], combs[i4[0]&7], nws[i4[0]&7], 1e-20, 1e-6, 2.0, 1e-6, 20, 32) or i4.__setitem__(0, i4[0]+1))
    print(f"M={m:3d}: Base={tb:5.2f}us | PhA={ta:5.2f} PhB={tbm:5.2f} | S80_BM16={t16:5.2f}us ({t16*79/1000:.3f}ms) | S80_BM32={t32:5.2f}us ({t32*79/1000:.3f}ms)")
