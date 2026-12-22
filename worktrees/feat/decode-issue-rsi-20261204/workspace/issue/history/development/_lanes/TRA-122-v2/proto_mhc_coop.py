#!/usr/bin/env python3
"""1-Kernel Cooperative grid=(64,1), block=(640,1) mHC Kernel on nmz30 HCU[4] targeting <= 1.0 ms / 79 seams."""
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

template<bool HAS_POST, bool HAS_ADD, bool HAS_COMBINE, bool HAS_NORM, bool EMIT_INT8>
__global__ __launch_bounds__(640, 1) void mhc_coop64_kernel(
    const BF16*  __restrict__ x_in,
    const BF16*  __restrict__ xb_in,
    const BF16*  __restrict__ res_in,
    const float* __restrict__ post_in,
    const float* __restrict__ comb_in,
    const float* __restrict__ pre_prev,
    const float* __restrict__ fn_pk64,    // [64, 8_waves, 5_ksteps, 2_ntiles, 64_lanes, 2_kpair]
    const float* __restrict__ scale_ptr,
    const float* __restrict__ base_ptr,
    const BF16*  __restrict__ norm_w,
    BF16*        __restrict__ res_out,
    BF16*        __restrict__ layer_tmp,  // [M, 5120]
    float*       __restrict__ part_tmp,   // [64, M, 32]
    BF16*        __restrict__ y_out,
    int8_t*      __restrict__ q_out,
    float*       __restrict__ q_scales,
    float*       __restrict__ pre_out,
    float*       __restrict__ post_out,
    float*       __restrict__ comb_out,
    int32_t*     __restrict__ bar,        // [2], initialized to 0, self-resetting!
    int M, float rms_eps, float hc_eps, float post_mult, float norm_eps, int iters)
{
    const int cta = blockIdx.x; // 0..63
    const int tid = threadIdx.x; // 0..639
    const int wid = tid >> 6;    // 0..9
    const int lid = tid & 63;
    const int h0 = cta * 80;

    constexpr int M_CAP = 32;
    using Reduce = hipcub::BlockReduce<float, 1024>;
    __shared__ union {
        struct {
            uint32_t s_xt[160][M_CAP + 2]; // 160 = 4 streams * 40 pairs -> 21.76 KB
            float s_sq[M_CAP][20];         // 2.56 KB
            float s_post[M_CAP][4];
            float s_comb[M_CAP][16];
            float s_pre[M_CAP][4];
        } p1a;
        float s_red[8][M_CAP * 24];        // 24.57 KB
        struct {
            union {
                typename Reduce::TempStorage sum_temp;
                typename Reduce::TempStorage max_temp;
            } rtmp;
            float inverse_rms;
            float absmax;
        } s2_t0;
        struct {
            float s_part[20][25];
            float s_mix[25];
        } s2_t1;
    } smem;

    // ---------------------------------------------------------------------
    // Phase 1: Stage 1 across 64 CTAs (80 cols/CTA x 4 streams = 320 K)
    // ---------------------------------------------------------------------
    for (int m_base = 0; m_base < M; m_base += M_CAP) {
        const int cur_m = min(M_CAP, M - m_base);
        if (tid < cur_m * 4) {
            int mr = tid >> 2, c = tid & 3;
            if constexpr (HAS_POST) smem.p1a.s_post[mr][c] = post_in[(m_base + mr) * 4 + c];
            if constexpr (HAS_COMBINE) smem.p1a.s_pre[mr][c] = pre_prev[(m_base + mr) * 4 + c];
        }
        if constexpr (HAS_POST) {
            for (int idx = tid; idx < cur_m * 16; idx += 640) {
                int mr = idx >> 4, c = idx & 15;
                smem.p1a.s_comb[mr][c] = comb_in[(m_base + mr) * 16 + c];
            }
        }
        __syncthreads();

        // Phase 1A: 20 threads per row (BF16x4 = 8B -> 80 cols), 640/20 = 32 rows at once!
        const int m_loc = tid / 20;
        const int c4 = tid - m_loc * 20;
        if (m_loc < cur_m) {
            const int m = m_base + m_loc;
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
                    float c0 = smem.p1a.s_comb[m_loc][k], c1 = smem.p1a.s_comb[m_loc][4 + k];
                    float c2 = smem.p1a.s_comb[m_loc][8 + k], c3 = smem.p1a.s_comb[m_loc][12 + k];
                    float pk = smem.p1a.s_post[m_loc][k];
                    uint16_t b0 = f32_to_bf16_bits(post_elem_exact(float(rv0.value[0]), float(rv1.value[0]), float(rv2.value[0]), float(rv3.value[0]), c0, c1, c2, c3, pk, xa0));
                    uint16_t b1 = f32_to_bf16_bits(post_elem_exact(float(rv0.value[1]), float(rv1.value[1]), float(rv2.value[1]), float(rv3.value[1]), c0, c1, c2, c3, pk, xa1));
                    uint16_t b2 = f32_to_bf16_bits(post_elem_exact(float(rv0.value[2]), float(rv1.value[2]), float(rv2.value[2]), float(rv3.value[2]), c0, c1, c2, c3, pk, xa2));
                    uint16_t b3 = f32_to_bf16_bits(post_elem_exact(float(rv0.value[3]), float(rv1.value[3]), float(rv2.value[3]), float(rv3.value[3]), c0, c1, c2, c3, pk, xa3));
                    BF16x4 out_k;
                    out_k.value[0].x = b0; out_k.value[1].x = b1; out_k.value[2].x = b2; out_k.value[3].x = b3;
                    *reinterpret_cast<BF16x4*>(res_out + off20k + k * 5120) = out_k;
                    smem.p1a.s_xt[k * 40 + c4 * 2 + 0][m_loc] = uint32_t(b0) | (uint32_t(b1) << 16);
                    smem.p1a.s_xt[k * 40 + c4 * 2 + 1][m_loc] = uint32_t(b2) | (uint32_t(b3) << 16);
                    float xt0 = bf16_bits_to_f32(b0), xt1 = bf16_bits_to_f32(b1), xt2 = bf16_bits_to_f32(b2), xt3 = bf16_bits_to_f32(b3);
                    sq_local += xt0 * xt0 + xt1 * xt1 + xt2 * xt2 + xt3 * xt3;
                    if constexpr (HAS_COMBINE) {
                        float pr = smem.p1a.s_pre[m_loc][k];
                        if (k == 0) {
                            #pragma clang fp contract(off)
                            { yf0 = pr * xt0; yf1 = pr * xt1; yf2 = pr * xt2; yf3 = pr * xt3; }
                        } else {
                            fma_nofuse(yf0, pr, xt0); fma_nofuse(yf1, pr, xt1); fma_nofuse(yf2, pr, xt2); fma_nofuse(yf3, pr, xt3);
                        }
                    } else if (k == 0) r0_first = out_k;
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    BF16x4 rk = *reinterpret_cast<const BF16x4*>(res_in + off20k + k * 5120);
                    smem.p1a.s_xt[k * 40 + c4 * 2 + 0][m_loc] = uint32_t(rk.value[0].x) | (uint32_t(rk.value[1].x) << 16);
                    smem.p1a.s_xt[k * 40 + c4 * 2 + 1][m_loc] = uint32_t(rk.value[2].x) | (uint32_t(rk.value[3].x) << 16);
                    float xt0 = float(rk.value[0]), xt1 = float(rk.value[1]), xt2 = float(rk.value[2]), xt3 = float(rk.value[3]);
                    sq_local += xt0 * xt0 + xt1 * xt1 + xt2 * xt2 + xt3 * xt3;
                    if constexpr (HAS_COMBINE) {
                        float pr = smem.p1a.s_pre[m_loc][k];
                        if (k == 0) {
                            #pragma clang fp contract(off)
                            { yf0 = pr * xt0; yf1 = pr * xt1; yf2 = pr * xt2; yf3 = pr * xt3; }
                        } else {
                            fma_nofuse(yf0, pr, xt0); fma_nofuse(yf1, pr, xt1); fma_nofuse(yf2, pr, xt2); fma_nofuse(yf3, pr, xt3);
                        }
                    } else if (k == 0) r0_first = rk;
                }
            }

            BF16* ldst = HAS_NORM ? layer_tmp : y_out;
            if constexpr (HAS_COMBINE) {
                BF16x4 yv;
                yv.value[0].x = f32_to_bf16_bits(yf0); yv.value[1].x = f32_to_bf16_bits(yf1);
                yv.value[2].x = f32_to_bf16_bits(yf2); yv.value[3].x = f32_to_bf16_bits(yf3);
                *reinterpret_cast<BF16x4*>(ldst + off5k) = yv;
            } else {
                *reinterpret_cast<BF16x4*>(ldst + off5k) = r0_first;
            }
            smem.p1a.s_sq[m_loc][c4] = sq_local;
        }
        __syncthreads();
        if (tid < cur_m) {
            float sq = 0.0f;
            #pragma unroll
            for (int c = 0; c < 20; ++c) sq += smem.p1a.s_sq[tid][c];
            part_tmp[(int64_t(cta) * M + (m_base + tid)) * 32 + 24] = sq;
        }

        // Phase 1B: 8 warps (wid 0..7) compute 4 streams x 2 halves (40 cols = 5 MMAC steps/warp!)
        if (wid < 8) {
            const int lane16 = lid & 15;
            const int grp4 = lid >> 4;
            constexpr int M_TILES = 2;
            f32x4 acc0[M_TILES], acc1[M_TILES];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                acc0[mt] = {0.f, 0.f, 0.f, 0.f};
                acc1[mt] = {0.f, 0.f, 0.f, 0.f};
            }
            const float2* wptr = reinterpret_cast<const float2*>(
                fn_pk64 + ((int64_t(cta) * 8 + wid) * 5 * 2) * (64 * 2)) + lid;
            #pragma unroll
            for (int ks = 0; ks < 5; ++ks) {
                float2 t0 = wptr[(ks * 2 + 0) * 64];
                float2 t1 = wptr[(ks * 2 + 1) * 64];
                f32x2 b0 = {t0.x, t0.y}, b1 = {t1.x, t1.y};
                const int kp_lds = wid * 20 + ks * 4 + grp4;
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    int mr = mt * 16 + lane16;
                    uint32_t pk = (mr < cur_m) ? smem.p1a.s_xt[kp_lds][mr] : 0u;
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
        } else {
            __syncthreads();
        }
        __syncthreads();
        for (int idx = tid; idx < cur_m * 24; idx += 640) {
            int mr = idx / 24, n = idx - mr * 24;
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += smem.s_red[w][idx];
            part_tmp[(int64_t(cta) * M + (m_base + mr)) * 32 + n] = tot;
        }
        if (m_base + M_CAP < M) __syncthreads();
    }

    // ---------------------------------------------------------------------
    // Phase 2: Self-Resetting Grid Barrier across all 64 CTAs
    // ---------------------------------------------------------------------
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        __hip_atomic_fetch_add(&bar[0], 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        while (__hip_atomic_load(&bar[0], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < 64) {}
        if (__hip_atomic_fetch_add(&bar[1], 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == 63) {
            __hip_atomic_store(&bar[0], 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&bar[1], 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    __syncthreads();

    // ---------------------------------------------------------------------
    // Phase 3: Parallel Stage 2 across the 64 resident CTAs (zero 2nd launch!)
    // For HAS_NORM && M <= 32: CTAs 0..M-1 run RMSNorm+INT8, CTAs M..2M-1 run Sinkhorn!
    // ---------------------------------------------------------------------
    const int total_tasks = HAS_NORM ? (2 * M) : M;
    for (int t = cta; t < total_tasks; t += 64) {
        if (HAS_NORM && t < M) {
            const int row = t;
            const int64_t offset = int64_t(row) * 5120 + tid * 8;
            BF16x8 src = *reinterpret_cast<const BF16x8*>(layer_tmp + offset);
            BF16x8 weight = *reinterpret_cast<const BF16x8*>(norm_w + tid * 8);
            float sum = 0.f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) { float v = float(src.value[j]); sum += v * v; }
            sum = Reduce(smem.s2_t0.rtmp.sum_temp).Reduce(sum, hipcub::Sum{}, 640);
            if (tid == 0) smem.s2_t0.inverse_rms = rsqrtf(sum / 5120.f + norm_eps);
            __syncthreads();
            float lmax = 0.f;
            BF16x8 rounded;
            const float irms = smem.s2_t0.inverse_rms;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float normalized = float(src.value[j]) * irms * float(weight.value[j]);
                rounded.value[j].x = f32_to_bf16_bits(normalized);
                if constexpr (EMIT_INT8) lmax = fmaxf(lmax, fabsf(float(rounded.value[j])));
            }
            *reinterpret_cast<BF16x8*>(y_out + offset) = rounded;
            if constexpr (EMIT_INT8) {
                float maxv = Reduce(smem.s2_t0.rtmp.max_temp).Reduce(lmax, hipcub::Max{}, 640);
                if (tid == 0) { smem.s2_t0.absmax = maxv; q_scales[row] = maxv / 127.f; }
                __syncthreads();
                const float inv_s = smem.s2_t0.absmax == 0.f ? 0.f : 127.f / smem.s2_t0.absmax;
                uint64_t qp = 0;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float v = std::nearbyint(float(rounded.value[j]) * inv_s);
                    v = (v < -128.f) ? -128.f : ((v > 127.f) ? 127.f : v);
                    qp |= (uint64_t(static_cast<uint8_t>(static_cast<int8_t>(v))) << (j * 8));
                }
                *reinterpret_cast<uint64_t*>(q_out + offset) = qp;
            }
        } else {
            const int row = HAS_NORM ? (t - M) : t;
            const int grp = tid >> 5;
            const int col = tid & 31;
            float acc = 0.0f;
            if (col < 25) {
                #pragma unroll
                for (int s = grp; s < 64; s += 20) acc += part_tmp[(int64_t(s) * M + row) * 32 + col];
                smem.s2_t1.s_part[grp][col] = acc;
            }
            __syncthreads();
            if (tid < 25) {
                float tot = 0.0f;
                #pragma unroll
                for (int g = 0; g < 20; ++g) tot += smem.s2_t1.s_part[g][tid];
                smem.s2_t1.s_mix[tid] = tot;
            }
            __syncthreads();
            if (tid < 16) {
                const float rsqrt_v = rsqrtf(smem.s2_t1.s_mix[24] * (1.0f / 20480.0f) + rms_eps);
                const float s0 = scale_ptr[0], s1 = scale_ptr[1], s2 = scale_ptr[2];
                if (tid < 4) {
                    float vp = smem.s2_t1.s_mix[tid] * rsqrt_v * s0 + base_ptr[tid];
                    pre_out[row * 4 + tid] = fast_rcp_nr(1.0f + expf(-vp)) + hc_eps;
                    float vo = smem.s2_t1.s_mix[4 + tid] * rsqrt_v * s1 + base_ptr[4 + tid];
                    post_out[row * 4 + tid] = post_mult * fast_rcp_nr(1.0f + expf(-vo));
                }
                const int r = tid >> 2, c = tid & 3, tlane = c * 4 + r;
                float val = smem.s2_t1.s_mix[8 + tid] * rsqrt_v * s2 + base_ptr[8 + tid];
                float rmax = dpp_max4(val);
                val = expf(val - rmax);
                val = val * fast_rcp_nr(dpp_sum4(val)) + hc_eps;
                float tv = __shfl(val, tlane, 64);
                tv = tv * fast_rcp_nr(dpp_sum4(tv) + hc_eps);
                val = __shfl(tv, tlane, 64);
                for (int it = 1; it < iters; ++it) {
                    val = val * fast_rcp_nr(dpp_sum4(val) + hc_eps);
                    float tv2 = __shfl(val, tlane, 64);
                    tv2 = tv2 * fast_rcp_nr(dpp_sum4(tv2) + hc_eps);
                    val = __shfl(tv2, tlane, 64);
                }
                comb_out[row * 16 + tid] = val;
            }
        }
        if (t + 64 < total_tasks) __syncthreads();
    }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
run_coop(torch::Tensor res, torch::Tensor fn_pk64, torch::Tensor scale, torch::Tensor base,
         torch::Tensor pre_prev, torch::Tensor xa, torch::Tensor xb,
         torch::Tensor post_in, torch::Tensor comb_in, torch::Tensor norm_w,
         torch::Tensor bar,
         double rms_eps, double hc_eps, double post_mult, double norm_eps, int64_t iters, bool has_add)
{
    int M = res.size(0);
    auto opts_f = scale.options(), opts_b = res.options();
    auto res_out = torch::empty_like(res);
    auto layer_tmp = torch::empty({M, 5120}, opts_b);
    auto part_tmp = torch::empty({64, M, 32}, opts_f);
    auto y_out = torch::empty({M, 5120}, opts_b);
    auto q_out = torch::empty({M, 5120}, opts_b.dtype(torch::kInt8));
    auto q_scales = torch::empty({M, 1}, opts_f);
    auto pre = torch::empty({M, 4}, opts_f);
    auto post = torch::empty({M, 4, 1}, opts_f);
    auto comb = torch::empty({M, 4, 4}, opts_f);
    auto s = at::cuda::getCurrentCUDAStream().stream();
    if (has_add) {
        mhc_coop64_kernel<true, true, true, true, true><<<64, 640, 0, s>>>(
            xa.data_ptr<BF16>(), xb.data_ptr<BF16>(), res.data_ptr<BF16>(),
            post_in.data_ptr<float>(), comb_in.data_ptr<float>(), pre_prev.data_ptr<float>(),
            fn_pk64.data_ptr<float>(), scale.data_ptr<float>(), base.data_ptr<float>(), norm_w.data_ptr<BF16>(),
            res_out.data_ptr<BF16>(), layer_tmp.data_ptr<BF16>(), part_tmp.data_ptr<float>(),
            y_out.data_ptr<BF16>(), q_out.data_ptr<int8_t>(), q_scales.data_ptr<float>(),
            pre.data_ptr<float>(), post.data_ptr<float>(), comb.data_ptr<float>(),
            bar.data_ptr<int32_t>(), M, float(rms_eps), float(hc_eps), float(post_mult), float(norm_eps), int(iters));
    } else {
        mhc_coop64_kernel<true, false, true, true, true><<<64, 640, 0, s>>>(
            xa.data_ptr<BF16>(), nullptr, res.data_ptr<BF16>(),
            post_in.data_ptr<float>(), comb_in.data_ptr<float>(), pre_prev.data_ptr<float>(),
            fn_pk64.data_ptr<float>(), scale.data_ptr<float>(), base.data_ptr<float>(), norm_w.data_ptr<BF16>(),
            res_out.data_ptr<BF16>(), layer_tmp.data_ptr<BF16>(), part_tmp.data_ptr<float>(),
            y_out.data_ptr<BF16>(), q_out.data_ptr<int8_t>(), q_scales.data_ptr<float>(),
            pre.data_ptr<float>(), post.data_ptr<float>(), comb.data_ptr<float>(),
            bar.data_ptr<int32_t>(), M, float(rms_eps), float(hc_eps), float(post_mult), float(norm_eps), int(iters));
    }
    return {res_out, post, comb, y_out, pre, q_out, q_scales};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("run_coop", &run_coop); }
'''

mod = load_inline("proto_mhc_coop_v1", cpp_sources="", cuda_sources=SRC, extra_cuda_cflags=["-O3"], verbose=False)

def pack_fn_64(fn):
    fn_pad = torch.zeros((32, 20480), dtype=torch.float32, device=fn.device)
    fn_pad[:24] = fn
    # [2_ntiles, 16_n, 4_streams, 64_cta, 2_halves, 5_ks, 4_grp4, 2_kp] -> [64, 4, 2, 5, 2_nt, 4_grp, 16_n, 2_kp]
    return fn_pad.view(2, 16, 4, 64, 2, 5, 4, 2).permute(3, 2, 4, 5, 0, 6, 1, 7).contiguous()

bar = torch.zeros((2,), dtype=torch.int32, device=dev)
fns = [torch.randn((24, 20480), dtype=torch.float32, device=dev) * 0.02 for _ in range(8)]
fns64 = [pack_fn_64(f) for f in fns]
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
    out = mod.run_coop(res, fns64[0], scales[0], bases[0], prev, xa, xb, post_in, comb_in, nws[0], bar, 1e-20, 1e-6, 2.0, 1e-6, 20, True)
    ok = all(torch.equal(out[a].view(torch.uint8) if a != 5 else out[5], ref[a].view(torch.uint8) if a != 5 else ref[5]) for a in [0, 3, 5, 6])
    hc = max((out[1]-ref[1]).abs().max().item(), (out[2]-ref[2]).abs().max().item(), (out[4]-ref[4]).abs().max().item())
    assert ok and hc <= 3.6e-7, f"M={m} FAIL ok={ok} hc={hc}"
    assert bar.tolist() == [0, 0], f"bar not reset: {bar.tolist()}"
print("COOP64 PARITY ALL PASS (0 diff bytes, hc<=3.6e-7, bar=[0,0])!")

def bench_graph(fn, reps=40, warmup=10, iters=50):
    for _ in range(3): fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps): fn()
    for _ in range(warmup): g.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated(dev) >= 0
    a0 = torch.cuda.memory_allocated(dev)
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(iters): g.replay()
    e.record()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated(dev) == a0
    return s.elapsed_time(e) * 1000.0 / (iters * reps)

for f in fns: mb._pack_fn(f, 32)
for m in [6, 12, 24, 30, 48, 64, 120, 252]:
    ress = [torch.randn((m, 4, 5120), dtype=torch.bfloat16, device=dev) for _ in range(8)]
    xas = [torch.randn((m, 5120), dtype=torch.bfloat16, device=dev) for _ in range(8)]
    xbs = [torch.randn((m, 5120), dtype=torch.bfloat16, device=dev) for _ in range(8)]
    posts = [torch.rand((m, 4, 1), dtype=torch.float32, device=dev) for _ in range(8)]
    combs = [torch.rand((m, 4, 4), dtype=torch.float32, device=dev) * 0.25 for _ in range(8)]
    prevs = [torch.rand((m, 4), dtype=torch.float32, device=dev) * 0.25 for _ in range(8)]
    idx = [0, 0]
    tb = bench_graph(lambda: mb.boundary_with_norm(ress[idx[0]&7], fns[idx[0]&7], scales[idx[0]&7], bases[idx[0]&7], prevs[idx[0]&7], xas[idx[0]&7], posts[idx[0]&7], combs[idx[0]&7], x_add=xbs[idx[0]&7], norm_weight=nws[idx[0]&7], norm_eps=1e-6, emit_int8=True) or idx.__setitem__(0, idx[0]+1))
    tc = bench_graph(lambda: mod.run_coop(ress[idx[1]&7], fns64[idx[1]&7], scales[idx[1]&7], bases[idx[1]&7], prevs[idx[1]&7], xas[idx[1]&7], xbs[idx[1]&7], posts[idx[1]&7], combs[idx[1]&7], nws[idx[1]&7], bar, 1e-20, 1e-6, 2.0, 1e-6, 20, True) or idx.__setitem__(1, idx[1]+1))
    print(f"M={m:3d}: Base={tb:5.2f}us ({tb*79/1000:.3f}ms) | Coop64={tc:5.2f}us ({tc*79/1000:.3f}ms) | save={(tb-tc)*79/1000:+.3f}ms")
