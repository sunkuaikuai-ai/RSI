#!/usr/bin/env python3
"""Benchmark & verify Native HIP MFMA Stage1 + fast Stage2 on gfx938 (HCU[2])."""
import os, sys, math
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

// Quick sanity probe for HCU 16x16x8 f32 lane layout on gfx938 (du_mma.hpp)
__global__ void test_mfma_layout(const float* A, const float* B, float* C) {
    const int tid = threadIdx.x;
    const int lane16 = tid & 15;
    const int grp4 = tid >> 4;
    f32x2 a = {A[lane16 * 8 + grp4 * 2 + 0], A[lane16 * 8 + grp4 * 2 + 1]};
    f32x2 b = {B[(grp4 * 2 + 0) * 16 + lane16], B[(grp4 * 2 + 1) * 16 + lane16]};
    f32x4 acc = {0.f, 0.f, 0.f, 0.f};
    acc = __builtin_hcu_mmac_16x16x8_f32_lit_lts(a, b, acc, false, false);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int c = grp4 + i * 4;
        C[lane16 * 16 + c] = acc[i];
    }
}

// =========================================================================
// Fast Stage 1 Kernel: grid = (SLICES, 1, 1), block = 256 (4 waves)
// SLICES = 160 -> COLS_PER_CTA = 32 (4 streams x 32 = 128 K-elements/CTA)
// fn_pk160 layout: [SLICES=160, 4_waves, 4_ksteps, 2_ntiles, 64_lanes, 2_kpair]
//   where lane = tid & 63, k_in_wave = step*8 + (lane>>4)*2 + {0,1}, n = ntile*16 + (lane&15)
//   Coalesced 64-bit (float2) loads per lane per kstep!
// =========================================================================
template<bool HAS_POST, bool HAS_ADD, bool HAS_COMBINE, int M_TILES>
__global__ __launch_bounds__(256, 2) void mhc_stage1_mfma_160(
    const BF16*  __restrict__ x_in,       // [M, 5120]
    const BF16*  __restrict__ xb_in,      // [M, 5120]
    const BF16*  __restrict__ res_in,     // [M, 4, 5120]
    const float* __restrict__ post_in,    // [M, 4]
    const float* __restrict__ comb_in,    // [M, 16]
    const float* __restrict__ pre_prev,   // [M, 4]
    const float* __restrict__ fn_pk160,   // [160, 4, 4, 2, 64, 2]
    BF16*        __restrict__ res_out,    // [M, 4, 5120]
    BF16*        __restrict__ layer_out,  // [M, 5120]
    float*       __restrict__ part_out,   // [M, 25, 160] (coalesced per slice/row in S2!)
    int M)
{
    const int cta = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 6;
    const int lid = tid & 63;
    const int h0 = cta * 32;

    // Preload all 16 weights for this wave's 32 K-elements x 2 N-tiles (float2 x 4 ksteps)
    f32x2 b0[4], b1[4];
    const float2* wptr = reinterpret_cast<const float2*>(
        fn_pk160 + ((int64_t(cta) * 4 + wid) * 4 * 2) * (64 * 2)) + lid;
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        float2 t0 = wptr[(ks * 2 + 0) * 64];
        float2 t1 = wptr[(ks * 2 + 1) * 64];
        b0[ks] = {t0.x, t0.y};
        b1[ks] = {t1.x, t1.y};
    }

    // Shared memory: s_xt holds [4 streams * 16 pairs][M_CAP] packed BF16 pairs (uint32_t)!
    constexpr int M_CAP = M_TILES * 16;
    __shared__ uint32_t s_xt[64][M_CAP + 2];
    __shared__ float s_post[M_CAP][4];
    __shared__ float s_comb[M_CAP][16];
    __shared__ float s_pre[M_CAP][4];
    __shared__ float s_red[4][M_CAP * 24];

    for (int m_base = 0; m_base < M; m_base += M_CAP) {
        const int cur_m = min(M_CAP, M - m_base);

        if (tid < cur_m * 4) {
            int mr = tid >> 2, c = tid & 3;
            if constexpr (HAS_POST) s_post[mr][c] = post_in[(m_base + mr) * 4 + c];
            if constexpr (HAS_COMBINE) s_pre[mr][c] = pre_prev[(m_base + mr) * 4 + c];
        }
        if constexpr (HAS_POST) {
            for (int idx = tid; idx < cur_m * 16; idx += 256) {
                int mr = idx >> 4, c = idx & 15;
                s_comb[mr][c] = comb_in[(m_base + mr) * 16 + c];
            }
        }
        __syncthreads();

        for (int m_loc = tid >> 2; m_loc < cur_m; m_loc += 64) {
            const int m = m_base + m_loc;
            const int c4 = tid & 3;
            const int h = h0 + c4 * 8;
            const int64_t off5k = int64_t(m) * 5120 + h;
            const int64_t off20k = int64_t(m) * 20480 + h;

            float xt[4][8];
            BF16x8 out_r[4];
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
                BF16x8 rv[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) rv[k] = *reinterpret_cast<const BF16x8*>(res_in + off20k + k * 5120);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float c0 = s_comb[m_loc][0 * 4 + k];
                    float c1 = s_comb[m_loc][1 * 4 + k];
                    float c2 = s_comb[m_loc][2 * 4 + k];
                    float c3 = s_comb[m_loc][3 * 4 + k];
                    float pk = s_post[m_loc][k];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float mx = __fmul_rn(float(rv[0].value[j]), c0);
                        mx = __fadd_rn(mx, __fmul_rn(float(rv[1].value[j]), c1));
                        mx = __fadd_rn(mx, __fmul_rn(float(rv[2].value[j]), c2));
                        mx = __fadd_rn(mx, __fmul_rn(float(rv[3].value[j]), c3));
                        float v = __fadd_rn(mx, __fmul_rn(xa_f[j], pk));
                        uint16_t bits = f32_to_bf16_bits(v);
                        out_r[k].value[j].x = bits;
                        xt[k][j] = bf16_bits_to_f32(bits);
                    }
                    *reinterpret_cast<BF16x8*>(res_out + off20k + k * 5120) = out_r[k];
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    out_r[k] = *reinterpret_cast<const BF16x8*>(res_in + off20k + k * 5120);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) xt[k][j] = float(out_r[k].value[j]);
                }
            }

            if constexpr (HAS_COMBINE) {
                BF16x8 yv;
                float p0 = s_pre[m_loc][0], p1 = s_pre[m_loc][1], p2 = s_pre[m_loc][2], p3 = s_pre[m_loc][3];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float yf = __fmul_rn(p0, xt[0][j]);
                    yf = __fadd_rn(yf, __fmul_rn(p1, xt[1][j]));
                    yf = __fadd_rn(yf, __fmul_rn(p2, xt[2][j]));
                    yf = __fadd_rn(yf, __fmul_rn(p3, xt[3][j]));
                    yv.value[j].x = f32_to_bf16_bits(yf);
                }
                *reinterpret_cast<BF16x8*>(layer_out + off5k) = yv;
            } else {
                *reinterpret_cast<BF16x8*>(layer_out + off5k) = out_r[0];
            }

            float sq_local = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float v0 = xt[k][p * 2 + 0];
                    float v1 = xt[k][p * 2 + 1];
                    sq_local += v0 * v0 + v1 * v1;
                    uint32_t packed = uint32_t(out_r[k].value[p * 2 + 0].x) | (uint32_t(out_r[k].value[p * 2 + 1].x) << 16);
                    s_xt[k * 16 + c4 * 4 + p][m_loc] = packed;
                }
            }
            float sq_row = dpp_sum4(sq_local);
            if ((tid & 3) == 0) {
                part_out[(int64_t(m) * 25 + 24) * 160 + cta] = sq_row;
            }
        }
        __syncthreads();

        // Phase B: 4 waves compute HCU MMAC 16x16x8 for stream k=wid (32 K-elements = 4 steps!)
        const int lane16 = lid & 15;
        const int grp4 = lid >> 4;
        f32x4 acc0[M_TILES], acc1[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            acc0[mt] = {0.f, 0.f, 0.f, 0.f};
            acc1[mt] = {0.f, 0.f, 0.f, 0.f};
        }

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int kp_lds = wid * 16 + ks * 4 + grp4;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int mr = mt * 16 + lane16;
                uint32_t pk = (mr < cur_m) ? s_xt[kp_lds][mr] : 0u;
                f32x2 a = {__uint_as_float(pk << 16), __uint_as_float(pk & 0xffff0000u)};
                acc0[mt] = __builtin_hcu_mmac_16x16x8_f32_lit_lts(a, b0[ks], acc0[mt], false, false);
                acc1[mt] = __builtin_hcu_mmac_16x16x8_f32_lit_lts(a, b1[ks], acc1[mt], false, false);
            }
        }

        // Write partial wave accumulators to LDS: row=lane16, col=grp4 + i*4
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int mr = mt * 16 + lane16;
            if (mr < cur_m) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    s_red[wid][mr * 24 + grp4 + i * 4] = acc0[mt][i];
                }
                s_red[wid][mr * 24 + 16 + grp4] = acc1[mt][0];
                s_red[wid][mr * 24 + 20 + grp4] = acc1[mt][1];
            }
        }
        __syncthreads();

        for (int idx = tid; idx < cur_m * 24; idx += 256) {
            int mr = idx / 24;
            int n = idx - mr * 24;
            float tot = s_red[0][idx] + s_red[1][idx] + s_red[2][idx] + s_red[3][idx];
            part_out[(int64_t(m_base + mr) * 25 + n) * 160 + cta] = tot;
        }
        if (m_base + M_CAP < M) __syncthreads();
    }
}

// Fast Stage 2 Dual Kernel reading coalesced [M, 25, 160] part_out!
template<int Threads, bool HAS_NORM, bool EMIT_INT8>
__global__ __launch_bounds__(640) void mhc_stage2_fast(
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

    // task == 1: Coalesced 160-slice reduction across [25, 160] for this row!
    // Each of 25 outputs gets 16 threads (25 * 16 = 400 threads), OR 1 wave64?
    // With 25 * 16 = 400 threads (<640), 16 threads load 10 floats each, OR 25 * 10 = 250 threads?
    // Actually: tid < 400 -> out = tid / 16 (0..24), sub = tid & 15 (0..15): loads slices sub + 16*t (coalesced!)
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

torch::Tensor probe_mfma(torch::Tensor A, torch::Tensor B) {
    auto C = torch::zeros({16, 16}, A.options());
    test_mfma_layout<<<1, 64, 0, at::cuda::getCurrentCUDAStream().stream()>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>());
    return C;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
run_fast(torch::Tensor res, torch::Tensor fn_pk160, torch::Tensor scale, torch::Tensor base,
         torch::Tensor pre_prev, torch::Tensor xa, torch::Tensor xb,
         torch::Tensor post_in, torch::Tensor comb_in, torch::Tensor norm_w,
         double rms_eps, double hc_eps, double post_mult, double norm_eps, int64_t iters, bool has_add)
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
    auto s = at::cuda::getCurrentCUDAStream().stream();

    auto launch_s1 = [&](auto add_tag, auto mt_tag) {
        constexpr bool A = decltype(add_tag)::value;
        constexpr int MT = decltype(mt_tag)::value;
        mhc_stage1_mfma_160<true, A, true, MT><<<160, 256, 0, s>>>(
            xa.data_ptr<BF16>(), A ? xb.data_ptr<BF16>() : nullptr, res.data_ptr<BF16>(),
            post_in.data_ptr<float>(), comb_in.data_ptr<float>(), pre_prev.data_ptr<float>(),
            fn_pk160.data_ptr<float>(), res_out.data_ptr<BF16>(), layer.data_ptr<BF16>(),
            part_out.data_ptr<float>(), M);
    };
    if (has_add) {
        if (M <= 16) launch_s1(std::true_type{}, std::integral_constant<int, 1>{});
        else if (M <= 32) launch_s1(std::true_type{}, std::integral_constant<int, 2>{});
        else if (M <= 48) launch_s1(std::true_type{}, std::integral_constant<int, 3>{});
        else launch_s1(std::true_type{}, std::integral_constant<int, 4>{});
    } else {
        if (M <= 16) launch_s1(std::false_type{}, std::integral_constant<int, 1>{});
        else if (M <= 32) launch_s1(std::false_type{}, std::integral_constant<int, 2>{});
        else if (M <= 48) launch_s1(std::false_type{}, std::integral_constant<int, 3>{});
        else launch_s1(std::false_type{}, std::integral_constant<int, 4>{});
    }

    if (M < 256) {
        mhc_stage2_fast<640, true, true><<<dim3(M, 2), 640, 0, s>>>(
            part_out.data_ptr<float>(), scale.data_ptr<float>(), base.data_ptr<float>(),
            layer.data_ptr<BF16>(), norm_w.data_ptr<BF16>(),
            pre.data_ptr<float>(), post.data_ptr<float>(), comb.data_ptr<float>(),
            y_out.data_ptr<BF16>(), q_out.data_ptr<int8_t>(), q_scales.data_ptr<float>(),
            M, float(rms_eps), float(hc_eps), float(post_mult), float(norm_eps), int(iters));
    } else {
        mhc_stage2_fast<256, true, true><<<dim3(M, 2), 256, 0, s>>>(
            part_out.data_ptr<float>(), scale.data_ptr<float>(), base.data_ptr<float>(),
            layer.data_ptr<BF16>(), norm_w.data_ptr<BF16>(),
            pre.data_ptr<float>(), post.data_ptr<float>(), comb.data_ptr<float>(),
            y_out.data_ptr<BF16>(), q_out.data_ptr<int8_t>(), q_scales.data_ptr<float>(),
            M, float(rms_eps), float(hc_eps), float(post_mult), float(norm_eps), int(iters));
    }
    return {res_out, post, comb, y_out, pre, q_out, q_scales};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("probe_mfma", &probe_mfma);
    m.def("run_fast", &run_fast);
}
'''

mod = load_inline("proto_mhc_fast_v1", cpp_sources="", cuda_sources=SRC, extra_cuda_cflags=["-O3"], verbose=False)

# 1. Verify HCU 16x16x8 f32 lane mapping
A = torch.randn((16, 8), dtype=torch.float32, device=dev)
B = torch.randn((8, 16), dtype=torch.float32, device=dev)
C = mod.probe_mfma(A, B)
print("HCU 16x16x8 f32 max err:", (C - A @ B).abs().max().item())

def pack_fn_160(fn):
    # fn: [24, 20480] -> pad to [32, 4, 160, 4, 4, 2]
    fn_pad = torch.zeros((32, 20480), dtype=torch.float32, device=fn.device)
    fn_pad[:24] = fn
    # [2_ntiles, 16_n, 4_waves, 160_cta, 4_ksteps, 4_grp4, 2_kpair] -> [160, 4, 4, 2, 4_grp4, 16_n, 2_kpair]
    v = fn_pad.view(2, 16, 4, 160, 4, 4, 2).permute(3, 2, 4, 0, 5, 1, 6).contiguous()
    return v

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

for m in [6, 12, 24, 30, 48, 64]:
    res = torch.randn((m, 4, 5120), dtype=torch.bfloat16, device=dev)
    xa = torch.randn((m, 5120), dtype=torch.bfloat16, device=dev)
    xb = torch.randn((m, 5120), dtype=torch.bfloat16, device=dev)
    post_in = torch.rand((m, 4, 1), dtype=torch.float32, device=dev)
    comb_in = torch.rand((m, 4, 4), dtype=torch.float32, device=dev) * 0.25
    prev = torch.rand((m, 4), dtype=torch.float32, device=dev) * 0.25
    ref = mb.boundary_with_norm(res, fns[0], scales[0], bases[0], prev, xa, post_in, comb_in, x_add=xb, norm_weight=nws[0], norm_eps=1e-6, emit_int8=True)
    out = mod.run_fast(res, fns_160[0], scales[0], bases[0], prev, xa, xb, post_in, comb_in, nws[0], 1e-20, 1e-6, 2.0, 1e-6, 20, True)
    r_ok = torch.equal(out[0].view(torch.uint8), ref[0].view(torch.uint8))
    y_ok = torch.equal(out[3].view(torch.uint8), ref[3].view(torch.uint8))
    q_ok = torch.equal(out[5], ref[5])
    qs_ok = torch.equal(out[6].view(torch.uint8), ref[6].view(torch.uint8))
    ep = (out[1] - ref[1]).abs().max().item()
    ec = (out[2] - ref[2]).abs().max().item()
    er = (out[4] - ref[4]).abs().max().item()
    rd = (out[0].float() - ref[0].float()).abs().max().item()
    print(f"M={m:3d} parity: res={r_ok}(max={rd:.2e}) y={y_ok} q={q_ok} qs={qs_ok} | hc=({ep:.2e},{ec:.2e},{er:.2e})")

for f in fns: mb._pack_fn(f, 32)
for m in [6, 12, 24, 30, 48, 64, 120, 252]:
    ress = [torch.randn((m, 4, 5120), dtype=torch.bfloat16, device=dev) for _ in range(8)]
    xas = [torch.randn((m, 5120), dtype=torch.bfloat16, device=dev) for _ in range(8)]
    xbs = [torch.randn((m, 5120), dtype=torch.bfloat16, device=dev) for _ in range(8)]
    posts = [torch.rand((m, 4, 1), dtype=torch.float32, device=dev) for _ in range(8)]
    combs = [torch.rand((m, 4, 4), dtype=torch.float32, device=dev) * 0.25 for _ in range(8)]
    prevs = [torch.rand((m, 4), dtype=torch.float32, device=dev) * 0.25 for _ in range(8)]
    i0, i1 = [0], [0]
    tb = bench_graph(lambda: mb.boundary_with_norm(ress[i0[0]&7], fns[i0[0]&7], scales[i0[0]&7], bases[i0[0]&7], prevs[i0[0]&7], xas[i0[0]&7], posts[i0[0]&7], combs[i0[0]&7], x_add=xbs[i0[0]&7], norm_weight=nws[i0[0]&7], norm_eps=1e-6, emit_int8=True) or i0.__setitem__(0, i0[0]+1))
    tf = bench_graph(lambda: mod.run_fast(ress[i1[0]&7], fns_160[i1[0]&7], scales[i1[0]&7], bases[i1[0]&7], prevs[i1[0]&7], xas[i1[0]&7], xbs[i1[0]&7], posts[i1[0]&7], combs[i1[0]&7], nws[i1[0]&7], 1e-20, 1e-6, 2.0, 1e-6, 20, True) or i1.__setitem__(0, i1[0]+1))
    print(f"M={m:3d}: Base={tb:5.2f}us ({tb*79/1000:.3f}ms) | Fast={tf:5.2f}us ({tf*79/1000:.3f}ms) | save={(tb-tf)*79/1000:+.3f}ms")
