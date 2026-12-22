# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Fused Stage-2 mHC Dual-CTA HIP kernel: parallel partial-reduce + DPP4 Sinkhorn
concurrent with exact hipcub::BlockReduce RMSNorm + dynamic INT8 quantization.

Grid (M, 2) when norm_weight is supplied (task 0 = exact RMSNorm/INT8 matching
rms_int8_cpp.exact_rms_int8_kernel bit-for-bit; task 1 = parallel slice reduction
and pure-register 4-lane AMD DPP + wave64 shuffle Sinkhorn). Grid (M, 1) when
norm_weight is None (task 1 only).
"""
from __future__ import annotations

from functools import lru_cache

from torch.utils.cpp_extension import load_inline


SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <hip/hip_bf16.h>
#include <hipcub/hipcub.hpp>
#include <cmath>
#include <tuple>
#include <type_traits>

using BF16 = c10::BFloat16;
struct alignas(16) BF16x8 { BF16 value[8]; };

__device__ __forceinline__ float fast_rcp_nr(float x) {
    float r = __builtin_amdgcn_rcpf(x);
    r = r * (2.0f - x * r);
    return r;
}

__device__ __forceinline__ float dpp_xor1(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xf, 0xf, true));
}

__device__ __forceinline__ float dpp_xor2(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xf, 0xf, true));
}

__device__ __forceinline__ float dpp_sum4(float v) {
    v += dpp_xor1(v);
    v += dpp_xor2(v);
    return v;
}

__device__ __forceinline__ float dpp_max4(float v) {
    v = fmaxf(v, dpp_xor1(v));
    v = fmaxf(v, dpp_xor2(v));
    return v;
}

template<int Threads, int SLICES, bool HAS_NORM, bool EMIT_INT8>
__global__ __launch_bounds__(1024) void mhc_stage2_dual_kernel(
    const float* __restrict__ part_mix,   // [SLICES, M, 24]
    const float* __restrict__ part_sq,    // [SLICES, M]
    const float* __restrict__ scale_ptr,  // [3]
    const float* __restrict__ base_ptr,   // [24]
    const BF16*  __restrict__ layer_in,   // [M, 5120] or nullptr
    const BF16*  __restrict__ norm_w,     // [5120] or nullptr
    float*       __restrict__ pre_out,    // [M, 4]
    float*       __restrict__ post_out,   // [M, 4]
    float*       __restrict__ comb_out,   // [M, 16]
    BF16*        __restrict__ y_out,      // [M, 5120] or nullptr
    int8_t*      __restrict__ q_out,      // [M, 5120] or nullptr
    float*       __restrict__ q_scales,   // [M, 1] or nullptr
    int M, float rms_eps, float hc_eps, float post_mult, float norm_eps, int iters)
{
    const int row = blockIdx.x;
    const int task = HAS_NORM ? blockIdx.y : 1;
    const int tid = threadIdx.x;

    if (task == 0) {
        // Exact match to exact_rms_int8_kernel<Threads> (hipcub::BlockReduce<float, 1024>).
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
                for (int j = 0; j < 8; ++j) {
                    float v = float(src[part].value[j]);
                    sum += v * v;
                }
            }
        }
        using Reduce = hipcub::BlockReduce<float, 1024>;
        __shared__ typename Reduce::TempStorage sum_temp;
        __shared__ typename Reduce::TempStorage max_temp;
        __shared__ float inverse_rms;
        __shared__ float absmax;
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
                    if constexpr (EMIT_INT8) {
                        local_max = fmaxf(local_max, fabsf(float(rounded[part].value[j])));
                    }
                }
                *reinterpret_cast<BF16x8*>(y_out + offset + col) = rounded[part];
            }
        }
        if constexpr (EMIT_INT8) {
            float maximum = Reduce(max_temp).Reduce(local_max, hipcub::Max{}, Threads);
            if (tid == 0) {
                absmax = maximum;
                q_scales[row] = maximum / 127.f;
            }
            __syncthreads();
            const float inv_scale = absmax == 0.f ? 0.f : 127.f / absmax;
            #pragma unroll
            for (int part = 0; part < Chunks; ++part) {
                const int col = (tid + part * Threads) * 8;
                if (col < hidden) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float v = std::nearbyint(float(rounded[part].value[j]) * inv_scale);
                        v = (v < -128.f) ? -128.f : ((v > 127.f) ? 127.f : v);
                        q_out[offset + col + j] = static_cast<int8_t>(v);
                    }
                }
            }
        }
        return;
    }

    // task == 1: parallel partial reduction across NGRP groups of 32 lanes
    // + register-only 4-lane AMD DPP / wave64 shuffle Sinkhorn.
    constexpr int NGRP = Threads / 32;
    const int grp = tid >> 5;
    const int col = tid & 31;
    __shared__ float s_part[NGRP][25];

    float acc = 0.0f;
    if (col < 24) {
        #pragma unroll
        for (int s = grp; s < SLICES; s += NGRP) {
            acc += part_mix[(int64_t(s) * M + row) * 24 + col];
        }
        s_part[grp][col] = acc;
    } else if (col == 24) {
        #pragma unroll
        for (int s = grp; s < SLICES; s += NGRP) {
            acc += part_sq[int64_t(s) * M + row];
        }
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

    // Lanes 0..15 of wave 0 run Sinkhorn entirely in VGPRs (wave64 lockstep).
    if (tid < 16) {
        const float rsqrt_v = rsqrtf(s_mix[24] * (1.0f / 20480.0f) + rms_eps);
        const float s0 = scale_ptr[0];
        const float s1 = scale_ptr[1];
        const float s2 = scale_ptr[2];

        if (tid < 4) {
            float v_pre = s_mix[tid] * rsqrt_v * s0 + base_ptr[tid];
            pre_out[row * 4 + tid] = fast_rcp_nr(1.0f + expf(-v_pre)) + hc_eps;
            float v_post = s_mix[4 + tid] * rsqrt_v * s1 + base_ptr[4 + tid];
            post_out[row * 4 + tid] = post_mult * fast_rcp_nr(1.0f + expf(-v_post));
        }

        const int r = tid >> 2;
        const int c = tid & 3;
        const int tlane = c * 4 + r;  // 4x4 transpose lane index within wave0

        float val = s_mix[8 + tid] * rsqrt_v * s2 + base_ptr[8 + tid];
        float rmax = dpp_max4(val);
        val = expf(val - rmax);
        float rsum = dpp_sum4(val);
        val = val * fast_rcp_nr(rsum) + hc_eps;

        // Column normalization via register transpose + 1-cycle DPP4 sum.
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

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor,
           c10::optional<torch::Tensor>, c10::optional<torch::Tensor>, c10::optional<torch::Tensor>>
stage2_dual(
    torch::Tensor part_mix, torch::Tensor part_sq,
    torch::Tensor scale, torch::Tensor base,
    c10::optional<torch::Tensor> layer_in,
    c10::optional<torch::Tensor> norm_w,
    double rms_eps, double hc_eps, double post_mult, double norm_eps,
    int64_t iters, bool emit_int8)
{
    TORCH_CHECK(part_mix.is_cuda() && part_sq.is_cuda() && scale.is_cuda() && base.is_cuda());
    TORCH_CHECK(part_mix.dim() == 3 && part_mix.size(2) == 24 && part_mix.is_contiguous());
    TORCH_CHECK(part_sq.dim() == 2 && part_sq.is_contiguous());
    const int slices = part_mix.size(0);
    const int M = part_mix.size(1);
    TORCH_CHECK(slices == 80 || slices == 160);
    TORCH_CHECK(M > 0 && part_sq.size(0) == slices && part_sq.size(1) == M);
    const at::cuda::OptionalCUDAGuard guard(device_of(part_mix));
    auto opts_f = part_mix.options().dtype(torch::kFloat32);
    auto pre = torch::empty({M, 4}, opts_f);
    auto post = torch::empty({M, 4, 1}, opts_f);
    auto comb = torch::empty({M, 4, 4}, opts_f);

    const bool has_norm = norm_w.has_value();
    c10::optional<torch::Tensor> y_out, q_out, q_scales;
    BF16* y_ptr = nullptr;
    int8_t* q_ptr = nullptr;
    float* qs_ptr = nullptr;
    const BF16* lin_ptr = nullptr;
    const BF16* nw_ptr = nullptr;
    if (has_norm) {
        TORCH_CHECK(layer_in.has_value());
        auto li = layer_in.value();
        auto nw = norm_w.value();
        TORCH_CHECK(li.is_cuda() && nw.is_cuda() && li.device() == part_mix.device() && nw.device() == part_mix.device());
        TORCH_CHECK(li.scalar_type() == torch::kBFloat16 && nw.scalar_type() == torch::kBFloat16);
        TORCH_CHECK(li.dim() == 2 && li.size(0) == M && li.size(1) == 5120 && li.is_contiguous());
        TORCH_CHECK(nw.dim() == 1 && nw.size(0) == 5120 && nw.is_contiguous());
        TORCH_CHECK(reinterpret_cast<uintptr_t>(li.data_ptr()) % 16 == 0);
        TORCH_CHECK(reinterpret_cast<uintptr_t>(nw.data_ptr()) % 16 == 0);
        y_out = torch::empty_like(li);
        y_ptr = y_out->data_ptr<BF16>();
        lin_ptr = li.data_ptr<BF16>();
        nw_ptr = nw.data_ptr<BF16>();
        if (emit_int8) {
            q_out = torch::empty_like(li, li.options().dtype(torch::kInt8));
            q_scales = torch::empty({M, 1}, opts_f);
            q_ptr = q_out->data_ptr<int8_t>();
            qs_ptr = q_scales->data_ptr<float>();
        }
    }
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    dim3 grid(M, has_norm ? 2 : 1);

    auto launch = [&](auto threads_tag, auto slices_tag) {
        constexpr int T = decltype(threads_tag)::value;
        constexpr int S = decltype(slices_tag)::value;
        if (has_norm && emit_int8) {
            mhc_stage2_dual_kernel<T, S, true, true><<<grid, T, 0, stream>>>(
                part_mix.data_ptr<float>(), part_sq.data_ptr<float>(),
                scale.data_ptr<float>(), base.data_ptr<float>(),
                lin_ptr, nw_ptr, pre.data_ptr<float>(), post.data_ptr<float>(), comb.data_ptr<float>(),
                y_ptr, q_ptr, qs_ptr, M, float(rms_eps), float(hc_eps), float(post_mult), float(norm_eps), int(iters));
        } else if (has_norm) {
            mhc_stage2_dual_kernel<T, S, true, false><<<grid, T, 0, stream>>>(
                part_mix.data_ptr<float>(), part_sq.data_ptr<float>(),
                scale.data_ptr<float>(), base.data_ptr<float>(),
                lin_ptr, nw_ptr, pre.data_ptr<float>(), post.data_ptr<float>(), comb.data_ptr<float>(),
                y_ptr, q_ptr, qs_ptr, M, float(rms_eps), float(hc_eps), float(post_mult), float(norm_eps), int(iters));
        } else {
            mhc_stage2_dual_kernel<T, S, false, false><<<grid, T, 0, stream>>>(
                part_mix.data_ptr<float>(), part_sq.data_ptr<float>(),
                scale.data_ptr<float>(), base.data_ptr<float>(),
                lin_ptr, nw_ptr, pre.data_ptr<float>(), post.data_ptr<float>(), comb.data_ptr<float>(),
                y_ptr, q_ptr, qs_ptr, M, float(rms_eps), float(hc_eps), float(post_mult), float(norm_eps), int(iters));
        }
    };
    if (M < 256) {
        if (slices == 160) {
            launch(std::integral_constant<int, 640>{}, std::integral_constant<int, 160>{});
        } else {
            launch(std::integral_constant<int, 640>{}, std::integral_constant<int, 80>{});
        }
    } else {
        if (slices == 160) {
            launch(std::integral_constant<int, 256>{}, std::integral_constant<int, 160>{});
        } else {
            launch(std::integral_constant<int, 256>{}, std::integral_constant<int, 80>{});
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {pre, post, comb, y_out, q_out, q_scales};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("stage2_dual", &stage2_dual); }
'''


@lru_cache(maxsize=1)
def module():
    return load_inline(name='hcu_mhc_stage2_dual_v1', cpp_sources='',
                       cuda_sources=SOURCE, extra_cflags=['-O3'],
                       extra_cuda_cflags=['-O3'], verbose=False)


def available():
    """Return the compiled stage2_dual callable, or None if build/load fails."""
    try:
        fn = getattr(module(), 'stage2_dual', None)
        return fn if callable(fn) else None
    except Exception:
        return None
