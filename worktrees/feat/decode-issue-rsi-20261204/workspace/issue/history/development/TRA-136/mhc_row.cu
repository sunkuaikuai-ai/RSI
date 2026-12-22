#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_cooperative_groups.h>
#include <hip/hip_bf16.h>
#include <hipcub/hipcub.hpp>
#include <cmath>
#include <tuple>

using BF16 = hip_bfloat16;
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
__device__ __forceinline__ float bf16_bits_to_f32(uint16_t u) { BF16 b; b.data = u; return float(b); }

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
    BF16*        unused_layer, float* unused_part,
    BF16*        __restrict__ y_out,     // [M, 5120]
    int8_t*      __restrict__ q_out,     // [M, 5120]
    float*       __restrict__ q_scales,  // [M, 1]
    float*       __restrict__ pre_out,   // [M, 4]
    float*       __restrict__ post_out,  // [M, 4]
    float*       __restrict__ comb_out,  // [M, 16]
    int flags, int M, float rms_eps, float hc_eps, float post_mult, float norm_eps, int iters)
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
                ob.value[j].data = f32_to_bf16_bits(v);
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
            layer_v.value[j].data = f32_to_bf16_bits(yf);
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
            rounded.value[j].data = f32_to_bf16_bits(normalized);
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

extern "C" int launch(void** args, hipStream_t stream) {
    const int flags = *static_cast<int*>(args[19]);
    const int rows = *static_cast<int*>(args[20]);
    if (flags != 29 && flags != 31) return hipErrorInvalidValue;
    auto kernel = flags == 29 ? mhc_1k_token_kernel<true,false,true,true,true>
                              : mhc_1k_token_kernel<true,true,true,true,true>;
    return hipLaunchKernel(reinterpret_cast<void*>(kernel),dim3(rows),dim3(640),args,0,stream);
}
