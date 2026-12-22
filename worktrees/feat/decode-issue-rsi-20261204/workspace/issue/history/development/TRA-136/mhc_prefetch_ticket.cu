#include "phase_ticket.h"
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
__device__ __forceinline__ float column_sum4(float v) {
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x101f));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x128, 0xf, 0xf, true));
    return v;
}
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


template<bool ADD>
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
    int flags,
    int M, float rms_eps, float hc_eps, float post_mult, float norm_eps, int iters, unsigned* state)
{
    constexpr bool HAS_POST=true, HAS_ADD=ADD, HAS_COMBINE=true, HAS_NORM=true, EMIT_INT8=true;
    const int cta = blockIdx.x;
    if (!threadIdx.x)
        __hip_atomic_fetch_add(state, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); // 0..63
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

    float2 weights[5][2];
    if(wid < 8) {
        const float2* wptr=reinterpret_cast<const float2*>(
            fn_pk64+((int64_t(cta)*8+wid)*5*2)*(64*2))+lid;
        #pragma unroll
        for(int k=0;k<5;k++) {
            weights[k][0]=wptr[k*128];
            weights[k][1]=wptr[k*128+64];
            asm volatile("" : "+v"(weights[k][0].x),"+v"(weights[k][0].y),"+v"(weights[k][1].x),"+v"(weights[k][1].y));
        }
    }
    // ---------------------------------------------------------------------
    // Phase 1: Stage 1 across 64 CTAs (80 cols/CTA x 4 streams = 320 K)
    // ---------------------------------------------------------------------
    for (int m_base = 0; m_base < M; m_base += M_CAP) {
        const int cur_m = min(M_CAP, M - m_base);
        if (tid < cur_m * 4) {
            int mr = tid >> 2, c = tid & 3;
            if (HAS_POST) smem.p1a.s_post[mr][c] = post_in[(m_base + mr) * 4 + c];
            if (HAS_COMBINE) smem.p1a.s_pre[mr][c] = pre_prev[(m_base + mr) * 4 + c];
        }
        if (HAS_POST) {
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

            if (HAS_POST) {
                BF16x4 xa_v = *reinterpret_cast<const BF16x4*>(x_in + off5k);
                float xa0 = float(xa_v.value[0]), xa1 = float(xa_v.value[1]), xa2 = float(xa_v.value[2]), xa3 = float(xa_v.value[3]);
                if (HAS_ADD) {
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
                    out_k.value[0].data = b0; out_k.value[1].data = b1; out_k.value[2].data = b2; out_k.value[3].data = b3;
                    *reinterpret_cast<BF16x4*>(res_out + off20k + k * 5120) = out_k;
                    smem.p1a.s_xt[k * 40 + c4 * 2 + 0][m_loc] = uint32_t(b0) | (uint32_t(b1) << 16);
                    smem.p1a.s_xt[k * 40 + c4 * 2 + 1][m_loc] = uint32_t(b2) | (uint32_t(b3) << 16);
                    float xt0 = bf16_bits_to_f32(b0), xt1 = bf16_bits_to_f32(b1), xt2 = bf16_bits_to_f32(b2), xt3 = bf16_bits_to_f32(b3);
                    sq_local += xt0 * xt0 + xt1 * xt1 + xt2 * xt2 + xt3 * xt3;
                    if (HAS_COMBINE) {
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
                    smem.p1a.s_xt[k * 40 + c4 * 2 + 0][m_loc] = uint32_t(rk.value[0].data) | (uint32_t(rk.value[1].data) << 16);
                    smem.p1a.s_xt[k * 40 + c4 * 2 + 1][m_loc] = uint32_t(rk.value[2].data) | (uint32_t(rk.value[3].data) << 16);
                    float xt0 = float(rk.value[0]), xt1 = float(rk.value[1]), xt2 = float(rk.value[2]), xt3 = float(rk.value[3]);
                    sq_local += xt0 * xt0 + xt1 * xt1 + xt2 * xt2 + xt3 * xt3;
                    if (HAS_COMBINE) {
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
            if (HAS_COMBINE) {
                BF16x4 yv;
                yv.value[0].data = f32_to_bf16_bits(yf0); yv.value[1].data = f32_to_bf16_bits(yf1);
                yv.value[2].data = f32_to_bf16_bits(yf2); yv.value[3].data = f32_to_bf16_bits(yf3);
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
        {
            const int lane16 = lid & 15;
            const int grp4 = lid >> 4;
            constexpr int M_TILES = 2;
            f32x4 acc0[M_TILES], acc1[M_TILES];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                acc0[mt] = {0.f, 0.f, 0.f, 0.f};
                acc1[mt] = {0.f, 0.f, 0.f, 0.f};
            }
            if (wid < 8) {
            const float2* wptr = reinterpret_cast<const float2*>(
                fn_pk64 + ((int64_t(cta) * 8 + wid) * 5 * 2) * (64 * 2)) + lid;
            #pragma unroll
            for (int ks = 0; ks < 5; ++ks) {
                float2 t0 = weights[ks][0];
                float2 t1 = weights[ks][1];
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
            }
            __syncthreads();
            if (wid < 8) {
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
            }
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
    publish_task(state+1);
    __shared__ unsigned admitted;
    if (!tid)
        admitted = __hip_atomic_load(state, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    const int total_tasks = HAS_NORM ? (2*M) : M;
    if (admitted == gridDim.x) {
        // Only wait after every producer is resident or has already retired.
        wait_tasks(state+1,gridDim.x);
        while (true) {
            const unsigned t = next_task(state+2);
            if (t >= total_tasks) break;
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
                rounded.value[j].data = f32_to_bf16_bits(normalized);
                if (EMIT_INT8) lmax = fmaxf(lmax, fabsf(float(rounded.value[j])));
            }
            *reinterpret_cast<BF16x8*>(y_out + offset) = rounded;
            if (EMIT_INT8) {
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
                asm("" : "+v"(val));
                val *= fast_rcp_nr(column_sum4(val) + hc_eps);
                for (int it=1;it<iters;++it) {
                    asm("" : "+v"(val));
                    val *= fast_rcp_nr(dpp_sum4(val) + hc_eps);
                    asm("" : "+v"(val));
                    val *= fast_rcp_nr(column_sum4(val) + hc_eps);
                }
                comb_out[row * 16 + tid] = val;
            }
        }
        __syncthreads();

    }
        }
    finish_task(state,gridDim.x);
}

extern "C" int launch(void** args, hipStream_t stream) {
    int tasks = *static_cast<int*>(args[20]) * ((*static_cast<int*>(args[19]) & 8) ? 2 : 1);
    int flags=*static_cast<int*>(args[19]);
    if(flags!=29 && flags!=31) return hipErrorInvalidValue;
    return hipLaunchKernel(flags==31 ? (void*)mhc_coop64_kernel<true> : (void*)mhc_coop64_kernel<false>, dim3(64), dim3(640), args, 0, stream);
}
