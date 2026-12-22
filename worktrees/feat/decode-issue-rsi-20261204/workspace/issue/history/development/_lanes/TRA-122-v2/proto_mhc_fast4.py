#!/usr/bin/env python3
"""Test Split+Concurrent (2-Stream Fork/Join in HIP Graph) vs Single-Stream mHC architectures on HCU[2]."""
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

// -------------------------------------------------------------------------
// Kernel 1A: Ultra-fast coalesced Post + Combine + layer_out (BF16x8, 128-bit!)
// grid = (M, 2) -> 5120 / (320 * 8) = 2 CTAs/row, block = 320 (5 warps) -> 100% coalesced!
// (Or grid = (M, 1), block = 640 -> single CTA per row!)
// Wait: for S=80 or 160, let's do grid=(M, 2), block=320: 1 BF16x8 per thread -> ZERO loops, <= 24 VGPRs!
// -------------------------------------------------------------------------
template<bool HAS_POST, bool HAS_ADD, bool HAS_COMBINE>
__global__ __launch_bounds__(320, 4) void k_post_combine_vec(
    const BF16* __restrict__ x_in, const BF16* __restrict__ xb_in, const BF16* __restrict__ res_in,
    const float* __restrict__ post_in, const float* __restrict__ comb_in, const float* __restrict__ pre_prev,
    BF16* __restrict__ res_out, BF16* __restrict__ layer_out, float* __restrict__ sq_part) // [M, 2]
{
    const int m = blockIdx.x;
    const int blk = blockIdx.y;
    const int tid = threadIdx.x;
    const int h = (blk * 320 + tid) * 8;
    const int64_t off5k = int64_t(m) * 5120 + h;
    const int64_t off20k = int64_t(m) * 20480 + h;

    __shared__ float s_p[4], s_c[16], s_pr[4];
    if (tid < 4) {
        if constexpr (HAS_POST) s_p[tid] = post_in[m * 4 + tid];
        if constexpr (HAS_COMBINE) s_pr[tid] = pre_prev[m * 4 + tid];
    }
    if constexpr (HAS_POST) {
        if (tid < 16) s_c[tid] = comb_in[m * 16 + tid];
    }
    __syncthreads();

    float sq = 0.0f;
    BF16x8 yf_b;
    float yf[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};

    if constexpr (HAS_POST) {
        BF16x8 xa_v = *reinterpret_cast<const BF16x8*>(x_in + off5k);
        float xa_f[8];
        if constexpr (HAS_ADD) {
            BF16x8 xb_v = *reinterpret_cast<const BF16x8*>(xb_in + off5k);
            #pragma unroll
            for (int j=0;j<8;++j) xa_f[j] = add_bf16_exact(float(xa_v.value[j]), float(xb_v.value[j]));
        } else {
            #pragma unroll
            for (int j=0;j<8;++j) xa_f[j] = float(xa_v.value[j]);
        }
        BF16x8 rv0 = *reinterpret_cast<const BF16x8*>(res_in + off20k);
        BF16x8 rv1 = *reinterpret_cast<const BF16x8*>(res_in + off20k + 5120);
        BF16x8 rv2 = *reinterpret_cast<const BF16x8*>(res_in + off20k + 10240);
        BF16x8 rv3 = *reinterpret_cast<const BF16x8*>(res_in + off20k + 15360);

        #pragma unroll
        for (int k=0;k<4;++k) {
            float c0 = s_c[k], c1 = s_c[4+k], c2 = s_c[8+k], c3 = s_c[12+k], pk = s_p[k], pr = s_pr[k];
            BF16x8 ok;
            #pragma unroll
            for (int j=0;j<8;++j) {
                uint16_t b = f32_to_bf16_bits(post_elem_exact(float(rv0.value[j]), float(rv1.value[j]), float(rv2.value[j]), float(rv3.value[j]), c0, c1, c2, c3, pk, xa_f[j]));
                ok.value[j].x = b;
                float xt = bf16_bits_to_f32(b);
                sq += xt * xt;
                if constexpr (HAS_COMBINE) {
                    if (k == 0) {
                        #pragma clang fp contract(off)
                        { yf[j] = pr * xt; }
                    } else fma_nofuse(yf[j], pr, xt);
                }
            }
            *reinterpret_cast<BF16x8*>(res_out + off20k + k * 5120) = ok;
            if constexpr (!HAS_COMBINE) if (k == 0) yf_b = ok;
        }
    }
    if constexpr (HAS_COMBINE) {
        #pragma unroll
        for (int j=0;j<8;++j) yf_b.value[j].x = f32_to_bf16_bits(yf[j]);
    }
    *reinterpret_cast<BF16x8*>(layer_out + off5k) = yf_b;

    // 5-warp sq reduction
    #pragma unroll
    for (int d=32;d>0;d>>=1) sq += __shfl_xor(sq, d, 64);
    __shared__ float s_w[5];
    if ((tid & 63) == 0) s_w[tid >> 6] = sq;
    __syncthreads();
    if (tid == 0) sq_part[m * 2 + blk] = s_w[0]+s_w[1]+s_w[2]+s_w[3]+s_w[4];
}

// -------------------------------------------------------------------------
// Kernel 1B: Pure MMAC dot over res_out! grid = (S=80, cdiv(M, M_CAP)), block=256
// Reads res_out via BF16x8 coalesced (4 streams x 64 cols), 8 MMAC steps, NO Phase A VGPRs!
// Wait: with M_TILES=2 (BM=32), grid = (80, 1) for M <= 32 -> reads fn ONCE!
// -------------------------------------------------------------------------
template<int M_TILES>
__global__ __launch_bounds__(256, 4) void k_pure_mmac_80(
    const BF16*  __restrict__ res_out,    // [M, 4, 5120]
    const float* __restrict__ fn_pk80,    // [80, 4, 8, 2, 64, 2]
    float*       __restrict__ part_out,   // [80, M, 24]
    int M)
{
    const int cta = blockIdx.x, m_base = blockIdx.y * (M_TILES * 16), cur_m = min(M_TILES * 16, M - m_base);
    const int tid = threadIdx.x, wid = tid >> 6, lid = tid & 63, h0 = cta * 64;
    constexpr int M_CAP = M_TILES * 16;
    __shared__ union {
        uint32_t s_xt[128][M_CAP + 2];
        float s_red[4][M_CAP * 24];
    } smem;

    // Coalesced BF16x8 load of res_out into s_xt:
    // Each thread handles 1 stream & 8 cols (8 threads = 64 cols; 4 streams = 32 threads/row -> 8 rows/step)
    // For M <= 32: only 1-4 loop iterations, tiny VGPRs!
    const int r_loc = tid >> 5;   // 0..7
    const int st    = (tid >> 3) & 3; // 0..3
    const int c8    = tid & 7;    // 0..7
    for (int mr = r_loc; mr < cur_m; mr += 8) {
        BF16x8 v = *reinterpret_cast<const BF16x8*>(res_out + int64_t(m_base + mr) * 20480 + st * 5120 + h0 + c8 * 8);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            smem.s_xt[st * 32 + c8 * 4 + p][mr] = uint32_t(v.value[p*2].x) | (uint32_t(v.value[p*2+1].x) << 16);
        }
    }
    __syncthreads();

    const int lane16 = lid & 15, grp4 = lid >> 4;
    f32x4 acc0[M_TILES], acc1[M_TILES];
    #pragma unroll
    for (int mt=0;mt<M_TILES;++mt) { acc0[mt]={0,0,0,0}; acc1[mt]={0,0,0,0}; }
    const float2* wptr = reinterpret_cast<const float2*>(fn_pk80 + ((int64_t(cta)*4+wid)*8*2)*(64*2)) + lid;
    #pragma unroll
    for (int ks=0; ks<8; ++ks) {
        float2 t0 = wptr[(ks*2+0)*64], t1 = wptr[(ks*2+1)*64];
        f32x2 b0 = {t0.x, t0.y}, b1 = {t1.x, t1.y};
        int kp = wid * 32 + ks * 4 + grp4;
        #pragma unroll
        for (int mt=0; mt<M_TILES; ++mt) {
            int mr = mt * 16 + lane16;
            uint32_t pk = (mr < cur_m) ? smem.s_xt[kp][mr] : 0u;
            f32x2 a = {__uint_as_float(pk << 16), __uint_as_float(pk & 0xffff0000u)};
            acc0[mt] = __builtin_hcu_mmac_16x16x8_f32_lit_lts(a, b0, acc0[mt], false, false);
            acc1[mt] = __builtin_hcu_mmac_16x16x8_f32_lit_lts(a, b1, acc1[mt], false, false);
        }
    }
    __syncthreads();
    #pragma unroll
    for (int mt=0; mt<M_TILES; ++mt) {
        int mr = mt * 16 + lane16;
        if (mr < cur_m) {
            for (int i=0;i<4;++i) smem.s_red[wid][mr*24 + grp4 + i*4] = acc0[mt][i];
            smem.s_red[wid][mr*24 + 16 + grp4] = acc1[mt][0];
            smem.s_red[wid][mr*24 + 20 + grp4] = acc1[mt][1];
        }
    }
    __syncthreads();
    for (int idx=tid; idx < cur_m * 24; idx += 256) {
        int mr = idx / 24, n = idx - mr * 24;
        part_out[(int64_t(cta) * M + (m_base + mr)) * 24 + n] =
            smem.s_red[0][idx] + smem.s_red[1][idx] + smem.s_red[2][idx] + smem.s_red[3][idx];
    }
}

// Kernel 2B: Lean Task 1 Sinkhorn ONLY (256 threads, reads [80, M, 24] + sq_part[M, 2])
__global__ __launch_bounds__(256, 4) void k_sinkhorn_80(
    const float* __restrict__ part_in, const float* __restrict__ sq_part,
    const float* __restrict__ scale_ptr, const float* __restrict__ base_ptr,
    float* __restrict__ pre_out, float* __restrict__ post_out, float* __restrict__ comb_out,
    int M, float rms_eps, float hc_eps, float post_mult, int iters)
{
    const int row = blockIdx.x, tid = threadIdx.x;
    const int grp = tid >> 5, col = tid & 31; // 8 groups of 32 lanes
    __shared__ float s_part[8][24];
    if (col < 24) {
        float acc = 0.0f;
        #pragma unroll
        for (int s = grp; s < 80; s += 8) acc += part_in[(int64_t(s) * M + row) * 24 + col];
        s_part[grp][col] = acc;
    }
    __syncthreads();
    __shared__ float s_mix[24];
    if (tid < 24) {
        float t = 0.0f; for (int g=0;g<8;++g) t += s_part[g][tid]; s_mix[tid] = t;
    }
    __syncthreads();
    if (tid < 16) {
        float sq = sq_part[row * 2] + sq_part[row * 2 + 1];
        const float rsqrt_v = rsqrtf(sq * (1.0f / 20480.0f) + rms_eps);
        if (tid < 4) {
            pre_out[row*4+tid] = fast_rcp_nr(1.f+expf(-(s_mix[tid]*rsqrt_v*scale_ptr[0]+base_ptr[tid]))) + hc_eps;
            post_out[row*4+tid] = post_mult * fast_rcp_nr(1.f+expf(-(s_mix[4+tid]*rsqrt_v*scale_ptr[1]+base_ptr[4+tid])));
        }
        const int r = tid>>2, c = tid&3, tl = c*4+r;
        float val = s_mix[8+tid]*rsqrt_v*scale_ptr[2]+base_ptr[8+tid];
        float rmax = dpp_max4(val); val = expf(val - rmax); val = val * fast_rcp_nr(dpp_sum4(val)) + hc_eps;
        float tv = __shfl(val, tl, 64); tv = tv * fast_rcp_nr(dpp_sum4(tv) + hc_eps); val = __shfl(tv, tl, 64);
        for (int it=1;it<iters;++it) {
            val = val * fast_rcp_nr(dpp_sum4(val) + hc_eps);
            float tv2 = __shfl(val, tl, 64); tv2 = tv2 * fast_rcp_nr(dpp_sum4(tv2) + hc_eps); val = __shfl(tv2, tl, 64);
        }
        comb_out[row*16+tid] = val;
    }
}

__global__ __launch_bounds__(640) void k_rms_int8(
    const BF16* __restrict__ layer_in, const BF16* __restrict__ norm_w,
    BF16* __restrict__ y_out, int8_t* __restrict__ q_out, float* __restrict__ q_scales, float norm_eps)
{
    const int row = blockIdx.x, tid = threadIdx.x;
    const int64_t offset = int64_t(row) * 5120 + tid * 8;
    BF16x8 src = *reinterpret_cast<const BF16x8*>(layer_in + offset);
    BF16x8 weight = *reinterpret_cast<const BF16x8*>(norm_w + tid * 8);
    float sum = 0.f;
    #pragma unroll
    for (int j=0;j<8;++j) { float v = float(src.value[j]); sum += v*v; }
    using Reduce = hipcub::BlockReduce<float, 1024>;
    __shared__ union { typename Reduce::TempStorage s; typename Reduce::TempStorage m; } rtmp;
    __shared__ float inv_rms, absmax;
    sum = Reduce(rtmp.s).Reduce(sum, hipcub::Sum{}, 640);
    if (tid == 0) inv_rms = rsqrtf(sum / 5120.f + norm_eps);
    __syncthreads();
    float lmax = 0.f;
    BF16x8 rounded;
    #pragma unroll
    for (int j=0;j<8;++j) {
        rounded.value[j].x = f32_to_bf16_bits(float(src.value[j]) * inv_rms * float(weight.value[j]));
        lmax = fmaxf(lmax, fabsf(float(rounded.value[j])));
    }
    *reinterpret_cast<BF16x8*>(y_out + offset) = rounded;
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
    *reinterpret_cast<uint64_t*>(q_out + offset) = qp;
}

void run_post(torch::Tensor res, torch::Tensor pre_prev, torch::Tensor xa, torch::Tensor xb,
              torch::Tensor post_in, torch::Tensor comb_in,
              torch::Tensor res_out, torch::Tensor layer, torch::Tensor sq_part) {
    int M = res.size(0);
    k_post_combine_vec<true, true, true><<<dim3(M, 2), 320, 0, at::cuda::getCurrentCUDAStream().stream()>>>(
        xa.data_ptr<BF16>(), xb.data_ptr<BF16>(), res.data_ptr<BF16>(),
        post_in.data_ptr<float>(), comb_in.data_ptr<float>(), pre_prev.data_ptr<float>(),
        res_out.data_ptr<BF16>(), layer.data_ptr<BF16>(), sq_part.data_ptr<float>());
}
void run_mmac_sink(torch::Tensor res_out, torch::Tensor fn_pk80, torch::Tensor part_out, torch::Tensor sq_part,
                   torch::Tensor scale, torch::Tensor base,
                   torch::Tensor pre, torch::Tensor post, torch::Tensor comb, int64_t m_cap) {
    int M = res_out.size(0);
    auto s = at::cuda::getCurrentCUDAStream().stream();
    int gy = (M + int(m_cap) - 1) / int(m_cap);
    if (m_cap == 16) { k_pure_mmac_80<1><<<dim3(80, gy), 256, 0, s>>>(res_out.data_ptr<BF16>(), fn_pk80.data_ptr<float>(), part_out.data_ptr<float>(), M); }
    else { k_pure_mmac_80<2><<<dim3(80, gy), 256, 0, s>>>(res_out.data_ptr<BF16>(), fn_pk80.data_ptr<float>(), part_out.data_ptr<float>(), M); }
    k_sinkhorn_80<<<M, 256, 0, s>>>(part_out.data_ptr<float>(), sq_part.data_ptr<float>(), scale.data_ptr<float>(), base.data_ptr<float>(), pre.data_ptr<float>(), post.data_ptr<float>(), comb.data_ptr<float>(), M, 1e-20f, 1e-6f, 2.0f, 20);
}
void run_norm(torch::Tensor layer, torch::Tensor norm_w, torch::Tensor y_out, torch::Tensor q_out, torch::Tensor q_scales) {
    k_rms_int8<<<layer.size(0), 640, 0, at::cuda::getCurrentCUDAStream().stream()>>>(
        layer.data_ptr<BF16>(), norm_w.data_ptr<BF16>(), y_out.data_ptr<BF16>(), q_out.data_ptr<int8_t>(), q_scales.data_ptr<float>(), 1e-6f);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run_post", &run_post);
    m.def("run_mmac_sink", &run_mmac_sink);
    m.def("run_norm", &run_norm);
}
'''

mod = load_inline("proto_mhc_fast_v4", cpp_sources="", cuda_sources=SRC, extra_cuda_cflags=["-O3"], verbose=False)
aux_stream = torch.cuda.Stream(device=dev)

def run_2stream(res, fn_pk80, s, b, prev, xa, xb, post_in, comb_in, nw, m_cap=32):
    M = res.size(0)
    ro = torch.empty_like(res); li = torch.empty((M, 5120), dtype=torch.bfloat16, device=dev)
    sqp = torch.empty((M, 2), dtype=torch.float32, device=dev)
    po = torch.empty((80, M, 24), dtype=torch.float32, device=dev)
    yo = torch.empty((M, 5120), dtype=torch.bfloat16, device=dev)
    qo = torch.empty((M, 5120), dtype=torch.int8, device=dev)
    qs = torch.empty((M, 1), dtype=torch.float32, device=dev)
    preo = torch.empty((M, 4), dtype=torch.float32, device=dev)
    posto = torch.empty((M, 4, 1), dtype=torch.float32, device=dev)
    combo = torch.empty((M, 4, 4), dtype=torch.float32, device=dev)
    cur = torch.cuda.current_stream(dev)
    mod.run_post(res, prev, xa, xb, post_in, comb_in, ro, li, sqp)
    ev1 = cur.record_event()
    with torch.cuda.stream(aux_stream):
        aux_stream.wait_event(ev1)
        mod.run_norm(li, nw, yo, qo, qs)
        ev2 = aux_stream.record_event()
    mod.run_mmac_sink(ro, fn_pk80, po, sqp, s, b, preo, posto, combo, m_cap)
    cur.wait_event(ev2)
    return ro, posto, combo, yo, preo, qo, qs

def pack_fn_80(fn):
    fn_pad = torch.zeros((32, 20480), dtype=torch.float32, device=fn.device)
    fn_pad[:24] = fn
    return fn_pad.view(2, 16, 4, 80, 8, 4, 2).permute(3, 2, 4, 0, 5, 1, 6).contiguous()

fns = [torch.randn((24, 20480), dtype=torch.float32, device=dev) * 0.02 for _ in range(8)]
fns80 = [pack_fn_80(f) for f in fns]
scales = [torch.randn((3,), dtype=torch.float32, device=dev) * 0.1 for _ in range(8)]
bases = [torch.randn((24,), dtype=torch.float32, device=dev) * 0.1 for _ in range(8)]
nws = [torch.randn((5120,), dtype=torch.bfloat16, device=dev) for _ in range(8)]

for m in [6, 24, 30, 48]:
    res = torch.randn((m, 4, 5120), dtype=torch.bfloat16, device=dev)
    xa = torch.randn((m, 5120), dtype=torch.bfloat16, device=dev)
    xb = torch.randn((m, 5120), dtype=torch.bfloat16, device=dev)
    post_in = torch.rand((m, 4, 1), dtype=torch.float32, device=dev)
    comb_in = torch.rand((m, 4, 4), dtype=torch.float32, device=dev) * 0.25
    prev = torch.rand((m, 4), dtype=torch.float32, device=dev) * 0.25
    ref = mb.boundary_with_norm(res, fns[0], scales[0], bases[0], prev, xa, post_in, comb_in, x_add=xb, norm_weight=nws[0], norm_eps=1e-6, emit_int8=True)
    out = run_2stream(res, fns80[0], scales[0], bases[0], prev, xa, xb, post_in, comb_in, nws[0])
    ok = all(torch.equal(out[a].view(torch.uint8) if a!=5 else out[5], ref[a].view(torch.uint8) if a!=5 else ref[5]) for a in [0,3,5,6])
    hc = max((out[1]-ref[1]).abs().max().item(), (out[2]-ref[2]).abs().max().item(), (out[4]-ref[4]).abs().max().item())
    assert ok and hc <= 3.6e-7, f"M={m} FAIL ok={ok} hc={hc}"
print("2-STREAM PARITY ALL PASS!")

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

for f in fns: mb._pack_fn(f, 32)
for m in [6, 12, 24, 30, 48, 64]:
    ress = [torch.randn((m, 4, 5120), dtype=torch.bfloat16, device=dev) for _ in range(8)]
    xas = [torch.randn((m, 5120), dtype=torch.bfloat16, device=dev) for _ in range(8)]
    xbs = [torch.randn((m, 5120), dtype=torch.bfloat16, device=dev) for _ in range(8)]
    posts = [torch.rand((m, 4, 1), dtype=torch.float32, device=dev) for _ in range(8)]
    combs = [torch.rand((m, 4, 4), dtype=torch.float32, device=dev) * 0.25 for _ in range(8)]
    prevs = [torch.rand((m, 4), dtype=torch.float32, device=dev) * 0.25 for _ in range(8)]
    idx = [0, 0, 0]
    tb = bench_graph(lambda: mb.boundary_with_norm(ress[idx[0]&7], fns[idx[0]&7], scales[idx[0]&7], bases[idx[0]&7], prevs[idx[0]&7], xas[idx[0]&7], posts[idx[0]&7], combs[idx[0]&7], x_add=xbs[idx[0]&7], norm_weight=nws[idx[0]&7], norm_eps=1e-6, emit_int8=True) or idx.__setitem__(0, idx[0]+1))
    t2s_32 = bench_graph(lambda: run_2stream(ress[idx[1]&7], fns80[idx[1]&7], scales[idx[1]&7], bases[idx[1]&7], prevs[idx[1]&7], xas[idx[1]&7], xbs[idx[1]&7], posts[idx[1]&7], combs[idx[1]&7], nws[idx[1]&7], 32) or idx.__setitem__(1, idx[1]+1))
    t2s_16 = bench_graph(lambda: run_2stream(ress[idx[2]&7], fns80[idx[2]&7], scales[idx[2]&7], bases[idx[2]&7], prevs[idx[2]&7], xas[idx[2]&7], xbs[idx[2]&7], posts[idx[2]&7], combs[idx[2]&7], nws[idx[2]&7], 16) or idx.__setitem__(2, idx[2]+1))
    print(f"M={m:3d}: Base={tb:5.2f} | 2S_cap32={t2s_32:5.2f}({t2s_32*79/1000:.2f}ms) | 2S_cap16={t2s_16:5.2f}({t2s_16*79/1000:.2f}ms)")
