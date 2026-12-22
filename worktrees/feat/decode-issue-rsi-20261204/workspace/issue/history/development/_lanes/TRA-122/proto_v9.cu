#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPGuard.h>
#include <cstdint>
#include <cmath>

using bhalf_t = __hip_bfloat16;
template <typename T, int N>
using vec_t = __attribute__((__vector_size__(N * sizeof(T)))) T;
using i32x4 = vec_t<int32_t, 4>;
using u32x4 = vec_t<uint32_t, 4>;
using u32x2 = vec_t<uint32_t, 2>;
using f32x4 = vec_t<float, 4>;
using i8x8  = vec_t<int8_t, 8>;
using u16x8 = vec_t<uint16_t, 8>;

__device__ __forceinline__ u32x4 make_rsrc_u(const void* ptr) {
    uint64_t p = reinterpret_cast<uint64_t>(ptr);
    u32x4 r;
    r[0] = __builtin_hcu_readfirstlane(static_cast<uint32_t>(p));
    r[1] = __builtin_hcu_readfirstlane(static_cast<uint32_t>(p >> 32)) + 0x00800000u;
    r[2] = 0x80000000u;
    r[3] = 0x00020000u;
    return r;
}
template <bool SLC>
__device__ __forceinline__ void bload_x4(u32x4& dst, u32x4 rsrc, int s_off, int v_off) {
    if constexpr (SLC) asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0 slc\n" : "=v"(dst) : "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
    else               asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0\n"     : "=v"(dst) : "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
}
__device__ __forceinline__ void bload_x4_glc(u32x4& dst, u32x4 rsrc, int s_off, int v_off) {
    asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0 glc\n" : "=v"(dst) : "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
}
template <bool SLC>
__device__ __forceinline__ void bstore_x4(u32x4 val, u32x4 rsrc, int s_off, int v_off) {
    if constexpr (SLC) asm volatile("buffer_store_dwordx4 %0, %1, %2, %3 offen offset:0 slc\n" : : "v"(val), "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
    else               asm volatile("buffer_store_dwordx4 %0, %1, %2, %3 offen offset:0\n"     : : "v"(val), "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
}
template <bool SLC>
__device__ __forceinline__ void bstore_x2(u32x2 val, u32x4 rsrc, int s_off, int v_off) {
    if constexpr (SLC) asm volatile("buffer_store_dwordx2 %0, %1, %2, %3 offen offset:0 slc\n" : : "v"(val), "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
    else               asm volatile("buffer_store_dwordx2 %0, %1, %2, %3 offen offset:0\n"     : : "v"(val), "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
}
__device__ __forceinline__ void bload_x1_lds(void* lds_ptr, u32x4 rsrc, int s_off, int v_off) {
    int m0_val = __builtin_hcu_readfirstlane(static_cast<int>(reinterpret_cast<uintptr_t>(lds_ptr)));
    asm volatile("s_mov_b32 m0, %0\n\t" "buffer_load_dword %1, %2, %3 offen offset:0 lds\n" : : "s"(m0_val), "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
}
#define WVM(X) do { __builtin_hcu_sched_barrier(0); asm volatile("s_waitcnt vmcnt(" #X ")\n\t" ::: "memory"); __builtin_hcu_sched_barrier(0); } while(0)
#define WLGKM(X) do { __builtin_hcu_sched_barrier(0); asm volatile("s_waitcnt lgkmcnt(" #X ")\n\t" ::: "memory"); __builtin_hcu_sched_barrier(0); } while(0)

__device__ __forceinline__ void unpack_mmac(const u32x4& a_raw, const u32x4& b_raw, i32x4& c0, i32x4& c1) {
    union { uint32_t u[2]; i8x8 v; } av0, av1, bv;
    av0.u[0] = a_raw[0]; av0.u[1] = a_raw[1]; av1.u[0] = a_raw[2]; av1.u[1] = a_raw[3];
    { uint32_t pv = b_raw[0]; bv.u[0] = pv & 0xf0f0f0f0u; bv.u[1] = (pv << 4) & 0xf0f0f0f0u; c0 = __builtin_hcu_mmac_i32_16x16x32_i8(av0.v, bv.v, c0); }
    { uint32_t pv = b_raw[1]; bv.u[0] = pv & 0xf0f0f0f0u; bv.u[1] = (pv << 4) & 0xf0f0f0f0u; c0 = __builtin_hcu_mmac_i32_16x16x32_i8(av1.v, bv.v, c0); }
    { uint32_t pv = b_raw[2]; bv.u[0] = pv & 0xf0f0f0f0u; bv.u[1] = (pv << 4) & 0xf0f0f0f0u; c1 = __builtin_hcu_mmac_i32_16x16x32_i8(av0.v, bv.v, c1); }
    { uint32_t pv = b_raw[3]; bv.u[0] = pv & 0xf0f0f0f0u; bv.u[1] = (pv << 4) & 0xf0f0f0f0u; c1 = __builtin_hcu_mmac_i32_16x16x32_i8(av1.v, bv.v, c1); }
}
__device__ __forceinline__ float bf16_round_f32(float x) { uint16_t b; asm volatile("v_cvt_bf16_f32 %0, %1\n\t" : "=v"(b) : "v"(x)); return __uint_as_float(static_cast<uint32_t>(b) << 16); }
__device__ __forceinline__ uint16_t f32_to_bf16_u16(float x) { uint16_t b; asm volatile("v_cvt_bf16_f32 %0, %1\n\t" : "=v"(b) : "v"(x)); return b; }
__device__ __forceinline__ float bf16_u16_to_f32(uint16_t b) { return __uint_as_float(static_cast<uint32_t>(b) << 16); }
__device__ __forceinline__ float rne_f32(float x) { float r; asm volatile("v_rndne_f32 %0, %1\n\t" : "=v"(r) : "v"(x)); return r; }
__device__ __forceinline__ uint16_t clamped_silu_mul_bf16_u16(float gate_f32, float up_f32, float limit) {
    float g = fminf(bf16_round_f32(gate_f32), limit);
    float u = fminf(fmaxf(bf16_round_f32(up_f32), -limit), limit);
    float act = bf16_round_f32(__fdiv_rn(g, 1.0f + __builtin_amdgcn_exp2f(-g * 1.4426950408889634f)));
    return f32_to_bf16_u16(act * u);
}
__device__ __forceinline__ u32x2 pack_8bf16_to_i8(const u32x4& raw, float inv) {
    uint32_t lo32 = 0, hi32 = 0;
    #pragma unroll
    for (int w = 0; w < 2; ++w) {
        int8_t qa = static_cast<int8_t>(fminf(fmaxf(rne_f32(bf16_u16_to_f32(raw[w] & 0xFFFFu) * inv), -128.0f), 127.0f));
        int8_t qb = static_cast<int8_t>(fminf(fmaxf(rne_f32(bf16_u16_to_f32(raw[w] >> 16) * inv), -128.0f), 127.0f));
        lo32 |= (static_cast<uint32_t>(static_cast<uint8_t>(qa)) << (w * 16));
        lo32 |= (static_cast<uint32_t>(static_cast<uint8_t>(qb)) << (w * 16 + 8));
    }
    #pragma unroll
    for (int w = 0; w < 2; ++w) {
        int8_t qa = static_cast<int8_t>(fminf(fmaxf(rne_f32(bf16_u16_to_f32(raw[w+2] & 0xFFFFu) * inv), -128.0f), 127.0f));
        int8_t qb = static_cast<int8_t>(fminf(fmaxf(rne_f32(bf16_u16_to_f32(raw[w+2] >> 16) * inv), -128.0f), 127.0f));
        hi32 |= (static_cast<uint32_t>(static_cast<uint8_t>(qa)) << (w * 16));
        hi32 |= (static_cast<uint32_t>(static_cast<uint8_t>(qb)) << (w * 16 + 8));
    }
    u32x2 out; out[0] = lo32; out[1] = hi32;
    return out;
}

template <int BM>
__device__ __forceinline__ void compute_prefix_lds(
    const int32_t* __restrict__ masked_m, int* s_masked_m, int* s_prefix, int experts, int n_blocks, int tid)
{
    if (tid < experts) s_masked_m[tid] = masked_m[tid];
    __syncthreads();
    if (experts <= 64) {
        if (tid < 64) {
            int vm = (tid < experts) ? s_masked_m[tid] : 0;
            int val = (vm > 0) ? (((vm + BM - 1) / BM) * n_blocks) : 0;
            int incl = val;
            #pragma unroll
            for (int d = 1; d < 64; d <<= 1) { int n = __shfl_up(incl, d, 64); if (tid >= d) incl += n; }
            if (tid < experts) s_prefix[tid] = incl - val;
            if (tid == experts - 1) s_prefix[experts] = incl;
        }
    } else if (tid == 0) {
        int acc = 0;
        for (int e = 0; e < experts; ++e) {
            s_prefix[e] = acc;
            int vm = s_masked_m[e];
            acc += (vm > 0) ? (((vm + BM - 1) / BM) * n_blocks) : 0;
        }
        s_prefix[experts] = acc;
    }
    __syncthreads();
}

// =========================================================================
// 1. ULTRA-FAST 4-WARP (256 threads) CLAMPED SILU-MUL-INT8 QUANT (NO PREFIX SUM!)
// Grid: (E, row_stride) — idle rows exit immediately in 1 instruction!
// Exact 2048 + 256 split, 4 warps = 1 warp/SIMD!
// =========================================================================
__global__ void __launch_bounds__(256, 4)
fast_cq_4w_kernel(
    const bhalf_t* __restrict__ gateup,
    int8_t* __restrict__ mid_i8,
    float* __restrict__ mid_scale,
    const int32_t* __restrict__ masked_m,
    uint32_t size_m,
    float clamp_limit)
{
    const int e = blockIdx.x;
    const int end = min(max(masked_m[e], 0), static_cast<int>(size_m));
    int row = blockIdx.y;
    if (row >= end) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 6;
    const int lane_id = tid & 63;
    const bool has_tail = (tid < 32);
    __shared__ float s_wmax[4];

    for (; row < end; row += gridDim.y) {
        const uint64_t row_idx = static_cast<uint64_t>(e) * size_m + row;
        const bhalf_t* row_ptr = gateup + row_idx * 4608;
        const u32x4 rsrc_g = make_rsrc_u(row_ptr);
        const u32x4 rsrc_u = make_rsrc_u(row_ptr + 2304);

        u32x4 g0, u0, g1, u1;
        bload_x4<true>(g0, rsrc_g, 0, tid * 16);
        bload_x4<true>(u0, rsrc_u, 0, tid * 16);
        if (has_tail) {
            bload_x4<true>(g1, rsrc_g, 0, (tid + 256) * 16);
            bload_x4<true>(u1, rsrc_u, 0, (tid + 256) * 16);
        }
        WVM(0);

        float v0[8], v1[8];
        float amax = 0.0f;
        auto proc = [&](const u32x4& gv, const u32x4& uv, float (&out8)[8]) __attribute__((always_inline)) {
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                float gl = fminf(bf16_u16_to_f32(gv[w] & 0xFFFFu), clamp_limit);
                float ul = fminf(fmaxf(bf16_u16_to_f32(uv[w] & 0xFFFFu), -clamp_limit), clamp_limit);
                float vl = bf16_round_f32(bf16_round_f32(__fdiv_rn(gl, 1.0f + __builtin_amdgcn_exp2f(-gl * 1.4426950408889634f))) * ul);
                out8[w * 2] = vl; amax = fmaxf(amax, fabsf(vl));
                float gh = fminf(bf16_u16_to_f32(gv[w] >> 16), clamp_limit);
                float uh = fminf(fmaxf(bf16_u16_to_f32(uv[w] >> 16), -clamp_limit), clamp_limit);
                float vh = bf16_round_f32(bf16_round_f32(__fdiv_rn(gh, 1.0f + __builtin_amdgcn_exp2f(-gh * 1.4426950408889634f))) * uh);
                out8[w * 2 + 1] = vh; amax = fmaxf(amax, fabsf(vh));
            }
        };
        proc(g0, u0, v0);
        if (has_tail) proc(g1, u1, v1);

        #pragma unroll
        for (int d = 32; d >= 1; d >>= 1) amax = fmaxf(amax, __shfl_xor(amax, d, 64));
        if (lane_id == 0) s_wmax[warp_id] = amax;
        __syncthreads();
        float row_amax = fmaxf(fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3])), 1.0e-10f);
        if (tid == 0) mid_scale[row_idx] = __fdiv_rn(row_amax, 127.0f);
        const float inv = __fdiv_rn(127.0f, row_amax);
        const u32x4 rsrc_q = make_rsrc_u(mid_i8 + row_idx * 2304);
        auto qst = [&](const float (&vals)[8], int vi) __attribute__((always_inline)) {
            uint32_t lo32 = 0, hi32 = 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int8_t q0 = static_cast<int8_t>(fminf(fmaxf(rne_f32(vals[i] * inv), -128.0f), 127.0f));
                int8_t q1 = static_cast<int8_t>(fminf(fmaxf(rne_f32(vals[i + 4] * inv), -128.0f), 127.0f));
                lo32 |= (static_cast<uint32_t>(static_cast<uint8_t>(q0)) << (i * 8));
                hi32 |= (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << (i * 8));
            }
            u32x2 pq; pq[0] = lo32; pq[1] = hi32;
            bstore_x2<false>(pq, rsrc_q, 0, vi * 8);
        };
        qst(v0, tid);
        if (has_tail) qst(v1, tid + 256);
    }
}

// =========================================================================
// 2. TINY PURE-QUANT KERNEL (NO SiLU, NO exp2f, NO reduction! Reads ws_act + row_amax -> mid_i8 + mid_scale + resets row_amax!)
// Grid: (E, row_stride), 256 threads (4 warps) -> ~3 us!
// =========================================================================
__global__ void __launch_bounds__(256, 4)
fast_quant_only_2304_kernel(
    const bhalf_t* __restrict__ ws_act,
    uint32_t* __restrict__ row_amax_u32,
    int8_t* __restrict__ mid_i8,
    float* __restrict__ mid_scale,
    const int32_t* __restrict__ masked_m,
    uint32_t size_m)
{
    const int e = blockIdx.x;
    const int end = min(max(masked_m[e], 0), static_cast<int>(size_m));
    int row = blockIdx.y;
    if (row >= end) return;
    const int tid = threadIdx.x;
    const bool has_tail = (tid < 32);
    __shared__ float s_inv;

    for (; row < end; row += gridDim.y) {
        const uint64_t row_idx = static_cast<uint64_t>(e) * size_m + row;
        if (tid == 0) {
            uint32_t abits = row_amax_u32[row_idx];
            row_amax_u32[row_idx] = 0u;
            float row_amax = fmaxf(__uint_as_float(abits), 1.0e-10f);
            mid_scale[row_idx] = __fdiv_rn(row_amax, 127.0f);
            s_inv = __fdiv_rn(127.0f, row_amax);
        }
        const u32x4 rsrc_a = make_rsrc_u(ws_act + row_idx * 2304);
        const u32x4 rsrc_q = make_rsrc_u(mid_i8 + row_idx * 2304);
        u32x4 a0, a1;
        bload_x4<true>(a0, rsrc_a, 0, tid * 16);
        if (has_tail) bload_x4<true>(a1, rsrc_a, 0, (tid + 256) * 16);
        __syncthreads();
        const float inv = s_inv;
        WVM(0);
        bstore_x2<false>(pack_8bf16_to_i8(a0, inv), rsrc_q, 0, tid * 8);
        if (has_tail) bstore_x2<false>(pack_8bf16_to_i8(a1, inv), rsrc_q, 0, (tid + 256) * 8);
    }
}

// 1-warp (64 threads) per row quant_only: 4 rows per 256-thread CTA -> 4x fewer blocks!
__global__ void __launch_bounds__(256, 4)
fast_quant_only_1w_kernel(
    const bhalf_t* __restrict__ ws_act,
    uint32_t* __restrict__ row_amax_u32,
    int8_t* __restrict__ mid_i8,
    float* __restrict__ mid_scale,
    const int32_t* __restrict__ masked_m,
    uint32_t size_m)
{
    const int e = blockIdx.x;
    const int end = min(max(masked_m[e], 0), static_cast<int>(size_m));
    const int warp_id = threadIdx.x >> 6;
    const int lane_id = threadIdx.x & 63;
    int row = blockIdx.y * 4 + warp_id;
    if (row >= end) return;
    const int row_stride = gridDim.y * 4;
    const bool has4 = (lane_id < 32);

    for (; row < end; row += row_stride) {
        const uint64_t row_idx = static_cast<uint64_t>(e) * size_m + row;
        float inv = 0.0f;
        if (lane_id == 0) {
            uint32_t abits = row_amax_u32[row_idx];
            row_amax_u32[row_idx] = 0u;
            float row_amax = fmaxf(__uint_as_float(abits), 1.0e-10f);
            mid_scale[row_idx] = __fdiv_rn(row_amax, 127.0f);
            inv = __fdiv_rn(127.0f, row_amax);
        }
        inv = __shfl(inv, 0, 64);
        const u32x4 rsrc_a = make_rsrc_u(ws_act + row_idx * 2304);
        const u32x4 rsrc_q = make_rsrc_u(mid_i8 + row_idx * 2304);
        u32x4 a0, a1, a2, a3, a4;
        bload_x4<true>(a0, rsrc_a, 0, (lane_id + 0)   * 16);
        bload_x4<true>(a1, rsrc_a, 0, (lane_id + 64)  * 16);
        bload_x4<true>(a2, rsrc_a, 0, (lane_id + 128) * 16);
        bload_x4<true>(a3, rsrc_a, 0, (lane_id + 192) * 16);
        if (has4) bload_x4<true>(a4, rsrc_a, 0, (lane_id + 256) * 16);
        WVM(0);
        bstore_x2<false>(pack_8bf16_to_i8(a0, inv), rsrc_q, 0, (lane_id + 0)   * 8);
        bstore_x2<false>(pack_8bf16_to_i8(a1, inv), rsrc_q, 0, (lane_id + 64)  * 8);
        bstore_x2<false>(pack_8bf16_to_i8(a2, inv), rsrc_q, 0, (lane_id + 128) * 8);
        bstore_x2<false>(pack_8bf16_to_i8(a3, inv), rsrc_q, 0, (lane_id + 192) * 8);
        if (has4) bstore_x2<false>(pack_8bf16_to_i8(a4, inv), rsrc_q, 0, (lane_id + 256) * 8);
    }
}

// =========================================================================
// 3. FUSED W13 (BM16, 8W, N_LOOP=2) WITH REBIRTH BARRIER -> <= 58 VGPRs!
//    DO_QUANT=true:  single-kernel fused (emits mid_i8 & mid_scale directly!)
//    DO_QUANT=false: fused W13+SiLU+Clamp+amax (emits ws_act + row_amax for tiny fast_quant_only!)
// =========================================================================
struct EpiArgsV9 {
    bhalf_t* ws_act;
    int8_t* mid_i8;
    float* mid_scale;
    const float* input_scale;
    const float* weight_scale;
    uint32_t* row_amax_u32;
    int32_t* tile_done;
    float clamp_limit;
};

template <bool DO_QUANT, bool ADAPT32_4W>
__global__ void __launch_bounds__(ADAPT32_4W ? 256 : 512, ADAPT32_4W ? 3 : 2)
fused_w13_v9_kernel(
    const int8_t* __restrict__ input,
    const int8_t* __restrict__ qweight,
    const int32_t* __restrict__ masked_m,
    uint32_t size_m, uint32_t size_n, uint32_t size_k, uint32_t experts,
    EpiArgsV9 epi)
{
    constexpr int BM = ADAPT32_4W ? 32 : 16;
    constexpr int WARPS = ADAPT32_4W ? 4 : 8;
    constexpr int BLOCK_N = WARPS * 32; // 128 (4W) or 256 (8W)

    const int tid = threadIdx.x;
    int warp_id = __builtin_hcu_readfirstlane(tid >> 6);
    int lane_id = tid & 63;
    int row_id  = lane_id & 15;
    int col_id  = lane_id >> 4;
    const int gw = (WARPS == 8) ? (warp_id & 3) : warp_id;
    const int st_w = warp_id >> 2;

    const int n_half     = static_cast<int>(size_n) >> 1;
    const int n_blocks   = n_half / BLOCK_N; // 18 (4W) or 9 (8W)
    const int k_steps    = static_cast<int>(size_k) >> 6;
    const int k_stride_b = 32 * static_cast<int>(size_n);
    const int n_stride_b = n_half * 32;

    __shared__ alignas(16) int8_t s_a_lds[2][BM * 128];
    __shared__ int s_masked_m[256];
    __shared__ int s_prefix[257];
    __shared__ float s_amax[BM][WARPS];
    __shared__ float s_inv[BM];
    __shared__ int s_is_last;

    compute_prefix_lds<BM>(masked_m, s_masked_m, s_prefix, static_cast<int>(experts), n_blocks, tid);
    const int total_tasks = __builtin_hcu_readfirstlane(s_prefix[experts]);

    int scan_e = 0;
    const int v_off_b = warp_id * 1024 + row_id * 16 + col_id * 256;

    for (int task = blockIdx.x; task < total_tasks; task += gridDim.x) {
        while (scan_e + 1 < static_cast<int>(experts) && s_prefix[scan_e + 1] <= task) scan_e++;
        int expert_id = __builtin_hcu_readfirstlane(scan_e);
        int valid_m   = __builtin_hcu_readfirstlane(s_masked_m[expert_id]);
        int local_tile = task - s_prefix[expert_id];
        int block_in_expert = __builtin_hcu_readfirstlane(local_tile / n_blocks);
        int bidy = __builtin_hcu_readfirstlane(local_tile - block_in_expert * n_blocks);
        int block_m_base = block_in_expert * BM;
        const int active_rows = min(BM, valid_m - block_m_base);

        const u32x4 rsrc_a = make_rsrc_u(input + static_cast<uint64_t>(expert_id) * size_m * size_k);
        const uint64_t ep_col = static_cast<uint64_t>(bidy) * BLOCK_N;
        const uint64_t b_base = (static_cast<uint64_t>(size_n) * (size_k >> 1)) * expert_id + ep_col * 32;
        const u32x4 rsrc_b = make_rsrc_u(qweight + b_base);

        i32x4 C00 = {0,0,0,0}, C10 = {0,0,0,0}, C01 = {0,0,0,0}, C11 = {0,0,0,0};
        i32x4 D00 = {0,0,0,0}, D10 = {0,0,0,0}, D01 = {0,0,0,0}, D11 = {0,0,0,0};
        const int has_mt1 = ADAPT32_4W ? __builtin_hcu_readfirstlane((valid_m > block_m_base + 16) ? 1 : 0) : 0;

        int r0 = block_m_base + gw * 4 + col_id;
        int v_off_a0 = ((r0 < valid_m) ? r0 : block_m_base) * static_cast<int>(size_k) + row_id * 4;
        int r1 = block_m_base + 16 + gw * 4 + col_id;
        int v_off_a1 = ((r1 < valid_m) ? r1 : block_m_base) * static_cast<int>(size_k) + row_id * 4;

        u32x4 a_reg, b00, b01, b10, b11;
        int a_off = 0, b_off = 0;
        const int k_128 = k_steps >> 1;
        auto load_b = [&](u32x4& x0, u32x4& x1) __attribute__((always_inline)) {
            bload_x4<true>(x0, rsrc_b, b_off, v_off_b);
            bload_x4<true>(x1, rsrc_b, b_off + n_stride_b, v_off_b);
            b_off += k_stride_b;
        };

        if constexpr (!ADAPT32_4W) {
            bload_x1_lds(&s_a_lds[0][st_w * 1024 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a0); a_off += 128;
            load_b(b00, b01); load_b(b10, b11);
            WVM(4); __syncthreads();
            auto do_k = [&](int cb, int nb, bool pn) __attribute__((always_inline)) {
                a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][row_id * 64 + col_id * 16]);
                if (pn) { bload_x1_lds(&s_a_lds[nb][st_w * 1024 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a0); a_off += 128; WVM(3); } else { WVM(2); }
                WLGKM(0); unpack_mmac(a_reg, b00, C00, C10); unpack_mmac(a_reg, b01, C01, C11);
                a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][1024 + row_id * 64 + col_id * 16]);
                if (pn) { load_b(b00, b01); WVM(3); } else { WVM(0); }
                WLGKM(0); unpack_mmac(a_reg, b10, C00, C10); unpack_mmac(a_reg, b11, C01, C11);
                if (pn) { load_b(b10, b11); WVM(4); __syncthreads(); }
            };
            #pragma unroll 1
            for (int k = 0; k < k_128 - 2; k += 2) { do_k(0, 1, true); do_k(1, 0, true); }
            do_k(0, 1, true); do_k(1, 0, false);
        } else {
            if (!has_mt1) {
                bload_x1_lds(&s_a_lds[0][0    + gw * 256], rsrc_a, a_off + 0,  v_off_a0);
                bload_x1_lds(&s_a_lds[0][2048 + gw * 256], rsrc_a, a_off + 64, v_off_a0); a_off += 128;
                load_b(b00, b01); load_b(b10, b11);
                WVM(4); __syncthreads();
                auto do_k1 = [&](int cb, int nb, bool pn) __attribute__((always_inline)) {
                    a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][row_id * 64 + col_id * 16]);
                    if (pn) {
                        bload_x1_lds(&s_a_lds[nb][0    + gw * 256], rsrc_a, a_off + 0,  v_off_a0);
                        bload_x1_lds(&s_a_lds[nb][2048 + gw * 256], rsrc_a, a_off + 64, v_off_a0);
                        a_off += 128; WVM(4);
                    } else { WVM(2); }
                    WLGKM(0); unpack_mmac(a_reg, b00, C00, C10); unpack_mmac(a_reg, b01, C01, C11);
                    a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][2048 + row_id * 64 + col_id * 16]);
                    if (pn) { load_b(b00, b01); WVM(4); } else { WVM(0); }
                    WLGKM(0); unpack_mmac(a_reg, b10, C00, C10); unpack_mmac(a_reg, b11, C01, C11);
                    if (pn) { load_b(b10, b11); WVM(4); __syncthreads(); }
                };
                #pragma unroll 1
                for (int k = 0; k < k_128 - 2; k += 2) { do_k1(0, 1, true); do_k1(1, 0, true); }
                do_k1(0, 1, true); do_k1(1, 0, false);
            } else {
                bload_x1_lds(&s_a_lds[0][0    + gw * 256], rsrc_a, a_off + 0,  v_off_a0);
                bload_x1_lds(&s_a_lds[0][1024 + gw * 256], rsrc_a, a_off + 0,  v_off_a1);
                bload_x1_lds(&s_a_lds[0][2048 + gw * 256], rsrc_a, a_off + 64, v_off_a0);
                bload_x1_lds(&s_a_lds[0][3072 + gw * 256], rsrc_a, a_off + 64, v_off_a1); a_off += 128;
                load_b(b00, b01); load_b(b10, b11);
                WVM(4); __syncthreads();
                auto do_k2 = [&](int cb, int nb, bool pn) __attribute__((always_inline)) {
                    a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][row_id * 64 + col_id * 16]);
                    if (pn) {
                        bload_x1_lds(&s_a_lds[nb][0    + gw * 256], rsrc_a, a_off + 0,  v_off_a0);
                        bload_x1_lds(&s_a_lds[nb][1024 + gw * 256], rsrc_a, a_off + 0,  v_off_a1);
                        bload_x1_lds(&s_a_lds[nb][2048 + gw * 256], rsrc_a, a_off + 64, v_off_a0);
                        bload_x1_lds(&s_a_lds[nb][3072 + gw * 256], rsrc_a, a_off + 64, v_off_a1);
                        a_off += 128; WVM(6);
                    } else { WVM(2); }
                    WLGKM(0); unpack_mmac(a_reg, b00, C00, C10); unpack_mmac(a_reg, b01, C01, C11);
                    a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][1024 + row_id * 64 + col_id * 16]);
                    WLGKM(0); unpack_mmac(a_reg, b00, D00, D10); unpack_mmac(a_reg, b01, D01, D11);
                    a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][2048 + row_id * 64 + col_id * 16]);
                    if (pn) { load_b(b00, b01); WVM(6); } else { WVM(0); }
                    WLGKM(0); unpack_mmac(a_reg, b10, C00, C10); unpack_mmac(a_reg, b11, C01, C11);
                    a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][3072 + row_id * 64 + col_id * 16]);
                    WLGKM(0); unpack_mmac(a_reg, b10, D00, D10); unpack_mmac(a_reg, b11, D01, D11);
                    if (pn) { load_b(b10, b11); WVM(4); __syncthreads(); }
                };
                #pragma unroll 1
                for (int k = 0; k < k_128 - 2; k += 2) { do_k2(0, 1, true); do_k2(1, 0, true); }
                do_k2(0, 1, true); do_k2(1, 0, false);
            }
        }

        // Rebirth barrier!
        asm volatile("" : "+v"(row_id), "+v"(col_id), "+v"(lane_id),
                          "+s"(expert_id), "+s"(bidy), "+s"(block_m_base), "+s"(valid_m) :: "memory");

        const uint64_t bs_gate_base = static_cast<uint64_t>(expert_id) * size_n + ep_col + warp_id * 32 + col_id * 8;
        f32x4 bsg0 = *reinterpret_cast<const f32x4*>(&epi.weight_scale[bs_gate_base]);
        f32x4 bsg1 = *reinterpret_cast<const f32x4*>(&epi.weight_scale[bs_gate_base + 4]);
        f32x4 bsu0 = *reinterpret_cast<const f32x4*>(&epi.weight_scale[bs_gate_base + n_half]);
        f32x4 bsu1 = *reinterpret_cast<const f32x4*>(&epi.weight_scale[bs_gate_base + n_half + 4]);
        const uint64_t act_expert_base = static_cast<uint64_t>(expert_id) * size_m * n_half;
        const u32x4 rsrc_ws = make_rsrc_u(epi.ws_act + act_expert_base + ep_col + warp_id * 32);

        auto do_epi_tile = [&](const i32x4& g0, const i32x4& g1, const i32x4& u0, const i32x4& u1, int mt_off) __attribute__((always_inline)) {
            const int row = block_m_base + mt_off + row_id;
            float lam = 0.0f;
            if (row < valid_m) {
                const float a_s = epi.input_scale[static_cast<uint64_t>(expert_id) * size_m + row];
                u16x8 packed;
                auto elem = [&](int cg, int cu, float sg, float su, int i) __attribute__((always_inline)) {
                    uint16_t v = clamped_silu_mul_bf16_u16(float(cg)*a_s*sg, float(cu)*a_s*su, epi.clamp_limit);
                    packed[i] = v; lam = fmaxf(lam, fabsf(bf16_u16_to_f32(v)));
                };
                elem(g0[0], u0[0], bsg0[0], bsu0[0], 0); elem(g1[0], u1[0], bsg0[1], bsu0[1], 1);
                elem(g0[1], u0[1], bsg0[2], bsu0[2], 2); elem(g1[1], u1[1], bsg0[3], bsu0[3], 3);
                elem(g0[2], u0[2], bsg1[0], bsu1[0], 4); elem(g1[2], u1[2], bsg1[1], bsu1[1], 5);
                elem(g0[3], u0[3], bsg1[2], bsu1[2], 6); elem(g1[3], u1[3], bsg1[3], bsu1[3], 7);
                u32x4 pv; __builtin_memcpy(&pv, &packed, 16);
                bstore_x4<true>(pv, rsrc_ws, 0, row * (n_half * 2) + col_id * 16);
            }
            lam = fmaxf(lam, __shfl_xor(lam, 16));
            lam = fmaxf(lam, __shfl_xor(lam, 32));
            if (col_id == 0) s_amax[mt_off + row_id][warp_id] = lam;
        };
        do_epi_tile(C00, C10, C01, C11, 0);
        if constexpr (ADAPT32_4W) {
            if (has_mt1) do_epi_tile(D00, D10, D01, D11, 16);
        }
        __syncthreads();

        if (tid < active_rows) {
            float m = s_amax[tid][0];
            #pragma unroll
            for (int w = 1; w < WARPS; ++w) m = fmaxf(m, s_amax[tid][w]);
            const uint64_t r_idx = static_cast<uint64_t>(expert_id) * size_m + (block_m_base + tid);
            __hip_atomic_fetch_max(&epi.row_amax_u32[r_idx], __float_as_uint(m), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }

        if constexpr (DO_QUANT) {
            WVM(0);
            __syncthreads();
            const int max_m_blocks = (static_cast<int>(size_m) + BM - 1) / BM;
            if (tid == 0) {
                const int slot_idx = expert_id * max_m_blocks + block_in_expert;
                const int old = __hip_atomic_fetch_add(&epi.tile_done[slot_idx], 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                s_is_last = (old + 1 == n_blocks) ? 1 : 0;
            }
            __syncthreads();
            if (s_is_last) {
                if (tid < active_rows) {
                    const uint64_t r_idx = static_cast<uint64_t>(expert_id) * size_m + (block_m_base + tid);
                    uint32_t abits = __hip_atomic_load(&epi.row_amax_u32[r_idx], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    __hip_atomic_store(&epi.row_amax_u32[r_idx], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    float amax = fmaxf(__uint_as_float(abits), 1.0e-10f);
                    epi.mid_scale[r_idx] = __fdiv_rn(amax, 127.0f);
                    s_inv[tid] = __fdiv_rn(127.0f, amax);
                }
                if (tid == 0) {
                    const int slot_idx = expert_id * max_m_blocks + block_in_expert;
                    __hip_atomic_store(&epi.tile_done[slot_idx], 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
                __syncthreads();
                const u32x4 rsrc_act = make_rsrc_u(epi.ws_act + act_expert_base);
                const u32x4 rsrc_q   = make_rsrc_u(epi.mid_i8 + act_expert_base);
                const int n_vec16 = n_half >> 3;
                #pragma unroll 1
                for (int lr = warp_id; lr < active_rows; lr += WARPS) {
                    const int row = block_m_base + lr;
                    const float inv = s_inv[lr];
                    const int r_off_bf16 = row * (n_half * 2);
                    const int r_off_i8   = row * n_half;
                    u32x4 q0, q1;
                    bload_x4_glc(q0, rsrc_act, r_off_bf16, (lane_id + 0)   * 16);
                    bload_x4_glc(q1, rsrc_act, r_off_bf16, (lane_id + 64)  * 16);
                    WVM(0);
                    bstore_x2<false>(pack_8bf16_to_i8(q0, inv), rsrc_q, r_off_i8, (lane_id + 0)   * 8);
                    bstore_x2<false>(pack_8bf16_to_i8(q1, inv), rsrc_q, r_off_i8, (lane_id + 64)  * 8);
                    bload_x4_glc(q0, rsrc_act, r_off_bf16, (lane_id + 128) * 16);
                    bload_x4_glc(q1, rsrc_act, r_off_bf16, (lane_id + 192) * 16);
                    WVM(0);
                    bstore_x2<false>(pack_8bf16_to_i8(q0, inv), rsrc_q, r_off_i8, (lane_id + 128) * 8);
                    bstore_x2<false>(pack_8bf16_to_i8(q1, inv), rsrc_q, r_off_i8, (lane_id + 192) * 8);
                    if (lane_id + 256 < n_vec16) {
                        bload_x4_glc(q0, rsrc_act, r_off_bf16, (lane_id + 256) * 16);
                        WVM(0);
                        bstore_x2<false>(pack_8bf16_to_i8(q0, inv), rsrc_q, r_off_i8, (lane_id + 256) * 8);
                    }
                }
            }
        }
    }
}

void run_v9(torch::Tensor a, torch::Tensor w, torch::Tensor ws, torch::Tensor mi, torch::Tensor ms,
            torch::Tensor as, torch::Tensor bs, torch::Tensor mm, torch::Tensor ra, torch::Tensor td,
            int cfg_id, int grid) {
    const c10::cuda::OptionalCUDAGuard g(device_of(a));
    auto s = at::hip::getCurrentHIPStream();
    uint32_t E = a.size(0), M = a.size(1), K = a.size(2), N = bs.size(1);
    EpiArgsV9 epi{reinterpret_cast<bhalf_t*>(ws.data_ptr()), mi.data_ptr<int8_t>(), ms.data_ptr<float>(),
                  as.data_ptr<float>(), bs.data_ptr<float>(),
                  reinterpret_cast<uint32_t*>(ra.data_ptr<int32_t>()), td.data_ptr<int32_t>(), 10.0f};
    switch (cfg_id) {
        case 0: fused_w13_v9_kernel<true,  false><<<dim3(grid,1,1), dim3(512,1,1), 0, s>>>(a.data_ptr<int8_t>(), w.data_ptr<int8_t>(), mm.data_ptr<int32_t>(), M, N, K, E, epi); break;
        case 1: fused_w13_v9_kernel<false, false><<<dim3(grid,1,1), dim3(512,1,1), 0, s>>>(a.data_ptr<int8_t>(), w.data_ptr<int8_t>(), mm.data_ptr<int32_t>(), M, N, K, E, epi); break;
        case 2: fused_w13_v9_kernel<true,  true> <<<dim3(grid,1,1), dim3(256,1,1), 0, s>>>(a.data_ptr<int8_t>(), w.data_ptr<int8_t>(), mm.data_ptr<int32_t>(), M, N, K, E, epi); break;
        case 3: fused_w13_v9_kernel<false, true> <<<dim3(grid,1,1), dim3(256,1,1), 0, s>>>(a.data_ptr<int8_t>(), w.data_ptr<int8_t>(), mm.data_ptr<int32_t>(), M, N, K, E, epi); break;
    }
}

void run_fast_cq_4w(torch::Tensor gateup, torch::Tensor mi, torch::Tensor ms, torch::Tensor mm, int row_stride) {
    const c10::cuda::OptionalCUDAGuard g(device_of(gateup));
    auto s = at::hip::getCurrentHIPStream();
    uint32_t E = gateup.size(0), M = gateup.size(1);
    fast_cq_4w_kernel<<<dim3(E, row_stride, 1), dim3(256, 1, 1), 0, s>>>(
        reinterpret_cast<const bhalf_t*>(gateup.data_ptr()), mi.data_ptr<int8_t>(), ms.data_ptr<float>(),
        mm.data_ptr<int32_t>(), M, 10.0f);
}

void run_quant_only(torch::Tensor ws_act, torch::Tensor ra, torch::Tensor mi, torch::Tensor ms, torch::Tensor mm, int row_stride, bool one_warp) {
    const c10::cuda::OptionalCUDAGuard g(device_of(ws_act));
    auto s = at::hip::getCurrentHIPStream();
    uint32_t E = ws_act.size(0), M = ws_act.size(1);
    if (one_warp) {
        int gy = (row_stride + 3) / 4;
        fast_quant_only_1w_kernel<<<dim3(E, gy, 1), dim3(256, 1, 1), 0, s>>>(
            reinterpret_cast<const bhalf_t*>(ws_act.data_ptr()), reinterpret_cast<uint32_t*>(ra.data_ptr<int32_t>()),
            mi.data_ptr<int8_t>(), ms.data_ptr<float>(), mm.data_ptr<int32_t>(), M);
    } else {
        fast_quant_only_2304_kernel<<<dim3(E, row_stride, 1), dim3(256, 1, 1), 0, s>>>(
            reinterpret_cast<const bhalf_t*>(ws_act.data_ptr()), reinterpret_cast<uint32_t*>(ra.data_ptr<int32_t>()),
            mi.data_ptr<int8_t>(), ms.data_ptr<float>(), mm.data_ptr<int32_t>(), M);
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run_v9", &run_v9);
    m.def("run_fast_cq_4w", &run_fast_cq_4w);
    m.def("run_quant_only", &run_quant_only);
}
