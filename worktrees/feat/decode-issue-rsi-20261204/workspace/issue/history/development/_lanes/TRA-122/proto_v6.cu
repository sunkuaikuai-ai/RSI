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
    if constexpr (SLC) {
        asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0 slc\n"
                     : "=v"(dst) : "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
    } else {
        asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0\n"
                     : "=v"(dst) : "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
    }
}

__device__ __forceinline__ void bload_x4_glc(u32x4& dst, u32x4 rsrc, int s_off, int v_off) {
    asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0 glc\n"
                 : "=v"(dst) : "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
}

template <bool SLC>
__device__ __forceinline__ void bstore_x4(u32x4 val, u32x4 rsrc, int s_off, int v_off) {
    if constexpr (SLC) {
        asm volatile("buffer_store_dwordx4 %0, %1, %2, %3 offen offset:0 slc\n"
                     : : "v"(val), "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
    } else {
        asm volatile("buffer_store_dwordx4 %0, %1, %2, %3 offen offset:0\n"
                     : : "v"(val), "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
    }
}

template <bool SLC>
__device__ __forceinline__ void bstore_x2(u32x2 val, u32x4 rsrc, int s_off, int v_off) {
    if constexpr (SLC) {
        asm volatile("buffer_store_dwordx2 %0, %1, %2, %3 offen offset:0 slc\n"
                     : : "v"(val), "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
    } else {
        asm volatile("buffer_store_dwordx2 %0, %1, %2, %3 offen offset:0\n"
                     : : "v"(val), "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
    }
}

__device__ __forceinline__ void bload_x1_lds(void* lds_ptr, u32x4 rsrc, int s_off, int v_off) {
    int m0_val = __builtin_hcu_readfirstlane(static_cast<int>(reinterpret_cast<uintptr_t>(lds_ptr)));
    asm volatile("s_mov_b32 m0, %0\n\t"
                 "buffer_load_dword %1, %2, %3 offen offset:0 lds\n"
                 : : "s"(m0_val), "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
}

#define WVM(X) do { __builtin_hcu_sched_barrier(0); asm volatile("s_waitcnt vmcnt(" #X ")\n\t" ::: "memory"); __builtin_hcu_sched_barrier(0); } while(0)
#define WLGKM(X) do { __builtin_hcu_sched_barrier(0); asm volatile("s_waitcnt lgkmcnt(" #X ")\n\t" ::: "memory"); __builtin_hcu_sched_barrier(0); } while(0)

__device__ __forceinline__ void unpack_mmac(
    const u32x4& a_raw, const u32x4& b_raw, i32x4& c0, i32x4& c1)
{
    union { uint32_t u[2]; i8x8 v; } av0, av1, bv;
    av0.u[0] = a_raw[0]; av0.u[1] = a_raw[1];
    av1.u[0] = a_raw[2]; av1.u[1] = a_raw[3];
    { uint32_t pv = b_raw[0]; bv.u[0] = pv & 0xf0f0f0f0u; bv.u[1] = (pv << 4) & 0xf0f0f0f0u; c0 = __builtin_hcu_mmac_i32_16x16x32_i8(av0.v, bv.v, c0); }
    { uint32_t pv = b_raw[1]; bv.u[0] = pv & 0xf0f0f0f0u; bv.u[1] = (pv << 4) & 0xf0f0f0f0u; c0 = __builtin_hcu_mmac_i32_16x16x32_i8(av1.v, bv.v, c0); }
    { uint32_t pv = b_raw[2]; bv.u[0] = pv & 0xf0f0f0f0u; bv.u[1] = (pv << 4) & 0xf0f0f0f0u; c1 = __builtin_hcu_mmac_i32_16x16x32_i8(av0.v, bv.v, c1); }
    { uint32_t pv = b_raw[3]; bv.u[0] = pv & 0xf0f0f0f0u; bv.u[1] = (pv << 4) & 0xf0f0f0f0u; c1 = __builtin_hcu_mmac_i32_16x16x32_i8(av1.v, bv.v, c1); }
}

__device__ __forceinline__ float bf16_round_f32(float x) {
    uint16_t b;
    asm volatile("v_cvt_bf16_f32 %0, %1\n\t" : "=v"(b) : "v"(x));
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}
__device__ __forceinline__ uint16_t f32_to_bf16_u16(float x) {
    uint16_t b;
    asm volatile("v_cvt_bf16_f32 %0, %1\n\t" : "=v"(b) : "v"(x));
    return b;
}
__device__ __forceinline__ float bf16_u16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}
__device__ __forceinline__ float rne_f32(float x) {
    float r;
    asm volatile("v_rndne_f32 %0, %1\n\t" : "=v"(r) : "v"(x));
    return r;
}
__device__ __forceinline__ uint16_t clamped_silu_mul_bf16_u16(float gate_f32, float up_f32, float limit) {
    float g = bf16_round_f32(gate_f32);
    float u = bf16_round_f32(up_f32);
    g = fminf(g, limit);
    u = fminf(fmaxf(u, -limit), limit);
    float ex = __builtin_amdgcn_exp2f(-g * 1.4426950408889634f);
    float act = bf16_round_f32(__fdiv_rn(g, 1.0f + ex));
    return f32_to_bf16_u16(act * u);
}

__device__ __forceinline__ u32x2 pack_8bf16_to_i8(const u32x4& raw, float inv) {
    uint32_t lo32 = 0, hi32 = 0;
    #pragma unroll
    for (int w = 0; w < 2; ++w) {
        uint16_t a = static_cast<uint16_t>(raw[w] & 0xFFFFu);
        uint16_t b = static_cast<uint16_t>(raw[w] >> 16);
        int8_t qa = static_cast<int8_t>(fminf(fmaxf(rne_f32(bf16_u16_to_f32(a) * inv), -128.0f), 127.0f));
        int8_t qb = static_cast<int8_t>(fminf(fmaxf(rne_f32(bf16_u16_to_f32(b) * inv), -128.0f), 127.0f));
        lo32 |= (static_cast<uint32_t>(static_cast<uint8_t>(qa)) << (w * 16));
        lo32 |= (static_cast<uint32_t>(static_cast<uint8_t>(qb)) << (w * 16 + 8));
    }
    #pragma unroll
    for (int w = 0; w < 2; ++w) {
        uint16_t a = static_cast<uint16_t>(raw[w + 2] & 0xFFFFu);
        uint16_t b = static_cast<uint16_t>(raw[w + 2] >> 16);
        int8_t qa = static_cast<int8_t>(fminf(fmaxf(rne_f32(bf16_u16_to_f32(a) * inv), -128.0f), 127.0f));
        int8_t qb = static_cast<int8_t>(fminf(fmaxf(rne_f32(bf16_u16_to_f32(b) * inv), -128.0f), 127.0f));
        hi32 |= (static_cast<uint32_t>(static_cast<uint8_t>(qa)) << (w * 16));
        hi32 |= (static_cast<uint32_t>(static_cast<uint8_t>(qb)) << (w * 16 + 8));
    }
    u32x2 out; out[0] = lo32; out[1] = hi32;
    return out;
}

template <int BM>
__device__ __forceinline__ void compute_prefix_lds(
    const int32_t* __restrict__ masked_m,
    int* s_masked_m, int* s_prefix, int experts, int n_blocks, int tid)
{
    if (tid < experts) s_masked_m[tid] = masked_m[tid];
    __syncthreads();
    if (experts <= 64) {
        if (tid < 64) {
            int vm = (tid < experts) ? s_masked_m[tid] : 0;
            int val = (vm > 0) ? (((vm + BM - 1) / BM) * n_blocks) : 0;
            int incl = val;
            #pragma unroll
            for (int d = 1; d < 64; d <<= 1) {
                int n = __shfl_up(incl, d, 64);
                if (tid >= d) incl += n;
            }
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
// FAST STANDALONE C++/HIP CLAMPED SILU+MUL+INT8 QUANT (100% BIT-EXACT!)
// Reads gate[0..2303] & up[2304..4607] BF16 -> emits mid_i8 & mid_scale.
// 1 wave (64 threads) per active row: 2304 / 64 = 36 elements/lane!
// Zero wasted work on empty rows! Persistent across active rows!
// =========================================================================
template <bool STORE_SLC>
__global__ void __launch_bounds__(256, 4)
hip_clamped_int8_2304_kernel(
    const bhalf_t* __restrict__ gateup,
    int8_t* __restrict__ mid_i8,
    float* __restrict__ mid_scale,
    const int32_t* __restrict__ masked_m,
    uint32_t size_m,
    uint32_t experts,
    float clamp_limit)
{
    constexpr int N_HALF = 2304;
    constexpr int N_FULL = 4608;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 6;
    const int lane_id = tid & 63;

    __shared__ int s_mm[256];
    __shared__ int s_pf[257];
    if (tid < static_cast<int>(experts)) s_mm[tid] = masked_m[tid];
    __syncthreads();
    if (tid < 64) {
        int vm = (tid < static_cast<int>(experts)) ? s_mm[tid] : 0;
        int incl = vm;
        #pragma unroll
        for (int d = 1; d < 64; d <<= 1) {
            int n = __shfl_up(incl, d, 64);
            if (tid >= d) incl += n;
        }
        if (tid < static_cast<int>(experts)) s_pf[tid] = incl - vm;
        if (tid == static_cast<int>(experts) - 1) s_pf[experts] = incl;
    }
    __syncthreads();
    const int total_rows = __builtin_hcu_readfirstlane(s_pf[experts]);

    const int global_warp = blockIdx.x * 4 + warp_id;
    const int total_warps = gridDim.x * 4;
    int scan_e = 0;

    // 2304 BF16 = 288 x 16B vectors = 4.5 vectors per lane (lanes 0..31 do 5, lanes 32..63 do 4)
    for (int task_row = global_warp; task_row < total_rows; task_row += total_warps) {
        while (scan_e + 1 < static_cast<int>(experts) && s_pf[scan_e + 1] <= task_row) scan_e++;
        int e = __builtin_hcu_readfirstlane(scan_e);
        int r = task_row - s_pf[e];
        const uint64_t row_idx = static_cast<uint64_t>(e) * size_m + r;
        const bhalf_t* row_ptr = gateup + row_idx * N_FULL;
        const u32x4 rsrc_g = make_rsrc_u(row_ptr);
        const u32x4 rsrc_u = make_rsrc_u(row_ptr + N_HALF);

        u32x4 g0, g1, g2, g3, g4;
        u32x4 u0, u1, u2, u3, u4;
        bload_x4<true>(g0, rsrc_g, 0, (lane_id + 0)   * 16);
        bload_x4<true>(u0, rsrc_u, 0, (lane_id + 0)   * 16);
        bload_x4<true>(g1, rsrc_g, 0, (lane_id + 64)  * 16);
        bload_x4<true>(u1, rsrc_u, 0, (lane_id + 64)  * 16);
        bload_x4<true>(g2, rsrc_g, 0, (lane_id + 128) * 16);
        bload_x4<true>(u2, rsrc_u, 0, (lane_id + 128) * 16);
        bload_x4<true>(g3, rsrc_g, 0, (lane_id + 192) * 16);
        bload_x4<true>(u3, rsrc_u, 0, (lane_id + 192) * 16);
        const bool has4 = (lane_id < 32);
        if (has4) {
            bload_x4<true>(g4, rsrc_g, 0, (lane_id + 256) * 16);
            bload_x4<true>(u4, rsrc_u, 0, (lane_id + 256) * 16);
        }
        WVM(0);

        float amax = 0.0f;
        auto proc_vec = [&](const u32x4& gv, const u32x4& uv, float (&out8)[8]) __attribute__((always_inline)) {
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                float g_lo = bf16_u16_to_f32(static_cast<uint16_t>(gv[w] & 0xFFFFu));
                float u_lo = bf16_u16_to_f32(static_cast<uint16_t>(uv[w] & 0xFFFFu));
                g_lo = fminf(g_lo, clamp_limit);
                u_lo = fminf(fmaxf(u_lo, -clamp_limit), clamp_limit);
                float a_lo = bf16_round_f32(__fdiv_rn(g_lo, 1.0f + __builtin_amdgcn_exp2f(-g_lo * 1.4426950408889634f)));
                float v_lo = bf16_round_f32(a_lo * u_lo);
                out8[w * 2] = v_lo;
                amax = fmaxf(amax, fabsf(v_lo));

                float g_hi = bf16_u16_to_f32(static_cast<uint16_t>(gv[w] >> 16));
                float u_hi = bf16_u16_to_f32(static_cast<uint16_t>(uv[w] >> 16));
                g_hi = fminf(g_hi, clamp_limit);
                u_hi = fminf(fmaxf(u_hi, -clamp_limit), clamp_limit);
                float a_hi = bf16_round_f32(__fdiv_rn(g_hi, 1.0f + __builtin_amdgcn_exp2f(-g_hi * 1.4426950408889634f)));
                float v_hi = bf16_round_f32(a_hi * u_hi);
                out8[w * 2 + 1] = v_hi;
                amax = fmaxf(amax, fabsf(v_hi));
            }
        };

        float v0[8], v1[8], v2[8], v3[8], v4[8];
        proc_vec(g0, u0, v0);
        proc_vec(g1, u1, v1);
        proc_vec(g2, u2, v2);
        proc_vec(g3, u3, v3);
        if (has4) proc_vec(g4, u4, v4);

        #pragma unroll
        for (int d = 32; d >= 1; d >>= 1) amax = fmaxf(amax, __shfl_xor(amax, d, 64));
        amax = fmaxf(amax, 1.0e-10f);
        if (lane_id == 0) mid_scale[row_idx] = __fdiv_rn(amax, 127.0f);
        const float inv = __fdiv_rn(127.0f, amax);

        const u32x4 rsrc_q = make_rsrc_u(mid_i8 + row_idx * N_HALF);
        auto quant_store = [&](const float (&vals)[8], int vec_idx) __attribute__((always_inline)) {
            uint32_t lo32 = 0, hi32 = 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int8_t q0 = static_cast<int8_t>(fminf(fmaxf(rne_f32(vals[i] * inv), -128.0f), 127.0f));
                int8_t q1 = static_cast<int8_t>(fminf(fmaxf(rne_f32(vals[i + 4] * inv), -128.0f), 127.0f));
                lo32 |= (static_cast<uint32_t>(static_cast<uint8_t>(q0)) << (i * 8));
                hi32 |= (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << (i * 8));
            }
            u32x2 pq; pq[0] = lo32; pq[1] = hi32;
            bstore_x2<STORE_SLC>(pq, rsrc_q, 0, vec_idx * 8);
        };
        quant_store(v0, lane_id + 0);
        quant_store(v1, lane_id + 64);
        quant_store(v2, lane_id + 128);
        quant_store(v3, lane_id + 192);
        if (has4) quant_store(v4, lane_id + 256);
    }
}

// =========================================================================
// V6: OPTIMIZED FUSED W13 (COALESCED SLC ws_act + FAST PIPELINED QUANT)
//     AND OPTIMIZED PURE W13/W2 (COALESCED SLC)
// =========================================================================
template <int BM, int WARPS, int N_LOOP, bool FUSED_SILU, bool WS_SLC, bool Q_SLC, int MIN_WG>
__global__ void __launch_bounds__(WARPS * 64, MIN_WG)
w4a8_v6_kernel(
    const int8_t* __restrict__ input,
    const int8_t* __restrict__ qweight,
    bhalf_t* __restrict__ ws_act,
    int8_t* __restrict__ mid_i8,
    float* __restrict__ mid_scale,
    const float* __restrict__ input_scale,
    const float* __restrict__ weight_scale,
    const int32_t* __restrict__ masked_m,
    uint32_t* __restrict__ row_amax_u32,
    int32_t* __restrict__ tile_done,
    uint32_t size_m,
    uint32_t size_n,
    uint32_t size_k,
    uint32_t experts,
    float clamp_limit)
{
    constexpr int THREADS = WARPS * 64;
    constexpr int BLOCK_N = WARPS * 32;
    constexpr int M_TILES = BM / 16;
    constexpr int OUT_COLS = FUSED_SILU ? BLOCK_N : (BLOCK_N * N_LOOP);

    const int tid     = threadIdx.x;
    int warp_id       = __builtin_hcu_readfirstlane(tid >> 6);
    int lane_id       = tid & 63;
    int row_id        = lane_id & 15;
    int col_id        = lane_id >> 4;

    const int n_half   = static_cast<int>(size_n) >> 1;
    const int n_blocks = FUSED_SILU ? (n_half / BLOCK_N) : (static_cast<int>(size_n) / (BLOCK_N * N_LOOP));
    const int k_steps  = static_cast<int>(size_k) >> 6;
    const int k_stride_b = 32 * static_cast<int>(size_n);
    const int n_stride_b = FUSED_SILU ? (n_half * 32) : (BLOCK_N * 32);

    constexpr int kALdsBytes = 2 * BM * 128;
    constexpr int kEpiBytes  = 16 * OUT_COLS * 2;
    constexpr int kUnionBytes = (kALdsBytes > kEpiBytes) ? kALdsBytes : kEpiBytes;

    __shared__ alignas(16) int8_t s_union[kUnionBytes];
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

        const u32x4 rsrc_a = make_rsrc_u(input + static_cast<uint64_t>(expert_id) * size_m * size_k);
        const uint64_t b_tile_col = FUSED_SILU
            ? static_cast<uint64_t>(bidy) * BLOCK_N
            : static_cast<uint64_t>(bidy) * BLOCK_N * N_LOOP;
        const uint64_t b_base = (static_cast<uint64_t>(size_n) * (size_k >> 1)) * expert_id + b_tile_col * 32;
        const u32x4 rsrc_b = make_rsrc_u(qweight + b_base);

        int v_off_a_lds[M_TILES];
        const int g_w = (WARPS == 8) ? (warp_id & 3) : warp_id;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int r = block_m_base + mt * 16 + g_w * 4 + col_id;
            int r_safe = (r < valid_m) ? r : block_m_base;
            v_off_a_lds[mt] = r_safe * static_cast<int>(size_k) + row_id * 4;
        }

        auto load_a_lds = [&](int buf_idx, int k_byte_base) __attribute__((always_inline)) {
            int8_t* dst = &s_union[buf_idx * (BM * 128)];
            if constexpr (WARPS == 8) {
                const int st = warp_id >> 2;
                const int gw = warp_id & 3;
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt)
                    bload_x1_lds(dst + st * (BM * 64) + mt * 1024 + gw * 256, rsrc_a, k_byte_base + st * 64, v_off_a_lds[mt]);
            } else {
                #pragma unroll
                for (int st = 0; st < 2; ++st)
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt)
                        bload_x1_lds(dst + st * (BM * 64) + mt * 1024 + warp_id * 256, rsrc_a, k_byte_base + st * 64, v_off_a_lds[mt]);
            }
        };
        auto read_a_lds = [&](int buf_idx, int st, u32x4 (&a_reg)[M_TILES]) __attribute__((always_inline)) {
            const int8_t* src = &s_union[buf_idx * (BM * 128) + st * (BM * 64)];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                a_reg[mt] = *reinterpret_cast<const u32x4*>(src + mt * 1024 + row_id * 64 + col_id * 16);
        };

        i32x4 C0[N_LOOP][M_TILES];
        i32x4 C1[N_LOOP][M_TILES];
        #pragma unroll
        for (int nl = 0; nl < N_LOOP; ++nl)
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) { C0[nl][mt] = {0,0,0,0}; C1[nl][mt] = {0,0,0,0}; }

        __syncthreads();

        u32x4 a_reg[M_TILES];
        constexpr int kALoads = (WARPS == 8) ? M_TILES : (2 * M_TILES);
        const int k_128 = k_steps >> 1;

        if constexpr (N_LOOP == 2) {
            u32x4 b00, b01, b10, b11;
            int a_off = 0, b_off = 0;
            auto load_b = [&](u32x4& x0, u32x4& x1) __attribute__((always_inline)) {
                bload_x4<true>(x0, rsrc_b, b_off, v_off_b);
                bload_x4<true>(x1, rsrc_b, b_off + n_stride_b, v_off_b);
                b_off += k_stride_b;
            };
            load_a_lds(0, a_off); a_off += 128;
            load_b(b00, b01);
            load_b(b10, b11);
            WVM(4);
            __syncthreads();

            auto do_k128 = [&](int cur_buf, int nxt_buf, bool pref_next) __attribute__((always_inline)) {
                read_a_lds(cur_buf, 0, a_reg);
                if (pref_next) { load_a_lds(nxt_buf, a_off); a_off += 128; }
                if (pref_next) {
                    if constexpr (kALoads == 1) WVM(3); else if constexpr (kALoads == 2) WVM(4); else WVM(6);
                } else { WVM(2); }
                WLGKM(0);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    unpack_mmac(a_reg[mt], b00, C0[0][mt], C1[0][mt]);
                    unpack_mmac(a_reg[mt], b01, C0[1][mt], C1[1][mt]);
                }
                read_a_lds(cur_buf, 1, a_reg);
                if (pref_next) { load_b(b00, b01); }
                if (pref_next) {
                    if constexpr (kALoads == 1) WVM(3); else if constexpr (kALoads == 2) WVM(4); else WVM(6);
                } else { WVM(0); }
                WLGKM(0);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    unpack_mmac(a_reg[mt], b10, C0[0][mt], C1[0][mt]);
                    unpack_mmac(a_reg[mt], b11, C0[1][mt], C1[1][mt]);
                }
                if (pref_next) { load_b(b10, b11); WVM(4); __syncthreads(); }
            };
            #pragma unroll 1
            for (int k = 0; k < k_128 - 2; k += 2) { do_k128(0, 1, true); do_k128(1, 0, true); }
            do_k128(0, 1, true);
            do_k128(1, 0, false);
        } else {
            u32x4 b0, b1, b2, b3;
            int a_off = 0, b_off = 0;
            load_a_lds(0, a_off); a_off += 128;
            bload_x4<true>(b0, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
            bload_x4<true>(b1, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
            bload_x4<true>(b2, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
            bload_x4<true>(b3, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
            WVM(4);
            __syncthreads();
            auto k128_nl1 = [&](int cur_buf, int nxt_buf, u32x4& c0, u32x4& c1, bool pref_a, bool pref_b) __attribute__((always_inline)) {
                read_a_lds(cur_buf, 0, a_reg);
                if (pref_a) { load_a_lds(nxt_buf, a_off); a_off += 128; }
                if (pref_a) { if constexpr (kALoads == 1) WVM(4); else if constexpr (kALoads == 2) WVM(5); else WVM(7); } else { WVM(1); }
                WLGKM(0);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) unpack_mmac(a_reg[mt], c0, C0[0][mt], C1[0][mt]);
                read_a_lds(cur_buf, 1, a_reg);
                if (pref_b) { bload_x4<true>(c0, rsrc_b, b_off, v_off_b); b_off += k_stride_b; }
                if (pref_b) { if constexpr (kALoads == 1) WVM(4); else if constexpr (kALoads == 2) WVM(5); else WVM(7); }
                else if (pref_a) { if constexpr (kALoads == 1) WVM(3); else if constexpr (kALoads == 2) WVM(4); else WVM(6); }
                else { WVM(0); }
                WLGKM(0);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) unpack_mmac(a_reg[mt], c1, C0[0][mt], C1[0][mt]);
                if (pref_b) { bload_x4<true>(c1, rsrc_b, b_off, v_off_b); b_off += k_stride_b; }
                if (pref_a) { if (pref_b) WVM(2); else WVM(0); __syncthreads(); }
            };
            #pragma unroll 1
            for (int k = 0; k < k_128 - 2; k += 2) { k128_nl1(0, 1, b0, b1, true, true); k128_nl1(1, 0, b2, b3, true, true); }
            k128_nl1(0, 1, b0, b1, true, false);
            k128_nl1(1, 0, b2, b3, false, false);
        }

        const uint64_t ep_col = FUSED_SILU
            ? static_cast<uint64_t>(bidy) * BLOCK_N
            : static_cast<uint64_t>(bidy) * BLOCK_N * N_LOOP;

        if constexpr (!FUSED_SILU) {
            const uint64_t bs_base = static_cast<uint64_t>(expert_id) * size_n + ep_col + warp_id * 32 + col_id * 8;
            f32x4 bs_lo[N_LOOP], bs_hi[N_LOOP];
            #pragma unroll
            for (int nl = 0; nl < N_LOOP; ++nl) {
                bs_lo[nl] = *reinterpret_cast<const f32x4*>(&weight_scale[bs_base + nl * BLOCK_N]);
                bs_hi[nl] = *reinterpret_cast<const f32x4*>(&weight_scale[bs_base + nl * BLOCK_N + 4]);
            }
            const u32x4 rsrc_out = make_rsrc_u(ws_act + static_cast<uint64_t>(expert_id) * size_m * size_n + ep_col);
            uint16_t* epi_lds = reinterpret_cast<uint16_t*>(s_union);
            constexpr int kVecsPerRow = OUT_COLS / 8;
            constexpr int kRowsPerPass = THREADS / kVecsPerRow;
            const int st_r0 = tid / kVecsPerRow;
            const int st_c  = tid - st_r0 * kVecsPerRow;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int mt_rows = min(16, valid_m - (block_m_base + mt * 16));
                if (mt_rows <= 0) break;
                __syncthreads();
                const int row = block_m_base + mt * 16 + row_id;
                if (row < valid_m) {
                    const float a_s = input_scale[static_cast<uint64_t>(expert_id) * size_m + row];
                    #pragma unroll
                    for (int nl = 0; nl < N_LOOP; ++nl) {
                        u16x8 packed;
                        packed[0] = f32_to_bf16_u16(static_cast<float>(C0[nl][mt][0]) * a_s * bs_lo[nl][0]);
                        packed[1] = f32_to_bf16_u16(static_cast<float>(C1[nl][mt][0]) * a_s * bs_lo[nl][1]);
                        packed[2] = f32_to_bf16_u16(static_cast<float>(C0[nl][mt][1]) * a_s * bs_lo[nl][2]);
                        packed[3] = f32_to_bf16_u16(static_cast<float>(C1[nl][mt][1]) * a_s * bs_lo[nl][3]);
                        packed[4] = f32_to_bf16_u16(static_cast<float>(C0[nl][mt][2]) * a_s * bs_hi[nl][0]);
                        packed[5] = f32_to_bf16_u16(static_cast<float>(C1[nl][mt][2]) * a_s * bs_hi[nl][1]);
                        packed[6] = f32_to_bf16_u16(static_cast<float>(C0[nl][mt][3]) * a_s * bs_hi[nl][2]);
                        packed[7] = f32_to_bf16_u16(static_cast<float>(C1[nl][mt][3]) * a_s * bs_hi[nl][3]);
                        *reinterpret_cast<u16x8*>(&epi_lds[row_id * OUT_COLS + nl * BLOCK_N + warp_id * 32 + col_id * 8]) = packed;
                    }
                }
                __syncthreads();
                #pragma unroll
                for (int lr = st_r0; lr < 16; lr += kRowsPerPass) {
                    if (lr < mt_rows) {
                        u32x4 v = *reinterpret_cast<const u32x4*>(&epi_lds[lr * OUT_COLS + st_c * 8]);
                        bstore_x4<WS_SLC>(v, rsrc_out, 0, (block_m_base + mt * 16 + lr) * (static_cast<int>(size_n) * 2) + st_c * 16);
                    }
                }
            }
        } else {
            // FUSED W13: Coalesced WS_SLC write -> atomicMax -> WVM(0) -> fast pipelined quant!
            const uint64_t bs_gate_base = static_cast<uint64_t>(expert_id) * size_n + ep_col + warp_id * 32 + col_id * 8;
            f32x4 bsg0 = *reinterpret_cast<const f32x4*>(&weight_scale[bs_gate_base]);
            f32x4 bsg1 = *reinterpret_cast<const f32x4*>(&weight_scale[bs_gate_base + 4]);
            f32x4 bsu0 = *reinterpret_cast<const f32x4*>(&weight_scale[bs_gate_base + n_half]);
            f32x4 bsu1 = *reinterpret_cast<const f32x4*>(&weight_scale[bs_gate_base + n_half + 4]);
            const uint64_t act_expert_base = static_cast<uint64_t>(expert_id) * size_m * n_half;
            const int active_rows = min(BM, valid_m - block_m_base);

            const u32x4 rsrc_ws = make_rsrc_u(ws_act + act_expert_base + ep_col);
            uint16_t* epi_lds = reinterpret_cast<uint16_t*>(s_union);
            constexpr int kVecsPerRow = OUT_COLS / 8;
            const int st_r0 = tid / kVecsPerRow;
            const int st_c  = tid - st_r0 * kVecsPerRow;

            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int mt_rows = min(16, valid_m - (block_m_base + mt * 16));
                if (mt_rows <= 0) break;
                __syncthreads();
                const int lr = mt * 16 + row_id;
                const int row = block_m_base + lr;
                float lane_amax = 0.0f;
                if (row < valid_m) {
                    const float a_s = input_scale[static_cast<uint64_t>(expert_id) * size_m + row];
                    u16x8 packed;
                    auto elem = [&](int c_g, int c_u, float sg, float su, int out_i) __attribute__((always_inline)) {
                        uint16_t v = clamped_silu_mul_bf16_u16(static_cast<float>(c_g) * a_s * sg,
                                                               static_cast<float>(c_u) * a_s * su, clamp_limit);
                        packed[out_i] = v;
                        lane_amax = fmaxf(lane_amax, fabsf(bf16_u16_to_f32(v)));
                    };
                    elem(C0[0][mt][0], C0[1][mt][0], bsg0[0], bsu0[0], 0);
                    elem(C1[0][mt][0], C1[1][mt][0], bsg0[1], bsu0[1], 1);
                    elem(C0[0][mt][1], C0[1][mt][1], bsg0[2], bsu0[2], 2);
                    elem(C1[0][mt][1], C1[1][mt][1], bsg0[3], bsu0[3], 3);
                    elem(C0[0][mt][2], C0[1][mt][2], bsg1[0], bsu1[0], 4);
                    elem(C1[0][mt][2], C1[1][mt][2], bsg1[1], bsu1[1], 5);
                    elem(C0[0][mt][3], C0[1][mt][3], bsg1[2], bsu1[2], 6);
                    elem(C1[0][mt][3], C1[1][mt][3], bsg1[3], bsu1[3], 7);
                    *reinterpret_cast<u16x8*>(&epi_lds[row_id * OUT_COLS + warp_id * 32 + col_id * 8]) = packed;
                }
                lane_amax = fmaxf(lane_amax, __shfl_xor(lane_amax, 16));
                lane_amax = fmaxf(lane_amax, __shfl_xor(lane_amax, 32));
                if (col_id == 0) s_amax[lr][warp_id] = lane_amax;
                __syncthreads();
                if (st_r0 < mt_rows) {
                    u32x4 v = *reinterpret_cast<const u32x4*>(&epi_lds[st_r0 * OUT_COLS + st_c * 8]);
                    bstore_x4<WS_SLC>(v, rsrc_ws, 0, (block_m_base + mt * 16 + st_r0) * (n_half * 2) + st_c * 16);
                }
            }

            if (tid < active_rows) {
                float m = s_amax[tid][0];
                #pragma unroll
                for (int w = 1; w < WARPS; ++w) m = fmaxf(m, s_amax[tid][w]);
                const uint64_t r_idx = static_cast<uint64_t>(expert_id) * size_m + (block_m_base + tid);
                __hip_atomic_fetch_max(&row_amax_u32[r_idx], __float_as_uint(m), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
            WVM(0);
            __syncthreads();
            const int max_m_blocks = (static_cast<int>(size_m) + BM - 1) / BM;
            if (tid == 0) {
                const int slot_idx = expert_id * max_m_blocks + block_in_expert;
                const int old = __hip_atomic_fetch_add(&tile_done[slot_idx], 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                s_is_last = (old + 1 == n_blocks) ? 1 : 0;
            }
            __syncthreads();

            if (s_is_last) {
                if (tid < active_rows) {
                    const uint64_t r_idx = static_cast<uint64_t>(expert_id) * size_m + (block_m_base + tid);
                    uint32_t abits = __hip_atomic_load(&row_amax_u32[r_idx], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    __hip_atomic_store(&row_amax_u32[r_idx], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    float amax = fmaxf(__uint_as_float(abits), 1.0e-10f);
                    mid_scale[r_idx] = __fdiv_rn(amax, 127.0f);
                    s_inv[tid] = __fdiv_rn(127.0f, amax);
                }
                if (tid == 0) {
                    const int slot_idx = expert_id * max_m_blocks + block_in_expert;
                    __hip_atomic_store(&tile_done[slot_idx], 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
                __syncthreads();

                // FAST QUANT: Issue ALL 5 loads for a row upfront -> ONE WVM(0) -> store ALL 5 with bstore_x2<Q_SLC>!
                // No intermediate WVM(0) stalling behind stores!
                // Wait: only 16+4=20 VGPRs needed, and all K-loop regs are dead? Let's check VGPR count!
                const u32x4 rsrc_act = make_rsrc_u(ws_act + act_expert_base);
                const u32x4 rsrc_q   = make_rsrc_u(mid_i8 + act_expert_base);
                const int n_vec16 = n_half >> 3; // 288
                #pragma unroll 1
                for (int lr = warp_id; lr < active_rows; lr += WARPS) {
                    const int row = block_m_base + lr;
                    const float inv = s_inv[lr];
                    const int r_off_bf16 = row * (n_half * 2);
                    const int r_off_i8   = row * n_half;

                    u32x4 a0, a1, a2, a3, a4;
                    bload_x4_glc(a0, rsrc_act, r_off_bf16, (lane_id + 0)   * 16);
                    bload_x4_glc(a1, rsrc_act, r_off_bf16, (lane_id + 64)  * 16);
                    bload_x4_glc(a2, rsrc_act, r_off_bf16, (lane_id + 128) * 16);
                    bload_x4_glc(a3, rsrc_act, r_off_bf16, (lane_id + 192) * 16);
                    const bool has4 = (lane_id + 256 < n_vec16);
                    if (has4) bload_x4_glc(a4, rsrc_act, r_off_bf16, (lane_id + 256) * 16);
                    WVM(0);
                    bstore_x2<Q_SLC>(pack_8bf16_to_i8(a0, inv), rsrc_q, r_off_i8, (lane_id + 0)   * 8);
                    bstore_x2<Q_SLC>(pack_8bf16_to_i8(a1, inv), rsrc_q, r_off_i8, (lane_id + 64)  * 8);
                    bstore_x2<Q_SLC>(pack_8bf16_to_i8(a2, inv), rsrc_q, r_off_i8, (lane_id + 128) * 8);
                    bstore_x2<Q_SLC>(pack_8bf16_to_i8(a3, inv), rsrc_q, r_off_i8, (lane_id + 192) * 8);
                    if (has4) bstore_x2<Q_SLC>(pack_8bf16_to_i8(a4, inv), rsrc_q, r_off_i8, (lane_id + 256) * 8);
                }
            }
        }
    }
}

void run_v6(
    torch::Tensor input, torch::Tensor b_qweight,
    torch::Tensor out_or_ws, torch::Tensor mid_i8, torch::Tensor mid_scale,
    torch::Tensor a_scale, torch::Tensor b_scale, torch::Tensor masked_m,
    torch::Tensor row_amax, torch::Tensor tile_done,
    float clamp_limit, int cfg_id, int grid_blocks)
{
    const c10::cuda::OptionalCUDAGuard device_guard(device_of(input));
    const uint32_t experts = input.size(0);
    const uint32_t size_m  = input.size(1);
    const uint32_t size_k  = input.size(2);
    const uint32_t size_n  = b_scale.size(1);
    auto stream = at::hip::getCurrentHIPStream();

    auto* a_ptr  = input.data_ptr<int8_t>();
    auto* b_ptr  = b_qweight.data_ptr<int8_t>();
    auto* ws_ptr = reinterpret_cast<bhalf_t*>(out_or_ws.data_ptr());
    auto* mi_ptr = mid_i8.data_ptr<int8_t>();
    auto* ms_ptr = mid_scale.data_ptr<float>();
    auto* as_ptr = a_scale.data_ptr<float>();
    auto* bs_ptr = b_scale.data_ptr<float>();
    auto* mm_ptr = masked_m.data_ptr<int32_t>();
    auto* ra_ptr = reinterpret_cast<uint32_t*>(row_amax.data_ptr<int32_t>());
    auto* td_ptr = tile_done.data_ptr<int32_t>();

#define L6(BM, WARPS, NL, FUSED, WSLC, QSLC, MWG) \
    w4a8_v6_kernel<BM, WARPS, NL, FUSED, WSLC, QSLC, MWG><<<dim3(grid_blocks,1,1), dim3(WARPS*64,1,1), 0, stream>>>( \
        a_ptr, b_ptr, ws_ptr, mi_ptr, ms_ptr, as_ptr, bs_ptr, mm_ptr, ra_ptr, td_ptr, \
        size_m, size_n, size_k, experts, clamp_limit)

    switch (cfg_id) {
        // Pure W13 / W2 (Coalesced SLC)
        case 0:  L6(16, 8, 2, false, true,  false, 2); break; // P_16_8W_NL2_slc
        case 1:  L6(16, 4, 2, false, true,  false, 4); break; // P_16_4W_NL2_slc
        case 2:  L6(16, 8, 1, false, true,  false, 2); break; // P_16_8W_NL1_slc
        case 3:  L6(32, 8, 2, false, true,  false, 2); break; // P_32_8W_NL2_slc
        case 4:  L6(32, 4, 2, false, true,  false, 4); break; // P_32_4W_NL2_slc
        // Fused W13: test WS_SLC x Q_SLC!
        case 10: L6(16, 8, 2, true,  true,  false, 2); break; // F_16_8W_wsSLC_qL2
        case 11: L6(16, 8, 2, true,  true,  true,  2); break; // F_16_8W_wsSLC_qSLC
        case 12: L6(16, 8, 2, true,  false, true,  2); break; // F_16_8W_wsL2_qSLC
        case 13: L6(16, 4, 2, true,  true,  false, 4); break; // F_16_4W_wsSLC_qL2
        case 14: L6(16, 4, 2, true,  true,  true,  4); break; // F_16_4W_wsSLC_qSLC
        case 15: L6(32, 8, 2, true,  true,  true,  2); break; // F_32_8W_wsSLC_qSLC
        case 16: L6(32, 4, 2, true,  true,  true,  4); break; // F_32_4W_wsSLC_qSLC
        case 17: L6(32, 4, 2, true,  true,  false, 4); break; // F_32_4W_wsSLC_qL2
        default: TORCH_CHECK(false, "unknown cfg_id");
    }
#undef L6
}

void run_hip_cq(torch::Tensor gateup, torch::Tensor mid_i8, torch::Tensor mid_scale,
                torch::Tensor masked_m, float clamp_limit, bool store_slc, int grid_blocks)
{
    const c10::cuda::OptionalCUDAGuard device_guard(device_of(gateup));
    auto stream = at::hip::getCurrentHIPStream();
    uint32_t experts = gateup.size(0), size_m = gateup.size(1);
    if (store_slc) {
        hip_clamped_int8_2304_kernel<true><<<dim3(grid_blocks,1,1), dim3(256,1,1), 0, stream>>>(
            reinterpret_cast<const bhalf_t*>(gateup.data_ptr()),
            mid_i8.data_ptr<int8_t>(), mid_scale.data_ptr<float>(),
            masked_m.data_ptr<int32_t>(), size_m, experts, clamp_limit);
    } else {
        hip_clamped_int8_2304_kernel<false><<<dim3(grid_blocks,1,1), dim3(256,1,1), 0, stream>>>(
            reinterpret_cast<const bhalf_t*>(gateup.data_ptr()),
            mid_i8.data_ptr<int8_t>(), mid_scale.data_ptr<float>(),
            masked_m.data_ptr<int32_t>(), size_m, experts, clamp_limit);
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run_v6", &run_v6);
    m.def("run_hip_cq", &run_hip_cq);
}
