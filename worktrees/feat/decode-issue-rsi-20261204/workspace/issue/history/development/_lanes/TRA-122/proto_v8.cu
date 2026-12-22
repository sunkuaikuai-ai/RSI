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
__device__ __forceinline__ uint16_t clamped_silu_mul_from_bf16_u16(uint16_t g_b16, uint16_t u_b16, float limit) {
    float g = fminf(bf16_u16_to_f32(g_b16), limit);
    float u = fminf(fmaxf(bf16_u16_to_f32(u_b16), -limit), limit);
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
// ULTRA-FAST 1-VECTOR-PER-THREAD HIP CLAMPED SILU-MUL-INT8 QUANT (320 threads/CTA!)
// 288 active threads handle 288 x 8 = 2304 BF16 elements in ONE load + ONE store!
// < 32 VGPRs -> MAX OCCUPANCY! Bit-exact with _clamped_int8_2304!
// =========================================================================
template <bool LOAD_SLC, bool STORE_SLC>
__global__ void __launch_bounds__(320, 4)
fast_cq_2304_kernel(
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
    __shared__ float s_wmax[5];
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
    const bool active = (tid < 288);
    int scan_e = 0;

    for (int task_row = blockIdx.x; task_row < total_rows; task_row += gridDim.x) {
        while (scan_e + 1 < static_cast<int>(experts) && s_pf[scan_e + 1] <= task_row) scan_e++;
        int e = __builtin_hcu_readfirstlane(scan_e);
        int r = task_row - s_pf[e];
        const uint64_t row_idx = static_cast<uint64_t>(e) * size_m + r;
        const bhalf_t* row_ptr = gateup + row_idx * N_FULL;
        const u32x4 rsrc_g = make_rsrc_u(row_ptr);
        const u32x4 rsrc_u = make_rsrc_u(row_ptr + N_HALF);

        float vals[8];
        float amax = 0.0f;
        if (active) {
            u32x4 gv, uv;
            bload_x4<LOAD_SLC>(gv, rsrc_g, 0, tid * 16);
            bload_x4<LOAD_SLC>(uv, rsrc_u, 0, tid * 16);
            WVM(0);
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                float g_lo = fminf(bf16_u16_to_f32(static_cast<uint16_t>(gv[w] & 0xFFFFu)), clamp_limit);
                float u_lo = fminf(fmaxf(bf16_u16_to_f32(static_cast<uint16_t>(uv[w] & 0xFFFFu)), -clamp_limit), clamp_limit);
                float a_lo = bf16_round_f32(__fdiv_rn(g_lo, 1.0f + __builtin_amdgcn_exp2f(-g_lo * 1.4426950408889634f)));
                float v_lo = bf16_round_f32(a_lo * u_lo);
                vals[w * 2] = v_lo;
                amax = fmaxf(amax, fabsf(v_lo));

                float g_hi = fminf(bf16_u16_to_f32(static_cast<uint16_t>(gv[w] >> 16)), clamp_limit);
                float u_hi = fminf(fmaxf(bf16_u16_to_f32(static_cast<uint16_t>(uv[w] >> 16)), -clamp_limit), clamp_limit);
                float a_hi = bf16_round_f32(__fdiv_rn(g_hi, 1.0f + __builtin_amdgcn_exp2f(-g_hi * 1.4426950408889634f)));
                float v_hi = bf16_round_f32(a_hi * u_hi);
                vals[w * 2 + 1] = v_hi;
                amax = fmaxf(amax, fabsf(v_hi));
            }
        }
        #pragma unroll
        for (int d = 32; d >= 1; d >>= 1) amax = fmaxf(amax, __shfl_xor(amax, d, 64));
        if (lane_id == 0) s_wmax[warp_id] = amax;
        __syncthreads();
        float row_amax = fmaxf(fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3])), s_wmax[4]);
        row_amax = fmaxf(row_amax, 1.0e-10f);
        if (tid == 0) mid_scale[row_idx] = __fdiv_rn(row_amax, 127.0f);
        if (active) {
            const float inv = __fdiv_rn(127.0f, row_amax);
            uint32_t lo32 = 0, hi32 = 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int8_t q0 = static_cast<int8_t>(fminf(fmaxf(rne_f32(vals[i] * inv), -128.0f), 127.0f));
                int8_t q1 = static_cast<int8_t>(fminf(fmaxf(rne_f32(vals[i + 4] * inv), -128.0f), 127.0f));
                lo32 |= (static_cast<uint32_t>(static_cast<uint8_t>(q0)) << (i * 8));
                hi32 |= (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << (i * 8));
            }
            u32x2 pq; pq[0] = lo32; pq[1] = hi32;
            const u32x4 rsrc_q = make_rsrc_u(mid_i8 + row_idx * N_HALF);
            bstore_x2<STORE_SLC>(pq, rsrc_q, 0, tid * 8);
        }
    }
}

// =========================================================================
// ADAPT32 PURE KERNEL: 4-stage vs 2-stage B prefetch, STORE_SLC on/off!
// =========================================================================
template <int B_STAGES, bool STORE_SLC, int MIN_WG>
__global__ void __launch_bounds__(512, MIN_WG)
pure_adapt32_v8_kernel(
    const int8_t* __restrict__ input,
    const int8_t* __restrict__ qweight,
    bhalf_t* __restrict__ output,
    const float* __restrict__ input_scale,
    const float* __restrict__ weight_scale,
    const int32_t* __restrict__ masked_m,
    uint32_t size_m, uint32_t size_n, uint32_t size_k, uint32_t experts)
{
    constexpr int BM = 32, BLOCK_N = 256;
    const int tid = threadIdx.x;
    int warp_id = __builtin_hcu_readfirstlane(tid >> 6);
    int lane_id = tid & 63;
    int row_id  = lane_id & 15;
    int col_id  = lane_id >> 4;
    const int gw = warp_id & 3;
    const int st_w = warp_id >> 2;

    const int n_blocks   = static_cast<int>(size_n) / BLOCK_N;
    const int k_steps    = static_cast<int>(size_k) >> 6;
    const int k_stride_b = 32 * static_cast<int>(size_n);

    __shared__ alignas(16) int8_t s_a_lds[2][BM * 128];
    __shared__ int s_masked_m[256];
    __shared__ int s_prefix[257];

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
        const uint64_t b_tile_col = static_cast<uint64_t>(bidy) * BLOCK_N;
        const uint64_t b_base = (static_cast<uint64_t>(size_n) * (size_k >> 1)) * expert_id + b_tile_col * 32;
        const u32x4 rsrc_b = make_rsrc_u(qweight + b_base);

        int r0 = block_m_base + gw * 4 + col_id;
        int r1 = block_m_base + 16 + gw * 4 + col_id;
        int v_off_a0 = ((r0 < valid_m) ? r0 : block_m_base) * static_cast<int>(size_k) + row_id * 4;
        int v_off_a1 = ((r1 < valid_m) ? r1 : block_m_base) * static_cast<int>(size_k) + row_id * 4;

        i32x4 C00 = {0,0,0,0}, C10 = {0,0,0,0}, C01 = {0,0,0,0}, C11 = {0,0,0,0};
        const int has_mt1 = __builtin_hcu_readfirstlane((valid_m > block_m_base + 16) ? 1 : 0);
        const int k_128 = k_steps >> 1;
        u32x4 a_reg;
        int a_off = 0, b_off = 0;

        if constexpr (B_STAGES == 4) {
            u32x4 b0, b1, b2, b3;
            if (!has_mt1) {
                bload_x1_lds(&s_a_lds[0][st_w * 2048 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a0); a_off += 128;
                bload_x4<true>(b0, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                bload_x4<true>(b1, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                bload_x4<true>(b2, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                bload_x4<true>(b3, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                WVM(4); __syncthreads();
                auto step1 = [&](int cb, int nb, u32x4& x0, u32x4& x1, bool pa, bool pb) __attribute__((always_inline)) {
                    a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][row_id * 64 + col_id * 16]);
                    if (pa) { bload_x1_lds(&s_a_lds[nb][st_w * 2048 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a0); a_off += 128; WVM(4); } else { WVM(1); }
                    WLGKM(0); unpack_mmac(a_reg, x0, C00, C10);
                    a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][2048 + row_id * 64 + col_id * 16]);
                    if (pb) { bload_x4<true>(x0, rsrc_b, b_off, v_off_b); b_off += k_stride_b; WVM(4); }
                    else if (pa) { WVM(3); } else { WVM(0); }
                    WLGKM(0); unpack_mmac(a_reg, x1, C00, C10);
                    if (pb) { bload_x4<true>(x1, rsrc_b, b_off, v_off_b); b_off += k_stride_b; }
                    if (pa) { if (pb) WVM(2); else WVM(0); __syncthreads(); }
                };
                #pragma unroll 1
                for (int k = 0; k < k_128 - 2; k += 2) { step1(0, 1, b0, b1, true, true); step1(1, 0, b2, b3, true, true); }
                step1(0, 1, b0, b1, true, false); step1(1, 0, b2, b3, false, false);
            } else {
                bload_x1_lds(&s_a_lds[0][st_w * 2048 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a0);
                bload_x1_lds(&s_a_lds[0][st_w * 2048 + 1024 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a1);
                a_off += 128;
                bload_x4<true>(b0, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                bload_x4<true>(b1, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                bload_x4<true>(b2, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                bload_x4<true>(b3, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                WVM(4); __syncthreads();
                auto step2 = [&](int cb, int nb, u32x4& x0, u32x4& x1, bool pa, bool pb) __attribute__((always_inline)) {
                    a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][row_id * 64 + col_id * 16]);
                    if (pa) {
                        bload_x1_lds(&s_a_lds[nb][st_w * 2048 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a0);
                        bload_x1_lds(&s_a_lds[nb][st_w * 2048 + 1024 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a1);
                        a_off += 128; WVM(5);
                    } else { WVM(1); }
                    WLGKM(0); unpack_mmac(a_reg, x0, C00, C10);
                    a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][1024 + row_id * 64 + col_id * 16]);
                    WLGKM(0); unpack_mmac(a_reg, x0, C01, C11);
                    a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][2048 + row_id * 64 + col_id * 16]);
                    if (pb) { bload_x4<true>(x0, rsrc_b, b_off, v_off_b); b_off += k_stride_b; WVM(5); }
                    else if (pa) { WVM(4); } else { WVM(0); }
                    WLGKM(0); unpack_mmac(a_reg, x1, C00, C10);
                    a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][3072 + row_id * 64 + col_id * 16]);
                    WLGKM(0); unpack_mmac(a_reg, x1, C01, C11);
                    if (pb) { bload_x4<true>(x1, rsrc_b, b_off, v_off_b); b_off += k_stride_b; }
                    if (pa) { if (pb) WVM(2); else WVM(0); __syncthreads(); }
                };
                #pragma unroll 1
                for (int k = 0; k < k_128 - 2; k += 2) { step2(0, 1, b0, b1, true, true); step2(1, 0, b2, b3, true, true); }
                step2(0, 1, b0, b1, true, false); step2(1, 0, b2, b3, false, false);
            }
        } else {
            // 2-stage B ring (only 8 B VGPRs -> ~44 VGPRs -> 3 CTAs/CU?!)
            u32x4 b0, b1;
            if (!has_mt1) {
                bload_x1_lds(&s_a_lds[0][st_w * 2048 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a0); a_off += 128;
                bload_x4<true>(b0, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                bload_x4<true>(b1, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                WVM(2); __syncthreads();
                auto step1 = [&](int cb, int nb, bool pn) __attribute__((always_inline)) {
                    a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][row_id * 64 + col_id * 16]);
                    if (pn) { bload_x1_lds(&s_a_lds[nb][st_w * 2048 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a0); a_off += 128; WVM(2); } else { WVM(1); }
                    WLGKM(0); unpack_mmac(a_reg, b0, C00, C10);
                    a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][2048 + row_id * 64 + col_id * 16]);
                    if (pn) { bload_x4<true>(b0, rsrc_b, b_off, v_off_b); b_off += k_stride_b; WVM(2); } else { WVM(0); }
                    WLGKM(0); unpack_mmac(a_reg, b1, C00, C10);
                    if (pn) { bload_x4<true>(b1, rsrc_b, b_off, v_off_b); b_off += k_stride_b; WVM(2); __syncthreads(); }
                };
                #pragma unroll 1
                for (int k = 0; k < k_128 - 2; k += 2) { step1(0, 1, true); step1(1, 0, true); }
                step1(0, 1, true); step1(1, 0, false);
            } else {
                bload_x1_lds(&s_a_lds[0][st_w * 2048 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a0);
                bload_x1_lds(&s_a_lds[0][st_w * 2048 + 1024 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a1);
                a_off += 128;
                bload_x4<true>(b0, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                bload_x4<true>(b1, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                WVM(2); __syncthreads();
                auto step2 = [&](int cb, int nb, bool pn) __attribute__((always_inline)) {
                    a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][row_id * 64 + col_id * 16]);
                    if (pn) {
                        bload_x1_lds(&s_a_lds[nb][st_w * 2048 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a0);
                        bload_x1_lds(&s_a_lds[nb][st_w * 2048 + 1024 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a1);
                        a_off += 128; WVM(3);
                    } else { WVM(1); }
                    WLGKM(0); unpack_mmac(a_reg, b0, C00, C10);
                    a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][1024 + row_id * 64 + col_id * 16]);
                    WLGKM(0); unpack_mmac(a_reg, b0, C01, C11);
                    a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][2048 + row_id * 64 + col_id * 16]);
                    if (pn) { bload_x4<true>(b0, rsrc_b, b_off, v_off_b); b_off += k_stride_b; WVM(3); } else { WVM(0); }
                    WLGKM(0); unpack_mmac(a_reg, b1, C00, C10);
                    a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][3072 + row_id * 64 + col_id * 16]);
                    WLGKM(0); unpack_mmac(a_reg, b1, C01, C11);
                    if (pn) { bload_x4<true>(b1, rsrc_b, b_off, v_off_b); b_off += k_stride_b; WVM(2); __syncthreads(); }
                };
                #pragma unroll 1
                for (int k = 0; k < k_128 - 2; k += 2) { step2(0, 1, true); step2(1, 0, true); }
                step2(0, 1, true); step2(1, 0, false);
            }
        }

        const uint64_t ep_col = static_cast<uint64_t>(bidy) * BLOCK_N;
        const uint64_t bs_base = static_cast<uint64_t>(expert_id) * size_n + ep_col + warp_id * 32 + col_id * 8;
        f32x4 bs_lo = *reinterpret_cast<const f32x4*>(&weight_scale[bs_base]);
        f32x4 bs_hi = *reinterpret_cast<const f32x4*>(&weight_scale[bs_base + 4]);
        const u32x4 rsrc_out = make_rsrc_u(output + static_cast<uint64_t>(expert_id) * size_m * size_n + ep_col + warp_id * 32);
        const int col_boff = col_id * 16;

        auto store_mt = [&](const i32x4& c0, const i32x4& c1, int row) __attribute__((always_inline)) {
            const float a_s = input_scale[static_cast<uint64_t>(expert_id) * size_m + row];
            u16x8 packed;
            packed[0] = f32_to_bf16_u16(static_cast<float>(c0[0]) * a_s * bs_lo[0]);
            packed[1] = f32_to_bf16_u16(static_cast<float>(c1[0]) * a_s * bs_lo[1]);
            packed[2] = f32_to_bf16_u16(static_cast<float>(c0[1]) * a_s * bs_lo[2]);
            packed[3] = f32_to_bf16_u16(static_cast<float>(c1[1]) * a_s * bs_lo[3]);
            packed[4] = f32_to_bf16_u16(static_cast<float>(c0[2]) * a_s * bs_hi[0]);
            packed[5] = f32_to_bf16_u16(static_cast<float>(c1[2]) * a_s * bs_hi[1]);
            packed[6] = f32_to_bf16_u16(static_cast<float>(c0[3]) * a_s * bs_hi[2]);
            packed[7] = f32_to_bf16_u16(static_cast<float>(c1[3]) * a_s * bs_hi[3]);
            u32x4 pv; __builtin_memcpy(&pv, &packed, 16);
            bstore_x4<STORE_SLC>(pv, rsrc_out, 0, row * (static_cast<int>(size_n) * 2) + col_boff);
        };
        if (block_m_base + row_id < valid_m) store_mt(C00, C10, block_m_base + row_id);
        if (has_mt1 && block_m_base + 16 + row_id < valid_m) store_mt(C01, C11, block_m_base + 16 + row_id);
    }
}

// =========================================================================
// LOW-VGPR (<= 60 VGPR!) FUSED W13 ADAPT32 WARP-PAIR (single-mt epilogue + single-q0 quant!)
// =========================================================================
struct FusedEpiV8 {
    bhalf_t* ws_act;
    int8_t* mid_i8;
    float* mid_scale;
    const float* input_scale;
    const float* weight_scale;
    uint32_t* row_amax_u32;
    int32_t* tile_done;
    float clamp_limit;
};

__global__ void __launch_bounds__(512, 2)
fused_adapt32_wp_lowvgpr(
    const int8_t* __restrict__ input,
    const int8_t* __restrict__ qweight,
    const int32_t* __restrict__ masked_m,
    uint32_t size_m, uint32_t size_n, uint32_t size_k, uint32_t experts,
    FusedEpiV8 epi)
{
    constexpr int BM = 32, OUT_COLS = 128;
    const int tid = threadIdx.x;
    int warp_id = __builtin_hcu_readfirstlane(tid >> 6);
    int lane_id = tid & 63;
    int row_id  = lane_id & 15;
    int col_id  = lane_id >> 4;
    const int gw = warp_id & 3;
    const int st_w = warp_id >> 2;

    const int n_half     = static_cast<int>(size_n) >> 1;
    const int n_blocks   = n_half / OUT_COLS; // 18
    const int k_steps    = static_cast<int>(size_k) >> 6;
    const int k_stride_b = 32 * static_cast<int>(size_n);

    __shared__ alignas(16) int8_t s_union[8192];
    __shared__ int s_masked_m[256];
    __shared__ int s_prefix[257];
    __shared__ float s_amax[32][4];
    __shared__ float s_inv[32];
    __shared__ int s_is_last;

    compute_prefix_lds<BM>(masked_m, s_masked_m, s_prefix, static_cast<int>(experts), n_blocks, tid);
    const int total_tasks = __builtin_hcu_readfirstlane(s_prefix[experts]);

    int scan_e = 0;
    const int v_off_b = gw * 1024 + row_id * 16 + col_id * 256;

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
        const uint64_t ep_col = static_cast<uint64_t>(bidy) * OUT_COLS;
        const uint64_t b_base = (static_cast<uint64_t>(size_n) * (size_k >> 1)) * expert_id
                              + (ep_col + static_cast<uint64_t>(st_w) * n_half) * 32;
        const u32x4 rsrc_b = make_rsrc_u(qweight + b_base);

        int r0 = block_m_base + gw * 4 + col_id;
        int r1 = block_m_base + 16 + gw * 4 + col_id;
        int v_off_a0 = ((r0 < valid_m) ? r0 : block_m_base) * static_cast<int>(size_k) + row_id * 4;
        int v_off_a1 = ((r1 < valid_m) ? r1 : block_m_base) * static_cast<int>(size_k) + row_id * 4;
        const int has_mt1 = __builtin_hcu_readfirstlane((valid_m > block_m_base + 16) ? 1 : 0);

        i32x4 C00 = {0,0,0,0}, C10 = {0,0,0,0}, C01 = {0,0,0,0}, C11 = {0,0,0,0};
        __syncthreads();

        u32x4 a_reg, b0, b1, b2, b3;
        int a_off = 0, b_off = 0;
        const int k_128 = k_steps >> 1;

        if (!has_mt1) {
            bload_x1_lds(&s_union[0 * 4096 + st_w * 2048 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a0); a_off += 128;
            bload_x4<true>(b0, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
            bload_x4<true>(b1, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
            bload_x4<true>(b2, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
            bload_x4<true>(b3, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
            WVM(4); __syncthreads();
            auto step1 = [&](int cb, int nb, u32x4& x0, u32x4& x1, bool pa, bool pb) __attribute__((always_inline)) {
                a_reg = *reinterpret_cast<const u32x4*>(&s_union[cb * 4096 + row_id * 64 + col_id * 16]);
                if (pa) { bload_x1_lds(&s_union[nb * 4096 + st_w * 2048 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a0); a_off += 128; WVM(4); } else { WVM(1); }
                WLGKM(0); unpack_mmac(a_reg, x0, C00, C10);
                a_reg = *reinterpret_cast<const u32x4*>(&s_union[cb * 4096 + 2048 + row_id * 64 + col_id * 16]);
                if (pb) { bload_x4<true>(x0, rsrc_b, b_off, v_off_b); b_off += k_stride_b; WVM(4); }
                else if (pa) { WVM(3); } else { WVM(0); }
                WLGKM(0); unpack_mmac(a_reg, x1, C00, C10);
                if (pb) { bload_x4<true>(x1, rsrc_b, b_off, v_off_b); b_off += k_stride_b; }
                if (pa) { if (pb) WVM(2); else WVM(0); __syncthreads(); }
            };
            #pragma unroll 1
            for (int k = 0; k < k_128 - 2; k += 2) { step1(0, 1, b0, b1, true, true); step1(1, 0, b2, b3, true, true); }
            step1(0, 1, b0, b1, true, false); step1(1, 0, b2, b3, false, false);
        } else {
            bload_x1_lds(&s_union[0 * 4096 + st_w * 2048 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a0);
            bload_x1_lds(&s_union[0 * 4096 + st_w * 2048 + 1024 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a1);
            a_off += 128;
            bload_x4<true>(b0, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
            bload_x4<true>(b1, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
            bload_x4<true>(b2, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
            bload_x4<true>(b3, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
            WVM(4); __syncthreads();
            auto step2 = [&](int cb, int nb, u32x4& x0, u32x4& x1, bool pa, bool pb) __attribute__((always_inline)) {
                a_reg = *reinterpret_cast<const u32x4*>(&s_union[cb * 4096 + row_id * 64 + col_id * 16]);
                if (pa) {
                    bload_x1_lds(&s_union[nb * 4096 + st_w * 2048 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a0);
                    bload_x1_lds(&s_union[nb * 4096 + st_w * 2048 + 1024 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a1);
                    a_off += 128; WVM(5);
                } else { WVM(1); }
                WLGKM(0); unpack_mmac(a_reg, x0, C00, C10);
                a_reg = *reinterpret_cast<const u32x4*>(&s_union[cb * 4096 + 1024 + row_id * 64 + col_id * 16]);
                WLGKM(0); unpack_mmac(a_reg, x0, C01, C11);
                a_reg = *reinterpret_cast<const u32x4*>(&s_union[cb * 4096 + 2048 + row_id * 64 + col_id * 16]);
                if (pb) { bload_x4<true>(x0, rsrc_b, b_off, v_off_b); b_off += k_stride_b; WVM(5); }
                else if (pa) { WVM(4); } else { WVM(0); }
                WLGKM(0); unpack_mmac(a_reg, x1, C00, C10);
                a_reg = *reinterpret_cast<const u32x4*>(&s_union[cb * 4096 + 3072 + row_id * 64 + col_id * 16]);
                WLGKM(0); unpack_mmac(a_reg, x1, C01, C11);
                if (pb) { bload_x4<true>(x1, rsrc_b, b_off, v_off_b); b_off += k_stride_b; }
                if (pa) { if (pb) WVM(2); else WVM(0); __syncthreads(); }
            };
            #pragma unroll 1
            for (int k = 0; k < k_128 - 2; k += 2) { step2(0, 1, b0, b1, true, true); step2(1, 0, b2, b3, true, true); }
            step2(0, 1, b0, b1, true, false); step2(1, 0, b2, b3, false, false);
        }

        // Rebirth barrier to decouple K-loop VGPRs from epilogue!
        asm volatile("" : "+v"(row_id), "+v"(col_id), "+v"(lane_id),
                          "+s"(expert_id), "+s"(bidy), "+s"(block_m_base), "+s"(valid_m) :: "memory");

        const uint64_t bs_base = static_cast<uint64_t>(expert_id) * size_n + ep_col + static_cast<uint64_t>(st_w) * n_half + gw * 32 + col_id * 8;
        f32x4 bs0 = *reinterpret_cast<const f32x4*>(&epi.weight_scale[bs_base]);
        f32x4 bs1 = *reinterpret_cast<const f32x4*>(&epi.weight_scale[bs_base + 4]);
        uint16_t* s_up = reinterpret_cast<uint16_t*>(s_union);
        const uint64_t act_expert_base = static_cast<uint64_t>(expert_id) * size_m * n_half;
        const u32x4 rsrc_ws = make_rsrc_u(epi.ws_act + act_expert_base + ep_col + gw * 32);

        // Process ONE 16-row tile at a time (half VGPRs, half LDS, skips mt=1 when !has_mt1!)
        auto do_epi_mt = [&](const i32x4& c0, const i32x4& c1, int mt_off) __attribute__((always_inline)) {
            __syncthreads();
            const int row = block_m_base + mt_off + row_id;
            u16x8 pv16;
            if (row < valid_m) {
                const float a_s = epi.input_scale[static_cast<uint64_t>(expert_id) * size_m + row];
                pv16[0]=f32_to_bf16_u16(float(c0[0])*a_s*bs0[0]); pv16[1]=f32_to_bf16_u16(float(c1[0])*a_s*bs0[1]);
                pv16[2]=f32_to_bf16_u16(float(c0[1])*a_s*bs0[2]); pv16[3]=f32_to_bf16_u16(float(c1[1])*a_s*bs0[3]);
                pv16[4]=f32_to_bf16_u16(float(c0[2])*a_s*bs1[0]); pv16[5]=f32_to_bf16_u16(float(c1[2])*a_s*bs1[1]);
                pv16[6]=f32_to_bf16_u16(float(c0[3])*a_s*bs1[2]); pv16[7]=f32_to_bf16_u16(float(c1[3])*a_s*bs1[3]);
                if (st_w == 1) *reinterpret_cast<u16x8*>(&s_up[row_id * 128 + gw * 32 + col_id * 8]) = pv16;
            }
            __syncthreads();
            if (st_w == 0) {
                float lam = 0.0f;
                if (row < valid_m) {
                    u16x8 uv = *reinterpret_cast<const u16x8*>(&s_up[row_id * 128 + gw * 32 + col_id * 8]);
                    u16x8 ov;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        uint16_t v = clamped_silu_mul_from_bf16_u16(pv16[i], uv[i], epi.clamp_limit);
                        ov[i] = v;
                        lam = fmaxf(lam, fabsf(bf16_u16_to_f32(v)));
                    }
                    u32x4 store_v; __builtin_memcpy(&store_v, &ov, 16);
                    bstore_x4<true>(store_v, rsrc_ws, 0, row * (n_half * 2) + col_id * 16);
                }
                lam = fmaxf(lam, __shfl_xor(lam, 16));
                lam = fmaxf(lam, __shfl_xor(lam, 32));
                if (col_id == 0) s_amax[mt_off + row_id][gw] = lam;
            }
        };
        do_epi_mt(C00, C10, 0);
        if (has_mt1) do_epi_mt(C01, C11, 16);
        __syncthreads();

        if (tid < active_rows) {
            float m = fmaxf(fmaxf(s_amax[tid][0], s_amax[tid][1]), fmaxf(s_amax[tid][2], s_amax[tid][3]));
            const uint64_t r_idx = static_cast<uint64_t>(expert_id) * size_m + (block_m_base + tid);
            __hip_atomic_fetch_max(&epi.row_amax_u32[r_idx], __float_as_uint(m), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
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
            for (int lr = warp_id; lr < active_rows; lr += 8) {
                const int row = block_m_base + lr;
                const float inv = s_inv[lr];
                const int r_off_bf16 = row * (n_half * 2);
                const int r_off_i8   = row * n_half;
                #pragma unroll 1
                for (int v = lane_id; v < n_vec16; v += 64) {
                    u32x4 q0;
                    bload_x4_glc(q0, rsrc_act, r_off_bf16, v * 16);
                    WVM(0);
                    bstore_x2<true>(pack_8bf16_to_i8(q0, inv), rsrc_q, r_off_i8, v * 8);
                }
            }
        }
    }
}

void run_v8(torch::Tensor a, torch::Tensor w, torch::Tensor out, torch::Tensor mi, torch::Tensor ms,
            torch::Tensor as, torch::Tensor bs, torch::Tensor mm, torch::Tensor ra, torch::Tensor td,
            int cfg_id, int grid) {
    const c10::cuda::OptionalCUDAGuard g(device_of(a));
    auto s = at::hip::getCurrentHIPStream();
    uint32_t E = a.size(0), M = a.size(1), K = a.size(2), N = bs.size(1);
    FusedEpiV8 epi{reinterpret_cast<bhalf_t*>(out.data_ptr()), mi.data_ptr<int8_t>(), ms.data_ptr<float>(),
                   as.data_ptr<float>(), bs.data_ptr<float>(),
                   reinterpret_cast<uint32_t*>(ra.data_ptr<int32_t>()), td.data_ptr<int32_t>(), 10.0f};
    switch (cfg_id) {
        case 0: pure_adapt32_v8_kernel<4, true,  2><<<dim3(grid,1,1), dim3(512,1,1), 0, s>>>(a.data_ptr<int8_t>(), w.data_ptr<int8_t>(), reinterpret_cast<bhalf_t*>(out.data_ptr()), as.data_ptr<float>(), bs.data_ptr<float>(), mm.data_ptr<int32_t>(), M, N, K, E); break;
        case 1: pure_adapt32_v8_kernel<4, false, 2><<<dim3(grid,1,1), dim3(512,1,1), 0, s>>>(a.data_ptr<int8_t>(), w.data_ptr<int8_t>(), reinterpret_cast<bhalf_t*>(out.data_ptr()), as.data_ptr<float>(), bs.data_ptr<float>(), mm.data_ptr<int32_t>(), M, N, K, E); break;
        case 2: pure_adapt32_v8_kernel<2, true,  3><<<dim3(grid,1,1), dim3(512,1,1), 0, s>>>(a.data_ptr<int8_t>(), w.data_ptr<int8_t>(), reinterpret_cast<bhalf_t*>(out.data_ptr()), as.data_ptr<float>(), bs.data_ptr<float>(), mm.data_ptr<int32_t>(), M, N, K, E); break;
        case 3: fused_adapt32_wp_lowvgpr<<<dim3(grid,1,1), dim3(512,1,1), 0, s>>>(a.data_ptr<int8_t>(), w.data_ptr<int8_t>(), mm.data_ptr<int32_t>(), M, N, K, E, epi); break;
    }
}

void run_fast_cq(torch::Tensor gateup, torch::Tensor mi, torch::Tensor ms, torch::Tensor mm, bool l_slc, bool s_slc, int grid) {
    const c10::cuda::OptionalCUDAGuard g(device_of(gateup));
    auto s = at::hip::getCurrentHIPStream();
    uint32_t E = gateup.size(0), M = gateup.size(1);
    if (l_slc && s_slc)       fast_cq_2304_kernel<true,  true> <<<dim3(grid,1,1), dim3(320,1,1), 0, s>>>(reinterpret_cast<const bhalf_t*>(gateup.data_ptr()), mi.data_ptr<int8_t>(), ms.data_ptr<float>(), mm.data_ptr<int32_t>(), M, E, 10.0f);
    else if (l_slc && !s_slc) fast_cq_2304_kernel<true,  false><<<dim3(grid,1,1), dim3(320,1,1), 0, s>>>(reinterpret_cast<const bhalf_t*>(gateup.data_ptr()), mi.data_ptr<int8_t>(), ms.data_ptr<float>(), mm.data_ptr<int32_t>(), M, E, 10.0f);
    else if (!l_slc && s_slc) fast_cq_2304_kernel<false, true> <<<dim3(grid,1,1), dim3(320,1,1), 0, s>>>(reinterpret_cast<const bhalf_t*>(gateup.data_ptr()), mi.data_ptr<int8_t>(), ms.data_ptr<float>(), mm.data_ptr<int32_t>(), M, E, 10.0f);
    else                      fast_cq_2304_kernel<false, false><<<dim3(grid,1,1), dim3(320,1,1), 0, s>>>(reinterpret_cast<const bhalf_t*>(gateup.data_ptr()), mi.data_ptr<int8_t>(), ms.data_ptr<float>(), mm.data_ptr<int32_t>(), M, E, 10.0f);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run_v8", &run_v8);
    m.def("run_fast_cq", &run_fast_cq);
}
