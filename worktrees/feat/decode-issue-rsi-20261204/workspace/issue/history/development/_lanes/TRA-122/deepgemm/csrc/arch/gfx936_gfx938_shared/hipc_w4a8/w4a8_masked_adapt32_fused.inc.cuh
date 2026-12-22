#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include <cmath>
#include <type_traits>

namespace gfx936_gfx938_shared {
namespace w4a8_masked_adapt32_fused {

using half_t  = __half;
using bhalf_t = __hip_bfloat16;

template <typename T, int N>
using vec_t = __attribute__((__vector_size__(N * sizeof(T)))) T;
using i32x4 = vec_t<int32_t, 4>;
using u32x4 = vec_t<uint32_t, 4>;
using u32x2 = vec_t<uint32_t, 2>;
using f32x4 = vec_t<float, 4>;
using i8x8  = vec_t<int8_t, 8>;
using u16x8 = vec_t<uint16_t, 8>;

__device__ __forceinline__ u32x4 make_rsrc(const void* ptr) {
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

#define TRA122_WVM(X) do { __builtin_hcu_sched_barrier(0); asm volatile("s_waitcnt vmcnt(" #X ")\n\t" ::: "memory"); __builtin_hcu_sched_barrier(0); } while(0)
#define TRA122_WLGKM(X) do { __builtin_hcu_sched_barrier(0); asm volatile("s_waitcnt lgkmcnt(" #X ")\n\t" ::: "memory"); __builtin_hcu_sched_barrier(0); } while(0)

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

template <typename scalar_t>
__device__ __forceinline__ uint16_t f32_to_out_u16(float x) {
    if constexpr (std::is_same_v<scalar_t, bhalf_t>) {
        return f32_to_bf16_u16(x);
    } else {
        half_t h = __float2half(x);
        uint16_t bits;
        __builtin_memcpy(&bits, &h, sizeof(bits));
        return bits;
    }
}

__device__ __forceinline__ float bf16_u16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ float rne_f32(float x) {
    float r;
    asm volatile("v_rndne_f32 %0, %1\n\t" : "=v"(r) : "v"(x));
    return r;
}

__device__ __forceinline__ uint16_t clamped_silu_mul_bf16_u16(
    float gate_f32, float up_f32, float limit)
{
    float g = fminf(bf16_round_f32(gate_f32), limit);
    float u = fminf(fmaxf(bf16_round_f32(up_f32), -limit), limit);
    float ex = __builtin_amdgcn_exp2f(-g * 1.4426950408889634f);
    float act = bf16_round_f32(__fdiv_rn(g, 1.0f + ex));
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
        int8_t qa = static_cast<int8_t>(fminf(fmaxf(rne_f32(bf16_u16_to_f32(raw[w + 2] & 0xFFFFu) * inv), -128.0f), 127.0f));
        int8_t qb = static_cast<int8_t>(fminf(fmaxf(rne_f32(bf16_u16_to_f32(raw[w + 2] >> 16) * inv), -128.0f), 127.0f));
        hi32 |= (static_cast<uint32_t>(static_cast<uint8_t>(qa)) << (w * 16));
        hi32 |= (static_cast<uint32_t>(static_cast<uint8_t>(qb)) << (w * 16 + 8));
    }
    u32x2 out;
    out[0] = lo32;
    out[1] = hi32;
    return out;
}

template <int BM>
__device__ __forceinline__ void compute_prefix_lds(
    const int32_t* __restrict__ masked_m,
    int* s_masked_m, int* s_prefix,
    int experts, int size_m, int n_blocks, int tid)
{
    if (tid < experts) {
        int raw = masked_m[tid];
        s_masked_m[tid] = (raw <= 0) ? 0 : ((raw > size_m) ? size_m : raw);
    }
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
// Pure Adaptive BM16/32 W4A8 Masked HIPC Kernel (8 warps, BLOCK_N=256, N_LOOP=1)
//   - B_STAGES=2 (MODE 1325): 46 VGPRs, 73 SGPRs (optimal for W2 N=5120 K=2304 & low-M)
//   - B_STAGES=4 (MODE 1326): 54 VGPRs, 75 SGPRs (optimal for deep-K pure W13)
//   - Non-temporal streaming SLC loads on weights & SLC stores on output
//   - Per-expert adaptive BM16/BM32 on device (zero 2x weight re-read for M in 17..32)
//   - Full SBO overlap signal contract: returns (64, 2 * (N / 256))
// =========================================================================
template <typename scalar_t, int B_STAGES, int MIN_WG, bool ENABLE_OVERLAP>
__global__ void __launch_bounds__(512, MIN_WG)
w4a8_masked_adapt32_8w1_scatslc_kernel(
    const int8_t* __restrict__ input,
    const int8_t* __restrict__ qweight,
    scalar_t* __restrict__ output,
    const float* __restrict__ input_scale,
    const float* __restrict__ weight_scale,
    const int32_t* __restrict__ masked_m,
    uint32_t size_m,
    uint32_t size_n,
    uint32_t size_k,
    uint32_t experts,
    int32_t* __restrict__ signal)
{
    static_assert(B_STAGES == 2 || B_STAGES == 4, "B_STAGES must be 2 or 4");
    constexpr int BM = 32;
    constexpr int BLOCK_N = 256;
    constexpr int kTilesPerBand = 2; // 64 / 32

    const int tid = threadIdx.x;
    const int warp_id = __builtin_hcu_readfirstlane(tid >> 6);
    const int lane_id = tid & 63;
    const int row_id  = lane_id & 15;
    const int col_id  = lane_id >> 4;
    const int gw      = warp_id & 3;
    const int st_w    = warp_id >> 2;

    const int n_blocks   = static_cast<int>(size_n) / BLOCK_N;
    const int k_steps    = static_cast<int>(size_k) >> 6;
    const int k_stride_b = 32 * static_cast<int>(size_n);

    __shared__ alignas(16) int8_t s_a_lds[2][BM * 128];
    __shared__ int s_masked_m[256];
    __shared__ int s_prefix[257];

    compute_prefix_lds<BM>(masked_m, s_masked_m, s_prefix,
                           static_cast<int>(experts), static_cast<int>(size_m),
                           n_blocks, tid);
    const int total_tasks = __builtin_hcu_readfirstlane(s_prefix[experts]);

    int scan_e = 0;
    const int v_off_b = warp_id * 1024 + row_id * 16 + col_id * 256;

    for (int task = blockIdx.x; task < total_tasks; task += gridDim.x) {
        while (scan_e + 1 < static_cast<int>(experts) && s_prefix[scan_e + 1] <= task) {
            scan_e++;
        }
        const int expert_id       = __builtin_hcu_readfirstlane(scan_e);
        const int valid_m         = __builtin_hcu_readfirstlane(s_masked_m[expert_id]);
        const int local_tile      = task - s_prefix[expert_id];
        const int block_in_expert = __builtin_hcu_readfirstlane(local_tile / n_blocks);
        const int bidy            = __builtin_hcu_readfirstlane(local_tile - block_in_expert * n_blocks);
        const int block_m_base    = block_in_expert * BM;

        const u32x4 rsrc_a = make_rsrc(input + static_cast<uint64_t>(expert_id) * size_m * size_k);
        const uint64_t b_tile_col = static_cast<uint64_t>(bidy) * BLOCK_N;
        const uint64_t b_base = (static_cast<uint64_t>(size_n) * (size_k >> 1)) * expert_id + b_tile_col * 32;
        const u32x4 rsrc_b = make_rsrc(qweight + b_base);

        const int r0 = block_m_base + gw * 4 + col_id;
        const int r1 = block_m_base + 16 + gw * 4 + col_id;
        const int v_off_a0 = ((r0 < valid_m) ? r0 : block_m_base) * static_cast<int>(size_k) + row_id * 4;
        const int v_off_a1 = ((r1 < valid_m) ? r1 : block_m_base) * static_cast<int>(size_k) + row_id * 4;

        i32x4 C00 = {0, 0, 0, 0}, C10 = {0, 0, 0, 0};
        i32x4 C01 = {0, 0, 0, 0}, C11 = {0, 0, 0, 0};
        const int has_mt1 = __builtin_hcu_readfirstlane((valid_m > block_m_base + 16) ? 1 : 0);
        const int k_128 = k_steps >> 1;
        u32x4 a_reg;
        int a_off = 0, b_off = 0;

        if constexpr (B_STAGES == 4) {
            u32x4 b0, b1, b2, b3;
            if (!has_mt1) {
                bload_x1_lds(&s_a_lds[0][st_w * 2048 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a0);
                a_off += 128;
                bload_x4<true>(b0, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                bload_x4<true>(b1, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                bload_x4<true>(b2, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                bload_x4<true>(b3, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                TRA122_WVM(4);
                __syncthreads();
                auto step1 = [&](int cb, int nb, u32x4& x0, u32x4& x1, bool pa, bool pb) __attribute__((always_inline)) {
                    a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][row_id * 64 + col_id * 16]);
                    if (pa) {
                        bload_x1_lds(&s_a_lds[nb][st_w * 2048 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a0);
                        a_off += 128;
                        TRA122_WVM(4);
                    } else {
                        TRA122_WVM(1);
                    }
                    TRA122_WLGKM(0);
                    unpack_mmac(a_reg, x0, C00, C10);
                    a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][2048 + row_id * 64 + col_id * 16]);
                    if (pb) {
                        bload_x4<true>(x0, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                        TRA122_WVM(4);
                    } else if (pa) {
                        TRA122_WVM(3);
                    } else {
                        TRA122_WVM(0);
                    }
                    TRA122_WLGKM(0);
                    unpack_mmac(a_reg, x1, C00, C10);
                    if (pb) { bload_x4<true>(x1, rsrc_b, b_off, v_off_b); b_off += k_stride_b; }
                    if (pa) { if (pb) TRA122_WVM(2); else TRA122_WVM(0); __syncthreads(); }
                };
                #pragma unroll 1
                for (int k = 0; k < k_128 - 2; k += 2) {
                    step1(0, 1, b0, b1, true, true);
                    step1(1, 0, b2, b3, true, true);
                }
                step1(0, 1, b0, b1, true, false);
                step1(1, 0, b2, b3, false, false);
            } else {
                bload_x1_lds(&s_a_lds[0][st_w * 2048 + gw * 256],        rsrc_a, a_off + st_w * 64, v_off_a0);
                bload_x1_lds(&s_a_lds[0][st_w * 2048 + 1024 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a1);
                a_off += 128;
                bload_x4<true>(b0, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                bload_x4<true>(b1, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                bload_x4<true>(b2, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                bload_x4<true>(b3, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                TRA122_WVM(4);
                __syncthreads();
                auto step2 = [&](int cb, int nb, u32x4& x0, u32x4& x1, bool pa, bool pb) __attribute__((always_inline)) {
                    a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][row_id * 64 + col_id * 16]);
                    if (pa) {
                        bload_x1_lds(&s_a_lds[nb][st_w * 2048 + gw * 256],        rsrc_a, a_off + st_w * 64, v_off_a0);
                        bload_x1_lds(&s_a_lds[nb][st_w * 2048 + 1024 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a1);
                        a_off += 128;
                        TRA122_WVM(5);
                    } else {
                        TRA122_WVM(1);
                    }
                    TRA122_WLGKM(0);
                    unpack_mmac(a_reg, x0, C00, C10);
                    a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][1024 + row_id * 64 + col_id * 16]);
                    TRA122_WLGKM(0);
                    unpack_mmac(a_reg, x0, C01, C11);
                    a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][2048 + row_id * 64 + col_id * 16]);
                    if (pb) {
                        bload_x4<true>(x0, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                        TRA122_WVM(5);
                    } else if (pa) {
                        TRA122_WVM(4);
                    } else {
                        TRA122_WVM(0);
                    }
                    TRA122_WLGKM(0);
                    unpack_mmac(a_reg, x1, C00, C10);
                    a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][3072 + row_id * 64 + col_id * 16]);
                    TRA122_WLGKM(0);
                    unpack_mmac(a_reg, x1, C01, C11);
                    if (pb) { bload_x4<true>(x1, rsrc_b, b_off, v_off_b); b_off += k_stride_b; }
                    if (pa) { if (pb) TRA122_WVM(2); else TRA122_WVM(0); __syncthreads(); }
                };
                #pragma unroll 1
                for (int k = 0; k < k_128 - 2; k += 2) {
                    step2(0, 1, b0, b1, true, true);
                    step2(1, 0, b2, b3, true, true);
                }
                step2(0, 1, b0, b1, true, false);
                step2(1, 0, b2, b3, false, false);
            }
        } else {
            u32x4 b0, b1;
            if (!has_mt1) {
                bload_x1_lds(&s_a_lds[0][st_w * 2048 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a0);
                a_off += 128;
                bload_x4<true>(b0, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                bload_x4<true>(b1, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                TRA122_WVM(2);
                __syncthreads();
                auto step1 = [&](int cb, int nb, bool pn) __attribute__((always_inline)) {
                    a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][row_id * 64 + col_id * 16]);
                    if (pn) {
                        bload_x1_lds(&s_a_lds[nb][st_w * 2048 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a0);
                        a_off += 128;
                        TRA122_WVM(2);
                    } else {
                        TRA122_WVM(1);
                    }
                    TRA122_WLGKM(0);
                    unpack_mmac(a_reg, b0, C00, C10);
                    a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][2048 + row_id * 64 + col_id * 16]);
                    if (pn) {
                        bload_x4<true>(b0, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                        TRA122_WVM(2);
                    } else {
                        TRA122_WVM(0);
                    }
                    TRA122_WLGKM(0);
                    unpack_mmac(a_reg, b1, C00, C10);
                    if (pn) {
                        bload_x4<true>(b1, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                        TRA122_WVM(2);
                        __syncthreads();
                    }
                };
                #pragma unroll 1
                for (int k = 0; k < k_128 - 2; k += 2) {
                    step1(0, 1, true);
                    step1(1, 0, true);
                }
                step1(0, 1, true);
                step1(1, 0, false);
            } else {
                bload_x1_lds(&s_a_lds[0][st_w * 2048 + gw * 256],        rsrc_a, a_off + st_w * 64, v_off_a0);
                bload_x1_lds(&s_a_lds[0][st_w * 2048 + 1024 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a1);
                a_off += 128;
                bload_x4<true>(b0, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                bload_x4<true>(b1, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                TRA122_WVM(2);
                __syncthreads();
                auto step2 = [&](int cb, int nb, bool pn) __attribute__((always_inline)) {
                    a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][row_id * 64 + col_id * 16]);
                    if (pn) {
                        bload_x1_lds(&s_a_lds[nb][st_w * 2048 + gw * 256],        rsrc_a, a_off + st_w * 64, v_off_a0);
                        bload_x1_lds(&s_a_lds[nb][st_w * 2048 + 1024 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a1);
                        a_off += 128;
                        TRA122_WVM(3);
                    } else {
                        TRA122_WVM(1);
                    }
                    TRA122_WLGKM(0);
                    unpack_mmac(a_reg, b0, C00, C10);
                    a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][1024 + row_id * 64 + col_id * 16]);
                    TRA122_WLGKM(0);
                    unpack_mmac(a_reg, b0, C01, C11);
                    a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][2048 + row_id * 64 + col_id * 16]);
                    if (pn) {
                        bload_x4<true>(b0, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                        TRA122_WVM(3);
                    } else {
                        TRA122_WVM(0);
                    }
                    TRA122_WLGKM(0);
                    unpack_mmac(a_reg, b1, C00, C10);
                    a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][3072 + row_id * 64 + col_id * 16]);
                    TRA122_WLGKM(0);
                    unpack_mmac(a_reg, b1, C01, C11);
                    if (pn) {
                        bload_x4<true>(b1, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                        TRA122_WVM(2);
                        __syncthreads();
                    }
                };
                #pragma unroll 1
                for (int k = 0; k < k_128 - 2; k += 2) {
                    step2(0, 1, true);
                    step2(1, 0, true);
                }
                step2(0, 1, true);
                step2(1, 0, false);
            }
        }

        const uint64_t ep_col = static_cast<uint64_t>(bidy) * BLOCK_N;
        const uint64_t bs_base = static_cast<uint64_t>(expert_id) * size_n + ep_col + warp_id * 32 + col_id * 8;
        const f32x4 bs_lo = *reinterpret_cast<const f32x4*>(&weight_scale[bs_base]);
        const f32x4 bs_hi = *reinterpret_cast<const f32x4*>(&weight_scale[bs_base + 4]);
        const u32x4 rsrc_out = make_rsrc(output + static_cast<uint64_t>(expert_id) * size_m * size_n + ep_col + warp_id * 32);
        const int col_boff = col_id * 16;

        auto store_mt = [&](const i32x4& c0, const i32x4& c1, int row) __attribute__((always_inline)) {
            const float a_s = input_scale[static_cast<uint64_t>(expert_id) * size_m + row];
            u16x8 packed;
            packed[0] = f32_to_out_u16<scalar_t>(static_cast<float>(c0[0]) * a_s * bs_lo[0]);
            packed[1] = f32_to_out_u16<scalar_t>(static_cast<float>(c1[0]) * a_s * bs_lo[1]);
            packed[2] = f32_to_out_u16<scalar_t>(static_cast<float>(c0[1]) * a_s * bs_lo[2]);
            packed[3] = f32_to_out_u16<scalar_t>(static_cast<float>(c1[1]) * a_s * bs_lo[3]);
            packed[4] = f32_to_out_u16<scalar_t>(static_cast<float>(c0[2]) * a_s * bs_hi[0]);
            packed[5] = f32_to_out_u16<scalar_t>(static_cast<float>(c1[2]) * a_s * bs_hi[1]);
            packed[6] = f32_to_out_u16<scalar_t>(static_cast<float>(c0[3]) * a_s * bs_hi[2]);
            packed[7] = f32_to_out_u16<scalar_t>(static_cast<float>(c1[3]) * a_s * bs_hi[3]);
            u32x4 pv;
            __builtin_memcpy(&pv, &packed, 16);
            bstore_x4<true>(pv, rsrc_out, 0, row * (static_cast<int>(size_n) * 2) + col_boff);
        };

        if (block_m_base + row_id < valid_m) {
            store_mt(C00, C10, block_m_base + row_id);
        }
        if (has_mt1 && block_m_base + 16 + row_id < valid_m) {
            store_mt(C01, C11, block_m_base + 16 + row_id);
        }

        if constexpr (ENABLE_OVERLAP) {
            TRA122_WVM(0);
            __syncthreads();
            if (tid == 0) {
                const int m_bands_per_expert = (static_cast<int>(size_m) + 63) >> 6;
                const int band_id = block_in_expert >> 1;
                int* slot = signal + expert_id * m_bands_per_expert + band_id;
                const int expert_tiles = (valid_m + BM - 1) >> 5;
                const int band_tiles = (expert_tiles - band_id * kTilesPerBand) < kTilesPerBand
                                           ? (expert_tiles - band_id * kTilesPerBand)
                                           : kTilesPerBand;
                const int old = atomicAdd(slot, 1);
                if (old + 1 == band_tiles * n_blocks && band_tiles < kTilesPerBand) {
                    atomicAdd(slot, (kTilesPerBand - band_tiles) * n_blocks);
                }
            }
        }
    }
}

// =========================================================================
// Fused W13 + SiLU-Clamp + Row-Amax Kernel (Adaptive BM16/32, paired Gate+Up)
//   - WARPS=4 (BLOCK_N=128, 18 blocks for N_half=2304): optimal for low-M & skewed decode
//   - WARPS=8 (BLOCK_N=256,  9 blocks for N_half=2304): optimal for M >= 16 dense decode
//   - Writes BF16 activated intermediate (half width N/2!) to ws_act with streaming SLC
//     and updates row_amax_u32 via relaxed agent atomicMax.
// =========================================================================
template <int WARPS, int MIN_WG>
__global__ void __launch_bounds__(WARPS * 64, MIN_WG)
w4a8_masked_adapt32_silu_amax_kernel(
    const int8_t* __restrict__ input,
    const int8_t* __restrict__ qweight,
    bhalf_t* __restrict__ ws_act,
    const float* __restrict__ input_scale,
    const float* __restrict__ weight_scale,
    const int32_t* __restrict__ masked_m,
    uint32_t* __restrict__ row_amax_u32,
    uint32_t size_m,
    uint32_t size_n,
    uint32_t size_k,
    uint32_t experts,
    float clamp_limit)
{
    static_assert(WARPS == 4 || WARPS == 8, "WARPS must be 4 or 8");
    constexpr int BM = 32;
    constexpr int BLOCK_N = WARPS * 32;

    const int tid = threadIdx.x;
    int warp_id = __builtin_hcu_readfirstlane(tid >> 6);
    int lane_id = tid & 63;
    int row_id  = lane_id & 15;
    int col_id  = lane_id >> 4;
    const int gw   = (WARPS == 8) ? (warp_id & 3) : warp_id;
    const int st_w = warp_id >> 2;

    const int n_half     = static_cast<int>(size_n) >> 1;
    const int n_blocks   = n_half / BLOCK_N;
    const int k_steps    = static_cast<int>(size_k) >> 6;
    const int k_stride_b = 32 * static_cast<int>(size_n);
    const int n_stride_b = n_half * 32;

    __shared__ alignas(16) int8_t s_a_lds[2][BM * 128];
    __shared__ int s_masked_m[256];
    __shared__ int s_prefix[257];
    __shared__ float s_amax[BM][WARPS];

    compute_prefix_lds<BM>(masked_m, s_masked_m, s_prefix,
                           static_cast<int>(experts), static_cast<int>(size_m),
                           n_blocks, tid);
    const int total_tasks = __builtin_hcu_readfirstlane(s_prefix[experts]);

    int scan_e = 0;
    const int v_off_b = warp_id * 1024 + row_id * 16 + col_id * 256;

    for (int task = blockIdx.x; task < total_tasks; task += gridDim.x) {
        while (scan_e + 1 < static_cast<int>(experts) && s_prefix[scan_e + 1] <= task) {
            scan_e++;
        }
        int expert_id       = __builtin_hcu_readfirstlane(scan_e);
        int valid_m         = __builtin_hcu_readfirstlane(s_masked_m[expert_id]);
        int local_tile      = task - s_prefix[expert_id];
        int block_in_expert = __builtin_hcu_readfirstlane(local_tile / n_blocks);
        int bidy            = __builtin_hcu_readfirstlane(local_tile - block_in_expert * n_blocks);
        int block_m_base    = block_in_expert * BM;
        const int active_rows = min(BM, valid_m - block_m_base);

        const u32x4 rsrc_a = make_rsrc(input + static_cast<uint64_t>(expert_id) * size_m * size_k);
        const uint64_t ep_col = static_cast<uint64_t>(bidy) * BLOCK_N;
        const uint64_t b_base = (static_cast<uint64_t>(size_n) * (size_k >> 1)) * expert_id + ep_col * 32;
        const u32x4 rsrc_b = make_rsrc(qweight + b_base);

        i32x4 C00 = {0, 0, 0, 0}, C10 = {0, 0, 0, 0}, C01 = {0, 0, 0, 0}, C11 = {0, 0, 0, 0};
        i32x4 D00 = {0, 0, 0, 0}, D10 = {0, 0, 0, 0}, D01 = {0, 0, 0, 0}, D11 = {0, 0, 0, 0};
        const int has_mt1 = __builtin_hcu_readfirstlane((valid_m > block_m_base + 16) ? 1 : 0);

        const int r0 = block_m_base + gw * 4 + col_id;
        const int r1 = block_m_base + 16 + gw * 4 + col_id;
        const int v_off_a0 = ((r0 < valid_m) ? r0 : block_m_base) * static_cast<int>(size_k) + row_id * 4;
        const int v_off_a1 = ((r1 < valid_m) ? r1 : block_m_base) * static_cast<int>(size_k) + row_id * 4;

        u32x4 a_reg, b00, b01, b10, b11;
        int a_off = 0, b_off = 0;
        const int k_128 = k_steps >> 1;

        auto load_b = [&](u32x4& x0, u32x4& x1) __attribute__((always_inline)) {
            bload_x4<true>(x0, rsrc_b, b_off, v_off_b);
            bload_x4<true>(x1, rsrc_b, b_off + n_stride_b, v_off_b);
            b_off += k_stride_b;
        };

        auto load_a1 = [&](int buf, int kb) __attribute__((always_inline)) {
            if constexpr (WARPS == 8) {
                bload_x1_lds(&s_a_lds[buf][st_w * 2048 + gw * 256], rsrc_a, kb + st_w * 64, v_off_a0);
            } else {
                bload_x1_lds(&s_a_lds[buf][0    + gw * 256], rsrc_a, kb + 0,  v_off_a0);
                bload_x1_lds(&s_a_lds[buf][2048 + gw * 256], rsrc_a, kb + 64, v_off_a0);
            }
        };
        auto load_a2 = [&](int buf, int kb) __attribute__((always_inline)) {
            if constexpr (WARPS == 8) {
                bload_x1_lds(&s_a_lds[buf][st_w * 2048 + gw * 256],        rsrc_a, kb + st_w * 64, v_off_a0);
                bload_x1_lds(&s_a_lds[buf][st_w * 2048 + 1024 + gw * 256], rsrc_a, kb + st_w * 64, v_off_a1);
            } else {
                bload_x1_lds(&s_a_lds[buf][0    + gw * 256], rsrc_a, kb + 0,  v_off_a0);
                bload_x1_lds(&s_a_lds[buf][1024 + gw * 256], rsrc_a, kb + 0,  v_off_a1);
                bload_x1_lds(&s_a_lds[buf][2048 + gw * 256], rsrc_a, kb + 64, v_off_a0);
                bload_x1_lds(&s_a_lds[buf][3072 + gw * 256], rsrc_a, kb + 64, v_off_a1);
            }
        };

        if (!has_mt1) {
            load_a1(0, a_off); a_off += 128;
            load_b(b00, b01); load_b(b10, b11);
            TRA122_WVM(4);
            __syncthreads();
            auto do_k1 = [&](int cb, int nb, bool pn) __attribute__((always_inline)) {
                a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][row_id * 64 + col_id * 16]);
                if (pn) {
                    load_a1(nb, a_off); a_off += 128;
                    if constexpr (WARPS == 8) TRA122_WVM(3); else TRA122_WVM(4);
                } else {
                    TRA122_WVM(2);
                }
                TRA122_WLGKM(0);
                unpack_mmac(a_reg, b00, C00, C10);
                unpack_mmac(a_reg, b01, C01, C11);
                a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][2048 + row_id * 64 + col_id * 16]);
                if (pn) {
                    load_b(b00, b01);
                    if constexpr (WARPS == 8) TRA122_WVM(3); else TRA122_WVM(4);
                } else {
                    TRA122_WVM(0);
                }
                TRA122_WLGKM(0);
                unpack_mmac(a_reg, b10, C00, C10);
                unpack_mmac(a_reg, b11, C01, C11);
                if (pn) { load_b(b10, b11); TRA122_WVM(4); __syncthreads(); }
            };
            #pragma unroll 1
            for (int k = 0; k < k_128 - 2; k += 2) {
                do_k1(0, 1, true);
                do_k1(1, 0, true);
            }
            do_k1(0, 1, true);
            do_k1(1, 0, false);
        } else {
            load_a2(0, a_off); a_off += 128;
            load_b(b00, b01); load_b(b10, b11);
            TRA122_WVM(4);
            __syncthreads();
            auto do_k2 = [&](int cb, int nb, bool pn) __attribute__((always_inline)) {
                a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][row_id * 64 + col_id * 16]);
                if (pn) {
                    load_a2(nb, a_off); a_off += 128;
                    if constexpr (WARPS == 8) TRA122_WVM(4); else TRA122_WVM(6);
                } else {
                    TRA122_WVM(2);
                }
                TRA122_WLGKM(0);
                unpack_mmac(a_reg, b00, C00, C10);
                unpack_mmac(a_reg, b01, C01, C11);
                a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][1024 + row_id * 64 + col_id * 16]);
                TRA122_WLGKM(0);
                unpack_mmac(a_reg, b00, D00, D10);
                unpack_mmac(a_reg, b01, D01, D11);
                a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][2048 + row_id * 64 + col_id * 16]);
                if (pn) {
                    load_b(b00, b01);
                    if constexpr (WARPS == 8) TRA122_WVM(4); else TRA122_WVM(6);
                } else {
                    TRA122_WVM(0);
                }
                TRA122_WLGKM(0);
                unpack_mmac(a_reg, b10, C00, C10);
                unpack_mmac(a_reg, b11, C01, C11);
                a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][3072 + row_id * 64 + col_id * 16]);
                TRA122_WLGKM(0);
                unpack_mmac(a_reg, b10, D00, D10);
                unpack_mmac(a_reg, b11, D01, D11);
                if (pn) { load_b(b10, b11); TRA122_WVM(4); __syncthreads(); }
            };
            #pragma unroll 1
            for (int k = 0; k < k_128 - 2; k += 2) {
                do_k2(0, 1, true);
                do_k2(1, 0, true);
            }
            do_k2(0, 1, true);
            do_k2(1, 0, false);
        }

        // Isolate K-loop registers from epilogue registers.
        asm volatile("" : "+v"(row_id), "+v"(col_id), "+v"(lane_id),
                          "+s"(expert_id), "+s"(bidy), "+s"(block_m_base), "+s"(valid_m) :: "memory");

        const uint64_t bs_gate_base = static_cast<uint64_t>(expert_id) * size_n + ep_col + warp_id * 32 + col_id * 8;
        const f32x4 bsg0 = *reinterpret_cast<const f32x4*>(&weight_scale[bs_gate_base]);
        const f32x4 bsg1 = *reinterpret_cast<const f32x4*>(&weight_scale[bs_gate_base + 4]);
        const f32x4 bsu0 = *reinterpret_cast<const f32x4*>(&weight_scale[bs_gate_base + n_half]);
        const f32x4 bsu1 = *reinterpret_cast<const f32x4*>(&weight_scale[bs_gate_base + n_half + 4]);
        const uint64_t act_expert_base = static_cast<uint64_t>(expert_id) * size_m * n_half;
        const u32x4 rsrc_ws = make_rsrc(ws_act + act_expert_base + ep_col + warp_id * 32);

        auto do_epi_tile = [&](const i32x4& g0, const i32x4& g1,
                               const i32x4& u0, const i32x4& u1, int mt_off) __attribute__((always_inline)) {
            const int row = block_m_base + mt_off + row_id;
            float lam = 0.0f;
            if (row < valid_m) {
                const float a_s = input_scale[static_cast<uint64_t>(expert_id) * size_m + row];
                u16x8 packed;
                auto elem = [&](int cg, int cu, float sg, float su, int i) __attribute__((always_inline)) {
                    uint16_t v = clamped_silu_mul_bf16_u16(
                        static_cast<float>(cg) * a_s * sg,
                        static_cast<float>(cu) * a_s * su,
                        clamp_limit);
                    packed[i] = v;
                    lam = fmaxf(lam, fabsf(bf16_u16_to_f32(v)));
                };
                elem(g0[0], u0[0], bsg0[0], bsu0[0], 0);
                elem(g1[0], u1[0], bsg0[1], bsu0[1], 1);
                elem(g0[1], u0[1], bsg0[2], bsu0[2], 2);
                elem(g1[1], u1[1], bsg0[3], bsu0[3], 3);
                elem(g0[2], u0[2], bsg1[0], bsu1[0], 4);
                elem(g1[2], u1[2], bsg1[1], bsu1[1], 5);
                elem(g0[3], u0[3], bsg1[2], bsu1[2], 6);
                elem(g1[3], u1[3], bsg1[3], bsu1[3], 7);
                u32x4 pv;
                __builtin_memcpy(&pv, &packed, 16);
                bstore_x4<true>(pv, rsrc_ws, 0, row * (n_half * 2) + col_id * 16);
            }
            lam = fmaxf(lam, __shfl_xor(lam, 16));
            lam = fmaxf(lam, __shfl_xor(lam, 32));
            if (col_id == 0) s_amax[mt_off + row_id][warp_id] = lam;
        };

        do_epi_tile(C00, C10, C01, C11, 0);
        if (has_mt1) {
            do_epi_tile(D00, D10, D01, D11, 16);
        }
        __syncthreads();

        if (tid < active_rows) {
            float m = s_amax[tid][0];
            #pragma unroll
            for (int w = 1; w < WARPS; ++w) {
                m = fmaxf(m, s_amax[tid][w]);
            }
            const uint64_t r_idx = static_cast<uint64_t>(expert_id) * size_m + (block_m_base + tid);
            __hip_atomic_fetch_max(
                &row_amax_u32[r_idx], __float_as_uint(m),
                __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

// =========================================================================
// Self-resetting Per-Token INT8 Quantization Kernel (reads ws_act + row_amax)
//   - Resets row_amax_u32[row_idx] = 0 for every active row (HIP Graph replay safe!)
//   - Specialized fastpath for n_half == 2304 (2048 + 256), plus general n_half % 8 == 0
// =========================================================================
__global__ void __launch_bounds__(256, 4)
w4a8_masked_quant_only_kernel(
    const bhalf_t* __restrict__ ws_act,
    uint32_t* __restrict__ row_amax_u32,
    int8_t* __restrict__ mid_i8,
    float* __restrict__ mid_scale,
    const int32_t* __restrict__ masked_m,
    uint32_t size_m,
    uint32_t n_half)
{
    const int e = blockIdx.x;
    const int end = min(max(masked_m[e], 0), static_cast<int>(size_m));
    int row = blockIdx.y;
    if (row >= end) return;

    const int tid = threadIdx.x;
    __shared__ float s_inv;

    if (n_half == 2304) {
        const bool has_tail = (tid < 32);
        for (; row < end; row += gridDim.y) {
            const uint64_t row_idx = static_cast<uint64_t>(e) * size_m + row;
            if (tid == 0) {
                uint32_t abits = row_amax_u32[row_idx];
                row_amax_u32[row_idx] = 0u;
                float row_amax = fmaxf(__uint_as_float(abits), 1.0e-10f);
                mid_scale[row_idx] = __fdiv_rn(row_amax, 127.0f);
                s_inv = __fdiv_rn(127.0f, row_amax);
            }
            const u32x4 rsrc_a = make_rsrc(ws_act + row_idx * 2304);
            const u32x4 rsrc_q = make_rsrc(mid_i8 + row_idx * 2304);
            u32x4 a0, a1;
            bload_x4<true>(a0, rsrc_a, 0, tid * 16);
            if (has_tail) bload_x4<true>(a1, rsrc_a, 0, (tid + 256) * 16);
            __syncthreads();
            const float inv = s_inv;
            TRA122_WVM(0);
            bstore_x2<false>(pack_8bf16_to_i8(a0, inv), rsrc_q, 0, tid * 8);
            if (has_tail) bstore_x2<false>(pack_8bf16_to_i8(a1, inv), rsrc_q, 0, (tid + 256) * 8);
            __syncthreads();
        }
    } else {
        const int n_vec8 = static_cast<int>(n_half) >> 3;
        for (; row < end; row += gridDim.y) {
            const uint64_t row_idx = static_cast<uint64_t>(e) * size_m + row;
            if (tid == 0) {
                uint32_t abits = row_amax_u32[row_idx];
                row_amax_u32[row_idx] = 0u;
                float row_amax = fmaxf(__uint_as_float(abits), 1.0e-10f);
                mid_scale[row_idx] = __fdiv_rn(row_amax, 127.0f);
                s_inv = __fdiv_rn(127.0f, row_amax);
            }
            __syncthreads();
            const float inv = s_inv;
            const u32x4 rsrc_a = make_rsrc(ws_act + row_idx * n_half);
            const u32x4 rsrc_q = make_rsrc(mid_i8 + row_idx * n_half);
            for (int v = tid; v < n_vec8; v += 256) {
                u32x4 a0;
                bload_x4<true>(a0, rsrc_a, 0, v * 16);
                TRA122_WVM(0);
                bstore_x2<false>(pack_8bf16_to_i8(a0, inv), rsrc_q, 0, v * 8);
            }
            __syncthreads();
        }
    }
}

#undef TRA122_WVM
#undef TRA122_WLGKM

}  // namespace w4a8_masked_adapt32_fused
}  // namespace gfx936_gfx938_shared
