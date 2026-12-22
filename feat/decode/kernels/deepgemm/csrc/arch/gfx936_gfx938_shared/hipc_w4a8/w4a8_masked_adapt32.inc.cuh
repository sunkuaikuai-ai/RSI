#pragma once

#include "hipc_w4a8/w4a8_intrinsics.h"
#include <cstdint>

namespace gfx936_gfx938_shared {
namespace w4a8_masked_adapt32 {

using i32x4 = ::intx4;
using u32x4 = ::vec4_uint;
using f32x4 = ::vec<float, 4>;
using i8x8  = ::vec<int8_t, 8>;
using u16x8 = ::vec<uint16_t, 8>;

__device__ __forceinline__ u32x4 make_rsrc(const void* ptr, uint32_t size_bytes) {
    uint64_t p = reinterpret_cast<uint64_t>(ptr);
    u32x4 r;
    r[0] = __builtin_hcu_readfirstlane(static_cast<uint32_t>(p));
    r[1] = __builtin_hcu_readfirstlane(static_cast<uint32_t>(p >> 32));
    r[2] = __builtin_hcu_readfirstlane(size_bytes);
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
    { uint32_t pv = b_raw[0]; bv.u[0] = pv & 0xf0f0f0f0u; bv.u[1] = (pv << 4) & 0xf0f0f0f0u; ::mmac(av0.v, bv.v, c0); }
    { uint32_t pv = b_raw[1]; bv.u[0] = pv & 0xf0f0f0f0u; bv.u[1] = (pv << 4) & 0xf0f0f0f0u; ::mmac(av1.v, bv.v, c0); }
    { uint32_t pv = b_raw[2]; bv.u[0] = pv & 0xf0f0f0f0u; bv.u[1] = (pv << 4) & 0xf0f0f0f0u; ::mmac(av0.v, bv.v, c1); }
    { uint32_t pv = b_raw[3]; bv.u[0] = pv & 0xf0f0f0f0u; bv.u[1] = (pv << 4) & 0xf0f0f0f0u; ::mmac(av1.v, bv.v, c1); }
}

template <typename scalar_t>
__device__ __forceinline__ uint16_t f32_to_out_u16(float x) {
    scalar_t val = ::b32_to_b16<scalar_t>(x);
    uint16_t bits;
    __builtin_memcpy(&bits, &val, sizeof(bits));
    return bits;
}

template <int BM>
__device__ __forceinline__ void compute_prefix_lds(
    const int32_t* __restrict__ masked_m,
    int* s_masked_m, int* s_prefix,
    int experts, int size_m, int n_blocks, int tid)
{
    if (experts <= 0) {
        if (tid == 0) s_prefix[0] = 0;
        __syncthreads();
        return;
    }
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
        const int tile_valid_rows = __builtin_hcu_readfirstlane(
            (valid_m - block_m_base < BM) ? (valid_m - block_m_base) : BM);

        const int64_t a_expert_base =
            static_cast<int64_t>(expert_id) * static_cast<int64_t>(size_m) *
            static_cast<int64_t>(size_k);
        const int64_t a_tile_base =
            a_expert_base +
            static_cast<int64_t>(block_m_base) * static_cast<int64_t>(size_k);
        const uint32_t a_tile_bytes = static_cast<uint32_t>(
            static_cast<int64_t>(tile_valid_rows) * static_cast<int64_t>(size_k));
        const u32x4 rsrc_a = make_rsrc(input + a_tile_base, a_tile_bytes);

        const uint64_t b_tile_col = static_cast<uint64_t>(bidy) * BLOCK_N;
        const uint64_t b_expert_bytes = static_cast<uint64_t>(size_n) * (size_k >> 1);
        const uint64_t b_tile_offset = b_tile_col * 32;
        const uint64_t b_base = b_expert_bytes * expert_id + b_tile_offset;
        const u32x4 rsrc_b = make_rsrc(
            qweight + b_base, static_cast<uint32_t>(b_expert_bytes - b_tile_offset));

        const int local_r0 = gw * 4 + col_id;
        const int local_r1 = 16 + gw * 4 + col_id;
        const int v_off_a0 = ((local_r0 < tile_valid_rows) ? local_r0 : 0) * static_cast<int>(size_k) + row_id * 4;
        const int v_off_a1 = ((local_r1 < tile_valid_rows) ? local_r1 : 0) * static_cast<int>(size_k) + row_id * 4;

        i32x4 C00 = {0, 0, 0, 0}, C10 = {0, 0, 0, 0};
        i32x4 C01 = {0, 0, 0, 0}, C11 = {0, 0, 0, 0};
        const int has_mt1 = __builtin_hcu_readfirstlane((tile_valid_rows > 16) ? 1 : 0);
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
        const float* bs_ptr = weight_scale + static_cast<uint64_t>(expert_id) * size_n + ep_col + warp_id * 32 + col_id * 8;
        const f32x4 bs_lo = {bs_ptr[0], bs_ptr[1], bs_ptr[2], bs_ptr[3]};
        const f32x4 bs_hi = {bs_ptr[4], bs_ptr[5], bs_ptr[6], bs_ptr[7]};

        const int64_t out_expert_base =
            static_cast<int64_t>(expert_id) * static_cast<int64_t>(size_m) *
            static_cast<int64_t>(size_n);
        const int64_t out_tile_base =
            out_expert_base +
            static_cast<int64_t>(block_m_base) * static_cast<int64_t>(size_n) +
            static_cast<int64_t>(ep_col) + static_cast<int64_t>(warp_id) * 32;
        const uint32_t out_tile_bytes = static_cast<uint32_t>(
            (static_cast<int64_t>(tile_valid_rows) * static_cast<int64_t>(size_n) -
             static_cast<int64_t>(ep_col) - static_cast<int64_t>(warp_id) * 32) *
            static_cast<int64_t>(sizeof(scalar_t)));
        const u32x4 rsrc_out = make_rsrc(output + out_tile_base, out_tile_bytes);
        const int col_boff = col_id * 16;

        auto store_mt = [&](const i32x4& c0, const i32x4& c1, int row_in_tile) __attribute__((always_inline)) {
            const float a_s = input_scale[
                static_cast<int64_t>(expert_id) * static_cast<int64_t>(size_m) +
                static_cast<int64_t>(block_m_base) + static_cast<int64_t>(row_in_tile)];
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
            bstore_x4<true>(
                pv, rsrc_out, 0,
                row_in_tile * (static_cast<int>(size_n) * static_cast<int>(sizeof(scalar_t))) + col_boff);
        };

        if (row_id < tile_valid_rows) {
            store_mt(C00, C10, row_id);
        }
        if (has_mt1 && 16 + row_id < tile_valid_rows) {
            store_mt(C01, C11, 16 + row_id);
        }

        if constexpr (ENABLE_OVERLAP) {
            TRA122_WVM(0);
            __syncthreads();
            if (tid == 0) {
                const int64_t m_bands_per_expert = (static_cast<int64_t>(size_m) + 63) >> 6;
                const int band_id = block_in_expert >> 1;
                int* slot = signal + static_cast<int64_t>(expert_id) * m_bands_per_expert + band_id;
                const int expert_tiles = static_cast<int>((static_cast<int64_t>(valid_m) + BM - 1) >> 5);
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

#undef TRA122_WVM
#undef TRA122_WLGKM

}  // namespace w4a8_masked_adapt32
}  // namespace gfx936_gfx938_shared
