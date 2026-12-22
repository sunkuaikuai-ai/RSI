#!/usr/bin/env python3
"""Ablate DeepGEMM W4A8 W13_fused, quant_only, and W2 kernels on nmz30 HCU[2] with bit-exact parity."""
import os, sys
LANE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(LANE, "deepgemm"))

import torch
import deepgemm
from torch.utils.cpp_extension import load_inline

dev = torch.device("cuda:0")
FUSED_INC = os.path.join(LANE, "deepgemm/csrc/arch/gfx936_gfx938_shared/hipc_w4a8/w4a8_masked_adapt32_fused.inc.cuh")

SRC = rf'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include "{FUSED_INC}"

namespace dg_v2 {{
using namespace gfx936_gfx938_shared::w4a8_masked_adapt32_fused;

#define V2_WVM(X) do {{ __builtin_hcu_sched_barrier(0); asm volatile("s_waitcnt vmcnt(" #X ")\n\t" ::: "memory"); __builtin_hcu_sched_barrier(0); }} while(0)
#define V2_WLGKM(X) do {{ __builtin_hcu_sched_barrier(0); asm volatile("s_waitcnt lgkmcnt(" #X ")\n\t" ::: "memory"); __builtin_hcu_sched_barrier(0); }} while(0)

// Interleaved unpack_mmac for W2 single M-tile (zero s_nop 1 on C0/C1 + minimal bv VGPRs!)
__device__ __forceinline__ void unpack_mmac_interleaved_1mt(
    const u32x4& a_raw, const u32x4& b_raw, i32x4& c0, i32x4& c1)
{{
    union {{ uint32_t u[2]; i8x8 v; }} av0, av1, bv0, bv1;
    av0.u[0] = a_raw[0]; av0.u[1] = a_raw[1];
    av1.u[0] = a_raw[2]; av1.u[1] = a_raw[3];
    {{
        uint32_t p0 = b_raw[0], p2 = b_raw[2];
        bv0.u[0] = p0 & 0xf0f0f0f0u; bv0.u[1] = (p0 << 4) & 0xf0f0f0f0u;
        bv1.u[0] = p2 & 0xf0f0f0f0u; bv1.u[1] = (p2 << 4) & 0xf0f0f0f0u;
        __builtin_hcu_sched_barrier(0);
        c0 = __builtin_hcu_mmac_i32_16x16x32_i8(av0.v, bv0.v, c0);
        c1 = __builtin_hcu_mmac_i32_16x16x32_i8(av0.v, bv1.v, c1);
        __builtin_hcu_sched_barrier(0);
    }}
    {{
        uint32_t p1 = b_raw[1], p3 = b_raw[3];
        bv0.u[0] = p1 & 0xf0f0f0f0u; bv0.u[1] = (p1 << 4) & 0xf0f0f0f0u;
        bv1.u[0] = p3 & 0xf0f0f0f0u; bv1.u[1] = (p3 << 4) & 0xf0f0f0f0u;
        __builtin_hcu_sched_barrier(0);
        c0 = __builtin_hcu_mmac_i32_16x16x32_i8(av1.v, bv0.v, c0);
        c1 = __builtin_hcu_mmac_i32_16x16x32_i8(av1.v, bv1.v, c1);
        __builtin_hcu_sched_barrier(0);
    }}
}}

// Shared-B interleaved unpack_mmac for 2 M-tiles (unpacks b ONCE across mt0 & mt1!)
__device__ __forceinline__ void unpack_mmac_interleaved_2mt(
    const u32x4& a0, const u32x4& a1, const u32x4& b_raw,
    i32x4& c00, i32x4& c10, i32x4& c01, i32x4& c11)
{{
    union {{ uint32_t u[2]; i8x8 v; }} a0v0, a0v1, a1v0, a1v1, bv;
    a0v0.u[0] = a0[0]; a0v0.u[1] = a0[1];
    a0v1.u[0] = a0[2]; a0v1.u[1] = a0[3];
    a1v0.u[0] = a1[0]; a1v0.u[1] = a1[1];
    a1v1.u[0] = a1[2]; a1v1.u[1] = a1[3];

    #define STEP_2MT(IDX, AV0, AV1, C_A, C_B) do {{ \
        uint32_t pv = b_raw[IDX]; \
        bv.u[0] = pv & 0xf0f0f0f0u; bv.u[1] = (pv << 4) & 0xf0f0f0f0u; \
        __builtin_hcu_sched_barrier(0); \
        C_A = __builtin_hcu_mmac_i32_16x16x32_i8(AV0.v, bv.v, C_A); \
        C_B = __builtin_hcu_mmac_i32_16x16x32_i8(AV1.v, bv.v, C_B); \
        __builtin_hcu_sched_barrier(0); \
    }} while(0)

    STEP_2MT(0, a0v0, a1v0, c00, c01);
    STEP_2MT(2, a0v0, a1v0, c10, c11);
    STEP_2MT(1, a0v1, a1v1, c00, c01);
    STEP_2MT(3, a0v1, a1v1, c10, c11);
    #undef STEP_2MT
}}

// Interleaved Gate+Up unpack_mmac for W13_fused (1 M-tile): interleaves Gate/Up to kill s_nop + keep bv <= 2 VGPRs!
__device__ __forceinline__ void unpack_mmac_gu_1mt(
    const u32x4& a_raw, const u32x4& bg, const u32x4& bu,
    i32x4& g0, i32x4& g1, i32x4& u0, i32x4& u1)
{{
    union {{ uint32_t u[2]; i8x8 v; }} av0, av1, bv;
    av0.u[0] = a_raw[0]; av0.u[1] = a_raw[1];
    av1.u[0] = a_raw[2]; av1.u[1] = a_raw[3];

    #define STEP_GU(BRAW, AV, ACC) do {{ \
        uint32_t pv = BRAW; \
        bv.u[0] = pv & 0xf0f0f0f0u; bv.u[1] = (pv << 4) & 0xf0f0f0f0u; \
        __builtin_hcu_sched_barrier(0); \
        ACC = __builtin_hcu_mmac_i32_16x16x32_i8(AV.v, bv.v, ACC); \
        __builtin_hcu_sched_barrier(0); \
    }} while(0)

    STEP_GU(bg[0], av0, g0);
    STEP_GU(bu[0], av0, u0);
    STEP_GU(bg[2], av0, g1);
    STEP_GU(bu[2], av0, u1);
    STEP_GU(bg[1], av1, g0);
    STEP_GU(bu[1], av1, u0);
    STEP_GU(bg[3], av1, g1);
    STEP_GU(bu[3], av1, u1);
    #undef STEP_GU
}}

// Shared Gate+Up 2 M-tiles: unpacks each Gate & Up word ONCE across C & D!
__device__ __forceinline__ void unpack_mmac_gu_2mt(
    const u32x4& a0, const u32x4& a1, const u32x4& bg, const u32x4& bu,
    i32x4& cg0, i32x4& cg1, i32x4& cu0, i32x4& cu1,
    i32x4& dg0, i32x4& dg1, i32x4& du0, i32x4& du1)
{{
    union {{ uint32_t u[2]; i8x8 v; }} a0v0, a0v1, a1v0, a1v1, bv;
    a0v0.u[0] = a0[0]; a0v0.u[1] = a0[1];
    a0v1.u[0] = a0[2]; a0v1.u[1] = a0[3];
    a1v0.u[0] = a1[0]; a1v0.u[1] = a1[1];
    a1v1.u[0] = a1[2]; a1v1.u[1] = a1[3];

    #define STEP_GU2(BRAW, AV0, AV1, CACC, DACC) do {{ \
        uint32_t pv = BRAW; \
        bv.u[0] = pv & 0xf0f0f0f0u; bv.u[1] = (pv << 4) & 0xf0f0f0f0u; \
        __builtin_hcu_sched_barrier(0); \
        CACC = __builtin_hcu_mmac_i32_16x16x32_i8(AV0.v, bv.v, CACC); \
        DACC = __builtin_hcu_mmac_i32_16x16x32_i8(AV1.v, bv.v, DACC); \
        __builtin_hcu_sched_barrier(0); \
    }} while(0)

    STEP_GU2(bg[0], a0v0, a1v0, cg0, dg0);
    STEP_GU2(bu[0], a0v0, a1v0, cu0, du0);
    STEP_GU2(bg[2], a0v0, a1v0, cg1, dg1);
    STEP_GU2(bu[2], a0v0, a1v0, cu1, du1);
    STEP_GU2(bg[1], a0v1, a1v1, cg0, dg0);
    STEP_GU2(bu[1], a0v1, a1v1, cu0, du0);
    STEP_GU2(bg[3], a0v1, a1v1, cg1, dg1);
    STEP_GU2(bu[3], a0v1, a1v1, cu1, du1);
    #undef STEP_GU2
}}

// =========================================================================
// Optimized W13 Fused Kernel (<= 64 VGPRs -> MIN_WG 3 or 4, optional L2 ws_act)
// =========================================================================
template <int WARPS, int MIN_WG, bool WS_SLC>
__global__ void __launch_bounds__(WARPS * 64, MIN_WG)
silu_amax_v2_kernel(
    const int8_t* __restrict__ input,
    const int8_t* __restrict__ qweight,
    bhalf_t* __restrict__ ws_act,
    const float* __restrict__ input_scale,
    const float* __restrict__ weight_scale,
    const int32_t* __restrict__ masked_m,
    uint32_t* __restrict__ row_amax_u32,
    uint32_t size_m, uint32_t size_n, uint32_t size_k, uint32_t experts, float clamp_limit)
{{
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

    alignas(16) __shared__ int8_t s_a_lds[2][BM * 128];
    __shared__ int s_masked_m[256];
    __shared__ int s_prefix[257];
    __shared__ float s_amax[BM][WARPS];

    compute_prefix_lds<BM>(masked_m, s_masked_m, s_prefix, int(experts), int(size_m), n_blocks, tid);
    const int total_tasks = __builtin_hcu_readfirstlane(s_prefix[experts]);

    int scan_e = 0;
    const int v_off_b = warp_id * 1024 + row_id * 16 + col_id * 256;

    for (int task = blockIdx.x; task < total_tasks; task += gridDim.x) {{
        while (scan_e + 1 < int(experts) && s_prefix[scan_e + 1] <= task) scan_e++;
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

        i32x4 C00 = {{0,0,0,0}}, C10 = {{0,0,0,0}}, C01 = {{0,0,0,0}}, C11 = {{0,0,0,0}};
        i32x4 D00 = {{0,0,0,0}}, D10 = {{0,0,0,0}}, D01 = {{0,0,0,0}}, D11 = {{0,0,0,0}};
        const int has_mt1 = __builtin_hcu_readfirstlane((valid_m > block_m_base + 16) ? 1 : 0);

        const int r0 = block_m_base + gw * 4 + col_id;
        const int r1 = block_m_base + 16 + gw * 4 + col_id;
        const int v_off_a0 = ((r0 < valid_m) ? r0 : block_m_base) * int(size_k) + row_id * 4;
        const int v_off_a1 = ((r1 < valid_m) ? r1 : block_m_base) * int(size_k) + row_id * 4;

        u32x4 b00, b01, b10, b11;
        int a_off = 0, b_off = 0;
        const int k_128 = k_steps >> 1;

        auto load_b = [&](u32x4& x0, u32x4& x1) __attribute__((always_inline)) {{
            bload_x4<true>(x0, rsrc_b, b_off, v_off_b);
            bload_x4<true>(x1, rsrc_b, b_off + n_stride_b, v_off_b);
            b_off += k_stride_b;
        }};
        auto load_a1 = [&](int buf, int kb) __attribute__((always_inline)) {{
            if constexpr (WARPS == 8) {{
                bload_x1_lds(&s_a_lds[buf][st_w * 2048 + gw * 256], rsrc_a, kb + st_w * 64, v_off_a0);
            }} else {{
                bload_x1_lds(&s_a_lds[buf][0    + gw * 256], rsrc_a, kb + 0,  v_off_a0);
                bload_x1_lds(&s_a_lds[buf][2048 + gw * 256], rsrc_a, kb + 64, v_off_a0);
            }}
        }};
        auto load_a2 = [&](int buf, int kb) __attribute__((always_inline)) {{
            if constexpr (WARPS == 8) {{
                bload_x1_lds(&s_a_lds[buf][st_w * 2048 + gw * 256],        rsrc_a, kb + st_w * 64, v_off_a0);
                bload_x1_lds(&s_a_lds[buf][st_w * 2048 + 1024 + gw * 256], rsrc_a, kb + st_w * 64, v_off_a1);
            }} else {{
                bload_x1_lds(&s_a_lds[buf][0    + gw * 256], rsrc_a, kb + 0,  v_off_a0);
                bload_x1_lds(&s_a_lds[buf][1024 + gw * 256], rsrc_a, kb + 0,  v_off_a1);
                bload_x1_lds(&s_a_lds[buf][2048 + gw * 256], rsrc_a, kb + 64, v_off_a0);
                bload_x1_lds(&s_a_lds[buf][3072 + gw * 256], rsrc_a, kb + 64, v_off_a1);
            }}
        }};

        if (!has_mt1) {{
            u32x4 a_reg;
            load_a1(0, a_off); a_off += 128;
            load_b(b00, b01); load_b(b10, b11);
            V2_WVM(4);
            __syncthreads();
            auto do_k1 = [&](int cb, int nb, bool pn) __attribute__((always_inline)) {{
                a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][row_id * 64 + col_id * 16]);
                if (pn) {{ load_a1(nb, a_off); a_off += 128; if constexpr (WARPS == 8) V2_WVM(3); else V2_WVM(4); }}
                else V2_WVM(2);
                V2_WLGKM(0);
                unpack_mmac_gu_1mt(a_reg, b00, b01, C00, C10, C01, C11);
                a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][2048 + row_id * 64 + col_id * 16]);
                if (pn) {{ load_b(b00, b01); if constexpr (WARPS == 8) V2_WVM(3); else V2_WVM(4); }}
                else V2_WVM(0);
                V2_WLGKM(0);
                unpack_mmac_gu_1mt(a_reg, b10, b11, C00, C10, C01, C11);
                if (pn) {{ load_b(b10, b11); V2_WVM(4); __syncthreads(); }}
            }};
            #pragma unroll 1
            for (int k = 0; k < k_128 - 2; k += 2) {{ do_k1(0, 1, true); do_k1(1, 0, true); }}
            do_k1(0, 1, true); do_k1(1, 0, false);
        }} else {{
            u32x4 a0_reg, a1_reg;
            load_a2(0, a_off); a_off += 128;
            load_b(b00, b01); load_b(b10, b11);
            V2_WVM(4);
            __syncthreads();
            auto do_k2 = [&](int cb, int nb, bool pn) __attribute__((always_inline)) {{
                a0_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][row_id * 64 + col_id * 16]);
                a1_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][1024 + row_id * 64 + col_id * 16]);
                if (pn) {{ load_a2(nb, a_off); a_off += 128; if constexpr (WARPS == 8) V2_WVM(4); else V2_WVM(6); }}
                else V2_WVM(2);
                V2_WLGKM(0);
                unpack_mmac_gu_2mt(a0_reg, a1_reg, b00, b01, C00, C10, C01, C11, D00, D10, D01, D11);
                a0_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][2048 + row_id * 64 + col_id * 16]);
                a1_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][3072 + row_id * 64 + col_id * 16]);
                if (pn) {{ load_b(b00, b01); if constexpr (WARPS == 8) V2_WVM(4); else V2_WVM(6); }}
                else V2_WVM(0);
                V2_WLGKM(0);
                unpack_mmac_gu_2mt(a0_reg, a1_reg, b10, b11, C00, C10, C01, C11, D00, D10, D01, D11);
                if (pn) {{ load_b(b10, b11); V2_WVM(4); __syncthreads(); }}
            }};
            #pragma unroll 1
            for (int k = 0; k < k_128 - 2; k += 2) {{ do_k2(0, 1, true); do_k2(1, 0, true); }}
            do_k2(0, 1, true); do_k2(1, 0, false);
        }}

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
                               const i32x4& u0, const i32x4& u1, int mt_off) __attribute__((always_inline)) {{
            const int row = block_m_base + mt_off + row_id;
            float lam = 0.0f;
            if (row < valid_m) {{
                const float a_s = input_scale[static_cast<uint64_t>(expert_id) * size_m + row];
                u16x8 packed;
                auto elem = [&](int cg, int cu, float sg, float su, int i) __attribute__((always_inline)) {{
                    uint16_t v = clamped_silu_mul_bf16_u16(float(cg)*a_s*sg, float(cu)*a_s*su, clamp_limit);
                    packed[i] = v;
                    lam = fmaxf(lam, fabsf(bf16_u16_to_f32(v)));
                }};
                elem(g0[0], u0[0], bsg0[0], bsu0[0], 0); elem(g1[0], u1[0], bsg0[1], bsu0[1], 1);
                elem(g0[1], u0[1], bsg0[2], bsu0[2], 2); elem(g1[1], u1[1], bsg0[3], bsu0[3], 3);
                elem(g0[2], u0[2], bsg1[0], bsu1[0], 4); elem(g1[2], u1[2], bsg1[1], bsu1[1], 5);
                elem(g0[3], u0[3], bsg1[2], bsu1[2], 6); elem(g1[3], u1[3], bsg1[3], bsu1[3], 7);
                u32x4 pv; __builtin_memcpy(&pv, &packed, 16);
                bstore_x4<WS_SLC>(pv, rsrc_ws, 0, row * (n_half * 2) + col_id * 16);
            }}
            lam = fmaxf(lam, __shfl_xor(lam, 16));
            lam = fmaxf(lam, __shfl_xor(lam, 32));
            if (col_id == 0) s_amax[mt_off + row_id][warp_id] = lam;
        }};
        do_epi_tile(C00, C10, C01, C11, 0);
        if (has_mt1) do_epi_tile(D00, D10, D01, D11, 16);
        __syncthreads();
        if (tid < active_rows) {{
            float m = s_amax[tid][0];
            #pragma unroll
            for (int w = 1; w < WARPS; ++w) m = fmaxf(m, s_amax[tid][w]);
            const uint64_t r_idx = static_cast<uint64_t>(expert_id) * size_m + (block_m_base + tid);
            __hip_atomic_fetch_max(&row_amax_u32[r_idx], __float_as_uint(m), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }}
    }}
}}

// =========================================================================
// Compact Persistent Active-Row Quant Kernel (ZERO empty expert CTAs!)
// =========================================================================
template<bool WS_SLC>
__global__ void __launch_bounds__(256, 4)
quant_only_compact_kernel(
    const bhalf_t* __restrict__ ws_act,
    uint32_t* __restrict__ row_amax_u32,
    int8_t* __restrict__ mid_i8,
    float* __restrict__ mid_scale,
    const int32_t* __restrict__ masked_m,
    uint32_t experts, uint32_t size_m, uint32_t n_half)
{{
    const int tid = threadIdx.x;
    __shared__ int s_masked_m[256];
    __shared__ int s_prefix[257];
    __shared__ float s_inv;

    compute_prefix_lds<1>(masked_m, s_masked_m, s_prefix, int(experts), int(size_m), 1, tid);
    const int total_rows = __builtin_hcu_readfirstlane(s_prefix[experts]);
    int scan_e = 0;

    if (n_half == 2304) {{
        const bool has_tail = (tid < 32);
        for (int task = blockIdx.x; task < total_rows; task += gridDim.x) {{
            while (scan_e + 1 < int(experts) && s_prefix[scan_e + 1] <= task) scan_e++;
            const int e = __builtin_hcu_readfirstlane(scan_e);
            const int row = task - s_prefix[e];
            const uint64_t row_idx = static_cast<uint64_t>(e) * size_m + row;
            if (tid == 0) {{
                uint32_t abits = row_amax_u32[row_idx];
                row_amax_u32[row_idx] = 0u;
                float row_amax = fmaxf(__uint_as_float(abits), 1.0e-10f);
                mid_scale[row_idx] = __fdiv_rn(row_amax, 127.0f);
                s_inv = __fdiv_rn(127.0f, row_amax);
            }}
            const u32x4 rsrc_a = make_rsrc(ws_act + row_idx * 2304);
            const u32x4 rsrc_q = make_rsrc(mid_i8 + row_idx * 2304);
            u32x4 a0, a1;
            bload_x4<WS_SLC>(a0, rsrc_a, 0, tid * 16);
            if (has_tail) bload_x4<WS_SLC>(a1, rsrc_a, 0, (tid + 256) * 16);
            __syncthreads();
            const float inv = s_inv;
            V2_WVM(0);
            bstore_x2<false>(pack_8bf16_to_i8(a0, inv), rsrc_q, 0, tid * 8);
            if (has_tail) bstore_x2<false>(pack_8bf16_to_i8(a1, inv), rsrc_q, 0, (tid + 256) * 8);
            if (task + int(gridDim.x) < total_rows) __syncthreads();
        }}
    }} else {{
        const int n_vec8 = int(n_half) >> 3;
        for (int task = blockIdx.x; task < total_rows; task += gridDim.x) {{
            while (scan_e + 1 < int(experts) && s_prefix[scan_e + 1] <= task) scan_e++;
            const int e = __builtin_hcu_readfirstlane(scan_e);
            const int row = task - s_prefix[e];
            const uint64_t row_idx = static_cast<uint64_t>(e) * size_m + row;
            if (tid == 0) {{
                uint32_t abits = row_amax_u32[row_idx];
                row_amax_u32[row_idx] = 0u;
                float row_amax = fmaxf(__uint_as_float(abits), 1.0e-10f);
                mid_scale[row_idx] = __fdiv_rn(row_amax, 127.0f);
                s_inv = __fdiv_rn(127.0f, row_amax);
            }}
            __syncthreads();
            const float inv = s_inv;
            const u32x4 rsrc_a = make_rsrc(ws_act + row_idx * n_half);
            const u32x4 rsrc_q = make_rsrc(mid_i8 + row_idx * n_half);
            for (int v = tid; v < n_vec8; v += 256) {{
                u32x4 a0;
                bload_x4<WS_SLC>(a0, rsrc_a, 0, v * 16);
                V2_WVM(0);
                bstore_x2<false>(pack_8bf16_to_i8(a0, inv), rsrc_q, 0, v * 8);
            }}
            if (task + int(gridDim.x) < total_rows) __syncthreads();
        }}
    }}
}}

// =========================================================================
// Optimized W2 Kernel (interleaved unpack_mmac, shared-B across 2mt)
// =========================================================================
template <typename scalar_t, int B_STAGES, int MIN_WG, bool ENABLE_OVERLAP>
__global__ void __launch_bounds__(512, MIN_WG)
w2_8w1_v2_kernel(
    const int8_t* __restrict__ input,
    const int8_t* __restrict__ qweight,
    scalar_t* __restrict__ output,
    const float* __restrict__ input_scale,
    const float* __restrict__ weight_scale,
    const int32_t* __restrict__ masked_m,
    uint32_t size_m, uint32_t size_n, uint32_t size_k, uint32_t experts, int32_t* __restrict__ signal)
{{
    constexpr int BM = 32, BLOCK_N = 256, kTilesPerBand = 2;
    const int tid = threadIdx.x;
    const int warp_id = __builtin_hcu_readfirstlane(tid >> 6);
    const int lane_id = tid & 63;
    const int row_id  = lane_id & 15;
    const int col_id  = lane_id >> 4;
    const int gw = warp_id & 3, st_w = warp_id >> 2;
    const int n_blocks = int(size_n) / BLOCK_N;
    const int k_steps = int(size_k) >> 6;
    const int k_stride_b = 32 * int(size_n);

    alignas(16) __shared__ int8_t s_a_lds[2][BM * 128];
    __shared__ int s_masked_m[256];
    __shared__ int s_prefix[257];
    compute_prefix_lds<BM>(masked_m, s_masked_m, s_prefix, int(experts), int(size_m), n_blocks, tid);
    const int total_tasks = __builtin_hcu_readfirstlane(s_prefix[experts]);

    int scan_e = 0;
    const int v_off_b = warp_id * 1024 + row_id * 16 + col_id * 256;

    for (int task = blockIdx.x; task < total_tasks; task += gridDim.x) {{
        while (scan_e + 1 < int(experts) && s_prefix[scan_e + 1] <= task) scan_e++;
        const int expert_id = __builtin_hcu_readfirstlane(scan_e);
        const int valid_m = __builtin_hcu_readfirstlane(s_masked_m[expert_id]);
        const int local_tile = task - s_prefix[expert_id];
        const int block_in_expert = __builtin_hcu_readfirstlane(local_tile / n_blocks);
        const int bidy = __builtin_hcu_readfirstlane(local_tile - block_in_expert * n_blocks);
        const int block_m_base = block_in_expert * BM;

        const u32x4 rsrc_a = make_rsrc(input + static_cast<uint64_t>(expert_id) * size_m * size_k);
        const uint64_t b_tile_col = static_cast<uint64_t>(bidy) * BLOCK_N;
        const uint64_t b_base = (static_cast<uint64_t>(size_n) * (size_k >> 1)) * expert_id + b_tile_col * 32;
        const u32x4 rsrc_b = make_rsrc(qweight + b_base);

        const int r0 = block_m_base + gw * 4 + col_id;
        const int r1 = block_m_base + 16 + gw * 4 + col_id;
        const int v_off_a0 = ((r0 < valid_m) ? r0 : block_m_base) * int(size_k) + row_id * 4;
        const int v_off_a1 = ((r1 < valid_m) ? r1 : block_m_base) * int(size_k) + row_id * 4;

        i32x4 C00 = {{0,0,0,0}}, C10 = {{0,0,0,0}}, C01 = {{0,0,0,0}}, C11 = {{0,0,0,0}};
        const int has_mt1 = __builtin_hcu_readfirstlane((valid_m > block_m_base + 16) ? 1 : 0);
        const int k_128 = k_steps >> 1;
        int a_off = 0, b_off = 0;

        if constexpr (B_STAGES == 4) {{
            u32x4 b0, b1, b2, b3;
            if (!has_mt1) {{
                u32x4 a_reg;
                bload_x1_lds(&s_a_lds[0][st_w * 2048 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a0); a_off += 128;
                bload_x4<true>(b0, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                bload_x4<true>(b1, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                bload_x4<true>(b2, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                bload_x4<true>(b3, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                V2_WVM(4); __syncthreads();
                auto step1 = [&](int cb, int nb, u32x4& x0, u32x4& x1, bool pa, bool pb) __attribute__((always_inline)) {{
                    a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][row_id * 64 + col_id * 16]);
                    if (pa) {{ bload_x1_lds(&s_a_lds[nb][st_w * 2048 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a0); a_off += 128; V2_WVM(4); }} else V2_WVM(1);
                    V2_WLGKM(0);
                    unpack_mmac_interleaved_1mt(a_reg, x0, C00, C10);
                    a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][2048 + row_id * 64 + col_id * 16]);
                    if (pb) {{ bload_x4<true>(x0, rsrc_b, b_off, v_off_b); b_off += k_stride_b; V2_WVM(4); }} else if (pa) V2_WVM(3); else V2_WVM(0);
                    V2_WLGKM(0);
                    unpack_mmac_interleaved_1mt(a_reg, x1, C00, C10);
                    if (pb) {{ bload_x4<true>(x1, rsrc_b, b_off, v_off_b); b_off += k_stride_b; }}
                    if (pa) {{ if (pb) V2_WVM(2); else V2_WVM(0); __syncthreads(); }}
                }};
                #pragma unroll 1
                for (int k = 0; k < k_128 - 2; k += 2) {{ step1(0, 1, b0, b1, true, true); step1(1, 0, b2, b3, true, true); }}
                step1(0, 1, b0, b1, true, false); step1(1, 0, b2, b3, false, false);
            }} else {{
                u32x4 a0, a1;
                bload_x1_lds(&s_a_lds[0][st_w * 2048 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a0);
                bload_x1_lds(&s_a_lds[0][st_w * 2048 + 1024 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a1);
                a_off += 128;
                bload_x4<true>(b0, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                bload_x4<true>(b1, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                bload_x4<true>(b2, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                bload_x4<true>(b3, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                V2_WVM(4); __syncthreads();
                auto step2 = [&](int cb, int nb, u32x4& x0, u32x4& x1, bool pa, bool pb) __attribute__((always_inline)) {{
                    a0 = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][row_id * 64 + col_id * 16]);
                    a1 = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][1024 + row_id * 64 + col_id * 16]);
                    if (pa) {{
                        bload_x1_lds(&s_a_lds[nb][st_w * 2048 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a0);
                        bload_x1_lds(&s_a_lds[nb][st_w * 2048 + 1024 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a1);
                        a_off += 128; V2_WVM(5);
                    }} else V2_WVM(1);
                    V2_WLGKM(0);
                    unpack_mmac_interleaved_2mt(a0, a1, x0, C00, C10, C01, C11);
                    a0 = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][2048 + row_id * 64 + col_id * 16]);
                    a1 = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][3072 + row_id * 64 + col_id * 16]);
                    if (pb) {{ bload_x4<true>(x0, rsrc_b, b_off, v_off_b); b_off += k_stride_b; V2_WVM(5); }} else if (pa) V2_WVM(4); else V2_WVM(0);
                    V2_WLGKM(0);
                    unpack_mmac_interleaved_2mt(a0, a1, x1, C00, C10, C01, C11);
                    if (pb) {{ bload_x4<true>(x1, rsrc_b, b_off, v_off_b); b_off += k_stride_b; }}
                    if (pa) {{ if (pb) V2_WVM(2); else V2_WVM(0); __syncthreads(); }}
                }};
                #pragma unroll 1
                for (int k = 0; k < k_128 - 2; k += 2) {{ step2(0, 1, b0, b1, true, true); step2(1, 0, b2, b3, true, true); }}
                step2(0, 1, b0, b1, true, false); step2(1, 0, b2, b3, false, false);
            }}
        }} else {{
            u32x4 b0, b1;
            if (!has_mt1) {{
                u32x4 a_reg;
                bload_x1_lds(&s_a_lds[0][st_w * 2048 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a0); a_off += 128;
                bload_x4<true>(b0, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                bload_x4<true>(b1, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                V2_WVM(2); __syncthreads();
                auto step1 = [&](int cb, int nb, bool pn) __attribute__((always_inline)) {{
                    a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][row_id * 64 + col_id * 16]);
                    if (pn) {{ bload_x1_lds(&s_a_lds[nb][st_w * 2048 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a0); a_off += 128; V2_WVM(2); }} else V2_WVM(1);
                    V2_WLGKM(0);
                    unpack_mmac_interleaved_1mt(a_reg, b0, C00, C10);
                    a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][2048 + row_id * 64 + col_id * 16]);
                    if (pn) {{ bload_x4<true>(b0, rsrc_b, b_off, v_off_b); b_off += k_stride_b; V2_WVM(2); }} else V2_WVM(0);
                    V2_WLGKM(0);
                    unpack_mmac_interleaved_1mt(a_reg, b1, C00, C10);
                    if (pn) {{ bload_x4<true>(b1, rsrc_b, b_off, v_off_b); b_off += k_stride_b; V2_WVM(2); __syncthreads(); }}
                }};
                #pragma unroll 1
                for (int k = 0; k < k_128 - 2; k += 2) {{ step1(0, 1, true); step1(1, 0, true); }}
                step1(0, 1, true); step1(1, 0, false);
            }} else {{
                u32x4 a0, a1;
                bload_x1_lds(&s_a_lds[0][st_w * 2048 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a0);
                bload_x1_lds(&s_a_lds[0][st_w * 2048 + 1024 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a1);
                a_off += 128;
                bload_x4<true>(b0, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                bload_x4<true>(b1, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                V2_WVM(2); __syncthreads();
                auto step2 = [&](int cb, int nb, bool pn) __attribute__((always_inline)) {{
                    a0 = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][row_id * 64 + col_id * 16]);
                    a1 = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][1024 + row_id * 64 + col_id * 16]);
                    if (pn) {{
                        bload_x1_lds(&s_a_lds[nb][st_w * 2048 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a0);
                        bload_x1_lds(&s_a_lds[nb][st_w * 2048 + 1024 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a1);
                        a_off += 128; V2_WVM(3);
                    }} else V2_WVM(1);
                    V2_WLGKM(0);
                    unpack_mmac_interleaved_2mt(a0, a1, b0, C00, C10, C01, C11);
                    a0 = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][2048 + row_id * 64 + col_id * 16]);
                    a1 = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][3072 + row_id * 64 + col_id * 16]);
                    if (pn) {{ bload_x4<true>(b0, rsrc_b, b_off, v_off_b); b_off += k_stride_b; V2_WVM(3); }} else V2_WVM(0);
                    V2_WLGKM(0);
                    unpack_mmac_interleaved_2mt(a0, a1, b1, C00, C10, C01, C11);
                    if (pn) {{ bload_x4<true>(b1, rsrc_b, b_off, v_off_b); b_off += k_stride_b; V2_WVM(2); __syncthreads(); }}
                }};
                #pragma unroll 1
                for (int k = 0; k < k_128 - 2; k += 2) {{ step2(0, 1, true); step2(1, 0, true); }}
                step2(0, 1, true); step2(1, 0, false);
            }}
        }}

        const uint64_t ep_col = static_cast<uint64_t>(bidy) * BLOCK_N;
        const uint64_t bs_base = static_cast<uint64_t>(expert_id) * size_n + ep_col + warp_id * 32 + col_id * 8;
        const f32x4 bs_lo = *reinterpret_cast<const f32x4*>(&weight_scale[bs_base]);
        const f32x4 bs_hi = *reinterpret_cast<const f32x4*>(&weight_scale[bs_base + 4]);
        const u32x4 rsrc_out = make_rsrc(output + static_cast<uint64_t>(expert_id) * size_m * size_n + ep_col + warp_id * 32);
        const int col_boff = col_id * 16;
        auto store_mt = [&](const i32x4& c0, const i32x4& c1, int row) __attribute__((always_inline)) {{
            const float a_s = input_scale[static_cast<uint64_t>(expert_id) * size_m + row];
            u16x8 packed;
            packed[0] = f32_to_out_u16<scalar_t>(float(c0[0]) * a_s * bs_lo[0]);
            packed[1] = f32_to_out_u16<scalar_t>(float(c1[0]) * a_s * bs_lo[1]);
            packed[2] = f32_to_out_u16<scalar_t>(float(c0[1]) * a_s * bs_lo[2]);
            packed[3] = f32_to_out_u16<scalar_t>(float(c1[1]) * a_s * bs_lo[3]);
            packed[4] = f32_to_out_u16<scalar_t>(float(c0[2]) * a_s * bs_hi[0]);
            packed[5] = f32_to_out_u16<scalar_t>(float(c1[2]) * a_s * bs_hi[1]);
            packed[6] = f32_to_out_u16<scalar_t>(float(c0[3]) * a_s * bs_hi[2]);
            packed[7] = f32_to_out_u16<scalar_t>(float(c1[3]) * a_s * bs_hi[3]);
            u32x4 pv; __builtin_memcpy(&pv, &packed, 16);
            bstore_x4<true>(pv, rsrc_out, 0, row * (int(size_n) * 2) + col_boff);
        }};
        if (block_m_base + row_id < valid_m) store_mt(C00, C10, block_m_base + row_id);
        if (has_mt1 && block_m_base + 16 + row_id < valid_m) store_mt(C01, C11, block_m_base + 16 + row_id);

        if constexpr (ENABLE_OVERLAP) {{
            V2_WVM(0); __syncthreads();
            if (tid == 0) {{
                const int m_bands_per_expert = (int(size_m) + 63) >> 6;
                const int band_id = block_in_expert >> 1;
                int* slot = signal + expert_id * m_bands_per_expert + band_id;
                const int expert_tiles = (valid_m + BM - 1) >> 5;
                const int band_tiles = min(expert_tiles - band_id * kTilesPerBand, kTilesPerBand);
                const int old = atomicAdd(slot, 1);
                if (old + 1 == band_tiles * n_blocks && band_tiles < kTilesPerBand) atomicAdd(slot, (kTilesPerBand - band_tiles) * n_blocks);
            }}
        }}
    }}
}}

void run_w13_v2(torch::Tensor input, torch::Tensor qw, torch::Tensor mid_i8, torch::Tensor mid_scale,
                torch::Tensor ws_act, torch::Tensor row_amax, torch::Tensor a_scale, torch::Tensor b_scale,
                torch::Tensor masked_m, int64_t variant, int64_t pm_silu, int64_t q_grid)
{{
    int E = input.size(0), M = input.size(1), K = input.size(2), N = b_scale.size(1), nh = N / 2;
    auto s = at::cuda::getCurrentHIPStream();
    bool ws_slc = (variant & 1) == 0;
    int wtype = int(variant >> 1);
    if (wtype == 0) {{ // 4W MIN_WG=3
        if (ws_slc) {{ silu_amax_v2_kernel<4, 3, true><<<64 * pm_silu, 256, 0, s>>>(input.data_ptr<int8_t>(), qw.data_ptr<int8_t>(), reinterpret_cast<bhalf_t*>(ws_act.data_ptr()), a_scale.data_ptr<float>(), b_scale.data_ptr<float>(), masked_m.data_ptr<int32_t>(), reinterpret_cast<uint32_t*>(row_amax.data_ptr<int32_t>()), M, N, K, E, 7.0f); }}
        else {{ silu_amax_v2_kernel<4, 3, false><<<64 * pm_silu, 256, 0, s>>>(input.data_ptr<int8_t>(), qw.data_ptr<int8_t>(), reinterpret_cast<bhalf_t*>(ws_act.data_ptr()), a_scale.data_ptr<float>(), b_scale.data_ptr<float>(), masked_m.data_ptr<int32_t>(), reinterpret_cast<uint32_t*>(row_amax.data_ptr<int32_t>()), M, N, K, E, 7.0f); }}
    }} else if (wtype == 1) {{ // 4W MIN_WG=4
        silu_amax_v2_kernel<4, 4, false><<<64 * pm_silu, 256, 0, s>>>(input.data_ptr<int8_t>(), qw.data_ptr<int8_t>(), reinterpret_cast<bhalf_t*>(ws_act.data_ptr()), a_scale.data_ptr<float>(), b_scale.data_ptr<float>(), masked_m.data_ptr<int32_t>(), reinterpret_cast<uint32_t*>(row_amax.data_ptr<int32_t>()), M, N, K, E, 7.0f);
    }} else {{ // 8W MIN_WG=2
        silu_amax_v2_kernel<8, 2, false><<<64 * pm_silu, 512, 0, s>>>(input.data_ptr<int8_t>(), qw.data_ptr<int8_t>(), reinterpret_cast<bhalf_t*>(ws_act.data_ptr()), a_scale.data_ptr<float>(), b_scale.data_ptr<float>(), masked_m.data_ptr<int32_t>(), reinterpret_cast<uint32_t*>(row_amax.data_ptr<int32_t>()), M, N, K, E, 7.0f);
    }}
    if (q_grid == 0) {{
        w4a8_masked_quant_only_kernel<<<dim3(E, 16), 256, 0, s>>>(reinterpret_cast<const bhalf_t*>(ws_act.data_ptr()), reinterpret_cast<uint32_t*>(row_amax.data_ptr<int32_t>()), mid_i8.data_ptr<int8_t>(), mid_scale.data_ptr<float>(), masked_m.data_ptr<int32_t>(), M, nh);
    }} else {{
        if (ws_slc) {{ quant_only_compact_kernel<true><<<q_grid, 256, 0, s>>>(reinterpret_cast<const bhalf_t*>(ws_act.data_ptr()), reinterpret_cast<uint32_t*>(row_amax.data_ptr<int32_t>()), mid_i8.data_ptr<int8_t>(), mid_scale.data_ptr<float>(), masked_m.data_ptr<int32_t>(), E, M, nh); }}
        else {{ quant_only_compact_kernel<false><<<q_grid, 256, 0, s>>>(reinterpret_cast<const bhalf_t*>(ws_act.data_ptr()), reinterpret_cast<uint32_t*>(row_amax.data_ptr<int32_t>()), mid_i8.data_ptr<int8_t>(), mid_scale.data_ptr<float>(), masked_m.data_ptr<int32_t>(), E, M, nh); }}
    }}
}}

void run_w2_v2(torch::Tensor input, torch::Tensor qw, torch::Tensor output, torch::Tensor a_scale, torch::Tensor b_scale,
               torch::Tensor masked_m, torch::Tensor signal, int64_t variant, int64_t pm)
{{
    int E = input.size(0), M = input.size(1), K = input.size(2), N = output.size(2);
    auto s = at::cuda::getCurrentHIPStream();
    if (variant == 0) {{
        w2_8w1_v2_kernel<bhalf_t, 2, 3, true><<<64 * pm, 512, 0, s>>>(input.data_ptr<int8_t>(), qw.data_ptr<int8_t>(), reinterpret_cast<bhalf_t*>(output.data_ptr()), a_scale.data_ptr<float>(), b_scale.data_ptr<float>(), masked_m.data_ptr<int32_t>(), M, N, K, E, signal.data_ptr<int32_t>());
    }} else if (variant == 1) {{
        w2_8w1_v2_kernel<bhalf_t, 2, 4, true><<<64 * pm, 512, 0, s>>>(input.data_ptr<int8_t>(), qw.data_ptr<int8_t>(), reinterpret_cast<bhalf_t*>(output.data_ptr()), a_scale.data_ptr<float>(), b_scale.data_ptr<float>(), masked_m.data_ptr<int32_t>(), M, N, K, E, signal.data_ptr<int32_t>());
    }} else if (variant == 2) {{
        w2_8w1_v2_kernel<bhalf_t, 4, 2, true><<<64 * pm, 512, 0, s>>>(input.data_ptr<int8_t>(), qw.data_ptr<int8_t>(), reinterpret_cast<bhalf_t*>(output.data_ptr()), a_scale.data_ptr<float>(), b_scale.data_ptr<float>(), masked_m.data_ptr<int32_t>(), M, N, K, E, signal.data_ptr<int32_t>());
    }} else {{
        w2_8w1_v2_kernel<bhalf_t, 4, 3, true><<<64 * pm, 512, 0, s>>>(input.data_ptr<int8_t>(), qw.data_ptr<int8_t>(), reinterpret_cast<bhalf_t*>(output.data_ptr()), a_scale.data_ptr<float>(), b_scale.data_ptr<float>(), masked_m.data_ptr<int32_t>(), M, N, K, E, signal.data_ptr<int32_t>());
    }}
}}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {{
    m.def("run_w13_v2", &run_w13_v2);
    m.def("run_w2_v2", &run_w2_v2);
}}
}}
'''

mod = load_inline("proto_dg_v2_ext", cpp_sources="", cuda_sources=SRC, extra_cuda_cflags=["-O3"], verbose=False)

E, M_pad, K13, N13, K2, N2 = 48, 2048, 5120, 4608, 2304, 5120
gen = torch.Generator(device="cpu").manual_seed(1234)
c_u = torch.bincount(torch.randint(0, E, (180,), generator=gen), minlength=E).to(torch.int32).to(dev)
c_sk4 = c_u.clone()
for idx, val in zip([0, 7, 19, 33], [18, 20, 17, 22]):
    c_sk4[idx] = val
c_m24 = torch.bincount(torch.randint(0, E, (144,), generator=gen), minlength=E).to(torch.int32).to(dev)
MASKS = {
    "m24_144routes": (c_m24, 16),
    "uniform_3p75": (c_u, 16),
    "skewed_4hot": (c_sk4, 16),
    "all16": (torch.full((E,), 16, dtype=torch.int32, device=dev), 16),
    "all24": (torch.full((E,), 24, dtype=torch.int32, device=dev), 32),
}

def bench_graph(fn, reps=3, warmup=5, iters=30):
    for _ in range(2): fn()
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

# 1. Verify bit-exact parity across distributions
torch.manual_seed(42)
a_in = torch.randint(-120, 120, (E, M_pad, K13), dtype=torch.int8, device=dev)
w13 = deepgemm.view_w4a8_moe_hipc_weight_n32_layout(deepgemm.pack_w4a8_moe_hipc_weight(torch.randint(-128, 127, (E, N13, K13 // 2), dtype=torch.int8, device=dev)))
w2  = deepgemm.view_w4a8_moe_hipc_weight_n32_layout(deepgemm.pack_w4a8_moe_hipc_weight(torch.randint(-128, 127, (E, N2, K2 // 2), dtype=torch.int8, device=dev)))
as1 = torch.rand((E, M_pad, 1), dtype=torch.float32, device=dev) * 0.05 + 0.01
bs13 = torch.rand((E, N13, 1), dtype=torch.float32, device=dev) * 0.01 + 0.001
bs2 = torch.rand((E, N2, 1), dtype=torch.float32, device=dev) * 0.01 + 0.001

for pat in ["m24_144routes", "skewed_4hot", "all24"]:
    mm, hint = MASKS[pat]
    ref_mi = torch.empty((E, M_pad, K2), dtype=torch.int8, device=dev)
    ref_ms = torch.empty((E, M_pad, 1), dtype=torch.float32, device=dev)
    ref_ws = torch.empty((E, M_pad, K2), dtype=torch.bfloat16, device=dev)
    ref_ra = torch.zeros((E * M_pad,), dtype=torch.int32, device=dev)
    deepgemm.m_grouped_w4a8_gemm_nt_masked_silu_clamp_quant_hipc((a_in, as1), (w13, bs13), ref_mi, ref_ms, ref_ws, ref_ra, mm, hint, clamp_limit=7.0, mode=1)

    for v in [0, 1, 3, 5]:
        mi = torch.empty_like(ref_mi); ms = torch.empty_like(ref_ms); ws = torch.empty_like(ref_ws); ra = torch.zeros_like(ref_ra)
        mod.run_w13_v2(a_in, w13.view(E, N13, K13 // 2), mi, ms, ws, ra, as1, bs13, mm, v, 3 if v < 4 else 2, 128)
        for e in range(E):
            vm = mm[e].item()
            if vm > 0:
                assert torch.equal(mi[e, :vm], ref_mi[e, :vm]), f"W13 {pat} v={v} mid_i8 mismatch e={e}"
                assert torch.equal(ms[e, :vm], ref_ms[e, :vm]), f"W13 {pat} v={v} mid_scale mismatch e={e}"
        assert torch.equal(ra, torch.zeros_like(ra)), f"row_amax not reset to 0!"

    ref_o2 = torch.empty((E, M_pad, N2), dtype=torch.bfloat16, device=dev)
    ref_s2 = torch.zeros((E * ((M_pad + 63) // 64),), dtype=torch.int32, device=dev)
    deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((ref_mi, ref_ms), (w2, bs2), ref_o2, mm, hint, enable_overlap=True, signal=ref_s2)
    for v in [0, 1, 2, 3]:
        o2 = torch.empty_like(ref_o2); s2 = torch.zeros_like(ref_s2)
        mod.run_w2_v2(ref_mi, w2.view(E, N2, K2 // 2), o2, ref_ms, bs2, mm, s2, v, 4 if v < 2 else 2)
        for e in range(E):
            vm = mm[e].item()
            if vm > 0:
                assert torch.equal(o2[e, :vm], ref_o2[e, :vm]), f"W2 {pat} v={v} out mismatch e={e}"
        assert torch.equal(s2, ref_s2), f"W2 {pat} v={v} signal mismatch!"
print("ALL BIT-EXACT PARITY & SBO SIGNAL CHECKS PASSED!")

# 2. Cold-L2 benchmarks (2 sets of weights!)
a_ins = [torch.randint(-120, 120, (E, M_pad, K13), dtype=torch.int8, device=dev) for _ in range(2)]
w13s = [deepgemm.view_w4a8_moe_hipc_weight_n32_layout(deepgemm.pack_w4a8_moe_hipc_weight(torch.randint(-128, 127, (E, N13, K13 // 2), dtype=torch.int8, device=dev))) for _ in range(2)]
w2s  = [deepgemm.view_w4a8_moe_hipc_weight_n32_layout(deepgemm.pack_w4a8_moe_hipc_weight(torch.randint(-128, 127, (E, N2, K2 // 2), dtype=torch.int8, device=dev))) for _ in range(2)]
as1s = [torch.rand((E, M_pad, 1), dtype=torch.float32, device=dev) * 0.05 + 0.01 for _ in range(2)]
bs13s = [torch.rand((E, N13, 1), dtype=torch.float32, device=dev) * 0.01 + 0.001 for _ in range(2)]
bs2s = [torch.rand((E, N2, 1), dtype=torch.float32, device=dev) * 0.01 + 0.001 for _ in range(2)]
mi = torch.empty((E, M_pad, K2), dtype=torch.int8, device=dev)
ms = torch.empty((E, M_pad, 1), dtype=torch.float32, device=dev)
ws = torch.empty((E, M_pad, K2), dtype=torch.bfloat16, device=dev)
ra = torch.zeros((E * M_pad,), dtype=torch.int32, device=dev)
o2 = torch.empty((E, M_pad, N2), dtype=torch.bfloat16, device=dev)
s2 = torch.zeros((E * ((M_pad + 63) // 64),), dtype=torch.int32, device=dev)

for pat in ["m24_144routes", "uniform_3p75", "skewed_4hot", "all16", "all24"]:
    mm, hint = MASKS[pat]
    idx = [0]
    t_b13 = bench_graph(lambda: (deepgemm.m_grouped_w4a8_gemm_nt_masked_silu_clamp_quant_hipc((a_ins[idx[0]&1], as1s[idx[0]&1]), (w13s[idx[0]&1], bs13s[idx[0]&1]), mi, ms, ws, ra, mm, hint, clamp_limit=7.0, mode=1), idx.__setitem__(0, idx[0]+1)))
    res13 = []
    for label, var, pm, qg in [("v0_slc", 0, 3, 0), ("v1_l2_c128", 1, 3, 128), ("v3_wg4_pm3_c128", 3, 3, 128), ("v3_wg4_pm4_c128", 3, 4, 128), ("v5_8w_pm2_c128", 5, 2, 128), ("v5_8w_pm3_c128", 5, 3, 128)]:
        idx = [0]
        t = bench_graph(lambda var=var, pm=pm, qg=qg, idx=idx: (mod.run_w13_v2(a_ins[idx[0]&1], w13s[idx[0]&1].view(E, N13, K13 // 2), mi, ms, ws, ra, as1s[idx[0]&1], bs13s[idx[0]&1], mm, var, pm, qg), idx.__setitem__(0, idx[0]+1)))
        res13.append(f"{label}={t:.2f}")
    idx = [0]
    t_b2 = bench_graph(lambda: (deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((mi, ms), (w2s[idx[0]&1], bs2s[idx[0]&1]), o2, mm, hint, enable_overlap=True, signal=s2), idx.__setitem__(0, idx[0]+1)))
    res2 = []
    for label, var, pm in [("b2_wg3_pm4", 0, 4), ("b2_wg4_pm4", 1, 4), ("b4_wg2_pm2", 2, 2), ("b4_wg2_pm3", 2, 3), ("b4_wg3_pm3", 3, 3)]:
        idx = [0]
        t = bench_graph(lambda var=var, pm=pm, idx=idx: (mod.run_w2_v2(mi, w2s[idx[0]&1].view(E, N2, K2 // 2), o2, ms, bs2s[idx[0]&1], mm, s2, var, pm), idx.__setitem__(0, idx[0]+1)))
        res2.append(f"{label}={t:.2f}")
    print(f"[{pat}]")
    print(f"  W13 Base={t_b13:.2f}us | " + " ".join(res13))
    print(f"  W2  Base={t_b2:.2f}us  | " + " ".join(res2))
