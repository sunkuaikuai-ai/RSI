#include <torch/types.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include "/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/_lanes/TRA-122-v2/deepgemm/csrc/arch/gfx936_gfx938_shared/hipc_w4a8/w4a8_masked_adapt32_fused.inc.cuh"

namespace dg_v3 {
using namespace gfx936_gfx938_shared::w4a8_masked_adapt32_fused;

#define V3_WVM(X) do { __builtin_hcu_sched_barrier(0); asm volatile("s_waitcnt vmcnt(" #X ")\n\t" ::: "memory"); __builtin_hcu_sched_barrier(0); } while(0)
#define V3_WLGKM(X) do { __builtin_hcu_sched_barrier(0); asm volatile("s_waitcnt lgkmcnt(" #X ")\n\t" ::: "memory"); __builtin_hcu_sched_barrier(0); } while(0)

__device__ __forceinline__ void unpack_mmac_gu_1mt(
    const u32x4& a_raw, const u32x4& bg, const u32x4& bu,
    i32x4& g0, i32x4& g1, i32x4& u0, i32x4& u1)
{
    union { uint32_t u[2]; i8x8 v; } av0, av1, bv;
    av0.u[0] = a_raw[0]; av0.u[1] = a_raw[1];
    av1.u[0] = a_raw[2]; av1.u[1] = a_raw[3];
    #define STEP_GU(BRAW, AV, ACC) do { \
        uint32_t pv = BRAW; \
        bv.u[0] = pv & 0xf0f0f0f0u; bv.u[1] = (pv << 4) & 0xf0f0f0f0u; \
        __builtin_hcu_sched_barrier(0); \
        ACC = __builtin_hcu_mmac_i32_16x16x32_i8(AV.v, bv.v, ACC); \
        __builtin_hcu_sched_barrier(0); \
    } while(0)
    STEP_GU(bg[0], av0, g0); STEP_GU(bu[0], av0, u0);
    STEP_GU(bg[2], av0, g1); STEP_GU(bu[2], av0, u1);
    STEP_GU(bg[1], av1, g0); STEP_GU(bu[1], av1, u0);
    STEP_GU(bg[3], av1, g1); STEP_GU(bu[3], av1, u1);
    #undef STEP_GU
}

__device__ __forceinline__ void unpack_mmac_1mt(
    const u32x4& a_raw, const u32x4& b_raw, i32x4& c0, i32x4& c1)
{
    union { uint32_t u[2]; i8x8 v; } av0, av1, bv;
    av0.u[0] = a_raw[0]; av0.u[1] = a_raw[1];
    av1.u[0] = a_raw[2]; av1.u[1] = a_raw[3];
    #define STEP_W2(IDX, AV, ACC) do { \
        uint32_t pv = b_raw[IDX]; \
        bv.u[0] = pv & 0xf0f0f0f0u; bv.u[1] = (pv << 4) & 0xf0f0f0f0u; \
        __builtin_hcu_sched_barrier(0); \
        ACC = __builtin_hcu_mmac_i32_16x16x32_i8(AV.v, bv.v, ACC); \
        __builtin_hcu_sched_barrier(0); \
    } while(0)
    STEP_W2(0, av0, c0); STEP_W2(2, av0, c1);
    STEP_W2(1, av1, c0); STEP_W2(3, av1, c1);
    #undef STEP_W2
}

__device__ __forceinline__ void unpack_mmac_2mt(
    const u32x4& a0, const u32x4& a1, const u32x4& b_raw,
    i32x4& c00, i32x4& c10, i32x4& c01, i32x4& c11)
{
    union { uint32_t u[2]; i8x8 v; } a0v0, a0v1, a1v0, a1v1, bv;
    a0v0.u[0] = a0[0]; a0v0.u[1] = a0[1]; a0v1.u[0] = a0[2]; a0v1.u[1] = a0[3];
    a1v0.u[0] = a1[0]; a1v0.u[1] = a1[1]; a1v1.u[0] = a1[2]; a1v1.u[1] = a1[3];
    #define STEP_2MT(IDX, AV0, AV1, CA, CB) do { \
        uint32_t pv = b_raw[IDX]; \
        bv.u[0] = pv & 0xf0f0f0f0u; bv.u[1] = (pv << 4) & 0xf0f0f0f0u; \
        __builtin_hcu_sched_barrier(0); \
        CA = __builtin_hcu_mmac_i32_16x16x32_i8(AV0.v, bv.v, CA); \
        CB = __builtin_hcu_mmac_i32_16x16x32_i8(AV1.v, bv.v, CB); \
        __builtin_hcu_sched_barrier(0); \
    } while(0)
    STEP_2MT(0, a0v0, a1v0, c00, c01); STEP_2MT(2, a0v0, a1v0, c10, c11);
    STEP_2MT(1, a0v1, a1v1, c00, c01); STEP_2MT(3, a0v1, a1v1, c10, c11);
    #undef STEP_2MT
}

// =========================================================================
// W13 Fused BM16 (zero D00..D11! 48-56 VGPRs! Fits 4-6 WGs/CU!)
// Supports DIRECT_A (no s_a_lds, no K-loop barriers!) or LDS_A, and B_STAGES=2 or 4!
// =========================================================================
template <int WARPS, int B_STAGES, int MIN_WG, bool DIRECT_A>
__global__ void __launch_bounds__(WARPS * 64, MIN_WG)
silu_amax_bm16_kernel(
    const int8_t* __restrict__ input,
    const int8_t* __restrict__ qweight,
    bhalf_t* __restrict__ ws_act,
    const float* __restrict__ input_scale,
    const float* __restrict__ weight_scale,
    const int32_t* __restrict__ masked_m,
    uint32_t* __restrict__ row_amax_u32,
    uint32_t size_m, uint32_t size_n, uint32_t size_k, uint32_t experts, float clamp_limit)
{
    constexpr int BM = 16;
    constexpr int BLOCK_N = WARPS * 32;
    const int tid = threadIdx.x;
    int warp_id = __builtin_hcu_readfirstlane(tid >> 6);
    int lane_id = tid & 63;
    int row_id  = lane_id & 15;
    int col_id  = lane_id >> 4;
    const int gw   = (WARPS == 8) ? (warp_id & 3) : warp_id;
    const int st_w = warp_id >> 2;

    const int n_half     = int(size_n) >> 1;
    const int n_blocks   = n_half / BLOCK_N;
    const int k_steps    = int(size_k) >> 6;
    const int k_stride_b = 32 * int(size_n);
    const int n_stride_b = n_half * 32;

    alignas(16) __shared__ int8_t s_a_lds[DIRECT_A ? 1 : 2][DIRECT_A ? 16 : (BM * 128)];
    __shared__ int s_masked_m[256];
    __shared__ int s_prefix[257];
    __shared__ float s_amax[BM][WARPS];

    compute_prefix_lds<BM>(masked_m, s_masked_m, s_prefix, int(experts), int(size_m), n_blocks, tid);
    const int total_tasks = __builtin_hcu_readfirstlane(s_prefix[experts]);

    int scan_e = 0;
    const int v_off_b = warp_id * 1024 + row_id * 16 + col_id * 256;

    for (int task = blockIdx.x; task < total_tasks; task += gridDim.x) {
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

        i32x4 C00 = {0,0,0,0}, C10 = {0,0,0,0}, C01 = {0,0,0,0}, C11 = {0,0,0,0};
        int a_off = 0, b_off = 0;
        const int k_128 = k_steps >> 1;

        if constexpr (DIRECT_A) {
            const int r_direct = block_m_base + row_id;
            const int v_off_a_dir = ((r_direct < valid_m) ? r_direct : block_m_base) * int(size_k) + col_id * 16;
            u32x4 a0, a1, b00, b01, b10, b11;
            bload_x4<false>(a0, rsrc_a, 0, v_off_a_dir);
            bload_x4<true>(b00, rsrc_b, b_off, v_off_b);
            bload_x4<true>(b01, rsrc_b, b_off + n_stride_b, v_off_b); b_off += k_stride_b;
            bload_x4<false>(a1, rsrc_a, 64, v_off_a_dir);
            bload_x4<true>(b10, rsrc_b, b_off, v_off_b);
            bload_x4<true>(b11, rsrc_b, b_off + n_stride_b, v_off_b); b_off += k_stride_b;
            a_off = 128;
            #pragma unroll 1
            for (int k = 0; k < k_128 - 1; ++k) {
                V3_WVM(3);
                unpack_mmac_gu_1mt(a0, b00, b01, C00, C10, C01, C11);
                bload_x4<false>(a0, rsrc_a, a_off, v_off_a_dir);
                bload_x4<true>(b00, rsrc_b, b_off, v_off_b);
                bload_x4<true>(b01, rsrc_b, b_off + n_stride_b, v_off_b); b_off += k_stride_b;
                V3_WVM(3);
                unpack_mmac_gu_1mt(a1, b10, b11, C00, C10, C01, C11);
                bload_x4<false>(a1, rsrc_a, a_off + 64, v_off_a_dir); a_off += 128;
                bload_x4<true>(b10, rsrc_b, b_off, v_off_b);
                bload_x4<true>(b11, rsrc_b, b_off + n_stride_b, v_off_b); b_off += k_stride_b;
            }
            V3_WVM(3);
            unpack_mmac_gu_1mt(a0, b00, b01, C00, C10, C01, C11);
            V3_WVM(0);
            unpack_mmac_gu_1mt(a1, b10, b11, C00, C10, C01, C11);
        } else {
            const int r0 = block_m_base + gw * 4 + col_id;
            const int v_off_a0 = ((r0 < valid_m) ? r0 : block_m_base) * int(size_k) + row_id * 4;
            u32x4 a_reg, b00, b01, b10, b11;
            auto load_b = [&](u32x4& x0, u32x4& x1) __attribute__((always_inline)) {
                bload_x4<true>(x0, rsrc_b, b_off, v_off_b);
                bload_x4<true>(x1, rsrc_b, b_off + n_stride_b, v_off_b);
                b_off += k_stride_b;
            };
            auto load_a1 = [&](int buf, int kb) __attribute__((always_inline)) {
                if constexpr (WARPS == 8) {
                    bload_x1_lds(&s_a_lds[buf][st_w * 1024 + gw * 256], rsrc_a, kb + st_w * 64, v_off_a0);
                } else {
                    bload_x1_lds(&s_a_lds[buf][0    + gw * 256], rsrc_a, kb + 0,  v_off_a0);
                    bload_x1_lds(&s_a_lds[buf][1024 + gw * 256], rsrc_a, kb + 64, v_off_a0);
                }
            };
            load_a1(0, a_off); a_off += 128;
            load_b(b00, b01); load_b(b10, b11);
            V3_WVM(4); __syncthreads();
            auto do_k1 = [&](int cb, int nb, bool pn) __attribute__((always_inline)) {
                a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][row_id * 64 + col_id * 16]);
                if (pn) { load_a1(nb, a_off); a_off += 128; if constexpr (WARPS == 8) V3_WVM(3); else V3_WVM(4); }
                else V3_WVM(2);
                V3_WLGKM(0);
                unpack_mmac_gu_1mt(a_reg, b00, b01, C00, C10, C01, C11);
                a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][1024 + row_id * 64 + col_id * 16]);
                if (pn) { load_b(b00, b01); if constexpr (WARPS == 8) V3_WVM(3); else V3_WVM(4); }
                else V3_WVM(0);
                V3_WLGKM(0);
                unpack_mmac_gu_1mt(a_reg, b10, b11, C00, C10, C01, C11);
                if (pn) { load_b(b10, b11); V3_WVM(4); __syncthreads(); }
            };
            #pragma unroll 1
            for (int k = 0; k < k_128 - 2; k += 2) { do_k1(0, 1, true); do_k1(1, 0, true); }
            do_k1(0, 1, true); do_k1(1, 0, false);
        }

        asm volatile("" : "+v"(row_id), "+v"(col_id), "+v"(lane_id),
                          "+s"(expert_id), "+s"(bidy), "+s"(block_m_base), "+s"(valid_m) :: "memory");

        const uint64_t bs_gate_base = static_cast<uint64_t>(expert_id) * size_n + ep_col + warp_id * 32 + col_id * 8;
        const f32x4 bsg0 = *reinterpret_cast<const f32x4*>(&weight_scale[bs_gate_base]);
        const f32x4 bsg1 = *reinterpret_cast<const f32x4*>(&weight_scale[bs_gate_base + 4]);
        const f32x4 bsu0 = *reinterpret_cast<const f32x4*>(&weight_scale[bs_gate_base + n_half]);
        const f32x4 bsu1 = *reinterpret_cast<const f32x4*>(&weight_scale[bs_gate_base + n_half + 4]);
        const uint64_t act_expert_base = static_cast<uint64_t>(expert_id) * size_m * n_half;
        const u32x4 rsrc_ws = make_rsrc(ws_act + act_expert_base + ep_col + warp_id * 32);

        const int row = block_m_base + row_id;
        float lam = 0.0f;
        if (row < valid_m) {
            const float a_s = input_scale[static_cast<uint64_t>(expert_id) * size_m + row];
            u16x8 packed;
            auto elem = [&](int cg, int cu, float sg, float su, int i) __attribute__((always_inline)) {
                uint16_t v = clamped_silu_mul_bf16_u16(float(cg)*a_s*sg, float(cu)*a_s*su, clamp_limit);
                packed[i] = v;
                lam = fmaxf(lam, fabsf(bf16_u16_to_f32(v)));
            };
            elem(C00[0], C01[0], bsg0[0], bsu0[0], 0); elem(C10[0], C11[0], bsg0[1], bsu0[1], 1);
            elem(C00[1], C01[1], bsg0[2], bsu0[2], 2); elem(C10[1], C11[1], bsg0[3], bsu0[3], 3);
            elem(C00[2], C01[2], bsg1[0], bsu1[0], 4); elem(C10[2], C11[2], bsg1[1], bsu1[1], 5);
            elem(C00[3], C01[3], bsg1[2], bsu1[2], 6); elem(C10[3], C11[3], bsg1[3], bsu1[3], 7);
            u32x4 pv; __builtin_memcpy(&pv, &packed, 16);
            bstore_x4<true>(pv, rsrc_ws, 0, row * (n_half * 2) + col_id * 16);
        }
        lam = fmaxf(lam, __shfl_xor(lam, 16));
        lam = fmaxf(lam, __shfl_xor(lam, 32));
        if (col_id == 0) s_amax[row_id][warp_id] = lam;
        __syncthreads();
        if (tid < active_rows) {
            float m = s_amax[tid][0];
            #pragma unroll
            for (int w = 1; w < WARPS; ++w) m = fmaxf(m, s_amax[tid][w]);
            const uint64_t r_idx = static_cast<uint64_t>(expert_id) * size_m + (block_m_base + tid);
            __hip_atomic_fetch_max(&row_amax_u32[r_idx], __float_as_uint(m), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

// =========================================================================
// W2 Direct-A (ZERO s_a_lds, ZERO K-loop barriers!) adaptive BM16/32 & N_LOOP=1 or 2!
// =========================================================================
template <typename scalar_t, int WARPS, int N_LOOP, int B_STAGES, int MIN_WG, bool ENABLE_OVERLAP>
__global__ void __launch_bounds__(WARPS * 64, MIN_WG)
w2_directA_kernel(
    const int8_t* __restrict__ input,
    const int8_t* __restrict__ qweight,
    scalar_t* __restrict__ output,
    const float* __restrict__ input_scale,
    const float* __restrict__ weight_scale,
    const int32_t* __restrict__ masked_m,
    uint32_t size_m, uint32_t size_n, uint32_t size_k, uint32_t experts, int32_t* __restrict__ signal)
{
    constexpr int BM = 32, BLOCK_N = WARPS * 32, kTilesPerBand = 2;
    const int tid = threadIdx.x;
    const int warp_id = __builtin_hcu_readfirstlane(tid >> 6);
    const int lane_id = tid & 63;
    const int row_id  = lane_id & 15;
    const int col_id  = lane_id >> 4;
    const int n_blocks = int(size_n) / (BLOCK_N * N_LOOP);
    const int k_steps = int(size_k) >> 6;
    const int k_stride_b = 32 * int(size_n);
    const int n_stride_b = BLOCK_N * 32;

    __shared__ int s_masked_m[256];
    __shared__ int s_prefix[257];
    compute_prefix_lds<BM>(masked_m, s_masked_m, s_prefix, int(experts), int(size_m), n_blocks, tid);
    const int total_tasks = __builtin_hcu_readfirstlane(s_prefix[experts]);

    int scan_e = 0;
    const int v_off_b = warp_id * 1024 + row_id * 16 + col_id * 256;

    for (int task = blockIdx.x; task < total_tasks; task += gridDim.x) {
        while (scan_e + 1 < int(experts) && s_prefix[scan_e + 1] <= task) scan_e++;
        const int expert_id = __builtin_hcu_readfirstlane(scan_e);
        const int valid_m = __builtin_hcu_readfirstlane(s_masked_m[expert_id]);
        const int local_tile = task - s_prefix[expert_id];
        const int block_in_expert = __builtin_hcu_readfirstlane(local_tile / n_blocks);
        const int bidy = __builtin_hcu_readfirstlane(local_tile - block_in_expert * n_blocks);
        const int block_m_base = block_in_expert * BM;

        const u32x4 rsrc_a = make_rsrc(input + static_cast<uint64_t>(expert_id) * size_m * size_k);
        const uint64_t b_tile_col = static_cast<uint64_t>(bidy) * (BLOCK_N * N_LOOP);
        const uint64_t b_base = (static_cast<uint64_t>(size_n) * (size_k >> 1)) * expert_id + b_tile_col * 32;
        const u32x4 rsrc_b = make_rsrc(qweight + b_base);

        const int r0 = block_m_base + row_id;
        const int r1 = block_m_base + 16 + row_id;
        const int v_off_a0 = ((r0 < valid_m) ? r0 : block_m_base) * int(size_k) + col_id * 16;
        const int v_off_a1 = ((r1 < valid_m) ? r1 : block_m_base) * int(size_k) + col_id * 16;
        const int has_mt1 = __builtin_hcu_readfirstlane((valid_m > block_m_base + 16) ? 1 : 0);
        const int k_128 = k_steps >> 1;

        i32x4 C00[N_LOOP], C10[N_LOOP], C01[N_LOOP], C11[N_LOOP];
        #pragma unroll
        for (int nl = 0; nl < N_LOOP; ++nl) {
            C00[nl] = {0,0,0,0}; C10[nl] = {0,0,0,0};
            C01[nl] = {0,0,0,0}; C11[nl] = {0,0,0,0};
        }

        int a_off = 0, b_off = 0;
        if constexpr (N_LOOP == 1 && B_STAGES == 4) {
            u32x4 a0, a1, b0, b1, b2, b3;
            if (!has_mt1) {
                bload_x4<true>(b0, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                bload_x4<true>(b1, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                bload_x4<true>(b2, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                bload_x4<false>(a0, rsrc_a, 0, v_off_a0);
                bload_x4<true>(b3, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                bload_x4<false>(a1, rsrc_a, 64, v_off_a0);
                a_off = 128;
                auto hs1 = [&](u32x4& ax, u32x4& bx, int a_add, int wvm, bool pa, bool pb) __attribute__((always_inline)) {
                    if (wvm == 2) V3_WVM(2); else if (wvm == 1) V3_WVM(1); else V3_WVM(0);
                    unpack_mmac_1mt(ax, bx, C00[0], C10[0]);
                    if (pb) { bload_x4<true>(bx, rsrc_b, b_off, v_off_b); b_off += k_stride_b; }
                    if (pa) { bload_x4<false>(ax, rsrc_a, a_off + a_add, v_off_a0); }
                };
                #pragma unroll 1
                for (int k = 0; k < k_128 - 2; k += 2) {
                    hs1(a0, b0, 0,  2, true, true);
                    hs1(a1, b1, 64, 2, true, true); a_off += 128;
                    hs1(a0, b2, 0,  2, true, true);
                    hs1(a1, b3, 64, 2, true, true); a_off += 128;
                }
                hs1(a0, b0, 0,  2, true,  false);
                hs1(a1, b1, 64, 1, true,  false);
                hs1(a0, b2, 0,  1, false, false);
                hs1(a1, b3, 0,  0, false, false);
            } else {
                u32x4 c0, c1;
                bload_x4<true>(b0, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                bload_x4<true>(b1, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                bload_x4<true>(b2, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                bload_x4<false>(a0, rsrc_a, 0, v_off_a0); bload_x4<false>(c0, rsrc_a, 0, v_off_a1);
                bload_x4<true>(b3, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                bload_x4<false>(a1, rsrc_a, 64, v_off_a0); bload_x4<false>(c1, rsrc_a, 64, v_off_a1);
                a_off = 128;
                auto hs2 = [&](u32x4& ax, u32x4& cx, u32x4& bx, int a_add, int wvm, bool pa, bool pb) __attribute__((always_inline)) {
                    if (wvm == 3) V3_WVM(3); else if (wvm == 2) V3_WVM(2); else V3_WVM(0);
                    unpack_mmac_2mt(ax, cx, bx, C00[0], C10[0], C01[0], C11[0]);
                    if (pb) { bload_x4<true>(bx, rsrc_b, b_off, v_off_b); b_off += k_stride_b; }
                    if (pa) { bload_x4<false>(ax, rsrc_a, a_off + a_add, v_off_a0); bload_x4<false>(cx, rsrc_a, a_off + a_add, v_off_a1); }
                };
                #pragma unroll 1
                for (int k = 0; k < k_128 - 2; k += 2) {
                    hs2(a0, c0, b0, 0,  3, true, true);
                    hs2(a1, c1, b1, 64, 3, true, true); a_off += 128;
                    hs2(a0, c0, b2, 0,  3, true, true);
                    hs2(a1, c1, b3, 64, 3, true, true); a_off += 128;
                }
                hs2(a0, c0, b0, 0,  3, true,  false);
                hs2(a1, c1, b1, 64, 2, true,  false);
                hs2(a0, c0, b2, 0,  2, false, false);
                hs2(a1, c1, b3, 0,  0, false, false);
            }
        } else if constexpr (N_LOOP == 2 && B_STAGES == 2) {
            u32x4 a0, a1, b0, b1;
            if (!has_mt1) {
                #pragma unroll 1
                for (int k = 0; k < k_128; ++k) {
                    bload_x4<false>(a0, rsrc_a, a_off, v_off_a0);
                    bload_x4<false>(a1, rsrc_a, a_off + 64, v_off_a0);
                    bload_x4<true>(b0, rsrc_b, b_off, v_off_b);
                    bload_x4<true>(b1, rsrc_b, b_off + n_stride_b, v_off_b);
                    a_off += 128; b_off += k_stride_b;
                    V3_WVM(1);
                    unpack_mmac_1mt(a0, b0, C00[0], C10[0]);
                    V3_WVM(0);
                    unpack_mmac_1mt(a0, b1, C00[1], C10[1]);
                    bload_x4<true>(b0, rsrc_b, b_off, v_off_b);
                    bload_x4<true>(b1, rsrc_b, b_off + n_stride_b, v_off_b);
                    b_off += k_stride_b;
                    V3_WVM(1);
                    unpack_mmac_1mt(a1, b0, C00[0], C10[0]);
                    V3_WVM(0);
                    unpack_mmac_1mt(a1, b1, C00[1], C10[1]);
                }
            } else {
                u32x4 c0, c1;
                #pragma unroll 1
                for (int k = 0; k < k_128; ++k) {
                    bload_x4<false>(a0, rsrc_a, a_off, v_off_a0); bload_x4<false>(c0, rsrc_a, a_off, v_off_a1);
                    bload_x4<false>(a1, rsrc_a, a_off + 64, v_off_a0); bload_x4<false>(c1, rsrc_a, a_off + 64, v_off_a1);
                    bload_x4<true>(b0, rsrc_b, b_off, v_off_b);
                    bload_x4<true>(b1, rsrc_b, b_off + n_stride_b, v_off_b);
                    a_off += 128; b_off += k_stride_b;
                    V3_WVM(1);
                    unpack_mmac_2mt(a0, c0, b0, C00[0], C10[0], C01[0], C11[0]);
                    V3_WVM(0);
                    unpack_mmac_2mt(a0, c0, b1, C00[1], C10[1], C01[1], C11[1]);
                    bload_x4<true>(b0, rsrc_b, b_off, v_off_b);
                    bload_x4<true>(b1, rsrc_b, b_off + n_stride_b, v_off_b);
                    b_off += k_stride_b;
                    V3_WVM(1);
                    unpack_mmac_2mt(a1, c1, b0, C00[0], C10[0], C01[0], C11[0]);
                    V3_WVM(0);
                    unpack_mmac_2mt(a1, c1, b1, C00[1], C10[1], C01[1], C11[1]);
                }
            }
        }

        #pragma unroll
        for (int nl = 0; nl < N_LOOP; ++nl) {
            const uint64_t ep_col = b_tile_col + nl * BLOCK_N;
            const uint64_t bs_base = static_cast<uint64_t>(expert_id) * size_n + ep_col + warp_id * 32 + col_id * 8;
            const f32x4 bs_lo = *reinterpret_cast<const f32x4*>(&weight_scale[bs_base]);
            const f32x4 bs_hi = *reinterpret_cast<const f32x4*>(&weight_scale[bs_base + 4]);
            const u32x4 rsrc_out = make_rsrc(output + static_cast<uint64_t>(expert_id) * size_m * size_n + ep_col + warp_id * 32);
            const int col_boff = col_id * 16;
            auto store_mt = [&](const i32x4& c0, const i32x4& c1, int row) __attribute__((always_inline)) {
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
            };
            if (block_m_base + row_id < valid_m) store_mt(C00[nl], C10[nl], block_m_base + row_id);
            if (has_mt1 && block_m_base + 16 + row_id < valid_m) store_mt(C01[nl], C11[nl], block_m_base + 16 + row_id);
        }

        if constexpr (ENABLE_OVERLAP) {
            V3_WVM(0); __syncthreads();
            if (tid == 0) {
                const int m_bands_per_expert = (int(size_m) + 63) >> 6;
                const int band_id = block_in_expert >> 1;
                int* slot = signal + expert_id * m_bands_per_expert + band_id;
                const int expert_tiles = (valid_m + BM - 1) >> 5;
                const int band_tiles = min(expert_tiles - band_id * kTilesPerBand, kTilesPerBand);
                const int old = atomicAdd(slot, N_LOOP);
                if (old + N_LOOP == band_tiles * (n_blocks * N_LOOP) && band_tiles < kTilesPerBand) atomicAdd(slot, (kTilesPerBand - band_tiles) * (n_blocks * N_LOOP));
            }
        }
    }
}

void run_w13_bm16(torch::Tensor input, torch::Tensor qw, torch::Tensor mid_i8, torch::Tensor mid_scale,
                  torch::Tensor ws_act, torch::Tensor row_amax, torch::Tensor a_scale, torch::Tensor b_scale,
                  torch::Tensor masked_m, int64_t var, int64_t pm, int64_t q_rows)
{
    int E = input.size(0), M = input.size(1), K = input.size(2), N = b_scale.size(1), nh = N / 2;
    auto s = at::cuda::getCurrentHIPStream();
    if (var == 0) {
        silu_amax_bm16_kernel<4, 2, 4, false><<<64 * pm, 256, 0, s>>>(input.data_ptr<int8_t>(), qw.data_ptr<int8_t>(), reinterpret_cast<bhalf_t*>(ws_act.data_ptr()), a_scale.data_ptr<float>(), b_scale.data_ptr<float>(), masked_m.data_ptr<int32_t>(), reinterpret_cast<uint32_t*>(row_amax.data_ptr<int32_t>()), M, N, K, E, 7.0f);
    } else if (var == 1) {
        silu_amax_bm16_kernel<4, 2, 4, true><<<64 * pm, 256, 0, s>>>(input.data_ptr<int8_t>(), qw.data_ptr<int8_t>(), reinterpret_cast<bhalf_t*>(ws_act.data_ptr()), a_scale.data_ptr<float>(), b_scale.data_ptr<float>(), masked_m.data_ptr<int32_t>(), reinterpret_cast<uint32_t*>(row_amax.data_ptr<int32_t>()), M, N, K, E, 7.0f);
    } else {
        silu_amax_bm16_kernel<8, 2, 2, true><<<64 * pm, 512, 0, s>>>(input.data_ptr<int8_t>(), qw.data_ptr<int8_t>(), reinterpret_cast<bhalf_t*>(ws_act.data_ptr()), a_scale.data_ptr<float>(), b_scale.data_ptr<float>(), masked_m.data_ptr<int32_t>(), reinterpret_cast<uint32_t*>(row_amax.data_ptr<int32_t>()), M, N, K, E, 7.0f);
    }
    w4a8_masked_quant_only_kernel<<<dim3(E, q_rows), 256, 0, s>>>(
        reinterpret_cast<const bhalf_t*>(ws_act.data_ptr()), reinterpret_cast<uint32_t*>(row_amax.data_ptr<int32_t>()),
        mid_i8.data_ptr<int8_t>(), mid_scale.data_ptr<float>(), masked_m.data_ptr<int32_t>(), M, nh);
}

void run_w2_dir(torch::Tensor input, torch::Tensor qw, torch::Tensor output, torch::Tensor a_scale, torch::Tensor b_scale,
                torch::Tensor masked_m, torch::Tensor signal, int64_t var, int64_t pm)
{
    int E = input.size(0), M = input.size(1), K = input.size(2), N = output.size(2);
    auto s = at::cuda::getCurrentHIPStream();
    if (var == 0) {
        w2_directA_kernel<bhalf_t, 8, 1, 4, 3, true><<<64 * pm, 512, 0, s>>>(input.data_ptr<int8_t>(), qw.data_ptr<int8_t>(), reinterpret_cast<bhalf_t*>(output.data_ptr()), a_scale.data_ptr<float>(), b_scale.data_ptr<float>(), masked_m.data_ptr<int32_t>(), M, N, K, E, signal.data_ptr<int32_t>());
    } else if (var == 1) {
        w2_directA_kernel<bhalf_t, 8, 2, 2, 3, true><<<64 * pm, 512, 0, s>>>(input.data_ptr<int8_t>(), qw.data_ptr<int8_t>(), reinterpret_cast<bhalf_t*>(output.data_ptr()), a_scale.data_ptr<float>(), b_scale.data_ptr<float>(), masked_m.data_ptr<int32_t>(), M, N, K, E, signal.data_ptr<int32_t>());
    } else if (var == 2) {
        w2_directA_kernel<bhalf_t, 4, 1, 4, 4, true><<<64 * pm, 256, 0, s>>>(input.data_ptr<int8_t>(), qw.data_ptr<int8_t>(), reinterpret_cast<bhalf_t*>(output.data_ptr()), a_scale.data_ptr<float>(), b_scale.data_ptr<float>(), masked_m.data_ptr<int32_t>(), M, N, K, E, signal.data_ptr<int32_t>());
    } else {
        w4a8_masked_adapt32_8w1_scatslc_kernel<bhalf_t, 4, 2, true><<<64 * pm, 512, 0, s>>>(input.data_ptr<int8_t>(), qw.data_ptr<int8_t>(), reinterpret_cast<bhalf_t*>(output.data_ptr()), a_scale.data_ptr<float>(), b_scale.data_ptr<float>(), masked_m.data_ptr<int32_t>(), M, N, K, E, signal.data_ptr<int32_t>());
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run_w13_bm16", &run_w13_bm16);
    m.def("run_w2_dir", &run_w2_dir);
}
}
