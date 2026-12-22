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
__device__ __forceinline__ void bload_x4_slc(u32x4& dst, u32x4 rsrc, int s_off, int v_off) {
    asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0 slc\n"
                 : "=v"(dst) : "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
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
__device__ __forceinline__ void bload_x1_lds(void* lds_ptr, u32x4 rsrc, int s_off, int v_off) {
    int m0_val = __builtin_hcu_readfirstlane(static_cast<int>(reinterpret_cast<uintptr_t>(lds_ptr)));
    asm volatile("s_mov_b32 m0, %0\n\t"
                 "buffer_load_dword %1, %2, %3 offen offset:0 lds\n"
                 : : "s"(m0_val), "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
}
#define WVM(X) do { __builtin_hcu_sched_barrier(0); asm volatile("s_waitcnt vmcnt(" #X ")\n\t" ::: "memory"); __builtin_hcu_sched_barrier(0); } while(0)
#define WLGKM(X) do { __builtin_hcu_sched_barrier(0); asm volatile("s_waitcnt lgkmcnt(" #X ")\n\t" ::: "memory"); __builtin_hcu_sched_barrier(0); } while(0)

__device__ __forceinline__ void unpack_mmac(const u32x4& a_raw, const u32x4& b_raw, i32x4& c0, i32x4& c1) {
    union { uint32_t u[2]; i8x8 v; } av0, av1, bv;
    av0.u[0] = a_raw[0]; av0.u[1] = a_raw[1];
    av1.u[0] = a_raw[2]; av1.u[1] = a_raw[3];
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
    float g = bf16_round_f32(gate_f32);
    float u = bf16_round_f32(up_f32);
    g = fminf(g, limit);
    u = fminf(fmaxf(u, -limit), limit);
    float ex = __builtin_amdgcn_exp2f(-g * 1.4426950408889634f);
    float act = bf16_round_f32(__fdiv_rn(g, 1.0f + ex));
    return f32_to_bf16_u16(act * u);
}

// STAGE:
// 0: Pure P_8W_NL2_cslc (adjacent +8192B stride, coalesced SLC store)
// 1: Pure P_8W_NL2_cslc WITH paired +73728B stride in K-loop! (tests stride ONLY!)
// 2: Fused SiLU+ws_act write ONLY (NO atomicMax, NO WVM(0), NO tile_done, NO quant!)
// 3: Stage 2 + atomicMax + WVM(0) + tile_done (NO quant loop!)
// 4: Full Fused (Stage 3 + quant loop, normal global_store mid_i8)
// 5: Full Fused (Stage 3 + quant loop, SLC store on mid_i8, SLC store on ws_act? No, ws_act cached, mid_i8 SLC)
// 6: Stage 2 WITH SLC on ws_act (no quant) -> tests if ws_act L2 write-alloc hurts!
// 7: Full Fused WITH coalesced LDS epilogue + 2-CTA/CU SGPR check (using noinline helper for quant?!)
template <int STAGE>
__global__ void __launch_bounds__(512, 2)
ablate_kernel(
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
    uint32_t size_m, uint32_t size_n, uint32_t size_k, uint32_t experts, float clamp_limit)
{
    constexpr int BM = 16, WARPS = 8, BLOCK_N = 256;
    const int tid = threadIdx.x;
    int warp_id = __builtin_hcu_readfirstlane(tid >> 6);
    int lane_id = tid & 63;
    int row_id  = lane_id & 15;
    int col_id  = lane_id >> 4;

    const int n_half = static_cast<int>(size_n) >> 1;
    const int n_blocks = static_cast<int>(size_n) / 512; // 9
    const int k_steps  = static_cast<int>(size_k) >> 6;
    const int k_stride_b = 32 * static_cast<int>(size_n);
    const int n_stride_b = (STAGE == 0) ? (BLOCK_N * 32) : (n_half * 32);

    __shared__ alignas(16) int8_t s_union[16384];
    __shared__ int s_masked_m[256];
    __shared__ int s_prefix[257];
    __shared__ float s_amax[16][8];
    __shared__ float s_inv[16];
    __shared__ int s_is_last;

    if (tid < static_cast<int>(experts)) s_masked_m[tid] = masked_m[tid];
    __syncthreads();
    if (tid < 64) {
        int vm = (tid < static_cast<int>(experts)) ? s_masked_m[tid] : 0;
        int val = (vm > 0) ? (((vm + 15) / 16) * n_blocks) : 0;
        int incl = val;
        #pragma unroll
        for (int d = 1; d < 64; d <<= 1) { int n = __shfl_up(incl, d, 64); if (tid >= d) incl += n; }
        if (tid < static_cast<int>(experts)) s_prefix[tid] = incl - val;
        if (tid == static_cast<int>(experts) - 1) s_prefix[experts] = incl;
    }
    __syncthreads();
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
        int block_m_base = block_in_expert * 16;

        const u32x4 rsrc_a = make_rsrc_u(input + static_cast<uint64_t>(expert_id) * size_m * size_k);
        const uint64_t b_tile_col = (STAGE == 0) ? (static_cast<uint64_t>(bidy) * 512) : (static_cast<uint64_t>(bidy) * 256);
        const uint64_t b_base = (static_cast<uint64_t>(size_n) * (size_k >> 1)) * expert_id + b_tile_col * 32;
        const u32x4 rsrc_b = make_rsrc_u(qweight + b_base);

        const int gw = warp_id & 3;
        const int st = warp_id >> 2;
        int r = block_m_base + gw * 4 + col_id;
        int r_safe = (r < valid_m) ? r : block_m_base;
        int v_off_a_lds = r_safe * static_cast<int>(size_k) + row_id * 4;

        auto load_a_lds = [&](int buf_idx, int k_byte_base) __attribute__((always_inline)) {
            int8_t* dst = &s_union[buf_idx * 2048];
            bload_x1_lds(dst + st * 1024 + gw * 256, rsrc_a, k_byte_base + st * 64, v_off_a_lds);
        };
        auto read_a_lds = [&](int buf_idx, int sub, u32x4& a_reg) __attribute__((always_inline)) {
            const int8_t* src = &s_union[buf_idx * 2048 + sub * 1024];
            a_reg = *reinterpret_cast<const u32x4*>(src + row_id * 64 + col_id * 16);
        };

        i32x4 C00 = {0,0,0,0}, C10 = {0,0,0,0}, C01 = {0,0,0,0}, C11 = {0,0,0,0};
        if constexpr (STAGE == 0 || STAGE == 1) __syncthreads();

        u32x4 a_reg, b00, b01, b10, b11;
        int a_off = 0, b_off = 0;
        auto load_b = [&](u32x4& x0, u32x4& x1) __attribute__((always_inline)) {
            bload_x4_slc(x0, rsrc_b, b_off, v_off_b);
            bload_x4_slc(x1, rsrc_b, b_off + n_stride_b, v_off_b);
            b_off += k_stride_b;
        };

        load_a_lds(0, a_off); a_off += 128;
        load_b(b00, b01);
        load_b(b10, b11);
        WVM(4);
        __syncthreads();

        auto do_k128 = [&](int cur_buf, int nxt_buf, bool pref_next) __attribute__((always_inline)) {
            read_a_lds(cur_buf, 0, a_reg);
            if (pref_next) { load_a_lds(nxt_buf, a_off); a_off += 128; WVM(3); } else { WVM(2); }
            WLGKM(0);
            unpack_mmac(a_reg, b00, C00, C10);
            unpack_mmac(a_reg, b01, C01, C11);
            read_a_lds(cur_buf, 1, a_reg);
            if (pref_next) { load_b(b00, b01); WVM(3); } else { WVM(0); }
            WLGKM(0);
            unpack_mmac(a_reg, b10, C00, C10);
            unpack_mmac(a_reg, b11, C01, C11);
            if (pref_next) { load_b(b10, b11); WVM(4); __syncthreads(); }
        };

        const int k_128 = k_steps >> 1;
        #pragma unroll 1
        for (int k = 0; k < k_128 - 2; k += 2) {
            do_k128(0, 1, true);
            do_k128(1, 0, true);
        }
        do_k128(0, 1, true);
        do_k128(1, 0, false);

        if constexpr (STAGE == 0 || STAGE == 1) {
            const uint64_t ep_col = static_cast<uint64_t>(bidy) * 512;
            const uint64_t bs_base = static_cast<uint64_t>(expert_id) * size_n + ep_col + warp_id * 32 + col_id * 8;
            f32x4 bs00 = *reinterpret_cast<const f32x4*>(&weight_scale[bs_base]);
            f32x4 bs01 = *reinterpret_cast<const f32x4*>(&weight_scale[bs_base + 4]);
            f32x4 bs10 = *reinterpret_cast<const f32x4*>(&weight_scale[bs_base + 256]);
            f32x4 bs11 = *reinterpret_cast<const f32x4*>(&weight_scale[bs_base + 260]);
            const u32x4 rsrc_out = make_rsrc_u(ws_act + static_cast<uint64_t>(expert_id) * size_m * size_n + ep_col);
            uint16_t* epi_lds = reinterpret_cast<uint16_t*>(s_union);
            const int mt_rows = min(16, valid_m - block_m_base);
            __syncthreads();
            const int row = block_m_base + row_id;
            if (row < valid_m) {
                const float a_s = input_scale[static_cast<uint64_t>(expert_id) * size_m + row];
                u16x8 p0, p1;
                p0[0]=f32_to_bf16_u16(float(C00[0])*a_s*bs00[0]); p0[1]=f32_to_bf16_u16(float(C10[0])*a_s*bs00[1]);
                p0[2]=f32_to_bf16_u16(float(C00[1])*a_s*bs00[2]); p0[3]=f32_to_bf16_u16(float(C10[1])*a_s*bs00[3]);
                p0[4]=f32_to_bf16_u16(float(C00[2])*a_s*bs01[0]); p0[5]=f32_to_bf16_u16(float(C10[2])*a_s*bs01[1]);
                p0[6]=f32_to_bf16_u16(float(C00[3])*a_s*bs01[2]); p0[7]=f32_to_bf16_u16(float(C10[3])*a_s*bs01[3]);
                p1[0]=f32_to_bf16_u16(float(C01[0])*a_s*bs10[0]); p1[1]=f32_to_bf16_u16(float(C11[0])*a_s*bs10[1]);
                p1[2]=f32_to_bf16_u16(float(C01[1])*a_s*bs10[2]); p1[3]=f32_to_bf16_u16(float(C11[1])*a_s*bs10[3]);
                p1[4]=f32_to_bf16_u16(float(C01[2])*a_s*bs11[0]); p1[5]=f32_to_bf16_u16(float(C11[2])*a_s*bs11[1]);
                p1[6]=f32_to_bf16_u16(float(C01[3])*a_s*bs11[2]); p1[7]=f32_to_bf16_u16(float(C11[3])*a_s*bs11[3]);
                *reinterpret_cast<u16x8*>(&epi_lds[row_id * 512 + warp_id * 32 + col_id * 8]) = p0;
                *reinterpret_cast<u16x8*>(&epi_lds[row_id * 512 + 256 + warp_id * 32 + col_id * 8]) = p1;
            }
            __syncthreads();
            const int st_r0 = tid >> 6;
            const int st_c  = tid & 63;
            for (int lr = st_r0; lr < 16; lr += 8) {
                if (lr < mt_rows) {
                    u32x4 v = *reinterpret_cast<const u32x4*>(&epi_lds[lr * 512 + st_c * 8]);
                    bstore_x4<true>(v, rsrc_out, 0, (block_m_base + lr) * (int(size_n) * 2) + st_c * 16);
                }
            }
        } else {
            const uint64_t ep_col = static_cast<uint64_t>(bidy) * 256;
            const uint64_t bs_gate_base = static_cast<uint64_t>(expert_id) * size_n + ep_col + warp_id * 32 + col_id * 8;
            f32x4 bsg0 = *reinterpret_cast<const f32x4*>(&weight_scale[bs_gate_base]);
            f32x4 bsg1 = *reinterpret_cast<const f32x4*>(&weight_scale[bs_gate_base + 4]);
            f32x4 bsu0 = *reinterpret_cast<const f32x4*>(&weight_scale[bs_gate_base + n_half]);
            f32x4 bsu1 = *reinterpret_cast<const f32x4*>(&weight_scale[bs_gate_base + n_half + 4]);
            const uint64_t act_expert_base = static_cast<uint64_t>(expert_id) * size_m * n_half;
            const int active_rows = min(16, valid_m - block_m_base);
            const int row = block_m_base + row_id;
            float lane_amax = 0.0f;
            if (row < valid_m) {
                const float a_s = input_scale[static_cast<uint64_t>(expert_id) * size_m + row];
                u16x8 packed;
                auto elem = [&](int c_g, int c_u, float sg, float su, int out_i) __attribute__((always_inline)) {
                    uint16_t v = clamped_silu_mul_bf16_u16(float(c_g) * a_s * sg, float(c_u) * a_s * su, clamp_limit);
                    packed[out_i] = v;
                    lane_amax = fmaxf(lane_amax, fabsf(bf16_u16_to_f32(v)));
                };
                elem(C00[0], C01[0], bsg0[0], bsu0[0], 0);
                elem(C10[0], C11[0], bsg0[1], bsu0[1], 1);
                elem(C00[1], C01[1], bsg0[2], bsu0[2], 2);
                elem(C10[1], C11[1], bsg0[3], bsu0[3], 3);
                elem(C00[2], C01[2], bsg1[0], bsu1[0], 4);
                elem(C10[2], C11[2], bsg1[1], bsu1[1], 5);
                elem(C00[3], C01[3], bsg1[2], bsu1[2], 6);
                elem(C10[3], C11[3], bsg1[3], bsu1[3], 7);
                if constexpr (STAGE == 6) {
                    const u32x4 rsrc_ws = make_rsrc_u(ws_act + act_expert_base + ep_col + warp_id * 32 + col_id * 8);
                    u32x4 pv; __builtin_memcpy(&pv, &packed, 16);
                    bstore_x4<true>(pv, rsrc_ws, 0, row * (n_half * 2));
                } else {
                    bhalf_t* act_out = ws_act + act_expert_base + ep_col + warp_id * 32 + col_id * 8;
                    *reinterpret_cast<u16x8*>(&act_out[static_cast<uint64_t>(row) * n_half]) = packed;
                }
            }
            if constexpr (STAGE >= 3 && STAGE != 6) {
                lane_amax = fmaxf(lane_amax, __shfl_xor(lane_amax, 16));
                lane_amax = fmaxf(lane_amax, __shfl_xor(lane_amax, 32));
                if (col_id == 0) s_amax[row_id][warp_id] = lane_amax;
                __syncthreads();
                if (tid < active_rows) {
                    float m = s_amax[tid][0];
                    #pragma unroll
                    for (int w = 1; w < 8; ++w) m = fmaxf(m, s_amax[tid][w]);
                    const uint64_t r_idx = static_cast<uint64_t>(expert_id) * size_m + (block_m_base + tid);
                    __hip_atomic_fetch_max(&row_amax_u32[r_idx], __float_as_uint(m), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
                WVM(0);
                __syncthreads();
                const int max_m_blocks = (static_cast<int>(size_m) + 15) / 16;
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
                    if constexpr (STAGE >= 4) {
                        const u32x4 rsrc_act = make_rsrc_u(ws_act + act_expert_base);
                        const int n_vec16 = n_half >> 3;
                        #pragma unroll 1
                        for (int lr = warp_id; lr < active_rows; lr += 8) {
                            const int row2 = block_m_base + lr;
                            const float inv = s_inv[lr];
                            const int row_byte_off = row2 * (n_half * 2);
                            int8_t* q_row = mid_i8 + (static_cast<uint64_t>(expert_id) * size_m + row2) * n_half;
                            auto qstore = [&](const u32x4& raw, int v_idx) __attribute__((always_inline)) {
                                uint64_t qpack = 0;
                                #pragma unroll
                                for (int w = 0; w < 4; ++w) {
                                    uint16_t lo16 = static_cast<uint16_t>(raw[w] & 0xFFFFu);
                                    uint16_t hi16 = static_cast<uint16_t>(raw[w] >> 16);
                                    int8_t q_lo = static_cast<int8_t>(fminf(fmaxf(rne_f32(bf16_u16_to_f32(lo16) * inv), -128.0f), 127.0f));
                                    int8_t q_hi = static_cast<int8_t>(fminf(fmaxf(rne_f32(bf16_u16_to_f32(hi16) * inv), -128.0f), 127.0f));
                                    qpack |= (static_cast<uint64_t>(static_cast<uint8_t>(q_lo)) << ((w * 2) * 8));
                                    qpack |= (static_cast<uint64_t>(static_cast<uint8_t>(q_hi)) << ((w * 2 + 1) * 8));
                                }
                                *reinterpret_cast<uint64_t*>(q_row + v_idx * 8) = qpack;
                            };
                            u32x4 r0, r1;
                            bload_x4_glc(r0, rsrc_act, row_byte_off, (lane_id + 0)   * 16);
                            bload_x4_glc(r1, rsrc_act, row_byte_off, (lane_id + 64)  * 16);
                            WVM(0); qstore(r0, lane_id + 0); qstore(r1, lane_id + 64);
                            bload_x4_glc(r0, rsrc_act, row_byte_off, (lane_id + 128) * 16);
                            bload_x4_glc(r1, rsrc_act, row_byte_off, (lane_id + 192) * 16);
                            WVM(0); qstore(r0, lane_id + 128); qstore(r1, lane_id + 192);
                            if (lane_id + 256 < n_vec16) {
                                bload_x4_glc(r0, rsrc_act, row_byte_off, (lane_id + 256) * 16);
                                WVM(0); qstore(r0, lane_id + 256);
                            }
                        }
                    }
                }
            }
        }
    }
}

void run_ab(torch::Tensor a, torch::Tensor w, torch::Tensor ws, torch::Tensor mi, torch::Tensor ms,
            torch::Tensor as, torch::Tensor bs, torch::Tensor mm, torch::Tensor ra, torch::Tensor td,
            int stage, int grid) {
    const c10::cuda::OptionalCUDAGuard g(device_of(a));
    auto s = at::hip::getCurrentHIPStream();
    uint32_t E = a.size(0), M = a.size(1), K = a.size(2), N = bs.size(1);
#define LAB(ST) ablate_kernel<ST><<<dim3(grid,1,1), dim3(512,1,1), 0, s>>>( \
    a.data_ptr<int8_t>(), w.data_ptr<int8_t>(), reinterpret_cast<bhalf_t*>(ws.data_ptr()), \
    mi.data_ptr<int8_t>(), ms.data_ptr<float>(), as.data_ptr<float>(), bs.data_ptr<float>(), \
    mm.data_ptr<int32_t>(), reinterpret_cast<uint32_t*>(ra.data_ptr<int32_t>()), td.data_ptr<int32_t>(), \
    M, N, K, E, 10.0f)
    switch (stage) {
        case 0: LAB(0); break;
        case 1: LAB(1); break;
        case 2: LAB(2); break;
        case 3: LAB(3); break;
        case 4: LAB(4); break;
        case 6: LAB(6); break;
    }
#undef LAB
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("run_ab", &run_ab); }
