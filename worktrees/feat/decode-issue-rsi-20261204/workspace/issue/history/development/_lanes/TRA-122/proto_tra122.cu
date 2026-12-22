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
using i8x8  = vec_t<int8_t, 8>;
using u16x8 = vec_t<uint16_t, 8>;

__device__ __forceinline__ u32x4 make_rsrc_uniform(const void* ptr) {
    uint64_t p = reinterpret_cast<uint64_t>(ptr);
    uint32_t lo = __builtin_hcu_readfirstlane(static_cast<uint32_t>(p));
    uint32_t hi = __builtin_hcu_readfirstlane(static_cast<uint32_t>(p >> 32));
    u32x4 r;
    r[0] = lo;
    r[1] = hi + 0x00800000u;
    r[2] = 0x80000000u;
    r[3] = 0x00020000u;
    return r;
}

template <bool SLC>
__device__ __forceinline__ void buf_load_x4(u32x4& dst, u32x4 rsrc, int s_off, int v_off) {
    if constexpr (SLC) {
        asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0 slc\n"
                     : "=v"(dst) : "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
    } else {
        asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0\n"
                     : "=v"(dst) : "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
    }
}

__device__ __forceinline__ void buf_load_x4_glc(u32x4& dst, u32x4 rsrc, int s_off, int v_off) {
    asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0 glc\n"
                 : "=v"(dst) : "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
}

#define WAIT_VMCNT(X) do { __builtin_hcu_sched_barrier(0); asm volatile("s_waitcnt vmcnt(" #X ")\n\t" ::: "memory"); __builtin_hcu_sched_barrier(0); } while(0)

__device__ __forceinline__ void unpack_and_mmac_16x32x64(
    const u32x4& a_raw,
    const u32x4& b_raw,
    i32x4& c0,
    i32x4& c1)
{
    union { uint32_t u[2]; i8x8 v; } av0, av1, bv;
    av0.u[0] = a_raw[0]; av0.u[1] = a_raw[1];
    av1.u[0] = a_raw[2]; av1.u[1] = a_raw[3];

    {
        uint32_t pv = b_raw[0];
        bv.u[0] = pv & 0xf0f0f0f0u;
        bv.u[1] = (pv << 4) & 0xf0f0f0f0u;
        c0 = __builtin_hcu_mmac_i32_16x16x32_i8(av0.v, bv.v, c0);
    }
    {
        uint32_t pv = b_raw[1];
        bv.u[0] = pv & 0xf0f0f0f0u;
        bv.u[1] = (pv << 4) & 0xf0f0f0f0u;
        c0 = __builtin_hcu_mmac_i32_16x16x32_i8(av1.v, bv.v, c0);
    }
    {
        uint32_t pv = b_raw[2];
        bv.u[0] = pv & 0xf0f0f0f0u;
        bv.u[1] = (pv << 4) & 0xf0f0f0f0u;
        c1 = __builtin_hcu_mmac_i32_16x16x32_i8(av0.v, bv.v, c1);
    }
    {
        uint32_t pv = b_raw[3];
        bv.u[0] = pv & 0xf0f0f0f0u;
        bv.u[1] = (pv << 4) & 0xf0f0f0f0u;
        c1 = __builtin_hcu_mmac_i32_16x16x32_i8(av1.v, bv.v, c1);
    }
}

__device__ __forceinline__ float bf16_round_f32(float x) {
    uint16_t b;
    asm volatile("v_cvt_bf16_f32 %0, %1\n\t" : "=v"(b) : "v"(x));
    uint32_t u = static_cast<uint32_t>(b) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint16_t f32_to_bf16_u16(float x) {
    uint16_t b;
    asm volatile("v_cvt_bf16_f32 %0, %1\n\t" : "=v"(b) : "v"(x));
    return b;
}

__device__ __forceinline__ float bf16_u16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    return __uint_as_float(u);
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

// =========================================================================
// KERNEL 1: Pure W4A8 Masked GEMM - Barrier-free Direct-A, Compile-time Unrolled Ring!
// =========================================================================
template <int BM, int N_LOOP, bool B_SLC, bool USE_ATOMIC_QUEUE, int MAX_WG_PER_CU>
__global__ void __launch_bounds__(256, MAX_WG_PER_CU)
w4a8_masked_directA_kernel(
    const int8_t* __restrict__ input,
    const int8_t* __restrict__ qweight,
    bhalf_t* __restrict__ output,
    const float* __restrict__ input_scale,
    const float* __restrict__ weight_scale,
    const int32_t* __restrict__ masked_m,
    uint32_t size_m,
    uint32_t size_n,
    uint32_t size_k,
    uint32_t experts,
    int32_t* __restrict__ atomic_state,
    bool enable_overlap,
    int32_t* __restrict__ signal)
{
    constexpr int BLOCK_N = 128;
    constexpr int M_TILES = BM / 16;
    const int warp_id = __builtin_hcu_readfirstlane(threadIdx.x >> 6);
    const int lane_id = threadIdx.x & 63;
    const int row_id  = lane_id & 15;
    const int col_id  = lane_id >> 4;

    const int n_blocks = static_cast<int>(size_n) / (BLOCK_N * N_LOOP);
    const int k_steps  = static_cast<int>(size_k) >> 6; // K / 64 (80 for 5120, 36 for 2304)
    const int k_stride_b = 32 * static_cast<int>(size_n);
    const int m_bands_per_expert = (static_cast<int>(size_m) + 63) >> 6;
    constexpr int kTilesPerBand = 64 / BM;

    __shared__ int s_masked_m[256];
    __shared__ int s_prefix[257];
    __shared__ int s_task_id;
    if (threadIdx.x < experts) {
        s_masked_m[threadIdx.x] = masked_m[threadIdx.x];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int e = 0; e < static_cast<int>(experts); ++e) {
            s_prefix[e] = acc;
            int vm = s_masked_m[e];
            int mb = vm > 0 ? ((vm + BM - 1) / BM) : 0;
            acc += mb * n_blocks;
        }
        s_prefix[experts] = acc;
    }
    __syncthreads();
    const int total_tasks = __builtin_hcu_readfirstlane(s_prefix[experts]);

    int static_task = blockIdx.x;
    int scan_e = 0;

    while (true) {
        int task;
        if constexpr (USE_ATOMIC_QUEUE) {
            if (threadIdx.x == 0) {
                s_task_id = __hip_atomic_fetch_add(&atomic_state[0], 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
            __syncthreads();
            task = __builtin_hcu_readfirstlane(s_task_id);
        } else {
            task = __builtin_hcu_readfirstlane(static_task);
            static_task += gridDim.x;
        }
        if (task >= total_tasks) break;

        while (scan_e + 1 < static_cast<int>(experts) && s_prefix[scan_e + 1] <= task) {
            scan_e++;
        }
        const int expert_id = __builtin_hcu_readfirstlane(scan_e);
        const int valid_m = __builtin_hcu_readfirstlane(s_masked_m[expert_id]);
        const int local_tile = task - s_prefix[expert_id];
        const int block_in_expert = __builtin_hcu_readfirstlane(local_tile / n_blocks);
        const int bidy = __builtin_hcu_readfirstlane(local_tile - block_in_expert * n_blocks);
        const int block_m_base = block_in_expert * BM;

        const uint64_t a_expert_off = static_cast<uint64_t>(expert_id) * size_m * size_k;
        const u32x4 rsrc_a = make_rsrc_uniform(input + a_expert_off);

        const uint64_t b_expert_off = (static_cast<uint64_t>(size_n) * (size_k >> 1)) * expert_id
                                    + static_cast<uint64_t>(bidy) * 32 * BLOCK_N * N_LOOP;
        const u32x4 rsrc_b = make_rsrc_uniform(qweight + b_expert_off);

        int v_off_a[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int r = block_m_base + mt * 16 + row_id;
            int r_safe = (r < valid_m) ? r : block_m_base;
            v_off_a[mt] = r_safe * static_cast<int>(size_k) + col_id * 16;
        }
        const int v_off_b = warp_id * 1024 + row_id * 16 + col_id * 256;

        i32x4 C0[N_LOOP][M_TILES];
        i32x4 C1[N_LOOP][M_TILES];
        #pragma unroll
        for (int nl = 0; nl < N_LOOP; ++nl) {
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                C0[nl][mt] = {0, 0, 0, 0};
                C1[nl][mt] = {0, 0, 0, 0};
            }
        }

        if constexpr (N_LOOP == 1) {
            // 4-stage compile-time unrolled B ring + 2-stage A ring!
            // Requires k_steps % 4 == 0 (80 and 36 both satisfy!)
            u32x4 b0, b1, b2, b3;
            u32x4 a0[M_TILES], a1[M_TILES];

            // Prologue: B[0,1,2,3], A[0,1]
            int b_off = 0;
            int a_off = 0;
            buf_load_x4<B_SLC>(b0, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
            buf_load_x4<B_SLC>(b1, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
            buf_load_x4<B_SLC>(b2, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
            buf_load_x4<B_SLC>(b3, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) buf_load_x4<false>(a0[mt], rsrc_a, a_off, v_off_a[mt]);
            a_off += 64;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) buf_load_x4<false>(a1[mt], rsrc_a, a_off, v_off_a[mt]);
            a_off += 64;

            auto step = [&](u32x4& b_cur, u32x4 (&a_cur)[M_TILES]) __attribute__((always_inline)) {
                if constexpr (M_TILES == 1) {
                    WAIT_VMCNT(4); // 3 B + 1 A still in flight
                } else {
                    WAIT_VMCNT(5); // 3 B + 2 A still in flight
                }
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    unpack_and_mmac_16x32x64(a_cur[mt], b_cur, C0[0][mt], C1[0][mt]);
                }
                buf_load_x4<B_SLC>(b_cur, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) buf_load_x4<false>(a_cur[mt], rsrc_a, a_off, v_off_a[mt]);
                a_off += 64;
            };

            // Steady state: step by 4 K-steps (256 K-elements per iter)
            #pragma unroll 1
            for (int k = 0; k < k_steps - 4; k += 4) {
                step(b0, a0);
                step(b1, a1);
                step(b2, a0);
                step(b3, a1);
            }

            // Epilogue: 4 remaining B steps + 2 remaining A loads
            if constexpr (M_TILES == 1) WAIT_VMCNT(4); else WAIT_VMCNT(5);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) unpack_and_mmac_16x32x64(a0[mt], b0, C0[0][mt], C1[0][mt]);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) buf_load_x4<false>(a0[mt], rsrc_a, a_off, v_off_a[mt]);
            a_off += 64;

            if constexpr (M_TILES == 1) WAIT_VMCNT(3); else WAIT_VMCNT(4);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) unpack_and_mmac_16x32x64(a1[mt], b1, C0[0][mt], C1[0][mt]);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) buf_load_x4<false>(a1[mt], rsrc_a, a_off, v_off_a[mt]);

            WAIT_VMCNT(0);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) unpack_and_mmac_16x32x64(a0[mt], b2, C0[0][mt], C1[0][mt]);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) unpack_and_mmac_16x32x64(a1[mt], b3, C0[0][mt], C1[0][mt]);
        } else if constexpr (N_LOOP == 2) {
            // 2-stage compile-time unrolled B+A ring (4 B loads in flight!)
            // Requires k_steps % 2 == 0
            constexpr int n_stride_b = BLOCK_N * 32; // 4096 bytes
            u32x4 b00, b01, b10, b11;
            u32x4 a0[M_TILES], a1[M_TILES];

            int b_off = 0;
            int a_off = 0;
            buf_load_x4<B_SLC>(b00, rsrc_b, b_off, v_off_b);
            buf_load_x4<B_SLC>(b01, rsrc_b, b_off + n_stride_b, v_off_b);
            b_off += k_stride_b;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) buf_load_x4<false>(a0[mt], rsrc_a, a_off, v_off_a[mt]);
            a_off += 64;

            buf_load_x4<B_SLC>(b10, rsrc_b, b_off, v_off_b);
            buf_load_x4<B_SLC>(b11, rsrc_b, b_off + n_stride_b, v_off_b);
            b_off += k_stride_b;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) buf_load_x4<false>(a1[mt], rsrc_a, a_off, v_off_a[mt]);
            a_off += 64;

            auto step2 = [&](u32x4& bb0, u32x4& bb1, u32x4 (&aa)[M_TILES]) __attribute__((always_inline)) {
                if constexpr (M_TILES == 1) {
                    WAIT_VMCNT(3);
                } else {
                    WAIT_VMCNT(4);
                }
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    unpack_and_mmac_16x32x64(aa[mt], bb0, C0[0][mt], C1[0][mt]);
                    unpack_and_mmac_16x32x64(aa[mt], bb1, C0[1][mt], C1[1][mt]);
                }
                buf_load_x4<B_SLC>(bb0, rsrc_b, b_off, v_off_b);
                buf_load_x4<B_SLC>(bb1, rsrc_b, b_off + n_stride_b, v_off_b);
                b_off += k_stride_b;
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) buf_load_x4<false>(aa[mt], rsrc_a, a_off, v_off_a[mt]);
                a_off += 64;
            };

            #pragma unroll 1
            for (int k = 0; k < k_steps - 2; k += 2) {
                step2(b00, b01, a0);
                step2(b10, b11, a1);
            }
            if constexpr (M_TILES == 1) WAIT_VMCNT(3); else WAIT_VMCNT(4);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                unpack_and_mmac_16x32x64(a0[mt], b00, C0[0][mt], C1[0][mt]);
                unpack_and_mmac_16x32x64(a0[mt], b01, C0[1][mt], C1[1][mt]);
            }
            WAIT_VMCNT(0);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                unpack_and_mmac_16x32x64(a1[mt], b10, C0[0][mt], C1[0][mt]);
                unpack_and_mmac_16x32x64(a1[mt], b11, C0[1][mt], C1[1][mt]);
            }
        }

        // Epilogue
        const uint64_t bs_base = static_cast<uint64_t>(expert_id) * size_n
                               + static_cast<uint64_t>(bidy) * BLOCK_N * N_LOOP
                               + warp_id * 32 + col_id * 8;
        float bs[N_LOOP][8];
        #pragma unroll
        for (int nl = 0; nl < N_LOOP; ++nl) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                bs[nl][i] = weight_scale[bs_base + nl * BLOCK_N + i];
            }
        }

        bhalf_t* g_out = output + (static_cast<uint64_t>(expert_id) * size_m) * size_n
                       + static_cast<uint64_t>(bidy) * BLOCK_N * N_LOOP
                       + warp_id * 32 + col_id * 8;

        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int row = block_m_base + mt * 16 + row_id;
            if (row < valid_m) {
                const float a_s = input_scale[static_cast<uint64_t>(expert_id) * size_m + row];
                #pragma unroll
                for (int nl = 0; nl < N_LOOP; ++nl) {
                    u16x8 packed;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const float lo = static_cast<float>(C0[nl][mt][r]) * a_s * bs[nl][r * 2];
                        const float hi = static_cast<float>(C1[nl][mt][r]) * a_s * bs[nl][r * 2 + 1];
                        packed[r * 2]     = f32_to_bf16_u16(lo);
                        packed[r * 2 + 1] = f32_to_bf16_u16(hi);
                    }
                    *reinterpret_cast<u16x8*>(&g_out[static_cast<uint64_t>(row) * size_n + nl * BLOCK_N]) = packed;
                }
            }
        }

        if (enable_overlap) {
            WAIT_VMCNT(0);
            __syncthreads();
            if (threadIdx.x == 0) {
                int* slot = signal + expert_id * m_bands_per_expert + block_in_expert / kTilesPerBand;
                const int expert_tiles = (valid_m + BM - 1) / BM;
                const int band_id = block_in_expert / kTilesPerBand;
                const int rem_tiles = expert_tiles - band_id * kTilesPerBand;
                const int band_tiles = rem_tiles < kTilesPerBand ? rem_tiles : kTilesPerBand;
                const int old = atomicAdd(slot, 1);
                if (old + 1 == band_tiles * n_blocks) {
                    atomicAdd(slot, (kTilesPerBand - band_tiles) * n_blocks);
                }
            }
        }
    }

    if constexpr (USE_ATOMIC_QUEUE) {
        __syncthreads();
        if (threadIdx.x == 0) {
            int done = __hip_atomic_fetch_add(&atomic_state[1], 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            if (done + 1 == static_cast<int>(gridDim.x)) {
                __hip_atomic_store(&atomic_state[0], 0, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&atomic_state[1], 0, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
}

// =========================================================================
// KERNEL 2: FUSED W13 + SiLU-Clamp(10.0) + Per-Token INT8 Quant!
// Compile-time unrolled 2-stage paired Gate+Up K-loop, ZERO s_barrier in K-loop!
// =========================================================================
template <int BM, bool B_SLC, bool USE_ATOMIC_QUEUE, int MAX_WG_PER_CU>
__global__ void __launch_bounds__(256, MAX_WG_PER_CU)
w4a8_masked_w13_fused_silu_quant_kernel(
    const int8_t* __restrict__ input,
    const int8_t* __restrict__ qweight,
    bhalf_t* __restrict__ workspace_act,
    int8_t* __restrict__ mid_i8,
    float* __restrict__ mid_scale,
    const float* __restrict__ input_scale,
    const float* __restrict__ weight_scale,
    const int32_t* __restrict__ masked_m,
    uint32_t size_m,
    uint32_t size_n,
    uint32_t size_k,
    uint32_t experts,
    float clamp_limit,
    uint32_t* __restrict__ row_amax_u32,
    int32_t* __restrict__ tile_done,
    int32_t* __restrict__ atomic_state)
{
    constexpr int BLOCK_N = 128;
    constexpr int M_TILES = BM / 16;
    const int warp_id = __builtin_hcu_readfirstlane(threadIdx.x >> 6);
    const int lane_id = threadIdx.x & 63;
    const int row_id  = lane_id & 15;
    const int col_id  = lane_id >> 4;

    const int n_half = static_cast<int>(size_n) >> 1;
    const int n_blocks = n_half / BLOCK_N;
    const int k_steps  = static_cast<int>(size_k) >> 6;
    const int k_stride_b = 32 * static_cast<int>(size_n);
    const int up_byte_off = n_half * 32;
    const int max_m_blocks = (static_cast<int>(size_m) + BM - 1) / BM;

    __shared__ int s_masked_m[256];
    __shared__ int s_prefix[257];
    __shared__ int s_task_id;
    __shared__ float s_amax[BM][4];
    __shared__ int s_is_last;

    if (threadIdx.x < experts) {
        s_masked_m[threadIdx.x] = masked_m[threadIdx.x];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int e = 0; e < static_cast<int>(experts); ++e) {
            s_prefix[e] = acc;
            int vm = s_masked_m[e];
            int mb = vm > 0 ? ((vm + BM - 1) / BM) : 0;
            acc += mb * n_blocks;
        }
        s_prefix[experts] = acc;
    }
    __syncthreads();
    const int total_tasks = __builtin_hcu_readfirstlane(s_prefix[experts]);

    int static_task = blockIdx.x;
    int scan_e = 0;

    while (true) {
        int task;
        if constexpr (USE_ATOMIC_QUEUE) {
            if (threadIdx.x == 0) {
                s_task_id = __hip_atomic_fetch_add(&atomic_state[0], 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
            __syncthreads();
            task = __builtin_hcu_readfirstlane(s_task_id);
        } else {
            task = __builtin_hcu_readfirstlane(static_task);
            static_task += gridDim.x;
        }
        if (task >= total_tasks) break;

        while (scan_e + 1 < static_cast<int>(experts) && s_prefix[scan_e + 1] <= task) {
            scan_e++;
        }
        const int expert_id = __builtin_hcu_readfirstlane(scan_e);
        const int valid_m = __builtin_hcu_readfirstlane(s_masked_m[expert_id]);
        const int local_tile = task - s_prefix[expert_id];
        const int block_in_expert = __builtin_hcu_readfirstlane(local_tile / n_blocks);
        const int bidy = __builtin_hcu_readfirstlane(local_tile - block_in_expert * n_blocks);
        const int block_m_base = block_in_expert * BM;

        const uint64_t a_expert_off = static_cast<uint64_t>(expert_id) * size_m * size_k;
        const u32x4 rsrc_a = make_rsrc_uniform(input + a_expert_off);

        const uint64_t b_gate_off = (static_cast<uint64_t>(size_n) * (size_k >> 1)) * expert_id
                                  + static_cast<uint64_t>(bidy) * 32 * BLOCK_N;
        const u32x4 rsrc_b_gate = make_rsrc_uniform(qweight + b_gate_off);
        const u32x4 rsrc_b_up   = make_rsrc_uniform(qweight + b_gate_off + up_byte_off);

        int v_off_a[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int r = block_m_base + mt * 16 + row_id;
            int r_safe = (r < valid_m) ? r : block_m_base;
            v_off_a[mt] = r_safe * static_cast<int>(size_k) + col_id * 16;
        }
        const int v_off_b = warp_id * 1024 + row_id * 16 + col_id * 256;

        i32x4 G0[M_TILES], G1[M_TILES], U0[M_TILES], U1[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            G0[mt] = {0, 0, 0, 0}; G1[mt] = {0, 0, 0, 0};
            U0[mt] = {0, 0, 0, 0}; U1[mt] = {0, 0, 0, 0};
        }

        // Compile-time unrolled 2-stage paired Gate+Up K-loop
        u32x4 bg0, bu0, bg1, bu1;
        u32x4 a0[M_TILES], a1[M_TILES];
        int b_off = 0;
        int a_off = 0;

        buf_load_x4<B_SLC>(bg0, rsrc_b_gate, b_off, v_off_b);
        buf_load_x4<B_SLC>(bu0, rsrc_b_up,   b_off, v_off_b);
        b_off += k_stride_b;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) buf_load_x4<false>(a0[mt], rsrc_a, a_off, v_off_a[mt]);
        a_off += 64;

        buf_load_x4<B_SLC>(bg1, rsrc_b_gate, b_off, v_off_b);
        buf_load_x4<B_SLC>(bu1, rsrc_b_up,   b_off, v_off_b);
        b_off += k_stride_b;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) buf_load_x4<false>(a1[mt], rsrc_a, a_off, v_off_a[mt]);
        a_off += 64;

        auto step_gu = [&](u32x4& bg, u32x4& bu, u32x4 (&aa)[M_TILES]) __attribute__((always_inline)) {
            if constexpr (M_TILES == 1) {
                WAIT_VMCNT(3);
            } else {
                WAIT_VMCNT(4);
            }
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                unpack_and_mmac_16x32x64(aa[mt], bg, G0[mt], G1[mt]);
                unpack_and_mmac_16x32x64(aa[mt], bu, U0[mt], U1[mt]);
            }
            buf_load_x4<B_SLC>(bg, rsrc_b_gate, b_off, v_off_b);
            buf_load_x4<B_SLC>(bu, rsrc_b_up,   b_off, v_off_b);
            b_off += k_stride_b;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) buf_load_x4<false>(aa[mt], rsrc_a, a_off, v_off_a[mt]);
            a_off += 64;
        };

        #pragma unroll 1
        for (int k = 0; k < k_steps - 2; k += 2) {
            step_gu(bg0, bu0, a0);
            step_gu(bg1, bu1, a1);
        }
        if constexpr (M_TILES == 1) WAIT_VMCNT(3); else WAIT_VMCNT(4);
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            unpack_and_mmac_16x32x64(a0[mt], bg0, G0[mt], G1[mt]);
            unpack_and_mmac_16x32x64(a0[mt], bu0, U0[mt], U1[mt]);
        }
        WAIT_VMCNT(0);
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            unpack_and_mmac_16x32x64(a1[mt], bg1, G0[mt], G1[mt]);
            unpack_and_mmac_16x32x64(a1[mt], bu1, U0[mt], U1[mt]);
        }

        // Epilogue: fused SiLU-Clamp + BF16 store to workspace_act + row amax
        const uint64_t bs_gate_base = static_cast<uint64_t>(expert_id) * size_n
                                    + static_cast<uint64_t>(bidy) * BLOCK_N
                                    + warp_id * 32 + col_id * 8;
        float bs_g[8], bs_u[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            bs_g[i] = weight_scale[bs_gate_base + i];
            bs_u[i] = weight_scale[bs_gate_base + n_half + i];
        }

        const uint64_t act_expert_base = static_cast<uint64_t>(expert_id) * size_m * n_half;
        bhalf_t* act_out = workspace_act + act_expert_base
                         + static_cast<uint64_t>(bidy) * BLOCK_N + warp_id * 32 + col_id * 8;

        const int active_rows_in_blk = min(BM, valid_m - block_m_base);

        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int local_r = mt * 16 + row_id;
            const int row = block_m_base + local_r;
            float lane_amax = 0.0f;
            if (row < valid_m) {
                const float a_s = input_scale[static_cast<uint64_t>(expert_id) * size_m + row];
                u16x8 packed;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float g_lo = static_cast<float>(G0[mt][r]) * a_s * bs_g[r * 2];
                    const float u_lo = static_cast<float>(U0[mt][r]) * a_s * bs_u[r * 2];
                    const uint16_t v_lo = clamped_silu_mul_bf16_u16(g_lo, u_lo, clamp_limit);
                    packed[r * 2] = v_lo;
                    lane_amax = fmaxf(lane_amax, fabsf(bf16_u16_to_f32(v_lo)));

                    const float g_hi = static_cast<float>(G1[mt][r]) * a_s * bs_g[r * 2 + 1];
                    const float u_hi = static_cast<float>(U1[mt][r]) * a_s * bs_u[r * 2 + 1];
                    const uint16_t v_hi = clamped_silu_mul_bf16_u16(g_hi, u_hi, clamp_limit);
                    packed[r * 2 + 1] = v_hi;
                    lane_amax = fmaxf(lane_amax, fabsf(bf16_u16_to_f32(v_hi)));
                }
                *reinterpret_cast<u16x8*>(&act_out[static_cast<uint64_t>(row) * n_half]) = packed;
            }
            lane_amax = fmaxf(lane_amax, __shfl_xor(lane_amax, 16));
            lane_amax = fmaxf(lane_amax, __shfl_xor(lane_amax, 32));
            if (col_id == 0) {
                s_amax[local_r][warp_id] = lane_amax;
            }
        }

        __syncthreads();
        if (threadIdx.x < static_cast<uint32_t>(active_rows_in_blk)) {
            const int lr = threadIdx.x;
            float m0 = fmaxf(s_amax[lr][0], s_amax[lr][1]);
            float m1 = fmaxf(s_amax[lr][2], s_amax[lr][3]);
            float blk_amax = fmaxf(m0, m1);
            const uint32_t amax_bits = __float_as_uint(blk_amax);
            const uint64_t r_idx = static_cast<uint64_t>(expert_id) * size_m + (block_m_base + lr);
            __hip_atomic_fetch_max(&row_amax_u32[r_idx], amax_bits, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }

        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            const int slot_idx = expert_id * max_m_blocks + block_in_expert;
            const int old = __hip_atomic_fetch_add(&tile_done[slot_idx], 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            s_is_last = (old + 1 == n_blocks) ? 1 : 0;
        }
        __syncthreads();

        if (s_is_last) {
            const u32x4 rsrc_act = make_rsrc_uniform(workspace_act + act_expert_base);
            const int n_vec16 = n_half >> 3;
            for (int lr = 0; lr < active_rows_in_blk; ++lr) {
                const int row = block_m_base + lr;
                const uint64_t r_idx = static_cast<uint64_t>(expert_id) * size_m + row;
                if (threadIdx.x == 0) {
                    uint32_t amax_bits = __hip_atomic_load(&row_amax_u32[r_idx], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                    __hip_atomic_store(&row_amax_u32[r_idx], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    s_amax[0][0] = __uint_as_float(amax_bits);
                }
                __syncthreads();
                const float amax = fmaxf(s_amax[0][0], 1.0e-10f);
                const float scale = __fdiv_rn(amax, 127.0f);
                const float inv   = __fdiv_rn(127.0f, amax);
                if (threadIdx.x == 0) {
                    mid_scale[r_idx] = scale;
                }

                const int row_byte_off = row * (n_half * 2);
                int8_t* q_row = mid_i8 + (static_cast<uint64_t>(expert_id) * size_m + row) * n_half;

                for (int v = threadIdx.x; v < n_vec16; v += 256) {
                    u32x4 raw;
                    buf_load_x4_glc(raw, rsrc_act, row_byte_off, v * 16);
                    WAIT_VMCNT(0);
                    uint64_t qpack = 0;
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        uint16_t lo16 = static_cast<uint16_t>(raw[w] & 0xFFFFu);
                        uint16_t hi16 = static_cast<uint16_t>(raw[w] >> 16);
                        float f_lo = bf16_u16_to_f32(lo16);
                        float f_hi = bf16_u16_to_f32(hi16);
                        int8_t q_lo = static_cast<int8_t>(fminf(fmaxf(rne_f32(f_lo * inv), -128.0f), 127.0f));
                        int8_t q_hi = static_cast<int8_t>(fminf(fmaxf(rne_f32(f_hi * inv), -128.0f), 127.0f));
                        qpack |= (static_cast<uint64_t>(static_cast<uint8_t>(q_lo)) << ((w * 2) * 8));
                        qpack |= (static_cast<uint64_t>(static_cast<uint8_t>(q_hi)) << ((w * 2 + 1) * 8));
                    }
                    *reinterpret_cast<uint64_t*>(q_row + v * 8) = qpack;
                }
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                const int slot_idx = expert_id * max_m_blocks + block_in_expert;
                __hip_atomic_store(&tile_done[slot_idx], 0, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }

    if constexpr (USE_ATOMIC_QUEUE) {
        __syncthreads();
        if (threadIdx.x == 0) {
            int done = __hip_atomic_fetch_add(&atomic_state[1], 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            if (done + 1 == static_cast<int>(gridDim.x)) {
                __hip_atomic_store(&atomic_state[0], 0, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&atomic_state[1], 0, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
}

void run_directA_gemm(
    torch::Tensor input, torch::Tensor b_qweight, torch::Tensor output,
    torch::Tensor a_scale, torch::Tensor b_scale, torch::Tensor masked_m,
    torch::Tensor atomic_state, int variant, int grid_blocks)
{
    const c10::cuda::OptionalCUDAGuard device_guard(device_of(input));
    const uint32_t experts = input.size(0);
    const uint32_t size_m  = input.size(1);
    const uint32_t size_k  = input.size(2);
    const uint32_t size_n  = output.size(2);
    auto stream = at::hip::getCurrentHIPStream();
    dim3 grid(grid_blocks, 1, 1);
    dim3 block(256, 1, 1);
    auto* a_ptr  = input.data_ptr<int8_t>();
    auto* b_ptr  = b_qweight.data_ptr<int8_t>();
    auto* c_ptr  = reinterpret_cast<bhalf_t*>(output.data_ptr());
    auto* as_ptr = a_scale.data_ptr<float>();
    auto* bs_ptr = b_scale.data_ptr<float>();
    auto* mm_ptr = masked_m.data_ptr<int32_t>();
    auto* st_ptr = atomic_state.data_ptr<int32_t>();

    if (variant == 0) {
        w4a8_masked_directA_kernel<16, 1, true, false, 4><<<grid, block, 0, stream>>>(
            a_ptr, b_ptr, c_ptr, as_ptr, bs_ptr, mm_ptr, size_m, size_n, size_k, experts, st_ptr, false, nullptr);
    } else if (variant == 1) {
        w4a8_masked_directA_kernel<16, 1, true, true, 4><<<grid, block, 0, stream>>>(
            a_ptr, b_ptr, c_ptr, as_ptr, bs_ptr, mm_ptr, size_m, size_n, size_k, experts, st_ptr, false, nullptr);
    } else if (variant == 2) {
        w4a8_masked_directA_kernel<16, 1, false, true, 4><<<grid, block, 0, stream>>>(
            a_ptr, b_ptr, c_ptr, as_ptr, bs_ptr, mm_ptr, size_m, size_n, size_k, experts, st_ptr, false, nullptr);
    } else if (variant == 3) {
        w4a8_masked_directA_kernel<16, 2, true, true, 4><<<grid, block, 0, stream>>>(
            a_ptr, b_ptr, c_ptr, as_ptr, bs_ptr, mm_ptr, size_m, size_n, size_k, experts, st_ptr, false, nullptr);
    } else if (variant == 4) {
        w4a8_masked_directA_kernel<16, 2, false, true, 4><<<grid, block, 0, stream>>>(
            a_ptr, b_ptr, c_ptr, as_ptr, bs_ptr, mm_ptr, size_m, size_n, size_k, experts, st_ptr, false, nullptr);
    } else if (variant == 5) {
        w4a8_masked_directA_kernel<32, 1, true, true, 4><<<grid, block, 0, stream>>>(
            a_ptr, b_ptr, c_ptr, as_ptr, bs_ptr, mm_ptr, size_m, size_n, size_k, experts, st_ptr, false, nullptr);
    } else if (variant == 6) {
        w4a8_masked_directA_kernel<32, 2, true, true, 4><<<grid, block, 0, stream>>>(
            a_ptr, b_ptr, c_ptr, as_ptr, bs_ptr, mm_ptr, size_m, size_n, size_k, experts, st_ptr, false, nullptr);
    }
}

void run_fused_w13(
    torch::Tensor input, torch::Tensor b_qweight,
    torch::Tensor workspace_act, torch::Tensor mid_i8, torch::Tensor mid_scale,
    torch::Tensor a_scale, torch::Tensor b_scale, torch::Tensor masked_m,
    torch::Tensor row_amax, torch::Tensor tile_done, torch::Tensor atomic_state,
    float clamp_limit, int variant, int grid_blocks)
{
    const c10::cuda::OptionalCUDAGuard device_guard(device_of(input));
    const uint32_t experts = input.size(0);
    const uint32_t size_m  = input.size(1);
    const uint32_t size_k  = input.size(2);
    const uint32_t size_n  = b_scale.size(1);
    auto stream = at::hip::getCurrentHIPStream();
    dim3 grid(grid_blocks, 1, 1);
    dim3 block(256, 1, 1);
    auto* a_ptr  = input.data_ptr<int8_t>();
    auto* b_ptr  = b_qweight.data_ptr<int8_t>();
    auto* wa_ptr = reinterpret_cast<bhalf_t*>(workspace_act.data_ptr());
    auto* qi_ptr = mid_i8.data_ptr<int8_t>();
    auto* qs_ptr = mid_scale.data_ptr<float>();
    auto* as_ptr = a_scale.data_ptr<float>();
    auto* bs_ptr = b_scale.data_ptr<float>();
    auto* mm_ptr = masked_m.data_ptr<int32_t>();
    auto* ra_ptr = reinterpret_cast<uint32_t*>(row_amax.data_ptr<int32_t>());
    auto* td_ptr = tile_done.data_ptr<int32_t>();
    auto* st_ptr = atomic_state.data_ptr<int32_t>();

    if (variant == 0) {
        w4a8_masked_w13_fused_silu_quant_kernel<16, true, true, 4><<<grid, block, 0, stream>>>(
            a_ptr, b_ptr, wa_ptr, qi_ptr, qs_ptr, as_ptr, bs_ptr, mm_ptr,
            size_m, size_n, size_k, experts, clamp_limit, ra_ptr, td_ptr, st_ptr);
    } else if (variant == 1) {
        w4a8_masked_w13_fused_silu_quant_kernel<16, false, true, 4><<<grid, block, 0, stream>>>(
            a_ptr, b_ptr, wa_ptr, qi_ptr, qs_ptr, as_ptr, bs_ptr, mm_ptr,
            size_m, size_n, size_k, experts, clamp_limit, ra_ptr, td_ptr, st_ptr);
    } else if (variant == 2) {
        w4a8_masked_w13_fused_silu_quant_kernel<16, true, false, 4><<<grid, block, 0, stream>>>(
            a_ptr, b_ptr, wa_ptr, qi_ptr, qs_ptr, as_ptr, bs_ptr, mm_ptr,
            size_m, size_n, size_k, experts, clamp_limit, ra_ptr, td_ptr, st_ptr);
    } else if (variant == 3) {
        w4a8_masked_w13_fused_silu_quant_kernel<32, true, true, 4><<<grid, block, 0, stream>>>(
            a_ptr, b_ptr, wa_ptr, qi_ptr, qs_ptr, as_ptr, bs_ptr, mm_ptr,
            size_m, size_n, size_k, experts, clamp_limit, ra_ptr, td_ptr, st_ptr);
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run_directA_gemm", &run_directA_gemm);
    m.def("run_fused_w13", &run_fused_w13);
}
