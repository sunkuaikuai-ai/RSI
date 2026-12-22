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

// =========================================================================
// UNIFIED HIGH-BW W4A8 KERNEL FAMILY (Pure GEMM & Fused W13 SiLU-Clamp-Quant!)
//
// Template axes:
//   BM          : 16 or 32
//   WARPS       : 4 (256 thr, BLOCK_N=128) or 8 (512 thr, BLOCK_N=256)
//   N_LOOP      : 2 or 4 (for FUSED: N_LOOP must be 2 -> 1 gate + 1 up, or 4 -> 2 gate + 2 up)
//   USE_LDS_A   : false (Direct-A, 0 barriers in K-loop) or true (double-buffered LDS-A, 1 barrier / 128K!)
//   FUSED_SILU  : false (Pure BF16 GEMM) or true (Paired Gate+Up + SiLU-Clamp + Warp-Parallel L2 Quant, ZERO wbinvl1!)
//   USE_ATOMIC  : false (static strided persistent) or true (dynamic atomic queue, ZERO wbinvl1!)
// =========================================================================
template <int BM, int WARPS, int N_LOOP, bool USE_LDS_A, bool FUSED_SILU, bool USE_ATOMIC, bool B_SLC>
__global__ void __launch_bounds__(WARPS * 64, (WARPS == 8 ? 2 : 4))
w4a8_v2_kernel(
    const int8_t* __restrict__ input,
    const int8_t* __restrict__ qweight,
    bhalf_t* __restrict__ output_or_ws,  // Pure: [E, M, N]; Fused: ws_act [E, M, N/2]
    int8_t* __restrict__ mid_i8,         // Fused only: [E, M, N/2]
    float* __restrict__ mid_scale,       // Fused only: [E, M, 1]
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
    int32_t* __restrict__ atomic_state,
    bool enable_overlap,
    int32_t* __restrict__ signal)
{
    static_assert(!FUSED_SILU || (N_LOOP == 2 || N_LOOP == 4), "FUSED requires N_LOOP 2 or 4");
    constexpr int THREADS = WARPS * 64;
    constexpr int BLOCK_N = WARPS * 32;            // 128 (4W) or 256 (8W)
    constexpr int M_TILES = BM / 16;
    constexpr int HALF_NL = N_LOOP / 2;            // for FUSED: 1 (NL=2) or 2 (NL=4)

    const int tid     = threadIdx.x;
    const int warp_id = __builtin_hcu_readfirstlane(tid >> 6);
    const int lane_id = tid & 63;
    const int row_id  = lane_id & 15;
    const int col_id  = lane_id >> 4; // 0..3

    const int n_half   = static_cast<int>(size_n) >> 1;
    const int n_blocks = FUSED_SILU ? (n_half / (BLOCK_N * HALF_NL)) : (static_cast<int>(size_n) / (BLOCK_N * N_LOOP));
    const int k_steps  = static_cast<int>(size_k) >> 6; // K / 64 (80 or 36, always even!)
    const int k_stride_b = 32 * static_cast<int>(size_n);
    const int up_byte_off = n_half * 32;
    const int max_m_blocks = (static_cast<int>(size_m) + BM - 1) / BM;
    const int m_bands_per_expert = (static_cast<int>(size_m) + 63) >> 6;
    constexpr int kTilesPerBand = 64 / BM;

    // Shared memory:
    //   - s_masked_m, s_prefix, s_task_id, s_amax, s_inv, s_is_last
    //   - If USE_LDS_A: double-buffered A_lds[2][2 * BM * 64] = 2 * BM * 128 bytes
    //     (4096 bytes for BM=16, 8192 bytes for BM=32!)
    __shared__ int s_masked_m[256];
    __shared__ int s_prefix[257];
    __shared__ int s_task_id;
    __shared__ float s_amax[BM][WARPS];
    __shared__ float s_inv[BM];
    __shared__ int s_is_last;
    // Align A_lds to 16 bytes; only allocate real size if USE_LDS_A
    __shared__ alignas(16) int8_t s_a_lds[USE_LDS_A ? (2 * BM * 128) : 16];

    if (tid < static_cast<int>(experts)) {
        s_masked_m[tid] = masked_m[tid];
    }
    __syncthreads();
    if (tid == 0) {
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
        if constexpr (USE_ATOMIC) {
            if (tid == 0) {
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
        const u32x4 rsrc_a = make_rsrc_u(input + a_expert_off);

        const uint64_t b_tile_col = FUSED_SILU
            ? static_cast<uint64_t>(bidy) * BLOCK_N * HALF_NL
            : static_cast<uint64_t>(bidy) * BLOCK_N * N_LOOP;
        const uint64_t b_base = (static_cast<uint64_t>(size_n) * (size_k >> 1)) * expert_id + b_tile_col * 32;
        const u32x4 rsrc_b0 = make_rsrc_u(qweight + b_base);
        // For FUSED, up weights live at +n_half*32 bytes (same K-stride!)
        const u32x4 rsrc_b1 = FUSED_SILU ? make_rsrc_u(qweight + b_base + up_byte_off) : rsrc_b0;

        const int v_off_b = warp_id * 1024 + row_id * 16 + col_id * 256;

        // Precompute A load offsets
        // If Direct-A: each lane loads 16B for each M_TILE at (row_id, col_id*16)
        int v_off_a_dir[M_TILES];
        // If LDS-A: load (BM x 128B) into s_a_lds[buf] per 2 K-steps (K=128):
        //   Layout inside s_a_lds[buf]: [stage 0..1][row 0..BM-1][k_local 0..63]
        //   Wait: to load BM*128 bytes with THREADS (256 or 512) threads using 4B dword loads:
        //     - WARPS=8 (512 thr), BM=16: 2048B / 512 = 4B/thr -> 1 dword/thr!
        //       warp 0..3 -> stage 0 (row = warp*4 + col_id, k = row_id*4)
        //       warp 4..7 -> stage 1 (row = (warp-4)*4 + col_id, k = 64 + row_id*4)
        //     - WARPS=4 (256 thr), BM=16: 2048B / 256 = 8B/thr -> 2 dwords/thr (stage 0 & stage 1)!
        //     - WARPS=8 (512 thr), BM=32: 4096B / 512 = 8B/thr -> 2 dwords/thr (mt=0 & mt=1)!
        //     - WARPS=4 (256 thr), BM=32: 4096B / 256 = 16B/thr -> 4 dwords/thr (stage 0..1, mt 0..1)!
        int v_off_a_lds[M_TILES];
        if constexpr (!USE_LDS_A) {
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int r = block_m_base + mt * 16 + row_id;
                int r_safe = (r < valid_m) ? r : block_m_base;
                v_off_a_dir[mt] = r_safe * static_cast<int>(size_k) + col_id * 16;
            }
        } else {
            const int g_w = (WARPS == 8) ? (warp_id & 3) : warp_id;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int r = block_m_base + mt * 16 + g_w * 4 + col_id;
                int r_safe = (r < valid_m) ? r : block_m_base;
                v_off_a_lds[mt] = r_safe * static_cast<int>(size_k) + row_id * 4;
            }
        }

        auto load_a_to_lds = [&](int buf_idx, int k_byte_base) __attribute__((always_inline)) {
            int8_t* dst_base = &s_a_lds[buf_idx * (BM * 128)];
            if constexpr (WARPS == 8) {
                // warps 0..3 load stage 0 (k+0..63), warps 4..7 load stage 1 (k+64..127)
                const int st = warp_id >> 2;
                const int gw = warp_id & 3;
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    int lds_off = st * (BM * 64) + mt * (16 * 64) + gw * (4 * 64);
                    bload_x1_lds(dst_base + lds_off, rsrc_a, k_byte_base + st * 64, v_off_a_lds[mt]);
                }
            } else {
                // 4 warps load both stages (2 loads per mt)
                #pragma unroll
                for (int st = 0; st < 2; ++st) {
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        int lds_off = st * (BM * 64) + mt * (16 * 64) + warp_id * (4 * 64);
                        bload_x1_lds(dst_base + lds_off, rsrc_a, k_byte_base + st * 64, v_off_a_lds[mt]);
                    }
                }
            }
        };

        auto read_a_from_lds = [&](int buf_idx, int st, u32x4 (&a_reg)[M_TILES]) __attribute__((always_inline)) {
            const int8_t* src_base = &s_a_lds[buf_idx * (BM * 128) + st * (BM * 64)];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                a_reg[mt] = *reinterpret_cast<const u32x4*>(src_base + mt * 1024 + row_id * 64 + col_id * 16);
            }
        };

        // Helper to issue one K=64 slice of B loads (N_LOOP loads)
        constexpr int n_stride_b = BLOCK_N * 32;
        auto issue_b = [&](u32x4 (&b_reg)[N_LOOP], int b_k_off) __attribute__((always_inline)) {
            if constexpr (!FUSED_SILU) {
                #pragma unroll
                for (int nl = 0; nl < N_LOOP; ++nl) {
                    bload_x4<B_SLC>(b_reg[nl], rsrc_b0, b_k_off + nl * n_stride_b, v_off_b);
                }
            } else {
                // FUSED: nl=0..HALF_NL-1 are gate (rsrc_b0), nl=HALF_NL..N_LOOP-1 are up (rsrc_b1)
                #pragma unroll
                for (int h = 0; h < HALF_NL; ++h) {
                    bload_x4<B_SLC>(b_reg[h],           rsrc_b0, b_k_off + h * n_stride_b, v_off_b);
                    bload_x4<B_SLC>(b_reg[HALF_NL + h], rsrc_b1, b_k_off + h * n_stride_b, v_off_b);
                }
            }
        };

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

        if constexpr (!USE_LDS_A) {
            // =============================================================
            // BARRIER-FREE DIRECT-A 2-STAGE K-PIPELINED LOOP (k_steps % 2 == 0)
            // =============================================================
            u32x4 b0[N_LOOP], b1[N_LOOP];
            u32x4 a0[M_TILES], a1[M_TILES];
            int b_off = 0, a_off = 0;

            issue_b(b0, b_off); b_off += k_stride_b;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) bload_x4<false>(a0[mt], rsrc_a, a_off, v_off_a_dir[mt]);
            a_off += 64;

            issue_b(b1, b_off); b_off += k_stride_b;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) bload_x4<false>(a1[mt], rsrc_a, a_off, v_off_a_dir[mt]);
            a_off += 64;

            // Number of loads in one stage = N_LOOP + M_TILES
            constexpr int kStageLoads = N_LOOP + M_TILES;
            auto do_step = [&](u32x4 (&bb)[N_LOOP], u32x4 (&aa)[M_TILES]) __attribute__((always_inline)) {
                if constexpr (kStageLoads == 3) { WVM(3); }
                else if constexpr (kStageLoads == 4) { WVM(4); }
                else if constexpr (kStageLoads == 5) { WVM(5); }
                else if constexpr (kStageLoads == 6) { WVM(6); }
                else { WVM(0); }
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    #pragma unroll
                    for (int nl = 0; nl < N_LOOP; ++nl) {
                        unpack_mmac(aa[mt], bb[nl], C0[nl][mt], C1[nl][mt]);
                    }
                }
                issue_b(bb, b_off); b_off += k_stride_b;
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) bload_x4<false>(aa[mt], rsrc_a, a_off, v_off_a_dir[mt]);
                a_off += 64;
            };

            #pragma unroll 1
            for (int k = 0; k < k_steps - 2; k += 2) {
                do_step(b0, a0);
                do_step(b1, a1);
            }
            if constexpr (kStageLoads == 3) { WVM(3); }
            else if constexpr (kStageLoads == 4) { WVM(4); }
            else if constexpr (kStageLoads == 5) { WVM(5); }
            else if constexpr (kStageLoads == 6) { WVM(6); }
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                #pragma unroll
                for (int nl = 0; nl < N_LOOP; ++nl)
                    unpack_mmac(a0[mt], b0[nl], C0[nl][mt], C1[nl][mt]);
            WVM(0);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                #pragma unroll
                for (int nl = 0; nl < N_LOOP; ++nl)
                    unpack_mmac(a1[mt], b1[nl], C0[nl][mt], C1[nl][mt]);
        } else {
            // =============================================================
            // DOUBLE-BUFFERED LDS-A + CONTINUOUS CROSS-KLOOP B-PREFETCH!
            // ONLY ONE s_barrier PER 128 K-ELEMENTS!
            // B loads NEVER drain between 128-K iterations!
            // =============================================================
            // k_steps = K/64 (80 or 36 -> k_128 = 40 or 18, always even!)
            const int k_128 = k_steps >> 1;
            constexpr int kALoads = (WARPS == 8) ? M_TILES : (2 * M_TILES);
            // Pipeline state:
            //   - A_lds[0] holds k128=0 (2 K64 stages), A_lds[1] holds k128=1
            //   - B has 2 K64 buffers (b_st0, b_st1) -> at every K64 step, next K64 B is already in flight!
            u32x4 b_st0[N_LOOP], b_st1[N_LOOP];
            u32x4 a_reg0[M_TILES], a_reg1[M_TILES];
            int b_off = 0;
            int a_off = 0;

            // Prologue: load A[0] into LDS buf 0, and issue B[k64=0] + B[k64=1]
            load_a_to_lds(0, a_off); a_off += 128;
            issue_b(b_st0, b_off); b_off += k_stride_b;
            issue_b(b_st1, b_off); b_off += k_stride_b;

            // Wait ONLY for A[0] to land in LDS (b_st0 and b_st1 = 2*N_LOOP newer loads stay in flight!)
            if constexpr (N_LOOP == 2) { WVM(4); } else { WVM(8); }
            __syncthreads(); // Barrier: A[0] is ready in LDS buf 0!

            auto do_k128 = [&](int cur_buf, int nxt_buf, bool prefetch_next) __attribute__((always_inline)) {
                // 1. Read A[cur_buf] (both K64 stages) from LDS into registers BEFORE issuing A[nxt_buf]
                read_a_from_lds(cur_buf, 0, a_reg0);
                read_a_from_lds(cur_buf, 1, a_reg1);

                // 2. Immediately prefetch A[nxt_buf] into the OTHER LDS buffer (no barrier needed: double buffered!)
                if (prefetch_next) {
                    load_a_to_lds(nxt_buf, a_off); a_off += 128;
                }

                // 3. Wait for b_st0 (while b_st1 + optional A[nxt_buf] stay in flight!)
                if (prefetch_next) {
                    constexpr int rem0 = N_LOOP + kALoads;
                    if constexpr (rem0 == 3) { WVM(3); }
                    else if constexpr (rem0 == 4) { WVM(4); }
                    else if constexpr (rem0 == 5) { WVM(5); }
                    else if constexpr (rem0 == 6) { WVM(6); }
                    else if constexpr (rem0 == 8) { WVM(8); }
                    else { WVM(0); }
                } else {
                    if constexpr (N_LOOP == 2) { WVM(2); } else { WVM(4); }
                }
                WLGKM(0); // ensure a_reg0/a_reg1 ds_reads finished

                // Compute stage 0 with b_st0 & a_reg0
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt)
                    #pragma unroll
                    for (int nl = 0; nl < N_LOOP; ++nl)
                        unpack_mmac(a_reg0[mt], b_st0[nl], C0[nl][mt], C1[nl][mt]);

                // Prefetch next k128's b_st0 IMMEDIATELY!
                if (prefetch_next) {
                    issue_b(b_st0, b_off); b_off += k_stride_b;
                }

                // 4. Wait for b_st1 (while optional A[nxt_buf] + next b_st0 stay in flight!)
                if (prefetch_next) {
                    constexpr int rem1 = kALoads + N_LOOP;
                    if constexpr (rem1 == 3) { WVM(3); }
                    else if constexpr (rem1 == 4) { WVM(4); }
                    else if constexpr (rem1 == 5) { WVM(5); }
                    else if constexpr (rem1 == 6) { WVM(6); }
                    else if constexpr (rem1 == 8) { WVM(8); }
                    else { WVM(0); }
                } else {
                    WVM(0);
                }

                // Compute stage 1 with b_st1 & a_reg1
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt)
                    #pragma unroll
                    for (int nl = 0; nl < N_LOOP; ++nl)
                        unpack_mmac(a_reg1[mt], b_st1[nl], C0[nl][mt], C1[nl][mt]);

                if (prefetch_next) {
                    // Prefetch next k128's b_st1!
                    issue_b(b_st1, b_off); b_off += k_stride_b;
                    // Now in flight (oldest -> newest): A[nxt_buf] (kALoads), next b_st0 (N_LOOP), next b_st1 (N_LOOP).
                    // Wait for A[nxt_buf] to finish while BOTH next b_st0 & b_st1 (2*N_LOOP loads) stay in flight!
                    if constexpr (N_LOOP == 2) { WVM(4); } else { WVM(8); }
                    __syncthreads(); // SINGLE barrier per 128K!
                }
            };

            // Step by 2 k128s (compile-time alternating buf 0 and buf 1!)
            // k_128 is 40 (W13) or 18 (W2) -> even!
            #pragma unroll 1
            for (int k = 0; k < k_128 - 2; k += 2) {
                do_k128(0, 1, true);
                do_k128(1, 0, true);
            }
            do_k128(0, 1, true);
            do_k128(1, 0, false);
        }

        // =============================================================
        // EPILOGUE
        // =============================================================
        if constexpr (!FUSED_SILU) {
            const uint64_t bs_base = static_cast<uint64_t>(expert_id) * size_n
                                   + b_tile_col + warp_id * 32 + col_id * 8;
            float bs[N_LOOP][8];
            #pragma unroll
            for (int nl = 0; nl < N_LOOP; ++nl) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    bs[nl][i] = weight_scale[bs_base + nl * BLOCK_N + i];
                }
            }
            bhalf_t* g_out = output_or_ws + static_cast<uint64_t>(expert_id) * size_m * size_n
                           + b_tile_col + warp_id * 32 + col_id * 8;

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
                WVM(0);
                __syncthreads();
                if (tid == 0) {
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
        } else {
            // FUSED SiLU-Clamp + BF16 store to L2-hot ws_act + ZERO-wbinvl1 atomicMax + warp-parallel L2 quant!
            const uint64_t bs_gate_base = static_cast<uint64_t>(expert_id) * size_n
                                        + b_tile_col + warp_id * 32 + col_id * 8;
            float bs_g[HALF_NL][8], bs_u[HALF_NL][8];
            #pragma unroll
            for (int h = 0; h < HALF_NL; ++h) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    bs_g[h][i] = weight_scale[bs_gate_base + h * BLOCK_N + i];
                    bs_u[h][i] = weight_scale[bs_gate_base + n_half + h * BLOCK_N + i];
                }
            }
            const uint64_t act_expert_base = static_cast<uint64_t>(expert_id) * size_m * n_half;
            bhalf_t* act_out = output_or_ws + act_expert_base + b_tile_col + warp_id * 32 + col_id * 8;
            const int active_rows = min(BM, valid_m - block_m_base);

            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int lr = mt * 16 + row_id;
                const int row = block_m_base + lr;
                float lane_amax = 0.0f;
                if (row < valid_m) {
                    const float a_s = input_scale[static_cast<uint64_t>(expert_id) * size_m + row];
                    #pragma unroll
                    for (int h = 0; h < HALF_NL; ++h) {
                        u16x8 packed;
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const float g_lo = static_cast<float>(C0[h][mt][r]) * a_s * bs_g[h][r * 2];
                            const float u_lo = static_cast<float>(C0[HALF_NL + h][mt][r]) * a_s * bs_u[h][r * 2];
                            const uint16_t v_lo = clamped_silu_mul_bf16_u16(g_lo, u_lo, clamp_limit);
                            packed[r * 2] = v_lo;
                            lane_amax = fmaxf(lane_amax, fabsf(bf16_u16_to_f32(v_lo)));

                            const float g_hi = static_cast<float>(C1[h][mt][r]) * a_s * bs_g[h][r * 2 + 1];
                            const float u_hi = static_cast<float>(C1[HALF_NL + h][mt][r]) * a_s * bs_u[h][r * 2 + 1];
                            const uint16_t v_hi = clamped_silu_mul_bf16_u16(g_hi, u_hi, clamp_limit);
                            packed[r * 2 + 1] = v_hi;
                            lane_amax = fmaxf(lane_amax, fabsf(bf16_u16_to_f32(v_hi)));
                        }
                        *reinterpret_cast<u16x8*>(&act_out[static_cast<uint64_t>(row) * n_half + h * BLOCK_N]) = packed;
                    }
                }
                lane_amax = fmaxf(lane_amax, __shfl_xor(lane_amax, 16));
                lane_amax = fmaxf(lane_amax, __shfl_xor(lane_amax, 32));
                if (col_id == 0) {
                    s_amax[lr][warp_id] = lane_amax;
                }
            }

            // Wait for all act_out stores to reach L2 (write-through on gfx9) + s_amax LDS ready!
            WVM(0);
            __syncthreads();

            if (tid < active_rows) {
                float m = s_amax[tid][0];
                #pragma unroll
                for (int w = 1; w < WARPS; ++w) m = fmaxf(m, s_amax[tid][w]);
                const uint64_t r_idx = static_cast<uint64_t>(expert_id) * size_m + (block_m_base + tid);
                __hip_atomic_fetch_max(&row_amax_u32[r_idx], __float_as_uint(m), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
            // Wait for atomicMax to complete in L2 before incrementing tile_done (ZERO buffer_wbinvl1_vol!)
            WVM(0);
            __syncthreads();
            if (tid == 0) {
                const int slot_idx = expert_id * max_m_blocks + block_in_expert;
                const int old = __hip_atomic_fetch_add(&tile_done[slot_idx], 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                s_is_last = (old + 1 == n_blocks) ? 1 : 0;
            }
            __syncthreads();

            if (s_is_last) {
                // 1. Load & reset ALL active rows' amax in parallel -> ONE barrier!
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

                // 2. Warp-parallel L2-coherent quant: each warp owns rows (warp_id, warp_id+WARPS, ...)!
                //    n_half = 2304 -> 288 vec16 -> 4.5 per lane (unrolled burst of 4 + 1 tail = 1 WVM per row!)
                const u32x4 rsrc_act = make_rsrc_u(output_or_ws + act_expert_base);
                const int n_vec16 = n_half >> 3; // 288
                for (int lr = warp_id; lr < active_rows; lr += WARPS) {
                    const int row = block_m_base + lr;
                    const float inv = s_inv[lr];
                    const int row_byte_off = row * (n_half * 2);
                    int8_t* q_row = mid_i8 + (static_cast<uint64_t>(expert_id) * size_m + row) * n_half;

                    // Issue up to 5 glc loads in one burst (288 / 64 = 4 full + 32 tail!)
                    u32x4 raw0, raw1, raw2, raw3, raw4;
                    bload_x4_glc(raw0, rsrc_act, row_byte_off, (lane_id + 0)   * 16);
                    bload_x4_glc(raw1, rsrc_act, row_byte_off, (lane_id + 64)  * 16);
                    bload_x4_glc(raw2, rsrc_act, row_byte_off, (lane_id + 128) * 16);
                    bload_x4_glc(raw3, rsrc_act, row_byte_off, (lane_id + 192) * 16);
                    if (lane_id + 256 < n_vec16) {
                        bload_x4_glc(raw4, rsrc_act, row_byte_off, (lane_id + 256) * 16);
                    }
                    WVM(0);

                    auto quant_store = [&](const u32x4& raw, int v_idx) __attribute__((always_inline)) {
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

                    quant_store(raw0, lane_id + 0);
                    quant_store(raw1, lane_id + 64);
                    quant_store(raw2, lane_id + 128);
                    quant_store(raw3, lane_id + 192);
                    if (lane_id + 256 < n_vec16) {
                        quant_store(raw4, lane_id + 256);
                    }
                }
            }
        }
    }

    if constexpr (USE_ATOMIC) {
        __syncthreads();
        if (tid == 0) {
            int done = __hip_atomic_fetch_add(&atomic_state[1], 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            if (done + 1 == static_cast<int>(gridDim.x)) {
                __hip_atomic_store(&atomic_state[0], 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&atomic_state[1], 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
}

void run_v2(
    torch::Tensor input, torch::Tensor b_qweight,
    torch::Tensor out_or_ws, torch::Tensor mid_i8, torch::Tensor mid_scale,
    torch::Tensor a_scale, torch::Tensor b_scale, torch::Tensor masked_m,
    torch::Tensor row_amax, torch::Tensor tile_done, torch::Tensor atomic_state,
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
    auto* ow_ptr = reinterpret_cast<bhalf_t*>(out_or_ws.data_ptr());
    auto* qi_ptr = mid_i8.data_ptr<int8_t>();
    auto* qs_ptr = mid_scale.data_ptr<float>();
    auto* as_ptr = a_scale.data_ptr<float>();
    auto* bs_ptr = b_scale.data_ptr<float>();
    auto* mm_ptr = masked_m.data_ptr<int32_t>();
    auto* ra_ptr = reinterpret_cast<uint32_t*>(row_amax.data_ptr<int32_t>());
    auto* td_ptr = tile_done.data_ptr<int32_t>();
    auto* st_ptr = atomic_state.data_ptr<int32_t>();

#define LAUNCH(BM, WARPS, NL, LDSA, FUSED, ATOM, SLC) \
    w4a8_v2_kernel<BM, WARPS, NL, LDSA, FUSED, ATOM, SLC><<<dim3(grid_blocks,1,1), dim3(WARPS*64,1,1), 0, stream>>>( \
        a_ptr, b_ptr, ow_ptr, qi_ptr, qs_ptr, as_ptr, bs_ptr, mm_ptr, \
        size_m, size_n, size_k, experts, clamp_limit, ra_ptr, td_ptr, st_ptr, false, nullptr)

    switch (cfg_id) {
        // Pure GEMM (W13 / W2)
        case 0:  LAUNCH(16, 4, 2, false, false, true,  true);  break; // 4W NL2 Direct-A atomic SLC
        case 1:  LAUNCH(16, 4, 4, false, false, true,  true);  break; // 4W NL4 Direct-A atomic SLC
        case 2:  LAUNCH(16, 4, 2, true,  false, true,  true);  break; // 4W NL2 LDS-A    atomic SLC
        case 3:  LAUNCH(16, 4, 4, true,  false, true,  true);  break; // 4W NL4 LDS-A    atomic SLC
        case 4:  LAUNCH(16, 8, 2, true,  false, true,  true);  break; // 8W NL2 LDS-A    atomic SLC (512 cols!)
        case 5:  LAUNCH(16, 8, 2, true,  false, false, true);  break; // 8W NL2 LDS-A    static SLC (512 cols!)
        case 6:  LAUNCH(32, 8, 2, true,  false, true,  true);  break; // BM32 8W NL2 LDS-A atomic SLC
        case 7:  LAUNCH(32, 4, 2, true,  false, true,  true);  break; // BM32 4W NL2 LDS-A atomic SLC
        // Fused W13 + SiLU-Clamp + Quant (ZERO wbinvl1, warp-parallel L2 quant!)
        case 10: LAUNCH(16, 4, 2, false, true,  true,  true);  break; // FUSED 4W NL2 Direct-A atomic SLC (18 tiles)
        case 11: LAUNCH(16, 4, 4, false, true,  true,  true);  break; // FUSED 4W NL4 Direct-A atomic SLC (9 tiles)
        case 12: LAUNCH(16, 4, 2, true,  true,  true,  true);  break; // FUSED 4W NL2 LDS-A    atomic SLC (18 tiles)
        case 13: LAUNCH(16, 4, 4, true,  true,  true,  true);  break; // FUSED 4W NL4 LDS-A    atomic SLC (9 tiles)
        case 14: LAUNCH(16, 8, 2, true,  true,  true,  true);  break; // FUSED 8W NL2 LDS-A    atomic SLC (9 tiles!)
        case 15: LAUNCH(16, 8, 2, true,  true,  false, true);  break; // FUSED 8W NL2 LDS-A    static SLC (9 tiles!)
        case 16: LAUNCH(32, 8, 2, true,  true,  true,  true);  break; // FUSED BM32 8W NL2 LDS-A atomic SLC
        case 17: LAUNCH(32, 4, 2, true,  true,  true,  true);  break; // FUSED BM32 4W NL2 LDS-A atomic SLC
        case 18: LAUNCH(16, 8, 2, true,  true,  true,  false); break; // FUSED 8W NL2 LDS-A    atomic nSL
        case 19: LAUNCH(16, 8, 2, true,  false, true,  false); break; // Pure  8W NL2 LDS-A    atomic nSL
        default: TORCH_CHECK(false, "unknown cfg_id");
    }
#undef LAUNCH
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run_v2", &run_v2);
}
