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

// Fast 1-wave prefix sum for up to 64 experts (falls back to serial if E > 64)
template <int BM>
__device__ __forceinline__ void compute_prefix_lds(
    const int32_t* __restrict__ masked_m,
    int* s_masked_m, int* s_prefix, int experts, int n_blocks, int tid)
{
    if (tid < experts) {
        s_masked_m[tid] = masked_m[tid];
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
            int excl = incl - val;
            if (tid < experts) s_prefix[tid] = excl;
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
// V3 HIGH-BW KERNEL:
// - Double-buffered LDS-A + DEEP B-PIPELINE (4 B loads continuously in flight!)
//   Key insight: in proto_v2, LDS-A only kept 2 B loads in flight!
//   Here we keep 3 K64 stages of B for N_LOOP=2 (4 B loads in flight during every compute!)
//   or 4 K64 stages of B for N_LOOP=1 (4 B loads in flight during every compute!)
// - Single rsrc_b for both Gate and Up (saves 4 SGPRs!)
// - Warp-parallel prefix sum (24 cycles vs 800 cycles!)
// - Static persistent scheduling (ZERO atomic queue contention!)
// - Single WVM(0) fused act_out + atomicMax in FUSED epilogue (ZERO wbinvl1!)
// =========================================================================
template <int BM, int WARPS, int N_LOOP, bool FUSED_SILU, bool B_SLC, int MIN_WG>
__global__ void __launch_bounds__(WARPS * 64, MIN_WG)
w4a8_v3_deep_lds_kernel(
    const int8_t* __restrict__ input,
    const int8_t* __restrict__ qweight,
    bhalf_t* __restrict__ output_or_ws,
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
    bool enable_overlap,
    int32_t* __restrict__ signal)
{
    static_assert(N_LOOP == 1 || N_LOOP == 2, "V3 deep LDS supports N_LOOP 1 or 2");
    static_assert(!FUSED_SILU || N_LOOP == 2, "FUSED V3 uses N_LOOP=2 (1 gate + 1 up)");
    constexpr int BLOCK_N = WARPS * 32;
    constexpr int M_TILES = BM / 16;

    const int tid     = threadIdx.x;
    const int warp_id = __builtin_hcu_readfirstlane(tid >> 6);
    const int lane_id = tid & 63;
    const int row_id  = lane_id & 15;
    const int col_id  = lane_id >> 4;

    const int n_half   = static_cast<int>(size_n) >> 1;
    const int n_blocks = FUSED_SILU ? (n_half / BLOCK_N) : (static_cast<int>(size_n) / (BLOCK_N * N_LOOP));
    const int k_steps  = static_cast<int>(size_k) >> 6; // 80 (W13) or 36 (W2), divisible by 4!
    const int k_stride_b = 32 * static_cast<int>(size_n);
    const int n_stride_b = FUSED_SILU ? (n_half * 32) : (BLOCK_N * 32);
    const int max_m_blocks = (static_cast<int>(size_m) + BM - 1) / BM;
    const int m_bands_per_expert = (static_cast<int>(size_m) + 63) >> 6;
    constexpr int kTilesPerBand = 64 / BM;

    // LDS: double-buffered A for K=128 (2 * BM * 128 bytes: 4KB for BM=16, 8KB for BM=32)
    __shared__ int s_masked_m[256];
    __shared__ int s_prefix[257];
    __shared__ float s_amax[BM][WARPS];
    __shared__ float s_inv[BM];
    __shared__ int s_is_last;
    __shared__ alignas(16) int8_t s_a_lds[2 * BM * 128];

    compute_prefix_lds<BM>(masked_m, s_masked_m, s_prefix, static_cast<int>(experts), n_blocks, tid);
    const int total_tasks = __builtin_hcu_readfirstlane(s_prefix[experts]);

    int scan_e = 0;
    const int v_off_b = warp_id * 1024 + row_id * 16 + col_id * 256;

    for (int task = blockIdx.x; task < total_tasks; task += gridDim.x) {
        while (scan_e + 1 < static_cast<int>(experts) && s_prefix[scan_e + 1] <= task) {
            scan_e++;
        }
        const int expert_id = __builtin_hcu_readfirstlane(scan_e);
        const int valid_m = __builtin_hcu_readfirstlane(s_masked_m[expert_id]);
        const int local_tile = task - s_prefix[expert_id];
        const int block_in_expert = __builtin_hcu_readfirstlane(local_tile / n_blocks);
        const int bidy = __builtin_hcu_readfirstlane(local_tile - block_in_expert * n_blocks);
        const int block_m_base = block_in_expert * BM;

        const u32x4 rsrc_a = make_rsrc_u(input + static_cast<uint64_t>(expert_id) * size_m * size_k);
        const uint64_t b_tile_col = FUSED_SILU
            ? static_cast<uint64_t>(bidy) * BLOCK_N
            : static_cast<uint64_t>(bidy) * BLOCK_N * N_LOOP;
        const uint64_t b_base = (static_cast<uint64_t>(size_n) * (size_k >> 1)) * expert_id + b_tile_col * 32;
        const u32x4 rsrc_b = make_rsrc_u(qweight + b_base);

        // Precompute LDS-A load offsets
        int v_off_a_lds[M_TILES];
        const int g_w = (WARPS == 8) ? (warp_id & 3) : warp_id;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int r = block_m_base + mt * 16 + g_w * 4 + col_id;
            int r_safe = (r < valid_m) ? r : block_m_base;
            v_off_a_lds[mt] = r_safe * static_cast<int>(size_k) + row_id * 4;
        }

        auto load_a_lds = [&](int buf_idx, int k_byte_base) __attribute__((always_inline)) {
            int8_t* dst = &s_a_lds[buf_idx * (BM * 128)];
            if constexpr (WARPS == 8) {
                const int st = warp_id >> 2;
                const int gw = warp_id & 3;
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    bload_x1_lds(dst + st * (BM * 64) + mt * 1024 + gw * 256, rsrc_a, k_byte_base + st * 64, v_off_a_lds[mt]);
                }
            } else {
                #pragma unroll
                for (int st = 0; st < 2; ++st) {
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        bload_x1_lds(dst + st * (BM * 64) + mt * 1024 + warp_id * 256, rsrc_a, k_byte_base + st * 64, v_off_a_lds[mt]);
                    }
                }
            }
        };

        auto read_a_lds = [&](int buf_idx, int st, u32x4 (&a_reg)[M_TILES]) __attribute__((always_inline)) {
            const int8_t* src = &s_a_lds[buf_idx * (BM * 128) + st * (BM * 64)];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                a_reg[mt] = *reinterpret_cast<const u32x4*>(src + mt * 1024 + row_id * 64 + col_id * 16);
            }
        };

        i32x4 C0[N_LOOP][M_TILES];
        i32x4 C1[N_LOOP][M_TILES];
        #pragma unroll
        for (int nl = 0; nl < N_LOOP; ++nl)
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                C0[nl][mt] = {0, 0, 0, 0};
                C1[nl][mt] = {0, 0, 0, 0};
            }

        constexpr int kALoads = (WARPS == 8) ? M_TILES : (2 * M_TILES);
        const int k_128 = k_steps >> 1; // 40 (W13) or 18 (W2)

        if constexpr (N_LOOP == 1) {
            // =================================================================
            // N_LOOP=1 DEEP 4-STAGE B RING (4 B LOADS CONTINUOUSLY IN FLIGHT!)
            // =================================================================
            // At every k128 step:
            //   - A[cur] is ready in LDS buf cur
            //   - b0, b1 (for cur k128) AND b2, b3 (for next k128) are ALREADY in flight!
            u32x4 b0, b1, b2, b3;
            u32x4 a_reg0[M_TILES], a_reg1[M_TILES];
            int a_off = 0, b_off = 0;

            // Prologue: A[0], B[0], B[1], B[2], B[3]
            load_a_lds(0, a_off); a_off += 128;
            bload_x4<B_SLC>(b0, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
            bload_x4<B_SLC>(b1, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
            bload_x4<B_SLC>(b2, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
            bload_x4<B_SLC>(b3, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
            // Wait for A[0] while 4 B loads stay in flight!
            WVM(4);
            __syncthreads();

            auto k128_nl1 = [&](int cur_buf, int nxt_buf, u32x4& cur0, u32x4& cur1, bool pref_a, bool pref_b) __attribute__((always_inline)) {
                read_a_lds(cur_buf, 0, a_reg0);
                read_a_lds(cur_buf, 1, a_reg1);
                if (pref_a) { load_a_lds(nxt_buf, a_off); a_off += 128; }

                // In flight right now:
                //   if pref_a & pref_b: cur0, cur1, nxt0, nxt1, A_nxt (kALoads) -> cur0 is oldest; 3+kALoads newer!
                //   if pref_a & !pref_b (k_128-2): cur0, cur1, nxt0, nxt1, A_nxt -> 3+kALoads newer!
                //   if !pref_a & !pref_b (k_128-1): cur0, cur1 -> 1 newer!
                if (pref_a) {
                    if constexpr (kALoads == 1) WVM(4);
                    else if constexpr (kALoads == 2) WVM(5);
                    else WVM(7);
                } else {
                    WVM(1);
                }
                WLGKM(0);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) unpack_mmac(a_reg0[mt], cur0, C0[0][mt], C1[0][mt]);
                if (pref_b) { bload_x4<B_SLC>(cur0, rsrc_b, b_off, v_off_b); b_off += k_stride_b; }

                // Now in flight:
                //   if pref_b: cur1, nxt0, nxt1, A_nxt, new_cur0 -> 3+kALoads newer!
                //   if pref_a & !pref_b: cur1, nxt0, nxt1, A_nxt -> 2+kALoads newer!
                //   if !pref_a: cur1 -> 0 newer!
                if (pref_b) {
                    if constexpr (kALoads == 1) WVM(4);
                    else if constexpr (kALoads == 2) WVM(5);
                    else WVM(7);
                } else if (pref_a) {
                    if constexpr (kALoads == 1) WVM(3);
                    else if constexpr (kALoads == 2) WVM(4);
                    else WVM(6);
                } else {
                    WVM(0);
                }
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) unpack_mmac(a_reg1[mt], cur1, C0[0][mt], C1[0][mt]);
                if (pref_b) { bload_x4<B_SLC>(cur1, rsrc_b, b_off, v_off_b); b_off += k_stride_b; }

                if (pref_a) {
                    // Wait for A_nxt while newer B loads stay in flight!
                    //   if pref_b: nxt0, nxt1, A_nxt, new_cur0, new_cur1 -> 2 newer B after A_nxt!
                    //   if !pref_b: nxt0, nxt1, A_nxt -> 0 newer after A_nxt!
                    if (pref_b) { WVM(2); } else { WVM(0); }
                    __syncthreads();
                }
            };

            // k_128 is 18 (W2) or 40 (W13) -> even, >= 4
            #pragma unroll 1
            for (int k = 0; k < k_128 - 2; k += 2) {
                k128_nl1(0, 1, b0, b1, true, true);
                k128_nl1(1, 0, b2, b3, true, true);
            }
            // Wait: at k = k_128-2, b0,b1 hold k128=(k_128-2), b2,b3 hold k128=(k_128-1) -> pref_b=false!
            k128_nl1(0, 1, b0, b1, true, false);
            k128_nl1(1, 0, b2, b3, false, false);
        } else {
            // =================================================================
            // N_LOOP=2 DEEP 3-STAGE B RING (4 B LOADS CONTINUOUSLY IN FLIGHT!)
            // =================================================================
            // 3 K64 slots of B (each slot has 2 loads: nl=0 and nl=1 -> 6 VGPR quads = 24 VGPRs):
            //   While computing slot c, BOTH slots c+1 and c+2 (4 B loads!) are in flight!
            //   At EVERY WVM wait, 4 B loads stay in flight — NEVER dropping to 2 like proto_v2!
            u32x4 b00, b01, b10, b11, b20, b21;
            u32x4 a_reg0[M_TILES], a_reg1[M_TILES];
            int a_off = 0, b_off = 0;

            auto load_b = [&](u32x4& x0, u32x4& x1) __attribute__((always_inline)) {
                bload_x4<B_SLC>(x0, rsrc_b, b_off, v_off_b);
                bload_x4<B_SLC>(x1, rsrc_b, b_off + n_stride_b, v_off_b);
                b_off += k_stride_b;
            };

            // Prologue: A[0], B[0], B[1], B[2] (6 B loads + A[0])
            load_a_lds(0, a_off); a_off += 128;
            load_b(b00, b01);
            load_b(b10, b11);
            load_b(b20, b21);
            WVM(6); // A[0] done; ALL 6 B loads remain in flight!
            __syncthreads();

            // Helper for one K=128 iteration using B slots (c0, c1) while slot (c2) is already in flight!
            // After computing c0, reloads c0 -> in flight: c1, c2, A_nxt, new_c0 (6 B + A_nxt)
            // After computing c1, reloads c1 -> in flight: c2, A_nxt, new_c0, new_c1 (6 B + A_nxt)
            // Then waits for A_nxt (WVM(4) -> new_c0 & new_c1 stay in flight!) + __syncthreads()!
            // Note: because 3 slots rotate by 2 per k128, 3 iterations = 6 K64 steps = 384 K!
            // Simpler: use 4 K64 slots (b0, b1, b2, b3) with 2-iter unroll (matches k_128 even = 40 or 18)!
            // Let's check VGPR cost of 4 slots: 4 * 2 * 4 = 32 VGPRs -> let's use 3 slots with runtime-free
            // 3-step unroll? Wait: 40 % 3 != 0! Whereas 40 % 2 == 0 and 18 % 2 == 0!
            // WAIT: with 3 slots AND 2-step body, we just rotate the 3 slots cleanly in 6-step? No,
            // 4 slots = ONLY 8 more VGPRs than 3 slots, and gives 6 B loads in flight + exact k_128%2==0!
            // Let's do 3-stage with b20,b21 rotating via 2-step + swap? No, 4-stage is 0 moves!
            // Actually, wait: we ALREADY declared b00..b21; let's add b30, b31 for clean 4-stage (zero moves)!
            u32x4 b30, b31;
            load_b(b30, b31);
            // Wait: we already did WVM(6) + __syncthreads() above before load_b(b30,b31), so A[0] IS ready!
            // Now in flight (oldest -> newest): b0(2), b1(2), b2(2), b3(2) = 8 B loads in flight!

            auto k128_nl2 = [&](int cur_buf, int nxt_buf,
                                u32x4& c00, u32x4& c01, u32x4& c10, u32x4& c11,
                                bool pref_a, bool pref_b) __attribute__((always_inline)) {
                read_a_lds(cur_buf, 0, a_reg0);
                read_a_lds(cur_buf, 1, a_reg1);
                if (pref_a) { load_a_lds(nxt_buf, a_off); a_off += 128; }

                // In flight before wait:
                //   if pref_a: c0(2), c1(2), nxt0(2), nxt1(2), A_nxt(kALoads) -> 6 + kALoads newer than c0!
                //   if !pref_a: c0(2), c1(2) -> 2 newer than c0!
                if (pref_a) {
                    if constexpr (kALoads == 1) WVM(7);
                    else if constexpr (kALoads == 2) WVM(8);
                    else WVM(10);
                } else {
                    WVM(2);
                }
                WLGKM(0);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    unpack_mmac(a_reg0[mt], c00, C0[0][mt], C1[0][mt]);
                    unpack_mmac(a_reg0[mt], c01, C0[1][mt], C1[1][mt]);
                }
                if (pref_b) { load_b(c00, c01); }

                if (pref_b) {
                    if constexpr (kALoads == 1) WVM(7);
                    else if constexpr (kALoads == 2) WVM(8);
                    else WVM(10);
                } else if (pref_a) {
                    if constexpr (kALoads == 1) WVM(5);
                    else if constexpr (kALoads == 2) WVM(6);
                    else WVM(8);
                } else {
                    WVM(0);
                }
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    unpack_mmac(a_reg1[mt], c10, C0[0][mt], C1[0][mt]);
                    unpack_mmac(a_reg1[mt], c11, C0[1][mt], C1[1][mt]);
                }
                if (pref_b) { load_b(c10, c11); }

                if (pref_a) {
                    // Wait for A_nxt while newer B loads (new c0, new c1 = 4 loads if pref_b) stay in flight!
                    if (pref_b) { WVM(4); } else { WVM(0); }
                    __syncthreads();
                }
            };

            #pragma unroll 1
            for (int k = 0; k < k_128 - 2; k += 2) {
                k128_nl2(0, 1, b00, b01, b10, b11, true, true);
                k128_nl2(1, 0, b20, b21, b30, b31, true, true);
            }
            k128_nl2(0, 1, b00, b01, b10, b11, true, false);
            k128_nl2(1, 0, b20, b21, b30, b31, false, false);
        }

        // =============================================================
        // EPILOGUE
        // =============================================================
        if constexpr (!FUSED_SILU) {
            const uint64_t bs_base = static_cast<uint64_t>(expert_id) * size_n
                                   + b_tile_col + warp_id * 32 + col_id * 8;
            float bs[N_LOOP][8];
            #pragma unroll
            for (int nl = 0; nl < N_LOOP; ++nl)
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    bs[nl][i] = weight_scale[bs_base + nl * BLOCK_N + i];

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
            const uint64_t bs_gate_base = static_cast<uint64_t>(expert_id) * size_n
                                        + b_tile_col + warp_id * 32 + col_id * 8;
            float bs_g[8], bs_u[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                bs_g[i] = weight_scale[bs_gate_base + i];
                bs_u[i] = weight_scale[bs_gate_base + n_half + i];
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
                    u16x8 packed;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const float g_lo = static_cast<float>(C0[0][mt][r]) * a_s * bs_g[r * 2];
                        const float u_lo = static_cast<float>(C0[1][mt][r]) * a_s * bs_u[r * 2];
                        const uint16_t v_lo = clamped_silu_mul_bf16_u16(g_lo, u_lo, clamp_limit);
                        packed[r * 2] = v_lo;
                        lane_amax = fmaxf(lane_amax, fabsf(bf16_u16_to_f32(v_lo)));

                        const float g_hi = static_cast<float>(C1[0][mt][r]) * a_s * bs_g[r * 2 + 1];
                        const float u_hi = static_cast<float>(C1[1][mt][r]) * a_s * bs_u[r * 2 + 1];
                        const uint16_t v_hi = clamped_silu_mul_bf16_u16(g_hi, u_hi, clamp_limit);
                        packed[r * 2 + 1] = v_hi;
                        lane_amax = fmaxf(lane_amax, fabsf(bf16_u16_to_f32(v_hi)));
                    }
                    *reinterpret_cast<u16x8*>(&act_out[static_cast<uint64_t>(row) * n_half]) = packed;
                }
                lane_amax = fmaxf(lane_amax, __shfl_xor(lane_amax, 16));
                lane_amax = fmaxf(lane_amax, __shfl_xor(lane_amax, 32));
                if (col_id == 0) s_amax[lr][warp_id] = lane_amax;
            }

            // Wait ONLY for s_amax LDS writes (act_out stores keep draining in parallel!)
            __syncthreads();
            if (tid < active_rows) {
                float m = s_amax[tid][0];
                #pragma unroll
                for (int w = 1; w < WARPS; ++w) m = fmaxf(m, s_amax[tid][w]);
                const uint64_t r_idx = static_cast<uint64_t>(expert_id) * size_m + (block_m_base + tid);
                __hip_atomic_fetch_max(&row_amax_u32[r_idx], __float_as_uint(m), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
            // Single WVM(0) drains BOTH act_out stores AND atomicMax to L2!
            WVM(0);
            __syncthreads();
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

                const u32x4 rsrc_act = make_rsrc_u(output_or_ws + act_expert_base);
                const int n_vec16 = n_half >> 3;
                for (int lr = warp_id; lr < active_rows; lr += WARPS) {
                    const int row = block_m_base + lr;
                    const float inv = s_inv[lr];
                    const int row_byte_off = row * (n_half * 2);
                    int8_t* q_row = mid_i8 + (static_cast<uint64_t>(expert_id) * size_m + row) * n_half;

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
                    if (lane_id + 256 < n_vec16) quant_store(raw4, lane_id + 256);
                }
            }
        }
    }
}

void run_v3(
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
    auto* ow_ptr = reinterpret_cast<bhalf_t*>(out_or_ws.data_ptr());
    auto* qi_ptr = mid_i8.data_ptr<int8_t>();
    auto* qs_ptr = mid_scale.data_ptr<float>();
    auto* as_ptr = a_scale.data_ptr<float>();
    auto* bs_ptr = b_scale.data_ptr<float>();
    auto* mm_ptr = masked_m.data_ptr<int32_t>();
    auto* ra_ptr = reinterpret_cast<uint32_t*>(row_amax.data_ptr<int32_t>());
    auto* td_ptr = tile_done.data_ptr<int32_t>();

#define L3(BM, WARPS, NL, FUSED, SLC, MWG) \
    w4a8_v3_deep_lds_kernel<BM, WARPS, NL, FUSED, SLC, MWG><<<dim3(grid_blocks,1,1), dim3(WARPS*64,1,1), 0, stream>>>( \
        a_ptr, b_ptr, ow_ptr, qi_ptr, qs_ptr, as_ptr, bs_ptr, mm_ptr, \
        size_m, size_n, size_k, experts, clamp_limit, ra_ptr, td_ptr, false, nullptr)

    switch (cfg_id) {
        // Pure (W13 / W2)
        case 0:  L3(16, 4, 1, false, true,  4); break; // 4W NL1 (128c) deep-4B SLC
        case 1:  L3(16, 8, 1, false, true,  2); break; // 8W NL1 (256c) deep-4B SLC
        case 2:  L3(16, 8, 1, false, false, 2); break; // 8W NL1 (256c) deep-4B nSL
        case 3:  L3(16, 4, 2, false, true,  4); break; // 4W NL2 (256c) deep-8B SLC
        case 4:  L3(16, 8, 2, false, true,  2); break; // 8W NL2 (512c) deep-8B SLC
        case 5:  L3(32, 8, 1, false, true,  2); break; // BM32 8W NL1 (256c) deep-4B SLC
        case 6:  L3(32, 4, 2, false, true,  2); break; // BM32 4W NL2 (256c) deep-8B SLC
        case 7:  L3(32, 8, 2, false, true,  2); break; // BM32 8W NL2 (512c) deep-8B SLC
        // Fused W13
        case 10: L3(16, 4, 2, true,  true,  4); break; // FUSED 4W NL2 (128+128c) deep-8B SLC
        case 11: L3(16, 4, 2, true,  false, 4); break; // FUSED 4W NL2 (128+128c) deep-8B nSL
        case 12: L3(16, 8, 2, true,  true,  2); break; // FUSED 8W NL2 (256+256c) deep-8B SLC
        case 13: L3(16, 8, 2, true,  false, 2); break; // FUSED 8W NL2 (256+256c) deep-8B nSL
        case 14: L3(32, 4, 2, true,  true,  2); break; // FUSED BM32 4W NL2 deep-8B SLC
        case 15: L3(32, 8, 2, true,  true,  2); break; // FUSED BM32 8W NL2 deep-8B SLC
        default: TORCH_CHECK(false, "unknown cfg_id");
    }
#undef L3
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run_v3", &run_v3);
}
