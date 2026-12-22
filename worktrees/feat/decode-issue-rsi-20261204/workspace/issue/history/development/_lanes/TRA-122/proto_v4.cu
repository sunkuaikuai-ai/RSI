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
// V4 LOW-VGPR (<=64 VGPRs!) HIGH-OCCUPANCY KERNEL:
// - Single a_reg (reused for stage 0 and stage 1 from double-buffered LDS!) -> -4 VGPRs
// - 2-stage B ring (4 B loads continuously in flight — exact buf_u4 sweet spot!) -> -16 VGPRs vs V3
// - K256 option (1 barrier per 256 K-elements!) vs K128 option (1 barrier per 128 K)
// - Rebirth asm barrier right after K-loop -> kills ALL LLVM LICM SGPR/VGPR bloat!
// - 2-reg vectorized L2 quant (raw0, raw1) -> -12 VGPRs vs V3
// - Vectorized float4 weight_scale loads!
// - NO_EPILOGUE ablation mode to measure exact K-loop vs epilogue split!
// =========================================================================
template <int BM, int WARPS, int N_LOOP, bool FUSED_SILU, bool B_SLC, bool K256, int MIN_WG, bool NO_EPILOGUE = false>
__global__ void __launch_bounds__(WARPS * 64, MIN_WG)
w4a8_v4_kernel(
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
    static_assert(N_LOOP == 1 || N_LOOP == 2, "V4 supports N_LOOP 1 or 2");
    static_assert(!FUSED_SILU || N_LOOP == 2, "FUSED V4 uses N_LOOP=2");
    static_assert(!K256 || (WARPS == 8 && BM == 16), "K256 currently for 8W BM16");
    constexpr int BLOCK_N = WARPS * 32;
    constexpr int M_TILES = BM / 16;

    const int tid     = threadIdx.x;
    int warp_id       = __builtin_hcu_readfirstlane(tid >> 6);
    int lane_id       = tid & 63;
    int row_id        = lane_id & 15;
    int col_id        = lane_id >> 4;

    const int n_half   = static_cast<int>(size_n) >> 1;
    const int n_blocks = FUSED_SILU ? (n_half / BLOCK_N) : (static_cast<int>(size_n) / (BLOCK_N * N_LOOP));
    const int k_steps  = static_cast<int>(size_k) >> 6; // 80 (W13) or 36 (W2)
    const int k_stride_b = 32 * static_cast<int>(size_n);
    const int n_stride_b = FUSED_SILU ? (n_half * 32) : (BLOCK_N * 32);

    constexpr int kALdsChunk = K256 ? (BM * 256) : (BM * 128);
    __shared__ int s_masked_m[256];
    __shared__ int s_prefix[257];
    __shared__ float s_amax[BM][WARPS];
    __shared__ float s_inv[BM];
    __shared__ int s_is_last;
    __shared__ alignas(16) int8_t s_a_lds[2 * kALdsChunk];

    compute_prefix_lds<BM>(masked_m, s_masked_m, s_prefix, static_cast<int>(experts), n_blocks, tid);
    const int total_tasks = __builtin_hcu_readfirstlane(s_prefix[experts]);

    int scan_e = 0;
    const int v_off_b = warp_id * 1024 + row_id * 16 + col_id * 256;

    for (int task = blockIdx.x; task < total_tasks; task += gridDim.x) {
        while (scan_e + 1 < static_cast<int>(experts) && s_prefix[scan_e + 1] <= task) {
            scan_e++;
        }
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
            int8_t* dst = &s_a_lds[buf_idx * kALdsChunk];
            if constexpr (K256) {
                // 8 warps, BM=16, K=256 (4096 bytes = 4 stages of 1024B):
                // warps 0..3 load st 0 & st 2; warps 4..7 load st 1 & st 3 (2 loads/warp)
                const int st = warp_id >> 2;
                const int gw = warp_id & 3;
                bload_x1_lds(dst + (st + 0) * 1024 + gw * 256, rsrc_a, k_byte_base + (st + 0) * 64, v_off_a_lds[0]);
                bload_x1_lds(dst + (st + 2) * 1024 + gw * 256, rsrc_a, k_byte_base + (st + 2) * 64, v_off_a_lds[0]);
            } else if constexpr (WARPS == 8) {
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
            const int8_t* src = &s_a_lds[buf_idx * kALdsChunk + st * (BM * 64)];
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

        u32x4 a_reg[M_TILES]; // SINGLE a_reg reused across stages -> saves 4..8 VGPRs!

        if constexpr (N_LOOP == 2 && !K256) {
            // 2-stage B ring (4 B loads in flight! Exact buf_u4 sweet spot!) + 1 a_reg!
            constexpr int kALoads = (WARPS == 8) ? M_TILES : (2 * M_TILES);
            const int k_128 = k_steps >> 1;
            u32x4 b00, b01, b10, b11;
            int a_off = 0, b_off = 0;

            auto load_b = [&](u32x4& x0, u32x4& x1) __attribute__((always_inline)) {
                bload_x4<B_SLC>(x0, rsrc_b, b_off, v_off_b);
                bload_x4<B_SLC>(x1, rsrc_b, b_off + n_stride_b, v_off_b);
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

                // In flight: b0(2), b1(2), [A_nxt(kALoads)] -> b0 ready when 2+kALoads remain!
                if (pref_next) {
                    if constexpr (kALoads == 1) WVM(3);
                    else if constexpr (kALoads == 2) WVM(4);
                    else WVM(6);
                } else {
                    WVM(2);
                }
                WLGKM(0);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    unpack_mmac(a_reg[mt], b00, C0[0][mt], C1[0][mt]);
                    unpack_mmac(a_reg[mt], b01, C0[1][mt], C1[1][mt]);
                }
                // Issue stage 1 ds_read + refill b0 (keeps 4 B loads in flight!)
                read_a_lds(cur_buf, 1, a_reg);
                if (pref_next) { load_b(b00, b01); }

                if (pref_next) {
                    if constexpr (kALoads == 1) WVM(3);
                    else if constexpr (kALoads == 2) WVM(4);
                    else WVM(6);
                } else {
                    WVM(0);
                }
                WLGKM(0);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    unpack_mmac(a_reg[mt], b10, C0[0][mt], C1[0][mt]);
                    unpack_mmac(a_reg[mt], b11, C0[1][mt], C1[1][mt]);
                }
                if (pref_next) {
                    load_b(b10, b11);
                    // Wait for A_nxt while next b0(2) + next b1(2) = 4 B loads stay in flight!
                    WVM(4);
                    __syncthreads();
                }
            };

            #pragma unroll 1
            for (int k = 0; k < k_128 - 2; k += 2) {
                do_k128(0, 1, true);
                do_k128(1, 0, true);
            }
            do_k128(0, 1, true);
            do_k128(1, 0, false);
        } else if constexpr (N_LOOP == 2 && K256) {
            // K256: ONLY 1 __syncthreads() per 256 K-elements (20 barriers for W13, 9 for W2!)
            // 2-stage B ring (4 B loads continuously in flight!) + 1 a_reg!
            const int k_256 = k_steps >> 2; // 20 (W13) or 9 (W2)
            u32x4 b00, b01, b10, b11;
            int a_off = 0, b_off = 0;

            auto load_b = [&](u32x4& x0, u32x4& x1) __attribute__((always_inline)) {
                bload_x4<B_SLC>(x0, rsrc_b, b_off, v_off_b);
                bload_x4<B_SLC>(x1, rsrc_b, b_off + n_stride_b, v_off_b);
                b_off += k_stride_b;
            };

            load_a_lds(0, a_off); a_off += 256;
            load_b(b00, b01);
            load_b(b10, b11);
            WVM(4);
            __syncthreads();

            auto do_k256 = [&](int cur_buf, int nxt_buf, bool pref_next) __attribute__((always_inline)) {
                // Stage 0
                read_a_lds(cur_buf, 0, a_reg);
                if (pref_next) { load_a_lds(nxt_buf, a_off); a_off += 256; } // 2 A loads
                if (pref_next) WVM(4); else WVM(2); // wait b0; b1(2) [+ A_nxt(2)] in flight
                WLGKM(0);
                unpack_mmac(a_reg[0], b00, C0[0][0], C1[0][0]);
                unpack_mmac(a_reg[0], b01, C0[1][0], C1[1][0]);
                read_a_lds(cur_buf, 1, a_reg);
                load_b(b00, b01); // loads st2!

                // Stage 1
                if (pref_next) WVM(4); else WVM(2); // wait b1; [A_nxt(2)] + st2(2) in flight
                WLGKM(0);
                unpack_mmac(a_reg[0], b10, C0[0][0], C1[0][0]);
                unpack_mmac(a_reg[0], b11, C0[1][0], C1[1][0]);
                read_a_lds(cur_buf, 2, a_reg);
                load_b(b10, b11); // loads st3!

                // Stage 2 (A_nxt is OLDER than st2 & st3, so wait b0=st2 ALSO guarantees A_nxt landed!)
                WVM(2); // wait st2; st3(2) in flight
                WLGKM(0);
                unpack_mmac(a_reg[0], b00, C0[0][0], C1[0][0]);
                unpack_mmac(a_reg[0], b01, C0[1][0], C1[1][0]);
                read_a_lds(cur_buf, 3, a_reg);
                if (pref_next) { load_b(b00, b01); } // loads next st0!

                // Stage 3
                if (pref_next) WVM(2); else WVM(0); // wait st3; [next st0(2)] in flight
                WLGKM(0);
                unpack_mmac(a_reg[0], b10, C0[0][0], C1[0][0]);
                unpack_mmac(a_reg[0], b11, C0[1][0], C1[1][0]);
                if (pref_next) {
                    load_b(b10, b11); // loads next st1!
                    // A_nxt ALREADY finished at Stage 2's WVM(2)!! ZERO extra WVM needed before barrier!!
                    __syncthreads();
                }
            };

            int cur = 0;
            #pragma unroll 1
            for (int k = 0; k < k_256 - 2; k += 2) {
                do_k256(0, 1, true);
                do_k256(1, 0, true);
            }
            if ((k_256 & 1) == 0) {
                do_k256(0, 1, true);
                do_k256(1, 0, false);
            } else {
                // k_256 is odd (e.g. 9 for W2): loop ran k=0,2,4,6 (8 iters, ended with buf 0 ready)
                do_k256(0, 1, false);
            }
        } else if constexpr (N_LOOP == 1) {
            // 4-stage B ring (4 B loads continuously in flight!) + 1 a_reg!
            constexpr int kALoads = (WARPS == 8) ? M_TILES : (2 * M_TILES);
            const int k_128 = k_steps >> 1;
            u32x4 b0, b1, b2, b3;
            int a_off = 0, b_off = 0;

            load_a_lds(0, a_off); a_off += 128;
            bload_x4<B_SLC>(b0, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
            bload_x4<B_SLC>(b1, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
            bload_x4<B_SLC>(b2, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
            bload_x4<B_SLC>(b3, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
            WVM(4);
            __syncthreads();

            auto k128_nl1 = [&](int cur_buf, int nxt_buf, u32x4& c0, u32x4& c1, bool pref_a, bool pref_b) __attribute__((always_inline)) {
                read_a_lds(cur_buf, 0, a_reg);
                if (pref_a) { load_a_lds(nxt_buf, a_off); a_off += 128; }
                if (pref_a) {
                    if constexpr (kALoads == 1) WVM(4); else if constexpr (kALoads == 2) WVM(5); else WVM(7);
                } else { WVM(1); }
                WLGKM(0);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) unpack_mmac(a_reg[mt], c0, C0[0][mt], C1[0][mt]);
                read_a_lds(cur_buf, 1, a_reg);
                if (pref_b) { bload_x4<B_SLC>(c0, rsrc_b, b_off, v_off_b); b_off += k_stride_b; }

                if (pref_b) {
                    if constexpr (kALoads == 1) WVM(4); else if constexpr (kALoads == 2) WVM(5); else WVM(7);
                } else if (pref_a) {
                    if constexpr (kALoads == 1) WVM(3); else if constexpr (kALoads == 2) WVM(4); else WVM(6);
                } else { WVM(0); }
                WLGKM(0);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) unpack_mmac(a_reg[mt], c1, C0[0][mt], C1[0][mt]);
                if (pref_b) { bload_x4<B_SLC>(c1, rsrc_b, b_off, v_off_b); b_off += k_stride_b; }
                if (pref_a) {
                    if (pref_b) WVM(2); else WVM(0);
                    __syncthreads();
                }
            };

            #pragma unroll 1
            for (int k = 0; k < k_128 - 2; k += 2) {
                k128_nl1(0, 1, b0, b1, true, true);
                k128_nl1(1, 0, b2, b3, true, true);
            }
            k128_nl1(0, 1, b0, b1, true, false);
            k128_nl1(1, 0, b2, b3, false, false);
        }

        if constexpr (NO_EPILOGUE) {
            if (C0[0][0][0] == 0x7fffffff) output_or_ws[0] = bhalf_t(0.0f);
            continue;
        }

        // REBIRTH BARRIER: stops LLVM from LICM-hoisting epilogue pointers/offsets across the K-loop!
        asm volatile("" : "+v"(row_id), "+v"(col_id), "+v"(lane_id),
                          "+s"(expert_id), "+s"(bidy), "+s"(block_m_base), "+s"(valid_m) :: "memory");

        const uint64_t ep_col = FUSED_SILU
            ? static_cast<uint64_t>(bidy) * BLOCK_N
            : static_cast<uint64_t>(bidy) * BLOCK_N * N_LOOP;

        if constexpr (!FUSED_SILU) {
            const uint64_t bs_base = static_cast<uint64_t>(expert_id) * size_n
                                   + ep_col + warp_id * 32 + col_id * 8;
            f32x4 bs_lo[N_LOOP], bs_hi[N_LOOP];
            #pragma unroll
            for (int nl = 0; nl < N_LOOP; ++nl) {
                bs_lo[nl] = *reinterpret_cast<const f32x4*>(&weight_scale[bs_base + nl * BLOCK_N]);
                bs_hi[nl] = *reinterpret_cast<const f32x4*>(&weight_scale[bs_base + nl * BLOCK_N + 4]);
            }
            bhalf_t* g_out = output_or_ws + static_cast<uint64_t>(expert_id) * size_m * size_n
                           + ep_col + warp_id * 32 + col_id * 8;

            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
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
                        *reinterpret_cast<u16x8*>(&g_out[static_cast<uint64_t>(row) * size_n + nl * BLOCK_N]) = packed;
                    }
                }
            }
            if (enable_overlap) {
                const int m_bands_per_expert = (static_cast<int>(size_m) + 63) >> 6;
                constexpr int kTilesPerBand = 64 / BM;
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
            // Vectorized float4 weight_scale loads (4 loads instead of 16!)
            const uint64_t bs_gate_base = static_cast<uint64_t>(expert_id) * size_n
                                        + ep_col + warp_id * 32 + col_id * 8;
            f32x4 bsg0 = *reinterpret_cast<const f32x4*>(&weight_scale[bs_gate_base]);
            f32x4 bsg1 = *reinterpret_cast<const f32x4*>(&weight_scale[bs_gate_base + 4]);
            f32x4 bsu0 = *reinterpret_cast<const f32x4*>(&weight_scale[bs_gate_base + n_half]);
            f32x4 bsu1 = *reinterpret_cast<const f32x4*>(&weight_scale[bs_gate_base + n_half + 4]);

            const uint64_t act_expert_base = static_cast<uint64_t>(expert_id) * size_m * n_half;
            bhalf_t* act_out = output_or_ws + act_expert_base + ep_col + warp_id * 32 + col_id * 8;
            const int active_rows = min(BM, valid_m - block_m_base);

            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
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
                    *reinterpret_cast<u16x8*>(&act_out[static_cast<uint64_t>(row) * n_half]) = packed;
                }
                lane_amax = fmaxf(lane_amax, __shfl_xor(lane_amax, 16));
                lane_amax = fmaxf(lane_amax, __shfl_xor(lane_amax, 32));
                if (col_id == 0) s_amax[lr][warp_id] = lane_amax;
            }

            __syncthreads();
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

                // LOW-VGPR L2 quant: ONLY 2 u32x4 regs (raw0, raw1 = 8 VGPRs total!)
                const u32x4 rsrc_act = make_rsrc_u(output_or_ws + act_expert_base);
                const int n_vec16 = n_half >> 3; // 288
                #pragma unroll 1
                for (int lr = warp_id; lr < active_rows; lr += WARPS) {
                    const int row = block_m_base + lr;
                    const float inv = s_inv[lr];
                    const int row_byte_off = row * (n_half * 2);
                    int8_t* q_row = mid_i8 + (static_cast<uint64_t>(expert_id) * size_m + row) * n_half;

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

                    // Pipelined 2-reg loop over 288 vec16 (5 passes of 64 lanes, 2 loads in flight!)
                    u32x4 r0, r1;
                    bload_x4_glc(r0, rsrc_act, row_byte_off, (lane_id + 0)  * 16);
                    bload_x4_glc(r1, rsrc_act, row_byte_off, (lane_id + 64) * 16);
                    WVM(1); qstore(r0, lane_id + 0);
                    bload_x4_glc(r0, rsrc_act, row_byte_off, (lane_id + 128) * 16);
                    WVM(1); qstore(r1, lane_id + 64);
                    bload_x4_glc(r1, rsrc_act, row_byte_off, (lane_id + 192) * 16);
                    WVM(1); qstore(r0, lane_id + 128);
                    if (lane_id + 256 < n_vec16) {
                        bload_x4_glc(r0, rsrc_act, row_byte_off, (lane_id + 256) * 16);
                        WVM(1); qstore(r1, lane_id + 192);
                        WVM(0); qstore(r0, lane_id + 256);
                    } else {
                        WVM(0); qstore(r1, lane_id + 192);
                    }
                }
            }
        }
    }
}

void run_v4(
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

#define L4(BM, WARPS, NL, FUSED, SLC, K256, MWG, NOEPI) \
    w4a8_v4_kernel<BM, WARPS, NL, FUSED, SLC, K256, MWG, NOEPI><<<dim3(grid_blocks,1,1), dim3(WARPS*64,1,1), 0, stream>>>( \
        a_ptr, b_ptr, ow_ptr, qi_ptr, qs_ptr, as_ptr, bs_ptr, mm_ptr, \
        size_m, size_n, size_k, experts, clamp_limit, ra_ptr, td_ptr, false, nullptr)

    switch (cfg_id) {
        // Pure (W13 / W2)
        case 0:  L4(16, 4, 2, false, true,  false, 4, false); break; // P_4W_NL2_K128_SLC
        case 1:  L4(16, 8, 2, false, true,  false, 2, false); break; // P_8W_NL2_K128_SLC
        case 2:  L4(16, 8, 2, false, true,  true,  2, false); break; // P_8W_NL2_K256_SLC
        case 3:  L4(16, 8, 1, false, true,  false, 2, false); break; // P_8W_NL1_K128_SLC
        case 4:  L4(16, 8, 1, false, false, false, 2, false); break; // P_8W_NL1_K128_nSL
        case 5:  L4(16, 4, 2, false, true,  false, 4, true);  break; // P_4W_NL2_NOEPI (ablation!)
        case 6:  L4(16, 8, 2, false, true,  true,  2, true);  break; // P_8W_NL2_K256_NOEPI (ablation!)
        case 7:  L4(32, 4, 2, false, true,  false, 4, false); break; // P_BM32_4W_NL2_SLC
        case 8:  L4(32, 8, 2, false, true,  false, 2, false); break; // P_BM32_8W_NL2_SLC
        // Fused W13
        case 10: L4(16, 4, 2, true,  true,  false, 4, false); break; // F_4W_NL2_K128_SLC
        case 11: L4(16, 8, 2, true,  true,  false, 2, false); break; // F_8W_NL2_K128_SLC
        case 12: L4(16, 8, 2, true,  true,  true,  2, false); break; // F_8W_NL2_K256_SLC
        case 13: L4(16, 8, 2, true,  false, true,  2, false); break; // F_8W_NL2_K256_nSL
        case 14: L4(32, 4, 2, true,  true,  false, 4, false); break; // F_BM32_4W_NL2_SLC
        case 15: L4(32, 8, 2, true,  true,  false, 2, false); break; // F_BM32_8W_NL2_SLC
        default: TORCH_CHECK(false, "unknown cfg_id");
    }
#undef L4
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run_v4", &run_v4);
}
