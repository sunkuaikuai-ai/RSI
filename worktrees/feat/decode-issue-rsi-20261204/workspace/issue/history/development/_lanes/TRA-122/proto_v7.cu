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
// KERNEL 1: PURE SCATTERED + STORE_SLC (ZERO LDS TRANSPOSE, ZERO EXTRA BARRIERS!)
// Supports BM=16 (4W/8W, NL=1/2) AND ADAPTIVE BM16/32 (8W, NL=1 -> <= 56 VGPRs!)
// =========================================================================
template <int BM, int WARPS, int N_LOOP, bool ADAPT32, int MIN_WG>
__global__ void __launch_bounds__(WARPS * 64, MIN_WG)
pure_scatslc_kernel(
    const int8_t* __restrict__ input,
    const int8_t* __restrict__ qweight,
    bhalf_t* __restrict__ output,
    const float* __restrict__ input_scale,
    const float* __restrict__ weight_scale,
    const int32_t* __restrict__ masked_m,
    uint32_t size_m,
    uint32_t size_n,
    uint32_t size_k,
    uint32_t experts)
{
    static_assert(!ADAPT32 || (BM == 32 && WARPS == 8 && N_LOOP == 1), "ADAPT32 requires BM=32, 8W, NL=1");
    constexpr int BLOCK_N = WARPS * 32;
    constexpr int M_TILES = BM / 16;

    const int tid = threadIdx.x;
    int warp_id = __builtin_hcu_readfirstlane(tid >> 6);
    int lane_id = tid & 63;
    int row_id  = lane_id & 15;
    int col_id  = lane_id >> 4;

    const int n_blocks   = static_cast<int>(size_n) / (BLOCK_N * N_LOOP);
    const int k_steps    = static_cast<int>(size_k) >> 6;
    const int k_stride_b = 32 * static_cast<int>(size_n);
    const int n_stride_b = BLOCK_N * 32;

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
        const uint64_t b_tile_col = static_cast<uint64_t>(bidy) * BLOCK_N * N_LOOP;
        const uint64_t b_base = (static_cast<uint64_t>(size_n) * (size_k >> 1)) * expert_id + b_tile_col * 32;
        const u32x4 rsrc_b = make_rsrc_u(qweight + b_base);

        const int gw = (WARPS == 8) ? (warp_id & 3) : warp_id;
        const int st_w = warp_id >> 2;
        int v_off_a_lds[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int r = block_m_base + mt * 16 + gw * 4 + col_id;
            int r_safe = (r < valid_m) ? r : block_m_base;
            v_off_a_lds[mt] = r_safe * static_cast<int>(size_k) + row_id * 4;
        }

        i32x4 C0[N_LOOP][M_TILES];
        i32x4 C1[N_LOOP][M_TILES];
        #pragma unroll
        for (int nl = 0; nl < N_LOOP; ++nl)
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) { C0[nl][mt] = {0,0,0,0}; C1[nl][mt] = {0,0,0,0}; }

        const int k_128 = k_steps >> 1;

        if constexpr (ADAPT32) {
            // ADAPTIVE BM16/32 (8W, N_LOOP=1): uniform scalar check per CTA!
            // If valid_m <= block_m_base + 16: run pure BM16 K-loop (1 A load, 1 MFMA)!
            // If valid_m >  block_m_base + 16: run BM32 K-loop (2 A loads, 2 MFMAs, 1x B load)!
            const int has_mt1 = __builtin_hcu_readfirstlane((valid_m > block_m_base + 16) ? 1 : 0);
            u32x4 a_reg;
            u32x4 b0, b1, b2, b3;
            int a_off = 0, b_off = 0;

            auto load_a_1 = [&](int buf_idx, int kb) __attribute__((always_inline)) {
                int8_t* dst = &s_a_lds[buf_idx][0];
                bload_x1_lds(dst + st_w * 2048 + gw * 256, rsrc_a, kb + st_w * 64, v_off_a_lds[0]);
            };
            auto load_a_2 = [&](int buf_idx, int kb) __attribute__((always_inline)) {
                int8_t* dst = &s_a_lds[buf_idx][0];
                bload_x1_lds(dst + st_w * 2048 + gw * 256,        rsrc_a, kb + st_w * 64, v_off_a_lds[0]);
                bload_x1_lds(dst + st_w * 2048 + 1024 + gw * 256, rsrc_a, kb + st_w * 64, v_off_a_lds[1]);
            };

            if (!has_mt1) {
                load_a_1(0, a_off); a_off += 128;
                bload_x4<true>(b0, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                bload_x4<true>(b1, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                bload_x4<true>(b2, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                bload_x4<true>(b3, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                WVM(4); __syncthreads();
                auto step1 = [&](int cb, int nb, u32x4& x0, u32x4& x1, bool pa, bool pb) __attribute__((always_inline)) {
                    a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][row_id * 64 + col_id * 16]);
                    if (pa) { load_a_1(nb, a_off); a_off += 128; WVM(4); } else { WVM(1); }
                    WLGKM(0);
                    unpack_mmac(a_reg, x0, C0[0][0], C1[0][0]);
                    a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][2048 + row_id * 64 + col_id * 16]);
                    if (pb) { bload_x4<true>(x0, rsrc_b, b_off, v_off_b); b_off += k_stride_b; WVM(4); }
                    else if (pa) { WVM(3); } else { WVM(0); }
                    WLGKM(0);
                    unpack_mmac(a_reg, x1, C0[0][0], C1[0][0]);
                    if (pb) { bload_x4<true>(x1, rsrc_b, b_off, v_off_b); b_off += k_stride_b; }
                    if (pa) { if (pb) WVM(2); else WVM(0); __syncthreads(); }
                };
                #pragma unroll 1
                for (int k = 0; k < k_128 - 2; k += 2) { step1(0, 1, b0, b1, true, true); step1(1, 0, b2, b3, true, true); }
                step1(0, 1, b0, b1, true, false);
                step1(1, 0, b2, b3, false, false);
            } else {
                load_a_2(0, a_off); a_off += 128;
                bload_x4<true>(b0, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                bload_x4<true>(b1, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                bload_x4<true>(b2, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                bload_x4<true>(b3, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                WVM(4); __syncthreads();
                auto step2 = [&](int cb, int nb, u32x4& x0, u32x4& x1, bool pa, bool pb) __attribute__((always_inline)) {
                    a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][row_id * 64 + col_id * 16]);
                    if (pa) { load_a_2(nb, a_off); a_off += 128; WVM(5); } else { WVM(1); }
                    WLGKM(0);
                    unpack_mmac(a_reg, x0, C0[0][0], C1[0][0]);
                    a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][1024 + row_id * 64 + col_id * 16]);
                    WLGKM(0);
                    unpack_mmac(a_reg, x0, C0[0][1], C1[0][1]);
                    a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][2048 + row_id * 64 + col_id * 16]);
                    if (pb) { bload_x4<true>(x0, rsrc_b, b_off, v_off_b); b_off += k_stride_b; WVM(5); }
                    else if (pa) { WVM(4); } else { WVM(0); }
                    WLGKM(0);
                    unpack_mmac(a_reg, x1, C0[0][0], C1[0][0]);
                    a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][3072 + row_id * 64 + col_id * 16]);
                    WLGKM(0);
                    unpack_mmac(a_reg, x1, C0[0][1], C1[0][1]);
                    if (pb) { bload_x4<true>(x1, rsrc_b, b_off, v_off_b); b_off += k_stride_b; }
                    if (pa) { if (pb) WVM(2); else WVM(0); __syncthreads(); }
                };
                #pragma unroll 1
                for (int k = 0; k < k_128 - 2; k += 2) { step2(0, 1, b0, b1, true, true); step2(1, 0, b2, b3, true, true); }
                step2(0, 1, b0, b1, true, false);
                step2(1, 0, b2, b3, false, false);
            }
        } else {
            auto load_a_lds = [&](int buf_idx, int kb) __attribute__((always_inline)) {
                int8_t* dst = &s_a_lds[buf_idx][0];
                if constexpr (WARPS == 8) {
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt)
                        bload_x1_lds(dst + st_w * (BM * 64) + mt * 1024 + gw * 256, rsrc_a, kb + st_w * 64, v_off_a_lds[mt]);
                } else {
                    #pragma unroll
                    for (int st = 0; st < 2; ++st)
                        #pragma unroll
                        for (int mt = 0; mt < M_TILES; ++mt)
                            bload_x1_lds(dst + st * (BM * 64) + mt * 1024 + warp_id * 256, rsrc_a, kb + st * 64, v_off_a_lds[mt]);
                }
            };
            auto read_a_lds = [&](int buf_idx, int st, u32x4 (&a_reg)[M_TILES]) __attribute__((always_inline)) {
                const int8_t* src = &s_a_lds[buf_idx][st * (BM * 64)];
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt)
                    a_reg[mt] = *reinterpret_cast<const u32x4*>(src + mt * 1024 + row_id * 64 + col_id * 16);
            };
            u32x4 a_reg[M_TILES];
            constexpr int kALoads = (WARPS == 8) ? M_TILES : (2 * M_TILES);
            if constexpr (N_LOOP == 2) {
                u32x4 b00, b01, b10, b11;
                int a_off = 0, b_off = 0;
                auto load_b = [&](u32x4& x0, u32x4& x1) __attribute__((always_inline)) {
                    bload_x4<true>(x0, rsrc_b, b_off, v_off_b);
                    bload_x4<true>(x1, rsrc_b, b_off + n_stride_b, v_off_b);
                    b_off += k_stride_b;
                };
                load_a_lds(0, a_off); a_off += 128;
                load_b(b00, b01); load_b(b10, b11);
                WVM(4); __syncthreads();
                auto do_k128 = [&](int cb, int nb, bool pn) __attribute__((always_inline)) {
                    read_a_lds(cb, 0, a_reg);
                    if (pn) { load_a_lds(nb, a_off); a_off += 128; if constexpr (kALoads == 1) WVM(3); else if constexpr (kALoads == 2) WVM(4); else WVM(6); } else { WVM(2); }
                    WLGKM(0);
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) { unpack_mmac(a_reg[mt], b00, C0[0][mt], C1[0][mt]); unpack_mmac(a_reg[mt], b01, C0[1][mt], C1[1][mt]); }
                    read_a_lds(cb, 1, a_reg);
                    if (pn) { load_b(b00, b01); if constexpr (kALoads == 1) WVM(3); else if constexpr (kALoads == 2) WVM(4); else WVM(6); } else { WVM(0); }
                    WLGKM(0);
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) { unpack_mmac(a_reg[mt], b10, C0[0][mt], C1[0][mt]); unpack_mmac(a_reg[mt], b11, C0[1][mt], C1[1][mt]); }
                    if (pn) { load_b(b10, b11); WVM(4); __syncthreads(); }
                };
                #pragma unroll 1
                for (int k = 0; k < k_128 - 2; k += 2) { do_k128(0, 1, true); do_k128(1, 0, true); }
                do_k128(0, 1, true); do_k128(1, 0, false);
            } else {
                u32x4 b0, b1, b2, b3;
                int a_off = 0, b_off = 0;
                load_a_lds(0, a_off); a_off += 128;
                bload_x4<true>(b0, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                bload_x4<true>(b1, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                bload_x4<true>(b2, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                bload_x4<true>(b3, rsrc_b, b_off, v_off_b); b_off += k_stride_b;
                WVM(4); __syncthreads();
                auto k128_nl1 = [&](int cb, int nb, u32x4& c0, u32x4& c1, bool pa, bool pb) __attribute__((always_inline)) {
                    read_a_lds(cb, 0, a_reg);
                    if (pa) { load_a_lds(nb, a_off); a_off += 128; if constexpr (kALoads == 1) WVM(4); else if constexpr (kALoads == 2) WVM(5); else WVM(7); } else { WVM(1); }
                    WLGKM(0);
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) unpack_mmac(a_reg[mt], c0, C0[0][mt], C1[0][mt]);
                    read_a_lds(cb, 1, a_reg);
                    if (pb) { bload_x4<true>(c0, rsrc_b, b_off, v_off_b); b_off += k_stride_b; if constexpr (kALoads == 1) WVM(4); else if constexpr (kALoads == 2) WVM(5); else WVM(7); }
                    else if (pa) { if constexpr (kALoads == 1) WVM(3); else if constexpr (kALoads == 2) WVM(4); else WVM(6); } else { WVM(0); }
                    WLGKM(0);
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) unpack_mmac(a_reg[mt], c1, C0[0][mt], C1[0][mt]);
                    if (pb) { bload_x4<true>(c1, rsrc_b, b_off, v_off_b); b_off += k_stride_b; }
                    if (pa) { if (pb) WVM(2); else WVM(0); __syncthreads(); }
                };
                #pragma unroll 1
                for (int k = 0; k < k_128 - 2; k += 2) { k128_nl1(0, 1, b0, b1, true, true); k128_nl1(1, 0, b2, b3, true, true); }
                k128_nl1(0, 1, b0, b1, true, false); k128_nl1(1, 0, b2, b3, false, false);
            }
        }

        // SCATTERED STREAMING STORE (ZERO LDS TRANSPOSE, ZERO EXTRA BARRIERS!)
        const uint64_t ep_col = static_cast<uint64_t>(bidy) * BLOCK_N * N_LOOP;
        const uint64_t bs_base = static_cast<uint64_t>(expert_id) * size_n + ep_col + warp_id * 32 + col_id * 8;
        f32x4 bs_lo[N_LOOP], bs_hi[N_LOOP];
        #pragma unroll
        for (int nl = 0; nl < N_LOOP; ++nl) {
            bs_lo[nl] = *reinterpret_cast<const f32x4*>(&weight_scale[bs_base + nl * BLOCK_N]);
            bs_hi[nl] = *reinterpret_cast<const f32x4*>(&weight_scale[bs_base + nl * BLOCK_N + 4]);
        }
        const u32x4 rsrc_out = make_rsrc_u(output + static_cast<uint64_t>(expert_id) * size_m * size_n + ep_col + warp_id * 32);
        const int col_byte_off = col_id * 16;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int row = block_m_base + mt * 16 + row_id;
            if (row < valid_m) {
                const float a_s = input_scale[static_cast<uint64_t>(expert_id) * size_m + row];
                const int row_byte_off = row * (static_cast<int>(size_n) * 2) + col_byte_off;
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
                    u32x4 pv; __builtin_memcpy(&pv, &packed, 16);
                    bstore_x4<true>(pv, rsrc_out, nl * (BLOCK_N * 2), row_byte_off);
                }
            }
        }
    }
}

// =========================================================================
// KERNEL 2: FUSED W13 — LOW-VGPR (<= 58 VGPRs!)
//   Mode A (WARP_PAIR=false): BM=16, 8W, N_LOOP=2 (256 out cols/CTA), scattered STORE_SLC ws_act,
//                             2-load r0/r1 quant loop (<= 58 VGPRs -> FULL 2 CTAs/CU!).
//   Mode B (WARP_PAIR=true):  ADAPTIVE BM16/32, 8W (Warps 0..3 = Gate 128 cols, Warps 4..7 = Up 128 cols),
//                             N_LOOP=1 (128 out cols/CTA, 18 blocks/expert), <= 58 VGPRs -> FULL 2 CTAs/CU!
//                             ZERO 2x weight re-read on skewed_4hot & all24!
// =========================================================================
template <bool WARP_PAIR, bool Q_SLC>
__global__ void __launch_bounds__(512, 2)
fused_w13_v7_kernel(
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
    uint32_t size_m,
    uint32_t size_n,
    uint32_t size_k,
    uint32_t experts,
    float clamp_limit)
{
    constexpr int BM = WARP_PAIR ? 32 : 16;
    constexpr int OUT_COLS = WARP_PAIR ? 128 : 256;

    const int tid = threadIdx.x;
    int warp_id = __builtin_hcu_readfirstlane(tid >> 6);
    int lane_id = tid & 63;
    int row_id  = lane_id & 15;
    int col_id  = lane_id >> 4;

    const int n_half     = static_cast<int>(size_n) >> 1;
    const int n_blocks   = n_half / OUT_COLS; // 18 (WARP_PAIR) or 9 (BM16)
    const int k_steps    = static_cast<int>(size_k) >> 6;
    const int k_stride_b = 32 * static_cast<int>(size_n);
    const int n_stride_b = n_half * 32;

    // Union LDS: for WARP_PAIR BM=32: A_lds = 2 * 32 * 128 = 8192B; Up exchange = 32 * 128 * 2 = 8192B (exact fit!)
    // For BM=16: A_lds = 2 * 16 * 128 = 4096B!
    __shared__ alignas(16) int8_t s_union[WARP_PAIR ? 8192 : 4096];
    __shared__ int s_masked_m[256];
    __shared__ int s_prefix[257];
    __shared__ float s_amax[BM][WARP_PAIR ? 4 : 8];
    __shared__ float s_inv[BM];
    __shared__ int s_is_last;

    compute_prefix_lds<BM>(masked_m, s_masked_m, s_prefix, static_cast<int>(experts), n_blocks, tid);
    const int total_tasks = __builtin_hcu_readfirstlane(s_prefix[experts]);

    int scan_e = 0;
    const int gw = warp_id & 3;
    const int st_w = warp_id >> 2;
    const int v_off_b = WARP_PAIR
        ? (gw * 1024 + row_id * 16 + col_id * 256)
        : (warp_id * 1024 + row_id * 16 + col_id * 256);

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
                              + (ep_col + (WARP_PAIR ? static_cast<uint64_t>(st_w) * n_half : 0ULL)) * 32;
        const u32x4 rsrc_b = make_rsrc_u(qweight + b_base);

        const int k_128 = k_steps >> 1;

        if constexpr (WARP_PAIR) {
            // ADAPTIVE BM16/32 WARP-PAIR (4 Gate warps + 4 Up warps, N_LOOP=1)
            int r0 = block_m_base + gw * 4 + col_id;
            int r1 = block_m_base + 16 + gw * 4 + col_id;
            int v_off_a0 = ((r0 < valid_m) ? r0 : block_m_base) * static_cast<int>(size_k) + row_id * 4;
            int v_off_a1 = ((r1 < valid_m) ? r1 : block_m_base) * static_cast<int>(size_k) + row_id * 4;
            const int has_mt1 = __builtin_hcu_readfirstlane((valid_m > block_m_base + 16) ? 1 : 0);

            i32x4 C00 = {0,0,0,0}, C10 = {0,0,0,0}, C01 = {0,0,0,0}, C11 = {0,0,0,0};
            __syncthreads(); // ensure previous task's s_union read finished

            u32x4 a_reg, b0, b1, b2, b3;
            int a_off = 0, b_off = 0;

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
                    WLGKM(0);
                    unpack_mmac(a_reg, x0, C00, C10);
                    a_reg = *reinterpret_cast<const u32x4*>(&s_union[cb * 4096 + 2048 + row_id * 64 + col_id * 16]);
                    if (pb) { bload_x4<true>(x0, rsrc_b, b_off, v_off_b); b_off += k_stride_b; WVM(4); }
                    else if (pa) { WVM(3); } else { WVM(0); }
                    WLGKM(0);
                    unpack_mmac(a_reg, x1, C00, C10);
                    if (pb) { bload_x4<true>(x1, rsrc_b, b_off, v_off_b); b_off += k_stride_b; }
                    if (pa) { if (pb) WVM(2); else WVM(0); __syncthreads(); }
                };
                #pragma unroll 1
                for (int k = 0; k < k_128 - 2; k += 2) { step1(0, 1, b0, b1, true, true); step1(1, 0, b2, b3, true, true); }
                step1(0, 1, b0, b1, true, false);
                step1(1, 0, b2, b3, false, false);
            } else {
                bload_x1_lds(&s_union[0 * 4096 + st_w * 2048 + gw * 256],        rsrc_a, a_off + st_w * 64, v_off_a0);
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
                        bload_x1_lds(&s_union[nb * 4096 + st_w * 2048 + gw * 256],        rsrc_a, a_off + st_w * 64, v_off_a0);
                        bload_x1_lds(&s_union[nb * 4096 + st_w * 2048 + 1024 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a1);
                        a_off += 128; WVM(5);
                    } else { WVM(1); }
                    WLGKM(0);
                    unpack_mmac(a_reg, x0, C00, C10);
                    a_reg = *reinterpret_cast<const u32x4*>(&s_union[cb * 4096 + 1024 + row_id * 64 + col_id * 16]);
                    WLGKM(0);
                    unpack_mmac(a_reg, x0, C01, C11);
                    a_reg = *reinterpret_cast<const u32x4*>(&s_union[cb * 4096 + 2048 + row_id * 64 + col_id * 16]);
                    if (pb) { bload_x4<true>(x0, rsrc_b, b_off, v_off_b); b_off += k_stride_b; WVM(5); }
                    else if (pa) { WVM(4); } else { WVM(0); }
                    WLGKM(0);
                    unpack_mmac(a_reg, x1, C00, C10);
                    a_reg = *reinterpret_cast<const u32x4*>(&s_union[cb * 4096 + 3072 + row_id * 64 + col_id * 16]);
                    WLGKM(0);
                    unpack_mmac(a_reg, x1, C01, C11);
                    if (pb) { bload_x4<true>(x1, rsrc_b, b_off, v_off_b); b_off += k_stride_b; }
                    if (pa) { if (pb) WVM(2); else WVM(0); __syncthreads(); }
                };
                #pragma unroll 1
                for (int k = 0; k < k_128 - 2; k += 2) { step2(0, 1, b0, b1, true, true); step2(1, 0, b2, b3, true, true); }
                step2(0, 1, b0, b1, true, false);
                step2(1, 0, b2, b3, false, false);
            }

            // Epilogue: Warps 4..7 (Up) write BF16 Up into s_union; Warps 0..3 (Gate) read Up, compute SiLU*Up, store ws_act!
            __syncthreads();
            const uint64_t bs_base = static_cast<uint64_t>(expert_id) * size_n + ep_col + static_cast<uint64_t>(st_w) * n_half + gw * 32 + col_id * 8;
            f32x4 bs0 = *reinterpret_cast<const f32x4*>(&weight_scale[bs_base]);
            f32x4 bs1 = *reinterpret_cast<const f32x4*>(&weight_scale[bs_base + 4]);
            uint16_t* s_up = reinterpret_cast<uint16_t*>(s_union);

            u16x8 p_mt0, p_mt1;
            const int row_0 = block_m_base + row_id;
            const int row_1 = block_m_base + 16 + row_id;
            if (row_0 < valid_m) {
                const float as0 = input_scale[static_cast<uint64_t>(expert_id) * size_m + row_0];
                p_mt0[0]=f32_to_bf16_u16(float(C00[0])*as0*bs0[0]); p_mt0[1]=f32_to_bf16_u16(float(C10[0])*as0*bs0[1]);
                p_mt0[2]=f32_to_bf16_u16(float(C00[1])*as0*bs0[2]); p_mt0[3]=f32_to_bf16_u16(float(C10[1])*as0*bs0[3]);
                p_mt0[4]=f32_to_bf16_u16(float(C00[2])*as0*bs1[0]); p_mt0[5]=f32_to_bf16_u16(float(C10[2])*as0*bs1[1]);
                p_mt0[6]=f32_to_bf16_u16(float(C00[3])*as0*bs1[2]); p_mt0[7]=f32_to_bf16_u16(float(C10[3])*as0*bs1[3]);
                if (st_w == 1) *reinterpret_cast<u16x8*>(&s_up[row_id * 128 + gw * 32 + col_id * 8]) = p_mt0;
            }
            if (has_mt1 && row_1 < valid_m) {
                const float as1 = input_scale[static_cast<uint64_t>(expert_id) * size_m + row_1];
                p_mt1[0]=f32_to_bf16_u16(float(C01[0])*as1*bs0[0]); p_mt1[1]=f32_to_bf16_u16(float(C11[0])*as1*bs0[1]);
                p_mt1[2]=f32_to_bf16_u16(float(C01[1])*as1*bs0[2]); p_mt1[3]=f32_to_bf16_u16(float(C11[1])*as1*bs0[3]);
                p_mt1[4]=f32_to_bf16_u16(float(C01[2])*as1*bs1[0]); p_mt1[5]=f32_to_bf16_u16(float(C11[2])*as1*bs1[1]);
                p_mt1[6]=f32_to_bf16_u16(float(C01[3])*as1*bs1[2]); p_mt1[7]=f32_to_bf16_u16(float(C11[3])*as1*bs1[3]);
                if (st_w == 1) *reinterpret_cast<u16x8*>(&s_up[(16 + row_id) * 128 + gw * 32 + col_id * 8]) = p_mt1;
            }
            __syncthreads();

            const uint64_t act_expert_base = static_cast<uint64_t>(expert_id) * size_m * n_half;
            if (st_w == 0) {
                const u32x4 rsrc_ws = make_rsrc_u(ws_act + act_expert_base + ep_col + gw * 32);
                const int col_boff = col_id * 16;
                {
                    float lam = 0.0f;
                    if (row_0 < valid_m) {
                        u16x8 u_v = *reinterpret_cast<const u16x8*>(&s_up[row_id * 128 + gw * 32 + col_id * 8]);
                        u16x8 out_v;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            uint16_t v = clamped_silu_mul_from_bf16_u16(p_mt0[i], u_v[i], clamp_limit);
                            out_v[i] = v;
                            lam = fmaxf(lam, fabsf(bf16_u16_to_f32(v)));
                        }
                        u32x4 pv; __builtin_memcpy(&pv, &out_v, 16);
                        bstore_x4<true>(pv, rsrc_ws, 0, row_0 * (n_half * 2) + col_boff);
                    }
                    lam = fmaxf(lam, __shfl_xor(lam, 16));
                    lam = fmaxf(lam, __shfl_xor(lam, 32));
                    if (col_id == 0) s_amax[row_id][gw] = lam;
                }
                if (has_mt1) {
                    float lam = 0.0f;
                    if (row_1 < valid_m) {
                        u16x8 u_v = *reinterpret_cast<const u16x8*>(&s_up[(16 + row_id) * 128 + gw * 32 + col_id * 8]);
                        u16x8 out_v;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            uint16_t v = clamped_silu_mul_from_bf16_u16(p_mt1[i], u_v[i], clamp_limit);
                            out_v[i] = v;
                            lam = fmaxf(lam, fabsf(bf16_u16_to_f32(v)));
                        }
                        u32x4 pv; __builtin_memcpy(&pv, &out_v, 16);
                        bstore_x4<true>(pv, rsrc_ws, 0, row_1 * (n_half * 2) + col_boff);
                    }
                    lam = fmaxf(lam, __shfl_xor(lam, 16));
                    lam = fmaxf(lam, __shfl_xor(lam, 32));
                    if (col_id == 0) s_amax[16 + row_id][gw] = lam;
                }
            }
            __syncthreads();
            if (tid < active_rows) {
                float m = fmaxf(fmaxf(s_amax[tid][0], s_amax[tid][1]), fmaxf(s_amax[tid][2], s_amax[tid][3]));
                const uint64_t r_idx = static_cast<uint64_t>(expert_id) * size_m + (block_m_base + tid);
                __hip_atomic_fetch_max(&row_amax_u32[r_idx], __float_as_uint(m), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        } else {
            // BM=16, 8W, N_LOOP=2, SCATTERED STORE_SLC ws_act (<= 58 VGPRs!)
            int r0 = block_m_base + gw * 4 + col_id;
            int v_off_a0 = ((r0 < valid_m) ? r0 : block_m_base) * static_cast<int>(size_k) + row_id * 4;
            i32x4 C00 = {0,0,0,0}, C10 = {0,0,0,0}, C01 = {0,0,0,0}, C11 = {0,0,0,0};
            u32x4 a_reg, b00, b01, b10, b11;
            int a_off = 0, b_off = 0;
            auto load_b = [&](u32x4& x0, u32x4& x1) __attribute__((always_inline)) {
                bload_x4<true>(x0, rsrc_b, b_off, v_off_b);
                bload_x4<true>(x1, rsrc_b, b_off + n_stride_b, v_off_b);
                b_off += k_stride_b;
            };
            bload_x1_lds(&s_union[0 * 2048 + st_w * 1024 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a0); a_off += 128;
            load_b(b00, b01); load_b(b10, b11);
            WVM(4); __syncthreads();
            auto do_k128 = [&](int cb, int nb, bool pn) __attribute__((always_inline)) {
                a_reg = *reinterpret_cast<const u32x4*>(&s_union[cb * 2048 + row_id * 64 + col_id * 16]);
                if (pn) { bload_x1_lds(&s_union[nb * 2048 + st_w * 1024 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a0); a_off += 128; WVM(3); } else { WVM(2); }
                WLGKM(0);
                unpack_mmac(a_reg, b00, C00, C10);
                unpack_mmac(a_reg, b01, C01, C11);
                a_reg = *reinterpret_cast<const u32x4*>(&s_union[cb * 2048 + 1024 + row_id * 64 + col_id * 16]);
                if (pn) { load_b(b00, b01); WVM(3); } else { WVM(0); }
                WLGKM(0);
                unpack_mmac(a_reg, b10, C00, C10);
                unpack_mmac(a_reg, b11, C01, C11);
                if (pn) { load_b(b10, b11); WVM(4); __syncthreads(); }
            };
            #pragma unroll 1
            for (int k = 0; k < k_128 - 2; k += 2) { do_k128(0, 1, true); do_k128(1, 0, true); }
            do_k128(0, 1, true); do_k128(1, 0, false);

            const uint64_t bs_gate_base = static_cast<uint64_t>(expert_id) * size_n + ep_col + warp_id * 32 + col_id * 8;
            f32x4 bsg0 = *reinterpret_cast<const f32x4*>(&weight_scale[bs_gate_base]);
            f32x4 bsg1 = *reinterpret_cast<const f32x4*>(&weight_scale[bs_gate_base + 4]);
            f32x4 bsu0 = *reinterpret_cast<const f32x4*>(&weight_scale[bs_gate_base + n_half]);
            f32x4 bsu1 = *reinterpret_cast<const f32x4*>(&weight_scale[bs_gate_base + n_half + 4]);
            const uint64_t act_expert_base = static_cast<uint64_t>(expert_id) * size_m * n_half;
            const u32x4 rsrc_ws = make_rsrc_u(ws_act + act_expert_base + ep_col + warp_id * 32);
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
                elem(C00[0], C01[0], bsg0[0], bsu0[0], 0);
                elem(C10[0], C11[0], bsg0[1], bsu0[1], 1);
                elem(C00[1], C01[1], bsg0[2], bsu0[2], 2);
                elem(C10[1], C11[1], bsg0[3], bsu0[3], 3);
                elem(C00[2], C01[2], bsg1[0], bsu1[0], 4);
                elem(C10[2], C11[2], bsg1[1], bsu1[1], 5);
                elem(C00[3], C01[3], bsg1[2], bsu1[2], 6);
                elem(C10[3], C11[3], bsg1[3], bsu1[3], 7);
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
                for (int w = 1; w < 8; ++w) m = fmaxf(m, s_amax[tid][w]);
                const uint64_t r_idx = static_cast<uint64_t>(expert_id) * size_m + (block_m_base + tid);
                __hip_atomic_fetch_max(&row_amax_u32[r_idx], __float_as_uint(m), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }

        // Common last-CTA self-resetting quant (2-load r0/r1 keeps VGPR <= 58!)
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

            const uint64_t act_expert_base = static_cast<uint64_t>(expert_id) * size_m * n_half;
            const u32x4 rsrc_act = make_rsrc_u(ws_act + act_expert_base);
            const u32x4 rsrc_q   = make_rsrc_u(mid_i8 + act_expert_base);
            const int n_vec16 = n_half >> 3;
            #pragma unroll 1
            for (int lr = warp_id; lr < active_rows; lr += 8) {
                const int row = block_m_base + lr;
                const float inv = s_inv[lr];
                const int r_off_bf16 = row * (n_half * 2);
                const int r_off_i8   = row * n_half;
                u32x4 q0, q1;
                bload_x4_glc(q0, rsrc_act, r_off_bf16, (lane_id + 0)   * 16);
                bload_x4_glc(q1, rsrc_act, r_off_bf16, (lane_id + 64)  * 16);
                WVM(0);
                bstore_x2<Q_SLC>(pack_8bf16_to_i8(q0, inv), rsrc_q, r_off_i8, (lane_id + 0)   * 8);
                bstore_x2<Q_SLC>(pack_8bf16_to_i8(q1, inv), rsrc_q, r_off_i8, (lane_id + 64)  * 8);
                bload_x4_glc(q0, rsrc_act, r_off_bf16, (lane_id + 128) * 16);
                bload_x4_glc(q1, rsrc_act, r_off_bf16, (lane_id + 192) * 16);
                WVM(0);
                bstore_x2<Q_SLC>(pack_8bf16_to_i8(q0, inv), rsrc_q, r_off_i8, (lane_id + 128) * 8);
                bstore_x2<Q_SLC>(pack_8bf16_to_i8(q1, inv), rsrc_q, r_off_i8, (lane_id + 192) * 8);
                if (lane_id + 256 < n_vec16) {
                    bload_x4_glc(q0, rsrc_act, r_off_bf16, (lane_id + 256) * 16);
                    WVM(0);
                    bstore_x2<Q_SLC>(pack_8bf16_to_i8(q0, inv), rsrc_q, r_off_i8, (lane_id + 256) * 8);
                }
            }
        }
    }
}

void run_v7(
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
    auto* ws_ptr = reinterpret_cast<bhalf_t*>(out_or_ws.data_ptr());
    auto* mi_ptr = mid_i8.data_ptr<int8_t>();
    auto* ms_ptr = mid_scale.data_ptr<float>();
    auto* as_ptr = a_scale.data_ptr<float>();
    auto* bs_ptr = b_scale.data_ptr<float>();
    auto* mm_ptr = masked_m.data_ptr<int32_t>();
    auto* ra_ptr = reinterpret_cast<uint32_t*>(row_amax.data_ptr<int32_t>());
    auto* td_ptr = tile_done.data_ptr<int32_t>();

    switch (cfg_id) {
        case 0: pure_scatslc_kernel<16, 8, 2, false, 2><<<dim3(grid_blocks,1,1), dim3(512,1,1), 0, stream>>>(a_ptr, b_ptr, ws_ptr, as_ptr, bs_ptr, mm_ptr, size_m, size_n, size_k, experts); break;
        case 1: pure_scatslc_kernel<16, 4, 2, false, 4><<<dim3(grid_blocks,1,1), dim3(256,1,1), 0, stream>>>(a_ptr, b_ptr, ws_ptr, as_ptr, bs_ptr, mm_ptr, size_m, size_n, size_k, experts); break;
        case 2: pure_scatslc_kernel<16, 8, 1, false, 2><<<dim3(grid_blocks,1,1), dim3(512,1,1), 0, stream>>>(a_ptr, b_ptr, ws_ptr, as_ptr, bs_ptr, mm_ptr, size_m, size_n, size_k, experts); break;
        case 3: pure_scatslc_kernel<32, 8, 1, true,  2><<<dim3(grid_blocks,1,1), dim3(512,1,1), 0, stream>>>(a_ptr, b_ptr, ws_ptr, as_ptr, bs_ptr, mm_ptr, size_m, size_n, size_k, experts); break;
        case 4: pure_scatslc_kernel<32, 4, 2, false, 4><<<dim3(grid_blocks,1,1), dim3(256,1,1), 0, stream>>>(a_ptr, b_ptr, ws_ptr, as_ptr, bs_ptr, mm_ptr, size_m, size_n, size_k, experts); break;
        case 10: fused_w13_v7_kernel<false, false><<<dim3(grid_blocks,1,1), dim3(512,1,1), 0, stream>>>(a_ptr, b_ptr, ws_ptr, mi_ptr, ms_ptr, as_ptr, bs_ptr, mm_ptr, ra_ptr, td_ptr, size_m, size_n, size_k, experts, clamp_limit); break;
        case 11: fused_w13_v7_kernel<false, true> <<<dim3(grid_blocks,1,1), dim3(512,1,1), 0, stream>>>(a_ptr, b_ptr, ws_ptr, mi_ptr, ms_ptr, as_ptr, bs_ptr, mm_ptr, ra_ptr, td_ptr, size_m, size_n, size_k, experts, clamp_limit); break;
        case 12: fused_w13_v7_kernel<true,  false><<<dim3(grid_blocks,1,1), dim3(512,1,1), 0, stream>>>(a_ptr, b_ptr, ws_ptr, mi_ptr, ms_ptr, as_ptr, bs_ptr, mm_ptr, ra_ptr, td_ptr, size_m, size_n, size_k, experts, clamp_limit); break;
        case 13: fused_w13_v7_kernel<true,  true> <<<dim3(grid_blocks,1,1), dim3(512,1,1), 0, stream>>>(a_ptr, b_ptr, ws_ptr, mi_ptr, ms_ptr, as_ptr, bs_ptr, mm_ptr, ra_ptr, td_ptr, size_m, size_n, size_k, experts, clamp_limit); break;
        default: TORCH_CHECK(false, "unknown cfg_id");
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("run_v7", &run_v7); }
