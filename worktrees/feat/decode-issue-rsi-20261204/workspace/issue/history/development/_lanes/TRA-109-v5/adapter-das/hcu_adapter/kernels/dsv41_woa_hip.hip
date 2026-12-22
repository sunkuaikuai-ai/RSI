// SPDX-License-Identifier: Apache-2.0
// Native gfx938 HIP MFMA grouped INT8 WO-A projection + dynamic symmetric INT8 quantizers.
// Shapes: X [M, 8, 4096] BF16, W [8192, 4096] I8, SW [8192] FP32 -> Out [M, 8, 1024] BF16
//         and optional quantized (ZQ [M, 8192] I8, ZS [M, 1] FP32) for 1 <= M <= 64.

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

template <typename T, int N>
using vec_t = __attribute__((__vector_size__(N * sizeof(T)))) T;
using i32x2 = vec_t<int32_t, 2>;
using i32x4 = vec_t<int32_t, 4>;
using u32x4 = vec_t<uint32_t, 4>;

#define HCU_MMAC_I8(b, a, c) \
    __builtin_hcu_mmac_i32_16x16x32_i8_lit_clamp_lts((b), (a), (c), false, false, false)

__device__ __forceinline__ u32x4 make_rsrc_bound(const void* ptr, uint32_t num_bytes) {
    uint64_t p = reinterpret_cast<uint64_t>(ptr);
    u32x4 r;
    r[0] = __builtin_hcu_readfirstlane(static_cast<uint32_t>(p));
    r[1] = __builtin_hcu_readfirstlane(static_cast<uint32_t>(p >> 32)) & 0xFFFFu;
    r[2] = __builtin_hcu_readfirstlane(num_bytes);
    r[3] = 0x00027000u;
    return r;
}

template <bool SLC>
__device__ __forceinline__ u32x4 bload_x4(u32x4 rsrc, int s_off, int v_off) {
    u32x4 dst;
    if constexpr (SLC) {
        asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0 slc\n"
                     : "=v"(dst) : "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
    } else {
        asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0\n"
                     : "=v"(dst) : "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
    }
    return dst;
}

__device__ __forceinline__ uint16_t f32_to_bf16_u16(float x) {
    uint16_t b;
    asm volatile("v_cvt_bf16_f32 %0, %1\n\t" : "=v"(b) : "v"(x));
    return b;
}

__device__ __forceinline__ float bf16_u16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    __builtin_memcpy(&f, &u, sizeof(float));
    return f;
}

// 256B LDS row bank-conflict-free swizzle for 16-lane x 8B reads.
__device__ __forceinline__ int rd_nobc_256(int r, int c_orig, int sub8) {
    return r * 256 + (c_orig ^ (r & 7)) * 16 + (sub8 ^ ((((r >> 3) ^ (r & 1)) & 1) * 8));
}

__device__ __forceinline__ u32x4 swap64_if(u32x4 v, int flg) {
    return flg ? u32x4{v[2], v[3], v[0], v[1]} : v;
}

__device__ __forceinline__ void wait_vmcnt0() {
    asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
}

__device__ __forceinline__ float wave_max_f32(float v) {
    v = fmaxf(v, __shfl_xor(v, 1, 64));
    v = fmaxf(v, __shfl_xor(v, 2, 64));
    v = fmaxf(v, __shfl_xor(v, 4, 64));
    v = fmaxf(v, __shfl_xor(v, 8, 64));
    v = fmaxf(v, __shfl_xor(v, 16, 64));
    v = fmaxf(v, __shfl_xor(v, 32, 64));
    return v;
}

__device__ __forceinline__ void unpack_u32x4_bf16(u32x4 raw, float4& lo, float4& hi) {
    lo.x = bf16_u16_to_f32(static_cast<uint16_t>(raw[0] & 0xFFFFu));
    lo.y = bf16_u16_to_f32(static_cast<uint16_t>(raw[0] >> 16));
    lo.z = bf16_u16_to_f32(static_cast<uint16_t>(raw[1] & 0xFFFFu));
    lo.w = bf16_u16_to_f32(static_cast<uint16_t>(raw[1] >> 16));
    hi.x = bf16_u16_to_f32(static_cast<uint16_t>(raw[2] & 0xFFFFu));
    hi.y = bf16_u16_to_f32(static_cast<uint16_t>(raw[2] >> 16));
    hi.z = bf16_u16_to_f32(static_cast<uint16_t>(raw[3] & 0xFFFFu));
    hi.w = bf16_u16_to_f32(static_cast<uint16_t>(raw[3] >> 16));
}

__device__ __forceinline__ int32_t quant4_pack(float4 v, float inv) {
    int8_t q[4];
    q[0] = static_cast<int8_t>(fminf(fmaxf(nearbyintf(v.x * inv), -128.0f), 127.0f));
    q[1] = static_cast<int8_t>(fminf(fmaxf(nearbyintf(v.y * inv), -128.0f), 127.0f));
    q[2] = static_cast<int8_t>(fminf(fmaxf(nearbyintf(v.z * inv), -128.0f), 127.0f));
    q[3] = static_cast<int8_t>(fminf(fmaxf(nearbyintf(v.w * inv), -128.0f), 127.0f));
    int32_t packed;
    __builtin_memcpy(&packed, q, 4);
    return packed;
}

// Per-(M, group) dynamic symmetric INT8 input quantizer: grid=(M, 8), block=256 (16 elems/th).
__global__ __launch_bounds__(256)
void woa_in_quant_u128_k(
    const uint16_t* __restrict__ X,
    int8_t* __restrict__ XQ,
    float* __restrict__ XS
) {
    const int m = blockIdx.x, g = blockIdx.y, tid = threadIdx.x;
    const int row = m * 8 + g, col = tid * 16;
    const uint16_t* xp = X + static_cast<int64_t>(row) * 4096 + col;
    float4 v0, v1, v2, v3;
    unpack_u32x4_bf16(*reinterpret_cast<const u32x4*>(xp), v0, v1);
    unpack_u32x4_bf16(*reinterpret_cast<const u32x4*>(xp + 8), v2, v3);

    float lmax = fmaxf(
        fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))),
        fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w)))
    );
    lmax = fmaxf(lmax, fmaxf(
        fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))),
        fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w)))
    ));

    float wmax = wave_max_f32(lmax);
    __shared__ float s_max[4];
    if ((tid & 63) == 0) s_max[tid >> 6] = wmax;
    __syncthreads();
    float amax = fmaxf(fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3])), 1e-10f);
    if (tid == 0) XS[row] = amax / 127.0f;
    const float inv = 127.0f / amax;

    u32x4 out_q;
    out_q[0] = static_cast<uint32_t>(quant4_pack(v0, inv));
    out_q[1] = static_cast<uint32_t>(quant4_pack(v1, inv));
    out_q[2] = static_cast<uint32_t>(quant4_pack(v2, inv));
    out_q[3] = static_cast<uint32_t>(quant4_pack(v3, inv));
    *reinterpret_cast<u32x4*>(XQ + static_cast<int64_t>(row) * 4096 + col) = out_q;
}

// Per-token dynamic symmetric INT8 output quantizer: grid=(M,), block=512 (16 elems/th across 8192 cols).
__global__ __launch_bounds__(512)
void woa_out_quant_u128_k(
    const uint16_t* __restrict__ ZB,
    int8_t* __restrict__ ZQ,
    float* __restrict__ ZS
) {
    const int m = blockIdx.x, tid = threadIdx.x, col = tid * 16;
    const uint16_t* zp = ZB + static_cast<int64_t>(m) * 8192 + col;
    float4 v0, v1, v2, v3;
    unpack_u32x4_bf16(*reinterpret_cast<const u32x4*>(zp), v0, v1);
    unpack_u32x4_bf16(*reinterpret_cast<const u32x4*>(zp + 8), v2, v3);

    float lmax = fmaxf(
        fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))),
        fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w)))
    );
    lmax = fmaxf(lmax, fmaxf(
        fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))),
        fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w)))
    ));

    float wmax = wave_max_f32(lmax);
    __shared__ float s_max[8];
    if ((tid & 63) == 0) s_max[tid >> 6] = wmax;
    __syncthreads();
    float amax = fmaxf(
        fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3])),
        fmaxf(fmaxf(s_max[4], s_max[5]), fmaxf(s_max[6], s_max[7]))
    );
    if (tid == 0) ZS[m] = amax / 127.0f;
    const float inv = (amax == 0.0f) ? 0.0f : (127.0f / amax);

    u32x4 out_q;
    out_q[0] = static_cast<uint32_t>(quant4_pack(v0, inv));
    out_q[1] = static_cast<uint32_t>(quant4_pack(v1, inv));
    out_q[2] = static_cast<uint32_t>(quant4_pack(v2, inv));
    out_q[3] = static_cast<uint32_t>(quant4_pack(v3, inv));
    *reinterpret_cast<u32x4*>(ZQ + static_cast<int64_t>(m) * 8192 + col) = out_q;
}

// Grouped INT8 MFMA kernel for 1 <= M <= 48: 128 CTAs (16 N-blocks x 8 groups), 256 threads, 0 spills.
// Scoped h0/h1 halves keep af VGPR footprint low so M<=48 achieves Occupancy>=2 with 0 VGPR spills.
template <int M_TILES, int MIN_WG>
__global__ __launch_bounds__(256, MIN_WG)
void woa_scoped_k(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ W,
    const float* __restrict__ SA,
    const float* __restrict__ SW,
    uint16_t* __restrict__ Out,
    int M, int G, int N_g, int K
) {
    constexpr int BM = M_TILES * 16, BN = 64, BLK_TH = 256;
    constexpr int W_ROWS_PER_ITER = 16, W_LOAD_ITERS = 4, A_LOAD_ITERS = (BM + 15) / 16;

    const int tid = threadIdx.x, wn = __builtin_hcu_readfirstlane(tid >> 6);
    const int lane = tid & 63, lane_id = lane & 15, kgrp = lane >> 4;
    const int cta_n0 = blockIdx.x * BN, grp = blockIdx.y, valid_m = min(BM, M);
    const int a_stride = G * K;
    const int8_t* A_mg = A + static_cast<int64_t>(grp) * K;
    const int8_t* W_gn = W + (static_cast<int64_t>(grp) * N_g + cta_n0) * K;

    __shared__ struct {
        alignas(16) int8_t w[BN * 256];
        alignas(16) int8_t a[BM * 256];
    } s;

    i32x4 acc[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) acc[mt] = {0, 0, 0, 0};

    const int r_lane = tid >> 4, c_lane = tid & 15, c_half = c_lane >> 3, c_in_128 = c_lane & 7;
    const u32x4 rsrc_w = make_rsrc_bound(W_gn, static_cast<uint32_t>(BN) * K);
    const u32x4 rsrc_a = make_rsrc_bound(A_mg, static_cast<uint32_t>((valid_m - 1) * a_stride + K));
    const int row_k_step = W_ROWS_PER_ITER * K, a_row_step = W_ROWS_PER_ITER * a_stride;
    const int w_voff0 = r_lane * K + c_lane * 16, a_voff0 = r_lane * a_stride + c_lane * 16;
    const int lds_off0 = r_lane * 256 + c_half * 128 + (c_in_128 ^ (r_lane & 7)) * 16;
    const int row_lds_step = W_ROWS_PER_ITER * 256;
    const int a_rd_row0 = lane_id, w_rd_row0 = wn * 16 + lane_id, sub8 = (kgrp & 1) * 8;
    const int wr_flg = ((r_lane >> 3) ^ (r_lane & 1)) & 1;

    u32x4 ar[A_LOAD_ITERS], wr[W_LOAD_ITERS];
    #pragma unroll
    for (int i = 0; i < A_LOAD_ITERS; ++i)
        if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM)
            ar[i] = bload_x4<false>(rsrc_a, i * a_row_step, a_voff0);
    #pragma unroll
    for (int i = 0; i < W_LOAD_ITERS; ++i)
        wr[i] = bload_x4<true>(rsrc_w, i * row_k_step, w_voff0);
    wait_vmcnt0();
    #pragma unroll
    for (int i = 0; i < A_LOAD_ITERS; ++i)
        if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM)
            *reinterpret_cast<u32x4*>(&s.a[lds_off0 + i * row_lds_step]) = swap64_if(ar[i], wr_flg);
    #pragma unroll
    for (int i = 0; i < W_LOAD_ITERS; ++i)
        *reinterpret_cast<u32x4*>(&s.w[lds_off0 + i * row_lds_step]) = swap64_if(wr[i], wr_flg);
    __syncthreads();

    auto do_half = [&](int h_off) __attribute__((always_inline)) {
        i32x2 af[M_TILES][4];
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c_orig = (ks << 1) + (kgrp >> 1), base = rd_nobc_256(a_rd_row0, c_orig, sub8) + h_off;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                af[mt][ks] = *reinterpret_cast<const i32x2*>(&s.a[base + mt * 4096]);
        }
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            i32x2 wf[2];
            #pragma unroll
            for (int k0 = 0; k0 < 2; ++k0) {
                int c_orig = ((g * 2 + k0) << 1) + (kgrp >> 1), base = rd_nobc_256(w_rd_row0, c_orig, sub8) + h_off;
                wf[k0] = *reinterpret_cast<const i32x2*>(&s.w[base]);
            }
            #pragma unroll
            for (int k0 = 0; k0 < 2; ++k0)
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt)
                    acc[mt] = HCU_MMAC_I8(wf[k0], af[mt][g * 2 + k0], acc[mt]);
        }
    };

    const int num_k = K >> 8;
    for (int k_idx = 1; k_idx < num_k; ++k_idx) {
        int s_k = k_idx * 256;
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM)
                ar[i] = bload_x4<false>(rsrc_a, s_k + i * a_row_step, a_voff0);
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i)
            wr[i] = bload_x4<true>(rsrc_w, s_k + i * row_k_step, w_voff0);
        do_half(0);
        do_half(128);
        __syncthreads();
        wait_vmcnt0();
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM)
                *reinterpret_cast<u32x4*>(&s.a[lds_off0 + i * row_lds_step]) = swap64_if(ar[i], wr_flg);
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i)
            *reinterpret_cast<u32x4*>(&s.w[lds_off0 + i * row_lds_step]) = swap64_if(wr[i], wr_flg);
        __syncthreads();
    }
    do_half(0);
    do_half(128);

    __syncthreads();
    uint16_t* s_out = reinterpret_cast<uint16_t*>(s.w);
    uint16_t* Out_mg = Out + grp * N_g;
    const float* SA_m = SA + grp, *SW_gn = SW + grp * N_g + cta_n0;
    int ln = wn * 16 + lane_id;
    float sw_val = SW_gn[ln];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int m_local = mt * 16 + kgrp + r * 4;
            if (m_local < valid_m)
                s_out[m_local * BN + ln] = f32_to_bf16_u16((static_cast<float>(acc[mt][r]) * SA_m[m_local * G]) * sw_val);
        }
    __syncthreads();
    constexpr int TH_PER_ROW = BN / 8, ROWS_PER_STEP = BLK_TH / TH_PER_ROW;
    const int rb = tid / TH_PER_ROW, c8 = (tid % TH_PER_ROW) * 8;
    if (tid < ROWS_PER_STEP * TH_PER_ROW) {
        for (int r = rb; r < valid_m; r += ROWS_PER_STEP)
            *reinterpret_cast<u32x4*>(&Out_mg[static_cast<int64_t>(r) * (G * N_g) + cta_n0 + c8]) =
                *reinterpret_cast<const u32x4*>(&s_out[r * BN + c8]);
    }
}

// 512-thread WARPS_M=2 kernel for 49 <= M <= 64 (halves per-warp M accumulators -> Occ=2, 0 spills).
template <int M_PER_W, int WARPS_M, int MIN_WG>
__global__ __launch_bounds__(WARPS_M * 256, MIN_WG)
void woa_wm_k(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ W,
    const float* __restrict__ SA,
    const float* __restrict__ SW,
    uint16_t* __restrict__ Out,
    int M, int G, int N_g, int K
) {
    constexpr int M_TILES = WARPS_M * M_PER_W, BM = M_TILES * 16, BN = 64;
    constexpr int BLK_TH = WARPS_M * 256, W_ROWS_PER_ITER = BLK_TH / 16;
    constexpr int W_LOAD_ITERS = BN / W_ROWS_PER_ITER;
    constexpr int A_LOAD_ITERS = (BM + W_ROWS_PER_ITER - 1) / W_ROWS_PER_ITER;

    const int tid = threadIdx.x, wid = __builtin_hcu_readfirstlane(tid >> 6);
    const int wm = wid >> 2, wn = wid & 3;
    const int lane = tid & 63, lane_id = lane & 15, kgrp = lane >> 4;
    const int cta_n0 = blockIdx.x * BN, grp = blockIdx.y, valid_m = min(BM, M);
    const int a_stride = G * K;
    const int8_t* A_mg = A + static_cast<int64_t>(grp) * K;
    const int8_t* W_gn = W + (static_cast<int64_t>(grp) * N_g + cta_n0) * K;

    __shared__ struct {
        alignas(16) int8_t w[BN * 256];
        alignas(16) int8_t a[BM * 256];
    } s;

    i32x4 acc[M_PER_W];
    #pragma unroll
    for (int mt = 0; mt < M_PER_W; ++mt) acc[mt] = {0, 0, 0, 0};

    const int r_lane = tid >> 4, c_lane = tid & 15, c_half = c_lane >> 3, c_in_128 = c_lane & 7;
    const u32x4 rsrc_w = make_rsrc_bound(W_gn, static_cast<uint32_t>(BN) * K);
    const u32x4 rsrc_a = make_rsrc_bound(A_mg, static_cast<uint32_t>((valid_m - 1) * a_stride + K));
    const int row_k_step = W_ROWS_PER_ITER * K, a_row_step = W_ROWS_PER_ITER * a_stride;
    const int w_voff0 = r_lane * K + c_lane * 16, a_voff0 = r_lane * a_stride + c_lane * 16;
    const int lds_off0 = r_lane * 256 + c_half * 128 + (c_in_128 ^ (r_lane & 7)) * 16;
    const int row_lds_step = W_ROWS_PER_ITER * 256;
    const int a_rd_row0 = lane_id, w_rd_row0 = wn * 16 + lane_id, sub8 = (kgrp & 1) * 8;
    const int wr_flg = ((r_lane >> 3) ^ (r_lane & 1)) & 1;

    u32x4 ar[A_LOAD_ITERS], wr[W_LOAD_ITERS];
    #pragma unroll
    for (int i = 0; i < A_LOAD_ITERS; ++i)
        if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM)
            ar[i] = bload_x4<false>(rsrc_a, i * a_row_step, a_voff0);
    #pragma unroll
    for (int i = 0; i < W_LOAD_ITERS; ++i)
        wr[i] = bload_x4<true>(rsrc_w, i * row_k_step, w_voff0);
    wait_vmcnt0();
    #pragma unroll
    for (int i = 0; i < A_LOAD_ITERS; ++i)
        if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM)
            *reinterpret_cast<u32x4*>(&s.a[lds_off0 + i * row_lds_step]) = swap64_if(ar[i], wr_flg);
    #pragma unroll
    for (int i = 0; i < W_LOAD_ITERS; ++i)
        *reinterpret_cast<u32x4*>(&s.w[lds_off0 + i * row_lds_step]) = swap64_if(wr[i], wr_flg);
    __syncthreads();

    auto do_half = [&](int h_off) __attribute__((always_inline)) {
        i32x2 af[M_PER_W][4];
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c_orig = (ks << 1) + (kgrp >> 1), base = rd_nobc_256(a_rd_row0, c_orig, sub8) + h_off + wm * M_PER_W * 4096;
            #pragma unroll
            for (int mt = 0; mt < M_PER_W; ++mt)
                af[mt][ks] = *reinterpret_cast<const i32x2*>(&s.a[base + mt * 4096]);
        }
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            i32x2 wf[2];
            #pragma unroll
            for (int k0 = 0; k0 < 2; ++k0) {
                int c_orig = ((g * 2 + k0) << 1) + (kgrp >> 1), base = rd_nobc_256(w_rd_row0, c_orig, sub8) + h_off;
                wf[k0] = *reinterpret_cast<const i32x2*>(&s.w[base]);
            }
            #pragma unroll
            for (int k0 = 0; k0 < 2; ++k0)
                #pragma unroll
                for (int mt = 0; mt < M_PER_W; ++mt)
                    acc[mt] = HCU_MMAC_I8(wf[k0], af[mt][g * 2 + k0], acc[mt]);
        }
    };

    const int num_k = K >> 8;
    for (int k_idx = 1; k_idx < num_k; ++k_idx) {
        int s_k = k_idx * 256;
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM)
                ar[i] = bload_x4<false>(rsrc_a, s_k + i * a_row_step, a_voff0);
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i)
            wr[i] = bload_x4<true>(rsrc_w, s_k + i * row_k_step, w_voff0);
        do_half(0);
        do_half(128);
        __syncthreads();
        wait_vmcnt0();
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM)
                *reinterpret_cast<u32x4*>(&s.a[lds_off0 + i * row_lds_step]) = swap64_if(ar[i], wr_flg);
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i)
            *reinterpret_cast<u32x4*>(&s.w[lds_off0 + i * row_lds_step]) = swap64_if(wr[i], wr_flg);
        __syncthreads();
    }
    do_half(0);
    do_half(128);

    __syncthreads();
    uint16_t* s_out = reinterpret_cast<uint16_t*>(s.w);
    uint16_t* Out_mg = Out + grp * N_g;
    const float* SA_m = SA + grp, *SW_gn = SW + grp * N_g + cta_n0;
    int ln = wn * 16 + lane_id;
    float sw_val = SW_gn[ln];
    #pragma unroll
    for (int mt = 0; mt < M_PER_W; ++mt)
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int m_local = (wm * M_PER_W + mt) * 16 + kgrp + r * 4;
            if (m_local < valid_m)
                s_out[m_local * BN + ln] = f32_to_bf16_u16((static_cast<float>(acc[mt][r]) * SA_m[m_local * G]) * sw_val);
        }
    __syncthreads();
    constexpr int TH_PER_ROW = BN / 8, ROWS_PER_STEP = BLK_TH / TH_PER_ROW;
    const int rb = tid / TH_PER_ROW, c8 = (tid % TH_PER_ROW) * 8;
    if (tid < ROWS_PER_STEP * TH_PER_ROW) {
        for (int r = rb; r < valid_m; r += ROWS_PER_STEP)
            *reinterpret_cast<u32x4*>(&Out_mg[static_cast<int64_t>(r) * (G * N_g) + cta_n0 + c8]) =
                *reinterpret_cast<const u32x4*>(&s_out[r * BN + c8]);
    }
}

static inline void launch_woa_gemm(
    hipStream_t s,
    const int8_t* XQ, const int8_t* W, const float* XS, const float* SW, uint16_t* ZB, int M
) {
    const int G = 8, N_g = 1024, K = 4096;
    if (M <= 16) {
        hipLaunchKernelGGL((woa_scoped_k<1, 3>), dim3(16, 8), dim3(256), 0, s, XQ, W, XS, SW, ZB, M, G, N_g, K);
    } else if (M <= 32) {
        hipLaunchKernelGGL((woa_scoped_k<2, 2>), dim3(16, 8), dim3(256), 0, s, XQ, W, XS, SW, ZB, M, G, N_g, K);
    } else if (M <= 48) {
        hipLaunchKernelGGL((woa_scoped_k<3, 1>), dim3(16, 8), dim3(256), 0, s, XQ, W, XS, SW, ZB, M, G, N_g, K);
    } else {
        hipLaunchKernelGGL((woa_wm_k<2, 2, 1>), dim3(16, 8), dim3(512), 0, s, XQ, W, XS, SW, ZB, M, G, N_g, K);
    }
}

extern "C" int hcu_woa_bf16(
    hipStream_t s,
    const void* X, void* XQ, const void* W, void* XS, const void* SW, void* Out, int M
) {
    if (M <= 0 || M > 64) return -1;
    hipLaunchKernelGGL(woa_in_quant_u128_k, dim3(M, 8), dim3(256), 0, s,
                       (const uint16_t*)X, (int8_t*)XQ, (float*)XS);
    launch_woa_gemm(s, (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, (uint16_t*)Out, M);
    return 0;
}

extern "C" int hcu_woa_quantized(
    hipStream_t s,
    const void* X, void* XQ, const void* W, void* XS, const void* SW,
    void* ZB, void* ZQ, void* ZS, int M
) {
    if (M <= 0 || M > 64) return -1;
    hipLaunchKernelGGL(woa_in_quant_u128_k, dim3(M, 8), dim3(256), 0, s,
                       (const uint16_t*)X, (int8_t*)XQ, (float*)XS);
    launch_woa_gemm(s, (const int8_t*)XQ, (const int8_t*)W, (const float*)XS, (const float*)SW, (uint16_t*)ZB, M);
    hipLaunchKernelGGL(woa_out_quant_u128_k, dim3(M), dim3(512), 0, s,
                       (const uint16_t*)ZB, (int8_t*)ZQ, (float*)ZS);
    return 0;
}
