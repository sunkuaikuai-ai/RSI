// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Native gfx938 (CDNA2 / BW1100) INT8 MFMA W8A8 GEMM kernels for Decode & Draft.
// Accumulates exact INT32 products across K, rescales in FP32 with per-token SA,
// per-channel SW, optional 1D bias (none/bf16/fp32), and converts via RNE to BF16.

#include <hip/hip_runtime.h>
#include <cstdint>
#include <hip/hip_cooperative_groups.h>

namespace {

template <typename T, int N>
using vec_t = __attribute__((__vector_size__(N * sizeof(T)))) T;
using i32x2 = vec_t<int32_t, 2>;
using i32x4 = vec_t<int32_t, 4>;
using u32x4 = vec_t<uint32_t, 4>;

#define HCU_MMAC_I8(a, b, c) \
    __builtin_hcu_mmac_i32_16x16x32_i8_lit_clamp_lts((a), (b), (c), false, false, false)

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

__device__ __forceinline__ float load_bias_f32(const void* bias, int bias_kind, int col) {
    if (bias_kind == 0 || bias == nullptr) return 0.0f;
    if (bias_kind == 1) {
        uint16_t b = reinterpret_cast<const uint16_t*>(bias)[col];
        uint32_t u = static_cast<uint32_t>(b) << 16;
        float f;
        __builtin_memcpy(&f, &u, sizeof(float));
        return f;
    }
    return reinterpret_cast<const float*>(bias)[col];
}

__device__ __forceinline__ u32x4 swap64_if(u32x4 v, int flg) {
    return flg ? u32x4{v[2], v[3], v[0], v[1]} : v;
}

template <int REMAIN>
__device__ __forceinline__ void wait_vmcnt() {
    static_assert(REMAIN >= 0 && REMAIN <= 24);
    if constexpr (REMAIN == 0)      asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
    else if constexpr (REMAIN == 1) asm volatile("s_waitcnt vmcnt(1)\n\t" ::: "memory");
    else if constexpr (REMAIN == 2) asm volatile("s_waitcnt vmcnt(2)\n\t" ::: "memory");
    else if constexpr (REMAIN == 3) asm volatile("s_waitcnt vmcnt(3)\n\t" ::: "memory");
    else if constexpr (REMAIN == 4) asm volatile("s_waitcnt vmcnt(4)\n\t" ::: "memory");
    else if constexpr (REMAIN == 5) asm volatile("s_waitcnt vmcnt(5)\n\t" ::: "memory");
    else if constexpr (REMAIN == 6) asm volatile("s_waitcnt vmcnt(6)\n\t" ::: "memory");
    else if constexpr (REMAIN == 7) asm volatile("s_waitcnt vmcnt(7)\n\t" ::: "memory");
    else if constexpr (REMAIN == 8) asm volatile("s_waitcnt vmcnt(8)\n\t" ::: "memory");
    else asm volatile("s_waitcnt vmcnt(%0)\n\t" :: "i"(REMAIN) : "memory");
}

__device__ __forceinline__ int rd_nobc_256(int r, int c_orig, int sub8) {
    return r * 256 + (c_orig ^ (r & 7)) * 16 + (sub8 ^ ((((r >> 3) ^ (r & 1)) & 1) * 8));
}


__device__ inline float fp(uint16_t x) { return __uint_as_float(uint32_t(x)<<16); }
template <int M_TILES, int N_TILES, int WARPS_M, int WARPS_K, bool W_SLC, bool DBL_A>
__global__ __launch_bounds__(WARPS_M * WARPS_K * 64, 1)
void packed_ck(
    const int8_t* __restrict__ A, const int8_t* __restrict__ W,
    const float* __restrict__ SA, const float* __restrict__ SW,
    const void* __restrict__ Bias, int bias_kind,
    uint16_t* __restrict__ scratch, int8_t* __restrict__ q, float* __restrict__ scales, int M
) {
    constexpr int N=4608, K=5120, H=2304;
    constexpr int BM = WARPS_M * M_TILES * 16, BN = N_TILES * 16, BLK_TH = WARPS_M * WARPS_K * 64;
    constexpr int W_ROWS_PER_ITER = BLK_TH / 16, W_LOAD_ITERS = BN / W_ROWS_PER_ITER;
    constexpr int A_LOAD_ITERS = (BM + W_ROWS_PER_ITER - 1) / W_ROWS_PER_ITER, KS_SUB = 8 / WARPS_K;
    constexpr int A_BUFS = DBL_A ? 2 : 1;

    const int tid = threadIdx.x, wid = __builtin_hcu_readfirstlane(tid >> 6);
    const int wm = (WARPS_M == 1) ? 0 : (wid / WARPS_K), wk = (WARPS_M == 1) ? wid : (wid - wm * WARPS_K);
    const int lane = tid & 63, lane_id = lane & 15, kgrp = lane >> 4;
    const int cta_n0 = blockIdx.x * BN;
    const int cta_m0 = blockIdx.y * BM;
    if (cta_m0 >= M || cta_n0 >= N) return;
    const int valid_m = min(BM, M - cta_m0);
    const int valid_n = min(BN, N - cta_n0);
    const int warp_m0 = wm * (M_TILES * 16);

    const int8_t* A_m = A + static_cast<int64_t>(cta_m0) * K;
    const float* SA_m = SA + cta_m0;


    __shared__ struct {
        alignas(16) int8_t w[2][BN * 256];
        alignas(16) int8_t a[A_BUFS][BM * 256];
    } s;

    i32x4 acc[M_TILES][N_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) acc[mt][nt] = {0, 0, 0, 0};

    const int r_lane = tid >> 4, c_lane = tid & 15, c_half = c_lane >> 3, c_in_128 = c_lane & 7;
    const u32x4 rsrc_w = make_rsrc_bound(W + static_cast<int64_t>(cta_n0) * K, static_cast<uint32_t>(valid_n) * K);
    const u32x4 rsrc_a = make_rsrc_bound(A_m, static_cast<uint32_t>(valid_m) * K);

    const int row_k_step = W_ROWS_PER_ITER * K, w_voff0 = r_lane * K + c_lane * 16;
    const int lds_off0 = r_lane * 256 + c_half * 128 + (c_in_128 ^ (r_lane & 7)) * 16;
    const int row_lds_step = W_ROWS_PER_ITER * 256;
    const int a_rd_row0 = warp_m0 + lane_id, sub8 = (kgrp & 1) * 8;

    auto wr_lds_flg = [&](int i) __attribute__((always_inline)) -> int {
        int r = r_lane + i * W_ROWS_PER_ITER;
        return ((r >> 3) ^ (r & 1)) & 1;
    };
    auto wr_lds_off = [&](int i) __attribute__((always_inline)) -> int {
        if constexpr (W_ROWS_PER_ITER % 8 == 0) return lds_off0 + i * row_lds_step;
        int r = r_lane + i * W_ROWS_PER_ITER;
        return r * 256 + c_half * 128 + (c_in_128 ^ (r & 7)) * 16;
    };
    auto issue = [&](int k_idx, u32x4 (&ar)[A_LOAD_ITERS], u32x4 (&wr)[W_LOAD_ITERS]) __attribute__((always_inline)) {
        int s_k = k_idx * 256;
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, s_k + i * row_k_step, w_voff0);
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, s_k + i * row_k_step, w_voff0);
    };
    auto store_a = [&](int abuf, const u32x4 (&ar)[A_LOAD_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM)
                *reinterpret_cast<u32x4*>(&s.a[abuf][wr_lds_off(i)]) = swap64_if(ar[i], wr_lds_flg(i));
    };
    auto store_w = [&](int buf, const u32x4 (&wr)[W_LOAD_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i)
            *reinterpret_cast<u32x4*>(&s.w[buf][wr_lds_off(i)]) = swap64_if(wr[i], wr_lds_flg(i));
    };
    auto compute = [&](int abuf, int wbuf) __attribute__((always_inline)) {
        i32x2 af[KS_SUB][M_TILES], wf[KS_SUB][N_TILES];
        #pragma unroll
        for (int ks = 0; ks < KS_SUB; ++ks) {
            int c_tot = wk * (KS_SUB << 1) + (ks << 1) + (kgrp >> 1), half_off = (c_tot >> 3) * 128;
            int abase = rd_nobc_256(a_rd_row0, c_tot & 7, sub8) + half_off;
            int wbase = rd_nobc_256(lane_id, c_tot & 7, sub8) + half_off;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) af[ks][mt] = *reinterpret_cast<const i32x2*>(&s.a[abuf][abase + mt * 4096]);
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) wf[ks][nt] = *reinterpret_cast<const i32x2*>(&s.w[wbuf][wbase + nt * 4096]);
        }
        #pragma unroll
        for (int ks = 0; ks < KS_SUB; ++ks)
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) acc[mt][nt] = HCU_MMAC_I8(wf[ks][nt], af[ks][mt], acc[mt][nt]);
    };

    const int total_bk = K >> 8;
    if (total_bk > 0) {
        u32x4 ar0[A_LOAD_ITERS], wr0[W_LOAD_ITERS], ar1[A_LOAD_ITERS], wr1[W_LOAD_ITERS];
        issue(0, ar0, wr0);
        if (total_bk > 1) { issue(1, ar1, wr1); wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>(); }
        else wait_vmcnt<0>();
        store_a(0, ar0); store_w(0, wr0); __syncthreads();
        int k = 0;
        if constexpr (DBL_A) {
            for (; k + 3 < total_bk; k += 2) {
                issue(k + 2, ar0, wr0); compute(0, 0); wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>();
                store_a(1, ar1); store_w(1, wr1); __syncthreads();
                issue(k + 3, ar1, wr1); compute(1, 1); wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>();
                store_a(0, ar0); store_w(0, wr0); __syncthreads();
            }
            if (k + 1 < total_bk) {
                if (k + 2 < total_bk) issue(k + 2, ar0, wr0);
                compute(0, 0);
                if (k + 2 < total_bk) wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>(); else wait_vmcnt<0>();
                store_a(1, ar1); store_w(1, wr1); __syncthreads(); compute(1, 1);
                if (k + 2 < total_bk) { wait_vmcnt<0>(); store_a(0, ar0); store_w(0, wr0); __syncthreads(); compute(0, 0); }
            } else compute(0, 0);
        } else {
            for (; k + 3 < total_bk; k += 2) {
                issue(k + 2, ar0, wr0); compute(0, 0); wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>();
                store_w(1, wr1); __syncthreads(); store_a(0, ar1); __syncthreads();
                issue(k + 3, ar1, wr1); compute(0, 1); wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>();
                store_w(0, wr0); __syncthreads(); store_a(0, ar0); __syncthreads();
            }
            if (k + 1 < total_bk) {
                if (k + 2 < total_bk) issue(k + 2, ar0, wr0);
                compute(0, 0);
                if (k + 2 < total_bk) wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>(); else wait_vmcnt<0>();
                store_w(1, wr1); __syncthreads(); store_a(0, ar1); __syncthreads(); compute(0, 1);
                if (k + 2 < total_bk) { wait_vmcnt<0>(); store_w(0, wr0); __syncthreads(); store_a(0, ar0); __syncthreads(); compute(0, 0); }
            } else compute(0, 0);
        }
    }

    int32_t* s_red = reinterpret_cast<int32_t*>(&s.w[0][0]);
    constexpr int TILE_PER_PASS = (WARPS_K * BM * BN * 4 <= sizeof(s.w)) ? M_TILES : 1;
    constexpr int SLICE_ROWS = (TILE_PER_PASS == M_TILES) ? BM : 16;
    #pragma unroll
    for (int mt_base = 0; mt_base < M_TILES; mt_base += TILE_PER_PASS) {
        __syncthreads();
        #pragma unroll
        for (int mt_off = 0; mt_off < TILE_PER_PASS; ++mt_off) {
            int mt = mt_base + mt_off;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                int ln = nt * 16 + lane_id;
                int mr = (WARPS_M > 1 ? (wm * 16) : (mt_off * 16)) + kgrp;
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    s_red[(wk * SLICE_ROWS + mr + r * 4) * BN + ln] = acc[mt][nt][r];
            }
        }
        __syncthreads();
        uint16_t* s_out = reinterpret_cast<uint16_t*>(&s.a[0][0]);
        for (int idx = tid; idx < SLICE_ROWS * BN; idx += BLK_TH) {
            int mr = idx / BN, ln = idx - mr * BN;
            int m_local = (TILE_PER_PASS == M_TILES ? 0 : mt_base * 16) + mr;
            int n_col = cta_n0 + ln;
            if (m_local < valid_m && n_col < N) {
                int32_t tot = 0;
                #pragma unroll
                for (int w = 0; w < WARPS_K; ++w) tot += s_red[(w * SLICE_ROWS + mr) * BN + ln];
                float b_val = load_bias_f32(Bias, bias_kind, n_col);
                s_out[mr * BN + ln] = f32_to_bf16_u16(
                    static_cast<float>(tot) * SA_m[m_local] * SW[n_col] + b_val);
            }
        }
        __syncthreads();
        for (int idx=tid; idx<SLICE_ROWS*(BN/2); idx+=BLK_TH) {
            const int mr=idx/(BN/2), col=idx%(BN/2);
            const int r=cta_m0+mt_base*16+mr;
            if(r<M) {
                const float g=fminf(fp(s_out[mr*BN+col]),10.f);
                const float u=fminf(10.f,fmaxf(-10.f,fp(s_out[mr*BN+col+BN/2])));
                const float si=fp(f32_to_bf16_u16(g/(1.f+__builtin_amdgcn_exp2f(-g*1.4426950408889634f))));
                scratch[r*H+cta_n0/2+col]=f32_to_bf16_u16(si*u);
            }
        }
    }
    cooperative_groups::this_grid().sync();
    __shared__ float wave_max[4];
    for(int r=blockIdx.x;r<M;r+=gridDim.x) {
        float v[9],vmax=1.e-10f;
        for(int i=0;i<9;i++) {
            v[i]=fp(scratch[r*H+i*256+tid]);
            vmax=fmaxf(vmax,fabsf(v[i]));
        }
        for(int d=32;d;d/=2) vmax=fmaxf(vmax,__shfl_xor(vmax,d));
        if(lane==0) wave_max[wid]=vmax;
        __syncthreads();
        vmax=fmaxf(fmaxf(wave_max[0],wave_max[1]),fmaxf(wave_max[2],wave_max[3]));
        if(tid==0) scales[r]=vmax/127.f;
        float inv=127.f/vmax;
        for(int i=0;i<9;i++) q[r*H+256*i+tid]=static_cast<int8_t>(nearbyintf(v[i]*inv));
        __syncthreads();
    }
}
template <int M_TILES, int N_TILES, int WARPS_M, int WARPS_K, bool W_SLC, bool DBL_A>
__global__ __launch_bounds__(WARPS_M * WARPS_K * 64, 1)
void packed_ck_lds(
    const int8_t* __restrict__ A, const int8_t* __restrict__ W,
    const float* __restrict__ SA, const float* __restrict__ SW,
    const void* __restrict__ Bias, int bias_kind,
    uint16_t* __restrict__ scratch, int8_t* __restrict__ q, float* __restrict__ scales, int M
) {
    constexpr int N=4608, K=5120, H=2304;
    constexpr int BM = WARPS_M * M_TILES * 16, BN = N_TILES * 16, BLK_TH = WARPS_M * WARPS_K * 64;
    constexpr int W_ROWS_PER_ITER = BLK_TH / 16, W_LOAD_ITERS = BN / W_ROWS_PER_ITER;
    constexpr int A_LOAD_ITERS = (BM + W_ROWS_PER_ITER - 1) / W_ROWS_PER_ITER, KS_SUB = 8 / WARPS_K;
    constexpr int A_BUFS = DBL_A ? 2 : 1;

    const int tid = threadIdx.x, wid = __builtin_hcu_readfirstlane(tid >> 6);
    const int wm = (WARPS_M == 1) ? 0 : (wid / WARPS_K), wk = (WARPS_M == 1) ? wid : (wid - wm * WARPS_K);
    const int lane = tid & 63, lane_id = lane & 15, kgrp = lane >> 4;
    const int cta_n0 = blockIdx.x * BN;
    const int cta_m0 = blockIdx.y * BM;
    if (cta_m0 >= M || cta_n0 >= N) return;
    const int valid_m = min(BM, M - cta_m0);
    const int valid_n = min(BN, N - cta_n0);
    const int warp_m0 = wm * (M_TILES * 16);

    const int8_t* A_m = A + static_cast<int64_t>(cta_m0) * K;
    const float* SA_m = SA + cta_m0;


    __shared__ struct {
        alignas(16) int8_t w[2][BN * 256];
        alignas(16) int8_t a[A_BUFS][BM * 256];
    } s;

    i32x4 acc[M_TILES][N_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) acc[mt][nt] = {0, 0, 0, 0};

    const int r_lane = tid >> 4, c_lane = tid & 15, c_half = c_lane >> 3, c_in_128 = c_lane & 7;
    const u32x4 rsrc_w = make_rsrc_bound(W + static_cast<int64_t>(cta_n0) * K, static_cast<uint32_t>(valid_n) * K);
    const u32x4 rsrc_a = make_rsrc_bound(A_m, static_cast<uint32_t>(valid_m) * K);

    const int row_k_step = W_ROWS_PER_ITER * K, w_voff0 = r_lane * K + c_lane * 16;
    const int lds_off0 = r_lane * 256 + c_half * 128 + (c_in_128 ^ (r_lane & 7)) * 16;
    const int row_lds_step = W_ROWS_PER_ITER * 256;
    const int a_rd_row0 = warp_m0 + lane_id, sub8 = (kgrp & 1) * 8;

    auto wr_lds_flg = [&](int i) __attribute__((always_inline)) -> int {
        int r = r_lane + i * W_ROWS_PER_ITER;
        return ((r >> 3) ^ (r & 1)) & 1;
    };
    auto wr_lds_off = [&](int i) __attribute__((always_inline)) -> int {
        if constexpr (W_ROWS_PER_ITER % 8 == 0) return lds_off0 + i * row_lds_step;
        int r = r_lane + i * W_ROWS_PER_ITER;
        return r * 256 + c_half * 128 + (c_in_128 ^ (r & 7)) * 16;
    };
    auto issue = [&](int k_idx, u32x4 (&ar)[A_LOAD_ITERS], u32x4 (&wr)[W_LOAD_ITERS]) __attribute__((always_inline)) {
        int s_k = k_idx * 256;
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, s_k + i * row_k_step, w_voff0);
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, s_k + i * row_k_step, w_voff0);
    };
    auto store_a = [&](int abuf, const u32x4 (&ar)[A_LOAD_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM)
                *reinterpret_cast<u32x4*>(&s.a[abuf][wr_lds_off(i)]) = swap64_if(ar[i], wr_lds_flg(i));
    };
    auto store_w = [&](int buf, const u32x4 (&wr)[W_LOAD_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i)
            *reinterpret_cast<u32x4*>(&s.w[buf][wr_lds_off(i)]) = swap64_if(wr[i], wr_lds_flg(i));
    };
    auto compute = [&](int abuf, int wbuf) __attribute__((always_inline)) {
        i32x2 af[KS_SUB][M_TILES], wf[KS_SUB][N_TILES];
        #pragma unroll
        for (int ks = 0; ks < KS_SUB; ++ks) {
            int c_tot = wk * (KS_SUB << 1) + (ks << 1) + (kgrp >> 1), half_off = (c_tot >> 3) * 128;
            int abase = rd_nobc_256(a_rd_row0, c_tot & 7, sub8) + half_off;
            int wbase = rd_nobc_256(lane_id, c_tot & 7, sub8) + half_off;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) af[ks][mt] = *reinterpret_cast<const i32x2*>(&s.a[abuf][abase + mt * 4096]);
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) wf[ks][nt] = *reinterpret_cast<const i32x2*>(&s.w[wbuf][wbase + nt * 4096]);
        }
        #pragma unroll
        for (int ks = 0; ks < KS_SUB; ++ks)
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) acc[mt][nt] = HCU_MMAC_I8(wf[ks][nt], af[ks][mt], acc[mt][nt]);
    };

    const int total_bk = K >> 8;
    if (total_bk > 0) {
        u32x4 ar0[A_LOAD_ITERS], wr0[W_LOAD_ITERS], ar1[A_LOAD_ITERS], wr1[W_LOAD_ITERS];
        issue(0, ar0, wr0);
        if (total_bk > 1) { issue(1, ar1, wr1); wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>(); }
        else wait_vmcnt<0>();
        store_a(0, ar0); store_w(0, wr0); __syncthreads();
        int k = 0;
        if constexpr (DBL_A) {
            for (; k + 3 < total_bk; k += 2) {
                issue(k + 2, ar0, wr0); compute(0, 0); wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>();
                store_a(1, ar1); store_w(1, wr1); __syncthreads();
                issue(k + 3, ar1, wr1); compute(1, 1); wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>();
                store_a(0, ar0); store_w(0, wr0); __syncthreads();
            }
            if (k + 1 < total_bk) {
                if (k + 2 < total_bk) issue(k + 2, ar0, wr0);
                compute(0, 0);
                if (k + 2 < total_bk) wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>(); else wait_vmcnt<0>();
                store_a(1, ar1); store_w(1, wr1); __syncthreads(); compute(1, 1);
                if (k + 2 < total_bk) { wait_vmcnt<0>(); store_a(0, ar0); store_w(0, wr0); __syncthreads(); compute(0, 0); }
            } else compute(0, 0);
        } else {
            for (; k + 3 < total_bk; k += 2) {
                issue(k + 2, ar0, wr0); compute(0, 0); wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>();
                store_w(1, wr1); __syncthreads(); store_a(0, ar1); __syncthreads();
                issue(k + 3, ar1, wr1); compute(0, 1); wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>();
                store_w(0, wr0); __syncthreads(); store_a(0, ar0); __syncthreads();
            }
            if (k + 1 < total_bk) {
                if (k + 2 < total_bk) issue(k + 2, ar0, wr0);
                compute(0, 0);
                if (k + 2 < total_bk) wait_vmcnt<A_LOAD_ITERS + W_LOAD_ITERS>(); else wait_vmcnt<0>();
                store_w(1, wr1); __syncthreads(); store_a(0, ar1); __syncthreads(); compute(0, 1);
                if (k + 2 < total_bk) { wait_vmcnt<0>(); store_w(0, wr0); __syncthreads(); store_a(0, ar0); __syncthreads(); compute(0, 0); }
            } else compute(0, 0);
        }
    }

    int32_t* s_red = reinterpret_cast<int32_t*>(&s.w[0][0]);
    constexpr int TILE_PER_PASS = (WARPS_K * BM * BN * 4 <= sizeof(s.w)) ? M_TILES : 1;
    constexpr int SLICE_ROWS = (TILE_PER_PASS == M_TILES) ? BM : 16;
    // For a single epilogue pass all split-K reads have retired at the
    // activation barrier. In the sliced case reserve the unused tail of W LDS.
    uint16_t* local_values = reinterpret_cast<uint16_t*>(s.w) +
        (TILE_PER_PASS == M_TILES ? 0 : WARPS_K * SLICE_ROWS * BN * 2);
    static_assert(TILE_PER_PASS == M_TILES ||
        WARPS_K * SLICE_ROWS * BN * 4 + BM * BN <= sizeof(s.w));
    #pragma unroll
    for (int mt_base = 0; mt_base < M_TILES; mt_base += TILE_PER_PASS) {
        __syncthreads();
        #pragma unroll
        for (int mt_off = 0; mt_off < TILE_PER_PASS; ++mt_off) {
            int mt = mt_base + mt_off;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                int ln = nt * 16 + lane_id;
                int mr = (WARPS_M > 1 ? (wm * 16) : (mt_off * 16)) + kgrp;
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    s_red[(wk * SLICE_ROWS + mr + r * 4) * BN + ln] = acc[mt][nt][r];
            }
        }
        __syncthreads();
        uint16_t* s_out = reinterpret_cast<uint16_t*>(&s.a[0][0]);
        for (int idx = tid; idx < SLICE_ROWS * BN; idx += BLK_TH) {
            int mr = idx / BN, ln = idx - mr * BN;
            int m_local = (TILE_PER_PASS == M_TILES ? 0 : mt_base * 16) + mr;
            int n_col = cta_n0 + ln;
            if (m_local < valid_m && n_col < N) {
                int32_t tot = 0;
                #pragma unroll
                for (int w = 0; w < WARPS_K; ++w) tot += s_red[(w * SLICE_ROWS + mr) * BN + ln];
                float b_val = load_bias_f32(Bias, bias_kind, n_col);
                s_out[mr * BN + ln] = f32_to_bf16_u16(
                    static_cast<float>(tot) * SA_m[m_local] * SW[n_col] + b_val);
            }
        }
        __syncthreads();
        for (int idx=tid; idx<SLICE_ROWS*(BN/2); idx+=BLK_TH) {
            const int mr=idx/(BN/2), col=idx%(BN/2);
            const int r=cta_m0+mt_base*16+mr;
            if(r<M) {
                const float g=fminf(fp(s_out[mr*BN+col]),10.f);
                const float u=fminf(10.f,fmaxf(-10.f,fp(s_out[mr*BN+col+BN/2])));
                const float si=fp(f32_to_bf16_u16(g/(1.f+__builtin_amdgcn_exp2f(-g*1.4426950408889634f))));
                local_values[(mt_base*16+mr)*(BN/2)+col]=f32_to_bf16_u16(si*u);
            }
        }
    }
    __syncthreads();
    const int waves=BLK_TH/64;
    auto* maxima=reinterpret_cast<float*>(scratch);
    for(int row=wid;row<M;row+=waves) {
        const float v=lane<BN/2 ? fp(local_values[row*(BN/2)+lane]) : 0.f;
        float mx=fmaxf(1.e-10f,fabsf(v));
        for(int d=32;d;d/=2) mx=fmaxf(mx,__shfl_xor(mx,d));
        if(lane==0) maxima[row*gridDim.x+blockIdx.x]=mx;
    }
    cooperative_groups::this_grid().sync();
    for(int row=wid;row<M;row+=waves) {
        float mx=0.f;
        for(int col=lane;col<gridDim.x;col+=64)
            mx=fmaxf(mx,maxima[row*gridDim.x+col]);
        for(int d=32;d;d/=2) mx=fmaxf(mx,__shfl_xor(mx,d));
        if(blockIdx.x==0 && lane==0) scales[row]=mx/127.f;
        if(lane<BN/2)
            q[row*H+cta_n0/2+lane]=static_cast<int8_t>(nearbyintf(
                fp(local_values[row*(BN/2)+lane])*(127.f/mx)));
    }
}
} // namespace
extern "C" int launch(hipStream_t s,const int8_t* a,const int8_t* w,const float* sa,const float* sw,
                      uint16_t* tmp,int8_t* q,float* scales,int m,int mode) {
    const void* bias=nullptr;
    int bias_kind=0;
    void* args[]={&a,&w,&sa,&sw,&bias,&bias_kind,&tmp,&q,&scales,&m};
    // 48 columns/CTA -> 96 CTAs. LDS occupancy permits a cooperative grid up
    // to two CTAs/CU on the 16-row specialization; use 80 columns otherwise.
    bool narrow = mode==3;
    void* fn;
    if(narrow) {
        fn = m<=16 ? reinterpret_cast<void*>(packed_ck<1,3,1,4,true,true>) :
             m<=32 ? reinterpret_cast<void*>(packed_ck<2,3,1,4,true,false>) :
                     reinterpret_cast<void*>(packed_ck<3,3,1,4,true,false>);
    } else {
        fn = m<=16 ? reinterpret_cast<void*>(packed_ck<1,6,1,4,true,false>) :
             m<=32 ? reinterpret_cast<void*>(packed_ck<2,6,1,4,true,false>) :
                     reinterpret_cast<void*>(packed_ck<3,6,1,4,true,false>);
    }
    if(mode==6) {
        if (m>32) return hipErrorInvalidValue;
        fn = m<=16 ? reinterpret_cast<void*>(packed_ck_lds<1,3,1,4,true,false>) :
                     reinterpret_cast<void*>(packed_ck_lds<2,3,1,4,true,false>);
        return hipLaunchCooperativeKernel(fn,96,256,args,0,s);
    }
    if(mode==5) {
        fn = m<=16 ? reinterpret_cast<void*>(packed_ck_lds<1,6,1,4,true,false>) :
             m<=32 ? reinterpret_cast<void*>(packed_ck_lds<2,6,1,4,true,false>) :
                     reinterpret_cast<void*>(packed_ck_lds<3,6,1,4,true,false>);
    }
    return hipLaunchCooperativeKernel(fn,narrow?96:48,256,args,0,s);
}
