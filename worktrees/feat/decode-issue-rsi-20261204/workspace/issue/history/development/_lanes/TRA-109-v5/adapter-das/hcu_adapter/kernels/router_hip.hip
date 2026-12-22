// SPDX-License-Identifier: Apache-2.0
// Native gfx938 HIP BF16->FP32 Split-K Router GEMM ([M, 5120] x [384, 5120]^T -> [M, 384] FP32).
// Engineered for low dual-stream contention against SharedGateUp/SharedDown on 64 CUs
// (BN=64 6 N-blocks for high A reuse + s_setprio 3 + multi-CTA 1-warp reduction, 0 VGPR spills).

#include <hip/hip_runtime.h>
#include <cstdint>

template <typename T, int N>
using vec_t = __attribute__((__vector_size__(N * sizeof(T)))) T;
using u32x4 = vec_t<uint32_t, 4>;
using bf16x4 = vec_t<int16_t, 4>;
using f32x4 = vec_t<float, 4>;

#define HCU_MMAC_BF16(b, a, c) \
    __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts((b), (a), (c), false, false)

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

__device__ __forceinline__ int rd_nobc_128(int r, int c_orig, int sub8) {
    return r * 128 + (c_orig ^ (r & 7)) * 16 + (sub8 ^ (((r >> 3) & 1) * 8));
}

__device__ __forceinline__ int rd_nobc_256(int r, int c_orig, int sub8) {
    return r * 256 + (c_orig ^ (r & 7)) * 16 + (sub8 ^ ((((r >> 3) ^ (r & 1)) & 1) * 8));
}

__device__ __forceinline__ u32x4 swap64_if(u32x4 v, int flg) {
    return flg ? u32x4{v[2], v[3], v[0], v[1]} : v;
}

__device__ __forceinline__ void wait_vmcnt0() {
    asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
}

template <int M_TILES, int SPLIT_K, int BK_BF16, bool W_SLC, int MIN_WG>
__global__ __launch_bounds__(256, MIN_WG)
void router_s1_k(
    const int16_t* __restrict__ A,
    const int16_t* __restrict__ W,
    float* __restrict__ Partials,
    int M, int N, int K
) {
    asm volatile("s_setprio 3\n\t");
    constexpr int BM = M_TILES * 16;
    constexpr int BN = 64;
    constexpr int BLK_TH = 256;
    constexpr int BK_BYTES = BK_BF16 * 2;
    constexpr int TH_PER_ROW = BK_BYTES / 16;
    constexpr int W_ROWS_PER_ITER = BLK_TH / TH_PER_ROW;
    constexpr int W_LOAD_ITERS = BN / W_ROWS_PER_ITER;
    constexpr int A_LOAD_ITERS = (BM + W_ROWS_PER_ITER - 1) / W_ROWS_PER_ITER;

    const int tid = threadIdx.x;
    const int wn = __builtin_hcu_readfirstlane(tid >> 6);
    const int lane = tid & 63, lane_id = lane & 15, kgrp = lane >> 4;
    const int nb = blockIdx.x, sk = blockIdx.y, m_blk = blockIdx.z;
    const int cta_n0 = nb * BN;
    const int cta_m0 = m_blk * BM;
    if (cta_m0 >= M) return;
    const int valid_m = min(BM, M - cta_m0);

    const int bk_per_sk = (K / BK_BF16) / SPLIT_K;
    const int k_start_b = sk * bk_per_sk * BK_BYTES;
    const int stride_k_b = K * 2;

    __shared__ struct {
        alignas(16) int8_t w[2][BN * BK_BYTES];
        alignas(16) int8_t a[2][BM * BK_BYTES];
    } s;

    const int16_t* A_m = A + static_cast<int64_t>(cta_m0) * K;
    const u32x4 rsrc_a = make_rsrc_bound(A_m, static_cast<uint32_t>(valid_m) * stride_k_b);
    const u32x4 rsrc_w = make_rsrc_bound(W + static_cast<int64_t>(cta_n0) * K, static_cast<uint32_t>(BN) * stride_k_b);

    const int r_lane = tid / TH_PER_ROW, c_lane = tid % TH_PER_ROW;
    const int row_k_step = W_ROWS_PER_ITER * stride_k_b;
    const int voff0 = r_lane * stride_k_b + c_lane * 16;
    const int sub8 = (kgrp & 1) * 8;

    auto wr_off = [&](int i) __attribute__((always_inline)) -> int {
        int r = r_lane + i * W_ROWS_PER_ITER;
        if constexpr (BK_BYTES == 128) return r * 128 + (c_lane ^ (r & 7)) * 16;
        else return r * 256 + (c_lane >> 3) * 128 + ((c_lane & 7) ^ (r & 7)) * 16;
    };
    auto wr_flg = [&](int i) __attribute__((always_inline)) -> int {
        int r = r_lane + i * W_ROWS_PER_ITER;
        if constexpr (BK_BYTES == 128) return (r >> 3) & 1;
        else return ((r >> 3) ^ (r & 1)) & 1;
    };

    f32x4 acc[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) acc[mt] = {0.0f, 0.0f, 0.0f, 0.0f};

    u32x4 ar[A_LOAD_ITERS], wr[W_LOAD_ITERS];
    auto issue = [&](int s_k) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) {
            if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM)
                ar[i] = bload_x4<false>(rsrc_a, s_k + i * row_k_step, voff0);
        }
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i)
            wr[i] = bload_x4<W_SLC>(rsrc_w, s_k + i * row_k_step, voff0);
    };
    auto store = [&](int buf) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) {
            if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM)
                *reinterpret_cast<u32x4*>(&s.a[buf][wr_off(i)]) = swap64_if(ar[i], wr_flg(i));
        }
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i)
            *reinterpret_cast<u32x4*>(&s.w[buf][wr_off(i)]) = swap64_if(wr[i], wr_flg(i));
    };
    auto comp = [&](int buf) __attribute__((always_inline)) {
        constexpr int NH = (BK_BYTES == 128) ? 1 : 2;
        #pragma unroll
        for (int h = 0; h < NH; ++h) {
            #pragma unroll
            for (int g = 0; g < 2; ++g) {
                bf16x4 af[M_TILES][2], wf[2];
                #pragma unroll
                for (int k0 = 0; k0 < 2; ++k0) {
                    int c_orig = ((g * 2 + k0) << 1) + (kgrp >> 1);
                    int abase = (BK_BYTES == 128) ? rd_nobc_128(lane_id, c_orig, sub8) : (rd_nobc_256(lane_id, c_orig, sub8) + h * 128);
                    int wbase = (BK_BYTES == 128) ? rd_nobc_128(wn * 16 + lane_id, c_orig, sub8) : (rd_nobc_256(wn * 16 + lane_id, c_orig, sub8) + h * 128);
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt)
                        af[mt][k0] = *reinterpret_cast<const bf16x4*>(&s.a[buf][abase + mt * 16 * BK_BYTES]);
                    wf[k0] = *reinterpret_cast<const bf16x4*>(&s.w[buf][wbase]);
                }
                #pragma unroll
                for (int k0 = 0; k0 < 2; ++k0)
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt)
                        acc[mt] = HCU_MMAC_BF16(wf[k0], af[mt][k0], acc[mt]);
            }
        }
    };

    issue(k_start_b);
    wait_vmcnt0();
    store(0);
    __syncthreads();
    int buf = 0;
    for (int k_i = 1; k_i < bk_per_sk; ++k_i) {
        issue(k_start_b + k_i * BK_BYTES);
        comp(buf);
        wait_vmcnt0();
        store(buf ^ 1);
        __syncthreads();
        buf ^= 1;
    }
    comp(buf);

    float* P_base = Partials + (static_cast<int64_t>(sk) * M + cta_m0) * N + cta_n0;
    const int ln = wn * 16 + lane_id;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int m_local = mt * 16 + kgrp + r * 4;
            if (m_local < valid_m)
                P_base[static_cast<int64_t>(m_local) * N + ln] = acc[mt][r];
        }
    }
}

template <int SPLIT_K>
__global__ __launch_bounds__(64)
void router_reduce_64w_k(const float* __restrict__ Partials, float* __restrict__ Out, int M) {
    asm volatile("s_setprio 3\n\t");
    const int m = blockIdx.x, n = blockIdx.y * 64 + threadIdx.x;
    const int64_t plane = static_cast<int64_t>(M) * 384;
    const int64_t off = static_cast<int64_t>(m) * 384 + n;
    float sum = 0.0f;
    #pragma unroll
    for (int s = 0; s < SPLIT_K; ++s)
        sum += Partials[static_cast<int64_t>(s) * plane + off];
    Out[off] = sum;
}

extern "C" int hcu_router_project(
    hipStream_t s,
    const void* A, const void* W, void* Partials, void* Out, int M
) {
    if (M <= 0 || M > 256) return -1;
    const int N = 384, K = 5120;
    if (M <= 16) {
        hipLaunchKernelGGL((router_s1_k<1, 16, 64, false, 2>), dim3(6, 16, 1), dim3(256), 0, s,
                           (const int16_t*)A, (const int16_t*)W, (float*)Partials, M, N, K);
        hipLaunchKernelGGL((router_reduce_64w_k<16>), dim3(M, 6), dim3(64), 0, s,
                           (const float*)Partials, (float*)Out, M);
    } else if (M <= 24) {
        hipLaunchKernelGGL((router_s1_k<2, 16, 64, false, 2>), dim3(6, 16, 1), dim3(256), 0, s,
                           (const int16_t*)A, (const int16_t*)W, (float*)Partials, M, N, K);
        hipLaunchKernelGGL((router_reduce_64w_k<16>), dim3(M, 6), dim3(64), 0, s,
                           (const float*)Partials, (float*)Out, M);
    } else if (M <= 32) {
        hipLaunchKernelGGL((router_s1_k<2, 8, 128, true, 1>), dim3(6, 8, 1), dim3(256), 0, s,
                           (const int16_t*)A, (const int16_t*)W, (float*)Partials, M, N, K);
        hipLaunchKernelGGL((router_reduce_64w_k<8>), dim3(M, 6), dim3(64), 0, s,
                           (const float*)Partials, (float*)Out, M);
    } else if (M <= 48) {
        hipLaunchKernelGGL((router_s1_k<3, 10, 128, true, 1>), dim3(6, 10, 1), dim3(256), 0, s,
                           (const int16_t*)A, (const int16_t*)W, (float*)Partials, M, N, K);
        hipLaunchKernelGGL((router_reduce_64w_k<10>), dim3(M, 6), dim3(64), 0, s,
                           (const float*)Partials, (float*)Out, M);
    } else {
        int m_blks = (M + 31) / 32;
        hipLaunchKernelGGL((router_s1_k<2, 10, 128, true, 1>), dim3(6, 10, m_blks), dim3(256), 0, s,
                           (const int16_t*)A, (const int16_t*)W, (float*)Partials, M, N, K);
        hipLaunchKernelGGL((router_reduce_64w_k<10>), dim3(M, 6), dim3(64), 0, s,
                           (const float*)Partials, (float*)Out, M);
    }
    return 0;
}
