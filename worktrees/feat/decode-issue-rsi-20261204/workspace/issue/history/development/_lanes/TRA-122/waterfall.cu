#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdio>
#include <cstdint>
#include <vector>

template <typename T, int N>
using vec_t = __attribute__((__vector_size__(N * sizeof(T)))) T;
using i32x4 = vec_t<int32_t, 4>;
using u32x4 = vec_t<uint32_t, 4>;
using i8x8  = vec_t<int8_t, 8>;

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
__device__ __forceinline__ void bload(u32x4& dst, u32x4 rsrc, int s_off, int v_off) {
    if constexpr (SLC) {
        asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0 slc\n"
                     : "=v"(dst) : "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
    } else {
        asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0\n"
                     : "=v"(dst) : "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
    }
}

#define WVM(X) do { __builtin_hcu_sched_barrier(0); asm volatile("s_waitcnt vmcnt(" #X ")\n\t" ::: "memory"); __builtin_hcu_sched_barrier(0); } while(0)

// Waterfall modes:
//   0: B-only (exact W13 N32 tiled access pattern, N_LOOP=2, 2-stage)
//   1: B-only (N_LOOP=4, 2-stage)
//   2: B-only (N_LOOP=2, PAIRED gate+up stride +73728B!)
//   3: B + Direct-A (all4, no MFMA)
//   4: B + Direct-A + unpack + MFMA (all4, no epilogue)
//   5: B-only (N_LOOP=2, 4-stage = 8 in-flight loads!)
//   6: B-only LINEAR over same 566MB (control = 2138 GB/s)
//   7: B-only EXPERT-INTERLEAVED (task = n * E + e instead of e * N_blk + n)
template <int MODE, bool SLC, int WARPS>
__global__ void __launch_bounds__(WARPS * 64, 4)
waterfall_kernel(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ B,
    uint32_t* __restrict__ sink,
    int E, int M_pad, int N, int K, int valid_m)
{
    const int warp_id = __builtin_hcu_readfirstlane(threadIdx.x >> 6);
    const int lane_id = threadIdx.x & 63;
    const int row_id  = lane_id & 15;
    const int col_id  = lane_id >> 4;
    const int BLOCK_N = WARPS * 32;
    const int k_steps = K >> 6;
    const int k_stride_b = 32 * N;
    const int v_off_b = warp_id * 1024 + row_id * 16 + col_id * 256;

    constexpr int N_LOOP = (MODE == 1) ? 4 : 2;
    const int n_blocks = N / (BLOCK_N * N_LOOP);
    const int total_tasks = E * n_blocks;
    const int n_stride_b = (MODE == 2) ? ((N >> 1) * 32) : (BLOCK_N * 32);

    uint32_t acc = 0;
    i32x4 C00 = {0,0,0,0}, C01 = {0,0,0,0}, C10 = {0,0,0,0}, C11 = {0,0,0,0};

    if constexpr (MODE == 6) {
        // Linear read of exact same 566.23MB
        const uint64_t n_vec4 = (uint64_t)E * N * (K >> 1) / 16ULL;
        const u32x4* p = reinterpret_cast<const u32x4*>(B);
        u32x4 rsrc = make_rsrc_u(B);
        uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
        uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
        for (uint64_t idx = tid; idx + 3 * stride < n_vec4; idx += 4 * stride) {
            u32x4 v0, v1, v2, v3;
            bload<SLC>(v0, rsrc, 0, (int)((idx + 0 * stride) * 16));
            bload<SLC>(v1, rsrc, 0, (int)((idx + 1 * stride) * 16));
            bload<SLC>(v2, rsrc, 0, (int)((idx + 2 * stride) * 16));
            bload<SLC>(v3, rsrc, 0, (int)((idx + 3 * stride) * 16));
            WVM(0);
            acc ^= v0[0] ^ v1[0] ^ v2[0] ^ v3[0];
        }
        if (acc == 0xdeadbeefu) sink[blockIdx.x] = acc;
        return;
    }

    for (int task = blockIdx.x; task < total_tasks; task += gridDim.x) {
        int e, bidy;
        if constexpr (MODE == 7) {
            bidy = __builtin_hcu_readfirstlane(task / E);
            e    = __builtin_hcu_readfirstlane(task - bidy * E);
        } else {
            e    = __builtin_hcu_readfirstlane(task / n_blocks);
            bidy = __builtin_hcu_readfirstlane(task - e * n_blocks);
        }
        const uint64_t b_base = (uint64_t)N * (K >> 1) * e
                              + (MODE == 2 ? (uint64_t)bidy * 32 * BLOCK_N : (uint64_t)bidy * 32 * BLOCK_N * N_LOOP);
        const u32x4 rsrc_b = make_rsrc_u(B + b_base);
        const u32x4 rsrc_b_up = make_rsrc_u(B + b_base + n_stride_b);
        const u32x4 rsrc_a = make_rsrc_u(A + (uint64_t)e * M_pad * K);
        int r_safe = (row_id < valid_m) ? row_id : 0;
        int v_off_a = r_safe * K + col_id * 16;

        if constexpr (MODE == 0 || MODE == 2 || MODE == 7) {
            u32x4 b00, b01, b10, b11;
            int off = 0;
            bload<SLC>(b00, rsrc_b, off, v_off_b);
            bload<SLC>(b01, (MODE == 2 ? rsrc_b_up : rsrc_b), (MODE == 2 ? off : off + n_stride_b), v_off_b);
            off += k_stride_b;
            bload<SLC>(b10, rsrc_b, off, v_off_b);
            bload<SLC>(b11, (MODE == 2 ? rsrc_b_up : rsrc_b), (MODE == 2 ? off : off + n_stride_b), v_off_b);
            off += k_stride_b;
            #pragma unroll 1
            for (int k = 0; k < k_steps - 2; k += 2) {
                WVM(2);
                acc ^= b00[0] ^ b01[0];
                bload<SLC>(b00, rsrc_b, off, v_off_b);
                bload<SLC>(b01, (MODE == 2 ? rsrc_b_up : rsrc_b), (MODE == 2 ? off : off + n_stride_b), v_off_b);
                off += k_stride_b;
                WVM(2);
                acc ^= b10[0] ^ b11[0];
                bload<SLC>(b10, rsrc_b, off, v_off_b);
                bload<SLC>(b11, (MODE == 2 ? rsrc_b_up : rsrc_b), (MODE == 2 ? off : off + n_stride_b), v_off_b);
                off += k_stride_b;
            }
            WVM(0);
            acc ^= b00[0] ^ b01[0] ^ b10[0] ^ b11[0];
        } else if constexpr (MODE == 1) {
            u32x4 b0, b1, b2, b3, c0, c1, c2, c3;
            int off = 0;
            bload<SLC>(b0, rsrc_b, off + 0*n_stride_b, v_off_b);
            bload<SLC>(b1, rsrc_b, off + 1*n_stride_b, v_off_b);
            bload<SLC>(b2, rsrc_b, off + 2*n_stride_b, v_off_b);
            bload<SLC>(b3, rsrc_b, off + 3*n_stride_b, v_off_b);
            off += k_stride_b;
            bload<SLC>(c0, rsrc_b, off + 0*n_stride_b, v_off_b);
            bload<SLC>(c1, rsrc_b, off + 1*n_stride_b, v_off_b);
            bload<SLC>(c2, rsrc_b, off + 2*n_stride_b, v_off_b);
            bload<SLC>(c3, rsrc_b, off + 3*n_stride_b, v_off_b);
            off += k_stride_b;
            #pragma unroll 1
            for (int k = 0; k < k_steps - 2; k += 2) {
                WVM(4);
                acc ^= b0[0] ^ b1[0] ^ b2[0] ^ b3[0];
                bload<SLC>(b0, rsrc_b, off + 0*n_stride_b, v_off_b);
                bload<SLC>(b1, rsrc_b, off + 1*n_stride_b, v_off_b);
                bload<SLC>(b2, rsrc_b, off + 2*n_stride_b, v_off_b);
                bload<SLC>(b3, rsrc_b, off + 3*n_stride_b, v_off_b);
                off += k_stride_b;
                WVM(4);
                acc ^= c0[0] ^ c1[0] ^ c2[0] ^ c3[0];
                bload<SLC>(c0, rsrc_b, off + 0*n_stride_b, v_off_b);
                bload<SLC>(c1, rsrc_b, off + 1*n_stride_b, v_off_b);
                bload<SLC>(c2, rsrc_b, off + 2*n_stride_b, v_off_b);
                bload<SLC>(c3, rsrc_b, off + 3*n_stride_b, v_off_b);
                off += k_stride_b;
            }
            WVM(0);
            acc ^= b0[0] ^ b1[0] ^ b2[0] ^ b3[0] ^ c0[0] ^ c1[0] ^ c2[0] ^ c3[0];
        } else if constexpr (MODE == 3 || MODE == 4) {
            u32x4 b00, b01, b10, b11, a0, a1;
            int bo = 0, ao = 0;
            bload<SLC>(b00, rsrc_b, bo, v_off_b);
            bload<SLC>(b01, rsrc_b, bo + n_stride_b, v_off_b); bo += k_stride_b;
            bload<false>(a0, rsrc_a, ao, v_off_a); ao += 64;
            bload<SLC>(b10, rsrc_b, bo, v_off_b);
            bload<SLC>(b11, rsrc_b, bo + n_stride_b, v_off_b); bo += k_stride_b;
            bload<false>(a1, rsrc_a, ao, v_off_a); ao += 64;
            auto do_mm = [&](const u32x4& a, const u32x4& b0, const u32x4& b1) __attribute__((always_inline)) {
                if constexpr (MODE == 3) {
                    acc ^= a[0] ^ b0[0] ^ b1[0];
                } else {
                    union { uint32_t u[2]; i8x8 v; } av0, av1, bv;
                    av0.u[0] = a[0]; av0.u[1] = a[1];
                    av1.u[0] = a[2]; av1.u[1] = a[3];
                    bv.u[0] = b0[0]&0xf0f0f0f0u; bv.u[1] = (b0[0]<<4)&0xf0f0f0f0u; C00 = __builtin_hcu_mmac_i32_16x16x32_i8(av0.v, bv.v, C00);
                    bv.u[0] = b0[1]&0xf0f0f0f0u; bv.u[1] = (b0[1]<<4)&0xf0f0f0f0u; C00 = __builtin_hcu_mmac_i32_16x16x32_i8(av1.v, bv.v, C00);
                    bv.u[0] = b0[2]&0xf0f0f0f0u; bv.u[1] = (b0[2]<<4)&0xf0f0f0f0u; C01 = __builtin_hcu_mmac_i32_16x16x32_i8(av0.v, bv.v, C01);
                    bv.u[0] = b0[3]&0xf0f0f0f0u; bv.u[1] = (b0[3]<<4)&0xf0f0f0f0u; C01 = __builtin_hcu_mmac_i32_16x16x32_i8(av1.v, bv.v, C01);
                    bv.u[0] = b1[0]&0xf0f0f0f0u; bv.u[1] = (b1[0]<<4)&0xf0f0f0f0u; C10 = __builtin_hcu_mmac_i32_16x16x32_i8(av0.v, bv.v, C10);
                    bv.u[0] = b1[1]&0xf0f0f0f0u; bv.u[1] = (b1[1]<<4)&0xf0f0f0f0u; C10 = __builtin_hcu_mmac_i32_16x16x32_i8(av1.v, bv.v, C10);
                    bv.u[0] = b1[2]&0xf0f0f0f0u; bv.u[1] = (b1[2]<<4)&0xf0f0f0f0u; C11 = __builtin_hcu_mmac_i32_16x16x32_i8(av0.v, bv.v, C11);
                    bv.u[0] = b1[3]&0xf0f0f0f0u; bv.u[1] = (b1[3]<<4)&0xf0f0f0f0u; C11 = __builtin_hcu_mmac_i32_16x16x32_i8(av1.v, bv.v, C11);
                }
            };
            #pragma unroll 1
            for (int k = 0; k < k_steps - 2; k += 2) {
                WVM(3); do_mm(a0, b00, b01);
                bload<SLC>(b00, rsrc_b, bo, v_off_b);
                bload<SLC>(b01, rsrc_b, bo + n_stride_b, v_off_b); bo += k_stride_b;
                bload<false>(a0, rsrc_a, ao, v_off_a); ao += 64;
                WVM(3); do_mm(a1, b10, b11);
                bload<SLC>(b10, rsrc_b, bo, v_off_b);
                bload<SLC>(b11, rsrc_b, bo + n_stride_b, v_off_b); bo += k_stride_b;
                bload<false>(a1, rsrc_a, ao, v_off_a); ao += 64;
            }
            WVM(0); do_mm(a0, b00, b01); do_mm(a1, b10, b11);
            acc ^= C00[0] ^ C01[0] ^ C10[0] ^ C11[0];
        } else if constexpr (MODE == 5) {
            u32x4 b[4][2];
            int off = 0;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                bload<SLC>(b[p][0], rsrc_b, off, v_off_b);
                bload<SLC>(b[p][1], rsrc_b, off + n_stride_b, v_off_b);
                off += k_stride_b;
            }
            #pragma unroll 1
            for (int k = 0; k < k_steps - 4; k += 4) {
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    WVM(6);
                    acc ^= b[p][0][0] ^ b[p][1][0];
                    bload<SLC>(b[p][0], rsrc_b, off, v_off_b);
                    bload<SLC>(b[p][1], rsrc_b, off + n_stride_b, v_off_b);
                    off += k_stride_b;
                }
            }
            WVM(0);
            #pragma unroll
            for (int p = 0; p < 4; ++p) acc ^= b[p][0][0] ^ b[p][1][0];
        }
    }
    if (acc == 0xdeadbeefu) sink[blockIdx.x] = acc;
}

template <int MODE, bool SLC, int WARPS>
void run_case(const char* name, int8_t* dA, int8_t* dB, uint32_t* dS, int E, int M, int N, int K, int vm, int blocks) {
    hipEvent_t s, e; hipEventCreate(&s); hipEventCreate(&e);
    for (int i = 0; i < 5; ++i) waterfall_kernel<MODE, SLC, WARPS><<<blocks, WARPS*64>>>(dA, dB, dS, E, M, N, K, vm);
    hipDeviceSynchronize();
    int it = 30;
    hipEventRecord(s);
    for (int i = 0; i < it; ++i) waterfall_kernel<MODE, SLC, WARPS><<<blocks, WARPS*64>>>(dA, dB, dS, E, M, N, K, vm);
    hipEventRecord(e); hipEventSynchronize(e);
    float ms = 0; hipEventElapsedTime(&ms, s, e);
    double us = ms * 1000.0 / it;
    double gb = (double)E * N * (K / 2) / 1e9;
    printf("%-34s blk=%3d w=%d | %6.2f us | %7.1f GB/s\n", name, blocks, WARPS, us, gb / (us * 1e-6));
    hipEventDestroy(s); hipEventDestroy(e);
}

int main() {
    int E = 48, M = 2048, N = 4608, K = 5120;
    uint64_t a_bytes = (uint64_t)E * M * K;
    uint64_t b_bytes = (uint64_t)E * N * (K / 2);
    int8_t *dA, *dB; uint32_t *dS;
    hipMalloc(&dA, a_bytes); hipMalloc(&dB, b_bytes); hipMalloc(&dS, 4096*4);
    hipMemset(dA, 1, a_bytes); hipMemset(dB, 1, b_bytes);
    hipDeviceSynchronize();
    printf("=== W13 WATERFALL (E=48, N=4608, K=5120, %.2f MB) ===\n", b_bytes / 1e6);
    run_case<6, true, 4>("M6: linear_ctrl SLC", dA, dB, dS, E, M, N, K, 4, 256);
    for (int blk : {192, 256, 384, 512, 864}) {
        run_case<0, true,  4>("M0: B-only NL2 SLC", dA, dB, dS, E, M, N, K, 4, blk);
        run_case<0, false, 4>("M0: B-only NL2 nSL", dA, dB, dS, E, M, N, K, 4, blk);
    }
    for (int blk : {192, 256, 384, 432}) {
        run_case<1, true,  4>("M1: B-only NL4 SLC", dA, dB, dS, E, M, N, K, 4, blk);
        run_case<1, false, 4>("M1: B-only NL4 nSL", dA, dB, dS, E, M, N, K, 4, blk);
    }
    for (int blk : {128, 192, 256, 432}) {
        run_case<0, true,  8>("M0: B-only 8W NL2 SLC", dA, dB, dS, E, M, N, K, 4, blk);
        run_case<0, false, 8>("M0: B-only 8W NL2 nSL", dA, dB, dS, E, M, N, K, 4, blk);
    }
    for (int blk : {256, 384, 864}) {
        run_case<2, true,  4>("M2: B-only PAIRED(+73KB) SLC", dA, dB, dS, E, M, N, K, 4, blk);
        run_case<2, false, 4>("M2: B-only PAIRED(+73KB) nSL", dA, dB, dS, E, M, N, K, 4, blk);
        run_case<5, true,  4>("M5: B-only NL2 4-stage SLC", dA, dB, dS, E, M, N, K, 4, blk);
        run_case<7, true,  4>("M7: B-only N-major SLC", dA, dB, dS, E, M, N, K, 4, blk);
        run_case<3, false, 4>("M3: B+DirectA(all4) noMFMA", dA, dB, dS, E, M, N, K, 4, blk);
        run_case<4, false, 4>("M4: B+DirectA(all4)+MFMA", dA, dB, dS, E, M, N, K, 4, blk);
    }
    hipFree(dA); hipFree(dB); hipFree(dS);
    return 0;
}
