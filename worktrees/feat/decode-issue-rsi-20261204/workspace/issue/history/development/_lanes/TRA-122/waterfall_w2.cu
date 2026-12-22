#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>

template <typename T, int N>
using vec_t = __attribute__((__vector_size__(N * sizeof(T)))) T;
using u32x4 = vec_t<uint32_t, 4>;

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

template <int WARPS, int N_LOOP, bool SLC, bool LINEAR>
__global__ void w2_wf_kernel(const int8_t* __restrict__ B, uint32_t* __restrict__ sink, int E, int N, int K) {
    uint32_t acc = 0;
    if constexpr (LINEAR) {
        const uint64_t n_vec4 = (uint64_t)E * N * (K >> 1) / 16ULL;
        u32x4 rsrc = make_rsrc_u(B);
        uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
        uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
        for (uint64_t idx = tid; idx + 3 * stride < n_vec4; idx += 4 * stride) {
            u32x4 v0, v1, v2, v3;
            bload<SLC>(v0, rsrc, 0, (int)((idx + 0 * stride) * 16));
            bload<SLC>(v1, rsrc, 0, (int)((idx + 1 * stride) * 16));
            bload<SLC>(v2, rsrc, 0, (int)((idx + 2 * stride) * 16));
            bload<SLC>(v3, rsrc, 0, (int)((idx + 3 * stride) * 16));
            acc ^= v0[0] ^ v1[0] ^ v2[0] ^ v3[0];
        }
        if (acc == 0xdeadbeefu) sink[blockIdx.x] = acc;
        return;
    }
    const int warp_id = __builtin_hcu_readfirstlane(threadIdx.x >> 6);
    const int lane_id = threadIdx.x & 63;
    const int row_id  = lane_id & 15;
    const int col_id  = lane_id >> 4;
    const int BLOCK_N = WARPS * 32;
    const int n_blocks = N / (BLOCK_N * N_LOOP);
    const int total_tasks = E * n_blocks;
    const int k_steps = K >> 6; // 36
    const int k_stride_b = 32 * N;
    const int n_stride_b = BLOCK_N * 32;
    const int v_off_b = warp_id * 1024 + row_id * 16 + col_id * 256;

    for (int task = blockIdx.x; task < total_tasks; task += gridDim.x) {
        int e = __builtin_hcu_readfirstlane(task / n_blocks);
        int bidy = __builtin_hcu_readfirstlane(task - e * n_blocks);
        const uint64_t b_base = (uint64_t)N * (K >> 1) * e + (uint64_t)bidy * 32 * BLOCK_N * N_LOOP;
        const u32x4 rsrc_b = make_rsrc_u(B + b_base);
        int off = 0;
        if constexpr (N_LOOP == 1) {
            u32x4 b0, b1, b2, b3;
            bload<SLC>(b0, rsrc_b, off, v_off_b); off += k_stride_b;
            bload<SLC>(b1, rsrc_b, off, v_off_b); off += k_stride_b;
            bload<SLC>(b2, rsrc_b, off, v_off_b); off += k_stride_b;
            bload<SLC>(b3, rsrc_b, off, v_off_b); off += k_stride_b;
            #pragma unroll 1
            for (int k = 0; k < k_steps - 4; k += 4) {
                WVM(3); acc ^= b0[0]; bload<SLC>(b0, rsrc_b, off, v_off_b); off += k_stride_b;
                WVM(3); acc ^= b1[0]; bload<SLC>(b1, rsrc_b, off, v_off_b); off += k_stride_b;
                WVM(3); acc ^= b2[0]; bload<SLC>(b2, rsrc_b, off, v_off_b); off += k_stride_b;
                WVM(3); acc ^= b3[0]; bload<SLC>(b3, rsrc_b, off, v_off_b); off += k_stride_b;
            }
            WVM(0); acc ^= b0[0] ^ b1[0] ^ b2[0] ^ b3[0];
        } else if constexpr (N_LOOP == 2) {
            u32x4 b00, b01, b10, b11;
            bload<SLC>(b00, rsrc_b, off, v_off_b);
            bload<SLC>(b01, rsrc_b, off + n_stride_b, v_off_b); off += k_stride_b;
            bload<SLC>(b10, rsrc_b, off, v_off_b);
            bload<SLC>(b11, rsrc_b, off + n_stride_b, v_off_b); off += k_stride_b;
            #pragma unroll 1
            for (int k = 0; k < k_steps - 2; k += 2) {
                WVM(2); acc ^= b00[0] ^ b01[0];
                bload<SLC>(b00, rsrc_b, off, v_off_b);
                bload<SLC>(b01, rsrc_b, off + n_stride_b, v_off_b); off += k_stride_b;
                WVM(2); acc ^= b10[0] ^ b11[0];
                bload<SLC>(b10, rsrc_b, off, v_off_b);
                bload<SLC>(b11, rsrc_b, off + n_stride_b, v_off_b); off += k_stride_b;
            }
            WVM(0); acc ^= b00[0] ^ b01[0] ^ b10[0] ^ b11[0];
        } else if constexpr (N_LOOP == 4) {
            u32x4 a[4], b[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) bload<SLC>(a[i], rsrc_b, off + i * n_stride_b, v_off_b);
            off += k_stride_b;
            #pragma unroll
            for (int i = 0; i < 4; ++i) bload<SLC>(b[i], rsrc_b, off + i * n_stride_b, v_off_b);
            off += k_stride_b;
            #pragma unroll 1
            for (int k = 0; k < k_steps - 2; k += 2) {
                WVM(4); acc ^= a[0][0] ^ a[1][0] ^ a[2][0] ^ a[3][0];
                #pragma unroll
                for (int i = 0; i < 4; ++i) bload<SLC>(a[i], rsrc_b, off + i * n_stride_b, v_off_b);
                off += k_stride_b;
                WVM(4); acc ^= b[0][0] ^ b[1][0] ^ b[2][0] ^ b[3][0];
                #pragma unroll
                for (int i = 0; i < 4; ++i) bload<SLC>(b[i], rsrc_b, off + i * n_stride_b, v_off_b);
                off += k_stride_b;
            }
            WVM(0); acc ^= a[0][0] ^ b[0][0];
        }
    }
    if (acc == 0xdeadbeefu) sink[blockIdx.x] = acc;
}

template <int W, int NL, bool SLC, bool LIN>
void run(const char* name, int8_t* dB, uint32_t* dS, int E, int N, int K, int blk) {
    hipEvent_t s, e; hipEventCreate(&s); hipEventCreate(&e);
    for (int i = 0; i < 5; ++i) w2_wf_kernel<W, NL, SLC, LIN><<<blk, W*64>>>(dB, dS, E, N, K);
    hipDeviceSynchronize();
    int it = 40;
    hipEventRecord(s);
    for (int i = 0; i < it; ++i) w2_wf_kernel<W, NL, SLC, LIN><<<blk, W*64>>>(dB, dS, E, N, K);
    hipEventRecord(e); hipEventSynchronize(e);
    float ms = 0; hipEventElapsedTime(&ms, s, e);
    double us = ms * 1000.0 / it;
    double gb = (double)E * N * (K / 2) / 1e9;
    printf("%-28s blk=%4d w=%2d | %6.2f us | %7.1f GB/s\n", name, blk, W, us, gb / (us * 1e-6));
    hipEventDestroy(s); hipEventDestroy(e);
}

int main() {
    int E = 48, N = 5120, K = 2304;
    uint64_t bytes = (uint64_t)E * N * (K / 2);
    int8_t* dB; uint32_t* dS;
    hipMalloc(&dB, bytes); hipMalloc(&dS, 4096*4);
    hipMemset(dB, 1, bytes); hipDeviceSynchronize();
    printf("=== W2 WATERFALL (E=48, N=5120, K=2304, %.2f MB) ===\n", bytes / 1e6);
    run<4, 1, true,  true >("LINEAR_4W_SLC", dB, dS, E, N, K, 256);
    run<4, 1, false, true >("LINEAR_4W_nSL", dB, dS, E, N, K, 256);
    for (int b : {192, 256, 384, 512, 960}) {
        run<4, 2, true,  false>("4W_NL2_SLC", dB, dS, E, N, K, b);
        run<4, 2, false, false>("4W_NL2_nSL", dB, dS, E, N, K, b);
    }
    for (int b : {128, 192, 256, 384, 960}) {
        run<8, 1, true,  false>("8W_NL1_SLC", dB, dS, E, N, K, b);
        run<8, 1, false, false>("8W_NL1_nSL", dB, dS, E, N, K, b);
    }
    for (int b : {128, 192, 256, 480}) {
        run<8, 2, true,  false>("8W_NL2_SLC", dB, dS, E, N, K, b);
        run<4, 4, true,  false>("4W_NL4_SLC", dB, dS, E, N, K, b);
    }
    for (int b : {64, 128, 240, 480}) {
        run<16, 1, true,  false>("16W_NL1_SLC", dB, dS, E, N, K, b);
        run<16, 2, true,  false>("16W_NL2_SLC", dB, dS, E, N, K, b);
    }
    hipFree(dB); hipFree(dS);
    return 0;
}
