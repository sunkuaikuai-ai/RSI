#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <vector>

using u32x4 = uint32_t __attribute__((ext_vector_type(4)));

template <int UNROLL, int CACHE_MODE>
__global__ void hbm_read_bw_kernel(const u32x4* __restrict__ ptr, uint64_t n_vec4, uint32_t* __restrict__ sink) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    uint32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;

    u32x4 rsrc;
    uint64_t base = reinterpret_cast<uint64_t>(ptr);
    rsrc[0] = static_cast<uint32_t>(base);
    rsrc[1] = static_cast<uint32_t>(base >> 32) + 0x00800000u;
    rsrc[2] = 0x80000000u;
    rsrc[3] = 0x00020000u;

    uint64_t idx = tid;
    uint64_t step = stride;
    while (idx + (UNROLL - 1) * step < n_vec4) {
        u32x4 v[UNROLL];
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            uint64_t off_bytes = (idx + u * step) * 16ULL;
            if constexpr (CACHE_MODE == 0) {
                v[u] = ptr[idx + u * step];
            } else if constexpr (CACHE_MODE == 1) {
                // buffer_load_dwordx4 default
                uint32_t v_off = static_cast<uint32_t>(off_bytes);
                asm volatile("buffer_load_dwordx4 %0, %1, %2, 0 offen offset:0\n"
                             : "=v"(v[u]) : "v"(v_off), "s"(rsrc) : "memory");
            } else if constexpr (CACHE_MODE == 2) {
                // buffer_load_dwordx4 slc
                uint32_t v_off = static_cast<uint32_t>(off_bytes);
                asm volatile("buffer_load_dwordx4 %0, %1, %2, 0 offen offset:0 slc\n"
                             : "=v"(v[u]) : "v"(v_off), "s"(rsrc) : "memory");
            } else if constexpr (CACHE_MODE == 3) {
                // buffer_load_dwordx4 glc slc
                uint32_t v_off = static_cast<uint32_t>(off_bytes);
                asm volatile("buffer_load_dwordx4 %0, %1, %2, 0 offen offset:0 glc slc\n"
                             : "=v"(v[u]) : "v"(v_off), "s"(rsrc) : "memory");
            }
        }
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            acc0 ^= v[u][0];
            acc1 ^= v[u][1];
            acc2 ^= v[u][2];
            acc3 ^= v[u][3];
        }
        idx += UNROLL * step;
    }
    if ((acc0 ^ acc1 ^ acc2 ^ acc3) == 0xdeadbeefu) {
        sink[blockIdx.x] = acc0;
    }
}

template <int UNROLL, int CACHE_MODE>
void bench(const char* label, const u32x4* d_buf, uint64_t n_vec4, uint32_t* d_sink, int blocks, int threads) {
    hipEvent_t s, e;
    hipEventCreate(&s);
    hipEventCreate(&e);
    for (int i = 0; i < 5; ++i)
        hbm_read_bw_kernel<UNROLL, CACHE_MODE><<<blocks, threads>>>(d_buf, n_vec4, d_sink);
    hipDeviceSynchronize();
    int iters = 30;
    hipEventRecord(s);
    for (int i = 0; i < iters; ++i)
        hbm_read_bw_kernel<UNROLL, CACHE_MODE><<<blocks, threads>>>(d_buf, n_vec4, d_sink);
    hipEventRecord(e);
    hipEventSynchronize(e);
    float ms = 0;
    hipEventElapsedTime(&ms, s, e);
    double us = ms * 1000.0 / iters;
    double gb = (double)n_vec4 * 16.0 / 1e9;
    double bw = gb / (us * 1e-6);
    printf("%-28s blocks=%4d threads=%4d | %7.2f us | %7.1f GB/s\n", label, blocks, threads, us, bw);
    hipEventDestroy(s);
    hipEventDestroy(e);
}

int main() {
    uint64_t bytes = 566231040ULL; // exact W13 weight bytes (566.23 MB)
    bytes = (bytes / 16) * 16;
    uint64_t n_vec4 = bytes / 16;
    u32x4* d_buf = nullptr;
    uint32_t* d_sink = nullptr;
    hipMalloc(&d_buf, bytes);
    hipMalloc(&d_sink, 4096 * sizeof(uint32_t));
    hipMemset(d_buf, 1, bytes);
    hipDeviceSynchronize();
    printf("Buffer size: %.2f MB (exact W13 weight size)\n", bytes / 1e6);

    for (int threads : {256, 512}) {
        for (int mult : {2, 4, 8, 16, 32}) {
            int blocks = 64 * mult;
            bench<4, 0>("global_u4", d_buf, n_vec4, d_sink, blocks, threads);
        }
    }
    for (int mult : {4, 8, 16}) {
        int blocks = 64 * mult;
        bench<4, 1>("buf_u4_default", d_buf, n_vec4, d_sink, blocks, 256);
        bench<4, 2>("buf_u4_slc", d_buf, n_vec4, d_sink, blocks, 256);
        bench<4, 3>("buf_u4_glc_slc", d_buf, n_vec4, d_sink, blocks, 256);
        bench<8, 1>("buf_u8_default", d_buf, n_vec4, d_sink, blocks, 256);
        bench<8, 2>("buf_u8_slc", d_buf, n_vec4, d_sink, blocks, 256);
    }
    hipFree(d_buf);
    hipFree(d_sink);
    return 0;
}
