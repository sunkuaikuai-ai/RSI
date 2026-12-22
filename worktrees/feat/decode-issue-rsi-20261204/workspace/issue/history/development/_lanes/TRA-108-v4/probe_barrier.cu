#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>

__global__ void k_noop(int* p) {
    if (blockIdx.x == 0 && threadIdx.x == 0 && p == nullptr) *p = 0;
}

__global__ void k_fence_sys(int* p) {
    if (threadIdx.x == 0) {
        __threadfence_system();
    }
    __syncthreads();
}

__global__ void k_atomic_barrier(int* ctr, int num_blocks) {
    if (threadIdx.x == 0) {
        int prev = __hip_atomic_fetch_add(ctr, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (prev + 1 < num_blocks) {
            while (__hip_atomic_load(ctr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < num_blocks) {
                __builtin_amdgcn_s_sleep(1);
            }
        }
    }
    __syncthreads();
}

__global__ void k_atomic_last_only(int* ctr, int num_blocks, int* out) {
    __shared__ int is_last;
    if (threadIdx.x == 0) {
        is_last = 0;
        __threadfence_system();
        int prev = __hip_atomic_fetch_add(ctr, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (prev == num_blocks - 1) is_last = 1;
    }
    __syncthreads();
    if (is_last && threadIdx.x < 8) {
        out[threadIdx.x] = 1;
    }
}

__global__ void k_reset(int* ctr) {
    if (blockIdx.x == 0 && threadIdx.x == 0) *ctr = 0;
}

template <typename Fn>
float bench(Fn fn, int* ctr, bool do_reset, int iters=200) {
    hipEvent_t s, e;
    hipEventCreate(&s); hipEventCreate(&e);
    for (int i = 0; i < 20; ++i) {
        if (do_reset) k_reset<<<1, 64>>>(ctr);
        fn();
    }
    hipDeviceSynchronize();
    float total = 0;
    for (int i = 0; i < iters; ++i) {
        if (do_reset) k_reset<<<1, 64>>>(ctr);
        hipEventRecord(s);
        fn();
        hipEventRecord(e);
        hipEventSynchronize(e);
        float ms = 0; hipEventElapsedTime(&ms, s, e);
        total += ms;
    }
    hipEventDestroy(s); hipEventDestroy(e);
    return (total * 1000.0f) / iters;
}

int main() {
    int *unc, *cached, *out;
    hipExtMallocWithFlags( (void**)&unc, 4096, hipDeviceMallocUncached);
    hipMalloc(&cached, 4096);
    hipExtMallocWithFlags( (void**)&out, 4096, hipDeviceMallocUncached);
    hipMemset(unc, 0, 4096);
    hipMemset(cached, 0, 4096);
    hipMemset(out, 0, 4096);
    printf("noop(768t): %.2f us\n", bench([&]{ k_noop<<<64, 768>>>(cached); }, cached, false));
    printf("fence_sys(64cta): %.2f us\n", bench([&]{ k_fence_sys<<<64, 768>>>(cached); }, cached, false));
    printf("atomic_barrier_uncached: %.2f us\n", bench([&]{ k_atomic_barrier<<<64, 768>>>(unc, 64); }, unc, true));
    printf("atomic_barrier_cached: %.2f us\n", bench([&]{ k_atomic_barrier<<<64, 768>>>(cached, 64); }, cached, true));
    printf("atomic_last_only_uncached: %.2f us\n", bench([&]{ k_atomic_last_only<<<64, 768>>>(unc, 64, out); }, unc, true));
    printf("atomic_last_only_cached: %.2f us\n", bench([&]{ k_atomic_last_only<<<64, 768>>>(cached, 64, out); }, cached, true));
    return 0;
}
