#pragma once
#include <hip/hip_runtime.h>

// Each graph call owns a separate zero-initialized state vector. Tickets are
// taken on admission, so no consumer can be admitted ahead of an unscheduled producer.
__device__ __forceinline__ unsigned next_task(unsigned* state) {
    __shared__ unsigned task;
    if (!threadIdx.x)
        task = __hip_atomic_fetch_add(state, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    return task;
}
__device__ __forceinline__ void publish_task(unsigned* count) {
    __syncthreads();
    if (!threadIdx.x)
        __hip_atomic_fetch_add(count, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ void wait_tasks(unsigned* count, unsigned target) {
    if (!threadIdx.x)
        while (__hip_atomic_load(count, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < target)
            __builtin_amdgcn_s_sleep(1);
    __syncthreads();
}
__device__ __forceinline__ void finish_task(unsigned* state, unsigned consumers) {
    __syncthreads();
    if (!threadIdx.x && __hip_atomic_fetch_add(state+3, 1u, __ATOMIC_ACQ_REL,
                                                __HIP_MEMORY_SCOPE_AGENT) + 1 == consumers)
        for (unsigned i=0; i<4; i++)
            __hip_atomic_store(state+i, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}
