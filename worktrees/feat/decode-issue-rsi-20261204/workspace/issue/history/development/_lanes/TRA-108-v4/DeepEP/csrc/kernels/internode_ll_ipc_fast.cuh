#pragma once

#include "configs.cuh"
#include "exception.cuh"
#include "launch.cuh"
#include "utils.cuh"

namespace deep_ep {
namespace internode_ll {

typedef int v4i32_t __attribute__((ext_vector_type(4), aligned(16)));
#if defined(__HIP_PLATFORM_AMD__) && defined(__clang__)
using g_v4_ptr = v4i32_t __attribute__((address_space(1)))*;
using g_cv4_ptr = const v4i32_t __attribute__((address_space(1)))*;
#else
using g_v4_ptr = v4i32_t*;
using g_cv4_ptr = const v4i32_t*;
#endif

__device__ __forceinline__ g_v4_ptr to_global_v4_ptr(uint64_t addr) {
    return reinterpret_cast<g_v4_ptr>(static_cast<uintptr_t>(addr));
}

__device__ __forceinline__ g_v4_ptr to_global_v4_ptr(void* ptr) {
    return reinterpret_cast<g_v4_ptr>(reinterpret_cast<uintptr_t>(ptr));
}

__device__ __forceinline__ g_cv4_ptr to_global_cv4_ptr(const void* ptr) {
    return reinterpret_cast<g_cv4_ptr>(reinterpret_cast<uintptr_t>(ptr));
}

__device__ __forceinline__ int4 ld_global_nc_int4(g_cv4_ptr base, size_t idx) {
    v4i32_t vec = __builtin_nontemporal_load(base + idx);
    int4 res;
    __builtin_memcpy(&res, &vec, sizeof(res));
    return res;
}

__device__ __forceinline__ int4 ld_global_direct_int4(g_cv4_ptr base, size_t idx) {
    v4i32_t vec = *(base + idx);
    int4 res;
    __builtin_memcpy(&res, &vec, sizeof(res));
    return res;
}

__device__ __forceinline__ void st_global_int4(g_v4_ptr base, size_t idx, int4 val) {
    v4i32_t vec;
    __builtin_memcpy(&vec, &val, sizeof(vec));
    base[idx] = vec;
}

template <bool kFence = true>
__device__ __forceinline__ void ipc_fast_grid_barrier(int* global_counter, int num_blocks) {
    __syncthreads();
    if constexpr (kFence) {
        __threadfence();
    }
    if (threadIdx.x == 0) {
        int prev = __hip_atomic_fetch_add(global_counter, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (prev + 1 < num_blocks) {
            while (__hip_atomic_load(global_counter, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < num_blocks) {
                __builtin_amdgcn_s_sleep(1);
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void ipc_fast_clean_next_buffer(
    int64_t* next_clean, int num_next_clean_int,
    int* next_global_atomic_counter, int* next_cached_atomic_counter,
    int thread_id, int num_threads) {
    // Vectorize 16B zero stores across all threads in cleaning CTA when 16B aligned.
    if ((reinterpret_cast<uintptr_t>(next_clean) & 15ULL) == 0ULL) {
        const int num_int4 = num_next_clean_int >> 1;
        auto* next_clean_int4 = to_global_v4_ptr(next_clean);
        const int4 zero_int4{0, 0, 0, 0};
        for (int i = thread_id; i < num_int4; i += num_threads) {
            st_global_int4(next_clean_int4, i, zero_int4);
        }
        if ((num_next_clean_int & 1) and thread_id == 0) {
            next_clean[num_next_clean_int - 1] = 0;
        }
    } else {
        for (int i = thread_id; i < num_next_clean_int; i += num_threads) {
            next_clean[i] = 0;
        }
    }
    if (thread_id == 0) {
        if (next_global_atomic_counter != nullptr) {
            *next_global_atomic_counter = 0;
            *(next_global_atomic_counter + 2) = 0;
            *(next_global_atomic_counter + 4) = 0;
            *(next_global_atomic_counter + 6) = 0;
        }
        if (next_cached_atomic_counter != nullptr) {
            *next_cached_atomic_counter = 0;
            *(next_cached_atomic_counter + 2) = 0;
            *(next_cached_atomic_counter + 4) = 0;
            *(next_cached_atomic_counter + 6) = 0;
        }
    }
}

template <int kNumThreads, int kNumWarps, int kHidden, int kQuantType>
__device__ __forceinline__ void dispatch_send_ipc_fast_body(
    int* packed_recv_count,
    void* rdma_recv_x, int64_t* rdma_recv_count,
    const void* x, const int64_t* topk_idx,
    int* atomic_counter_per_expert,
    int64_t* next_clean, int num_next_clean_int,
    int* next_global_atomic_counter, int* next_cached_atomic_counter,
    int* curr_send_barrier,
    void** nvl_buffer_ptrs, void* rdma_buffer_ptr,
    int num_tokens, int num_max_dispatch_tokens_per_rank,
    int num_topk, int num_experts, int rank, int num_ranks,
    bool fp8_round_scale) {

    constexpr bool kUseQuant8Bit = kQuantType > 0;
    constexpr int kNumElemsPerInt4 = sizeof(int4) / sizeof(hip_bfloat16);
    constexpr int kHiddenBf16Int4 = kHidden / kNumElemsPerInt4;
    constexpr size_t kHiddenBytes = kHidden * (kUseQuant8Bit ? sizeof(int8_t) : sizeof(hip_bfloat16));
    constexpr size_t kNumBytesPerMsg = sizeof(int4) +
        (kUseQuant8Bit ? (kHidden + 4 * sizeof(float)) : (kHidden * sizeof(hip_bfloat16)));
    EP_STATIC_ASSERT(kNumBytesPerMsg % sizeof(int4) == 0, "Invalid message size");
    constexpr int kNumInt4PerMsg = static_cast<int>(kNumBytesPerMsg / sizeof(int4));
    constexpr int kVecPerThread = (kHiddenBf16Int4 + kNumThreads - 1) / kNumThreads;
    constexpr int kMaxTopK = 16;

    const int sm_id = static_cast<int>(blockIdx.x);
    const int num_sms = static_cast<int>(gridDim.x);
    const int thread_id = static_cast<int>(threadIdx.x);
    const int warp_id = thread_id / kWarpSize;
    const int lane_id = get_lane_id();
    const int num_local_experts = num_experts / num_ranks;

    const size_t recv_data_offset = reinterpret_cast<const uint8_t*>(rdma_recv_x) -
                                    reinterpret_cast<const uint8_t*>(rdma_buffer_ptr);
    const size_t recv_count_offset = reinterpret_cast<const uint8_t*>(rdma_recv_count) -
                                     reinterpret_cast<const uint8_t*>(rdma_buffer_ptr);

    __shared__ uint64_t s_peer_recv_data[NUM_MAX_NVL_PEERS];
    __shared__ uint64_t s_peer_recv_count[NUM_MAX_NVL_PEERS];
    if (thread_id < num_ranks) {
        uint64_t base = reinterpret_cast<uint64_t>(nvl_buffer_ptrs[thread_id]);
        s_peer_recv_data[thread_id] = base + recv_data_offset;
        s_peer_recv_count[thread_id] = base + recv_count_offset;
    }

    // Stage next-buffer cleanup and packed_recv_count reset in the last CTA (often has 0 or fewer tokens).
    if (sm_id == num_sms - 1) {
        ipc_fast_clean_next_buffer(
            next_clean, num_next_clean_int,
            next_global_atomic_counter, next_cached_atomic_counter,
            thread_id, kNumThreads);
        for (int e = thread_id; e < num_local_experts; e += kNumThreads) {
            packed_recv_count[e] = 0;
        }
    }

    // Message staging in LDS: [int4 header] + [int8/bf16 payload] + [optional 16B scale tail].
    __shared__ int4 s_msg_int4[kNumInt4PerMsg];
    __shared__ float s_warp_amax[kNumWarps];
    __shared__ int s_dst_expert[kMaxTopK];
    __shared__ int s_dst_slot[kMaxTopK];
    __syncthreads();

    auto* s_msg_payload = reinterpret_cast<uint8_t*>(s_msg_int4) + sizeof(int4);
    auto* s_msg_scales = reinterpret_cast<float*>(s_msg_payload + kHiddenBytes);

    // 1. Quantize & P2P-send tokens. When M*2 <= num_sms, split each token's topk routes
    // across 2 CTAs to saturate all 64 CUs and double warps_per_topk (4 warps/route at topk=6).
    const int chunks_per_token = (num_tokens > 0 and num_tokens * 2 <= num_sms and num_topk >= 2) ? 2 : 1;
    const int total_work = num_tokens * chunks_per_token;
    const int active_ctas = min(num_sms, total_work);
    const int k_half = (num_topk + 1) >> 1;

    for (int work_idx = sm_id; work_idx < total_work; work_idx += num_sms) {
        const int token_idx = (chunks_per_token == 2) ? (work_idx >> 1) : work_idx;
        const int half = (chunks_per_token == 2) ? (work_idx & 1) : 0;
        const int k_begin = half * k_half;
        const int num_topk_local = (chunks_per_token == 2)
            ? max(0, min(num_topk, k_begin + k_half) - k_begin)
            : num_topk;
        if (num_topk_local == 0)
            continue;

        const auto* x_int4 = reinterpret_cast<const int4*>(x) + static_cast<size_t>(token_idx) * kHiddenBf16Int4;

        // Overlap slot allocation with input BF16 loads using topk threads in warp 11.
        if (warp_id == kNumWarps - 1 and lane_id < num_topk_local) {
            int expert = static_cast<int>(__ldg(topk_idx + token_idx * num_topk + k_begin + lane_id));
            s_dst_expert[lane_id] = expert;
            s_dst_slot[lane_id] = expert >= 0 ? atomicAdd(atomic_counter_per_expert + expert, 1) : -1;
        }
        if (thread_id == 0) {
            s_msg_int4[0] = int4{token_idx, 0, 0, 0};
            if constexpr (kUseQuant8Bit) {
                s_msg_int4[kNumInt4PerMsg - 1] = int4{0, 0, 0, 0};
            }
        }

        if constexpr (kUseQuant8Bit) {
            float fp32_vals[kVecPerThread][kNumElemsPerInt4];
            float local_amax = 0.0f;
            #pragma unroll
            for (int v = 0; v < kVecPerThread; ++v) {
                const int i = thread_id + v * kNumThreads;
                if (i < kHiddenBf16Int4) {
                    int4 raw = __ldg(x_int4 + i);
                    const auto* bf = reinterpret_cast<const hip_bfloat16*>(&raw);
                    #pragma unroll
                    for (int j = 0; j < kNumElemsPerInt4; ++j) {
                        float val = static_cast<float>(bf[j]);
                        fp32_vals[v][j] = val;
                        local_amax = fmaxf(local_amax, fabsf(val));
                    }
                }
            }
            float warp_amax = warp_reduce_max<kWarpSize>(local_amax);
            if (lane_id == 0)
                s_warp_amax[warp_id] = warp_amax;
            __syncthreads();

            float token_amax = 0.0f;
            constexpr int kActiveAmaxWarps = (kHiddenBf16Int4 < kNumThreads)
                ? ((kHiddenBf16Int4 + kWarpSize - 1) / kWarpSize)
                : kNumWarps;
            #pragma unroll
            for (int w = 0; w < kActiveAmaxWarps; ++w) {
                token_amax = fmaxf(token_amax, s_warp_amax[w]);
            }

            float scale, scale_inv;
            calculate_quant8bit_scales<kQuantType>(token_amax, scale, scale_inv, fp8_round_scale);
            if (thread_id == 0) {
                s_msg_scales[0] = scale_inv;
            }

            auto* s_q_int2 = reinterpret_cast<int2*>(s_msg_payload);
            #pragma unroll
            for (int v = 0; v < kVecPerThread; ++v) {
                const int i = thread_id + v * kNumThreads;
                if (i < kHiddenBf16Int4) {
                    int2 q_vec;
                    auto* int8_ptr = reinterpret_cast<int8_t*>(&q_vec);
                    #pragma unroll
                    for (int j = 0; j < kNumElemsPerInt4; ++j) {
                        int8_ptr[j] = static_cast<int8_t>(nearbyintf(fp32_vals[v][j] * scale));
                    }
                    s_q_int2[i] = q_vec;
                }
            }
        } else {
            auto* s_bf16_int4 = reinterpret_cast<int4*>(s_msg_payload);
            #pragma unroll
            for (int v = 0; v < kVecPerThread; ++v) {
                const int i = thread_id + v * kNumThreads;
                if (i < kHiddenBf16Int4) {
                    s_bf16_int4[i] = __ldg(x_int4 + i);
                }
            }
        }
        __syncthreads();

        // Cooperative all-warp P2P copy from LDS to peer rdma_recv_x using global-aperture stores.
        const int warps_per_topk = max(1, kNumWarps / num_topk_local);
        const int active_warps = min(kNumWarps, num_topk_local * warps_per_topk);
        if (num_topk_local <= kNumWarps) {
            if (warp_id < active_warps) {
                const int k = warp_id / warps_per_topk;
                const int sub = warp_id % warps_per_topk;
                const int dst_expert_idx = s_dst_expert[k];
                const int slot_idx = s_dst_slot[k];
                if (dst_expert_idx >= 0) {
                    const int dst_rank = dst_expert_idx / num_local_experts;
                    const int dst_expert_local_idx = dst_expert_idx % num_local_experts;
                    const size_t msg_offset =
                        (static_cast<size_t>(dst_expert_local_idx) * num_ranks * num_max_dispatch_tokens_per_rank +
                         static_cast<size_t>(rank) * num_max_dispatch_tokens_per_rank +
                         static_cast<size_t>(slot_idx)) * kNumBytesPerMsg;
                    auto* dst_g = to_global_v4_ptr(s_peer_recv_data[dst_rank] + msg_offset);
                    const int stride = warps_per_topk * kWarpSize;
                    const int tid = sub * kWarpSize + lane_id;
                    if (stride == 256 and kNumInt4PerMsg == 322) {
                        int4 m0 = s_msg_int4[tid];
                        int4 m1;
                        if (tid < 66)
                            m1 = s_msg_int4[tid + 256];
                        st_global_int4(dst_g, tid, m0);
                        if (tid < 66)
                            st_global_int4(dst_g, tid + 256, m1);
                    } else if (stride == 128 and kNumInt4PerMsg == 322) {
                        int4 m0 = s_msg_int4[tid];
                        int4 m1 = s_msg_int4[tid + 128];
                        int4 m2;
                        if (tid < 66)
                            m2 = s_msg_int4[tid + 256];
                        st_global_int4(dst_g, tid, m0);
                        st_global_int4(dst_g, tid + 128, m1);
                        if (tid < 66)
                            st_global_int4(dst_g, tid + 256, m2);
                    } else {
                        #pragma unroll 1
                        for (int i = tid; i < kNumInt4PerMsg; i += stride) {
                            st_global_int4(dst_g, i, s_msg_int4[i]);
                        }
                    }
                }
            }
        } else {
            #pragma unroll 1
            for (int k = warp_id; k < num_topk_local; k += kNumWarps) {
                const int dst_expert_idx = s_dst_expert[k];
                const int slot_idx = s_dst_slot[k];
                if (dst_expert_idx >= 0) {
                    const int dst_rank = dst_expert_idx / num_local_experts;
                    const int dst_expert_local_idx = dst_expert_idx % num_local_experts;
                    const size_t msg_offset =
                        (static_cast<size_t>(dst_expert_local_idx) * num_ranks * num_max_dispatch_tokens_per_rank +
                         static_cast<size_t>(rank) * num_max_dispatch_tokens_per_rank +
                         static_cast<size_t>(slot_idx)) * kNumBytesPerMsg;
                    auto* dst_g = to_global_v4_ptr(s_peer_recv_data[dst_rank] + msg_offset);
                    #pragma unroll 1
                    for (int i = lane_id; i < kNumInt4PerMsg; i += kWarpSize) {
                        st_global_int4(dst_g, i, s_msg_int4[i]);
                    }
                }
            }
        }
        if (work_idx + num_sms < total_work)
            __syncthreads();
    }

    // One system fence on writer CTAs + one L2-cached agent-scope barrier guarantees all P2P stores,
    // next_clean writes, packed_recv_count zeros, and atomic_counter_per_expert totals are ready.
    __syncthreads();
    if (thread_id == 0 and (sm_id == num_sms - 1 or sm_id < active_ctas)) {
        __threadfence_system();
    }
    ipc_fast_grid_barrier<false>(curr_send_barrier, num_sms);

    // 2. Read exact per-expert routed counts from atomic_counter_per_expert and publish peer rdma_recv_count.
    const int experts_per_cta = (num_experts + num_sms - 1) / num_sms;
    const int expert_begin = sm_id * experts_per_cta;
    const int expert_end = min(expert_begin + experts_per_cta, num_experts);
    const int num_cta_experts = max(0, expert_end - expert_begin);

    for (int e_off = thread_id; e_off < num_cta_experts; e_off += kNumThreads) {
        const int expert = expert_begin + e_off;
        const int dst_rank = expert / num_local_experts;
        const int dst_expert_local_idx = expert % num_local_experts;
        const int num_tokens_sent = __hip_atomic_load(
            atomic_counter_per_expert + expert, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);

        auto* peer_count_ptr = reinterpret_cast<int*>(
            reinterpret_cast<int64_t*>(s_peer_recv_count[dst_rank]) +
            dst_expert_local_idx * num_ranks + rank);
        st_release_sys_global(peer_count_ptr, -num_tokens_sent - 1);

        if (num_tokens_sent != 0) {
            atomic_counter_per_expert[expert] = 0;
        }
    }
}

template <int kNumThreads, int kNumWarps, int kHidden, int kQuantType>
__device__ __forceinline__ void dispatch_recv_ipc_fast_body(
    void* packed_recv_x, void* packed_recv_x_scales,
    int* packed_recv_src_info, int64_t* packed_recv_layout_range,
    int* packed_recv_count,
    void* rdma_recv_x, int64_t* rdma_recv_count,
    int num_max_dispatch_tokens_per_rank,
    int num_experts, int num_ranks) {

    constexpr bool kUseQuant8Bit = kQuantType > 0;
    constexpr int kHiddenInt4 = static_cast<int>(
        kHidden * (kUseQuant8Bit ? sizeof(int8_t) : sizeof(hip_bfloat16)) / sizeof(int4));
    constexpr size_t kHiddenBytes = kHidden * (kUseQuant8Bit ? sizeof(int8_t) : sizeof(hip_bfloat16));
    constexpr size_t kNumBytesPerMsg = sizeof(int4) +
        (kUseQuant8Bit ? (kHidden + 4 * sizeof(float)) : (kHidden * sizeof(hip_bfloat16)));

    const int sm_id = static_cast<int>(blockIdx.x);
    const int num_sms = static_cast<int>(gridDim.x);
    const int thread_id = static_cast<int>(threadIdx.x);
    const int warp_id = thread_id / kWarpSize;
    const int lane_id = get_lane_id();
    const int num_local_experts = num_experts / num_ranks;

    const int experts_per_cta = (num_experts + num_sms - 1) / num_sms;
    const int expert_begin = sm_id * experts_per_cta;
    const int expert_end = min(expert_begin + experts_per_cta, num_experts);
    const int num_cta_experts = max(0, expert_end - expert_begin);
    if (num_cta_experts == 0)
        return;

    constexpr int kMaxExpertsPerCta = 64;
    __shared__ int s_num_recv[kMaxExpertsPerCta];
    __shared__ int s_begin_idx[kMaxExpertsPerCta];
    __shared__ uint16_t s_src_rank[kMaxExpertsPerCta];
    __shared__ uint16_t s_local_expert[kMaxExpertsPerCta];

    for (int e_off = thread_id; e_off < num_cta_experts; e_off += kNumThreads) {
        const int expert = expert_begin + e_off;
        const int src_rank = expert / num_local_experts;
        const int local_expert_idx = expert % num_local_experts;
        int num_recv_tokens = 0;
        while ((num_recv_tokens = ld_acquire_sys_global(
                    reinterpret_cast<const int*>(rdma_recv_count + local_expert_idx * num_ranks + src_rank))) == 0) {
            __builtin_amdgcn_s_sleep(1);
        }
        num_recv_tokens = -num_recv_tokens - 1;
        const int begin_idx = (num_recv_tokens > 0)
            ? atomicAdd(packed_recv_count + local_expert_idx, num_recv_tokens)
            : 0;
        s_num_recv[e_off] = num_recv_tokens;
        s_begin_idx[e_off] = begin_idx;
        s_src_rank[e_off] = static_cast<uint16_t>(src_rank);
        s_local_expert[e_off] = static_cast<uint16_t>(local_expert_idx);
        packed_recv_layout_range[local_expert_idx * num_ranks + src_rank] = pack2<int, int64_t>(num_recv_tokens, begin_idx);
    }
    __syncthreads();

    auto copy_recv_expert = [&](int e_off, int tid, int group_threads) {
        const int num_recv_tokens = s_num_recv[e_off];
        if (num_recv_tokens <= 0)
            return;
        const int src_rank = static_cast<int>(s_src_rank[e_off]);
        const int local_expert_idx = static_cast<int>(s_local_expert[e_off]);
        const int begin_idx = s_begin_idx[e_off];
        const size_t expert_slot_base =
            static_cast<size_t>(local_expert_idx) * num_ranks * num_max_dispatch_tokens_per_rank;
        const auto* rdma_recv_x_u8 = reinterpret_cast<const uint8_t*>(rdma_recv_x) +
            (expert_slot_base + static_cast<size_t>(src_rank) * num_max_dispatch_tokens_per_rank) * kNumBytesPerMsg;
        auto* recv_x_int4 = reinterpret_cast<int4*>(packed_recv_x) + expert_slot_base * kHiddenInt4;
        auto* recv_src_info = packed_recv_src_info + expert_slot_base;
        auto* recv_x_scales = static_cast<float*>(packed_recv_x_scales) + expert_slot_base;

        for (int i = 0; i < num_recv_tokens; ++i) {
            const auto* msg_u8 = rdma_recv_x_u8 + static_cast<size_t>(i) * kNumBytesPerMsg;
            auto src_g = to_global_cv4_ptr(msg_u8 + sizeof(int4));
            auto* dst_g = to_global_v4_ptr(recv_x_int4 + static_cast<size_t>(begin_idx + i) * kHiddenInt4);
            if (tid == 0) {
                recv_src_info[begin_idx + i] = ld_nc_global(reinterpret_cast<const int*>(msg_u8));
                if constexpr (kUseQuant8Bit) {
                    recv_x_scales[begin_idx + i] = ld_nc_global(
                        reinterpret_cast<const float*>(msg_u8 + sizeof(int4) + kHiddenBytes));
                }
            }
            if (group_threads == 256 and kHiddenInt4 == 320) {
                int4 v0 = ld_global_nc_int4(src_g, tid);
                int4 v1;
                if (tid < 64) v1 = ld_global_nc_int4(src_g, tid + 256);
                st_global_int4(dst_g, tid, v0);
                if (tid < 64) st_global_int4(dst_g, tid + 256, v1);
            } else if (group_threads == 128 and kHiddenInt4 == 320) {
                int4 v0 = ld_global_nc_int4(src_g, tid);
                int4 v1 = ld_global_nc_int4(src_g, tid + 128);
                int4 v2;
                if (tid < 64) v2 = ld_global_nc_int4(src_g, tid + 256);
                st_global_int4(dst_g, tid, v0);
                st_global_int4(dst_g, tid + 128, v1);
                if (tid < 64) st_global_int4(dst_g, tid + 256, v2);
            } else if (group_threads == 256 and kHiddenInt4 == 640) {
                int4 v0 = ld_global_nc_int4(src_g, tid);
                int4 v1 = ld_global_nc_int4(src_g, tid + 256);
                int4 v2;
                if (tid < 128) v2 = ld_global_nc_int4(src_g, tid + 512);
                st_global_int4(dst_g, tid, v0);
                st_global_int4(dst_g, tid + 256, v1);
                if (tid < 128) st_global_int4(dst_g, tid + 512, v2);
            } else if (group_threads == 384 and kHiddenInt4 == 640) {
                int4 v0 = ld_global_nc_int4(src_g, tid);
                int4 v1;
                if (tid < 256) v1 = ld_global_nc_int4(src_g, tid + 384);
                st_global_int4(dst_g, tid, v0);
                if (tid < 256) st_global_int4(dst_g, tid + 384, v1);
            } else {
                #pragma unroll 1
                for (int j = tid; j < kHiddenInt4; j += group_threads) {
                    st_global_int4(dst_g, j, ld_global_nc_int4(src_g, j));
                }
            }
        }
    };

    if (num_cta_experts <= 2 and kNumWarps == 4) {
        const int c0 = s_num_recv[0];
        const int c1 = (num_cta_experts == 2) ? s_num_recv[1] : 0;
        if (c0 == 0 and c1 == 0)
            return;
        if (c0 > 0 and c1 == 0) {
            copy_recv_expert(0, thread_id, 256);
        } else if (c0 == 0 and c1 > 0) {
            copy_recv_expert(1, thread_id, 256);
        } else {
            copy_recv_expert(warp_id >> 1, (warp_id & 1) * kWarpSize + lane_id, 128);
        }
    } else if (num_cta_experts == 6 and kNumWarps == 12) {
        copy_recv_expert(warp_id >> 1, (warp_id & 1) * kWarpSize + lane_id, 128);
    } else if (num_cta_experts <= kNumWarps) {
        const int warps_per_expert = max(1, kNumWarps / num_cta_experts);
        const int active_warps = min(kNumWarps, num_cta_experts * warps_per_expert);
        if (warp_id < active_warps) {
            const int e_off = warp_id / warps_per_expert;
            const int sub = warp_id % warps_per_expert;
            copy_recv_expert(e_off, sub * kWarpSize + lane_id, warps_per_expert * kWarpSize);
        }
    } else {
        #pragma unroll 1
        for (int e_off = warp_id; e_off < num_cta_experts; e_off += kNumWarps) {
            copy_recv_expert(e_off, lane_id, kWarpSize);
        }
    }
}

template <int kNumThreads, int kNumWarps, int kHidden, int kQuantType>
__global__ __launch_bounds__(kNumThreads, 1) void
dispatch_send_ipc_fast_kernel(
    int* packed_recv_count,
    void* rdma_recv_x, int64_t* rdma_recv_count,
    const void* x, const int64_t* topk_idx,
    int* atomic_counter_per_expert,
    int64_t* next_clean, int num_next_clean_int,
    int* next_global_atomic_counter, int* next_cached_atomic_counter,
    int* curr_send_barrier,
    void** nvl_buffer_ptrs, void* rdma_buffer_ptr,
    int num_tokens, int num_max_dispatch_tokens_per_rank,
    int num_topk, int num_experts, int rank, int num_ranks,
    bool fp8_round_scale) {
    dispatch_send_ipc_fast_body<kNumThreads, kNumWarps, kHidden, kQuantType>(
        packed_recv_count, rdma_recv_x, rdma_recv_count, x, topk_idx,
        atomic_counter_per_expert,
        next_clean, num_next_clean_int, next_global_atomic_counter, next_cached_atomic_counter,
        curr_send_barrier, nvl_buffer_ptrs, rdma_buffer_ptr, num_tokens, num_max_dispatch_tokens_per_rank,
        num_topk, num_experts, rank, num_ranks, fp8_round_scale);
}

template <int kNumThreads, int kNumWarps, int kHidden, int kQuantType, int kMinBlocks = 1>
__global__ __launch_bounds__(kNumThreads, kMinBlocks) void
dispatch_recv_ipc_fast_kernel(
    void* packed_recv_x, void* packed_recv_x_scales,
    int* packed_recv_src_info, int64_t* packed_recv_layout_range,
    int* packed_recv_count,
    void* rdma_recv_x, int64_t* rdma_recv_count,
    int num_max_dispatch_tokens_per_rank,
    int num_experts, int num_ranks) {
    dispatch_recv_ipc_fast_body<kNumThreads, kNumWarps, kHidden, kQuantType>(
        packed_recv_x, packed_recv_x_scales, packed_recv_src_info, packed_recv_layout_range,
        packed_recv_count, rdma_recv_x, rdma_recv_count,
        num_max_dispatch_tokens_per_rank, num_experts, num_ranks);
}

template <int kNumThreads, int kNumWarps, int kHidden, int kQuantType>
__global__ __launch_bounds__(kNumThreads, 1) void
dispatch_full_ipc_fast_kernel(
    void* packed_recv_x, void* packed_recv_x_scales,
    int* packed_recv_src_info, int64_t* packed_recv_layout_range,
    int* packed_recv_count,
    int* global_atomic_counter,
    void* rdma_recv_x, int64_t* rdma_recv_count,
    const void* x, const int64_t* topk_idx,
    int* atomic_counter_per_expert,
    int64_t* next_clean, int num_next_clean_int,
    int* next_global_atomic_counter, int* next_cached_atomic_counter,
    int* curr_send_barrier,
    void** nvl_buffer_ptrs, void* rdma_buffer_ptr,
    int num_tokens, int num_max_dispatch_tokens_per_rank,
    int num_topk, int num_experts, int rank, int num_ranks,
    bool fp8_round_scale) {
    dispatch_send_ipc_fast_body<kNumThreads, kNumWarps, kHidden, kQuantType>(
        packed_recv_count, rdma_recv_x, rdma_recv_count, x, topk_idx,
        atomic_counter_per_expert,
        next_clean, num_next_clean_int, next_global_atomic_counter, next_cached_atomic_counter,
        curr_send_barrier, nvl_buffer_ptrs, rdma_buffer_ptr, num_tokens, num_max_dispatch_tokens_per_rank,
        num_topk, num_experts, rank, num_ranks, fp8_round_scale);
    ipc_fast_grid_barrier<false>(global_atomic_counter, static_cast<int>(gridDim.x));
    dispatch_recv_ipc_fast_body<kNumThreads, kNumWarps, kHidden, kQuantType>(
        packed_recv_x, packed_recv_x_scales, packed_recv_src_info, packed_recv_layout_range,
        packed_recv_count, rdma_recv_x, rdma_recv_count,
        num_max_dispatch_tokens_per_rank, num_experts, num_ranks);
}

// ============================================================================
// Combine IPC Fast Path
// ============================================================================

template <int kNumThreads, int kNumWarps, int kHidden, bool kRankSignal, bool kFullKernel = false>
__device__ __forceinline__ void combine_send_ipc_fast_body(
    void* rdma_recv_x, int64_t* rdma_recv_flag,
    const void* x, const int* src_info, const int64_t* layout_range,
    int64_t* next_clean, int num_next_clean_int,
    int* next_global_atomic_counter, int* next_cached_atomic_counter,
    int* curr_clean_done, int* curr_combine_barrier,
    void** nvl_buffer_ptrs, void* rdma_buffer_ptr,
    int num_max_dispatch_tokens_per_rank, int num_experts, int rank, int num_ranks,
    int x_row_stride_int4) {

    constexpr int kNumElemsPerInt4 = sizeof(int4) / sizeof(hip_bfloat16);
    constexpr int kHiddenBf16Int4 = kHidden / kNumElemsPerInt4;
    constexpr int kNumDivisions = kHidden / QUANTIZATION_GROUPSIZE;
    constexpr size_t kNumMetaBytes = kNumDivisions * sizeof(__hip_bfloat162);
    constexpr size_t kNumBytesPerSlot = kHidden * sizeof(hip_bfloat16) + kNumMetaBytes;
    EP_STATIC_ASSERT(kNumBytesPerSlot % sizeof(int4) == 0, "Invalid vectorization");

    const int sm_id = static_cast<int>(blockIdx.x);
    const int num_sms = static_cast<int>(gridDim.x);
    const int thread_id = static_cast<int>(threadIdx.x);
    const int warp_id = thread_id / kWarpSize;
    const int lane_id = get_lane_id();
    const int num_local_experts = num_experts / num_ranks;

    const size_t recv_data_offset = reinterpret_cast<const uint8_t*>(rdma_recv_x) -
                                    reinterpret_cast<const uint8_t*>(rdma_buffer_ptr);
    const size_t recv_flag_offset = reinterpret_cast<const uint8_t*>(rdma_recv_flag) -
                                    reinterpret_cast<const uint8_t*>(rdma_buffer_ptr);

    __shared__ uint64_t s_peer_recv_data[NUM_MAX_NVL_PEERS];
    __shared__ uint64_t s_peer_recv_flag[NUM_MAX_NVL_PEERS];
    __shared__ int s_is_last_cta;

    if (thread_id < num_ranks) {
        uint64_t base = reinterpret_cast<uint64_t>(nvl_buffer_ptrs[thread_id]);
        s_peer_recv_data[thread_id] = base + recv_data_offset;
        s_peer_recv_flag[thread_id] = base + recv_flag_offset;
    }
    if constexpr (kRankSignal) {
        if (thread_id == 0) {
            s_is_last_cta = 0;
        }
    }

    // CTA 0 cleans next buffer signaling + resets ping-pong barrier/clean slots in parallel.
    if (sm_id == 0) {
        ipc_fast_clean_next_buffer(
            next_clean, num_next_clean_int,
            next_global_atomic_counter, next_cached_atomic_counter,
            thread_id, kNumThreads);
    }

    const int experts_per_cta = (num_experts + num_sms - 1) / num_sms;
    const int expert_begin = sm_id * experts_per_cta;
    const int expert_end = min(expert_begin + experts_per_cta, num_experts);
    const int num_cta_experts = max(0, expert_end - expert_begin);

    __shared__ int s_send_cnt[2];
    __shared__ int s_send_off[2];
    if (num_cta_experts <= 2 and kNumWarps == 4 and thread_id < num_cta_experts) {
        const int expert = expert_begin + thread_id;
        const int dst_rank = expert / num_local_experts;
        const int local_expert_idx = expert % num_local_experts;
        const int64_t layout = __ldg(layout_range + local_expert_idx * num_ranks + dst_rank);
        int off = 0, cnt = 0;
        unpack2(layout, cnt, off);
        s_send_cnt[thread_id] = cnt;
        s_send_off[thread_id] = off;
    }

    __syncthreads();

    if constexpr (!kRankSignal) {
        if (sm_id == 0 and thread_id == 0) {
            __threadfence_system();
            st_na_release(curr_clean_done, 1);
        }
    }

    auto copy_send_expert_vals = [&](int e_off, int offset, int num_tokens_to_send, int tid, int group_threads) {
        if (num_tokens_to_send <= 0)
            return;
        const int expert = expert_begin + e_off;
        const int dst_rank = expert / num_local_experts;
        const int local_expert_idx = expert % num_local_experts;
        const int global_expert_idx = rank * num_local_experts + local_expert_idx;
        const size_t expert_slot_base =
            static_cast<size_t>(local_expert_idx) * num_ranks * num_max_dispatch_tokens_per_rank;
        const auto* local_x = reinterpret_cast<const int4*>(x) + expert_slot_base * x_row_stride_int4;
        const auto* local_src_info = src_info + expert_slot_base;
        const uint64_t peer_recv_base = s_peer_recv_data[dst_rank] +
            static_cast<size_t>(global_expert_idx) * num_max_dispatch_tokens_per_rank * kNumBytesPerSlot;

        for (int tok = offset; tok < offset + num_tokens_to_send; ++tok) {
            auto src_g = to_global_cv4_ptr(local_x + static_cast<size_t>(tok) * x_row_stride_int4);
            const int src_idx = __ldg(local_src_info + tok);
            auto* dst_g = to_global_v4_ptr(peer_recv_base + static_cast<size_t>(src_idx) * kNumBytesPerSlot);
            if (group_threads == 256 and kHiddenBf16Int4 == 640) {
                int4 v0 = ld_global_direct_int4(src_g, tid);
                int4 v1 = ld_global_direct_int4(src_g, tid + 256);
                int4 v2;
                if (tid < 128) v2 = ld_global_direct_int4(src_g, tid + 512);
                st_global_int4(dst_g, tid, v0);
                st_global_int4(dst_g, tid + 256, v1);
                if (tid < 128) st_global_int4(dst_g, tid + 512, v2);
            } else if (group_threads == 128 and kHiddenBf16Int4 == 640) {
                int4 v0 = ld_global_direct_int4(src_g, tid);
                int4 v1 = ld_global_direct_int4(src_g, tid + 128);
                int4 v2 = ld_global_direct_int4(src_g, tid + 256);
                st_global_int4(dst_g, tid, v0);
                st_global_int4(dst_g, tid + 128, v1);
                int4 v3 = ld_global_direct_int4(src_g, tid + 384);
                int4 v4 = ld_global_direct_int4(src_g, tid + 512);
                st_global_int4(dst_g, tid + 256, v2);
                st_global_int4(dst_g, tid + 384, v3);
                st_global_int4(dst_g, tid + 512, v4);
            } else {
                #pragma unroll 1
                for (int i = tid; i < kHiddenBf16Int4; i += group_threads) {
                    st_global_int4(dst_g, i, ld_global_direct_int4(src_g, i));
                }
            }
        }
    };

    auto copy_send_expert = [&](int e_off, int tid, int group_threads) {
        const int expert = expert_begin + e_off;
        const int dst_rank = expert / num_local_experts;
        const int local_expert_idx = expert % num_local_experts;
        const int64_t layout = __ldg(layout_range + local_expert_idx * num_ranks + dst_rank);
        int offset = 0, num_tokens_to_send = 0;
        unpack2(layout, num_tokens_to_send, offset);
        copy_send_expert_vals(e_off, offset, num_tokens_to_send, tid, group_threads);
    };

    if (num_cta_experts <= 2 and kNumWarps == 4) {
        const int c0 = (num_cta_experts >= 1) ? s_send_cnt[0] : 0;
        const int c1 = (num_cta_experts == 2) ? s_send_cnt[1] : 0;
        if (c0 > 0 and c1 == 0) {
            copy_send_expert_vals(0, s_send_off[0], c0, thread_id, 256);
        } else if (c0 == 0 and c1 > 0) {
            copy_send_expert_vals(1, s_send_off[1], c1, thread_id, 256);
        } else if (c0 > 0 and c1 > 0) {
            const int e_off = warp_id >> 1;
            copy_send_expert_vals(e_off, s_send_off[e_off], (e_off == 0) ? c0 : c1, (warp_id & 1) * kWarpSize + lane_id, 128);
        }
    } else if (num_cta_experts == 6 and kNumWarps == 12) {
        copy_send_expert(warp_id >> 1, (warp_id & 1) * kWarpSize + lane_id, 128);
    } else if (num_cta_experts > 0) {
        if (num_cta_experts <= kNumWarps) {
            const int warps_per_expert = max(1, kNumWarps / num_cta_experts);
            const int active_warps = min(kNumWarps, num_cta_experts * warps_per_expert);
            if (warp_id < active_warps) {
                const int e_off = warp_id / warps_per_expert;
                const int sub = warp_id % warps_per_expert;
                copy_send_expert(e_off, sub * kWarpSize + lane_id, warps_per_expert * kWarpSize);
            }
        } else {
            #pragma unroll 1
            for (int e_off = warp_id; e_off < num_cta_experts; e_off += kNumWarps) {
                copy_send_expert(e_off, lane_id, kWarpSize);
            }
        }
    }

    // Wait for all token stores (and CTA 0's next_clean) to complete and flush to system scope.
    __syncthreads();
    if constexpr (kRankSignal) {
        if constexpr (kFullKernel) {
            if (thread_id == 0) {
                __threadfence_system();
            }
            ipc_fast_grid_barrier<false>(curr_combine_barrier, num_sms);
            if (sm_id == 0 and thread_id < num_ranks) {
                auto* flag_ptr = reinterpret_cast<int*>(
                    reinterpret_cast<int64_t*>(s_peer_recv_flag[thread_id]) + rank * num_local_experts);
                st_release_sys_global(flag_ptr, 1);
            }
        } else {
            if (thread_id == 0) {
                __threadfence_system();
                const int prev = __hip_atomic_fetch_add(
                    curr_combine_barrier, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                if (prev == num_sms - 1) {
                    s_is_last_cta = 1;
                }
            }
            __syncthreads();
            if (s_is_last_cta and thread_id < num_ranks) {
                auto* flag_ptr = reinterpret_cast<int*>(
                    reinterpret_cast<int64_t*>(s_peer_recv_flag[thread_id]) + rank * num_local_experts);
                st_release_sys_global(flag_ptr, 1);
            }
        }
    } else {
        if (thread_id == 0) {
            if (sm_id != 0) {
                while (ld_acquire_global(curr_clean_done) == 0) {
                    __builtin_amdgcn_s_sleep(1);
                }
            }
            __threadfence_system();
        }
        __syncthreads();

        // Publish peer rdma_recv_flag = 1 with system-scope release.
        for (int e_off = thread_id; e_off < num_cta_experts; e_off += kNumThreads) {
            const int expert = expert_begin + e_off;
            const int dst_rank = expert / num_local_experts;
            const int local_expert_idx = expert % num_local_experts;
            const int global_expert_idx = rank * num_local_experts + local_expert_idx;
            auto* flag_ptr = reinterpret_cast<int*>(
                reinterpret_cast<int64_t*>(s_peer_recv_flag[dst_rank]) + global_expert_idx);
            st_release_sys_global(flag_ptr, 1);
        }
    }
}

__device__ __forceinline__ float ipc_fast_bf16_u16_to_f32(uint16_t raw) {
    hip_bfloat16 b;
    __builtin_memcpy(&b, &raw, sizeof(raw));
    return static_cast<float>(b);
}

__device__ __forceinline__ uint32_t ipc_fast_f32x2_to_bf16x2(float f0, float f1) {
    hip_bfloat16 b0 = static_cast<hip_bfloat16>(f0);
    hip_bfloat16 b1 = static_cast<hip_bfloat16>(f1);
    uint16_t r0, r1;
    __builtin_memcpy(&r0, &b0, sizeof(r0));
    __builtin_memcpy(&r1, &b1, sizeof(r1));
    return static_cast<uint32_t>(r0) | (static_cast<uint32_t>(r1) << 16);
}

__device__ __forceinline__ void ipc_fast_accum_bf16_int4(float (&acc)[8], int4 v, float weight) {
    const uint32_t w0 = static_cast<uint32_t>(v.x);
    const uint32_t w1 = static_cast<uint32_t>(v.y);
    const uint32_t w2 = static_cast<uint32_t>(v.z);
    const uint32_t w3 = static_cast<uint32_t>(v.w);
    acc[0] += ipc_fast_bf16_u16_to_f32(static_cast<uint16_t>(w0 & 0xffffu)) * weight;
    acc[1] += ipc_fast_bf16_u16_to_f32(static_cast<uint16_t>(w0 >> 16)) * weight;
    acc[2] += ipc_fast_bf16_u16_to_f32(static_cast<uint16_t>(w1 & 0xffffu)) * weight;
    acc[3] += ipc_fast_bf16_u16_to_f32(static_cast<uint16_t>(w1 >> 16)) * weight;
    acc[4] += ipc_fast_bf16_u16_to_f32(static_cast<uint16_t>(w2 & 0xffffu)) * weight;
    acc[5] += ipc_fast_bf16_u16_to_f32(static_cast<uint16_t>(w2 >> 16)) * weight;
    acc[6] += ipc_fast_bf16_u16_to_f32(static_cast<uint16_t>(w3 & 0xffffu)) * weight;
    acc[7] += ipc_fast_bf16_u16_to_f32(static_cast<uint16_t>(w3 >> 16)) * weight;
}

template <int kNumWarps, int kHidden, int kFixedTopK, bool kWaitFlags, bool kRankSignalWait = false, bool kSkipSelfRank = false>
__device__ __forceinline__ void combine_recv_reduce_loop(
    void* combined_x,
    const void* rdma_recv_x, const int64_t* rdma_recv_flag,
    const int64_t* topk_idx, const float* topk_weights,
    int num_combined_tokens, int num_topk,
    int num_max_dispatch_tokens_per_rank, int num_local_experts, int rank, int num_ranks) {

    constexpr int kNumElemsPerInt4 = sizeof(int4) / sizeof(hip_bfloat16);
    constexpr int kHiddenBf16Int4 = kHidden / kNumElemsPerInt4;
    constexpr int kNumWarpChunks = kHiddenBf16Int4 / kWarpSize;
    constexpr int kNumDivisions = kHidden / QUANTIZATION_GROUPSIZE;
    constexpr size_t kNumMetaBytes = kNumDivisions * sizeof(__hip_bfloat162);
    constexpr size_t kNumBytesPerSlot = kHidden * sizeof(hip_bfloat16) + kNumMetaBytes;

    const int sm_id = static_cast<int>(blockIdx.x);
    const int num_sms = static_cast<int>(gridDim.x);
    const int warp_id = static_cast<int>(threadIdx.x) / kWarpSize;
    const int lane_id = get_lane_id();
    const uint32_t global_warp_id = static_cast<uint32_t>(sm_id * kNumWarps + warp_id);
    const uint32_t total_warps = static_cast<uint32_t>(num_sms * kNumWarps);
    const uint32_t num_tasks = static_cast<uint32_t>(num_combined_tokens) * static_cast<uint32_t>(kNumWarpChunks);
    if constexpr (kRankSignalWait) {
        if (global_warp_id >= num_tasks) {
            if (sm_id == 0 and warp_id == 0 and num_tasks == 0 and lane_id < num_ranks) {
                bool do_wait = true;
                if constexpr (kSkipSelfRank) {
                    if (lane_id == rank) do_wait = false;
                }
                if (do_wait) {
                    const int flag_slot = lane_id * num_local_experts;
                    while (ld_acquire_sys_global(reinterpret_cast<const int*>(rdma_recv_flag + flag_slot)) == 0) {
                        __builtin_amdgcn_s_sleep(1);
                    }
                }
            }
            return;
        }
        if (lane_id < num_ranks) {
            bool do_wait = true;
            if constexpr (kSkipSelfRank) {
                if (lane_id == rank) do_wait = false;
            }
            if (do_wait) {
                const int flag_slot = lane_id * num_local_experts;
                while (ld_acquire_sys_global(reinterpret_cast<const int*>(rdma_recv_flag + flag_slot)) == 0) {
                    __builtin_amdgcn_s_sleep(1);
                }
            }
        }
        syncwarp();
        asm volatile("" ::: "memory");
    }

    const auto* rdma_recv_u8 = reinterpret_cast<const uint8_t*>(rdma_recv_x);
    auto* combined_g = to_global_v4_ptr(combined_x);
    const size_t expert_stride_bytes = static_cast<size_t>(num_max_dispatch_tokens_per_rank) * kNumBytesPerSlot;

    for (uint32_t task_id = global_warp_id; task_id < num_tasks; task_id += total_warps) {
        const uint32_t token_idx = task_id / static_cast<uint32_t>(kNumWarpChunks);
        const uint32_t w_i = task_id - token_idx * static_cast<uint32_t>(kNumWarpChunks);
        const int chunk_byte_offset = static_cast<int>(w_i * kWarpSize + lane_id) * static_cast<int>(sizeof(int4));
        const auto* tok_u8 = reinterpret_cast<const uint8_t*>(
            rdma_recv_u8 + static_cast<size_t>(token_idx) * kNumBytesPerSlot + chunk_byte_offset);

        float acc[kNumElemsPerInt4] = {0.0f};
        if constexpr (kFixedTopK == 6) {
            const int64_t* t_idx = topk_idx + token_idx * 6;
            const float* t_w = topk_weights + token_idx * 6;
            const int e0 = static_cast<int>(__ldg(t_idx + 0));
            const int e1 = static_cast<int>(__ldg(t_idx + 1));
            const int e2 = static_cast<int>(__ldg(t_idx + 2));
            const int e3 = static_cast<int>(__ldg(t_idx + 3));
            const int e4 = static_cast<int>(__ldg(t_idx + 4));
            const int e5 = static_cast<int>(__ldg(t_idx + 5));
            const float w0 = __ldg(t_w + 0);
            const float w1 = __ldg(t_w + 1);
            const float w2 = __ldg(t_w + 2);
            const float w3 = __ldg(t_w + 3);
            const float w4 = __ldg(t_w + 4);
            const float w5 = __ldg(t_w + 5);

            if constexpr (kWaitFlags) {
                if (lane_id < 6) {
                    const int ew = (lane_id == 0) ? e0 : (lane_id == 1) ? e1 : (lane_id == 2) ? e2
                                 : (lane_id == 3) ? e3 : (lane_id == 4) ? e4 : e5;
                    if (ew >= 0) {
                        while (ld_acquire_sys_global(reinterpret_cast<const int*>(rdma_recv_flag + ew)) == 0) {
                            __builtin_amdgcn_s_sleep(1);
                        }
                    }
                }
                syncwarp();
                asm volatile("" ::: "memory");
            }

            int4 v0{0, 0, 0, 0}, v1{0, 0, 0, 0}, v2{0, 0, 0, 0};
            int4 v3{0, 0, 0, 0}, v4{0, 0, 0, 0}, v5{0, 0, 0, 0};
            if (e0 >= 0) v0 = ld_nc_global(reinterpret_cast<const int4*>(tok_u8 + static_cast<size_t>(e0) * expert_stride_bytes));
            if (e1 >= 0) v1 = ld_nc_global(reinterpret_cast<const int4*>(tok_u8 + static_cast<size_t>(e1) * expert_stride_bytes));
            if (e2 >= 0) v2 = ld_nc_global(reinterpret_cast<const int4*>(tok_u8 + static_cast<size_t>(e2) * expert_stride_bytes));
            if (e3 >= 0) v3 = ld_nc_global(reinterpret_cast<const int4*>(tok_u8 + static_cast<size_t>(e3) * expert_stride_bytes));
            if (e4 >= 0) v4 = ld_nc_global(reinterpret_cast<const int4*>(tok_u8 + static_cast<size_t>(e4) * expert_stride_bytes));
            if (e5 >= 0) v5 = ld_nc_global(reinterpret_cast<const int4*>(tok_u8 + static_cast<size_t>(e5) * expert_stride_bytes));
            if (e0 >= 0) ipc_fast_accum_bf16_int4(acc, v0, w0);
            if (e1 >= 0) ipc_fast_accum_bf16_int4(acc, v1, w1);
            if (e2 >= 0) ipc_fast_accum_bf16_int4(acc, v2, w2);
            if (e3 >= 0) ipc_fast_accum_bf16_int4(acc, v3, w3);
            if (e4 >= 0) ipc_fast_accum_bf16_int4(acc, v4, w4);
            if (e5 >= 0) ipc_fast_accum_bf16_int4(acc, v5, w5);
        } else if constexpr (kFixedTopK == 3) {
            const int64_t* t_idx = topk_idx + token_idx * 3;
            const float* t_w = topk_weights + token_idx * 3;
            const int e0 = static_cast<int>(__ldg(t_idx + 0));
            const int e1 = static_cast<int>(__ldg(t_idx + 1));
            const int e2 = static_cast<int>(__ldg(t_idx + 2));
            const float w0 = __ldg(t_w + 0);
            const float w1 = __ldg(t_w + 1);
            const float w2 = __ldg(t_w + 2);
            if constexpr (kWaitFlags) {
                if (lane_id < 3) {
                    const int ew = (lane_id == 0) ? e0 : (lane_id == 1) ? e1 : e2;
                    if (ew >= 0) {
                        while (ld_acquire_sys_global(reinterpret_cast<const int*>(rdma_recv_flag + ew)) == 0) {
                            __builtin_amdgcn_s_sleep(1);
                        }
                    }
                }
                syncwarp();
                asm volatile("" ::: "memory");
            }
            int4 v0{0, 0, 0, 0}, v1{0, 0, 0, 0}, v2{0, 0, 0, 0};
            if (e0 >= 0) v0 = ld_nc_global(reinterpret_cast<const int4*>(tok_u8 + static_cast<size_t>(e0) * expert_stride_bytes));
            if (e1 >= 0) v1 = ld_nc_global(reinterpret_cast<const int4*>(tok_u8 + static_cast<size_t>(e1) * expert_stride_bytes));
            if (e2 >= 0) v2 = ld_nc_global(reinterpret_cast<const int4*>(tok_u8 + static_cast<size_t>(e2) * expert_stride_bytes));
            if (e0 >= 0) ipc_fast_accum_bf16_int4(acc, v0, w0);
            if (e1 >= 0) ipc_fast_accum_bf16_int4(acc, v1, w1);
            if (e2 >= 0) ipc_fast_accum_bf16_int4(acc, v2, w2);
        } else {
            if constexpr (kWaitFlags) {
                if (lane_id < num_topk) {
                    const int ew = static_cast<int>(__ldg(topk_idx + token_idx * num_topk + lane_id));
                    if (ew >= 0) {
                        while (ld_acquire_sys_global(reinterpret_cast<const int*>(rdma_recv_flag + ew)) == 0) {
                            __builtin_amdgcn_s_sleep(1);
                        }
                    }
                }
                syncwarp();
                asm volatile("" ::: "memory");
            }
            for (int k = 0; k < num_topk; ++k) {
                const int ek = static_cast<int>(__ldg(topk_idx + token_idx * num_topk + k));
                if (ek >= 0) {
                    const float wk = __ldg(topk_weights + token_idx * num_topk + k);
                    const int4 vec = ld_global_nc_int4(
                        to_global_cv4_ptr(tok_u8 + static_cast<size_t>(ek) * expert_stride_bytes), 0);
                    ipc_fast_accum_bf16_int4(acc, vec, wk);
                }
            }
        }

        const int4 out_v{
            static_cast<int>(ipc_fast_f32x2_to_bf16x2(acc[0], acc[1])),
            static_cast<int>(ipc_fast_f32x2_to_bf16x2(acc[2], acc[3])),
            static_cast<int>(ipc_fast_f32x2_to_bf16x2(acc[4], acc[5])),
            static_cast<int>(ipc_fast_f32x2_to_bf16x2(acc[6], acc[7])),
        };
        st_global_int4(combined_g, static_cast<size_t>(token_idx) * kHiddenBf16Int4 + w_i * kWarpSize + lane_id, out_v);
    }
}

template <int kNumThreads, int kNumWarps, int kHidden, int kFixedTopK, bool kHasStats, bool kRankSignal, bool kFullKernel = false>
__device__ __forceinline__ void combine_recv_wait_and_reduce(
    void* combined_x,
    const void* rdma_recv_x, const int64_t* rdma_recv_flag,
    const int64_t* topk_idx, const float* topk_weights,
    int* global_atomic_counter,
    int64_t* combine_wait_recv_cost_stats,
    int num_combined_tokens, int num_topk,
    int num_max_dispatch_tokens_per_rank,
    int num_experts, int rank, int num_ranks) {

    const int sm_id = static_cast<int>(blockIdx.x);
    const int num_sms = static_cast<int>(gridDim.x);
    const int thread_id = static_cast<int>(threadIdx.x);
    const int num_local_experts = num_experts / num_ranks;
    const int experts_per_cta = (num_experts + num_sms - 1) / num_sms;
    const int expert_begin = sm_id * experts_per_cta;
    const int expert_end = min(expert_begin + experts_per_cta, num_experts);

    if constexpr (kHasStats) {
        for (int expert = expert_begin + thread_id; expert < expert_end; expert += kNumThreads) {
            const int src_rank = expert / num_local_experts;
            auto start_time = wall_clock64();
            uint64_t wait_recv_cost = 0;
            while (ld_acquire_sys_global(reinterpret_cast<const int*>(rdma_recv_flag + expert)) == 0 and
                   (wait_recv_cost = wall_clock64() - start_time) <= NUM_TIMEOUT_CYCLES) {
                __builtin_amdgcn_s_sleep(1);
            }
            if (wait_recv_cost > NUM_TIMEOUT_CYCLES) {
                printf("Warning: DeepEP timeout for combine receive, rank %d, local_expert_idx %d, src_rank %d\n",
                       rank, expert % num_local_experts, src_rank);
            }
            atomicAdd(reinterpret_cast<unsigned long long*>(combine_wait_recv_cost_stats + src_rank), wait_recv_cost);
        }
        ipc_fast_grid_barrier<true>(global_atomic_counter, num_sms);
        combine_recv_reduce_loop<kNumWarps, kHidden, kFixedTopK, false, false, false>(
            combined_x, rdma_recv_x, rdma_recv_flag, topk_idx, topk_weights,
            num_combined_tokens, num_topk, num_max_dispatch_tokens_per_rank, num_local_experts, rank, num_ranks);
    } else if constexpr (kRankSignal) {
        combine_recv_reduce_loop<kNumWarps, kHidden, kFixedTopK, false, true, kFullKernel>(
            combined_x, rdma_recv_x, rdma_recv_flag, topk_idx, topk_weights,
            num_combined_tokens, num_topk, num_max_dispatch_tokens_per_rank, num_local_experts, rank, num_ranks);
    } else {
        combine_recv_reduce_loop<kNumWarps, kHidden, kFixedTopK, true, false, false>(
            combined_x, rdma_recv_x, rdma_recv_flag, topk_idx, topk_weights,
            num_combined_tokens, num_topk, num_max_dispatch_tokens_per_rank, num_local_experts, rank, num_ranks);
        for (int expert = expert_begin + thread_id; expert < expert_end; expert += kNumThreads) {
            while (ld_acquire_sys_global(reinterpret_cast<const int*>(rdma_recv_flag + expert)) == 0) {
                __builtin_amdgcn_s_sleep(1);
            }
        }
    }
}

template <int kNumThreads, int kNumWarps, int kHidden, bool kRankSignal, int kMinBlocks = 1>
__global__ __launch_bounds__(kNumThreads, kMinBlocks) void
combine_send_ipc_fast_kernel(
    void* rdma_recv_x, int64_t* rdma_recv_flag,
    const void* x, const int* src_info, const int64_t* layout_range,
    int64_t* next_clean, int num_next_clean_int,
    int* next_global_atomic_counter, int* next_cached_atomic_counter,
    int* curr_clean_done, int* curr_combine_barrier,
    void** nvl_buffer_ptrs, void* rdma_buffer_ptr,
    int num_max_dispatch_tokens_per_rank, int num_experts, int rank, int num_ranks,
    int x_row_stride_int4) {
    combine_send_ipc_fast_body<kNumThreads, kNumWarps, kHidden, kRankSignal, false>(
        rdma_recv_x, rdma_recv_flag, x, src_info, layout_range,
        next_clean, num_next_clean_int,
        next_global_atomic_counter, next_cached_atomic_counter,
        curr_clean_done, curr_combine_barrier,
        nvl_buffer_ptrs, rdma_buffer_ptr,
        num_max_dispatch_tokens_per_rank, num_experts, rank, num_ranks,
        x_row_stride_int4);
}

template <int kNumThreads, int kNumWarps, int kHidden, int kFixedTopK, bool kHasStats, bool kRankSignal, int kMinBlocks = 1>
__global__ __launch_bounds__(kNumThreads, kMinBlocks) void
combine_recv_ipc_fast_kernel(
    void* combined_x,
    const void* rdma_recv_x, const int64_t* rdma_recv_flag,
    const int64_t* topk_idx, const float* topk_weights,
    int* global_atomic_counter,
    int64_t* combine_wait_recv_cost_stats,
    int num_combined_tokens, int num_topk,
    int num_max_dispatch_tokens_per_rank,
    int num_experts, int rank, int num_ranks) {
    combine_recv_wait_and_reduce<kNumThreads, kNumWarps, kHidden, kFixedTopK, kHasStats, kRankSignal, true>(
        combined_x, rdma_recv_x, rdma_recv_flag, topk_idx, topk_weights,
        global_atomic_counter, combine_wait_recv_cost_stats,
        num_combined_tokens, num_topk, num_max_dispatch_tokens_per_rank,
        num_experts, rank, num_ranks);
}

template <int kNumThreads, int kNumWarps, int kHidden, int kFixedTopK, bool kHasStats, bool kRankSignal>
__global__ __launch_bounds__(kNumThreads, 1) void
combine_full_ipc_fast_kernel(
    void* combined_x,
    void* rdma_recv_x, int64_t* rdma_recv_flag,
    const void* x, const int64_t* topk_idx, const float* topk_weights,
    const int* src_info, const int64_t* layout_range,
    int* global_atomic_counter,
    int64_t* combine_wait_recv_cost_stats,
    int64_t* next_clean, int num_next_clean_int,
    int* next_global_atomic_counter, int* next_cached_atomic_counter,
    int* curr_clean_done, int* curr_combine_barrier,
    void** nvl_buffer_ptrs, void* rdma_buffer_ptr,
    int num_combined_tokens, int num_max_dispatch_tokens_per_rank,
    int num_topk, int num_experts, int rank, int num_ranks,
    int x_row_stride_int4) {
    combine_send_ipc_fast_body<kNumThreads, kNumWarps, kHidden, kRankSignal, true>(
        rdma_recv_x, rdma_recv_flag, x, src_info, layout_range,
        next_clean, num_next_clean_int,
        next_global_atomic_counter, next_cached_atomic_counter,
        curr_clean_done, curr_combine_barrier,
        nvl_buffer_ptrs, rdma_buffer_ptr,
        num_max_dispatch_tokens_per_rank, num_experts, rank, num_ranks,
        x_row_stride_int4);
    combine_recv_wait_and_reduce<kNumThreads, kNumWarps, kHidden, kFixedTopK, kHasStats, kRankSignal, true>(
        combined_x, rdma_recv_x, rdma_recv_flag, topk_idx, topk_weights,
        global_atomic_counter, combine_wait_recv_cost_stats,
        num_combined_tokens, num_topk, num_max_dispatch_tokens_per_rank,
        num_experts, rank, num_ranks);
}

void dispatch_ipc_fast(
    void* packed_recv_x, void* packed_recv_x_scales,
    int* packed_recv_src_info, int64_t* packed_recv_layout_range,
    int* packed_recv_count,
    int* global_atomic_counter,
    void* rdma_recv_x, int64_t* rdma_recv_count,
    const void* x, const int64_t* topk_idx,
    int64_t* next_clean, int num_next_clean_int,
    int num_tokens, int hidden, int num_max_dispatch_tokens_per_rank,
    int num_topk, int num_experts, int rank, int num_ranks,
    int quant_type, bool fp8_round_scale,
    void* cached_workspace, size_t cached_workspace_limit,
    void** nvl_buffer_ptrs, void* rdma_buffer_ptr,
    int num_device_sms, hipStream_t stream, int phases,
    int* next_global_atomic_counter, int* next_cached_atomic_counter,
    int* curr_send_barrier) {

    constexpr int kNumWarps = 12;
    constexpr int kNumThreads = kNumWarps * kWarpSize;
    const int num_sms = num_device_sms;
    auto* atomic_counter_per_expert = reinterpret_cast<int*>(cached_workspace);
    EP_HOST_ASSERT(static_cast<size_t>(num_experts) * sizeof(int) <= cached_workspace_limit);
    EP_HOST_ASSERT((num_experts + num_sms - 1) / num_sms <= 64);
    EP_HOST_ASSERT(num_topk <= 16 and num_ranks <= NUM_MAX_NVL_PEERS);
    EP_HOST_ASSERT(quant_type == 0 or quant_type == 1);

#define DISPATCH_IPC_FAST_CASE(H)                                                               \
    {                                                                                           \
        SETUP_LAUNCH_CONFIG(num_sms, kNumThreads, stream);                                      \
        if (phases == LOW_LATENCY_SEND_PHASE) {                                                 \
            auto fn = (quant_type == 1)                                                         \
                ? dispatch_send_ipc_fast_kernel<kNumThreads, kNumWarps, H, 1>                   \
                : dispatch_send_ipc_fast_kernel<kNumThreads, kNumWarps, H, 0>;                  \
            LAUNCH_KERNEL_NON_COOPERATIVE(&cfg, fn,                                             \
                packed_recv_count, rdma_recv_x, rdma_recv_count, x, topk_idx,                   \
                atomic_counter_per_expert,                                                      \
                next_clean, num_next_clean_int, next_global_atomic_counter,                     \
                next_cached_atomic_counter, curr_send_barrier,                                  \
                nvl_buffer_ptrs, rdma_buffer_ptr, num_tokens, num_max_dispatch_tokens_per_rank, \
                num_topk, num_experts, rank, num_ranks, fp8_round_scale);                       \
        } else if (phases == LOW_LATENCY_RECV_PHASE) {                                          \
            const int fast_grid = min(num_sms * 3, max(1, (num_experts + 1) / 2));              \
            constexpr int kFastRecvWarps = 4;                                                   \
            constexpr int kFastRecvThreads = kFastRecvWarps * kWarpSize;                        \
            SETUP_LAUNCH_CONFIG(fast_grid, kFastRecvThreads, stream);                           \
            auto fn = (quant_type == 1)                                                         \
                ? dispatch_recv_ipc_fast_kernel<kFastRecvThreads, kFastRecvWarps, H, 1, 3>      \
                : dispatch_recv_ipc_fast_kernel<kFastRecvThreads, kFastRecvWarps, H, 0, 3>;     \
            LAUNCH_KERNEL_NON_COOPERATIVE(&cfg, fn,                                             \
                packed_recv_x, packed_recv_x_scales, packed_recv_src_info,                      \
                packed_recv_layout_range, packed_recv_count, rdma_recv_x, rdma_recv_count,      \
                num_max_dispatch_tokens_per_rank, num_experts, num_ranks);                      \
        } else {                                                                                \
            auto fn = (quant_type == 1)                                                         \
                ? dispatch_full_ipc_fast_kernel<kNumThreads, kNumWarps, H, 1>                   \
                : dispatch_full_ipc_fast_kernel<kNumThreads, kNumWarps, H, 0>;                  \
            LAUNCH_KERNEL_NON_COOPERATIVE(&cfg, fn,                                             \
                packed_recv_x, packed_recv_x_scales, packed_recv_src_info,                      \
                packed_recv_layout_range, packed_recv_count, global_atomic_counter,             \
                rdma_recv_x, rdma_recv_count, x, topk_idx,                                      \
                atomic_counter_per_expert,                                                      \
                next_clean, num_next_clean_int, next_global_atomic_counter,                     \
                next_cached_atomic_counter, curr_send_barrier,                                  \
                nvl_buffer_ptrs, rdma_buffer_ptr, num_tokens, num_max_dispatch_tokens_per_rank, \
                num_topk, num_experts, rank, num_ranks, fp8_round_scale);                       \
        }                                                                                       \
    }                                                                                           \
    break

    SWITCH_HIDDEN(DISPATCH_IPC_FAST_CASE);
#undef DISPATCH_IPC_FAST_CASE
}

void combine_ipc_fast(
    void* combined_x,
    void* rdma_recv_x, int64_t* rdma_recv_flag,
    const void* x, const int64_t* topk_idx, const float* topk_weights,
    const int* src_info, const int64_t* layout_range,
    int* global_atomic_counter,
    int64_t* combine_wait_recv_cost_stats,
    int64_t* next_clean, int num_next_clean_int,
    int num_combined_tokens, int hidden, int num_max_dispatch_tokens_per_rank,
    int num_topk, int num_experts, int rank, int num_ranks,
    void** nvl_buffer_ptrs, void* rdma_buffer_ptr,
    int num_device_sms, hipStream_t stream,
    int phases, int x_row_stride_int4,
    int* next_global_atomic_counter, int* next_cached_atomic_counter,
    int* curr_clean_done, bool rank_signal, int* curr_combine_barrier) {

    constexpr int kSendWarps = 12;
    constexpr int kSendThreads = kSendWarps * kWarpSize;
    constexpr int kFastSendWarps = 4;
    constexpr int kFastSendThreads = kFastSendWarps * kWarpSize;
    constexpr int kRecvWarps = 8;
    constexpr int kRecvThreads = kRecvWarps * kWarpSize;
    const int num_sms = num_device_sms;
    const bool has_stats = (combine_wait_recv_cost_stats != nullptr);
    const bool use_rank_signal = rank_signal and (!has_stats);
    EP_HOST_ASSERT(num_topk <= 16 and num_ranks <= NUM_MAX_NVL_PEERS);

#define LAUNCH_COMBINE_RECV_IPC_FAST(H, TOPK)                                                   \
    do {                                                                                        \
        const int chunks = (H / 8) / kWarpSize;                                                 \
        const int tasks = num_combined_tokens * chunks;                                         \
        const int active_grid = min(num_sms, max(1, (tasks + kRecvWarps - 1) / kRecvWarps));    \
        const int recv_grid = (use_rank_signal and !has_stats) ? active_grid : num_sms;         \
        SETUP_LAUNCH_CONFIG(recv_grid, kRecvThreads, stream);                                   \
        auto fn = has_stats                                                                     \
            ? combine_recv_ipc_fast_kernel<kRecvThreads, kRecvWarps, H, TOPK, true, false>      \
            : (use_rank_signal                                                                  \
                ? combine_recv_ipc_fast_kernel<kRecvThreads, kRecvWarps, H, TOPK, false, true>  \
                : combine_recv_ipc_fast_kernel<kRecvThreads, kRecvWarps, H, TOPK, false, false>); \
        LAUNCH_KERNEL_NON_COOPERATIVE(&cfg, fn,                                                 \
            combined_x, rdma_recv_x, rdma_recv_flag, topk_idx, topk_weights,                    \
            global_atomic_counter, combine_wait_recv_cost_stats,                                \
            num_combined_tokens, num_topk, num_max_dispatch_tokens_per_rank,                    \
            num_experts, rank, num_ranks);                                                      \
    } while (0)

#define LAUNCH_COMBINE_FULL_IPC_FAST(H, TOPK)                                                   \
    do {                                                                                        \
        SETUP_LAUNCH_CONFIG(num_sms, kSendThreads, stream);                                     \
        auto fn = has_stats                                                                     \
            ? combine_full_ipc_fast_kernel<kSendThreads, kSendWarps, H, TOPK, true, false>      \
            : (use_rank_signal                                                                  \
                ? combine_full_ipc_fast_kernel<kSendThreads, kSendWarps, H, TOPK, false, true>  \
                : combine_full_ipc_fast_kernel<kSendThreads, kSendWarps, H, TOPK, false, false>); \
        LAUNCH_KERNEL_NON_COOPERATIVE(&cfg, fn,                                                 \
            combined_x, rdma_recv_x, rdma_recv_flag, x, topk_idx, topk_weights,                 \
            src_info, layout_range, global_atomic_counter, combine_wait_recv_cost_stats,        \
            next_clean, num_next_clean_int, next_global_atomic_counter,                         \
            next_cached_atomic_counter, curr_clean_done, curr_combine_barrier,                  \
            nvl_buffer_ptrs, rdma_buffer_ptr,                                                   \
            num_combined_tokens, num_max_dispatch_tokens_per_rank,                              \
            num_topk, num_experts, rank, num_ranks, x_row_stride_int4);                         \
    } while (0)

#define COMBINE_IPC_FAST_CASE(H)                                                                \
    if (phases == LOW_LATENCY_SEND_PHASE) {                                                     \
        const int send_grid = min(num_sms * 3, max(1, (num_experts + 1) / 2));                  \
        SETUP_LAUNCH_CONFIG(send_grid, kFastSendThreads, stream);                               \
        auto fn = use_rank_signal                                                               \
            ? combine_send_ipc_fast_kernel<kFastSendThreads, kFastSendWarps, H, true, 3>        \
            : combine_send_ipc_fast_kernel<kFastSendThreads, kFastSendWarps, H, false, 3>;      \
        LAUNCH_KERNEL_NON_COOPERATIVE(&cfg, fn,                                                 \
            rdma_recv_x, rdma_recv_flag, x, src_info, layout_range,                             \
            next_clean, num_next_clean_int, next_global_atomic_counter,                         \
            next_cached_atomic_counter, curr_clean_done, curr_combine_barrier,                  \
            nvl_buffer_ptrs, rdma_buffer_ptr,                                                   \
            num_max_dispatch_tokens_per_rank, num_experts, rank, num_ranks, x_row_stride_int4); \
    } else if (phases == LOW_LATENCY_RECV_PHASE) {                                              \
        if (num_topk == 6) {                                                                    \
            LAUNCH_COMBINE_RECV_IPC_FAST(H, 6);                                                 \
        } else if (num_topk == 3) {                                                             \
            LAUNCH_COMBINE_RECV_IPC_FAST(H, 3);                                                 \
        } else {                                                                                \
            LAUNCH_COMBINE_RECV_IPC_FAST(H, 0);                                                 \
        }                                                                                       \
    } else {                                                                                    \
        if (num_topk == 6) {                                                                    \
            LAUNCH_COMBINE_FULL_IPC_FAST(H, 6);                                                 \
        } else if (num_topk == 3) {                                                             \
            LAUNCH_COMBINE_FULL_IPC_FAST(H, 3);                                                 \
        } else {                                                                                \
            LAUNCH_COMBINE_FULL_IPC_FAST(H, 0);                                                 \
        }                                                                                       \
    }                                                                                           \
    break

    SWITCH_HIDDEN(COMBINE_IPC_FAST_CASE);
#undef COMBINE_IPC_FAST_CASE
#undef LAUNCH_COMBINE_FULL_IPC_FAST
#undef LAUNCH_COMBINE_RECV_IPC_FAST
}

} // namespace internode_ll
} // namespace deep_ep
