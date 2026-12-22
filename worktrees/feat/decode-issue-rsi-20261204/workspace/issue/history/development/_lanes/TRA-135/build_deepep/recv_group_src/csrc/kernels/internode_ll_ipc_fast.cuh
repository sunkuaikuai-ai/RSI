#pragma once

#include "configs.cuh"
#include "exception.cuh"
#include "launch.cuh"
#include "utils.cuh"

namespace deep_ep {
namespace internode_ll {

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
    int* next_global_atomic_counter, int* next_clean_done,
    int thread_id, int num_threads) {
    // Vectorize 16B zero stores across all threads in CTA 0 when 16B aligned.
    if ((reinterpret_cast<uintptr_t>(next_clean) & 15ULL) == 0ULL) {
        const int num_int4 = num_next_clean_int >> 1;
        auto* next_clean_int4 = reinterpret_cast<int4*>(next_clean);
        const int4 zero_int4{0, 0, 0, 0};
        for (int i = thread_id; i < num_int4; i += num_threads) {
            next_clean_int4[i] = zero_int4;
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
        if (next_global_atomic_counter != nullptr)
            __hip_atomic_store(next_global_atomic_counter, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (next_clean_done != nullptr)
            __hip_atomic_store(next_clean_done, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
}

template <int kNumThreads, int kNumWarps, int kHidden, int kQuantType, bool Split = false>
__device__ __forceinline__ void dispatch_send_ipc_fast_body(
    int* packed_recv_count,
    void* rdma_recv_x, int64_t* rdma_recv_count,
    const void* x, const int64_t* topk_idx,
    int* atomic_counter_per_expert, int* atomic_finish_counter_per_expert,
    int64_t* next_clean, int num_next_clean_int,
    int* next_global_atomic_counter, int* next_clean_done,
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

    // Stage next-buffer cleanup in CTA 0 concurrently while other CTAs begin token processing.
    if (sm_id == 0) {
        ipc_fast_clean_next_buffer(
            next_clean, num_next_clean_int,
            next_global_atomic_counter, next_clean_done,
            thread_id, kNumThreads);
    }

    // Message staging in LDS: [int4 header] + [int8/bf16 payload] + [optional 16B scale tail].
    __shared__ int4 s_msg_int4[kNumInt4PerMsg];
    __shared__ float s_warp_amax[kNumWarps];
    __shared__ int s_dst_expert[kMaxTopK];
    __shared__ int s_dst_slot[kMaxTopK];
    __syncthreads();

    const bool loopback = Split && num_ranks == 1;
    if (!loopback && sm_id == 0) {
        if (thread_id == 0) {
            // Ensure CTA 0's next_clean / ping-pong counter writes are globally visible
            // before publishing FINISHED_SUM_TAG to expert CTAs.
            __threadfence_system();
        }
        __syncthreads();
        for (int e = thread_id; e < num_experts; e += kNumThreads) {
            atomic_add_release_global(atomic_finish_counter_per_expert + e, FINISHED_SUM_TAG);
        }
    }

    auto* s_msg_payload = reinterpret_cast<uint8_t*>(s_msg_int4) + sizeof(int4);
    auto* s_msg_scales = reinterpret_cast<float*>(s_msg_payload + kHiddenBytes);

    // 1. Quantize & P2P-send tokens directly from registers -> LDS -> peer rdma_recv_x.
    for (int token_idx = sm_id; token_idx < num_tokens; token_idx += num_sms) {
        const auto* x_int4 = reinterpret_cast<const int4*>(x) + static_cast<size_t>(token_idx) * kHiddenBf16Int4;

        // Overlap slot allocation with input BF16 loads using topk threads in warp 0/last warp.
        if (warp_id == kNumWarps - 1 and lane_id < num_topk) {
            int expert = static_cast<int>(__ldg(topk_idx + token_idx * num_topk + lane_id));
            s_dst_expert[lane_id] = expert;
            if (expert >= 0) {
                // The next buffer's counts were cleared by the preceding LL operation.
                // A split loopback recv reads these slots on the same launch stream.
                int* count = loopback ? reinterpret_cast<int*>(rdma_recv_count + expert)
                                      : atomic_counter_per_expert + expert;
                s_dst_slot[lane_id] = atomicAdd(count, 1);
            } else {
                s_dst_slot[lane_id] = -1;
            }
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

        // Cooperative all-warp P2P copy from LDS to peer rdma_recv_x.
        const int warps_per_topk = num_topk > 0 ? max(1, kNumWarps / num_topk) : 1;
        const int active_warps = min(kNumWarps, num_topk * warps_per_topk);
        if (num_topk <= kNumWarps) {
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
                    auto* dst_int4 = reinterpret_cast<int4*>(s_peer_recv_data[dst_rank] + msg_offset);
                    const int stride = warps_per_topk * kWarpSize;
                    const int tid = sub * kWarpSize + lane_id;
                    if (stride == 128 and kNumInt4PerMsg == 322) {
                        int4 m0 = s_msg_int4[tid];
                        int4 m1 = s_msg_int4[tid + 128];
                        int4 m2;
                        if (tid < 66)
                            m2 = s_msg_int4[tid + 256];
                        st_na_global(dst_int4 + tid, m0);
                        st_na_global(dst_int4 + tid + 128, m1);
                        if (tid < 66)
                            st_na_global(dst_int4 + tid + 256, m2);
                    } else {
                        for (int i = tid; i < kNumInt4PerMsg; i += stride) {
                            st_na_global(dst_int4 + i, s_msg_int4[i]);
                        }
                    }
                }
            }
        } else {
            for (int k = warp_id; k < num_topk; k += kNumWarps) {
                const int dst_expert_idx = s_dst_expert[k];
                const int slot_idx = s_dst_slot[k];
                if (dst_expert_idx >= 0) {
                    const int dst_rank = dst_expert_idx / num_local_experts;
                    const int dst_expert_local_idx = dst_expert_idx % num_local_experts;
                    const size_t msg_offset =
                        (static_cast<size_t>(dst_expert_local_idx) * num_ranks * num_max_dispatch_tokens_per_rank +
                         static_cast<size_t>(rank) * num_max_dispatch_tokens_per_rank +
                         static_cast<size_t>(slot_idx)) * kNumBytesPerMsg;
                    auto* dst_int4 = reinterpret_cast<int4*>(s_peer_recv_data[dst_rank] + msg_offset);
                    for (int i = lane_id; i < kNumInt4PerMsg; i += kWarpSize) {
                        st_na_global(dst_int4 + i, s_msg_int4[i]);
                    }
                }
            }
        }

        if (loopback) {
            __syncthreads();
            continue;
        }
        // Wait for all P2P stores in this CTA to finish and flush to system scope once per token.
        __syncthreads();
        if (thread_id == 0) {
            __threadfence_system();
        }
        __syncthreads();
        if (thread_id < num_topk) {
            const int dst_expert_idx = s_dst_expert[thread_id];
            if (dst_expert_idx >= 0) {
                atomic_add_release_global(atomic_finish_counter_per_expert + dst_expert_idx, 1);
            }
        }
        if (token_idx + num_sms < num_tokens)
            __syncthreads();
    }

    if (loopback)
        return;

    // 2. Count per-expert routed tokens and publish peer rdma_recv_count flags.
    const int experts_per_cta = (num_experts + num_sms - 1) / num_sms;
    const int expert_begin = sm_id * experts_per_cta;
    const int expert_end = min(expert_begin + experts_per_cta, num_experts);
    const int num_cta_experts = max(0, expert_end - expert_begin);

    constexpr int kMaxExpertsPerCta = 64;
    __shared__ int s_expert_sent[kMaxExpertsPerCta];
    if (warp_id < num_cta_experts and warp_id < kMaxExpertsPerCta) {
        const int expert = expert_begin + warp_id;
        int cnt = 0;
        const int total_routes = num_tokens * num_topk;
        for (int i = lane_id; i < total_routes; i += kWarpSize) {
            cnt += (static_cast<int>(__ldg(topk_idx + i)) == expert) ? 1 : 0;
        }
        int sum = warp_reduce_sum<kWarpSize>(cnt);
        if (lane_id == 0)
            s_expert_sent[warp_id] = sum;
    }
    if (num_cta_experts > kNumWarps and warp_id == 0) {
        for (int e_off = kNumWarps; e_off < num_cta_experts; ++e_off) {
            const int expert = expert_begin + e_off;
            int cnt = 0;
            const int total_routes = num_tokens * num_topk;
            for (int i = lane_id; i < total_routes; i += kWarpSize) {
                cnt += (static_cast<int>(__ldg(topk_idx + i)) == expert) ? 1 : 0;
            }
            int sum = warp_reduce_sum<kWarpSize>(cnt);
            if (lane_id == 0)
                s_expert_sent[e_off] = sum;
        }
    }
    __syncthreads();

    for (int e_off = thread_id; e_off < num_cta_experts; e_off += kNumThreads) {
        const int expert = expert_begin + e_off;
        const int dst_rank = expert / num_local_experts;
        const int dst_expert_local_idx = expert % num_local_experts;
        const int num_tokens_sent = s_expert_sent[e_off];

        // CTA 0 contributes the clean tag; each completed payload contributes one.
        while (ld_acquire_global(atomic_finish_counter_per_expert + expert) != FINISHED_SUM_TAG + num_tokens_sent) {
            __builtin_amdgcn_s_sleep(1);
        }

        auto* peer_count_ptr = reinterpret_cast<int*>(
            reinterpret_cast<int64_t*>(s_peer_recv_count[dst_rank]) +
            dst_expert_local_idx * num_ranks + rank);
        st_release_sys_global(peer_count_ptr, -num_tokens_sent - 1);

        atomic_counter_per_expert[expert] = 0;
        atomic_finish_counter_per_expert[expert] = 0;
        if (dst_rank == 0) {
            packed_recv_count[dst_expert_local_idx] = 0;
        }
    }
}

template <int kNumThreads, int kNumWarps, int kHidden, int kQuantType, bool Split = false>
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

    const int locals_per_cta = (num_local_experts + num_sms - 1) / num_sms;
    const bool group_ranks = (num_ranks == 2 || num_ranks == 4 || num_ranks == 8) &&
                             locals_per_cta * num_ranks <= 64;
    const int experts_per_cta = group_ranks ? locals_per_cta * num_ranks :
                                             (num_experts + num_sms - 1) / num_sms;
    const int expert_begin = sm_id * experts_per_cta;
    const int expert_end = min(expert_begin + experts_per_cta, num_experts);
    const int num_cta_experts = max(0, expert_end - expert_begin);

    constexpr int kMaxExpertsPerCta = 64;
    __shared__ int s_num_recv[kMaxExpertsPerCta];
    __shared__ int s_begin_idx[kMaxExpertsPerCta];

    for (int e_off = thread_id; e_off < num_cta_experts; e_off += kNumThreads) {
        const int expert = expert_begin + e_off;
        const int src_rank = group_ranks ? expert % num_ranks : expert / num_local_experts;
        const int local_expert_idx = group_ranks ? expert / num_ranks : expert % num_local_experts;
        int num_recv_tokens, begin_idx;
        if (Split && num_ranks == 1) {
            num_recv_tokens = *reinterpret_cast<const int*>(rdma_recv_count + expert);
            packed_recv_count[local_expert_idx] = num_recv_tokens;
            begin_idx = 0;
        } else {
            while ((num_recv_tokens = ld_acquire_sys_global(
                        reinterpret_cast<const int*>(rdma_recv_count + local_expert_idx * num_ranks + src_rank))) == 0)
                __builtin_amdgcn_s_sleep(1);
            num_recv_tokens = -num_recv_tokens - 1;
            if (group_ranks) {
                // One contiguous group acquires all count flags for its local
                // expert. Reserve the packed ranges in source-rank order.
                int prefix = num_recv_tokens;
                for (int offset = 1; offset < num_ranks; offset *= 2) {
                    const int prev = __shfl_up(prefix, offset, kWarpSize);
                    if (src_rank >= offset)
                        prefix += prev;
                }
                begin_idx = prefix - num_recv_tokens;
                if (src_rank == num_ranks - 1)
                    packed_recv_count[local_expert_idx] = prefix;
            } else {
                begin_idx = atomicAdd(packed_recv_count + local_expert_idx, num_recv_tokens);
            }
        }
        s_num_recv[e_off] = num_recv_tokens;
        s_begin_idx[e_off] = begin_idx;
        packed_recv_layout_range[local_expert_idx * num_ranks + src_rank] = pack2<int, int64_t>(num_recv_tokens, begin_idx);
    }
    __syncthreads();

    if (num_cta_experts == 0)
        return;

    // Assign warps evenly across CTA's experts; each warp group copies tokens cooperatively.
    const int warps_per_expert = max(1, kNumWarps / num_cta_experts);
    const int active_warps = min(kNumWarps, num_cta_experts * warps_per_expert);
    if (num_cta_experts <= kNumWarps) {
        if (warp_id < active_warps) {
            const int e_off = warp_id / warps_per_expert;
            const int sub = warp_id % warps_per_expert;
            const int expert = expert_begin + e_off;
            const int src_rank = group_ranks ? expert % num_ranks : expert / num_local_experts;
            const int local_expert_idx = group_ranks ? expert / num_ranks : expert % num_local_experts;
            const int num_recv_tokens = s_num_recv[e_off];
            const int begin_idx = s_begin_idx[e_off];
            if (num_recv_tokens > 0) {
                const auto* rdma_recv_x_u8 = reinterpret_cast<const uint8_t*>(rdma_recv_x) +
                    (static_cast<size_t>(local_expert_idx) * num_ranks * num_max_dispatch_tokens_per_rank +
                     static_cast<size_t>(src_rank) * num_max_dispatch_tokens_per_rank) * kNumBytesPerMsg;
                auto* recv_x_int4 = reinterpret_cast<int4*>(packed_recv_x) +
                    static_cast<size_t>(local_expert_idx) * num_ranks * num_max_dispatch_tokens_per_rank * kHiddenInt4;
                auto* recv_src_info = packed_recv_src_info +
                    static_cast<size_t>(local_expert_idx) * num_ranks * num_max_dispatch_tokens_per_rank;
                auto* recv_x_scales = static_cast<float*>(packed_recv_x_scales) +
                    static_cast<size_t>(local_expert_idx) * num_ranks * num_max_dispatch_tokens_per_rank;

                const int group_threads = warps_per_expert * kWarpSize;
                const int tid = sub * kWarpSize + lane_id;
                for (int i = 0; i < num_recv_tokens; ++i) {
                    const auto* msg_u8 = rdma_recv_x_u8 + static_cast<size_t>(i) * kNumBytesPerMsg;
                    const auto* src_data = reinterpret_cast<const int4*>(msg_u8 + sizeof(int4));
                    auto* dst_data = recv_x_int4 + static_cast<size_t>(begin_idx + i) * kHiddenInt4;
                    if (tid == 0) {
                        recv_src_info[begin_idx + i] = ld_nc_global(reinterpret_cast<const int*>(msg_u8));
                        if constexpr (kUseQuant8Bit) {
                            recv_x_scales[begin_idx + i] = ld_nc_global(
                                reinterpret_cast<const float*>(msg_u8 + sizeof(int4) + kHiddenBytes));
                        }
                    }
                    // Vectorized copy: unroll up to 5 int4s per thread (covers 320 int4 across 64 threads, or 640 across 128).
                    if (group_threads == 128 and kHiddenInt4 == 320) {
                        int4 v0 = ld_nc_global(src_data + tid);
                        int4 v1 = ld_nc_global(src_data + tid + 128);
                        int4 v2;
                        if (tid < 64) v2 = ld_nc_global(src_data + tid + 256);
                        dst_data[tid] = v0;
                        dst_data[tid + 128] = v1;
                        if (tid < 64) dst_data[tid + 256] = v2;
                    } else {
                        for (int j = tid; j < kHiddenInt4; j += group_threads) {
                            dst_data[j] = ld_nc_global(src_data + j);
                        }
                    }
                }
            }
        }
    } else {
        for (int e_off = warp_id; e_off < num_cta_experts; e_off += kNumWarps) {
            const int expert = expert_begin + e_off;
            const int src_rank = group_ranks ? expert % num_ranks : expert / num_local_experts;
            const int local_expert_idx = group_ranks ? expert / num_ranks : expert % num_local_experts;
            const int num_recv_tokens = s_num_recv[e_off];
            const int begin_idx = s_begin_idx[e_off];
            const auto* rdma_recv_x_u8 = reinterpret_cast<const uint8_t*>(rdma_recv_x) +
                (static_cast<size_t>(local_expert_idx) * num_ranks * num_max_dispatch_tokens_per_rank +
                 static_cast<size_t>(src_rank) * num_max_dispatch_tokens_per_rank) * kNumBytesPerMsg;
            auto* recv_x_int4 = reinterpret_cast<int4*>(packed_recv_x) +
                static_cast<size_t>(local_expert_idx) * num_ranks * num_max_dispatch_tokens_per_rank * kHiddenInt4;
            auto* recv_src_info = packed_recv_src_info +
                static_cast<size_t>(local_expert_idx) * num_ranks * num_max_dispatch_tokens_per_rank;
            auto* recv_x_scales = static_cast<float*>(packed_recv_x_scales) +
                static_cast<size_t>(local_expert_idx) * num_ranks * num_max_dispatch_tokens_per_rank;
            for (int i = 0; i < num_recv_tokens; ++i) {
                const auto* msg_u8 = rdma_recv_x_u8 + static_cast<size_t>(i) * kNumBytesPerMsg;
                const auto* src_data = reinterpret_cast<const int4*>(msg_u8 + sizeof(int4));
                auto* dst_data = recv_x_int4 + static_cast<size_t>(begin_idx + i) * kHiddenInt4;
                if (lane_id == 0) {
                    recv_src_info[begin_idx + i] = ld_nc_global(reinterpret_cast<const int*>(msg_u8));
                    if constexpr (kUseQuant8Bit) {
                        recv_x_scales[begin_idx + i] = ld_nc_global(
                            reinterpret_cast<const float*>(msg_u8 + sizeof(int4) + kHiddenBytes));
                    }
                }
                UNROLLED_WARP_COPY_LL(5, lane_id, kHiddenInt4, dst_data, src_data, ld_nc_global, st_na_global);
            }
        }
    }
}

template <int kNumThreads, int kNumWarps, int kHidden, int kQuantType>
__global__ __launch_bounds__(kNumThreads, 1) void
dispatch_send_ipc_fast_kernel(
    int* packed_recv_count,
    void* rdma_recv_x, int64_t* rdma_recv_count,
    const void* x, const int64_t* topk_idx,
    int* atomic_counter_per_expert, int* atomic_finish_counter_per_expert,
    int64_t* next_clean, int num_next_clean_int,
    int* next_global_atomic_counter, int* next_clean_done,
    void** nvl_buffer_ptrs, void* rdma_buffer_ptr,
    int num_tokens, int num_max_dispatch_tokens_per_rank,
    int num_topk, int num_experts, int rank, int num_ranks,
    bool fp8_round_scale) {
    dispatch_send_ipc_fast_body<kNumThreads, kNumWarps, kHidden, kQuantType, true>(
        packed_recv_count, rdma_recv_x, rdma_recv_count, x, topk_idx,
        atomic_counter_per_expert, atomic_finish_counter_per_expert,
        next_clean, num_next_clean_int, next_global_atomic_counter, next_clean_done,
        nvl_buffer_ptrs, rdma_buffer_ptr, num_tokens, num_max_dispatch_tokens_per_rank,
        num_topk, num_experts, rank, num_ranks, fp8_round_scale);
}

template <int kNumThreads, int kNumWarps, int kHidden, int kQuantType>
__global__ __launch_bounds__(kNumThreads, 1) void
dispatch_recv_ipc_fast_kernel(
    void* packed_recv_x, void* packed_recv_x_scales,
    int* packed_recv_src_info, int64_t* packed_recv_layout_range,
    int* packed_recv_count,
    void* rdma_recv_x, int64_t* rdma_recv_count,
    int num_max_dispatch_tokens_per_rank,
    int num_experts, int num_ranks) {
    dispatch_recv_ipc_fast_body<kNumThreads, kNumWarps, kHidden, kQuantType, true>(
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
    int* atomic_counter_per_expert, int* atomic_finish_counter_per_expert,
    int64_t* next_clean, int num_next_clean_int,
    int* next_global_atomic_counter, int* next_clean_done,
    void** nvl_buffer_ptrs, void* rdma_buffer_ptr,
    int num_tokens, int num_max_dispatch_tokens_per_rank,
    int num_topk, int num_experts, int rank, int num_ranks,
    bool fp8_round_scale) {
    dispatch_send_ipc_fast_body<kNumThreads, kNumWarps, kHidden, kQuantType>(
        packed_recv_count, rdma_recv_x, rdma_recv_count, x, topk_idx,
        atomic_counter_per_expert, atomic_finish_counter_per_expert,
        next_clean, num_next_clean_int, next_global_atomic_counter, next_clean_done,
        nvl_buffer_ptrs, rdma_buffer_ptr, num_tokens, num_max_dispatch_tokens_per_rank,
        num_topk, num_experts, rank, num_ranks, fp8_round_scale);
    ipc_fast_grid_barrier(global_atomic_counter, static_cast<int>(gridDim.x));
    dispatch_recv_ipc_fast_body<kNumThreads, kNumWarps, kHidden, kQuantType>(
        packed_recv_x, packed_recv_x_scales, packed_recv_src_info, packed_recv_layout_range,
        packed_recv_count, rdma_recv_x, rdma_recv_count,
        num_max_dispatch_tokens_per_rank, num_experts, num_ranks);
}

// ============================================================================
// Combine IPC Fast Path
// ============================================================================

template <int kNumThreads, int kNumWarps, int kHidden>
__device__ __forceinline__ void combine_send_ipc_fast_body(
    void* rdma_recv_x, int64_t* rdma_recv_flag,
    const void* x, const int* src_info, const int64_t* layout_range,
    int64_t* next_clean, int num_next_clean_int,
    int* next_global_atomic_counter, int* curr_clean_done, int* next_clean_done,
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
    if (thread_id < num_ranks) {
        uint64_t base = reinterpret_cast<uint64_t>(nvl_buffer_ptrs[thread_id]);
        s_peer_recv_data[thread_id] = base + recv_data_offset;
        s_peer_recv_flag[thread_id] = base + recv_flag_offset;
    }

    // CTA 0 cleans next buffer signaling + resets ping-pong barrier/clean slots in parallel.
    if (sm_id == 0) {
        ipc_fast_clean_next_buffer(
            next_clean, num_next_clean_int,
            next_global_atomic_counter, next_clean_done,
            thread_id, kNumThreads);
    }
    __syncthreads();
    if (sm_id == 0 and thread_id == 0) {
        __threadfence_system();
        st_na_release(curr_clean_done, 1);
    }

    const int experts_per_cta = (num_experts + num_sms - 1) / num_sms;
    const int expert_begin = sm_id * experts_per_cta;
    const int expert_end = min(expert_begin + experts_per_cta, num_experts);
    const int num_cta_experts = max(0, expert_end - expert_begin);

    if (num_cta_experts > 0) {
        const int warps_per_expert = max(1, kNumWarps / num_cta_experts);
        const int active_warps = min(kNumWarps, num_cta_experts * warps_per_expert);
        if (num_cta_experts <= kNumWarps) {
            if (warp_id < active_warps) {
                const int e_off = warp_id / warps_per_expert;
                const int sub = warp_id % warps_per_expert;
                const int expert = expert_begin + e_off;
                const int dst_rank = expert / num_local_experts;
                const int local_expert_idx = expert % num_local_experts;
                const int global_expert_idx = rank * num_local_experts + local_expert_idx;
                const int64_t layout = __ldg(layout_range + local_expert_idx * num_ranks + dst_rank);
                int offset = 0, num_tokens_to_send = 0;
                unpack2(layout, num_tokens_to_send, offset);
                if (num_tokens_to_send > 0) {
                    const auto* local_x = reinterpret_cast<const int4*>(x) +
                        static_cast<size_t>(local_expert_idx) * num_ranks * num_max_dispatch_tokens_per_rank * x_row_stride_int4;
                    const auto* local_src_info = src_info +
                        static_cast<size_t>(local_expert_idx) * num_ranks * num_max_dispatch_tokens_per_rank;
                    const uint64_t peer_recv_base = s_peer_recv_data[dst_rank];
                    const int group_threads = warps_per_expert * kWarpSize;
                    const int tid = sub * kWarpSize + lane_id;

                    for (int tok = offset; tok < offset + num_tokens_to_send; ++tok) {
                        const auto* src_row = local_x + static_cast<size_t>(tok) * x_row_stride_int4;
                        const int src_idx = __ldg(local_src_info + tok);
                        auto* dst_row = reinterpret_cast<int4*>(
                            peer_recv_base +
                            (static_cast<size_t>(global_expert_idx) * num_max_dispatch_tokens_per_rank + src_idx) * kNumBytesPerSlot);

                        if (group_threads == 128 and kHiddenBf16Int4 == 640) {
                            int4 v0 = ld_direct_global(src_row + tid);
                            int4 v1 = ld_direct_global(src_row + tid + 128);
                            int4 v2 = ld_direct_global(src_row + tid + 256);
                            int4 v3 = ld_direct_global(src_row + tid + 384);
                            int4 v4 = ld_direct_global(src_row + tid + 512);
                            st_na_global(dst_row + tid, v0);
                            st_na_global(dst_row + tid + 128, v1);
                            st_na_global(dst_row + tid + 256, v2);
                            st_na_global(dst_row + tid + 384, v3);
                            st_na_global(dst_row + tid + 512, v4);
                        } else {
                            for (int i = tid; i < kHiddenBf16Int4; i += group_threads) {
                                st_na_global(dst_row + i, ld_direct_global(src_row + i));
                            }
                        }
                    }
                }
            }
        } else {
            for (int e_off = warp_id; e_off < num_cta_experts; e_off += kNumWarps) {
                const int expert = expert_begin + e_off;
                const int dst_rank = expert / num_local_experts;
                const int local_expert_idx = expert % num_local_experts;
                const int global_expert_idx = rank * num_local_experts + local_expert_idx;
                const int64_t layout = __ldg(layout_range + local_expert_idx * num_ranks + dst_rank);
                int offset = 0, num_tokens_to_send = 0;
                unpack2(layout, num_tokens_to_send, offset);
                if (num_tokens_to_send > 0) {
                    const auto* local_x = reinterpret_cast<const int4*>(x) +
                        static_cast<size_t>(local_expert_idx) * num_ranks * num_max_dispatch_tokens_per_rank * x_row_stride_int4;
                    const auto* local_src_info = src_info +
                        static_cast<size_t>(local_expert_idx) * num_ranks * num_max_dispatch_tokens_per_rank;
                    const uint64_t peer_recv_base = s_peer_recv_data[dst_rank];
                    for (int tok = offset; tok < offset + num_tokens_to_send; ++tok) {
                        const auto* src_row = local_x + static_cast<size_t>(tok) * x_row_stride_int4;
                        const int src_idx = __ldg(local_src_info + tok);
                        auto* dst_row = reinterpret_cast<int4*>(
                            peer_recv_base +
                            (static_cast<size_t>(global_expert_idx) * num_max_dispatch_tokens_per_rank + src_idx) * kNumBytesPerSlot);
                        UNROLLED_WARP_COPY_LL(5, lane_id, kHiddenBf16Int4, dst_row, src_row, ld_direct_global, st_na_global);
                    }
                }
            }
        }
    }

    // Wait for all token stores in this CTA and ensure CTA 0 finished cleaning next_clean.
    __syncthreads();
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

template <int kNumWarps, int kHidden, int kFixedTopK, bool kWaitFlags>
__device__ __forceinline__ void combine_recv_reduce_loop(
    void* combined_x,
    const void* rdma_recv_x, const int64_t* rdma_recv_flag,
    const int64_t* topk_idx, const float* topk_weights,
    int num_combined_tokens, int num_topk,
    int num_max_dispatch_tokens_per_rank) {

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
    const int global_warp_id = sm_id * kNumWarps + warp_id;
    const int total_warps = num_sms * kNumWarps;
    const int num_tasks = num_combined_tokens * kNumWarpChunks;
    const auto* rdma_recv_u8 = reinterpret_cast<const uint8_t*>(rdma_recv_x);
    auto* combined_int4 = reinterpret_cast<int4*>(combined_x);

    for (int task_id = global_warp_id; task_id < num_tasks; task_id += total_warps) {
        const int token_idx = task_id / kNumWarpChunks;
        const int w_i = task_id - token_idx * kNumWarpChunks;
        const int chunk_byte_offset = (w_i * kWarpSize + lane_id) * sizeof(int4);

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
            if (e0 >= 0) {
                v0 = ld_nc_global(reinterpret_cast<const int4*>(
                    rdma_recv_u8 + (static_cast<size_t>(e0) * num_max_dispatch_tokens_per_rank + token_idx) * kNumBytesPerSlot + chunk_byte_offset));
            }
            if (e1 >= 0) {
                v1 = ld_nc_global(reinterpret_cast<const int4*>(
                    rdma_recv_u8 + (static_cast<size_t>(e1) * num_max_dispatch_tokens_per_rank + token_idx) * kNumBytesPerSlot + chunk_byte_offset));
            }
            if (e2 >= 0) {
                v2 = ld_nc_global(reinterpret_cast<const int4*>(
                    rdma_recv_u8 + (static_cast<size_t>(e2) * num_max_dispatch_tokens_per_rank + token_idx) * kNumBytesPerSlot + chunk_byte_offset));
            }
            if (e3 >= 0) {
                v3 = ld_nc_global(reinterpret_cast<const int4*>(
                    rdma_recv_u8 + (static_cast<size_t>(e3) * num_max_dispatch_tokens_per_rank + token_idx) * kNumBytesPerSlot + chunk_byte_offset));
            }
            if (e4 >= 0) {
                v4 = ld_nc_global(reinterpret_cast<const int4*>(
                    rdma_recv_u8 + (static_cast<size_t>(e4) * num_max_dispatch_tokens_per_rank + token_idx) * kNumBytesPerSlot + chunk_byte_offset));
            }
            if (e5 >= 0) {
                v5 = ld_nc_global(reinterpret_cast<const int4*>(
                    rdma_recv_u8 + (static_cast<size_t>(e5) * num_max_dispatch_tokens_per_rank + token_idx) * kNumBytesPerSlot + chunk_byte_offset));
            }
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
            if (e0 >= 0) {
                v0 = ld_nc_global(reinterpret_cast<const int4*>(
                    rdma_recv_u8 + (static_cast<size_t>(e0) * num_max_dispatch_tokens_per_rank + token_idx) * kNumBytesPerSlot + chunk_byte_offset));
            }
            if (e1 >= 0) {
                v1 = ld_nc_global(reinterpret_cast<const int4*>(
                    rdma_recv_u8 + (static_cast<size_t>(e1) * num_max_dispatch_tokens_per_rank + token_idx) * kNumBytesPerSlot + chunk_byte_offset));
            }
            if (e2 >= 0) {
                v2 = ld_nc_global(reinterpret_cast<const int4*>(
                    rdma_recv_u8 + (static_cast<size_t>(e2) * num_max_dispatch_tokens_per_rank + token_idx) * kNumBytesPerSlot + chunk_byte_offset));
            }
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
                    const size_t slot_byte_off =
                        (static_cast<size_t>(ek) * num_max_dispatch_tokens_per_rank + token_idx) * kNumBytesPerSlot +
                        chunk_byte_offset;
                    const int4 vec = ld_nc_global(reinterpret_cast<const int4*>(rdma_recv_u8 + slot_byte_off));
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
        combined_int4[static_cast<size_t>(token_idx) * kHiddenBf16Int4 + w_i * kWarpSize + lane_id] = out_v;
    }
}

template <int kNumThreads, int kNumWarps, int kHidden, int kFixedTopK, bool kHasStats>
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
#ifdef DEEPEP_IPC_DEBUG
                printf("Warning: DeepEP timeout for combine receive, rank %d, local_expert_idx %d, src_rank %d\n",
                       rank, expert % num_local_experts, src_rank);
#endif
            }
            atomicAdd(reinterpret_cast<unsigned long long*>(combine_wait_recv_cost_stats + src_rank), wait_recv_cost);
        }
        ipc_fast_grid_barrier<true>(global_atomic_counter, num_sms);
        combine_recv_reduce_loop<kNumWarps, kHidden, kFixedTopK, false>(
            combined_x, rdma_recv_x, rdma_recv_flag, topk_idx, topk_weights,
            num_combined_tokens, num_topk, num_max_dispatch_tokens_per_rank);
    } else {
        combine_recv_reduce_loop<kNumWarps, kHidden, kFixedTopK, true>(
            combined_x, rdma_recv_x, rdma_recv_flag, topk_idx, topk_weights,
            num_combined_tokens, num_topk, num_max_dispatch_tokens_per_rank);
        for (int expert = expert_begin + thread_id; expert < expert_end; expert += kNumThreads) {
            while (ld_acquire_sys_global(reinterpret_cast<const int*>(rdma_recv_flag + expert)) == 0) {
                __builtin_amdgcn_s_sleep(1);
            }
        }
    }
}

template <int kNumThreads, int kNumWarps, int kHidden>
__global__ __launch_bounds__(kNumThreads, 1) void
combine_send_ipc_fast_kernel(
    void* rdma_recv_x, int64_t* rdma_recv_flag,
    const void* x, const int* src_info, const int64_t* layout_range,
    int64_t* next_clean, int num_next_clean_int,
    int* next_global_atomic_counter, int* curr_clean_done, int* next_clean_done,
    void** nvl_buffer_ptrs, void* rdma_buffer_ptr,
    int num_max_dispatch_tokens_per_rank, int num_experts, int rank, int num_ranks,
    int x_row_stride_int4) {
    combine_send_ipc_fast_body<kNumThreads, kNumWarps, kHidden>(
        rdma_recv_x, rdma_recv_flag, x, src_info, layout_range,
        next_clean, num_next_clean_int,
        next_global_atomic_counter, curr_clean_done, next_clean_done,
        nvl_buffer_ptrs, rdma_buffer_ptr,
        num_max_dispatch_tokens_per_rank, num_experts, rank, num_ranks,
        x_row_stride_int4);
}

template <int kNumThreads, int kNumWarps, int kHidden, int kFixedTopK, bool kHasStats>
__global__ __launch_bounds__(kNumThreads, 1) void
combine_recv_ipc_fast_kernel(
    void* combined_x,
    const void* rdma_recv_x, const int64_t* rdma_recv_flag,
    const int64_t* topk_idx, const float* topk_weights,
    int* global_atomic_counter,
    int64_t* combine_wait_recv_cost_stats,
    int num_combined_tokens, int num_topk,
    int num_max_dispatch_tokens_per_rank,
    int num_experts, int rank, int num_ranks) {
    if constexpr (!kHasStats) {
        if (num_ranks == 1) {
            // Split send finished on this stream, including the next-buffer clear.
            combine_recv_reduce_loop<kNumWarps, kHidden, kFixedTopK, false>(
                combined_x, rdma_recv_x, rdma_recv_flag, topk_idx, topk_weights,
                num_combined_tokens, num_topk, num_max_dispatch_tokens_per_rank);
            return;
        }
    }
    combine_recv_wait_and_reduce<kNumThreads, kNumWarps, kHidden, kFixedTopK, kHasStats>(
        combined_x, rdma_recv_x, rdma_recv_flag, topk_idx, topk_weights,
        global_atomic_counter, combine_wait_recv_cost_stats,
        num_combined_tokens, num_topk, num_max_dispatch_tokens_per_rank,
        num_experts, rank, num_ranks);
}

template <int kNumThreads, int kNumWarps, int kHidden, int kFixedTopK, bool kHasStats>
__global__ __launch_bounds__(kNumThreads, 1) void
combine_full_ipc_fast_kernel(
    void* combined_x,
    void* rdma_recv_x, int64_t* rdma_recv_flag,
    const void* x, const int64_t* topk_idx, const float* topk_weights,
    const int* src_info, const int64_t* layout_range,
    int* global_atomic_counter,
    int64_t* combine_wait_recv_cost_stats,
    int64_t* next_clean, int num_next_clean_int,
    int* next_global_atomic_counter, int* curr_clean_done, int* next_clean_done,
    void** nvl_buffer_ptrs, void* rdma_buffer_ptr,
    int num_combined_tokens, int num_max_dispatch_tokens_per_rank,
    int num_topk, int num_experts, int rank, int num_ranks,
    int x_row_stride_int4) {
    combine_send_ipc_fast_body<kNumThreads, kNumWarps, kHidden>(
        rdma_recv_x, rdma_recv_flag, x, src_info, layout_range,
        next_clean, num_next_clean_int,
        next_global_atomic_counter, curr_clean_done, next_clean_done,
        nvl_buffer_ptrs, rdma_buffer_ptr,
        num_max_dispatch_tokens_per_rank, num_experts, rank, num_ranks,
        x_row_stride_int4);
    combine_recv_wait_and_reduce<kNumThreads, kNumWarps, kHidden, kFixedTopK, kHasStats>(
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
    void* workspace, void** nvl_buffer_ptrs, void* rdma_buffer_ptr,
    int num_device_sms, hipStream_t stream, int phases,
    int* next_global_atomic_counter, int* next_clean_done) {

    constexpr int kNumWarps = 12;
    constexpr int kNumThreads = kNumWarps * kWarpSize;
    const int num_sms = num_device_sms;
    auto* atomic_counter_per_expert = reinterpret_cast<int*>(workspace);
    auto* atomic_finish_counter_per_expert = atomic_counter_per_expert + num_experts;
    EP_HOST_ASSERT(num_experts * sizeof(int) * 2 <= NUM_WORKSPACE_BYTES - 128);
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
                atomic_counter_per_expert, atomic_finish_counter_per_expert,                    \
                next_clean, num_next_clean_int, next_global_atomic_counter, next_clean_done,    \
                nvl_buffer_ptrs, rdma_buffer_ptr, num_tokens, num_max_dispatch_tokens_per_rank, \
                num_topk, num_experts, rank, num_ranks, fp8_round_scale);                       \
        } else if (phases == LOW_LATENCY_RECV_PHASE) {                                          \
            auto fn = (quant_type == 1)                                                         \
                ? dispatch_recv_ipc_fast_kernel<kNumThreads, kNumWarps, H, 1>                   \
                : dispatch_recv_ipc_fast_kernel<kNumThreads, kNumWarps, H, 0>;                  \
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
                atomic_counter_per_expert, atomic_finish_counter_per_expert,                    \
                next_clean, num_next_clean_int, next_global_atomic_counter, next_clean_done,    \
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
    int* next_global_atomic_counter, int* curr_clean_done, int* next_clean_done) {

    constexpr int kSendWarps = 12;
    constexpr int kSendThreads = kSendWarps * kWarpSize;
    constexpr int kRecvWarps = 8;
    constexpr int kRecvThreads = kRecvWarps * kWarpSize;
    const int num_sms = num_device_sms;
    const bool has_stats = (combine_wait_recv_cost_stats != nullptr);
    EP_HOST_ASSERT(num_topk <= 16 and num_ranks <= NUM_MAX_NVL_PEERS);

#define LAUNCH_COMBINE_RECV_IPC_FAST(H, TOPK)                                                   \
    do {                                                                                        \
        SETUP_LAUNCH_CONFIG(num_sms, kRecvThreads, stream);                                     \
        auto fn = has_stats                                                                     \
            ? combine_recv_ipc_fast_kernel<kRecvThreads, kRecvWarps, H, TOPK, true>             \
            : combine_recv_ipc_fast_kernel<kRecvThreads, kRecvWarps, H, TOPK, false>;           \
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
            ? combine_full_ipc_fast_kernel<kSendThreads, kSendWarps, H, TOPK, true>             \
            : combine_full_ipc_fast_kernel<kSendThreads, kSendWarps, H, TOPK, false>;           \
        LAUNCH_KERNEL_NON_COOPERATIVE(&cfg, fn,                                                 \
            combined_x, rdma_recv_x, rdma_recv_flag, x, topk_idx, topk_weights,                 \
            src_info, layout_range, global_atomic_counter, combine_wait_recv_cost_stats,        \
            next_clean, num_next_clean_int, next_global_atomic_counter,                         \
            curr_clean_done, next_clean_done, nvl_buffer_ptrs, rdma_buffer_ptr,                 \
            num_combined_tokens, num_max_dispatch_tokens_per_rank,                              \
            num_topk, num_experts, rank, num_ranks, x_row_stride_int4);                         \
    } while (0)

#define COMBINE_IPC_FAST_CASE(H)                                                                \
    if (phases == LOW_LATENCY_SEND_PHASE) {                                                     \
        SETUP_LAUNCH_CONFIG(num_sms, kSendThreads, stream);                                     \
        LAUNCH_KERNEL_NON_COOPERATIVE(&cfg,                                                     \
            (combine_send_ipc_fast_kernel<kSendThreads, kSendWarps, H>),                        \
            rdma_recv_x, rdma_recv_flag, x, src_info, layout_range,                             \
            next_clean, num_next_clean_int, next_global_atomic_counter,                         \
            curr_clean_done, next_clean_done, nvl_buffer_ptrs, rdma_buffer_ptr,                 \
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
