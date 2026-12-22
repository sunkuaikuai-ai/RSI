#pragma once

namespace gfx93::decode::sparse_fp8::model1_opt {

constexpr int SQ3_UNION_MAIN_LIMIT = 384;
constexpr int SQ3_UNION_MAIN_SOLO_LIMIT = 1024;
constexpr int SQ3_UNION_EXTRA_LIMIT = 1024;

// Fast 256T per-3-token-group GPU union builder:
// Packs (key << 3) | mask3 into one 32-bit uint32_t hash table (8 KiB LDS) +
// 5 KiB coalesced staging, 4 barriers total, early disjoint bailout after t0+t1.
template<int HT_SIZE>
__global__ void __launch_bounds__(256, 4)
build_sq3_kv_union_kernel(const SparseAttnDecodeParams params, Sq6UnionMeta u) {
    static_assert(HT_SIZE == 1024 || HT_SIZE == 2048);
    constexpr uint32_t HT_MASK = static_cast<uint32_t>(HT_SIZE - 1);
    constexpr int ITEMS_PER_TID = HT_SIZE / 256;

    __shared__ uint32_t ht[HT_SIZE];
    __shared__ int s_out_ids[1024];
    __shared__ uint8_t s_out_masks[1028];
    __shared__ int s_warp_tot[4];
    __shared__ int s_total_unique;
    __shared__ int s_unique_est;

    const int grp = blockIdx.x;        // [0 .. num_reqs * 2 - 1]
    const int is_extra = blockIdx.y;   // 0 = main, 1 = extra
    if (grp >= u.num_reqs * 2) return;
    if (is_extra && params.extra_kv == nullptr) return;

    const int req = grp >> 1;
    const int tok_grp = grp & 1;
    const int t_base = tok_grp * 3;

    const int tid = threadIdx.x;
    const int lane = tid & 63;
    const int warp = tid >> 6;
    const int W = is_extra ? params.extra_topk : params.topk;
    const int out_cap = is_extra ? u.extra_cap : u.main_cap;
    const int max_lim = is_extra
        ? SQ3_UNION_EXTRA_LIMIT
        : (params.extra_kv == nullptr ? SQ3_UNION_MAIN_SOLO_LIMIT : SQ3_UNION_MAIN_LIMIT);
    const int limit = min(out_cap, max_lim);

    int* out_ids = (is_extra ? u.extra_ids : u.main_ids) + static_cast<int64_t>(grp) * out_cap;
    uint8_t* out_masks = (is_extra ? u.extra_masks : u.main_masks) + static_cast<int64_t>(grp) * out_cap;
    int* out_len_ptr = (is_extra ? u.extra_lens : u.main_lens) + grp;

    const int* base_ptr = is_extra ? params.extra_indices : params.indices;
    const int64_t req_stride = u.flat_mode
        ? static_cast<int64_t>(6) * (is_extra ? params.stride_extra_indices_b : params.stride_indices_b)
        : static_cast<int64_t>(is_extra ? params.stride_extra_indices_b : params.stride_indices_b);
    const int64_t tok_stride = u.flat_mode
        ? static_cast<int64_t>(is_extra ? params.stride_extra_indices_b : params.stride_indices_b)
        : static_cast<int64_t>(is_extra ? params.stride_extra_indices_s_q : params.stride_indices_s_q);
    const int* len_arr = is_extra ? params.extra_topk_length : params.topk_length;

    int lens[3];
    #pragma unroll
    for (int s = 0; s < 3; ++s) {
        int l = W;
        if (len_arr != nullptr) {
            const int t_abs = t_base + s;
            l = u.flat_mode ? len_arr[req * 6 + t_abs] : len_arr[req];
        }
        lens[s] = max(0, min(l, W));
    }

    uint4* ht4 = reinterpret_cast<uint4*>(ht);
    const uint4 empty4 = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
    #pragma unroll
    for (int k = 0; k < HT_SIZE / (256 * 4); ++k) {
        ht4[tid + k * 256] = empty4;
    }
    if (tid == 0) s_unique_est = 0;
    __syncthreads();

    const int* grp_base = base_ptr + static_cast<int64_t>(req) * req_stride + static_cast<int64_t>(t_base) * tok_stride;

    auto insert_key = [&](int key, uint32_t bit, int& local_new) {
        if (key < 0 || key >= 0x1FFFFFFF) return;
        const uint32_t ukey = static_cast<uint32_t>(key);
        const uint32_t shifted = ukey << 3;
        uint32_t slot = (ukey * 2654435761u) & HT_MASK;
        #pragma unroll 1
        for (int probe = 0; probe < HT_SIZE; ++probe) {
            uint32_t cur = ht[slot];
            if (cur == 0xFFFFFFFFu) {
                uint32_t prev = atomicCAS(&ht[slot], 0xFFFFFFFFu, shifted | bit);
                if (prev == 0xFFFFFFFFu) {
                    ++local_new;
                    return;
                }
                cur = prev;
            }
            if ((cur >> 3) == ukey) {
                if ((cur & bit) != bit) {
                    atomicOr(&ht[slot], bit);
                }
                return;
            }
            slot = (slot + 1u) & HT_MASK;
        }
    };

    int local_new = 0;
    {
        const int sub_s = warp >> 1;
        const int half_tid = tid & 127;
        const int l_s = lens[sub_s];
        const int* ptr_s = grp_base + static_cast<int64_t>(sub_s) * tok_stride;
        const uint32_t bit_s = 1u << sub_s;
        for (int j = half_tid; j < l_s; j += 128) {
            insert_key(ptr_s[j], bit_s, local_new);
        }
    }
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) local_new += __shfl_xor(local_new, off, 64);
    if (lane == 0 && local_new > 0) atomicAdd(&s_unique_est, local_new);
    __syncthreads();

    if (s_unique_est > limit || (s_unique_est == limit && lens[2] > 0)) {
        if (tid == 0) *out_len_ptr = -1;
        return;
    }

    local_new = 0;
    {
        const int l_2 = lens[2];
        const int* ptr_2 = grp_base + static_cast<int64_t>(2) * tok_stride;
        for (int j = tid; j < l_2; j += 256) {
            insert_key(ptr_2[j], 4u, local_new);
        }
    }
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) local_new += __shfl_xor(local_new, off, 64);
    if (lane == 0 && local_new > 0) atomicAdd(&s_unique_est, local_new);
    __syncthreads();

    if (s_unique_est > limit) {
        if (tid == 0) *out_len_ptr = -1;
        return;
    }

    uint32_t vals[ITEMS_PER_TID];
    int local_cnt = 0;
    #pragma unroll
    for (int k = 0; k < ITEMS_PER_TID; ++k) {
        const uint32_t e = ht[tid + k * 256];
        vals[k] = e;
        if (e != 0xFFFFFFFFu) ++local_cnt;
    }

    int warp_scan = local_cnt;
    #pragma unroll
    for (int off = 1; off < 64; off <<= 1) {
        const int up = __shfl_up(warp_scan, off, 64);
        if (lane >= off) warp_scan += up;
    }
    if (lane == 63) s_warp_tot[warp] = warp_scan;
    __syncthreads();

    if (warp == 0) {
        int w_val = (lane < 4) ? s_warp_tot[lane] : 0;
        int w_scan = w_val;
        #pragma unroll
        for (int off = 1; off < 4; off <<= 1) {
            const int up = __shfl_up(w_scan, off, 64);
            if (lane >= off) w_scan += up;
        }
        if (lane < 4) s_warp_tot[lane] = w_scan - w_val;
        if (lane == 3) s_total_unique = w_scan;
    }
    __syncthreads();

    const int total = s_total_unique;
    if (total > limit) {
        if (tid == 0) *out_len_ptr = -1;
        return;
    }

    int write_pos = s_warp_tot[warp] + warp_scan - local_cnt;
    #pragma unroll
    for (int k = 0; k < ITEMS_PER_TID; ++k) {
        const uint32_t e = vals[k];
        if (e != 0xFFFFFFFFu) {
            s_out_ids[write_pos] = static_cast<int>(e >> 3);
            s_out_masks[write_pos] = static_cast<uint8_t>(e & 7u);
            ++write_pos;
        }
    }
    if (tid < 4 && total + tid < 1028) s_out_masks[total + tid] = 0;
    __syncthreads();

    if (tid == 0) *out_len_ptr = total;
    for (int j = tid; j < total; j += 256) {
        out_ids[j] = s_out_ids[j];
    }
    const int n4 = (total + 3) >> 2;
    uint32_t* out_m32 = reinterpret_cast<uint32_t*>(out_masks);
    const uint32_t* sm_m32 = reinterpret_cast<const uint32_t*>(s_out_masks);
    for (int j = tid; j < n4; j += 256) {
        out_m32[j] = sm_m32[j];
    }
}

__device__ __forceinline__ void sq3_mma16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    const Element* ap0 = reinterpret_cast<const Element*>(&a0);
    const Element* ap1 = reinterpret_cast<const Element*>(&a1);
    const Element* bp0 = reinterpret_cast<const Element*>(&b0);
    const Element* bp1 = reinterpret_cast<const Element*>(&b1);
    cute::GFX928_16x16x16_F32BF16BF16F32_NT::fma(
        d0, d1, d2, d3,
        ap0[0], ap0[1], ap1[0], ap1[1],
        bp0[0], bp0[1], bp1[0], bp1[1],
        d0, d1, d2, d3);
}

__device__ __forceinline__ void sq3_transpose4x4(
    int g, uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3) {
    const bool p1 = (g & 1) != 0;
    const uint32_t r0 = __shfl_xor(p1 ? w0 : w1, 16, 64);
    if (p1) w0 = r0; else w1 = r0;
    const uint32_t r1 = __shfl_xor(p1 ? w2 : w3, 16, 64);
    if (p1) w2 = r1; else w3 = r1;
    const bool p2 = (g & 2) != 0;
    const uint32_t q0 = __shfl_xor(p2 ? w0 : w2, 32, 64);
    if (p2) w0 = q0; else w2 = q0;
    const uint32_t q1 = __shfl_xor(p2 ? w1 : w3, 32, 64);
    if (p2) w1 = q1; else w3 = q1;
}

__device__ __forceinline__ void sq3_dequant_fp8x4_u32(
    uint32_t fp8x4, float scale_f, uint32_t& out01, uint32_t& out23) {
    Element e0, e1, e2, e3;
    dequant_fp8x4_rtz(fp8x4, scale_f, e0, e1, e2, e3);
    out01 = static_cast<uint32_t>(e0.raw()) | (static_cast<uint32_t>(e1.raw()) << 16);
    out23 = static_cast<uint32_t>(e2.raw()) | (static_cast<uint32_t>(e3.raw()) << 16);
}

__device__ __forceinline__ uint16_t sq3_f32_to_bf16_rtne(float v) {
    auto pk = __builtin_hcu_cvt_pk_bf16_f32(0, v, 0, v, 0);
    return static_cast<uint16_t>(reinterpret_cast<const uint32_t&>(pk) & 0xFFFFu);
}

// ============================================================================
// K-Partitioned 256T (2 CTAs/CU = 128 slots!) 3-Token Fused Kernel (`Sq3_Fused`):
// - Each of 4 warps w in [0..3] owns K-dims [128*w .. 128*w+128) & V-dims [128*w .. 128*w+128):
//   -> Q is ONLY 16 VGPRs/token (3 * 16 = 48 VGPRs total, NOT 192!)
//   -> O is ONLY 32 VGPRs/token (3 * 32 = 96 VGPRs total!)
//   -> KV HBM reads & dequant are split 4 ways (ZERO tOsV cross-warp LDS exchange!)
//   -> Warp-private V transpose in 4.1 KiB/warp LDS (ZERO s_barrier!)
// - Processes 32 KV rows per half-block so total LDS = 29,248 B <= 32 KiB (2 CTAs/CU)!
// - Handles union mask, zero-union broadcast, and automatic per-group disjoint fallback!
// ============================================================================
struct Sq3SharedPlan {
    union {
        // Phase QK -> Barrier 1 -> Softmax reads
        // [4 warps][3 tokens][32 kv][17 padded heads] -> 4*3*32*17*4 = 26,112 B? Wait:
        // Use [4 warps][3 tokens][32 kv][16 heads] padded by +1 warp stride or [4][3*32*16+1]:
        // Better: [4][1536] is 24,576 B; actually 32 kv * 16 heads = 512 per tok ->
        // stride 1537 floats between warps avoids ALL 32-bank conflicts! Size = 4*1537*4 = 24,592 B.
        float s_part[4 * 1537];
        // Phase PV (wave-private, 4.16 KiB/warp = 16,640 B < 24,592 B)
        uint16_t s_vw[4][16][130];
    };
    // Separate region [24,592 .. 28,240 B) so Softmax never collides with s_part or s_vw!
    uint16_t s_p[3][16][32];    // 3,072 B
    float s_scale[3][16];       // 192 B
    float s_row_max[3][16];     // 192 B
    float s_row_sum[3][16];     // 192 B
};

template<bool HAVE_TOPK_LENGTH, bool USE_UNION_MASK>
__global__ void __launch_bounds__(256, 2)
flash_fwd_model1_sq3_fused_kernel(
    const SparseAttnDecodeParams params,
    const int* __restrict__ union_main_ids,
    const uint8_t* __restrict__ union_main_masks,
    const int* __restrict__ union_main_lens,
    int union_main_cap,
    const int* __restrict__ union_extra_ids,
    const uint8_t* __restrict__ union_extra_masks,
    const int* __restrict__ union_extra_lens,
    int union_extra_cap,
    int num_reqs,
    int flat_sq6) {
#if defined(__gfx938__)
    const int tidx = threadIdx.x;
    const int lane = tidx & 63;
    const int warp = __builtin_amdgcn_readfirstlane(tidx >> 6);
    const int r = lane & 15;       // row in 16x16 (head for Q/O/sP, KV_row for K/V)
    const int g = lane >> 4;       // 0..3 (4-elem K group in A/B, 4-col in C)

    const int fixed_num_splits = params.fixed_num_splits;
    const int split_linear_idx = blockIdx.z;
    const int split_idx = split_linear_idx % fixed_num_splits;
    const int req = split_linear_idx / fixed_num_splits;
    if constexpr (USE_UNION_MASK) {
        if (req >= num_reqs) return;
    } else {
        if (req >= params.b) return;
    }

    const int head_start = blockIdx.x * 16;
    const int tok_grp = blockIdx.y;   // 0 or 1
    const int t_base = tok_grp * 3;
    const int union_grp = req * 2 + tok_grp;

    int out_b[3];
    int out_sq[3];
    #pragma unroll
    for (int s = 0; s < 3; ++s) {
        const int t_abs = t_base + s;
        if constexpr (USE_UNION_MASK) {
            out_b[s] = flat_sq6 ? (req * 6 + t_abs) : req;
            out_sq[s] = flat_sq6 ? 0 : t_abs;
        } else {
            out_b[s] = req;
            out_sq[s] = t_abs;
        }
    }

    extern __shared__ char shared_memory[];
    Sq3SharedPlan& plan = *reinterpret_cast<Sq3SharedPlan*>(shared_memory);

    // Load Q[0..2] partitioned across warps: warp w owns dims [128*w .. 128*w + 128)
    // Each of 8 slices (16 dims) is 4 bf16 = uint2 per lane (16 VGPRs per token!)
    uint2 q0[8], q1[8], q2[8];
    const bool valid_head = (head_start + r < params.h_q);
    auto load_q_tok = [&](int s_tok, uint2 (&qdst)[8]) {
        const int64_t row_off = static_cast<int64_t>(out_b[s_tok]) * params.stride_q_b
                              + static_cast<int64_t>(head_start + r) * params.stride_q_h_q
                              + static_cast<int64_t>(out_sq[s_tok]) * params.stride_q_s_q
                              + static_cast<int64_t>(warp) * 128 + g * 4;
        const Element* qp = reinterpret_cast<const Element*>(params.q) + row_off;
        if (valid_head) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                qdst[k] = *reinterpret_cast<const uint2*>(qp + k * 16);
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) qdst[k] = make_uint2(0u, 0u);
        }
    };
    load_q_tok(0, q0);
    load_q_tok(1, q1);
    load_q_tok(2, q2);

    // Output accumulators: 8 N-tiles (16 dims each -> 128 dims/warp), 4 floats each = 32 VGPRs/token
    float acc_o0[8][4], acc_o1[8][4], acc_o2[8][4];
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc_o0[n][j] = 0.0f;
            acc_o1[n][j] = 0.0f;
            acc_o2[n][j] = 0.0f;
        }
    }

    if (tidx < 48) {
        const int s = tidx >> 4;
        const int h = tidx & 15;
        plan.s_row_max[s][h] = -INFINITY;
        plan.s_row_sum[s][h] = 0.0f;
    }

    KvAddrHelper kv_main, kv_extra;
    kv_main.init(params, false);
    if (params.extra_kv != nullptr) kv_extra.init(params, true);

    int topk_len = 0, extra_len = 0;
    const int* gIndices = nullptr;
    const uint8_t* gMasks = nullptr;
    const int* gExtraIndices = nullptr;
    const uint8_t* gExtraMasks = nullptr;
    bool use_union_path = true;

    if constexpr (USE_UNION_MASK) {
        topk_len = union_main_lens[union_grp];
        gIndices = union_main_ids + static_cast<int64_t>(union_grp) * union_main_cap;
        gMasks = union_main_masks + static_cast<int64_t>(union_grp) * union_main_cap;
        if (params.extra_kv != nullptr) {
            extra_len = union_extra_lens[union_grp];
            gExtraIndices = union_extra_ids + static_cast<int64_t>(union_grp) * union_extra_cap;
            gExtraMasks = union_extra_masks + static_cast<int64_t>(union_grp) * union_extra_cap;
        }
        use_union_path = (topk_len >= 0 && extra_len >= 0);
    } else {
        topk_len = HAVE_TOPK_LENGTH ? min(__ldg(params.topk_length + req), params.topk) : params.topk;
        topk_len = max(topk_len, 0);
        gIndices = params.indices + static_cast<int64_t>(req) * params.stride_indices_b;
        if (params.extra_kv != nullptr) {
            extra_len = params.extra_topk_length ? min(__ldg(params.extra_topk_length + req), params.extra_topk) : params.extra_topk;
            extra_len = max(extra_len, 0);
            gExtraIndices = params.extra_indices + static_cast<int64_t>(req) * params.stride_extra_indices_b;
        }
    }

    // Core 32-KV-row half-block processor: supports 1 token (disjoint sub) or all 3 fused!
    auto process_kv32_half = [&](int s_mode,  // -1 = all 3 fused; 0/1/2 = disjoint single token
                                 const KvAddrHelper& kv_helper,
                                 const int* idx_ptr,
                                 const uint8_t* msk_ptr,
                                 int seg_len,
                                 int half_pos_base,
                                 bool need_end_barrier) {
        // Load 32 token IDs + 3-bit masks across lanes 0..31 of each warp
        int tok32 = -1;
        uint8_t msk32 = 0u;
        if (lane < 32) {
            const int pos = half_pos_base + lane;
            if (pos < seg_len) {
                tok32 = idx_ptr[pos];
                if (tok32 >= 0) {
                    if (msk_ptr != nullptr) msk32 = msk_ptr[pos];
                    else msk32 = 0x7u;
                }
            }
        }
        const uint32_t m0 = static_cast<uint32_t>(__ballot((tok32 >= 0) && ((msk32 & 1u) != 0)));
        const uint32_t m1 = static_cast<uint32_t>(__ballot((tok32 >= 0) && ((msk32 & 2u) != 0)));
        const uint32_t m2 = static_cast<uint32_t>(__ballot((tok32 >= 0) && ((msk32 & 4u) != 0)));
        if (s_mode < 0 && (m0 | m1 | m2) == 0u) return;
        if (s_mode == 0 && m0 == 0u) return;
        if (s_mode == 1 && m1 == 0u) return;
        if (s_mode == 2 && m2 == 0u) return;

        // Per-lane KV loads for 2 x 16-row tiles (t_kv = 0, 1):
        // Each 16-row tile uses 4 lanes (g=0..3) per row r (0..15) -> 64 B coalesced per sector!
        uint4 kv_raw0[2], kv_raw1[2], kv_raw2_rope[2];
        float sc0[2], sc1[2];
        #pragma unroll
        for (int t_kv = 0; t_kv < 2; ++t_kv) {
            const int my_tok = __shfl(tok32, r + t_kv * 16, 64);
            if (my_tok >= 0) {
                const uint8_t* dp; const uint8_t* sp;
                kv_helper.token_ptrs(my_tok, dp, sp);
                const uint32_t sc_word = *reinterpret_cast<const uint32_t*>(sp + (warp == 3 ? 4 : warp * 2));
                if (warp < 3) {
                    sc0[t_kv] = unpack_e8m0(sc_word, 0);
                    sc1[t_kv] = unpack_e8m0(sc_word, 1);
                    kv_raw0[t_kv] = *reinterpret_cast<const uint4*>(dp + warp * 128 + g * 16);
                    kv_raw1[t_kv] = *reinterpret_cast<const uint4*>(dp + warp * 128 + 64 + g * 16);
                } else {
                    sc0[t_kv] = unpack_e8m0(sc_word, 2);
                    sc1[t_kv] = 1.0f;
                    kv_raw0[t_kv] = *reinterpret_cast<const uint4*>(dp + 384 + g * 16);
                    kv_raw1[t_kv] = *reinterpret_cast<const uint4*>(dp + 448 + g * 16);
                    kv_raw2_rope[t_kv] = *reinterpret_cast<const uint4*>(dp + 448 + 64 + g * 16);
                }
            } else {
                sc0[t_kv] = 0.0f;
                sc1[t_kv] = 0.0f;
                kv_raw0[t_kv] = {0, 0, 0, 0};
                kv_raw1[t_kv] = {0, 0, 0, 0};
                kv_raw2_rope[t_kv] = {0, 0, 0, 0};
            }
        }

        // ---- Step 1: QK^T across 2 x 16-row KV tiles into s_part ----
        float s0[2][4], s1[2][4], s2[2][4];
        #pragma unroll
        for (int t_kv = 0; t_kv < 2; ++t_kv) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                s0[t_kv][j] = 0.0f;
                s1[t_kv][j] = 0.0f;
                s2[t_kv][j] = 0.0f;
            }
            // Sub-chunk 0 (dims [128*w .. +63] -> 4 slices of 16 dims)
            {
                uint32_t u0 = kv_raw0[t_kv].x, u1 = kv_raw0[t_kv].y, u2 = kv_raw0[t_kv].z, u3 = kv_raw0[t_kv].w;
                sq3_transpose4x4(g, u0, u1, u2, u3);
                uint32_t words[4] = {u0, u1, u2, u3};
                const float sc = sc0[t_kv];
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    uint32_t k01, k23;
                    sq3_dequant_fp8x4_u32(words[ks], sc, k01, k23);
                    if (s_mode < 0 || s_mode == 0) sq3_mma16(s0[t_kv][0], s0[t_kv][1], s0[t_kv][2], s0[t_kv][3], q0[ks].x, q0[ks].y, k01, k23);
                    if (s_mode < 0 || s_mode == 1) sq3_mma16(s1[t_kv][0], s1[t_kv][1], s1[t_kv][2], s1[t_kv][3], q1[ks].x, q1[ks].y, k01, k23);
                    if (s_mode < 0 || s_mode == 2) sq3_mma16(s2[t_kv][0], s2[t_kv][1], s2[t_kv][2], s2[t_kv][3], q2[ks].x, q2[ks].y, k01, k23);
                }
            }
            // Sub-chunk 1 (dims [128*w+64 .. +127] -> FP8 for w<3, BF16 RoPE for w==3!)
            if (warp < 3) {
                uint32_t u0 = kv_raw1[t_kv].x, u1 = kv_raw1[t_kv].y, u2 = kv_raw1[t_kv].z, u3 = kv_raw1[t_kv].w;
                sq3_transpose4x4(g, u0, u1, u2, u3);
                uint32_t words[4] = {u0, u1, u2, u3};
                const float sc = sc1[t_kv];
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    uint32_t k01, k23;
                    sq3_dequant_fp8x4_u32(words[ks], sc, k01, k23);
                    if (s_mode < 0 || s_mode == 0) sq3_mma16(s0[t_kv][0], s0[t_kv][1], s0[t_kv][2], s0[t_kv][3], q0[4 + ks].x, q0[4 + ks].y, k01, k23);
                    if (s_mode < 0 || s_mode == 1) sq3_mma16(s1[t_kv][0], s1[t_kv][1], s1[t_kv][2], s1[t_kv][3], q1[4 + ks].x, q1[4 + ks].y, k01, k23);
                    if (s_mode < 0 || s_mode == 2) sq3_mma16(s2[t_kv][0], s2[t_kv][1], s2[t_kv][2], s2[t_kv][3], q2[4 + ks].x, q2[4 + ks].y, k01, k23);
                }
            } else {
                // Warp 3 RoPE: kv_raw1 holds dims 448..479 (g*8 .. g*8+7 bf16 = 4 uint32_t pairs per lane!)
                // Wait: 64 bf16 = 128 bytes across 4 lanes g=0..3 -> each 16B uint4 is 8 bf16 (4 uint32 pairs of 2 bf16).
                // Across g=0..3: slices 4,5 (32 bf16 = kv_raw1), slices 6,7 (32 bf16 = kv_raw2_rope)!
                // For slice 4 (dims 448..463) & slice 5 (dims 464..479):
                // g=0 holds slice4[0..7], g=1 holds slice4[8..15], g=2 holds slice5[0..7], g=3 holds slice5[8..15]!
                auto run_rope32 = [&](const uint4& r4, int q_off) {
                    // Notice in 16 dims = 8 bf16 = 4 uint32:
                    // Even (g=0,2) holds dims 0..7 (uint32 x,y for sub0..3 and z,w for sub4..7? No: x,y = dims 0..3 -> ks0; z,w = dims 4..7 -> ks0 or ks1!).
                    // Across 4 lanes g=0..3, transpose 4x4 of (x,y,z,w) puts 1 uint32 per lane -> wait: each slice wants TWO uint32 (8 bytes = 4 bf16) per lane!
                    // Using TWO 4x4 transposes or direct shuffle? Wait:
                    // Lane (r + 16*g) has r4 = (x,y,z,w) = 8 bf16 = 4 pairs of 2 bf16!
                    // For ks=0 (slice q_off+0, 16 bf16):
                    //   lanes g=0..3 need: g=0 -> d0..3 (src g=0: x,y); g=1 -> d4..7 (src g=0: z,w); g=2 -> d8..11 (src g=1: x,y); g=3 -> d12..15 (src g=1: z,w)!
                    // For ks=1 (slice q_off+1, 16 bf16):
                    //   g=0 -> src g=2: x,y; g=1 -> src g=2: z,w; g=2 -> src g=3: x,y; g=3 -> src g=3: z,w!
                    uint32_t k0_lo = __shfl((g & 1) ? r4.z : r4.x, r + ((g >> 1) + 0) * 16, 64);
                    uint32_t k0_hi = __shfl((g & 1) ? r4.w : r4.y, r + ((g >> 1) + 0) * 16, 64);
                    uint32_t k1_lo = __shfl((g & 1) ? r4.z : r4.x, r + ((g >> 1) + 2) * 16, 64);
                    uint32_t k1_hi = __shfl((g & 1) ? r4.w : r4.y, r + ((g >> 1) + 2) * 16, 64);
                    // Wait: in __shfl(val, src_lane), EVERY lane evaluates `(g & 1) ? r4.z : r4.x` using ITS OWN g!
                    // Wait: src lane g=0 wants r4.x sent to dst g=0 AND r4.z sent to dst g=1!
                    // So dst g=1 needs src's .z while src g=0 has (g&1)==0! Therefore pass BOTH x/z in two separate __shfl OR select on dst g AFTER fetching both!
                    // Cleanest (only 4 shfls, ZERO divergence!):
                    uint32_t ax = __shfl(r4.x, r + (g >> 1) * 16, 64);
                    uint32_t ay = __shfl(r4.y, r + (g >> 1) * 16, 64);
                    uint32_t az = __shfl(r4.z, r + (g >> 1) * 16, 64);
                    uint32_t aw = __shfl(r4.w, r + (g >> 1) * 16, 64);
                    uint32_t k00 = (g & 1) ? az : ax;
                    uint32_t k01 = (g & 1) ? aw : ay;
                    if (s_mode < 0 || s_mode == 0) sq3_mma16(s0[t_kv][0], s0[t_kv][1], s0[t_kv][2], s0[t_kv][3], q0[q_off].x, q0[q_off].y, k00, k01);
                    if (s_mode < 0 || s_mode == 1) sq3_mma16(s1[t_kv][0], s1[t_kv][1], s1[t_kv][2], s1[t_kv][3], q1[q_off].x, q1[q_off].y, k00, k01);
                    if (s_mode < 0 || s_mode == 2) sq3_mma16(s2[t_kv][0], s2[t_kv][1], s2[t_kv][2], s2[t_kv][3], q2[q_off].x, q2[q_off].y, k00, k01);

                    uint32_t bx = __shfl(r4.x, r + ((g >> 1) + 2) * 16, 64);
                    uint32_t by = __shfl(r4.y, r + ((g >> 1) + 2) * 16, 64);
                    uint32_t bz = __shfl(r4.z, r + ((g >> 1) + 2) * 16, 64);
                    uint32_t bw = __shfl(r4.w, r + ((g >> 1) + 2) * 16, 64);
                    uint32_t k10 = (g & 1) ? bz : bx;
                    uint32_t k11 = (g & 1) ? bw : by;
                    if (s_mode < 0 || s_mode == 0) sq3_mma16(s0[t_kv][0], s0[t_kv][1], s0[t_kv][2], s0[t_kv][3], q0[q_off + 1].x, q0[q_off + 1].y, k10, k11);
                    if (s_mode < 0 || s_mode == 1) sq3_mma16(s1[t_kv][0], s1[t_kv][1], s1[t_kv][2], s1[t_kv][3], q1[q_off + 1].x, q1[q_off + 1].y, k10, k11);
                    if (s_mode < 0 || s_mode == 2) sq3_mma16(s2[t_kv][0], s2[t_kv][1], s2[t_kv][2], s2[t_kv][3], q2[q_off + 1].x, q2[q_off + 1].y, k10, k11);
                };
                run_rope32(kv_raw1[t_kv], 4);
                run_rope32(kv_raw2_rope[t_kv], 6);
            }
        }

        // Write partial scores to s_part[warp * 1537 + s * 512 + kv * 16 + head]
        // Note: in sq3_mma16, row (M=head) = r (0..15), col (N=kv) = t_kv*16 + g*4 + (0..3)!
        float* wp_base = plan.s_part + warp * 1537;
        #pragma unroll
        for (int t_kv = 0; t_kv < 2; ++t_kv) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int kv = t_kv * 16 + g * 4 + j;
                const int off = kv * 16 + r;
                if (s_mode < 0 || s_mode == 0) wp_base[0 * 512 + off] = s0[t_kv][j];
                if (s_mode < 0 || s_mode == 1) wp_base[1 * 512 + off] = s1[t_kv][j];
                if (s_mode < 0 || s_mode == 2) wp_base[2 * 512 + off] = s2[t_kv][j];
            }
        }
        asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier" ::: "memory");

        // ---- Step 2: Parallel 32-lane Reduction + Online Softmax across 4 warps ----
        // Each warp w owns heads [w*4 .. w*4+3]: half 0 (lane<32) owns h+0 & h+2; half 1 owns h+1 & h+3!
        const int kv = lane & 31;
        const int half = lane >> 5;
        auto do_softmax_head = [&](int s_tok, int h, uint32_t valid_bits) {
            const bool is_valid = ((valid_bits >> kv) & 1u) != 0u;
            const int off = s_tok * 512 + kv * 16 + h;
            float val = is_valid
                ? (plan.s_part[0 * 1537 + off] + plan.s_part[1 * 1537 + off] +
                   plan.s_part[2 * 1537 + off] + plan.s_part[3 * 1537 + off])
                : -INFINITY;
            float cur_max = val;
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) cur_max = fmaxf(cur_max, __shfl_xor(cur_max, m, 64));
            const float rmax_prev = plan.s_row_max[s_tok][h];
            const float new_max = fmaxf(rmax_prev, cur_max);
            const float sc_o = (rmax_prev == -INFINITY)
                ? 0.0f
                : __builtin_amdgcn_exp2f((rmax_prev - new_max) * params.sm_scale_div_log2);
            const float max_scaled = (new_max == -INFINITY) ? 0.0f : (new_max * params.sm_scale_div_log2);
            const float p = (val == -INFINITY)
                ? 0.0f
                : __builtin_amdgcn_exp2f(fmaf(val, params.sm_scale_div_log2, -max_scaled));
            float cur_sum = p;
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) cur_sum += __shfl_xor(cur_sum, m, 64);

            plan.s_p[s_tok][h][kv] = sq3_f32_to_bf16_rtne(p);
            if (kv == 0) {
                plan.s_row_max[s_tok][h] = new_max;
                plan.s_row_sum[s_tok][h] = plan.s_row_sum[s_tok][h] * sc_o + cur_sum;
                plan.s_scale[s_tok][h] = sc_o;
            }
        };

        const int ha = warp * 4 + half;
        const int hb = warp * 4 + 2 + half;
        if (s_mode < 0 || s_mode == 0) { do_softmax_head(0, ha, m0); do_softmax_head(0, hb, m0); }
        if (s_mode < 0 || s_mode == 1) { do_softmax_head(1, ha, m1); do_softmax_head(1, hb, m1); }
        if (s_mode < 0 || s_mode == 2) { do_softmax_head(2, ha, m2); do_softmax_head(2, hb, m2); }
        asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier" ::: "memory");

        // ---- Step 3: Rescale acc_o + PV accumulation (wave-private s_vw, ZERO s_barrier!) ----
        if (s_mode < 0 || s_mode == 0) {
            const float sc = plan.s_scale[0][r];
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) acc_o0[n][j] *= sc;
            }
        }
        if (s_mode < 0 || s_mode == 1) {
            const float sc = plan.s_scale[1][r];
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) acc_o1[n][j] *= sc;
            }
        }
        if (s_mode < 0 || s_mode == 2) {
            const float sc = plan.s_scale[2][r];
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) acc_o2[n][j] *= sc;
            }
        }

        auto write_v_fp8_16rows = [&](const uint4& raw4, int col_off, float sc) {
            uint16_t* dst = &plan.s_vw[warp][r][col_off + g * 16];
            #pragma unroll
            for (int w_i = 0; w_i < 4; ++w_i) {
                const uint32_t word = (w_i == 0) ? raw4.x : (w_i == 1) ? raw4.y : (w_i == 2) ? raw4.z : raw4.w;
                uint32_t o01, o23;
                dequant_fp8x4_rtz(word, sc,
                    reinterpret_cast<Element*>(dst + w_i * 4)[0],
                    reinterpret_cast<Element*>(dst + w_i * 4)[1],
                    reinterpret_cast<Element*>(dst + w_i * 4)[2],
                    reinterpret_cast<Element*>(dst + w_i * 4)[3]);
            }
        };

        #pragma unroll
        for (int t_kv = 0; t_kv < 2; ++t_kv) {
            write_v_fp8_16rows(kv_raw0[t_kv], 0, sc0[t_kv]);
            if (warp < 3) {
                write_v_fp8_16rows(kv_raw1[t_kv], 64, sc1[t_kv]);
            } else {
                // kv_raw1/kv_raw2_rope hold BF16 dims 448..511 -> col_off 64..127 in s_vw[3][r][64 + g*8 + ...]
                *reinterpret_cast<uint4*>(&plan.s_vw[3][r][64 + g * 8]) = kv_raw1[t_kv];
                *reinterpret_cast<uint4*>(&plan.s_vw[3][r][96 + g * 8]) = kv_raw2_rope[t_kv];
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");  // Wave-private! Zero barrier!

            const int kv_base = t_kv * 16 + g * 4;
            uint32_t p0_lo = 0u, p0_hi = 0u, p1_lo = 0u, p1_hi = 0u, p2_lo = 0u, p2_hi = 0u;
            if (s_mode < 0 || s_mode == 0) {
                uint2 pv = *reinterpret_cast<const uint2*>(&plan.s_p[0][r][kv_base]);
                p0_lo = pv.x; p0_hi = pv.y;
            }
            if (s_mode < 0 || s_mode == 1) {
                uint2 pv = *reinterpret_cast<const uint2*>(&plan.s_p[1][r][kv_base]);
                p1_lo = pv.x; p1_hi = pv.y;
            }
            if (s_mode < 0 || s_mode == 2) {
                uint2 pv = *reinterpret_cast<const uint2*>(&plan.s_p[2][r][kv_base]);
                p2_lo = pv.x; p2_hi = pv.y;
            }

            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int d_col = n * 16 + r;
                const uint32_t v0 = static_cast<uint32_t>(plan.s_vw[warp][g * 4 + 0][d_col]);
                const uint32_t v1 = static_cast<uint32_t>(plan.s_vw[warp][g * 4 + 1][d_col]);
                const uint32_t v2 = static_cast<uint32_t>(plan.s_vw[warp][g * 4 + 2][d_col]);
                const uint32_t v3 = static_cast<uint32_t>(plan.s_vw[warp][g * 4 + 3][d_col]);
                const uint32_t b0 = v0 | (v1 << 16);
                const uint32_t b1 = v2 | (v3 << 16);
                if (s_mode < 0 || s_mode == 0) sq3_mma16(acc_o0[n][0], acc_o0[n][1], acc_o0[n][2], acc_o0[n][3], p0_lo, p0_hi, b0, b1);
                if (s_mode < 0 || s_mode == 1) sq3_mma16(acc_o1[n][0], acc_o1[n][1], acc_o1[n][2], acc_o1[n][3], p1_lo, p1_hi, b0, b1);
                if (s_mode < 0 || s_mode == 2) sq3_mma16(acc_o2[n][0], acc_o2[n][1], acc_o2[n][2], acc_o2[n][3], p2_lo, p2_hi, b0, b1);
            }
        }
        if (need_end_barrier) {
            asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier" ::: "memory");
        }
    };

    if constexpr (USE_UNION_MASK) {
        if (!use_union_path) {
            // Automatic disjoint fallback in the SAME kernel (0 extra empty-launch cost!)
            for (int sub = 0; sub < 3; ++sub) {
                if (tidx < 48) {
                    const int s = tidx >> 4;
                    const int h = tidx & 15;
                    plan.s_row_max[s][h] = -INFINITY;
                    plan.s_row_sum[s][h] = 0.0f;
                }
                asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier" ::: "memory");
                const int b_idx = out_b[sub];
                const int sq_idx = out_sq[sub];
                int d_topk_len = HAVE_TOPK_LENGTH ? min(__ldg(params.topk_length + b_idx), params.topk) : params.topk;
                d_topk_len = max(d_topk_len, 0);
                const int d_orig_blks = max(ku::ceil(d_topk_len, TOPK_BLOCK_SIZE), TOPK_BLOCK_SIZE) / TOPK_BLOCK_SIZE;
                const int* d_idx = params.indices + static_cast<int64_t>(b_idx) * params.stride_indices_b
                                                  + static_cast<int64_t>(sq_idx) * params.stride_indices_s_q;
                int d_extra_len = 0, d_extra_blks = 0;
                const int* d_eidx = nullptr;
                if (params.extra_kv != nullptr) {
                    d_extra_len = params.extra_topk_length ? min(__ldg(params.extra_topk_length + b_idx), params.extra_topk) : params.extra_topk;
                    d_extra_len = max(d_extra_len, 0);
                    d_extra_blks = ku::ceil(d_extra_len, TOPK_BLOCK_SIZE) / TOPK_BLOCK_SIZE;
                    d_eidx = params.extra_indices + static_cast<int64_t>(b_idx) * params.stride_extra_indices_b
                                                  + static_cast<int64_t>(sq_idx) * params.stride_extra_indices_s_q;
                }
                const int d_tot_blks = d_orig_blks + d_extra_blks;
                const int d_bps = (d_tot_blks + fixed_num_splits - 1) / fixed_num_splits;
                const int d_sb = split_idx * d_bps;
                const int d_eb = min(d_tot_blks, d_sb + d_bps);
                for (int blk = d_sb; blk < d_eb; ++blk) {
                    const bool is_ex = (blk >= d_orig_blks);
                    const KvAddrHelper& kvh = is_ex ? kv_extra : kv_main;
                    const int* ip = is_ex ? d_eidx : d_idx;
                    const int slen = is_ex ? d_extra_len : d_topk_len;
                    const int rel_blk = is_ex ? (blk - d_orig_blks) : blk;
                    process_kv32_half(sub, kvh, ip, nullptr, slen, rel_blk * 64 + 0, true);
                    process_kv32_half(sub, kvh, ip, nullptr, slen, rel_blk * 64 + 32, (blk + 1 < d_eb) || (sub < 2));
                }
            }
            goto sq3_kpart_epilogue;
        }
    }

    {
        asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier" ::: "memory");
        int num_orig_blocks = 1, num_extra_blocks = 0;
        if constexpr (USE_UNION_MASK) {
            num_orig_blocks = max((topk_len + TOPK_BLOCK_SIZE - 1) / TOPK_BLOCK_SIZE, 1);
            if (params.extra_kv != nullptr) {
                num_extra_blocks = (extra_len + TOPK_BLOCK_SIZE - 1) / TOPK_BLOCK_SIZE;
            }
        } else {
            num_orig_blocks = max(ku::ceil(topk_len, TOPK_BLOCK_SIZE), TOPK_BLOCK_SIZE) / TOPK_BLOCK_SIZE;
            if (params.extra_kv != nullptr) {
                num_extra_blocks = ku::ceil(extra_len, TOPK_BLOCK_SIZE) / TOPK_BLOCK_SIZE;
            }
        }
        const int total_blocks = num_orig_blocks + num_extra_blocks;
        const int bps = (total_blocks + fixed_num_splits - 1) / fixed_num_splits;
        const int start_block = split_idx * bps;
        const int end_block = min(total_blocks, start_block + bps);

        for (int blk = start_block; blk < end_block; ++blk) {
            const bool is_ex = (blk >= num_orig_blocks);
            const KvAddrHelper& kvh = is_ex ? kv_extra : kv_main;
            const int* ip = is_ex ? gExtraIndices : gIndices;
            const uint8_t* mp = is_ex ? gExtraMasks : gMasks;
            const int slen = is_ex ? extra_len : topk_len;
            const int rel_blk = is_ex ? (blk - num_orig_blocks) : blk;
            process_kv32_half(-1, kvh, ip, mp, slen, rel_blk * 64 + 0, true);
            process_kv32_half(-1, kvh, ip, mp, slen, rel_blk * 64 + 32, (blk + 1 < end_block));
        }
    }

sq3_kpart_epilogue:
    {
        asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier" ::: "memory");
        const bool is_no_split = (fixed_num_splits == 1);
        auto store_tok_out = [&](int s_tok, float (&acc_o)[8][4]) {
            const float sum = plan.s_row_sum[s_tok][r];
            const float rmax = plan.s_row_max[s_tok][r];
            const float inv_sum = (sum == 0.f || sum != sum) ? 1.f : (1.f / sum);
            const float lse_val = (sum == 0.f || sum != sum)
                ? (is_no_split ? INFINITY : -INFINITY)
                : (rmax * params.sm_scale + __logf(sum));
            const int b_out = out_b[s_tok];
            const int sq_out = out_sq[s_tok];

            if (is_no_split) {
                float o_scale = inv_sum;
                if (params.attn_sink != nullptr) {
                    float rAttn_sink = __ldg(params.attn_sink + head_start + r);
                    if (flash::is_positive_infinity(rAttn_sink)) {
                        o_scale = 0.0f;
                    } else if (!flash::is_positive_infinity(lse_val)) {
                        float sink_delta = (lse_val - rAttn_sink) * M1OPT_L2E_F;
                        float sink_exp_neg_abs = __builtin_amdgcn_exp2f(-fabsf(sink_delta));
                        o_scale *= (sink_delta >= 0.0f ? 1.0f : sink_exp_neg_abs) / (1.0f + sink_exp_neg_abs);
                    }
                }
                if (valid_head) {
                    const int64_t row_off = static_cast<int64_t>(b_out) * params.stride_o_b
                                          + static_cast<int64_t>(head_start + r) * params.stride_o_h_q
                                          + static_cast<int64_t>(sq_out) * params.stride_o_s_q
                                          + static_cast<int64_t>(warp) * 128 + g * 4;
                    Element* op = reinterpret_cast<Element*>(params.out) + row_off;
                    #pragma unroll
                    for (int n = 0; n < 8; ++n) {
                        auto d0 = __builtin_hcu_cvt_pk_bf16_f32(0, acc_o[n][0] * o_scale, 0, acc_o[n][1] * o_scale, 0);
                        auto d1 = __builtin_hcu_cvt_pk_bf16_f32(0, acc_o[n][2] * o_scale, 0, acc_o[n][3] * o_scale, 0);
                        uint2 u2{reinterpret_cast<const uint32_t&>(d0), reinterpret_cast<const uint32_t&>(d1)};
                        *reinterpret_cast<uint2*>(op + n * 16) = u2;
                    }
                    if (tidx < 16) {
                        params.lse[static_cast<int64_t>(b_out) * params.stride_lse_b
                                 + static_cast<int64_t>(sq_out) * params.stride_lse_s_q + head_start + r] = lse_val;
                    }
                }
            } else {
                if (valid_head) {
                    const int global_split_idx = b_out * fixed_num_splits + split_idx;
                    float* oaccum_ptr = params.o_accum
                                      + static_cast<int64_t>(global_split_idx) * params.stride_o_accum_split
                                      + static_cast<int64_t>(sq_out) * params.stride_o_accum_s_q
                                      + static_cast<int64_t>(head_start + r) * params.stride_o_accum_h_q
                                      + static_cast<int64_t>(warp) * 128 + g * 4;
                    #pragma unroll
                    for (int n = 0; n < 8; ++n) {
                        float4 v = make_float4(acc_o[n][0] * inv_sum, acc_o[n][1] * inv_sum,
                                               acc_o[n][2] * inv_sum, acc_o[n][3] * inv_sum);
                        *reinterpret_cast<float4*>(oaccum_ptr + n * 16) = v;
                    }
                    if (tidx < 16) {
                        params.lse_accum[static_cast<int64_t>(global_split_idx) * params.stride_lse_accum_split
                                       + static_cast<int64_t>(sq_out) * params.stride_lse_accum_s_q
                                       + head_start + r] = lse_val;
                    }
                }
            }
        };
        store_tok_out(0, acc_o0);
        store_tok_out(1, acc_o1);
        store_tok_out(2, acc_o2);
    }
#endif
}

}  // namespace gfx93::decode::sparse_fp8::model1_opt
