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

    // Clear hash table with uint4 stores (1-2 stores per thread)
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

    // Pass 1: Warps 0..1 insert token 0, Warps 2..3 insert token 1 simultaneously!
    int local_new = 0;
    {
        const int sub_s = warp >> 1;  // 0 or 1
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

    // Early disjoint bailout if t0+t1 already saturate limit while t2 has work (or already exceeded)
    if (s_unique_est > limit || (s_unique_est == limit && lens[2] > 0)) {
        if (tid == 0) *out_len_ptr = -1;
        return;
    }

    // Pass 2: All 4 warps insert token 2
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

    // Compaction: read each thread's ITEMS_PER_TID entries once into VGPRs, warp-scan, stage, coalesce-write.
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

template<typename Engine0, typename Layout0, typename Engine1, typename Layout1>
__device__ __forceinline__ void m1_store_p_lds(
    Tensor<Engine0, Layout0> const& tOrP,
    Tensor<Engine1, Layout1> const& sAcc) {
    const int tid = threadIdx.x & 63;
    const int warp_id = (threadIdx.x >> 6) & 3;
    const int base = (tid & 15) * 8 + (tid >> 4) + (warp_id & 1) * 4 + (warp_id >> 1) * 512;
    sAcc(base + 0 * 128) = tOrP(0, 0, 0);
    sAcc(base + 1 * 128) = tOrP(1, 0, 0);
    sAcc(base + 2 * 128) = tOrP(2, 0, 0);
    sAcc(base + 3 * 128) = tOrP(3, 0, 0);
}

template<class TiledMma_O, typename Engine1, typename Layout1>
__device__ __forceinline__ auto m1_load_p_lds(
    const TiledMma_O& tiled_mma_o,
    Tensor<Engine1, Layout1> const& sAcc) {
    const int tid = threadIdx.x & 63;
    using SmemLayoutP = Layout<Shape<Int<16>, Int<64>>, Stride<Int<64>, _1>>;
    Tensor sP_tmp = make_tensor(sAcc.data(), SmemLayoutP{});
    auto thr_mma = tiled_mma_o.get_thread_slice(tid);
    Tensor tSrACC = thr_mma.partition_fragment_A(sP_tmp);
    const int rbase = tid * 8;
    #pragma unroll
    for (int i = 0; i < 4; ++i) tSrACC(i, 0, 0) = sAcc(rbase + i);
    #pragma unroll
    for (int i = 0; i < 4; ++i) tSrACC(i, 0, 1) = sAcc(rbase + 4 + i);
    #pragma unroll
    for (int i = 0; i < 4; ++i) tSrACC(i, 0, 2) = sAcc(rbase + 512 + i);
    #pragma unroll
    for (int i = 0; i < 4; ++i) tSrACC(i, 0, 3) = sAcc(rbase + 516 + i);
    return tSrACC;
}

template<typename FragQ, typename FragAccO, typename FragAccS, typename FragK1, typename FragVt,
         typename CopyViewVt, typename SmemV, typename SmemP, typename TiledMma, typename TiledMmaO,
         typename IdentityT, typename SmemVt>
__device__ __forceinline__ void sq3_run_single_token_disjoint(
    const SparseAttnDecodeParams& params,
    int b_idx,
    int sq_idx,
    int fixed_num_splits,
    int split_idx,
    int have_topk_len,
    int tidx,
    int lane_idx,
    int loc_warp,
    int col_idx,
    const KvAddrHelper& kv_main,
    const KvAddrHelper& kv_extra,
    const TiledMma& tiled_mma,
    const TiledMmaO& tiled_mma_o,
    const FragQ& tSrQ,
    FragAccO& acc_o,
    FragK1& tSrK_slice,
    FragVt& tOrVt,
    CopyViewVt& tOrVt_copy_view,
    SmemV& tOsV,
    const SmemVt& tOsVt,
    const SmemP& sP,
    float* sRowMax_ptr,
    float* sRowSum_ptr,
    const IdentityT& tScS,
    float& rmax_out,
    float& rsum_out) {
#if defined(__gfx938__)
    int topk_len = have_topk_len ? min(__ldg(params.topk_length + b_idx), params.topk) : params.topk;
    topk_len = max(topk_len, 0);
    const int num_orig_blocks = max(ku::ceil(topk_len, TOPK_BLOCK_SIZE), TOPK_BLOCK_SIZE) / TOPK_BLOCK_SIZE;
    const int* gIndices = params.indices + static_cast<int64_t>(b_idx) * params.stride_indices_b
                                         + static_cast<int64_t>(sq_idx) * params.stride_indices_s_q;
    int extra_len = 0;
    int num_extra_blocks = 0;
    const int* gExtraIndices = nullptr;
    if (params.extra_kv != nullptr) {
        extra_len = params.extra_topk_length ? min(__ldg(params.extra_topk_length + b_idx), params.extra_topk) : params.extra_topk;
        extra_len = max(extra_len, 0);
        num_extra_blocks = ku::ceil(extra_len, TOPK_BLOCK_SIZE) / TOPK_BLOCK_SIZE;
        gExtraIndices = params.extra_indices + static_cast<int64_t>(b_idx) * params.stride_extra_indices_b
                                             + static_cast<int64_t>(sq_idx) * params.stride_extra_indices_s_q;
    }

    const int total_blocks = num_orig_blocks + num_extra_blocks;
    const int bps = (total_blocks + fixed_num_splits - 1) / fixed_num_splits;
    const int start_block = split_idx * bps;
    const int end_block = min(total_blocks, start_block + bps);
    if (start_block >= end_block) return;

    const int lane_off = (lane_idx & 15) + loc_warp * 16;
    auto read_tok = [&](int blk) -> int {
        if (blk < num_orig_blocks) {
            const int pos = blk * TOPK_BLOCK_SIZE + lane_off;
            return (have_topk_len && pos >= topk_len) ? -1 : gIndices[pos];
        } else {
            const int pos = (blk - num_orig_blocks) * TOPK_BLOCK_SIZE + lane_off;
            return (pos >= extra_len) ? -1 : gExtraIndices[pos];
        }
    };

    int cur_tok = read_tok(start_block);
    const KvAddrHelper& kv0 = (start_block >= num_orig_blocks) ? kv_extra : kv_main;
    PrefetchA_G1 pfA = issue_pfA_g1(kv0, cur_tok, col_idx);
    int next_tok = (start_block + 1 < end_block) ? read_tok(start_block + 1) : -1;

    using RowTensorT = decltype(make_tensor<float>(Shape<_1>{}));
    RowTensorT rmax, rsum;
    rmax(0) = 0.0f;
    rsum(0) = 0.0f;
    flash::MaxOp<float> max_op;

    for (int blk = start_block; blk < end_block; ++blk) {
        PrefetchB_G1 pfB = issue_pfB_g1(pfA.data_ptr, col_idx);
        const uint32_t cur_scale_lo = pfA.scale_lo;
        const int blk_tok = cur_tok;

        FragAccS acc_s;
        clear(acc_s);

        #pragma unroll
        for (int k_rel = 0; k_rel < 3; ++k_rel) {
            const int k_idx = 4 + k_rel;
            const float sc = unpack_e8m0(pfA.scale_hi, k_rel);
            #pragma unroll
            for (int j = 0; j < 16; j += 4) {
                dequant_fp8x4_rtz(pfA.kA[k_rel].fp8_array[j >> 2], sc,
                                  tSrK_slice(j, 0, 0), tSrK_slice(j + 1, 0, 0),
                                  tSrK_slice(j + 2, 0, 0), tSrK_slice(j + 3, 0, 0));
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) tOsV(j, 0, k_rel * 2) = tSrK_slice(j, 0, 0);
            #pragma unroll
            for (int j = 8; j < 16; ++j) tOsV(j - 8, 0, k_rel * 2 + 1) = tSrK_slice(j, 0, 0);
            cute::gemm(tiled_mma, tSrQ(_, _, k_idx), tSrK_slice(_, _, _0{}), acc_s);
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) tSrK_slice(j, 0, 0) = Element::bitcast(pfA.rope0.data_array[j]);
        #pragma unroll
        for (int j = 8; j < 16; ++j) tSrK_slice(j, 0, 0) = Element::bitcast(pfA.rope1.data_array[j - 8]);
        cute::gemm(tiled_mma, tSrQ(_, _, 7), tSrK_slice(_, _, _0{}), acc_s);
        #pragma unroll
        for (int j = 0; j < 8; ++j) tOsV(j, 0, 6) = tSrK_slice(j, 0, 0);
        #pragma unroll
        for (int j = 8; j < 16; ++j) tOsV(j - 8, 0, 7) = tSrK_slice(j, 0, 0);
        asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier" ::: "memory");

        flash::__ds_read_m32x16_row_col_rrow_alt<0, 0, 2>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<0, 1, 2>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<0, 2, 2>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<0, 3, 2>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<1, 0, 3>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<1, 1, 3>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<1, 2, 3>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<1, 3, 3>(tOsVt, tOrVt_copy_view);
        asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier" ::: "memory");

        #pragma unroll
        for (int k_idx = 0; k_idx < 4; ++k_idx) {
            const float sc = unpack_e8m0(cur_scale_lo, k_idx);
            #pragma unroll
            for (int j = 0; j < 16; j += 4) {
                dequant_fp8x4_rtz(pfB.kB[k_idx].fp8_array[j >> 2], sc,
                                  tSrK_slice(j, 0, 0), tSrK_slice(j + 1, 0, 0),
                                  tSrK_slice(j + 2, 0, 0), tSrK_slice(j + 3, 0, 0));
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) tOsV(j, 0, k_idx * 2) = tSrK_slice(j, 0, 0);
            #pragma unroll
            for (int j = 8; j < 16; ++j) tOsV(j - 8, 0, k_idx * 2 + 1) = tSrK_slice(j, 0, 0);
            cute::gemm(tiled_mma, tSrQ(_, _, k_idx), tSrK_slice(_, _, _0{}), acc_s);
        }
        asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier" ::: "memory");

        flash::__ds_read_m32x16_row_col_rrow_alt<0, 0, 0>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<0, 1, 0>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<0, 2, 0>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<0, 3, 0>(tOsVt, tOrVt_copy_view);

        if (blk + 1 < end_block) {
            cur_tok = next_tok;
            const KvAddrHelper& kv_nxt = (blk + 1 >= num_orig_blocks) ? kv_extra : kv_main;
            pfA = issue_pfA_g1(kv_nxt, cur_tok, col_idx);
            if (blk + 2 < end_block) next_tok = read_tok(blk + 2);
        }

        const uint64_t masked = __ballot(blk_tok == -1);
        #pragma unroll
        for (int i = 0; i < size(acc_s); ++i) {
            const int col = int(get<1>(tScS(i)));
            if ((masked >> (col & 15)) & 1ull) acc_s(i) = -INFINITY;
        }
        Tensor scores = make_tensor(acc_s.data(), flash::convert_layout_acc_rowcol(acc_s.layout()));
        float rmax_prev = rmax(0);
        if (blk == start_block) {
            flash::template reduce_max<true>(scores, rmax);
        } else {
            flash::template reduce_max<false>(scores, rmax);
        }
        if (lane_idx < 16) sRowMax_ptr[lane_idx * 4 + loc_warp] = rmax(0);
        asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier" ::: "memory");

        {
            const int rb = (lane_idx & 15) * 4;
            rmax(0) = max_op(max_op(sRowMax_ptr[rb], sRowMax_ptr[rb + 1]),
                             max_op(sRowMax_ptr[rb + 2], sRowMax_ptr[rb + 3]));
        }
        if (blk != start_block) {
            Tensor acc_o_rowcol = make_tensor(acc_o.data(), flash::convert_layout_acc_rowcol(acc_o.layout()));
            const float cur_m = (rmax(0) == -INFINITY) ? 0.0f : rmax(0);
            const float sc = __builtin_amdgcn_exp2f((rmax_prev - cur_m) * params.sm_scale_div_log2);
            rsum(0) *= sc;
            #pragma unroll
            for (int ni = 0; ni < size<1>(acc_o_rowcol); ++ni) acc_o_rowcol(0, ni) *= sc;
        }
        flash::scale_apply_exp2(scores, rmax, params.sm_scale_div_log2);
        if (blk == start_block) {
            flash::reduce_sum<true>(scores, rsum);
        } else {
            flash::reduce_sum<false>(scores, rsum);
        }
        Tensor rP = flash::convert_type<Element>(acc_s);
        m1_store_p_lds(rP, sP);
        asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier" ::: "memory");
        Tensor tOrP = m1_load_p_lds(tiled_mma_o, sP);

        flash::__ds_read_m32x16_row_col_alt<1, 0>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_alt<1, 1>(tOsVt, tOrVt_copy_view);
        cute::gemm(tiled_mma_o, tOrP(_, _, 0), tOrVt(_, _, 0), acc_o);
        cute::gemm(tiled_mma_o, tOrP(_, _, 1), tOrVt(_, _, 1), acc_o);
        flash::__ds_read_m32x16_row_col_alt<1, 2>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_alt<1, 3>(tOsVt, tOrVt_copy_view);
        cute::gemm(tiled_mma_o, tOrP(_, _, 2), tOrVt(_, _, 2), acc_o);
        cute::gemm(tiled_mma_o, tOrP(_, _, 3), tOrVt(_, _, 3), acc_o);

        if (blk + 1 < end_block) {
            asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier" ::: "memory");
        }
    }
    rmax_out = rmax(0);
    rsum_out = rsum(0);
#endif
}

// ============================================================================
// 256T (2 CTAs/CU = 128 slots!) 3-Token Fused Kernel (`Sq3_Fused`):
// - Shares KV HBM loads, FP8 RTZ dequant, sV stores, r_row=0..3 ds_reads,
//   and batched Softmax barriers across 3 speculative query tokens in 1 WG!
// - Uses 1-slice tSrK_slice (8 VGPRs) and 32 KiB LDS (0 overflow above 32 KiB).
// - Handles union mask, zero-union broadcast, and automatic per-group disjoint fallback!
// ============================================================================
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
    constexpr int BLOCK_M = 16;
    const int tidx = threadIdx.x;
    const int lane_idx = tidx & 63;
    const int loc_warp = __builtin_amdgcn_readfirstlane(tidx >> 6);
    const int col_idx = lane_idx >> 4;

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
    Element* smem_v_base = reinterpret_cast<Element*>(shared_memory);

    typename BaseK::TiledMma tiled_mma{};
    auto thr_mma = tiled_mma.get_thread_slice(tidx);
    Tensor gQ_tmpl = make_tensor(make_gmem_ptr(reinterpret_cast<Element*>(params.q)),
                                 Shape<Int<BLOCK_M>, Int<HEAD_DIM_K>>{},
                                 make_stride(params.stride_q_h_q, _1{}));

    Tensor tSrQ0 = thr_mma.partition_fragment_A(gQ_tmpl);
    Tensor tSrQ1 = make_fragment_like(tSrQ0);
    Tensor tSrQ2 = make_fragment_like(tSrQ0);

    {
        const int hblk = head_start >> 4;
        auto load_q_one = [&](int s_tok, auto& dst_q) {
            const int64_t row_off = static_cast<int64_t>(out_b[s_tok]) * params.stride_q_b
                                  + static_cast<int64_t>(head_start) * params.stride_q_h_q
                                  + static_cast<int64_t>(out_sq[s_tok]) * params.stride_q_s_q;
            Element* qp = reinterpret_cast<Element*>(params.q) + row_off;
            BaseK::lds_direct_copy_q(qp, params, smem_v_base, hblk, lane_idx, loc_warp, 0, 0);
            BaseK::lds_direct_copy_q(qp, params, smem_v_base, hblk, lane_idx, loc_warp, 1, 0);
            BaseK::lds_direct_copy_q(qp, params, smem_v_base, hblk, lane_idx, loc_warp, 0, 1);
            BaseK::lds_direct_copy_q(qp, params, smem_v_base, hblk, lane_idx, loc_warp, 1, 1);
            Element* s_q_r = smem_v_base + lane_idx * 8;
            asm volatile("s_waitcnt vmcnt(3) \n\t s_barrier" ::: "memory");
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) dst_q(i, 0, k) = s_q_r[i];
                s_q_r += 512;
            }
            asm volatile("s_waitcnt vmcnt(2) \n\t s_barrier" ::: "memory");
            #pragma unroll
            for (int k = 4; k < 8; ++k) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) dst_q(i, 0, k) = s_q_r[i];
                s_q_r += 512;
            }
            asm volatile("s_waitcnt vmcnt(1) \n\t s_barrier" ::: "memory");
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                #pragma unroll
                for (int i = 8; i < 16; ++i) dst_q(i, 0, k) = s_q_r[i - 8];
                s_q_r += 512;
            }
            asm volatile("s_waitcnt vmcnt(0) \n\t s_barrier" ::: "memory");
            #pragma unroll
            for (int k = 4; k < 8; ++k) {
                #pragma unroll
                for (int i = 8; i < 16; ++i) dst_q(i, 0, k) = s_q_r[i - 8];
                s_q_r += 512;
            }
            asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier" ::: "memory");
        };
        load_q_one(0, tSrQ0);
        load_q_one(1, tSrQ1);
        load_q_one(2, tSrQ2);
    }

    Tensor gK_slice = make_tensor(make_gmem_ptr(reinterpret_cast<Element*>(params.kv)),
                                  Shape<Int<TOPK_BLOCK_SIZE>, Int<64>>{},
                                  make_stride(params.stride_kv_row, _1{}));
    Tensor tSrK_slice = thr_mma.partition_fragment_B(gK_slice);

    typename BaseK::TiledMma_16_16_32 tiled_mma_16x16x32{};
    auto smem_tiled_copy_K = make_tiled_copy_B(Copy_Atom<DefaultCopy, Element>{}, tiled_mma_16x16x32);
    auto smem_thr_copy_K = smem_tiled_copy_K.get_thread_slice(tidx);
    Tensor sK = make_tensor(make_smem_ptr(smem_v_base), typename BaseK::SmemLayoutK{});
    Tensor tOsV = smem_thr_copy_K.partition_S(sK);

    typename BaseK::TiledMma_O tiled_mma_o{};
    auto thr_mma_o = tiled_mma_o.get_thread_slice(tidx);
    auto smem_tiled_copy_V = make_tiled_copy_B(Copy_Atom<GFX928_DS_READ_DS_M32x16_B16, Element>{}, tiled_mma_o);
    auto smem_thr_copy_V = smem_tiled_copy_V.get_thread_slice(tidx);
    Tensor sV = make_tensor(make_smem_ptr(smem_v_base), typename BaseK::SmemLayoutV{});
    Tensor sVt = make_tensor(sV.data(), typename BaseK::SmemLayoutVtransposed{});
    Tensor tOsVt = smem_thr_copy_V.partition_S(sVt);
    Tensor tOrVt = thr_mma_o.partition_fragment_B(sVt);
    Tensor tOrVt_copy_view = smem_thr_copy_V.retile_D(tOrVt);

    Tensor acc_o0 = partition_fragment_C(tiled_mma_o, Shape<Int<BLOCK_M>, Int<HEAD_DIM_V>>{});
    Tensor acc_o1 = make_fragment_like(acc_o0);
    Tensor acc_o2 = make_fragment_like(acc_o0);
    clear(acc_o0);
    clear(acc_o1);
    clear(acc_o2);

    using RowTensorT = decltype(make_tensor<float>(Shape<_1>{}));
    RowTensorT rmax0, rmax1, rmax2;
    RowTensorT rsum0, rsum1, rsum2;
    rmax0(0) = 0.0f; rmax1(0) = 0.0f; rmax2(0) = 0.0f;
    rsum0(0) = 0.0f; rsum1(0) = 0.0f; rsum2(0) = 0.0f;

    Tensor sP0 = make_tensor(make_smem_ptr(smem_v_base + 0 * 1024), typename BaseK::SmemLayoutP{});
    Tensor sP1 = make_tensor(make_smem_ptr(smem_v_base + 1 * 1024), typename BaseK::SmemLayoutP{});
    Tensor sP2 = make_tensor(make_smem_ptr(smem_v_base + 2 * 1024), typename BaseK::SmemLayoutP{});
    float* sRowMax_ptr = reinterpret_cast<float*>(shared_memory + 6144);
    float* sRowSum_ptr = reinterpret_cast<float*>(shared_memory + 6912);

    KvAddrHelper kv_main, kv_extra;
    kv_main.init(params, false);
    if (params.extra_kv != nullptr) kv_extra.init(params, true);

    Tensor cS = make_identity_tensor(Shape<Int<BLOCK_M>, Int<TOPK_BLOCK_SIZE>>{});
    Tensor tScS = thr_mma.partition_C(cS);
    Tensor gS_tmpl = make_tensor(make_gmem_ptr(static_cast<float*>(nullptr)),
                                 Shape<Int<BLOCK_M>, Int<TOPK_BLOCK_SIZE>>{}, GenRowMajor{});
    using FragAccS = decltype(thr_mma.partition_fragment_C(gS_tmpl));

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

    if constexpr (USE_UNION_MASK) {
        if (!use_union_path) {
            float m0 = 0.0f, s0 = 0.0f, m1 = 0.0f, s1 = 0.0f, m2 = 0.0f, s2 = 0.0f;
            sq3_run_single_token_disjoint<decltype(tSrQ0), decltype(acc_o0), FragAccS>(
                params, out_b[0], out_sq[0], fixed_num_splits, split_idx, HAVE_TOPK_LENGTH ? 1 : 0,
                tidx, lane_idx, loc_warp, col_idx, kv_main, kv_extra, tiled_mma, tiled_mma_o,
                tSrQ0, acc_o0, tSrK_slice, tOrVt, tOrVt_copy_view, tOsV, tOsVt, sP0,
                sRowMax_ptr, sRowSum_ptr, tScS, m0, s0);
            asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier" ::: "memory");
            sq3_run_single_token_disjoint<decltype(tSrQ1), decltype(acc_o1), FragAccS>(
                params, out_b[1], out_sq[1], fixed_num_splits, split_idx, HAVE_TOPK_LENGTH ? 1 : 0,
                tidx, lane_idx, loc_warp, col_idx, kv_main, kv_extra, tiled_mma, tiled_mma_o,
                tSrQ1, acc_o1, tSrK_slice, tOrVt, tOrVt_copy_view, tOsV, tOsVt, sP0,
                sRowMax_ptr, sRowSum_ptr, tScS, m1, s1);
            asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier" ::: "memory");
            sq3_run_single_token_disjoint<decltype(tSrQ2), decltype(acc_o2), FragAccS>(
                params, out_b[2], out_sq[2], fixed_num_splits, split_idx, HAVE_TOPK_LENGTH ? 1 : 0,
                tidx, lane_idx, loc_warp, col_idx, kv_main, kv_extra, tiled_mma, tiled_mma_o,
                tSrQ2, acc_o2, tSrK_slice, tOrVt, tOrVt_copy_view, tOsV, tOsVt, sP0,
                sRowMax_ptr, sRowSum_ptr, tScS, m2, s2);
            rmax0(0) = m0; rsum0(0) = s0;
            rmax1(0) = m1; rsum1(0) = s1;
            rmax2(0) = m2; rsum2(0) = s2;
            goto sq3_epilogue;
        }
    }

    {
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

        const int lane_off = (lane_idx & 15) + loc_warp * 16;
        auto read_tok_at = [&](int blk, int& tok, uint8_t& msk) {
            if (blk < num_orig_blocks) {
                const int pos = blk * TOPK_BLOCK_SIZE + lane_off;
                if constexpr (USE_UNION_MASK) {
                    if (pos < topk_len) { tok = gIndices[pos]; msk = gMasks[pos]; }
                    else { tok = -1; msk = 0; }
                } else {
                    tok = (HAVE_TOPK_LENGTH && pos >= topk_len) ? -1 : gIndices[pos];
                    msk = 0x7u;
                }
            } else {
                const int pos = (blk - num_orig_blocks) * TOPK_BLOCK_SIZE + lane_off;
                if constexpr (USE_UNION_MASK) {
                    if (pos < extra_len) { tok = gExtraIndices[pos]; msk = gExtraMasks[pos]; }
                    else { tok = -1; msk = 0; }
                } else {
                    tok = (pos >= extra_len) ? -1 : gExtraIndices[pos];
                    msk = 0x7u;
                }
            }
        };

        int cur_tok = -1, next_tok = -1;
        uint8_t cur_msk = 0, next_msk = 0;
        PrefetchA_G1 pfA{};

        if (start_block < end_block) {
            read_tok_at(start_block, cur_tok, cur_msk);
            const KvAddrHelper& kv0 = (start_block >= num_orig_blocks) ? kv_extra : kv_main;
            pfA = issue_pfA_g1(kv0, cur_tok, col_idx);
            if (start_block + 1 < end_block) read_tok_at(start_block + 1, next_tok, next_msk);
        }

        flash::MaxOp<float> max_op;

        for (int blk = start_block; blk < end_block; ++blk) {
            PrefetchB_G1 pfB = issue_pfB_g1(pfA.data_ptr, col_idx);
            const uint32_t cur_scale_lo = pfA.scale_lo;
            const int blk_tok = cur_tok;
            const uint8_t blk_msk = cur_msk;

            FragAccS acc_s0, acc_s1, acc_s2;
            clear(acc_s0);
            clear(acc_s1);
            clear(acc_s2);

            // ---- Phase A: dims [256..511], shared dequant + tOsV store ONCE for all 3 tokens ----
            #pragma unroll
            for (int k_rel = 0; k_rel < 3; ++k_rel) {
                const int k_idx = 4 + k_rel;
                const float sc = unpack_e8m0(pfA.scale_hi, k_rel);
                #pragma unroll
                for (int j = 0; j < 16; j += 4) {
                    dequant_fp8x4_rtz(pfA.kA[k_rel].fp8_array[j >> 2], sc,
                                      tSrK_slice(j, 0, 0), tSrK_slice(j + 1, 0, 0),
                                      tSrK_slice(j + 2, 0, 0), tSrK_slice(j + 3, 0, 0));
                }
                #pragma unroll
                for (int j = 0; j < 8; ++j) tOsV(j, 0, k_rel * 2) = tSrK_slice(j, 0, 0);
                #pragma unroll
                for (int j = 8; j < 16; ++j) tOsV(j - 8, 0, k_rel * 2 + 1) = tSrK_slice(j, 0, 0);
                cute::gemm(tiled_mma, tSrQ0(_, _, k_idx), tSrK_slice(_, _, _0{}), acc_s0);
                cute::gemm(tiled_mma, tSrQ1(_, _, k_idx), tSrK_slice(_, _, _0{}), acc_s1);
                cute::gemm(tiled_mma, tSrQ2(_, _, k_idx), tSrK_slice(_, _, _0{}), acc_s2);
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) tSrK_slice(j, 0, 0) = Element::bitcast(pfA.rope0.data_array[j]);
            #pragma unroll
            for (int j = 8; j < 16; ++j) tSrK_slice(j, 0, 0) = Element::bitcast(pfA.rope1.data_array[j - 8]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) tOsV(j, 0, 6) = tSrK_slice(j, 0, 0);
            #pragma unroll
            for (int j = 8; j < 16; ++j) tOsV(j - 8, 0, 7) = tSrK_slice(j, 0, 0);
            cute::gemm(tiled_mma, tSrQ0(_, _, 7), tSrK_slice(_, _, _0{}), acc_s0);
            cute::gemm(tiled_mma, tSrQ1(_, _, 7), tSrK_slice(_, _, _0{}), acc_s1);
            cute::gemm(tiled_mma, tSrQ2(_, _, 7), tSrK_slice(_, _, _0{}), acc_s2);
            asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier" ::: "memory");

            // Load high V^T (r_row 2, 3) into VGPRs BEFORE Phase B reuses smem_v
            flash::__ds_read_m32x16_row_col_rrow_alt<0, 0, 2>(tOsVt, tOrVt_copy_view);
            flash::__ds_read_m32x16_row_col_rrow_alt<0, 1, 2>(tOsVt, tOrVt_copy_view);
            flash::__ds_read_m32x16_row_col_rrow_alt<0, 2, 2>(tOsVt, tOrVt_copy_view);
            flash::__ds_read_m32x16_row_col_rrow_alt<0, 3, 2>(tOsVt, tOrVt_copy_view);
            flash::__ds_read_m32x16_row_col_rrow_alt<1, 0, 3>(tOsVt, tOrVt_copy_view);
            flash::__ds_read_m32x16_row_col_rrow_alt<1, 1, 3>(tOsVt, tOrVt_copy_view);
            flash::__ds_read_m32x16_row_col_rrow_alt<1, 2, 3>(tOsVt, tOrVt_copy_view);
            flash::__ds_read_m32x16_row_col_rrow_alt<1, 3, 3>(tOsVt, tOrVt_copy_view);
            asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier" ::: "memory");

            // ---- Phase B: dims [0..255] ----
            #pragma unroll
            for (int k_idx = 0; k_idx < 4; ++k_idx) {
                const float sc = unpack_e8m0(cur_scale_lo, k_idx);
                #pragma unroll
                for (int j = 0; j < 16; j += 4) {
                    dequant_fp8x4_rtz(pfB.kB[k_idx].fp8_array[j >> 2], sc,
                                      tSrK_slice(j, 0, 0), tSrK_slice(j + 1, 0, 0),
                                      tSrK_slice(j + 2, 0, 0), tSrK_slice(j + 3, 0, 0));
                }
                #pragma unroll
                for (int j = 0; j < 8; ++j) tOsV(j, 0, k_idx * 2) = tSrK_slice(j, 0, 0);
                #pragma unroll
                for (int j = 8; j < 16; ++j) tOsV(j - 8, 0, k_idx * 2 + 1) = tSrK_slice(j, 0, 0);
                cute::gemm(tiled_mma, tSrQ0(_, _, k_idx), tSrK_slice(_, _, _0{}), acc_s0);
                cute::gemm(tiled_mma, tSrQ1(_, _, k_idx), tSrK_slice(_, _, _0{}), acc_s1);
                cute::gemm(tiled_mma, tSrQ2(_, _, k_idx), tSrK_slice(_, _, _0{}), acc_s2);
            }
            asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier" ::: "memory");

            // Read low V^T r_row=0 (frees bytes [0..16384) of LDS so all 3 sP + sRow* fit!)
            flash::__ds_read_m32x16_row_col_rrow_alt<0, 0, 0>(tOsVt, tOrVt_copy_view);
            flash::__ds_read_m32x16_row_col_rrow_alt<0, 1, 0>(tOsVt, tOrVt_copy_view);
            flash::__ds_read_m32x16_row_col_rrow_alt<0, 2, 0>(tOsVt, tOrVt_copy_view);
            flash::__ds_read_m32x16_row_col_rrow_alt<0, 3, 0>(tOsVt, tOrVt_copy_view);

            // Prefetch next block Phase-A while Softmax + PV execute
            if (blk + 1 < end_block) {
                cur_tok = next_tok;
                cur_msk = next_msk;
                const KvAddrHelper& kv_nxt = (blk + 1 >= num_orig_blocks) ? kv_extra : kv_main;
                pfA = issue_pfA_g1(kv_nxt, cur_tok, col_idx);
                if (blk + 2 < end_block) read_tok_at(blk + 2, next_tok, next_msk);
            }

            // ---- Mask + Batched Online Softmax Max Reduction (ALL 3 tokens share 1 barrier!) ----
            uint64_t msk0, msk1, msk2;
            if constexpr (USE_UNION_MASK) {
                msk0 = __ballot((blk_tok == -1) || ((blk_msk & 1u) == 0));
                msk1 = __ballot((blk_tok == -1) || ((blk_msk & 2u) == 0));
                msk2 = __ballot((blk_tok == -1) || ((blk_msk & 4u) == 0));
            } else {
                msk0 = __ballot(blk_tok == -1);
                msk1 = msk0;
                msk2 = msk0;
            }
            #pragma unroll
            for (int i = 0; i < size(acc_s0); ++i) {
                const int col = int(get<1>(tScS(i)));
                const uint64_t bit = 1ull << (col & 15);
                if (msk0 & bit) acc_s0(i) = -INFINITY;
                if (msk1 & bit) acc_s1(i) = -INFINITY;
                if (msk2 & bit) acc_s2(i) = -INFINITY;
            }

            Tensor scores0 = make_tensor(acc_s0.data(), flash::convert_layout_acc_rowcol(acc_s0.layout()));
            Tensor scores1 = make_tensor(acc_s1.data(), flash::convert_layout_acc_rowcol(acc_s1.layout()));
            Tensor scores2 = make_tensor(acc_s2.data(), flash::convert_layout_acc_rowcol(acc_s2.layout()));
            const float rmax_prev0 = rmax0(0);
            const float rmax_prev1 = rmax1(0);
            const float rmax_prev2 = rmax2(0);
            if (blk == start_block) {
                flash::template reduce_max<true>(scores0, rmax0);
                flash::template reduce_max<true>(scores1, rmax1);
                flash::template reduce_max<true>(scores2, rmax2);
            } else {
                flash::template reduce_max<false>(scores0, rmax0);
                flash::template reduce_max<false>(scores1, rmax1);
                flash::template reduce_max<false>(scores2, rmax2);
            }
            if (lane_idx < 16) {
                sRowMax_ptr[0 * 64 + lane_idx * 4 + loc_warp] = rmax0(0);
                sRowMax_ptr[1 * 64 + lane_idx * 4 + loc_warp] = rmax1(0);
                sRowMax_ptr[2 * 64 + lane_idx * 4 + loc_warp] = rmax2(0);
            }
            // Also read r_row = 1 right before barrier? NO! sP[0..2] + sRowMax are < 16 KiB, r_row=1 is [16K..32K).
            // So we can issue r_row = 1 ds_reads NOW and retire BOTH r_row=0, r_row=1, and sRowMax in ONE barrier!!
            flash::__ds_read_m32x16_row_col_alt<1, 0>(tOsVt, tOrVt_copy_view);
            flash::__ds_read_m32x16_row_col_alt<1, 1>(tOsVt, tOrVt_copy_view);
            flash::__ds_read_m32x16_row_col_alt<1, 2>(tOsVt, tOrVt_copy_view);
            flash::__ds_read_m32x16_row_col_alt<1, 3>(tOsVt, tOrVt_copy_view);
            asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier" ::: "memory");

            auto finish_softmax_and_store_p = [&](int s_slot, auto& scores, auto& acc_s, auto& acc_o,
                                                  auto& rmax, float rmax_prev, auto& rsum, auto& sP) {
                const int rb = s_slot * 64 + (lane_idx & 15) * 4;
                rmax(0) = max_op(max_op(sRowMax_ptr[rb], sRowMax_ptr[rb + 1]),
                                 max_op(sRowMax_ptr[rb + 2], sRowMax_ptr[rb + 3]));
                if (blk != start_block) {
                    Tensor acc_o_rowcol = make_tensor(acc_o.data(), flash::convert_layout_acc_rowcol(acc_o.layout()));
                    const float cur_m = (rmax(0) == -INFINITY) ? 0.0f : rmax(0);
                    const float sc = __builtin_amdgcn_exp2f((rmax_prev - cur_m) * params.sm_scale_div_log2);
                    rsum(0) *= sc;
                    #pragma unroll
                    for (int ni = 0; ni < size<1>(acc_o_rowcol); ++ni) acc_o_rowcol(0, ni) *= sc;
                }
                flash::scale_apply_exp2(scores, rmax, params.sm_scale_div_log2);
                if (blk == start_block) {
                    flash::reduce_sum<true>(scores, rsum);
                } else {
                    flash::reduce_sum<false>(scores, rsum);
                }
                Tensor rP = flash::convert_type<Element>(acc_s);
                m1_store_p_lds(rP, sP);
            };
            finish_softmax_and_store_p(0, scores0, acc_s0, acc_o0, rmax0, rmax_prev0, rsum0, sP0);
            finish_softmax_and_store_p(1, scores1, acc_s1, acc_o1, rmax1, rmax_prev1, rsum1, sP1);
            finish_softmax_and_store_p(2, scores2, acc_s2, acc_o2, rmax2, rmax_prev2, rsum2, sP2);
            asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier" ::: "memory");

            // ---- PV across all 3 tokens (r_row 0..3 already in VGPRs tOrVt!) ----
            {
                Tensor tOrP0 = m1_load_p_lds(tiled_mma_o, sP0);
                cute::gemm(tiled_mma_o, tOrP0(_, _, 0), tOrVt(_, _, 0), acc_o0);
                cute::gemm(tiled_mma_o, tOrP0(_, _, 1), tOrVt(_, _, 1), acc_o0);
                cute::gemm(tiled_mma_o, tOrP0(_, _, 2), tOrVt(_, _, 2), acc_o0);
                cute::gemm(tiled_mma_o, tOrP0(_, _, 3), tOrVt(_, _, 3), acc_o0);
            }
            {
                Tensor tOrP1 = m1_load_p_lds(tiled_mma_o, sP1);
                cute::gemm(tiled_mma_o, tOrP1(_, _, 0), tOrVt(_, _, 0), acc_o1);
                cute::gemm(tiled_mma_o, tOrP1(_, _, 1), tOrVt(_, _, 1), acc_o1);
                cute::gemm(tiled_mma_o, tOrP1(_, _, 2), tOrVt(_, _, 2), acc_o1);
                cute::gemm(tiled_mma_o, tOrP1(_, _, 3), tOrVt(_, _, 3), acc_o1);
            }
            {
                Tensor tOrP2 = m1_load_p_lds(tiled_mma_o, sP2);
                cute::gemm(tiled_mma_o, tOrP2(_, _, 0), tOrVt(_, _, 0), acc_o2);
                cute::gemm(tiled_mma_o, tOrP2(_, _, 1), tOrVt(_, _, 1), acc_o2);
                cute::gemm(tiled_mma_o, tOrP2(_, _, 2), tOrVt(_, _, 2), acc_o2);
                cute::gemm(tiled_mma_o, tOrP2(_, _, 3), tOrVt(_, _, 3), acc_o2);
            }

            if (blk + 1 < end_block) {
                asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier" ::: "memory");
            }
        }
    }

sq3_epilogue:
    {
        flash::SumOp<float> sum_op;
        flash::quad_allreduce_(rsum0, rsum0, sum_op);
        flash::quad_allreduce_(rsum1, rsum1, sum_op);
        flash::quad_allreduce_(rsum2, rsum2, sum_op);
        if (lane_idx < 16) {
            sRowSum_ptr[0 * 64 + lane_idx * 4 + loc_warp] = rsum0(0);
            sRowSum_ptr[1 * 64 + lane_idx * 4 + loc_warp] = rsum1(0);
            sRowSum_ptr[2 * 64 + lane_idx * 4 + loc_warp] = rsum2(0);
        }
        asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier" ::: "memory");

        const bool is_no_split = (fixed_num_splits == 1);
        const int row = lane_idx & 15;
        auto store_tok_out = [&](int s_tok, auto& acc_o, auto& rmax, float* row_sum_base) {
            const int rb = s_tok * 64 + row * 4;
            const float sum = row_sum_base[rb] + row_sum_base[rb + 1] + row_sum_base[rb + 2] + row_sum_base[rb + 3];
            const float inv_sum = (sum == 0.f || sum != sum) ? 1.f : 1.f / sum;
            const float lse_val = (sum == 0.f || sum != sum)
                ? (is_no_split ? INFINITY : -INFINITY)
                : rmax(0) * params.sm_scale + __logf(sum);
            Tensor acc_o_rowcol = make_tensor(acc_o.data(), flash::convert_layout_acc_rowcol(acc_o.layout()));
            #pragma unroll
            for (int ni = 0; ni < size<1>(acc_o_rowcol); ++ni) acc_o_rowcol(0, ni) *= inv_sum;

            const int b_out = out_b[s_tok];
            const int sq_out = out_sq[s_tok];

            if (is_no_split) {
                if (params.attn_sink != nullptr) {
                    float rAttn_sink = __ldg(params.attn_sink + head_start + row);
                    if (flash::is_positive_infinity(rAttn_sink)) {
                        #pragma unroll
                        for (int i = 0; i < size(acc_o); ++i) acc_o(i) = 0.0f;
                    } else if (!flash::is_positive_infinity(lse_val)) {
                        float sink_delta = (lse_val - rAttn_sink) * M1OPT_L2E_F;
                        float sink_exp_neg_abs = __builtin_amdgcn_exp2f(-fabsf(sink_delta));
                        float o_scale = (sink_delta >= 0.0f ? 1.0f : sink_exp_neg_abs) / (1.0f + sink_exp_neg_abs);
                        #pragma unroll
                        for (int i = 0; i < size(acc_o); ++i) acc_o(i) *= o_scale;
                    }
                }
                if (head_start + row < params.h_q) {
                    const int64_t row_offset_o = static_cast<int64_t>(b_out) * params.stride_o_b
                                               + static_cast<int64_t>(head_start) * params.stride_o_h_q
                                               + static_cast<int64_t>(sq_out) * params.stride_o_s_q;
                    Tensor gO = make_tensor(make_gmem_ptr(reinterpret_cast<Element*>(params.out) + row_offset_o),
                                            Shape<Int<BLOCK_M>, Int<HEAD_DIM_V>>{},
                                            make_stride(params.stride_o_h_q, _1{}));
                    using result_type = cutlass::Array<Element, 2>;
                    #pragma unroll
                    for (int ni = 0; ni < size<2>(acc_o); ++ni) {
                        int col = (lane_idx >> 4) * 2 + ni * 128 + (loc_warp & 1) * 8 + (loc_warp >> 1) * 64;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            auto d = __builtin_hcu_cvt_pk_bf16_f32(0, acc_o(i, 0, ni), 0, acc_o(i + 4, 0, ni), 0);
                            *reinterpret_cast<result_type*>(&gO(row, col)) = reinterpret_cast<result_type const&>(d);
                            col += 16;
                        }
                    }
                    float* gSoftmaxLse = params.lse + static_cast<int64_t>(b_out) * params.stride_lse_b
                                       + static_cast<int64_t>(sq_out) * params.stride_lse_s_q + head_start;
                    if (tidx < 16) gSoftmaxLse[row] = lse_val;
                }
            } else {
                if (head_start + row < params.h_q) {
                    const int global_split_idx = b_out * fixed_num_splits + split_idx;
                    float* oaccum_ptr = params.o_accum
                                      + static_cast<int64_t>(global_split_idx) * params.stride_o_accum_split
                                      + static_cast<int64_t>(sq_out) * params.stride_o_accum_s_q
                                      + static_cast<int64_t>(head_start) * params.stride_o_accum_h_q;
                    Tensor gOaccum = make_tensor(make_gmem_ptr(oaccum_ptr),
                                                 Shape<Int<BLOCK_M>, Int<HEAD_DIM_V>>{},
                                                 make_stride(params.stride_o_accum_h_q, _1{}));
                    #pragma unroll
                    for (int ni = 0; ni < size<2>(acc_o); ++ni) {
                        int col = (lane_idx >> 4) * 2 + ni * 128 + (loc_warp & 1) * 8 + (loc_warp >> 1) * 64;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            float2 v{acc_o(i, 0, ni), acc_o(i + 4, 0, ni)};
                            *reinterpret_cast<float2*>(&gOaccum(row, col)) = v;
                            col += 16;
                        }
                    }
                    float* gLseAccum = params.lse_accum
                                     + static_cast<int64_t>(global_split_idx) * params.stride_lse_accum_split
                                     + static_cast<int64_t>(sq_out) * params.stride_lse_accum_s_q + head_start;
                    if (tidx < 16) gLseAccum[row] = lse_val;
                }
            }
        };
        store_tok_out(0, acc_o0, rmax0, sRowSum_ptr);
        store_tok_out(1, acc_o1, rmax1, sRowSum_ptr);
        store_tok_out(2, acc_o2, rmax2, sRowSum_ptr);
    }
#endif
}

}  // namespace gfx93::decode::sparse_fp8::model1_opt
