#pragma once
// MODEL1 H64 on gfx938. A pair of four-wave groups cooperatively
// decodes one 64-token KV tile. Matching selector slices use the tile
// for two queries; different slices use it for two head tiles. The
// single-group variant consumes its own decoded K directly in VGPRs.
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
namespace gfx93::decode::sparse_fp8::sq6 {

using Element = cutlass::bfloat16_t;
using BaseK = ::gfx93::decode::sparse_fp8::KernelTemplate<ModelType::MODEL1, 64, true>;

static constexpr int TOPK_BLOCK_SIZE = 64;
static constexpr int HEAD_DIM_K = 512;
static constexpr int HEAD_DIM_V = 512;
static constexpr int M1_DATA_STRIDE = 576;
static constexpr int M1_SCALE_STRIDE = 8;

// Fast bit-exact FP8 -> 4x BF16 (RTZ) using 1-instruction v_perm_b32 per pair
__device__ __forceinline__ void dequant_fp8x4_rtz(
    uint32_t fp8x4, float scale, Element& e0, Element& e1, Element& e2, Element& e3) {
#if defined(__gfx938__)
    auto r1 = __builtin_amdgcn_cvt_pk_f32_fp8(fp8x4, false);
    auto r2 = __builtin_amdgcn_cvt_pk_f32_fp8(fp8x4, true);
    float f0 = r1[0] * scale;
    float f1 = r1[1] * scale;
    float f2 = r2[0] * scale;
    float f3 = r2[1] * scale;
    uint32_t p01 = __builtin_amdgcn_perm(__float_as_uint(f1), __float_as_uint(f0), 0x07060302u);
    uint32_t p23 = __builtin_amdgcn_perm(__float_as_uint(f3), __float_as_uint(f2), 0x07060302u);
    e0 = Element::bitcast(static_cast<uint16_t>(p01 & 0xffffu));
    e1 = Element::bitcast(static_cast<uint16_t>(p01 >> 16));
    e2 = Element::bitcast(static_cast<uint16_t>(p23 & 0xffffu));
    e3 = Element::bitcast(static_cast<uint16_t>(p23 >> 16));
#else
    cutlass::NumericConverter<Element, float, cutlass::FloatRoundStyle::round_toward_zero> conv;
    const auto lo = static_cast<uint16_t>(fp8x4 & 0xffffu);
    const auto hi = static_cast<uint16_t>(fp8x4 >> 16);
    e0 = conv(flash::fp8e4m3_to_fp32(lo & 0xffu) * scale);
    e1 = conv(flash::fp8e4m3_to_fp32(lo >> 8) * scale);
    e2 = conv(flash::fp8e4m3_to_fp32(hi & 0xffu) * scale);
    e3 = conv(flash::fp8e4m3_to_fp32(hi >> 8) * scale);
#endif
}

__device__ __forceinline__ float unpack_e8m0(uint32_t word, int byte_idx) {
    return __uint_as_float(((word >> (byte_idx * 8)) & 0xffu) << 23);
}

// Only LDS completion is required by the group reductions and P transpose.
template<typename E0, typename L0, typename E1, typename L1, typename Op>
__device__ __forceinline__ void m1_group_allreduce(
    Tensor<E0, L0>& dst, Tensor<E1, L1>& smem_reduce, Op& op) {
    const int lane = threadIdx.x & 63;
    const int wave = (threadIdx.x >> 6) & 3;
    const int group = threadIdx.x >> 8;
    const int base = group * 64 + (lane & 15) * 4;
    if (lane < 16) smem_reduce(base + wave) = dst(0);
    asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier" ::: "memory");
    dst(0) = op(op(smem_reduce(base), smem_reduce(base + 1)),
                op(smem_reduce(base + 2), smem_reduce(base + 3)));
}

template<class TiledMma_O, typename Engine0, typename Layout0, typename Engine1, typename Layout1>
__device__ __forceinline__ auto m1_group_convert_p(
    const TiledMma_O& tiled_mma_o, Tensor<Engine0, Layout0> const& tOrP,
    Tensor<Engine1, Layout1> const& sAcc) {
    const int tid = threadIdx.x & 63;
    const int warp_id = (threadIdx.x >> 6) & 3;
    const int base = (tid & 15) * 8 + (tid >> 4) + (warp_id & 1) * 4 + (warp_id >> 1) * 512;
    sAcc(base + 0 * 128) = tOrP(0, 0, 0);
    sAcc(base + 1 * 128) = tOrP(1, 0, 0);
    sAcc(base + 2 * 128) = tOrP(2, 0, 0);
    sAcc(base + 3 * 128) = tOrP(3, 0, 0);
    asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier" ::: "memory");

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

struct M1GroupSoftmax {
    using TensorT = decltype(make_tensor<float>(Shape<_1>{}));
    TensorT row_max, row_sum;

    template<bool Is_first, typename Tensor0, typename Tensor1, typename Tensor2>
    __device__ __forceinline__ void softmax_rescale_o(
        Tensor0& acc_s, Tensor1& acc_o, Tensor2& sRow_max, float softmax_scale_log2) {
        flash::MaxOp<float> max_op;
        Tensor scores = make_tensor(acc_s.data(), flash::convert_layout_acc_rowcol(acc_s.layout()));
        if constexpr (Is_first) {
            flash::template reduce_max<true>(scores, row_max);
            m1_group_allreduce(row_max, sRow_max, max_op);
            flash::scale_apply_exp2(scores, row_max, softmax_scale_log2);
            flash::reduce_sum<true>(scores, row_sum);
        } else {
            Tensor scores_max_prev = make_fragment_like(row_max);
            cute::copy(row_max, scores_max_prev);
            flash::template reduce_max<false>(scores, row_max);
            m1_group_allreduce(row_max, sRow_max, max_op);
            Tensor acc_o_rowcol = make_tensor(acc_o.data(), flash::convert_layout_acc_rowcol(acc_o.layout()));
            const float scores_max_cur = (row_max(0) == -INFINITY) ? 0.0f : row_max(0);
            const float scores_scale = __builtin_amdgcn_exp2f((scores_max_prev(0) - scores_max_cur) * softmax_scale_log2);
            row_sum(0) *= scores_scale;
            #pragma unroll
            for (int ni = 0; ni < size<1>(acc_o_rowcol); ++ni) acc_o_rowcol(0, ni) *= scores_scale;
            flash::scale_apply_exp2(scores, row_max, softmax_scale_log2);
            flash::reduce_sum<false>(scores, row_sum);
        }
    }

    template<bool Split, typename Tensor0, typename Tensor1>
    __device__ __forceinline__ TensorT normalize_softmax_lse(
        Tensor0& acc_o, Tensor1& sRow_sum, float softmax_scale) {
        flash::SumOp<float> sum_op;
        flash::quad_allreduce_(row_sum, row_sum, sum_op);
        m1_group_allreduce(row_sum, sRow_sum, sum_op);
        TensorT lse = make_fragment_like(row_sum);
        Tensor acc_o_rowcol = make_tensor(acc_o.data(), flash::convert_layout_acc_rowcol(acc_o.layout()));
        const float sum = row_sum(0);
        const float inv_sum = (sum == 0.f || sum != sum) ? 1.f : 1.f / sum;
        lse(0) = (sum == 0.f || sum != sum) ? (Split ? -INFINITY : INFINITY) : row_max(0) * softmax_scale + __logf(sum);
        #pragma unroll
        for (int ni = 0; ni < size<1>(acc_o_rowcol); ++ni) acc_o_rowcol(0, ni) *= inv_sum;
        return lse;
    }
};

struct KvAddrHelper {
    const uint8_t* ptr;
    uint32_t page_shift;
    uint32_t page_mask;
    int64_t block_stride;
    int64_t scale_base_off;

    __device__ __forceinline__ void init(const SparseAttnDecodeParams& params, bool is_extra) {
        ptr = is_extra ? reinterpret_cast<const uint8_t*>(params.extra_kv)
                       : reinterpret_cast<const uint8_t*>(params.kv);
        const uint32_t pbs = static_cast<uint32_t>(is_extra ? params.extra_page_block_size : params.page_block_size);
        page_shift = static_cast<uint32_t>(__builtin_ctz(pbs));
        page_mask = pbs - 1u;
        block_stride = is_extra ? params.stride_extra_kv_block : params.stride_kv_block;
        scale_base_off = static_cast<int64_t>(pbs) * M1_DATA_STRIDE;
    }

    __device__ __forceinline__ void token_ptrs(int token_index, const uint8_t*& data_ptr, const uint8_t*& scale_ptr) const {
        const uint32_t utok = static_cast<uint32_t>(token_index);
        const int64_t offset_k = static_cast<int64_t>(utok >> page_shift) * block_stride;
        const uint32_t rel = utok & page_mask;
        data_ptr = ptr + offset_k + static_cast<int64_t>(rel) * M1_DATA_STRIDE;
        scale_ptr = ptr + offset_k + scale_base_off + static_cast<int64_t>(rel) * M1_SCALE_STRIDE;
    }
};

template<int Groups>
__device__ __forceinline__ void lds_barrier() {
    if constexpr (Groups == 2) {
        asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier" ::: "memory");
    } else {
        __syncthreads();
    }
}

template<bool Flat, int Groups>
__global__ void __launch_bounds__(Groups * 256, 1)
flash_sq6_shared_kv(const SparseAttnDecodeParams params) {
#if defined(__gfx938__)
    constexpr int BLOCK_M = 16;
    const int tidx = threadIdx.x, lane_idx = tidx & 63, loc_tidx = tidx & 255;
    const int grp_idx = Groups == 1 ? 0 : __builtin_amdgcn_readfirstlane(tidx >> 8);
    const int loc_warp = __builtin_amdgcn_readfirstlane(loc_tidx >> 6);
    const int col_idx = lane_idx >> 4;
    // Queue the first partition of every request before the shorter final
    // partitions. Output slots retain their original request/split order.
    const int requests = Flat ? params.b / 6 : params.b;
    const int split_idx = blockIdx.z / requests;
    const int req = blockIdx.z - split_idx * requests;
    const int pair = Groups == 1 ? blockIdx.y : blockIdx.y * 2;
    const int b0 = Flat ? 6 * req + pair : req;
    const int b1 = b0 + (Flat && Groups != 1);
    const int64_t stride = Flat ? params.stride_indices_b : params.stride_indices_s_q;
    const int64_t estride = Flat ? params.stride_extra_indices_b : params.stride_extra_indices_s_q;
    const int* main = params.indices + int64_t(b0) * params.stride_indices_b
                    + (Flat ? 0 : pair * stride);
    const int* extra = params.extra_indices + int64_t(b0) * params.stride_extra_indices_b
                     + (Flat ? 0 : pair * estride);
    auto length = [](const int* lengths, int b, int capacity) {
        return lengths ? min(max(lengths[b], 0), capacity) : capacity;
    };
    int topk_len = length(params.topk_length, b0, params.topk);
    int extra_len = length(params.extra_topk_length, b0, params.extra_topk);
    const int second_main = length(params.topk_length, b1, params.topk);
    const int second_extra = length(params.extra_topk_length, b1, params.extra_topk);
    const int fixed_num_splits = params.fixed_num_splits;
    auto partition = [&](int ml, int el, int& orig, int& begin, int& end) {
        orig = max(1, (ml + 63) / 64);
        const int tiles = orig + (el + 63) / 64;
        const int per = (tiles + fixed_num_splits - 1) / fixed_num_splits;
        begin = split_idx * per;
        end = min(tiles, begin + per);
    };
    int num_orig_blocks, start_block, end_block;
    partition(topk_len, extra_len, num_orig_blocks, start_block, end_block);
    extern __shared__ char shared_memory[];
    bool share = Groups != 1 && topk_len == second_main && extra_len == second_extra;
    if (share && (stride || estride)) {
        bool differs = false;
        for (int j = start_block * 64 + tidx; j < end_block * 64; j += Groups * 256) {
            const int k = j - num_orig_blocks * 64;
            if (k < 0 && stride && j < topk_len) differs |= main[j] != main[stride+j];
            if (k >= 0 && estride && k < extra_len) differs |= extra[k] != extra[estride+k];
        }
        auto* mismatch = reinterpret_cast<int*>(shared_memory);
        if (tidx == 0) *mismatch = 0;
        __syncthreads();
        if (__ballot(differs) && lane_idx == 0) atomicOr(mismatch, 1);
        __syncthreads();
        share = *mismatch == 0;
        __syncthreads();
    }
    const int query = Groups == 1 ? 0 : share ? grp_idx % 2 : int(blockIdx.x & 1);
    const int head_start = (Groups == 1 ? int(blockIdx.x) : share ? int(blockIdx.x) * (Groups/2) + grp_idx / 2 : int(blockIdx.x / 2) * Groups + grp_idx) * 16;
    const int out_b = Flat ? b0 + query : req;
    const int out_sq = Flat ? 0 : pair + query;
    const int selector = share ? 0 : query;
    main += selector * stride;
    extra += selector * estride;
    if (selector) {
        topk_len = second_main;
        extra_len = second_extra;
        partition(topk_len, extra_len, num_orig_blocks, start_block, end_block);
    }
    const bool is_no_split = fixed_num_splits == 1;
    auto& plan = *reinterpret_cast<BaseK::SharedMemoryPlan*>(shared_memory);
    const int64_t row_offset_q = (int64_t)out_b * params.stride_q_b
                               + (int64_t)head_start * params.stride_q_h_q
                               + (int64_t)out_sq * params.stride_q_s_q;
    Element* q_ptr = reinterpret_cast<Element*>(params.q) + row_offset_q;
    Tensor gQ = make_tensor(make_gmem_ptr(q_ptr),
                            Shape<Int<BLOCK_M>, Int<HEAD_DIM_K>>{},
                            make_stride(params.stride_q_h_q, _1{}));
    typename BaseK::TiledMma tiled_mma{};
    auto thr_mma = tiled_mma.get_thread_slice(loc_tidx);
    Tensor tSrQ = thr_mma.partition_fragment_A(gQ);

    const Element* head_q = q_ptr + int64_t(lane_idx & 15) * params.stride_q_h_q + col_idx * 16;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint4 words[2] = {reinterpret_cast<const uint4*>(head_q + k*64)[0],
                          reinterpret_cast<const uint4*>(head_q + k*64)[1]};
        #pragma unroll
        for (int j = 0; j < 16; ++j) tSrQ(j,0,k) = reinterpret_cast<Element*>(words)[j];
    }
    Tensor gK = make_tensor(make_gmem_ptr(reinterpret_cast<Element*>(params.kv)),
                            Shape<Int<TOPK_BLOCK_SIZE>, Int<HEAD_DIM_K>>{},
                            make_stride(params.stride_kv_row, _1{}));
    Tensor tSrK = thr_mma.partition_fragment_B(gK);

    typename BaseK::TiledMma_16_16_32 tiled_mma_16x16x32{};
    auto smem_tiled_copy_K = make_tiled_copy_B(Copy_Atom<DefaultCopy, Element>{}, tiled_mma_16x16x32);
    auto smem_thr_copy_K = smem_tiled_copy_K.get_thread_slice(loc_tidx);
    Tensor sK = make_tensor(make_smem_ptr(plan.smem_v.data()), typename BaseK::SmemLayoutK{});
    Tensor tOsV = smem_thr_copy_K.partition_S(sK);

    typename BaseK::TiledMma_O tiled_mma_o{};
    auto thr_mma_o = tiled_mma_o.get_thread_slice(loc_tidx);
    auto smem_tiled_copy_V = make_tiled_copy_B(Copy_Atom<GFX928_DS_READ_DS_M32x16_B16, Element>{}, tiled_mma_o);
    auto smem_thr_copy_V = smem_tiled_copy_V.get_thread_slice(loc_tidx);
    Tensor sV = make_tensor(make_smem_ptr(plan.smem_v.data()), typename BaseK::SmemLayoutV{});
    Tensor sVt = make_tensor(sV.data(), typename BaseK::SmemLayoutVtransposed{});
    Tensor tOsVt = smem_thr_copy_V.partition_S(sVt);
    Tensor tOrVt = thr_mma_o.partition_fragment_B(sVt);
    Tensor tOrVt_copy_view = smem_thr_copy_V.retile_D(tOrVt);

    Tensor acc_o = partition_fragment_C(tiled_mma_o, Shape<Int<BLOCK_M>, Int<HEAD_DIM_V>>{});
    clear(acc_o);

    M1GroupSoftmax softmax;
    softmax.row_max(0) = 0.0f;
    softmax.row_sum(0) = 0.0f;

    auto sP = make_tensor(make_smem_ptr(reinterpret_cast<Element*>(shared_memory) + grp_idx * 1024), BaseK::SmemLayoutP{});
    using Rows = Layout<Shape<Int<Groups * 64>>, Stride<_1>>;
    auto sRow_max = make_tensor(make_smem_ptr(reinterpret_cast<float*>(shared_memory + Groups*2048)), Rows{});
    auto sRow_sum = make_tensor(make_smem_ptr(reinterpret_cast<float*>(shared_memory + Groups*2304)), Rows{});
    KvAddrHelper caches[2];
    caches[0].init(params, false);
    caches[1].init(params, true);
    auto tScS = thr_mma.partition_C(make_identity_tensor(Shape<Int<16>, Int<64>>{}));
    // Load the next physical tile before computing softmax and PV on the
    // current one. Keep packed bytes in registers until a group consumes them.
    constexpr int Chunks = 4 / Groups;
    struct PackedTile {
        int token;
        uint2 scale;
        uint4 high[Chunks], low[Chunks], rope;
    };
    auto fetch = [&](int blk, PackedTile& next) {
        const bool e = blk >= num_orig_blocks;
        const int pos = (e ? blk - num_orig_blocks : blk) * 64 + loc_warp * 16 + (lane_idx & 15);
        next.token = pos < (e ? extra_len : topk_len) ? (e ? extra : main)[pos] : -1;
        const uint8_t *data, *scales;
        caches[e].token_ptrs(max(next.token,0), data, scales);
        next.scale = next.token < 0 ? uint2{} : *reinterpret_cast<const uint2*>(scales);
        #pragma unroll
        for (int j = 0; j < Chunks; ++j) {
            const int chunk = grp_idx * Chunks + j;
            next.low[j] = next.token < 0 ? uint4{} : *reinterpret_cast<const uint4*>(data + chunk*64 + col_idx*16);
            const uint8_t* high = chunk == 3 ? data + 448 + col_idx*32 : data + (4+chunk)*64 + col_idx*16;
            next.high[j] = next.token < 0 ? uint4{} : *reinterpret_cast<const uint4*>(high);
            if (chunk == 3) next.rope = next.token < 0 ? uint4{} : reinterpret_cast<const uint4*>(high)[1];
        }
    };
    PackedTile tile;
    if (start_block < end_block) fetch(start_block, tile);
    for (int blk = start_block; blk < end_block; ++blk) {
        const int token = tile.token;
        auto acc_s = partition_fragment_C(tiled_mma, Shape<Int<16>, Int<64>>{});
        clear(acc_s);
        // Reuse the same 32 KiB for both halves of V, then for P and
        // the row reductions once all transposed V fragments are in VGPRs.
        auto store_half = [&](auto High, auto& dst) {
            constexpr int offset = High ? 4 : 0;
            #pragma unroll
            for (int j = 0; j < Chunks; ++j) {
                const int chunk = grp_idx * Chunks + j;
                const int k = offset + chunk;
                Element frag[16];
                if (High && k == 7) {
                    __builtin_memcpy(frag, &tile.high[j], 16);
                    __builtin_memcpy(frag + 8, &tile.rope, 16);
                } else {
                    uint4 words = High ? tile.high[j] : tile.low[j];
                    const float sf = unpack_e8m0(High ? tile.scale.y : tile.scale.x, chunk);
                    #pragma unroll
                    for (int t = 0; t < 4; ++t)
                        dequant_fp8x4_rtz(reinterpret_cast<const uint32_t*>(&words)[t], sf,
                                          frag[4*t], frag[4*t+1], frag[4*t+2], frag[4*t+3]);
                }
                if constexpr (Groups == 1) {
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) tSrK(t,0,0) = frag[t];
                    cute::gemm(tiled_mma, tSrQ(_,_,k), tSrK(_,_,_0{}), acc_s);
                }
                #pragma unroll
                for (int t = 0; t < 16; ++t) dst(t&7,0,2*chunk+(t>>3)) = frag[t];
            }
        };
        auto hiK = make_tensor(make_smem_ptr(reinterpret_cast<Element*>(shared_memory)), BaseK::SmemLayoutK{});
        auto dst_hi = smem_thr_copy_K.partition_S(hiK);
        store_half(std::true_type{}, dst_hi);
        lds_barrier<Groups>();
        auto qk = [&](auto offset, auto& src) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                #pragma unroll
                for (int t = 0; t < 16; ++t) tSrK(t,0,0) = src(t&7,0,2*k+(t>>3));
                cute::gemm(tiled_mma, tSrQ(_,_,offset+k), tSrK(_,_,_0{}), acc_s);
            }
        };
        auto hiV = make_tensor(make_smem_ptr(reinterpret_cast<Element*>(shared_memory)), BaseK::SmemLayoutVtransposed{});
        auto src_hi = smem_thr_copy_V.partition_S(hiV);
        if constexpr (Groups != 1) qk(Int<4>{}, dst_hi);
        flash::__ds_read_m32x16_row_col_rrow_alt<0, 0, 2>(src_hi, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<0, 1, 2>(src_hi, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<0, 2, 2>(src_hi, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<0, 3, 2>(src_hi, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<1, 0, 3>(src_hi, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<1, 1, 3>(src_hi, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<1, 2, 3>(src_hi, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<1, 3, 3>(src_hi, tOrVt_copy_view);
        lds_barrier<Groups>();
        store_half(std::false_type{}, tOsV);
        if constexpr (Groups == 2) {
            if (blk + 1 < end_block) fetch(blk + 1, tile);
        }
        lds_barrier<Groups>();
        if constexpr (Groups != 1) {
            qk(Int<0>{}, tOsV);
        }
        flash::__ds_read_m32x16_row_col_rrow_alt<0, 0, 0>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<0, 1, 0>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<0, 2, 0>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<0, 3, 0>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_alt<1, 0>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_alt<1, 1>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_alt<1, 2>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_alt<1, 3>(tOsVt, tOrVt_copy_view);
        lds_barrier<Groups>();
        if constexpr (Groups == 1) {
            if (blk + 1 < end_block) fetch(blk + 1, tile);
        }
        const uint64_t masked = __ballot(token < 0);
        #pragma unroll
        for (int i = 0; i < size(acc_s); ++i) {
            const int col = int(get<1>(tScS(i)));
            if ((masked >> (col & 15)) & 1ull) acc_s(i) = -INFINITY;
        }
        if (blk == start_block) {
            softmax.template softmax_rescale_o<true>(
                acc_s, acc_o, sRow_max, params.sm_scale_div_log2);
        } else {
            softmax.template softmax_rescale_o<false>(
                acc_s, acc_o, sRow_max, params.sm_scale_div_log2);
        }
        Tensor rP = flash::convert_type<Element>(acc_s);
        Tensor tOrP = m1_group_convert_p(tiled_mma_o, rP, sP);

        cute::gemm(tiled_mma_o, tOrP(_, _, 0), tOrVt(_, _, 0), acc_o);
        cute::gemm(tiled_mma_o, tOrP(_, _, 1), tOrVt(_, _, 1), acc_o);
        cute::gemm(tiled_mma_o, tOrP(_, _, 2), tOrVt(_, _, 2), acc_o);
        cute::gemm(tiled_mma_o, tOrP(_, _, 3), tOrVt(_, _, 3), acc_o);
        asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier" ::: "memory");
    }
    // ---- Epilogue ----
    if (is_no_split) {
        Tensor lse = softmax.template normalize_softmax_lse<false>(acc_o, sRow_sum, params.sm_scale);
        const int64_t row_offset_o = (int64_t)out_b * params.stride_o_b
                                   + (int64_t)head_start * params.stride_o_h_q
                                   + (int64_t)out_sq * params.stride_o_s_q;
        Tensor gO = make_tensor(make_gmem_ptr(reinterpret_cast<Element*>(params.out) + row_offset_o),
                                Shape<Int<BLOCK_M>, Int<HEAD_DIM_V>>{},
                                make_stride(params.stride_o_h_q, _1{}));
        if (params.attn_sink != nullptr) {
            float rAttn_sink = __ldg(params.attn_sink + head_start + (lane_idx & 15));
            if (flash::is_positive_infinity(rAttn_sink)) {
                #pragma unroll
                for (int i = 0; i < size(acc_o); ++i) acc_o(i) = 0.0f;
            } else if (!flash::is_positive_infinity(lse(0))) {
                float sink_delta = (lse(0) - rAttn_sink) * 1.442695041F;
                float sink_exp_neg_abs = __builtin_amdgcn_exp2f(-fabsf(sink_delta));
                float o_scale = (sink_delta >= 0.0f ? 1.0f : sink_exp_neg_abs) / (1.0f + sink_exp_neg_abs);
                #pragma unroll
                for (int i = 0; i < size(acc_o); ++i) acc_o(i) *= o_scale;
            }
        }
        float* gSoftmaxLse = params.lse + (int64_t)out_b * params.stride_lse_b
                           + (int64_t)out_sq * params.stride_lse_s_q + head_start;
        using result_type = cutlass::Array<Element, 2>;
        const int row = lane_idx & 15;
        if (head_start + row < params.h_q) {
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
            if (loc_tidx < 16) gSoftmaxLse[row] = lse(0);
        }
    } else {
        Tensor lse = softmax.template normalize_softmax_lse<true>(acc_o, sRow_sum, params.sm_scale);
        const int global_split_idx = out_b * fixed_num_splits + split_idx;
        float* oaccum_ptr = params.o_accum
                          + (int64_t)global_split_idx * params.stride_o_accum_split
                          + (int64_t)out_sq * params.stride_o_accum_s_q
                          + (int64_t)head_start * params.stride_o_accum_h_q;
        Tensor gOaccum = make_tensor(make_gmem_ptr(oaccum_ptr),
                                     Shape<Int<BLOCK_M>, Int<HEAD_DIM_V>>{},
                                     make_stride(params.stride_o_accum_h_q, _1{}));
        float* gLseAccum = params.lse_accum
                         + (int64_t)global_split_idx * params.stride_lse_accum_split
                         + (int64_t)out_sq * params.stride_lse_accum_s_q + head_start;
        const int row = lane_idx & 15;
        if (head_start + row < params.h_q) {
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
            if (loc_tidx < 16) gLseAccum[row] = lse(0);
        }
    }
#endif
}

} // namespace gfx93::decode::sparse_fp8::sq6
#endif
