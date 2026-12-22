#pragma once

// High-throughput gfx938 MODEL1 (d_qk=512 = 448 FP8 + 64 BF16 RoPE, 584 B/token) H64 sparse decode:
//
// Three zero-spill, register-resident-Q, software-pipelined kernels for BW1100 (gfx938, 64 CUs, 768 VGPRs/SIMD):
//   1. G1_Pipe      (256T, 4 waves, 32 KiB LDS -> 2 CTAs/CU, 0 spills):
//        16H/CTA, separate orig/extra loops, lds_direct_copy_q, v_perm_b32 RTZ dequant,
//        inter-block prefetch of blk+1 (kA + rope + scales) overlapped with Softmax + PV!
//   2. Hs8_ParPipe  (512T, 8 waves = 2 wave-groups, 38 KiB LDS -> 1 CTA/CU, 0 spills):
//        32H/CTA (universal, 0 union overhead, 0%..100% overlap), 2-way PARALLEL KV load & dequant
//        across BOTH wave-groups (WG0: kA[0..1]/kB[0..1], WG1: kA[2]+rope/kB[2..3] -> 0 idle waves,
//        50% less LDS K-reads!) + inter-block register prefetch overlapped with Softmax + PV!
//   3. Sq3_ParPipe  (768T, 12 waves = 3 wave-groups = 3 waves/SIMD -> FULL 256 VGPRs/wave, 0 spills):
//        16H x 3 query tokens/CTA (3x KV/dequant reuse for s_q=6!), 3-way PARALLEL KV load & dequant
//        across ALL 3 wave-groups + inter-block register prefetch overlapped with Softmax + PV!

#include "splitkv_mla.h"
#include "config.h"
#include "headshare8_config.h"
#include "headshare8_helpers.h"
#include <kerutils/kerutils.cuh>

using namespace cute;

namespace gfx93::decode::sparse_fp8::model1_opt {

#define M1OPT_L2E_F 1.442695041F

using Element = cutlass::bfloat16_t;
using BaseK = ::gfx93::decode::sparse_fp8::KernelTemplate<ModelType::MODEL1, 64, true>;
using Fp8_storage = BaseK::Fp8_storage;
using bf16_storage = BaseK::bf16_storage;

static constexpr int TOPK_BLOCK_SIZE = 64;
static constexpr int HEAD_DIM_K = 512;
static constexpr int HEAD_DIM_V = 512;
static constexpr int HEAD_DIM_NOPE = 448;
static constexpr int HEAD_DIM_ROPE = 64;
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

// VMCnt-preserving (lgkmcnt-only) group allreduce & P layout conversion so
// prefetched global KV loads for blk+1 stay in flight across Softmax + PV!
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

// Per-group sliced KV payload:
//   GROUPS == 1: holds full kA[0..2], rope0/1, kB[0..3], scale_lo/hi
//   GROUPS == 2: WG0 holds kA[0..1] + kB[0..1] + scales; WG1 holds kA[2] + rope0/1 + kB[2..3] + scales
//   GROUPS == 3: WG0 holds kA[0..1] + kB[0..1] + scales; WG1 holds kA[2] + kB[2] + scales; WG2 holds rope0/1 + kB[3] + scales
struct SliceKV_G1 {
    Fp8_storage kA[3];
    Fp8_storage kB[4];
    bf16_storage rope0, rope1;
    uint32_t scale_lo, scale_hi;
};

struct SliceKV_G2 {
    Fp8_storage a0, a1;  // WG0: kA[0], kA[1]; WG1: kA[2], unused
    Fp8_storage b0, b1;  // WG0: kB[0], kB[1]; WG1: kB[2], kB[3]
    bf16_storage r0, r1; // WG1: rope0, rope1
    uint32_t scale_lo, scale_hi;
};

// For inter-block prefetch: ONLY prefetch the high-half (Phase A) + scales + data_ptr for blk+1!
// This uses only 14-20 VGPRs in GROUPS=2/3 (zero spills!) and starts HBM loads BEFORE Softmax + PV!
struct PrefetchA_G1 {
    Fp8_storage kA[3];
    bf16_storage rope0, rope1;
    uint32_t scale_lo, scale_hi;
    const uint8_t* data_ptr;
};

struct PrefetchA_G2 {
    Fp8_storage a0, a1;   // WG0: kA[0], kA[1]; WG1: kA[2]
    bf16_storage r0, r1;  // WG1: rope0, rope1
    uint32_t scale_lo, scale_hi;
    const uint8_t* data_ptr;
};

struct PrefetchB_G1 {
    Fp8_storage kB[4];
};

struct PrefetchB_G2 {
    Fp8_storage b0, b1;   // WG0: kB[0], kB[1]; WG1: kB[2], kB[3] (or WG2: kB[3])
};

__device__ __forceinline__ PrefetchA_G1 issue_pfA_g1(const KvAddrHelper& kv, int token_index, int col_idx) {
    PrefetchA_G1 pf;
    if (token_index < 0) {
        #pragma unroll
        for (int i = 0; i < 3; ++i) pf.kA[i].data_128 = {0};
        pf.rope0.data_128 = {0};
        pf.rope1.data_128 = {0};
        pf.scale_lo = 0u;
        pf.scale_hi = 0u;
        pf.data_ptr = nullptr;
        return pf;
    }
    const uint8_t* dp; const uint8_t* sp;
    kv.token_ptrs(token_index, dp, sp);
    pf.data_ptr = dp;
    const uint2 sc = *reinterpret_cast<const uint2*>(sp);
    pf.scale_lo = sc.x;
    pf.scale_hi = sc.y;
    #pragma unroll
    for (int i = 0; i < 3; ++i)
        pf.kA[i].data_128 = *reinterpret_cast<const BaseK::__fp16x8_t*>(dp + col_idx * 16 + (4 + i) * 64);
    pf.rope0.data_128 = *reinterpret_cast<const uint32x4_t*>(dp + col_idx * 32 + HEAD_DIM_NOPE);
    pf.rope1.data_128 = *reinterpret_cast<const uint32x4_t*>(dp + col_idx * 32 + 16 + HEAD_DIM_NOPE);
    return pf;
}

__device__ __forceinline__ PrefetchB_G1 issue_pfB_g1(const uint8_t* dp, int col_idx) {
    PrefetchB_G1 pf;
    if (dp == nullptr) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) pf.kB[i].data_128 = {0};
        return pf;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        pf.kB[i].data_128 = *reinterpret_cast<const BaseK::__fp16x8_t*>(dp + col_idx * 16 + i * 64);
    return pf;
}

template<int GROUPS>
__device__ __forceinline__ PrefetchA_G2 issue_pfA_grp(const KvAddrHelper& kv, int token_index, int col_idx, int grp_idx) {
    PrefetchA_G2 pf;
    if (token_index < 0) {
        pf.a0.data_128 = {0};
        pf.a1.data_128 = {0};
        pf.r0.data_128 = {0};
        pf.r1.data_128 = {0};
        pf.scale_lo = 0u;
        pf.scale_hi = 0u;
        pf.data_ptr = nullptr;
        return pf;
    }
    const uint8_t* dp; const uint8_t* sp;
    kv.token_ptrs(token_index, dp, sp);
    pf.data_ptr = dp;
    const uint2 sc = *reinterpret_cast<const uint2*>(sp);
    pf.scale_lo = sc.x;
    pf.scale_hi = sc.y;
    if constexpr (GROUPS == 2) {
        if (grp_idx == 0) {
            pf.a0.data_128 = *reinterpret_cast<const BaseK::__fp16x8_t*>(dp + col_idx * 16 + 4 * 64);
            pf.a1.data_128 = *reinterpret_cast<const BaseK::__fp16x8_t*>(dp + col_idx * 16 + 5 * 64);
        } else {
            pf.a0.data_128 = *reinterpret_cast<const BaseK::__fp16x8_t*>(dp + col_idx * 16 + 6 * 64);
            pf.r0.data_128 = *reinterpret_cast<const uint32x4_t*>(dp + col_idx * 32 + HEAD_DIM_NOPE);
            pf.r1.data_128 = *reinterpret_cast<const uint32x4_t*>(dp + col_idx * 32 + 16 + HEAD_DIM_NOPE);
        }
    } else {
        // GROUPS == 3
        if (grp_idx == 0) {
            pf.a0.data_128 = *reinterpret_cast<const BaseK::__fp16x8_t*>(dp + col_idx * 16 + 4 * 64);
            pf.a1.data_128 = *reinterpret_cast<const BaseK::__fp16x8_t*>(dp + col_idx * 16 + 5 * 64);
        } else if (grp_idx == 1) {
            pf.a0.data_128 = *reinterpret_cast<const BaseK::__fp16x8_t*>(dp + col_idx * 16 + 6 * 64);
        } else {
            pf.r0.data_128 = *reinterpret_cast<const uint32x4_t*>(dp + col_idx * 32 + HEAD_DIM_NOPE);
            pf.r1.data_128 = *reinterpret_cast<const uint32x4_t*>(dp + col_idx * 32 + 16 + HEAD_DIM_NOPE);
        }
    }
    return pf;
}

template<int GROUPS>
__device__ __forceinline__ PrefetchB_G2 issue_pfB_grp(const uint8_t* dp, int col_idx, int grp_idx) {
    PrefetchB_G2 pf;
    if (dp == nullptr) {
        pf.b0.data_128 = {0};
        pf.b1.data_128 = {0};
        return pf;
    }
    if constexpr (GROUPS == 2) {
        const int base = (grp_idx == 0) ? 0 : 2;
        pf.b0.data_128 = *reinterpret_cast<const BaseK::__fp16x8_t*>(dp + col_idx * 16 + base * 64);
        pf.b1.data_128 = *reinterpret_cast<const BaseK::__fp16x8_t*>(dp + col_idx * 16 + (base + 1) * 64);
    } else {
        // GROUPS == 3
        if (grp_idx == 0) {
            pf.b0.data_128 = *reinterpret_cast<const BaseK::__fp16x8_t*>(dp + col_idx * 16 + 0 * 64);
            pf.b1.data_128 = *reinterpret_cast<const BaseK::__fp16x8_t*>(dp + col_idx * 16 + 1 * 64);
        } else if (grp_idx == 1) {
            pf.b0.data_128 = *reinterpret_cast<const BaseK::__fp16x8_t*>(dp + col_idx * 16 + 2 * 64);
        } else {
            pf.b0.data_128 = *reinterpret_cast<const BaseK::__fp16x8_t*>(dp + col_idx * 16 + 3 * 64);
        }
    }
    return pf;
}

// ============================================================================
// Multi-group (GROUPS = 1, 2, or 3) Parallel-Load + Software-Pipelined MODEL1 H64 Kernel!
// ============================================================================
template<int GROUPS, bool HAVE_TOPK_LENGTH, bool SQ_SHARE, bool USE_UNION_MASK, bool ENABLE_PIPE>
__global__ void __launch_bounds__(256 * GROUPS, GROUPS == 1 ? 2 : 1)
flash_fwd_model1_parpipe_kernel(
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
    static_assert(GROUPS == 1 || GROUPS == 2 || GROUPS == 3);
    constexpr int BLOCK_M = 16;

    const int tidx = threadIdx.x;
    const int lane_idx = tidx & 63;
    const int warp_idx = __builtin_amdgcn_readfirstlane(tidx >> 6);
    const int grp_idx = __builtin_amdgcn_readfirstlane(warp_idx >> 2);
    const int loc_warp = __builtin_amdgcn_readfirstlane(warp_idx & 3);
    const int loc_tidx = tidx & 255;
    const int col_idx = lane_idx >> 4;

    const int fixed_num_splits = params.fixed_num_splits;
    const int split_linear_idx = blockIdx.z;
    const int split_idx = split_linear_idx % fixed_num_splits;
    const int req_or_b = split_linear_idx / fixed_num_splits;
    if constexpr (USE_UNION_MASK) {
        if (req_or_b >= num_reqs) return;
    } else {
        if (req_or_b >= params.b) return;
    }

    const int head_start = SQ_SHARE ? (blockIdx.x * 16) : ((blockIdx.x * GROUPS + grp_idx) * 16);
    const int tok_idx = SQ_SHARE ? (blockIdx.y * GROUPS + grp_idx) : blockIdx.y;
    const int out_b = (USE_UNION_MASK && flat_sq6) ? (req_or_b * 6 + tok_idx) : req_or_b;
    const int out_sq = (USE_UNION_MASK && flat_sq6) ? 0 : tok_idx;

    int topk_len = 0, extra_len = 0;
    int num_orig_blocks = 1, num_extra_blocks = 0;
    const int* gIndices = nullptr;
    const uint8_t* gMasks = nullptr;
    const int* gExtraIndices = nullptr;
    const uint8_t* gExtraMasks = nullptr;

    if constexpr (USE_UNION_MASK) {
        topk_len = union_main_lens[req_or_b];
        num_orig_blocks = max((topk_len + TOPK_BLOCK_SIZE - 1) / TOPK_BLOCK_SIZE, 1);
        gIndices = union_main_ids + (int64_t)req_or_b * union_main_cap;
        gMasks = union_main_masks + (int64_t)req_or_b * union_main_cap;
        if (params.extra_kv != nullptr) {
            extra_len = union_extra_lens[req_or_b];
            num_extra_blocks = (extra_len + TOPK_BLOCK_SIZE - 1) / TOPK_BLOCK_SIZE;
            gExtraIndices = union_extra_ids + (int64_t)req_or_b * union_extra_cap;
            gExtraMasks = union_extra_masks + (int64_t)req_or_b * union_extra_cap;
        }
    } else {
        topk_len = HAVE_TOPK_LENGTH ? min(__ldg(params.topk_length + req_or_b), params.topk) : params.topk;
        topk_len = max(topk_len, 0);
        num_orig_blocks = max(ku::ceil(topk_len, TOPK_BLOCK_SIZE), TOPK_BLOCK_SIZE) / TOPK_BLOCK_SIZE;
        gIndices = params.indices + (int64_t)req_or_b * params.stride_indices_b
                                  + (int64_t)(SQ_SHARE ? 0 : blockIdx.y) * params.stride_indices_s_q;
        if (params.extra_kv != nullptr) {
            extra_len = params.extra_topk_length ? min(__ldg(params.extra_topk_length + req_or_b), params.extra_topk) : params.extra_topk;
            extra_len = max(extra_len, 0);
            num_extra_blocks = ku::ceil(extra_len, TOPK_BLOCK_SIZE) / TOPK_BLOCK_SIZE;
            gExtraIndices = params.extra_indices + (int64_t)req_or_b * params.stride_extra_indices_b
                                                 + (int64_t)(SQ_SHARE ? 0 : blockIdx.y) * params.stride_extra_indices_s_q;
        }
    }

    const int total_blocks = num_orig_blocks + num_extra_blocks;
    const int bps = (total_blocks + fixed_num_splits - 1) / fixed_num_splits;
    const int start_block = split_idx * bps;
    const int end_block = min(total_blocks, start_block + bps);
    const bool is_no_split = (fixed_num_splits == 1);

    extern __shared__ char shared_memory[];
    BaseK::SharedMemoryPlan& plan = *reinterpret_cast<BaseK::SharedMemoryPlan*>(shared_memory);

    // Load Q into VGPRs: use lds_direct_copy_q for GROUPS==1 (zero extra VGPRs, 4x buffer_load...lds!)
    // and cute::copy for GROUPS>=2 (since multiple wave-groups load disjoint Q tiles simultaneously).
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

    if constexpr (GROUPS == 1 || GROUPS == 2) {
        // Both WG0 [0..16KiB) and WG1 [16KiB..32KiB) fit simultaneously in 32 KiB smem_v!
        Element* s_q = reinterpret_cast<Element*>(plan.smem_v.data()) + grp_idx * 8192;
        const int hblk = head_start >> 4;
        BaseK::lds_direct_copy_q(q_ptr, params, s_q, hblk, lane_idx, loc_warp, 0, 0);
        BaseK::lds_direct_copy_q(q_ptr, params, s_q, hblk, lane_idx, loc_warp, 1, 0);
        BaseK::lds_direct_copy_q(q_ptr, params, s_q, hblk, lane_idx, loc_warp, 0, 1);
        BaseK::lds_direct_copy_q(q_ptr, params, s_q, hblk, lane_idx, loc_warp, 1, 1);
        Element* s_q_r = s_q + lane_idx * 8;
        asm volatile("s_waitcnt vmcnt(3) \n\t s_barrier" ::: "memory");
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) tSrQ(i, 0, k) = s_q_r[i];
            s_q_r += 512;
        }
        asm volatile("s_waitcnt vmcnt(2) \n\t s_barrier" ::: "memory");
        #pragma unroll
        for (int k = 4; k < 8; ++k) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) tSrQ(i, 0, k) = s_q_r[i];
            s_q_r += 512;
        }
        asm volatile("s_waitcnt vmcnt(1) \n\t s_barrier" ::: "memory");
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            #pragma unroll
            for (int i = 8; i < 16; ++i) tSrQ(i, 0, k) = s_q_r[i - 8];
            s_q_r += 512;
        }
        asm volatile("s_waitcnt vmcnt(0) \n\t s_barrier" ::: "memory");
        #pragma unroll
        for (int k = 4; k < 8; ++k) {
            #pragma unroll
            for (int i = 8; i < 16; ++i) tSrQ(i, 0, k) = s_q_r[i - 8];
            s_q_r += 512;
        }
        asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier" ::: "memory");
    } else {
        auto tSgQ = thr_mma.partition_A(gQ);
        cute::copy(tSgQ, tSrQ);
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

    Element* sP_ptr = (GROUPS == 1)
        ? plan.smem_p.data()
        : (reinterpret_cast<Element*>(shared_memory + 32768) + grp_idx * 1024);
    float* sRowMax_ptr = (GROUPS == 1)
        ? plan.smem_row_max.data()
        : reinterpret_cast<float*>(shared_memory + 32768 + GROUPS * 2048);
    float* sRowSum_ptr = (GROUPS == 1)
        ? plan.smem_row_sum.data()
        : reinterpret_cast<float*>(shared_memory + 32768 + GROUPS * 2048 + GROUPS * 256);

    Tensor sP = make_tensor(make_smem_ptr(sP_ptr), typename BaseK::SmemLayoutP{});
    using SmemLayoutRowG = Layout<Shape<Int<GROUPS * 64>>, Stride<_1>>;
    Tensor sRow_max = make_tensor(make_smem_ptr(sRowMax_ptr), SmemLayoutRowG{});
    Tensor sRow_sum = make_tensor(make_smem_ptr(sRowSum_ptr), SmemLayoutRowG{});

    KvAddrHelper kv_main, kv_extra;
    kv_main.init(params, false);
    if (params.extra_kv != nullptr) kv_extra.init(params, true);

    const int lane_off = (lane_idx & 15) + loc_warp * 16;
    auto read_tok_at = [&](int blk, int& tok, uint8_t& msk) {
        if (blk < num_orig_blocks) {
            const int pos = blk * TOPK_BLOCK_SIZE + lane_off;
            if constexpr (USE_UNION_MASK) {
                if (pos < topk_len) { tok = gIndices[pos]; msk = gMasks[pos]; }
                else { tok = -1; msk = 0; }
            } else {
                tok = (HAVE_TOPK_LENGTH && pos >= topk_len) ? -1 : gIndices[pos];
                msk = 0x3Fu;
            }
        } else {
            const int pos = (blk - num_orig_blocks) * TOPK_BLOCK_SIZE + lane_off;
            if constexpr (USE_UNION_MASK) {
                if (pos < extra_len) { tok = gExtraIndices[pos]; msk = gExtraMasks[pos]; }
                else { tok = -1; msk = 0; }
            } else {
                tok = (pos >= extra_len) ? -1 : gExtraIndices[pos];
                msk = 0x3Fu;
            }
        }
    };

    Tensor cS = make_identity_tensor(Shape<Int<BLOCK_M>, Int<TOPK_BLOCK_SIZE>>{});
    Tensor tScS = thr_mma.partition_C(cS);

    // Software pipeline state: pfA_next is prefetched BEFORE Softmax + PV of the previous block!
    using PfAT = std::conditional_t<GROUPS == 1, PrefetchA_G1, PrefetchA_G2>;
    using PfBT = std::conditional_t<GROUPS == 1, PrefetchB_G1, PrefetchB_G2>;

    int cur_tok = -1, next_tok = -1;
    uint8_t cur_msk = 0, next_msk = 0;
    PfAT pfA{};

    if (start_block < end_block) {
        read_tok_at(start_block, cur_tok, cur_msk);
        const KvAddrHelper& kv0 = (start_block >= num_orig_blocks) ? kv_extra : kv_main;
        if constexpr (GROUPS == 1) {
            pfA = issue_pfA_g1(kv0, cur_tok, col_idx);
        } else {
            pfA = issue_pfA_grp<GROUPS>(kv0, cur_tok, col_idx, grp_idx);
        }
        if (start_block + 1 < end_block) read_tok_at(start_block + 1, next_tok, next_msk);
    }

    for (int blk = start_block; blk < end_block; ++blk) {
        // Issue Phase-B loads now so they overlap cleanly with Phase A dequant + QK + ds_read
        PfBT pfB;
        if constexpr (GROUPS == 1) {
            pfB = issue_pfB_g1(pfA.data_ptr, col_idx);
        } else {
            pfB = issue_pfB_grp<GROUPS>(pfA.data_ptr, col_idx, grp_idx);
        }
        const uint32_t cur_scale_lo = pfA.scale_lo;
        const int blk_tok = cur_tok;
        const uint8_t blk_msk = cur_msk;

        Tensor acc_s = partition_fragment_C(tiled_mma, Shape<Int<BLOCK_M>, Int<TOPK_BLOCK_SIZE>>{});
        clear(acc_s);

        // ---- Phase A: PARALLEL dequant + tOsV store across ALL GROUPS (zero idle waves!) ----
        if constexpr (GROUPS == 1) {
            #pragma unroll
            for (int k_rel = 0; k_rel < 3; ++k_rel) {
                const int k_idx = 4 + k_rel;
                const float sc = unpack_e8m0(pfA.scale_hi, k_rel);
                #pragma unroll
                for (int j = 0; j < 16; j += 4) {
                    dequant_fp8x4_rtz(pfA.kA[k_rel].fp8_array[j >> 2], sc,
                                      tSrK(j, 0, k_idx), tSrK(j + 1, 0, k_idx),
                                      tSrK(j + 2, 0, k_idx), tSrK(j + 3, 0, k_idx));
                }
                #pragma unroll
                for (int j = 0; j < 8; ++j) tOsV(j, 0, k_rel * 2) = tSrK(j, 0, k_idx);
                #pragma unroll
                for (int j = 8; j < 16; ++j) tOsV(j - 8, 0, k_rel * 2 + 1) = tSrK(j, 0, k_idx);
                cute::gemm(tiled_mma, tSrQ(_, _, k_idx), tSrK(_, _, k_idx), acc_s);
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) tSrK(j, 0, 7) = Element::bitcast(pfA.rope0.data_array[j]);
            #pragma unroll
            for (int j = 8; j < 16; ++j) tSrK(j, 0, 7) = Element::bitcast(pfA.rope1.data_array[j - 8]);
            cute::gemm(tiled_mma, tSrQ(_, _, 7), tSrK(_, _, 7), acc_s);
            #pragma unroll
            for (int j = 0; j < 8; ++j) tOsV(j, 0, 6) = tSrK(j, 0, 7);
            #pragma unroll
            for (int j = 8; j < 16; ++j) tOsV(j - 8, 0, 7) = tSrK(j, 0, 7);
            asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier" ::: "memory");
        } else if constexpr (GROUPS == 2) {
            if (grp_idx == 0) {
                // WG0 handles k_idx = 4, 5 in parallel with WG1's k_idx = 6, 7!
                {
                    const float sc = unpack_e8m0(pfA.scale_hi, 0);
                    #pragma unroll
                    for (int j = 0; j < 16; j += 4)
                        dequant_fp8x4_rtz(pfA.a0.fp8_array[j >> 2], sc, tSrK(j, 0, 4), tSrK(j + 1, 0, 4), tSrK(j + 2, 0, 4), tSrK(j + 3, 0, 4));
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) tOsV(j, 0, 0) = tSrK(j, 0, 4);
                    #pragma unroll
                    for (int j = 8; j < 16; ++j) tOsV(j - 8, 0, 1) = tSrK(j, 0, 4);
                    cute::gemm(tiled_mma, tSrQ(_, _, 4), tSrK(_, _, 4), acc_s);
                }
                {
                    const float sc = unpack_e8m0(pfA.scale_hi, 1);
                    #pragma unroll
                    for (int j = 0; j < 16; j += 4)
                        dequant_fp8x4_rtz(pfA.a1.fp8_array[j >> 2], sc, tSrK(j, 0, 5), tSrK(j + 1, 0, 5), tSrK(j + 2, 0, 5), tSrK(j + 3, 0, 5));
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) tOsV(j, 0, 2) = tSrK(j, 0, 5);
                    #pragma unroll
                    for (int j = 8; j < 16; ++j) tOsV(j - 8, 0, 3) = tSrK(j, 0, 5);
                    cute::gemm(tiled_mma, tSrQ(_, _, 5), tSrK(_, _, 5), acc_s);
                }
            } else {
                // WG1 handles k_idx = 6, 7 (RoPE) simultaneously!
                {
                    const float sc = unpack_e8m0(pfA.scale_hi, 2);
                    #pragma unroll
                    for (int j = 0; j < 16; j += 4)
                        dequant_fp8x4_rtz(pfA.a0.fp8_array[j >> 2], sc, tSrK(j, 0, 6), tSrK(j + 1, 0, 6), tSrK(j + 2, 0, 6), tSrK(j + 3, 0, 6));
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) tOsV(j, 0, 4) = tSrK(j, 0, 6);
                    #pragma unroll
                    for (int j = 8; j < 16; ++j) tOsV(j - 8, 0, 5) = tSrK(j, 0, 6);
                    cute::gemm(tiled_mma, tSrQ(_, _, 6), tSrK(_, _, 6), acc_s);
                }
                {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) tSrK(j, 0, 7) = Element::bitcast(pfA.r0.data_array[j]);
                    #pragma unroll
                    for (int j = 8; j < 16; ++j) tSrK(j, 0, 7) = Element::bitcast(pfA.r1.data_array[j - 8]);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) tOsV(j, 0, 6) = tSrK(j, 0, 7);
                    #pragma unroll
                    for (int j = 8; j < 16; ++j) tOsV(j - 8, 0, 7) = tSrK(j, 0, 7);
                    cute::gemm(tiled_mma, tSrQ(_, _, 7), tSrK(_, _, 7), acc_s);
                }
            }
            asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier" ::: "memory");
            // Each wave-group ONLY reads the 2 slices it didn't produce (50% less LDS reads!)
            if (grp_idx == 0) {
                #pragma unroll
                for (int k_idx = 6; k_idx < 8; ++k_idx) {
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) tSrK(j, 0, k_idx) = tOsV(j & 7, 0, (k_idx - 4) * 2 + (j >> 3));
                    cute::gemm(tiled_mma, tSrQ(_, _, k_idx), tSrK(_, _, k_idx), acc_s);
                }
            } else {
                #pragma unroll
                for (int k_idx = 4; k_idx < 6; ++k_idx) {
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) tSrK(j, 0, k_idx) = tOsV(j & 7, 0, (k_idx - 4) * 2 + (j >> 3));
                    cute::gemm(tiled_mma, tSrQ(_, _, k_idx), tSrK(_, _, k_idx), acc_s);
                }
            }
        } else {
            // GROUPS == 3: 3-way parallel dequant + store (WG0: 4,5; WG1: 6; WG2: 7 RoPE)
            if (grp_idx == 0) {
                {
                    const float sc = unpack_e8m0(pfA.scale_hi, 0);
                    #pragma unroll
                    for (int j = 0; j < 16; j += 4)
                        dequant_fp8x4_rtz(pfA.a0.fp8_array[j >> 2], sc, tSrK(j, 0, 4), tSrK(j + 1, 0, 4), tSrK(j + 2, 0, 4), tSrK(j + 3, 0, 4));
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) tOsV(j, 0, 0) = tSrK(j, 0, 4);
                    #pragma unroll
                    for (int j = 8; j < 16; ++j) tOsV(j - 8, 0, 1) = tSrK(j, 0, 4);
                    cute::gemm(tiled_mma, tSrQ(_, _, 4), tSrK(_, _, 4), acc_s);
                }
                {
                    const float sc = unpack_e8m0(pfA.scale_hi, 1);
                    #pragma unroll
                    for (int j = 0; j < 16; j += 4)
                        dequant_fp8x4_rtz(pfA.a1.fp8_array[j >> 2], sc, tSrK(j, 0, 5), tSrK(j + 1, 0, 5), tSrK(j + 2, 0, 5), tSrK(j + 3, 0, 5));
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) tOsV(j, 0, 2) = tSrK(j, 0, 5);
                    #pragma unroll
                    for (int j = 8; j < 16; ++j) tOsV(j - 8, 0, 3) = tSrK(j, 0, 5);
                    cute::gemm(tiled_mma, tSrQ(_, _, 5), tSrK(_, _, 5), acc_s);
                }
            } else if (grp_idx == 1) {
                const float sc = unpack_e8m0(pfA.scale_hi, 2);
                #pragma unroll
                for (int j = 0; j < 16; j += 4)
                    dequant_fp8x4_rtz(pfA.a0.fp8_array[j >> 2], sc, tSrK(j, 0, 6), tSrK(j + 1, 0, 6), tSrK(j + 2, 0, 6), tSrK(j + 3, 0, 6));
                #pragma unroll
                for (int j = 0; j < 8; ++j) tOsV(j, 0, 4) = tSrK(j, 0, 6);
                #pragma unroll
                for (int j = 8; j < 16; ++j) tOsV(j - 8, 0, 5) = tSrK(j, 0, 6);
                cute::gemm(tiled_mma, tSrQ(_, _, 6), tSrK(_, _, 6), acc_s);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) tSrK(j, 0, 7) = Element::bitcast(pfA.r0.data_array[j]);
                #pragma unroll
                for (int j = 8; j < 16; ++j) tSrK(j, 0, 7) = Element::bitcast(pfA.r1.data_array[j - 8]);
                #pragma unroll
                for (int j = 0; j < 8; ++j) tOsV(j, 0, 6) = tSrK(j, 0, 7);
                #pragma unroll
                for (int j = 8; j < 16; ++j) tOsV(j - 8, 0, 7) = tSrK(j, 0, 7);
                cute::gemm(tiled_mma, tSrQ(_, _, 7), tSrK(_, _, 7), acc_s);
            }
            asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier" ::: "memory");
            // Each wave-group reads only the slices produced by the OTHER two groups
            #pragma unroll
            for (int k_idx = 4; k_idx < 8; ++k_idx) {
                const bool mine = (grp_idx == 0 && k_idx <= 5) || (grp_idx == 1 && k_idx == 6) || (grp_idx == 2 && k_idx == 7);
                if (!mine) {
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) tSrK(j, 0, k_idx) = tOsV(j & 7, 0, (k_idx - 4) * 2 + (j >> 3));
                    cute::gemm(tiled_mma, tSrQ(_, _, k_idx), tSrK(_, _, k_idx), acc_s);
                }
            }
        }

        // Load high V^T (rows 2, 3) from smem_v
        flash::__ds_read_m32x16_row_col_rrow_alt<0, 0, 2>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<0, 1, 2>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<0, 2, 2>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<0, 3, 2>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<1, 0, 3>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<1, 1, 3>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<1, 2, 3>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<1, 3, 3>(tOsVt, tOrVt_copy_view);
        asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier" ::: "memory");

        // ---- Phase B: PARALLEL dequant + tOsV store across ALL GROUPS ----
        if constexpr (GROUPS == 1) {
            #pragma unroll
            for (int k_idx = 0; k_idx < 4; ++k_idx) {
                const float sc = unpack_e8m0(cur_scale_lo, k_idx);
                #pragma unroll
                for (int j = 0; j < 16; j += 4) {
                    dequant_fp8x4_rtz(pfB.kB[k_idx].fp8_array[j >> 2], sc,
                                      tSrK(j, 0, k_idx), tSrK(j + 1, 0, k_idx),
                                      tSrK(j + 2, 0, k_idx), tSrK(j + 3, 0, k_idx));
                }
                #pragma unroll
                for (int j = 0; j < 8; ++j) tOsV(j, 0, k_idx * 2) = tSrK(j, 0, k_idx);
                #pragma unroll
                for (int j = 8; j < 16; ++j) tOsV(j - 8, 0, k_idx * 2 + 1) = tSrK(j, 0, k_idx);
                cute::gemm(tiled_mma, tSrQ(_, _, k_idx), tSrK(_, _, k_idx), acc_s);
            }
            asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier" ::: "memory");
        } else if constexpr (GROUPS == 2) {
            if (grp_idx == 0) {
                {
                    const float sc = unpack_e8m0(cur_scale_lo, 0);
                    #pragma unroll
                    for (int j = 0; j < 16; j += 4)
                        dequant_fp8x4_rtz(pfB.b0.fp8_array[j >> 2], sc, tSrK(j, 0, 0), tSrK(j + 1, 0, 0), tSrK(j + 2, 0, 0), tSrK(j + 3, 0, 0));
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) tOsV(j, 0, 0) = tSrK(j, 0, 0);
                    #pragma unroll
                    for (int j = 8; j < 16; ++j) tOsV(j - 8, 0, 1) = tSrK(j, 0, 0);
                    cute::gemm(tiled_mma, tSrQ(_, _, 0), tSrK(_, _, 0), acc_s);
                }
                {
                    const float sc = unpack_e8m0(cur_scale_lo, 1);
                    #pragma unroll
                    for (int j = 0; j < 16; j += 4)
                        dequant_fp8x4_rtz(pfB.b1.fp8_array[j >> 2], sc, tSrK(j, 0, 1), tSrK(j + 1, 0, 1), tSrK(j + 2, 0, 1), tSrK(j + 3, 0, 1));
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) tOsV(j, 0, 2) = tSrK(j, 0, 1);
                    #pragma unroll
                    for (int j = 8; j < 16; ++j) tOsV(j - 8, 0, 3) = tSrK(j, 0, 1);
                    cute::gemm(tiled_mma, tSrQ(_, _, 1), tSrK(_, _, 1), acc_s);
                }
            } else {
                {
                    const float sc = unpack_e8m0(cur_scale_lo, 2);
                    #pragma unroll
                    for (int j = 0; j < 16; j += 4)
                        dequant_fp8x4_rtz(pfB.b0.fp8_array[j >> 2], sc, tSrK(j, 0, 2), tSrK(j + 1, 0, 2), tSrK(j + 2, 0, 2), tSrK(j + 3, 0, 2));
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) tOsV(j, 0, 4) = tSrK(j, 0, 2);
                    #pragma unroll
                    for (int j = 8; j < 16; ++j) tOsV(j - 8, 0, 5) = tSrK(j, 0, 2);
                    cute::gemm(tiled_mma, tSrQ(_, _, 2), tSrK(_, _, 2), acc_s);
                }
                {
                    const float sc = unpack_e8m0(cur_scale_lo, 3);
                    #pragma unroll
                    for (int j = 0; j < 16; j += 4)
                        dequant_fp8x4_rtz(pfB.b1.fp8_array[j >> 2], sc, tSrK(j, 0, 3), tSrK(j + 1, 0, 3), tSrK(j + 2, 0, 3), tSrK(j + 3, 0, 3));
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) tOsV(j, 0, 6) = tSrK(j, 0, 3);
                    #pragma unroll
                    for (int j = 8; j < 16; ++j) tOsV(j - 8, 0, 7) = tSrK(j, 0, 3);
                    cute::gemm(tiled_mma, tSrQ(_, _, 3), tSrK(_, _, 3), acc_s);
                }
            }
            asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier" ::: "memory");
            if (grp_idx == 0) {
                #pragma unroll
                for (int k_idx = 2; k_idx < 4; ++k_idx) {
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) tSrK(j, 0, k_idx) = tOsV(j & 7, 0, k_idx * 2 + (j >> 3));
                    cute::gemm(tiled_mma, tSrQ(_, _, k_idx), tSrK(_, _, k_idx), acc_s);
                }
            } else {
                #pragma unroll
                for (int k_idx = 0; k_idx < 2; ++k_idx) {
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) tSrK(j, 0, k_idx) = tOsV(j & 7, 0, k_idx * 2 + (j >> 3));
                    cute::gemm(tiled_mma, tSrQ(_, _, k_idx), tSrK(_, _, k_idx), acc_s);
                }
            }
        } else {
            // GROUPS == 3
            if (grp_idx == 0) {
                {
                    const float sc = unpack_e8m0(cur_scale_lo, 0);
                    #pragma unroll
                    for (int j = 0; j < 16; j += 4)
                        dequant_fp8x4_rtz(pfB.b0.fp8_array[j >> 2], sc, tSrK(j, 0, 0), tSrK(j + 1, 0, 0), tSrK(j + 2, 0, 0), tSrK(j + 3, 0, 0));
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) tOsV(j, 0, 0) = tSrK(j, 0, 0);
                    #pragma unroll
                    for (int j = 8; j < 16; ++j) tOsV(j - 8, 0, 1) = tSrK(j, 0, 0);
                    cute::gemm(tiled_mma, tSrQ(_, _, 0), tSrK(_, _, 0), acc_s);
                }
                {
                    const float sc = unpack_e8m0(cur_scale_lo, 1);
                    #pragma unroll
                    for (int j = 0; j < 16; j += 4)
                        dequant_fp8x4_rtz(pfB.b1.fp8_array[j >> 2], sc, tSrK(j, 0, 1), tSrK(j + 1, 0, 1), tSrK(j + 2, 0, 1), tSrK(j + 3, 0, 1));
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) tOsV(j, 0, 2) = tSrK(j, 0, 1);
                    #pragma unroll
                    for (int j = 8; j < 16; ++j) tOsV(j - 8, 0, 3) = tSrK(j, 0, 1);
                    cute::gemm(tiled_mma, tSrQ(_, _, 1), tSrK(_, _, 1), acc_s);
                }
            } else if (grp_idx == 1) {
                const float sc = unpack_e8m0(cur_scale_lo, 2);
                #pragma unroll
                for (int j = 0; j < 16; j += 4)
                    dequant_fp8x4_rtz(pfB.b0.fp8_array[j >> 2], sc, tSrK(j, 0, 2), tSrK(j + 1, 0, 2), tSrK(j + 2, 0, 2), tSrK(j + 3, 0, 2));
                #pragma unroll
                for (int j = 0; j < 8; ++j) tOsV(j, 0, 4) = tSrK(j, 0, 2);
                #pragma unroll
                for (int j = 8; j < 16; ++j) tOsV(j - 8, 0, 5) = tSrK(j, 0, 2);
                cute::gemm(tiled_mma, tSrQ(_, _, 2), tSrK(_, _, 2), acc_s);
            } else {
                const float sc = unpack_e8m0(cur_scale_lo, 3);
                #pragma unroll
                for (int j = 0; j < 16; j += 4)
                    dequant_fp8x4_rtz(pfB.b0.fp8_array[j >> 2], sc, tSrK(j, 0, 3), tSrK(j + 1, 0, 3), tSrK(j + 2, 0, 3), tSrK(j + 3, 0, 3));
                #pragma unroll
                for (int j = 0; j < 8; ++j) tOsV(j, 0, 6) = tSrK(j, 0, 3);
                #pragma unroll
                for (int j = 8; j < 16; ++j) tOsV(j - 8, 0, 7) = tSrK(j, 0, 3);
                cute::gemm(tiled_mma, tSrQ(_, _, 3), tSrK(_, _, 3), acc_s);
            }
            asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier" ::: "memory");
            #pragma unroll
            for (int k_idx = 0; k_idx < 4; ++k_idx) {
                const bool mine = (grp_idx == 0 && k_idx <= 1) || (grp_idx == 1 && k_idx == 2) || (grp_idx == 2 && k_idx == 3);
                if (!mine) {
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) tSrK(j, 0, k_idx) = tOsV(j & 7, 0, k_idx * 2 + (j >> 3));
                    cute::gemm(tiled_mma, tSrQ(_, _, k_idx), tSrK(_, _, k_idx), acc_s);
                }
            }
        }

        // Load low V^T (row 0) from smem_v
        flash::__ds_read_m32x16_row_col_rrow_alt<0, 0, 0>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<0, 1, 0>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<0, 2, 0>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_rrow_alt<0, 3, 0>(tOsVt, tOrVt_copy_view);

        // SOFTWARE PIPELINE: issue blk+1's Phase-A KV loads RIGHT NOW so they fly completely in parallel
        // behind Softmax + m1_group_convert_p + PV (ALL barriers use lgkmcnt(0) only — ZERO vmcnt drain!!)!
        if constexpr (ENABLE_PIPE) {
            if (blk + 1 < end_block) {
                cur_tok = next_tok;
                cur_msk = next_msk;
                const KvAddrHelper& kv_nxt = (blk + 1 >= num_orig_blocks) ? kv_extra : kv_main;
                if constexpr (GROUPS == 1) {
                    pfA = issue_pfA_g1(kv_nxt, cur_tok, col_idx);
                } else {
                    pfA = issue_pfA_grp<GROUPS>(kv_nxt, cur_tok, col_idx, grp_idx);
                }
                if (blk + 2 < end_block) read_tok_at(blk + 2, next_tok, next_msk);
            }
        }
        asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier" ::: "memory");

        // ---- Mask + Online Softmax ----
        uint64_t masked;
        if constexpr (USE_UNION_MASK) {
            const uint8_t bit = static_cast<uint8_t>(1u << tok_idx);
            masked = __ballot((blk_tok == -1) || ((blk_msk & bit) == 0));
        } else {
            masked = __ballot(blk_tok == -1);
        }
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

        // ---- PV (interleaved with row-1 ds_read) ----
        flash::__ds_read_m32x16_row_col_alt<1, 0>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_alt<1, 1>(tOsVt, tOrVt_copy_view);
        cute::gemm(tiled_mma_o, tOrP(_, _, 0), tOrVt(_, _, 0), acc_o);
        cute::gemm(tiled_mma_o, tOrP(_, _, 1), tOrVt(_, _, 1), acc_o);
        flash::__ds_read_m32x16_row_col_alt<1, 2>(tOsVt, tOrVt_copy_view);
        flash::__ds_read_m32x16_row_col_alt<1, 3>(tOsVt, tOrVt_copy_view);
        cute::gemm(tiled_mma_o, tOrP(_, _, 2), tOrVt(_, _, 2), acc_o);
        cute::gemm(tiled_mma_o, tOrP(_, _, 3), tOrVt(_, _, 3), acc_o);

        if constexpr (!ENABLE_PIPE) {
            if (blk + 1 < end_block) {
                cur_tok = next_tok;
                cur_msk = next_msk;
                const KvAddrHelper& kv_nxt = (blk + 1 >= num_orig_blocks) ? kv_extra : kv_main;
                if constexpr (GROUPS == 1) {
                    pfA = issue_pfA_g1(kv_nxt, cur_tok, col_idx);
                } else {
                    pfA = issue_pfA_grp<GROUPS>(kv_nxt, cur_tok, col_idx, grp_idx);
                }
                if (blk + 2 < end_block) read_tok_at(blk + 2, next_tok, next_msk);
            }
        }
        if (blk + 1 < end_block) {
            asm volatile("s_waitcnt lgkmcnt(0) \n\t s_barrier" ::: "memory");
        }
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
                float sink_delta = (lse(0) - rAttn_sink) * M1OPT_L2E_F;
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

// Fast lock-free LDS hash-table union builder for s_q=6 (20 KiB LDS -> 3 CTAs/CU!)
struct Sq6UnionMeta {
    int* main_ids;
    uint8_t* main_masks;
    int* main_lens;
    int main_cap;
    int* extra_ids;
    uint8_t* extra_masks;
    int* extra_lens;
    int extra_cap;
    int num_reqs;
    int flat_mode;
};

__global__ void __launch_bounds__(256, 3)
build_sq6_kv_union_kernel(const SparseAttnDecodeParams params, Sq6UnionMeta u) {
    constexpr int HT_SIZE = 4096;
    constexpr int HT_MASK = HT_SIZE - 1;
    __shared__ int ht_keys[HT_SIZE];
    __shared__ uint32_t ht_masks_w[HT_SIZE / 4];
    __shared__ int s_out_count;
    __shared__ int s_all_same;

    const int req = blockIdx.x;
    const int is_extra = blockIdx.y;
    if (req >= u.num_reqs) return;
    if (is_extra && params.extra_kv == nullptr) return;

    const int tid = threadIdx.x;
    const int lane = tid & 63;
    const int W = is_extra ? params.extra_topk : params.topk;
    const int out_cap = is_extra ? u.extra_cap : u.main_cap;
    int* out_ids = (is_extra ? u.extra_ids : u.main_ids) + (int64_t)req * out_cap;
    uint8_t* out_masks = (is_extra ? u.extra_masks : u.main_masks) + (int64_t)req * out_cap;
    int* out_len_ptr = (is_extra ? u.extra_lens : u.main_lens) + req;

    const int* base_ptr = is_extra ? params.extra_indices : params.indices;
    const int64_t req_stride = u.flat_mode
        ? static_cast<int64_t>(6) * (is_extra ? params.stride_extra_indices_b : params.stride_indices_b)
        : static_cast<int64_t>(is_extra ? params.stride_extra_indices_b : params.stride_indices_b);
    const int64_t tok_stride = u.flat_mode
        ? static_cast<int64_t>(is_extra ? params.stride_extra_indices_b : params.stride_indices_b)
        : static_cast<int64_t>(is_extra ? params.stride_extra_indices_s_q : params.stride_indices_s_q);
    const int* len_arr = is_extra ? params.extra_topk_length : params.topk_length;

    int lens[6];
    #pragma unroll
    for (int t = 0; t < 6; ++t) {
        int l = W;
        if (len_arr != nullptr) {
            l = u.flat_mode ? len_arr[req * 6 + t] : len_arr[req];
        }
        lens[t] = max(0, min(l, W));
    }

    if (tid == 0) s_all_same = 1;
    __syncthreads();
    if (lens[0] != lens[1] || lens[0] != lens[2] || lens[0] != lens[3] || lens[0] != lens[4] || lens[0] != lens[5]) {
        if (tid == 0) s_all_same = 0;
    } else if (tok_stride != 0) {
        const int* row0 = base_ptr + (int64_t)req * req_stride;
        bool same = true;
        for (int j = tid; j < lens[0]; j += 256) {
            const int v0 = row0[j];
            #pragma unroll
            for (int t = 1; t < 6; ++t) {
                if (row0[t * tok_stride + j] != v0) same = false;
            }
        }
        if (!same) atomicExch(&s_all_same, 0);
    }
    __syncthreads();

    if (s_all_same) {
        const int L = lens[0];
        const int* row0 = base_ptr + (int64_t)req * req_stride;
        for (int j = tid; j < L; j += 256) {
            const int v = row0[j];
            out_ids[j] = v;
            out_masks[j] = (v >= 0) ? 0x3Fu : 0u;
        }
        if (tid == 0) *out_len_ptr = L;
        return;
    }

    int4* hk4 = reinterpret_cast<int4*>(ht_keys);
    const int4 neg1 = make_int4(-1, -1, -1, -1);
    #pragma unroll
    for (int i = tid; i < HT_SIZE / 4; i += 256) {
        hk4[i] = neg1;
        ht_masks_w[i] = 0u;
    }
    if (tid == 0) s_out_count = 0;
    __syncthreads();

    const int* req_base = base_ptr + (int64_t)req * req_stride;
    for (int t = 0; t < 6; ++t) {
        const int L = lens[t];
        const int* row_ptr = req_base + (int64_t)t * tok_stride;
        const uint32_t bit = 1u << t;
        for (int j = tid; j < L; j += 256) {
            const int key = row_ptr[j];
            if (key < 0) continue;
            uint32_t h = (static_cast<uint32_t>(key) * 2654435761u) & HT_MASK;
            bool inserted = false;
            for (int probe = 0; probe < 128; ++probe) {
                const uint32_t slot = (h + probe) & HT_MASK;
                int prev = ht_keys[slot];
                if (prev == -1) {
                    prev = atomicCAS(&ht_keys[slot], -1, key);
                }
                if (prev == -1 || prev == key) {
                    const uint32_t shift = (slot & 3u) * 8u;
                    const uint32_t old_w = atomicOr(&ht_masks_w[slot >> 2], bit << shift);
                    if (((old_w >> shift) & bit) == 0u) {
                        inserted = true;
                        break;
                    }
                }
            }
            if (!inserted) {
                const int pos = atomicAdd(&s_out_count, 1);
                if (pos < out_cap) {
                    out_ids[pos] = key;
                    out_masks[pos] = static_cast<uint8_t>(bit);
                }
            }
        }
    }
    __syncthreads();

    const uint64_t before_mask = (lane == 0) ? 0ull : ((1ull << lane) - 1ull);
    for (int base = 0; base < HT_SIZE; base += 256) {
        const int slot = base + tid;
        const int k = ht_keys[slot];
        const bool valid = (k != -1);
        const uint64_t votes = __ballot(valid);
        if (votes) {
            int dst_base = 0;
            if (lane == 0) dst_base = atomicAdd(&s_out_count, __popcll(votes));
            dst_base = __shfl(dst_base, 0, 64);
            if (valid) {
                const int pos = dst_base + __popcll(votes & before_mask);
                if (pos < out_cap) {
                    out_ids[pos] = k;
                    out_masks[pos] = static_cast<uint8_t>((ht_masks_w[slot >> 2] >> ((slot & 3) * 8)) & 0xffu);
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0) *out_len_ptr = min(s_out_count, out_cap);
}

inline void launch_model1_h64_4wave_headshare(const SparseAttnDecodeParams& params, int mode) {
    // mode 1: Hs8_ParPipe (512T, 2-way parallel load+dequant + inter-block prefetch)
    // mode 2: G1_Pipe     (256T, 2 CTAs/CU, lds_direct_copy_q + inter-block prefetch)
    // mode 5: Hs8_ParNoPipe (512T, 2-way parallel load+dequant, no inter-block prefetch)
    if (mode == 2) {
        constexpr size_t smem_size = 32768;
        dim3 grid(4, params.s_q, params.b * params.fixed_num_splits);
        if (params.topk_length != nullptr) {
            flash_fwd_model1_parpipe_kernel<1, true, false, false, true><<<grid, 256, smem_size, params.stream>>>(
                params, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, 0, 0, 0);
        } else {
            flash_fwd_model1_parpipe_kernel<1, false, false, false, true><<<grid, 256, smem_size, params.stream>>>(
                params, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, 0, 0, 0);
        }
    } else if (mode == 5) {
        constexpr size_t smem_size = 32768 + 2 * 2048 + 2 * 256 * 2;
        dim3 grid(2, params.s_q, params.b * params.fixed_num_splits);
        if (params.topk_length != nullptr) {
            flash_fwd_model1_parpipe_kernel<2, true, false, false, false><<<grid, 512, smem_size, params.stream>>>(
                params, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, 0, 0, 0);
        } else {
            flash_fwd_model1_parpipe_kernel<2, false, false, false, false><<<grid, 512, smem_size, params.stream>>>(
                params, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, 0, 0, 0);
        }
    } else {
        constexpr size_t smem_size = 32768 + 2 * 2048 + 2 * 256 * 2;
        dim3 grid(2, params.s_q, params.b * params.fixed_num_splits);
        if (params.topk_length != nullptr) {
            flash_fwd_model1_parpipe_kernel<2, true, false, false, true><<<grid, 512, smem_size, params.stream>>>(
                params, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, 0, 0, 0);
        } else {
            flash_fwd_model1_parpipe_kernel<2, false, false, false, true><<<grid, 512, smem_size, params.stream>>>(
                params, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, 0, 0, 0);
        }
    }
    CHECK_CUDA_KERNEL_LAUNCH();
}

inline void launch_model1_h64_sq6(const SparseAttnDecodeParams& params, const Sq6UnionMeta& u, int variant) {
    // variant 3: Sq3_ParPipe (768T, 3-way parallel load+dequant across 3 query tokens + inter-block prefetch)
    // variant 4: Sq2_ParPipe (512T, 2-way parallel load+dequant across 2 query tokens + inter-block prefetch)
    const bool use_sq2 = (variant == 4);
    if (u.main_ids == nullptr) {
        if (use_sq2) {
            constexpr size_t smem_size = 32768 + 2 * 2048 + 2 * 256 * 2;
            dim3 grid(4, 3, params.b * params.fixed_num_splits);
            if (params.topk_length != nullptr) {
                flash_fwd_model1_parpipe_kernel<2, true, true, false, true><<<grid, 512, smem_size, params.stream>>>(
                    params, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, 0, 0, 0);
            } else {
                flash_fwd_model1_parpipe_kernel<2, false, true, false, true><<<grid, 512, smem_size, params.stream>>>(
                    params, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, 0, 0, 0);
            }
        } else {
            constexpr size_t smem_size = 32768 + 3 * 2048 + 3 * 256 * 2;
            dim3 grid(4, 2, params.b * params.fixed_num_splits);
            if (params.topk_length != nullptr) {
                flash_fwd_model1_parpipe_kernel<3, true, true, false, true><<<grid, 768, smem_size, params.stream>>>(
                    params, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, 0, 0, 0);
            } else {
                flash_fwd_model1_parpipe_kernel<3, false, true, false, true><<<grid, 768, smem_size, params.stream>>>(
                    params, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, 0, 0, 0);
            }
        }
        CHECK_CUDA_KERNEL_LAUNCH();
        return;
    }

    const int num_banks = (params.extra_kv != nullptr) ? 2 : 1;
    build_sq6_kv_union_kernel<<<dim3(u.num_reqs, num_banks), 256, 0, params.stream>>>(params, u);
    CHECK_CUDA_KERNEL_LAUNCH();

    if (use_sq2) {
        constexpr size_t smem_size = 32768 + 2 * 2048 + 2 * 256 * 2;
        dim3 grid(4, 3, u.num_reqs * params.fixed_num_splits);
        flash_fwd_model1_parpipe_kernel<2, true, true, true, true><<<grid, 512, smem_size, params.stream>>>(
            params, u.main_ids, u.main_masks, u.main_lens, u.main_cap,
            u.extra_ids, u.extra_masks, u.extra_lens, u.extra_cap,
            u.num_reqs, u.flat_mode);
    } else {
        constexpr size_t smem_size = 32768 + 3 * 2048 + 3 * 256 * 2;
        dim3 grid(4, 2, u.num_reqs * params.fixed_num_splits);
        flash_fwd_model1_parpipe_kernel<3, true, true, true, true><<<grid, 768, smem_size, params.stream>>>(
            params, u.main_ids, u.main_masks, u.main_lens, u.main_cap,
            u.extra_ids, u.extra_masks, u.extra_lens, u.extra_cap,
            u.num_reqs, u.flat_mode);
    }
    CHECK_CUDA_KERNEL_LAUNCH();
}

}  // namespace gfx93::decode::sparse_fp8::model1_opt
