#pragma once

#include "common.h"
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cutlass/fast_math.h>

#include "params.h"

#include "gfx93/decode/sparse_fp8/splitkv_mla.h"
#include "gfx93/decode/sparse_fp8/kv_format_rope_fp8.h"
#include "gfx93/decode/sparse_fp8/fixed_split_policy.h"
#include "gfx93/decode/sparse_bf16_dsa/fwd.h"
#include "gfx9/decode/get_decoding_sched_meta/get_decoding_sched_meta.h"
#include "gfx9/decode/combine/combine.h"

// Feature set of sparse decoding kernels
enum class DecodeFeatures : int {
    HEAD_16,
    HEAD_32,
    HEAD_64,
    HEAD_128,

    HEAD_DIM_576,
    HEAD_DIM_512,

    V32_KVCACHE_FORMAT,
    MODEL1_KVCACHE_FORMAT,
    V32_ROPE_FP8_KVCACHE_FORMAT,
    MODEL1_ROPE_FP8_KVCACHE_FORMAT,
    MODEL1_ROPE_E8M0_KVCACHE_FORMAT,

    ATTN_SINK,
    TOPK_LENGTH,
    EXTRA_KVCACHE,
    EXTRA_TOPK_LENGTH
};

struct DecodeImplMeta {
    int num_sm_parts;
    int fixed_overhead_num_blocks;
    int block_size_topk;
};

class DecodeImplBase : public ImplBase<
    SparseAttnDecodeParams,
    DecodeFeatures
> {
public:
    virtual DecodeImplMeta get_meta(int h_q, int s_q) = 0;
};

class Decode_Sm90_Impl : public DecodeImplBase {
    DECLARE_SUPPORTED_FEATURES(
        DecodeFeatures::HEAD_16,
        DecodeFeatures::HEAD_32,
        DecodeFeatures::HEAD_64,
        DecodeFeatures::HEAD_128,
        DecodeFeatures::HEAD_DIM_512,
        DecodeFeatures::HEAD_DIM_576,
        DecodeFeatures::V32_KVCACHE_FORMAT,
        DecodeFeatures::MODEL1_KVCACHE_FORMAT,
        DecodeFeatures::V32_ROPE_FP8_KVCACHE_FORMAT,
        DecodeFeatures::MODEL1_ROPE_FP8_KVCACHE_FORMAT,
        DecodeFeatures::MODEL1_ROPE_E8M0_KVCACHE_FORMAT,
        DecodeFeatures::ATTN_SINK,
        DecodeFeatures::TOPK_LENGTH,
        DecodeFeatures::EXTRA_KVCACHE,
        DecodeFeatures::EXTRA_TOPK_LENGTH
    )

public:
    DecodeImplMeta get_meta(int h_q, int s_q) override {
        Arch arch = Arch();
        if (h_q <= 16) {
            return {
                std::max(arch.num_sms * 2 / s_q / cutlass::ceil_div(h_q, 16), 1),
                5,
                64
            };
        }
        return {
            std::max(arch.num_sms / s_q / cutlass::ceil_div(h_q, 64), 1),
            5,
            64
        };
    }

protected:
    void run_(const SparseAttnDecodeParams &params, const std::vector<FeatureT> &required_features) override {
        DISPATCH_MODEL_TYPE(params.model_type, MODEL_TYPE, [&]() {
            DISPATCH_NUM_HEADS(params.h_q, NUM_HEADS, [&]() {
                gfx93::decode::sparse_fp8::run_flash_splitkv_mla_fp8_sparse_kernel<MODEL_TYPE, NUM_HEADS>(params);
            });
        });
    }
};

static std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, std::optional<at::Tensor>>
sparse_attn_decode_interface(
    const at::Tensor &q,   // [b, s_q, h_q, d_qk]
    const at::Tensor &kv,   // [num_blocks, page_block_size, h_k, d_qk]
    const at::Tensor &indices,    // [b, s_q, topk]
    const std::optional<at::Tensor> &topk_length,   // [b, s_q]
    const std::optional<at::Tensor> &attn_sink, // [h_q]
    std::optional<at::Tensor> &tile_scheduler_metadata,   // num_sm_parts x (DecodingSchedMetaSize/4)
    std::optional<at::Tensor> &num_splits,                // batch_size + 1
    const std::optional<at::Tensor> &extra_kv,
    const std::optional<at::Tensor> &extra_indices,
    const std::optional<at::Tensor> &extra_topk_length,
    int d_v,
    float sm_scale,
    // MSA 128 only: separate V cache and per-tensor fp8 scales. All default to
    // nullopt so the existing DSA call sites keep their positional arguments.
    const std::optional<at::Tensor> &v = std::nullopt,
    const std::optional<at::Tensor> &q_scale = std::nullopt,
    const std::optional<at::Tensor> &k_scale = std::nullopt,
    const std::optional<at::Tensor> &v_scale = std::nullopt,
    const std::optional<at::Tensor> &p_scale = std::nullopt
) {
    using bf16 = cutlass::bfloat16_t;

    // Check the architecture of q's device: switch to it before Arch() queries the current device.
    TORCH_CHECK(q.is_cuda(), "q must be on CUDA");
    at::cuda::CUDAGuard device_guard{(char)q.get_device()};
    Arch arch = Arch();
    if (!(arch.is_gfx93x() || arch.is_gfx92x())) {
        TORCH_CHECK(false, "Sparse decode MLA is only supported on gfx928, gfx92a, gfx936 or gfx938 architecture");
    }
    KU_CHECK_NDIM(q, 4);
    KU_CHECK_NDIM(kv, 4);
    // MSA 128/128 64:4 carries one topk list per kv head: [b, s_q, h_kv, topk].
    const bool is_msa128 = q.size(3) == 128;
    if (is_msa128) {
        TORCH_CHECK(indices.dim() == 3 || indices.dim() == 4,
                    "MSA128 decode indices must be [b, s_q, h_kv, topk] or [b, s_q, topk]");
    } else {
        KU_CHECK_NDIM(indices, 3);
    }

    int b = q.size(0);
    int s_q = q.size(1);
    int h_q = q.size(2);
    int d_qk = q.size(3);
    int num_blocks = kv.size(0);
    int page_block_size = kv.size(1);
    int h_kv = kv.size(2);
    int topk = indices.size(-1);

    bool have_topk_length = topk_length.has_value();
    bool have_extra_kcache = extra_kv.has_value();
    bool have_extra_topk_length = extra_topk_length.has_value();
    bool have_attn_sink = attn_sink.has_value();

    if (is_msa128) {
        TORCH_CHECK(d_qk == 128 && d_v == 128 && topk == 2048,
                    "MSA128 decode requires d_qk=d_v=128 and topk=2048");
        msa128::stage3::DecodeArgs msa_args{
            q, kv, indices, topk_length, attn_sink, v,
            q_scale, k_scale, v_scale, p_scale, d_v, sm_scale};
        auto msa_result = msa128::stage3::decode(msa_args, tile_scheduler_metadata, num_splits);
        if (std::get<0>(msa_result).defined()) {
            return msa_result;
        }
    }

    if (kv.dtype() == torch::kBFloat16) {
        return gfx93::decode::sparse_bf16_dsa::run(
            q, kv, indices, topk_length, attn_sink,
            tile_scheduler_metadata, num_splits,
            extra_kv, extra_indices, extra_topk_length,
            d_v, sm_scale);
    }

    int extra_num_blocks = 0, extra_page_block_size = 0, extra_topk = 0;
    if (have_extra_kcache) {
        extra_num_blocks = extra_kv->size(0);
        extra_page_block_size = extra_kv->size(1);
    }
    if (extra_indices.has_value()) {
        extra_topk = extra_indices->size(-1);
    }

    // metadata sanity check
    TORCH_CHECK(b > 0);
    TORCH_CHECK(s_q > 0);
    TORCH_CHECK(h_q > 0);
    TORCH_CHECK(h_kv == 1 || is_msa128, "Currently only MQA (i.e. h_kv == 1) is supported for sparse decoding");
    TORCH_CHECK(d_qk == 576 || d_qk == 512 || is_msa128,
                "Only head_size_k == 576, 512 or MSA 128 is supported for sparse decoding");
    TORCH_CHECK(d_v == 512 || is_msa128, "Only head_size_v == 512 or MSA 128 is supported for sparse decoding");
    TORCH_CHECK(topk > 0);

    if (have_extra_kcache) {
        TORCH_CHECK(extra_indices.has_value(), "extra_indices_in_kvcache must be provided when extra_kcache is provided for sparse attention");
    } else {
        TORCH_CHECK(!extra_indices.has_value(), "extra_indices_in_kvcache must not be provided when extra_k_cache is not provided");
        TORCH_CHECK(!extra_topk_length.has_value(), "extra_topk_length must not be provided when extra_k_cache is not provided");
    }

    // Check device
    KU_CHECK_DEVICE(q);
    KU_CHECK_DEVICE(kv);
    KU_CHECK_DEVICE(indices);
    KU_CHECK_DEVICE(topk_length);
    KU_CHECK_DEVICE(attn_sink);
    KU_CHECK_DEVICE(tile_scheduler_metadata);
    KU_CHECK_DEVICE(num_splits);
    KU_CHECK_DEVICE(extra_kv);
    KU_CHECK_DEVICE(extra_indices);
    KU_CHECK_DEVICE(extra_topk_length);

    // Check data type
    KU_CHECK_DTYPE(q, torch::kBFloat16);
    TORCH_CHECK(kv.dtype() == torch::kFloat8_e4m3fn || kv.dtype() == torch::kInt8 || kv.dtype() == torch::kUInt8, "key must have dtype fp8_e4m3fn, int8 or uint8");
    if (extra_kv.has_value()) {
        TORCH_CHECK(extra_kv->dtype() == torch::kFloat8_e4m3fn || extra_kv->dtype() == torch::kInt8 || extra_kv->dtype() == torch::kUInt8, "extra k cache must have dtype fp8_e4m3fn, int8 or uint8");
    }
    KU_CHECK_DTYPE(indices, torch::kInt32);
    KU_CHECK_DTYPE(topk_length, torch::kInt32);
    KU_CHECK_DTYPE(attn_sink, torch::kFloat32);
    KU_CHECK_DTYPE(tile_scheduler_metadata, torch::kInt32);
    KU_CHECK_DTYPE(num_splits, torch::kInt32);
    KU_CHECK_DTYPE(extra_indices, torch::kInt32);
    KU_CHECK_DTYPE(extra_topk_length, torch::kInt32);
    
    // Check layout
    KU_CHECK_LAST_DIM_CONTIGUOUS(q);
    KU_CHECK_LAST_DIM_CONTIGUOUS(kv);
    KU_CHECK_LAST_DIM_CONTIGUOUS(indices);
    KU_CHECK_CONTIGUOUS(topk_length);
    KU_CHECK_CONTIGUOUS(attn_sink);

    KU_CHECK_CONTIGUOUS(tile_scheduler_metadata);
    KU_CHECK_CONTIGUOUS(num_splits);

    KU_CHECK_LAST_DIM_CONTIGUOUS(extra_kv);
    KU_CHECK_LAST_DIM_CONTIGUOUS(extra_indices);
    KU_CHECK_CONTIGUOUS(extra_topk_length);
    
    // Check shape
    KU_CHECK_SHAPE(q, b, s_q, h_q, d_qk);
    // FP8 KV cache format. d_qk picks the family; for d_qk == 576 the row width
    // distinguishes the bf16-RoPE layout (656 B) from the RoPE-FP8 layout (608 B).
    ModelType model_type = ModelType::V32;
    {
        int bytes_per_token = 0;
        if (d_qk == 576 && d_v == 512) {
            // The row width identifies the 576-dim layout: 656 = V32 (bf16 RoPE),
            // 608 = V32_ROPE_FP8 (RoPE quantized with one fp32 scale per token).
            namespace kvfmt = gfx93::decode::sparse_fp8;
            const int64_t row_bytes = kv.dim() == 4 ? kv.size(3) : -1;
            if (row_bytes == kvfmt::rope_fp8::kBytesPerToken) {
                bytes_per_token = kvfmt::rope_fp8::kBytesPerToken;
                model_type = ModelType::V32_ROPE_FP8;
            } else {
                // V3.2 style
                bytes_per_token = 512 + 64*2 + (512/128)*4;
                model_type = ModelType::V32;
            }
        } else if (d_qk == 512 && d_v == 512) {
            // Row width selects the layout: 584 = MODEL1, 528 = MODEL1_ROPE_FP8,
            // 520 = MODEL1_ROPE_E8M0 (opt-in research format, see below).
	    namespace kvfmt = gfx93::decode::sparse_fp8;
            const int64_t row_bytes = kv.dim() == 4 ? kv.size(3) : -1;
            if (row_bytes == kvfmt::model1_rope_fp8::kBytesPerToken) {
                bytes_per_token = kvfmt::model1_rope_fp8::kBytesPerToken;
                model_type = ModelType::MODEL1_ROPE_FP8;
            } else if (row_bytes == kvfmt::model1_rope_e8m0::kBytesPerToken) {
                const char* e8m0_env = std::getenv("FLASH_MLA_ENABLE_ROPE_E8M0");
                TORCH_CHECK(e8m0_env != nullptr && std::string(e8m0_env) == "1",
                            "520-byte KV cache rows use the experimental e8m0 RoPE scale; "
                            "set FLASH_MLA_ENABLE_ROPE_E8M0=1 to accept them");
		bytes_per_token = kvfmt::model1_rope_e8m0::kBytesPerToken;
                model_type = ModelType::MODEL1_ROPE_E8M0;
            } else {
                // MODEL1 style
                bytes_per_token = 448 + 64*2 + (448/64)*1 + 1;
                model_type = ModelType::MODEL1;
            }
        } else {
            TORCH_CHECK(false, "Unsupported head sizes for is_fp8_kvcache == True");
        }
        KU_CHECK_SHAPE(kv, num_blocks, page_block_size, h_kv, bytes_per_token);
        KU_CHECK_SHAPE(extra_kv, extra_num_blocks, extra_page_block_size, h_kv, bytes_per_token);
        TORCH_CHECK(kv.stride(1) == bytes_per_token, "The whole block must be contiguous when is_fp8_cache is True for kv cache");
        if (extra_kv.has_value()) {
            TORCH_CHECK(extra_kv->stride(1) == bytes_per_token, "The whole block must be contiguous when is_fp8_cache is True for extra kv cache");
        }
	// Decode kernels use 16-byte vector loads: base pointer and page stride must be 16 B aligned.
        // 656/608/528 rows are 16 B multiples; 584/520 need even page_block_size or page-tail padding.
        auto check_kv_alignment = [](const at::Tensor& t, const char* what) {
            TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                        what, ": base pointer is not 16-byte aligned");
            TORCH_CHECK(t.size(0) <= 1 || t.stride(0) % 16 == 0,
                        what, ": page stride is ", t.stride(0),
                        " bytes, not a multiple of 16; pad each page to a 16-byte multiple");
        };
        check_kv_alignment(kv, "k_cache");
        if (extra_kv.has_value()) check_kv_alignment(*extra_kv, "extra_k_cache");
    }
    KU_CHECK_SHAPE(indices, b, s_q, topk);
    KU_CHECK_SHAPE(topk_length, b);
    KU_CHECK_SHAPE(attn_sink, h_q);
    KU_CHECK_SHAPE(extra_indices, b, s_q, extra_topk);
    KU_CHECK_SHAPE(extra_topk_length, b);

    // The extra (secondary) KV cache is only wired for the MODEL1 family: V32 never had it, so the 576-dim RoPE-FP8 format inherits that limitation.
    if (model_type == ModelType::V32_ROPE_FP8) {
        TORCH_CHECK(!have_extra_kcache,
                    "extra_kv is not supported for the V32 RoPE-FP8 KV cache format");
    }

    auto opts = q.options();
    // MSA fp8 decode writes bf16 O / fp32 lse. Sizing from q's fp8 dtype would
    // halve the buffers and the kernel writes past the end. DSA keeps q's dtype.
    if (q.dtype() == torch::kFloat8_e4m3fn && is_msa128) {
        opts = opts.dtype(torch::kBFloat16);
    }

    at::Tensor out = torch::empty({b, s_q, h_q, d_v}, opts);
    at::Tensor lse = torch::empty({b, s_q, h_q}, opts.dtype(at::kFloat));

    TORCH_CHECK(model_type == ModelType::V32 || model_type == ModelType::MODEL1
                    || model_type == ModelType::V32_ROPE_FP8
                    || model_type == ModelType::MODEL1_ROPE_FP8
                    || model_type == ModelType::MODEL1_ROPE_E8M0,
                "Unsupported d_qk: ", d_qk);
    bool print_param = false;
    if (const char* val = std::getenv("FLASH_MLA_PRINT_PARAM")) {
        print_param = (std::string(val) == "1");
    }
    if (print_param) {
        fprintf(stderr, "[FlashMLA] [sparse_attn_decode_interface] [%s] b = %d s_q = %d  h_q = %d d_qk = %d num_blocks = %d page_block_size = %d h_kv = %d topk = %d " 
            "bytes_per_token = %ld have_topk_length = %d "
            "have_extra_kcache = %d have_extra_topk_length = %d have_attn_sink = %d \n", 
            arch.archName.c_str(), 
            b, s_q, h_q, d_qk, num_blocks, page_block_size, h_kv, topk, kv.stride(1),
            have_topk_length,
            have_extra_kcache,
            have_extra_topk_length,
            have_attn_sink
        );
    }
    std::vector<DecodeFeatures> features;
    if (h_q <= 16) {
        features.push_back(DecodeFeatures::HEAD_16);
    } else if (h_q == 32) {
        features.push_back(DecodeFeatures::HEAD_32);
    } else if (h_q == 64) {
        features.push_back(DecodeFeatures::HEAD_64);
    } else if (h_q == 128) {
        features.push_back(DecodeFeatures::HEAD_128);
    } else {
        TORCH_CHECK(false, "Unsupported h_q: ", h_q);
    }
    if (d_qk == 576) {
        features.push_back(DecodeFeatures::HEAD_DIM_576);
    } else if (d_qk == 512) {
        features.push_back(DecodeFeatures::HEAD_DIM_512);
    } else {
        TORCH_CHECK(false, "Unsupported d_qk: ", d_qk);
    }
    if (model_type == ModelType::V32) {
        features.push_back(DecodeFeatures::V32_KVCACHE_FORMAT);
    } else if (model_type == ModelType::MODEL1) {
        features.push_back(DecodeFeatures::MODEL1_KVCACHE_FORMAT);
    } else if (model_type == ModelType::V32_ROPE_FP8) {
        features.push_back(DecodeFeatures::V32_ROPE_FP8_KVCACHE_FORMAT);
    } else if (model_type == ModelType::MODEL1_ROPE_FP8) {
        features.push_back(DecodeFeatures::MODEL1_ROPE_FP8_KVCACHE_FORMAT);
    } else if (model_type == ModelType::MODEL1_ROPE_E8M0) {
        features.push_back(DecodeFeatures::MODEL1_ROPE_E8M0_KVCACHE_FORMAT);
    } else {
        TORCH_CHECK(false, "Unsupported model type: ", (int)model_type);
    }
    if (have_attn_sink) {
        features.push_back(DecodeFeatures::ATTN_SINK);
    }
    if (have_topk_length) {
        features.push_back(DecodeFeatures::TOPK_LENGTH);
    }
    if (have_extra_kcache) {
        features.push_back(DecodeFeatures::EXTRA_KVCACHE);
    }
    if (have_extra_topk_length) {
        features.push_back(DecodeFeatures::EXTRA_TOPK_LENGTH);
    }

    DecodeImplBase* impl;
    if (arch.is_gfx93x() || arch.is_gfx92x()) {
        impl = new Decode_Sm90_Impl();
    } else {
        TORCH_CHECK(false, "Unsupported architecture for sparse decode fwd");
    }

    DecodeImplMeta impl_meta = impl->get_meta(h_q, s_q);
    bool force_no_split_kv = false;
    if (const char* val = std::getenv("FLASH_MLA_SPARSE_DECODE_DISABLE_SPLITKV")) {
        force_no_split_kv = (std::string(val) == "1");
    }
    constexpr int max_sched_meta_smem_size = 64 * 1024;
    bool sched_meta_smem_overflow = sizeof(int) * (static_cast<int64_t>(b) * 5 + 1) > max_sched_meta_smem_size;
    bool use_no_split_kv = force_no_split_kv || sched_meta_smem_overflow;
    if (use_no_split_kv) {
        constexpr int max_grid_z = 65535;
        impl_meta.num_sm_parts = std::min(b, max_grid_z);
    }

    SparseAttnDecodeParams params = {
        b, s_q, h_q, h_kv, d_qk, d_v,
        sm_scale, sm_scale * LOG_2_E,
        num_blocks, page_block_size, topk,
        model_type,

        (bf16*)q.data_ptr(),
        (bf16*)kv.data_ptr(),
        (int*)indices.data_ptr(),
        ku::get_optional_tensor_ptr<int>(topk_length),
        ku::get_optional_tensor_ptr<float>(attn_sink),
        (float*)lse.data_ptr(),
        (bf16*)out.data_ptr(),

        extra_num_blocks, extra_page_block_size, extra_topk,
        ku::get_optional_tensor_ptr<bf16>(extra_kv),
        ku::get_optional_tensor_ptr<int>(extra_indices),
        ku::get_optional_tensor_ptr<int>(extra_topk_length),

        int64_stride_to_int(q.stride(0)), int64_stride_to_int(q.stride(1)), int64_stride_to_int(q.stride(2)),
        int64_stride_to_int(kv.stride(0)), int64_stride_to_int(kv.stride(1)),
        int64_stride_to_int(indices.stride(0)), int64_stride_to_int(indices.stride(1)),
        int64_stride_to_int(lse.stride(0)), int64_stride_to_int(lse.stride(1)),
        int64_stride_to_int(out.stride(0)), int64_stride_to_int(out.stride(1)), int64_stride_to_int(out.stride(2)),

        have_extra_kcache ? int64_stride_to_int(extra_kv->stride(0)) : 0,
        have_extra_kcache ? int64_stride_to_int(extra_kv->stride(1)) : 0,
        have_extra_kcache ? int64_stride_to_int(extra_indices->stride(0)) : 0,
        have_extra_kcache ? int64_stride_to_int(extra_indices->stride(1)) : 0,
        at::cuda::getCurrentCUDAStream().stream()
    };

    at::Tensor o_accum, lse_accum;

    // Optimized gfx938 MODEL1 H64 fast paths (0 VGPR spills, register-resident Q, software-pipelined):
    // Env FLASH_MLA_MODEL1_OPT:
    //   "0" = stock
    //   "1" = Hs8_ParPipe (512T, 2-way parallel load+dequant, 32H/CTA, lds_direct_copy_q)
    //   "2" = G1_Pipe     (256T, 2 CTAs/CU, 16H/CTA, lds_direct_copy_q + inter-block prefetch)
    //   "3" = Sq3_ParPipe (768T, 3-way parallel load+dequant across 3 query tokens for s_q=6)
    //   "4" = Sq2_ParPipe (512T, 2-way parallel load+dequant across 2 query tokens for s_q=6)
    //   "5" = Hs8_ParNoPipe
    //   "6" (default) = Auto-dispatch best kernel & split per (b, s_q, stride_indices_s_q) on 64-CU gfx938
    int model1_opt_mode = 6;
    if (const char* env_opt = std::getenv("FLASH_MLA_MODEL1_OPT")) {
        model1_opt_mode = std::atoi(env_opt);
    }
    const bool use_model1_h64_opt =
        model1_opt_mode > 0 &&
        arch.is_gfx938() &&
        model_type == ModelType::MODEL1 &&
        h_q == 64 &&
        d_qk == 512 &&
        d_v == 512 &&
        topk % 64 == 0 &&
        (!have_extra_kcache || extra_topk % 64 == 0) &&
        ((page_block_size & (page_block_size - 1)) == 0) &&
        (!have_extra_kcache || ((extra_page_block_size & (extra_page_block_size - 1)) == 0));
    if (use_model1_h64_opt) {
        const int total_q = b * s_q;
        const bool sq6_eligible =
            ((s_q == 6) || (s_q == 1 && b >= 6 && (b % 6) == 0)) &&
            topk <= 512 && (!have_extra_kcache || extra_topk <= 512);
        const bool is_sq6_broadcast =
            (s_q == 6) && (params.stride_indices_s_q == 0) &&
            (!have_extra_kcache || params.stride_extra_indices_s_q == 0);
        int eff_mode = model1_opt_mode;
        if (model1_opt_mode == 6) {
            // Auto-dispatch on 64-CU gfx938:
            //   - sq6_eligible (both s_q==6 and flattened s_q==1, b%6==0): Sq3_Fused (mode 7)
            //     runs 256T (2 CTAs/CU = 128 slots) 3-token shared-KV fused kernel with 256T GPU union
            //     and zero-overhead in-kernel disjoint fallback.
            if (sq6_eligible) {
                eff_mode = 7;
            } else if (total_q >= 17 && total_q <= 32) {
                eff_mode = 1;
            } else {
                eff_mode = 2;
            }
        }
        const bool run_sq6 = ((eff_mode == 3 || eff_mode == 4 || eff_mode == 7) && sq6_eligible);
        const bool sq6_zero_union = run_sq6 && is_sq6_broadcast;

        const int total_max_blocks = std::max(1, (topk + 63) / 64) + (have_extra_kcache ? ((extra_topk + 63) / 64) : 0);
        int fixed_num_splits = 1;
        if (force_no_split_kv) {
            fixed_num_splits = 1;
        } else if (const char* env_sp = std::getenv("FLASH_MLA_MODEL1_SPLITS"); env_sp && *env_sp) {
            fixed_num_splits = std::max(1, std::min(std::atoi(env_sp), 32));
        } else if (run_sq6) {
            const int num_reqs = (s_q == 6) ? b : (b / 6);
            if (eff_mode == 7) {
                // Sq3_Fused: 256T, 32 KiB LDS -> 2 CTAs/CU = 128 concurrent CTA slots!
                // grid = (4 headgroups, 2 tok_groups, num_reqs * fixed_num_splits) -> 8 base CTAs/req
                const int base_ctas = num_reqs * 8;
                const int target_ctas = arch.num_sms * 2;  // 128
                if (total_max_blocks > 1) {
                    fixed_num_splits = std::max(1, std::min(target_ctas / std::max(1, base_ctas), total_max_blocks));
                    if (num_reqs == 1) fixed_num_splits = std::min(8, total_max_blocks);
                    fixed_num_splits = std::min(fixed_num_splits, 16);
                }
            } else {
                const int ctas_per_req = (eff_mode == 4) ? 12 : 8;
                const int base_ctas = num_reqs * ctas_per_req;
                const int target_ctas = arch.num_sms;
                fixed_num_splits = std::max(1, std::min(target_ctas / std::max(1, base_ctas), total_max_blocks));
                fixed_num_splits = std::min(fixed_num_splits, 16);
            }
        } else {
            const int head_ctas = (eff_mode == 2) ? 4 : 2;
            const int base_ctas = total_q * head_ctas;
            const int target_ctas = (eff_mode == 2) ? (arch.num_sms * 2) : arch.num_sms;
            if (base_ctas < target_ctas && total_max_blocks > 1) {
                fixed_num_splits = std::min(target_ctas / base_ctas, total_max_blocks);
                if (fixed_num_splits == 2 && base_ctas * 4 >= target_ctas * 3) {
                    fixed_num_splits = 1;
                }
            } else if (eff_mode == 2 && total_q > 32 && total_q <= 40 && total_max_blocks >= 2) {
                // For bs=6 (M=36 -> 144 CTAs at s=1): splits=2 gives 288 CTAs with 5 blocks/CTA (slightly faster!)
                fixed_num_splits = 2;
            }
            fixed_num_splits = std::max(1, std::min(fixed_num_splits, 32));
        }

        params.use_fixed_split = 1;
        params.fixed_num_splits = fixed_num_splits;
        params.fixed_partition_size = cutlass::ceil_div(std::max(1, total_max_blocks), fixed_num_splits) * 64;
        params.tile_scheduler_metadata_ptr = nullptr;
        params.num_splits_ptr = nullptr;
        params.num_sm_parts = 0;

        if (fixed_num_splits > 1) {
            const int total_num_splits = b * fixed_num_splits;
            lse_accum = torch::empty({total_num_splits, s_q, h_q}, opts.dtype(at::kFloat));
            o_accum = torch::empty({total_num_splits, s_q, h_q, d_v}, opts.dtype(at::kFloat));
            params.lse_accum = lse_accum.data_ptr<float>();
            params.o_accum = o_accum.data_ptr<float>();
            params.stride_lse_accum_split = int64_stride_to_int(lse_accum.stride(0));
            params.stride_lse_accum_s_q = int64_stride_to_int(lse_accum.stride(1));
            params.stride_o_accum_split = int64_stride_to_int(o_accum.stride(0));
            params.stride_o_accum_s_q = int64_stride_to_int(o_accum.stride(1));
            params.stride_o_accum_h_q = int64_stride_to_int(o_accum.stride(2));
        } else {
            params.lse_accum = nullptr;
            params.o_accum = nullptr;
            params.stride_lse_accum_split = 0;
            params.stride_lse_accum_s_q = 0;
            params.stride_o_accum_split = 0;
            params.stride_o_accum_s_q = 0;
            params.stride_o_accum_h_q = 0;
        }

        if (run_sq6) {
            if (sq6_zero_union) {
                gfx93::decode::sparse_fp8::Model1Sq6UnionArgs uargs{};
                uargs.num_reqs = b;
                uargs.flat_mode = 0;
                gfx93::decode::sparse_fp8::run_flash_model1_h64_sq6_kernel(params, uargs, eff_mode);
            } else {
                const int num_reqs = (s_q == 6) ? b : (b / 6);
                const int num_groups = num_reqs * 2;
                const int main_lim = have_extra_kcache ? 384 : 1024;
                const int main_cap = ((std::min(topk * 3, main_lim) + 63) / 64) * 64;
                const int extra_cap = have_extra_kcache ? (((std::min(extra_topk * 3, 1024) + 63) / 64) * 64) : 0;
                auto iopts = opts.dtype(at::kInt);
                auto u8opts = opts.dtype(at::kByte);
                at::Tensor u_main_ids = torch::empty({num_groups, main_cap}, iopts);
                at::Tensor u_main_masks = torch::empty({num_groups, main_cap}, u8opts);
                at::Tensor u_main_lens = torch::empty({num_groups}, iopts);
                at::Tensor u_extra_ids, u_extra_masks, u_extra_lens;
                if (have_extra_kcache) {
                    u_extra_ids = torch::empty({num_groups, extra_cap}, iopts);
                    u_extra_masks = torch::empty({num_groups, extra_cap}, u8opts);
                    u_extra_lens = torch::empty({num_groups}, iopts);
                }
                gfx93::decode::sparse_fp8::Model1Sq6UnionArgs uargs{
                    u_main_ids.data_ptr<int>(),
                    u_main_masks.data_ptr<uint8_t>(),
                    u_main_lens.data_ptr<int>(),
                    main_cap,
                    have_extra_kcache ? u_extra_ids.data_ptr<int>() : nullptr,
                    have_extra_kcache ? u_extra_masks.data_ptr<uint8_t>() : nullptr,
                    have_extra_kcache ? u_extra_lens.data_ptr<int>() : nullptr,
                    extra_cap,
                    num_reqs,
                    (s_q == 1) ? 1 : 0
                };
                gfx93::decode::sparse_fp8::run_flash_model1_h64_sq6_kernel(params, uargs, eff_mode);
            }
        } else {
            gfx93::decode::sparse_fp8::run_flash_model1_h64_opt_kernel(params, eff_mode);
        }

        if (fixed_num_splits > 1) {
            CombineParams combine_params = {
                b, s_q, h_q, d_v,
                params.lse, params.out,
                params.stride_lse_b, params.stride_lse_s_q,
                params.stride_o_b, params.stride_o_s_q, params.stride_o_h_q,
                params.lse_accum, params.o_accum,
                params.stride_lse_accum_split, params.stride_lse_accum_s_q,
                params.stride_o_accum_split, params.stride_o_accum_s_q, params.stride_o_accum_h_q,
                nullptr, nullptr, fixed_num_splits,
                ku::get_optional_tensor_ptr<float>(attn_sink),
                params.stream,
                true, fixed_num_splits, nullptr, 0
            };
            gfx9::decode::run_flash_mla_combine_kernel<bf16>(combine_params);
        }

        delete impl;
        return {out, lse.transpose(1, 2), tile_scheduler_metadata, num_splits};
    }

    // Fixed split-KV path for the common gfx938 FP8 sparse case. This keeps
    // the existing FP8 math but removes scheduler metadata construction.
    const bool disable_fixed_split =
        std::getenv("FLASH_MLA_FP8_DISABLE_FIXED_SPLIT") != nullptr;
    const bool use_fixed_split =
        !disable_fixed_split &&
        arch.is_gfx938() &&
        d_qk == 576 &&
        !have_extra_kcache &&
        !have_extra_topk_length &&
        topk % 64 == 0;
    if (use_fixed_split) {
        const int total_blocks = topk / 64;
        TORCH_CHECK(num_blocks > 0, "kv cache must contain at least one block");
        // Kernel and requested split from fixed_split_policy.h: FLASH_MLA_FP8_FIXED_SPLITS (forced,
        // kept as given), else FLASH_MLA_FP8_SPLIT_POLICY=legacy (the original formula), else the
        // measured policy (lookup / rules on the CU count of q's device). effective_split = requested
        // clamped to [1, total_blocks] is what gets launched. Partition i covers blocks
        // [i*bps, min(total, (i+1)*bps)), bps = ceil(total/effective),
        // so effective splits beyond ceil(total/bps) are empty partitions; the kernel writes the combine
        // identity (lse_accum=-inf, o_accum=0) for them.
        int forced_split = 0;
        if (const char* value = std::getenv("FLASH_MLA_FP8_FIXED_SPLITS")) {
            char* end = nullptr;
            errno = 0;
            const long parsed = std::strtol(value, &end, 10);
            TORCH_CHECK(end != value && *end == '\0' && errno == 0 && parsed >= 1 && parsed <= INT_MAX,
                        "FLASH_MLA_FP8_FIXED_SPLITS must be a positive integer, got \"", value, "\"");
            forced_split = static_cast<int>(parsed);
        }
        bool legacy_policy = false;
        if (const char* value = std::getenv("FLASH_MLA_FP8_SPLIT_POLICY")) {
            TORCH_CHECK(std::string(value) == "table" || std::string(value) == "legacy",
                        "FLASH_MLA_FP8_SPLIT_POLICY must be table or legacy, got \"", value, "\"");
            legacy_policy = std::string(value) == "legacy";
        }
        namespace fp8 = gfx93::decode::sparse_fp8;
        fp8::FixedChoice choice{};
        const char* choice_error = nullptr;
        if (!fp8::choose_fixed_split(params, arch.is_gfx938(), arch.num_sms, forced_split, legacy_policy, total_blocks,
                                     &choice, &choice_error)) {
            const char* kernel_env = std::getenv("FLASH_MLA_FP8_KERNEL");
            TORCH_CHECK(false, "FLASH_MLA_FP8_KERNEL=", kernel_env ? kernel_env : "auto",
                        " cannot run this input: ", choice_error);
        }
        const int requested_split = choice.requested_split;
        const int fixed_num_splits = std::max(1, std::min(requested_split, total_blocks));
        const int fixed_partition_blocks =
            cutlass::ceil_div(total_blocks, fixed_num_splits);
        {
            const int max_grid_z = at::cuda::getCurrentDeviceProperties()->maxGridSize[2];
            const int max_grid_y = at::cuda::getCurrentDeviceProperties()->maxGridSize[1];
            TORCH_CHECK(static_cast<int64_t>(b) * fixed_num_splits <= max_grid_z && s_q <= max_grid_y,
                        "fixed split-KV grid too large: b * split = ", static_cast<int64_t>(b) * fixed_num_splits,
                        " (max ", max_grid_z, "), s_q = ", s_q, " (max ", max_grid_y, ")");
        }
        if (fixed_num_splits > 1) {
            // The combine kernel supports at most 240 splits per request and indexes the workspace with int.
            TORCH_CHECK(fixed_num_splits <= 240, "fixed split-KV: effective split ", fixed_num_splits,
                        " exceeds the combine kernel limit of 240");
            const int64_t o_accum_numel = static_cast<int64_t>(b) * fixed_num_splits * s_q * h_q * d_v;
            TORCH_CHECK(o_accum_numel <= INT_MAX, "fixed split-KV: workspace of b * split * s_q * h_q * d_v = ",
                        o_accum_numel, " elements exceeds int32 indexing; use a smaller FLASH_MLA_FP8_FIXED_SPLITS");
        }
        if (const char* log = std::getenv("FLASH_MLA_FP8_SPLIT_LOG"); log && std::string(log) == "1") {
            const int nonempty_full = cutlass::ceil_div(total_blocks, fixed_partition_blocks);
            const bool specialised = choice.kernel != fp8::FixedKernel::Generic;
            fprintf(stderr, "[FlashMLA] [fp8_fixed_split] mode=%s requested_split=%d effective_split=%d "
                    "partition_blocks=%d total_blocks=%d nonempty_full_topk=%d kernel=%s kernel_mode=%s addr=%s "
                    "reason=%s b=%d s_q=%d h_q=%d topk=%d page_block_size=%d stride_kv_block=%lld have_topk_length=%d cus=%d\n",
                    choice.split_mode, requested_split, fixed_num_splits, fixed_partition_blocks, total_blocks,
                    nonempty_full, fp8::kernel_name(choice.kernel), choice.kernel_mode,
                    specialised ? fp8::addr_name(choice.addr) : "-", choice.reason ? choice.reason : "-",
                    b, s_q, h_q, topk, page_block_size, static_cast<long long>(kv.stride(0)), (int)have_topk_length,
                    arch.num_sms);
        }

        params.use_fixed_split = 1;
        params.fixed_num_splits = fixed_num_splits;
        params.fixed_partition_size = fixed_partition_blocks * 64;
        params.fixed_kernel = static_cast<int>(choice.kernel);
        params.fixed_kv_addr = static_cast<int>(choice.addr);
        params.tile_scheduler_metadata_ptr = nullptr;
        params.num_splits_ptr = nullptr;
        params.num_sm_parts = 0;

        if (fixed_num_splits > 1) {
            const int total_num_splits = b * fixed_num_splits;
            lse_accum = torch::empty({total_num_splits, s_q, h_q}, opts.dtype(at::kFloat));
            o_accum = torch::empty({total_num_splits, s_q, h_q, d_v}, opts.dtype(at::kFloat));
            KU_CHECK_CONTIGUOUS(lse_accum);
            KU_CHECK_CONTIGUOUS(o_accum);
            params.lse_accum = lse_accum.data_ptr<float>();
            params.o_accum = o_accum.data_ptr<float>();
            params.stride_lse_accum_split = int64_stride_to_int(lse_accum.stride(0));
            params.stride_lse_accum_s_q = int64_stride_to_int(lse_accum.stride(1));
            params.stride_o_accum_split = int64_stride_to_int(o_accum.stride(0));
            params.stride_o_accum_s_q = int64_stride_to_int(o_accum.stride(1));
            params.stride_o_accum_h_q = int64_stride_to_int(o_accum.stride(2));
        } else {
            params.lse_accum = nullptr;
            params.o_accum = nullptr;
            params.stride_lse_accum_split = 0;
            params.stride_lse_accum_s_q = 0;
            params.stride_o_accum_split = 0;
            params.stride_o_accum_s_q = 0;
            params.stride_o_accum_h_q = 0;
        }

        DISPATCH_MODEL_TYPE(params.model_type, MODEL_TYPE, [&]() {
            DISPATCH_NUM_HEADS(params.h_q, NUM_HEADS, [&]() {
                gfx93::decode::sparse_fp8::run_flash_fixed_splitkv_mla_fp8_sparse_kernel<
                    MODEL_TYPE, NUM_HEADS>(params);
            });
        });

        if (fixed_num_splits > 1) {
            CombineParams combine_params = {
                b, s_q, h_q, d_v,

                params.lse,
                params.out,
                params.stride_lse_b, params.stride_lse_s_q,
                params.stride_o_b, params.stride_o_s_q, params.stride_o_h_q,

                params.lse_accum,
                params.o_accum,
                params.stride_lse_accum_split, params.stride_lse_accum_s_q,
                params.stride_o_accum_split, params.stride_o_accum_s_q, params.stride_o_accum_h_q,

                nullptr,
                nullptr,
                fixed_num_splits,

                ku::get_optional_tensor_ptr<float>(attn_sink),
                params.stream,

                true,
                fixed_num_splits,
                nullptr,
                0
            };
            gfx9::decode::run_flash_mla_combine_kernel<bf16>(combine_params);
        }

        delete impl;
        tile_scheduler_metadata = std::nullopt;
        num_splits = std::nullopt;
        return {out, lse.transpose(1, 2), tile_scheduler_metadata, num_splits};
    }

    // Get MLA metadata if necessary
    if (!tile_scheduler_metadata.has_value()) {
        tile_scheduler_metadata = torch::empty({impl_meta.num_sm_parts, sizeof(DecodingSchedMeta)/4}, opts.dtype(torch::kInt32));
        num_splits = torch::empty({b+1}, opts.dtype(torch::kInt32));
        KU_CHECK_CONTIGUOUS(tile_scheduler_metadata);
        KU_CHECK_CONTIGUOUS(num_splits);

        GetDecodeSchedMetaParams get_sched_meta_params = {
            b, s_q,
            impl_meta.block_size_topk,
            impl_meta.fixed_overhead_num_blocks,
            topk,
            extra_topk,
            ku::get_optional_tensor_ptr<int>(topk_length),
            ku::get_optional_tensor_ptr<int>(extra_topk_length),
            nullptr,
            (DecodingSchedMeta*)tile_scheduler_metadata->data_ptr(),
            num_splits->data_ptr<int>(),
            impl_meta.num_sm_parts,
            at::cuda::getCurrentCUDAStream().stream()
        };
        if (use_no_split_kv) {
            gfx9::decode::run_get_decoding_sched_meta_no_split_kernel(get_sched_meta_params);
        } else {
            gfx9::decode::run_get_decoding_sched_meta_kernel(get_sched_meta_params);
        }
    }
    // Stick the metadata pointers to `params`
    KU_CHECK_DEVICE(tile_scheduler_metadata);
    KU_CHECK_DEVICE(num_splits);
    KU_CHECK_DTYPE(tile_scheduler_metadata, torch::kInt32);
    KU_CHECK_DTYPE(num_splits, torch::kInt32);
    KU_CHECK_CONTIGUOUS(tile_scheduler_metadata);
    KU_CHECK_CONTIGUOUS(num_splits);
    KU_CHECK_SHAPE(tile_scheduler_metadata, impl_meta.num_sm_parts, sizeof(DecodingSchedMeta)/sizeof(int));
    KU_CHECK_SHAPE(num_splits, b+1);
    params.tile_scheduler_metadata_ptr = (DecodingSchedMeta*)tile_scheduler_metadata->data_ptr();
    params.num_splits_ptr = num_splits->data_ptr<int>();
    params.num_sm_parts = impl_meta.num_sm_parts;

    if (!use_no_split_kv) {
        // Allocate intermediate buffers for split-KV
        const int total_num_splits = b + impl_meta.num_sm_parts;
        lse_accum = torch::empty({total_num_splits, s_q, h_q}, opts.dtype(at::kFloat));
        o_accum = torch::empty({total_num_splits, s_q, h_q, d_v}, opts.dtype(at::kFloat));
        KU_CHECK_CONTIGUOUS(lse_accum);
        KU_CHECK_CONTIGUOUS(o_accum);
        params.lse_accum = lse_accum.data_ptr<float>();
        params.o_accum = o_accum.data_ptr<float>();
        params.stride_lse_accum_split = int64_stride_to_int(lse_accum.stride(0));
        params.stride_lse_accum_s_q = int64_stride_to_int(lse_accum.stride(1));
        params.stride_o_accum_split = int64_stride_to_int(o_accum.stride(0));
        params.stride_o_accum_s_q = int64_stride_to_int(o_accum.stride(1));
        params.stride_o_accum_h_q = int64_stride_to_int(o_accum.stride(2));
    } else {
        params.lse_accum = nullptr;
        params.o_accum = nullptr;
        params.stride_lse_accum_split = 0;
        params.stride_lse_accum_s_q = 0;
        params.stride_o_accum_split = 0;
        params.stride_o_accum_s_q = 0;
        params.stride_o_accum_h_q = 0;
    }

    impl->run(params, features);
    
    if (!use_no_split_kv) {
        CombineParams combine_params = {
            b, s_q, h_q, d_v,

            params.lse,
            params.out,
            params.stride_lse_b, params.stride_lse_s_q,
            params.stride_o_b, params.stride_o_s_q, params.stride_o_h_q,

            params.lse_accum,
            params.o_accum,
            params.stride_lse_accum_split, params.stride_lse_accum_s_q,
            params.stride_o_accum_split, params.stride_o_accum_s_q, params.stride_o_accum_h_q,

            params.tile_scheduler_metadata_ptr,
            params.num_splits_ptr,
            params.num_sm_parts,

            ku::get_optional_tensor_ptr<float>(attn_sink),
            at::cuda::getCurrentCUDAStream().stream()
        };
        gfx9::decode::run_flash_mla_combine_kernel<bf16>(combine_params);
    }

    delete impl;

    return {out, lse.transpose(1, 2), tile_scheduler_metadata, num_splits};
}
