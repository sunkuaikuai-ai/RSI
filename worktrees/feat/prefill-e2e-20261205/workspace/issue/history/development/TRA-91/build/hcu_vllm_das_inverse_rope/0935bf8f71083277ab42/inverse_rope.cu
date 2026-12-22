/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM project
 * SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
 * Modified by Hygon Information Technology Co., Ltd., 2026.
 *
 * DeepSeek-V4 inverse RoPE kernel for the WO_A BF16 path.
 *
 * The execution model is adapted from SGLang's DeepSeek-V4 rope.cuh:
 * one warp handles one token/head row and each lane handles one BF16 complex
 * pair in the 64-dim RoPE tail. This implementation is self-contained and
 * consumes vLLM's native cos_sin_cache layout [cos..., sin...].
 */

#include <cstdint>
#include <cmath>
#include <cassert>
#include <limits>

#include <ATen/cuda/CUDAContext.h>
#include <ATen/MemoryOverlap.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/all.h>
#include <torch/cuda.h>

namespace {

constexpr int kRopeDim = 64;
constexpr int kHalfRope = 32;
constexpr int kBlockSize = 128;
constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = kBlockSize / kWarpSize;

__device__ __forceinline__ float bf16_to_float(uint16_t x) {
  union {
    uint32_t u;
    float f;
  } v;
  v.u = static_cast<uint32_t>(x) << 16;
  return v.f;
}

__device__ __forceinline__ uint16_t float_to_bf16_rne(float x) {
  union {
    float f;
    uint32_t u;
  } v;
  v.f = x;
  uint32_t const lsb = (v.u >> 16) & 1;
  uint32_t const rounding_bias = 0x7fff + lsb;
  return static_cast<uint16_t>((v.u + rounding_bias) >> 16);
}

template <typename PosT, bool FuseCosine>
__global__ __launch_bounds__(kBlockSize, 16) void deepseek_v4_inv_rope_kernel(
    void* __restrict__ rope, const PosT* __restrict__ positions,
    const float* __restrict__ cos_sin_cache, int64_t rope_stride_token,
    int64_t rope_stride_head, int64_t cache_stride_pos, int32_t num_tokens,
    int32_t num_heads, int64_t max_position) {
  int const warp_id = threadIdx.x / kWarpSize;
  int const lane_id = threadIdx.x % kWarpSize;
  int const global_warp_id = blockIdx.x * kWarpsPerBlock + warp_id;
  int const token = global_warp_id / num_heads;
  int const head = global_warp_id - token * num_heads;
  if (token >= num_tokens) {
    return;
  }

  int64_t const pos = static_cast<int64_t>(positions[token]);
  assert(pos >= 0 && pos < max_position);
  char* base_bytes = static_cast<char*>(rope) +
                     token * rope_stride_token *
                         static_cast<int64_t>(sizeof(uint16_t)) +
                     head * rope_stride_head *
                         static_cast<int64_t>(sizeof(uint16_t));
  uint16_t* base = reinterpret_cast<uint16_t*>(base_bytes);
  float const* cache = cos_sin_cache + pos * cache_stride_pos;

  uint16_t const even_b = base[lane_id * 2];
  uint16_t const odd_b = base[lane_id * 2 + 1];
  float const even = bf16_to_float(even_b);
  float const odd = bf16_to_float(odd_b);
  float const c = cache[lane_id];
  float const s = cache[kHalfRope + lane_id];

  // Inverse GPT-J RoPE: (a + bi) * (c - di).
  // Match Core's Triton lowering: round the sine product first, then fuse
  // the cosine product with that addend. Separate FP32 sums differ at BF16
  // rounding boundaries, especially for nearly cancelling lane pairs.
  // PCP forward Q rotation shares the layout but preserves its separate
  // FP32 products and sum. Keep that contract independent of inverse RoPE.
  float const out_even = FuseCosine ? fmaf(even, c, odd * s)
                                   : even * c + odd * s;
  float const out_odd = FuseCosine ? fmaf(odd, c, -(even * s))
                                  : odd * c - even * s;
  base[lane_id * 2] = float_to_bf16_rne(out_even);
  base[lane_id * 2 + 1] = float_to_bf16_rne(out_odd);
}

// Token-tiled vectorized inverse RoPE: one 256-thread block (8 sub-warps of 32
// lanes) owns one token across all heads. Each sub-warp loads cos/sin once into
// registers and reuses them across num_heads/8 heads, using 32-bit packed BF16
// pair loads/stores.
constexpr int kTiledBlockSize = 256;
constexpr int kTiledSubWarps = kTiledBlockSize / kWarpSize;

template <typename PosT, bool FuseCosine>
__global__ __launch_bounds__(kTiledBlockSize) void deepseek_v4_inv_rope_token_tiled_kernel(
    void* __restrict__ rope, const PosT* __restrict__ positions,
    const float* __restrict__ cos_sin_cache, int64_t rope_stride_token,
    int64_t rope_stride_head, int64_t cache_stride_pos, int32_t num_tokens,
    int32_t num_heads, int64_t max_position) {
  int const token = blockIdx.x;
  if (token >= num_tokens) {
    return;
  }
  int const sub_warp = threadIdx.x >> 5;
  int const lane_id = threadIdx.x & 31;

  int64_t const pos = static_cast<int64_t>(positions[token]);
  assert(pos >= 0 && pos < max_position);
  float const* cache = cos_sin_cache + pos * cache_stride_pos;
  float const c = cache[lane_id];
  float const s = cache[kHalfRope + lane_id];

  char* token_bytes = static_cast<char*>(rope) +
                      static_cast<int64_t>(token) * rope_stride_token *
                          static_cast<int64_t>(sizeof(uint16_t));
  int64_t const head_bytes = rope_stride_head * static_cast<int64_t>(sizeof(uint16_t));

  for (int head = sub_warp; head < num_heads; head += kTiledSubWarps) {
    uint32_t* pair_ptr = reinterpret_cast<uint32_t*>(token_bytes + head * head_bytes) + lane_id;
    uint32_t const packed = *pair_ptr;
    float const even = bf16_to_float(static_cast<uint16_t>(packed & 0xffffu));
    float const odd = bf16_to_float(static_cast<uint16_t>(packed >> 16));

    float const out_even = FuseCosine ? fmaf(even, c, odd * s)
                                      : even * c + odd * s;
    float const out_odd = FuseCosine ? fmaf(odd, c, -(even * s))
                                     : odd * c - even * s;
    uint32_t const out_packed =
        static_cast<uint32_t>(float_to_bf16_rne(out_even)) |
        (static_cast<uint32_t>(float_to_bf16_rne(out_odd)) << 16);
    *pair_ptr = out_packed;
  }
}

template <typename PosT, bool FuseCosine>
void launch_deepseek_v4_inv_rope(torch::Tensor& rope,
                                 torch::Tensor const& positions,
                                 torch::Tensor const& cos_sin_cache) {
  int32_t const num_tokens = static_cast<int32_t>(rope.size(0));
  int32_t const num_heads = static_cast<int32_t>(rope.size(1));
  if (num_tokens == 0 || num_heads == 0) {
    return;
  }
  auto stream = at::cuda::getCurrentCUDAStream();
  int64_t const stride_tok = rope.stride(0);
  int64_t const stride_head = rope.stride(1);
  bool const aligned_32 =
      (reinterpret_cast<uintptr_t>(rope.data_ptr()) % 4 == 0) &&
      ((stride_tok % 2) == 0) && ((stride_head % 2) == 0);
  if (num_heads >= kTiledSubWarps && aligned_32) {
    deepseek_v4_inv_rope_token_tiled_kernel<PosT, FuseCosine>
        <<<num_tokens, kTiledBlockSize, 0, stream>>>(
            rope.data_ptr(), positions.data_ptr<PosT>(),
            cos_sin_cache.data_ptr<float>(), stride_tok, stride_head,
            cos_sin_cache.stride(0), num_tokens, num_heads, cos_sin_cache.size(0));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  int const total_warps = num_tokens * num_heads;
  int const num_blocks =
      (total_warps + kWarpsPerBlock - 1) / kWarpsPerBlock;

  deepseek_v4_inv_rope_kernel<PosT, FuseCosine><<<num_blocks, kBlockSize, 0, stream>>>(
      rope.data_ptr(), positions.data_ptr<PosT>(),
      cos_sin_cache.data_ptr<float>(), stride_tok, stride_head,
      cos_sin_cache.stride(0), num_tokens, num_heads, cos_sin_cache.size(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Fused copy [0:64] + forward GPT-J RoPE [64:128] for FP4 indexer BF16 query.
template <typename PosT, typename CacheT>
__global__ __launch_bounds__(kTiledBlockSize) void deepseek_v4_fwd_rope_bf16_kernel(
    const void* __restrict__ src, void* __restrict__ dst,
    const PosT* __restrict__ positions, const CacheT* __restrict__ cos_sin_cache,
    int64_t src_stride_tok, int64_t src_stride_head,
    int64_t dst_stride_tok, int64_t dst_stride_head,
    int64_t cache_stride_pos, int32_t num_tokens, int32_t num_heads,
    int64_t max_position) {
  int const token = blockIdx.x;
  if (token >= num_tokens) {
    return;
  }
  int const sub_warp = threadIdx.x >> 5;
  int const lane_id = threadIdx.x & 31;

  int64_t const pos = static_cast<int64_t>(positions[token]);
  assert(pos >= 0 && pos < max_position);
  CacheT const* cache = cos_sin_cache + pos * cache_stride_pos;
  float const c = static_cast<float>(cache[lane_id]);
  float const s = static_cast<float>(cache[kHalfRope + lane_id]);

  char const* src_tok = static_cast<char const*>(src) +
                        static_cast<int64_t>(token) * src_stride_tok * 2;
  char* dst_tok = static_cast<char*>(dst) +
                  static_cast<int64_t>(token) * dst_stride_tok * 2;
  int64_t const src_hb = src_stride_head * 2;
  int64_t const dst_hb = dst_stride_head * 2;

  for (int head = sub_warp; head < num_heads; head += kTiledSubWarps) {
    uint32_t const* s_base = reinterpret_cast<uint32_t const*>(src_tok + head * src_hb);
    uint32_t* d_base = reinterpret_cast<uint32_t*>(dst_tok + head * dst_hb);
    // Copy nope half [0:64] verbatim (32 packed uint32_t pairs).
    d_base[lane_id] = s_base[lane_id];
    // Forward GPT-J RoPE on [64:128]: (even*c - odd*s, odd*c + even*s).
    uint32_t const packed = s_base[kHalfRope + lane_id];
    float const even = bf16_to_float(static_cast<uint16_t>(packed & 0xffffu));
    float const odd = bf16_to_float(static_cast<uint16_t>(packed >> 16));
    float const out_even = even * c - odd * s;
    float const out_odd = odd * c + even * s;
    d_base[kHalfRope + lane_id] =
        static_cast<uint32_t>(float_to_bf16_rne(out_even)) |
        (static_cast<uint32_t>(float_to_bf16_rne(out_odd)) << 16);
  }
}

__global__ __launch_bounds__(256) void row_gather_u128_kernel(
    const uint4* __restrict__ src, const int64_t* __restrict__ indices,
    uint4* __restrict__ dst, int64_t src_stride_u128, int64_t dst_stride_u128,
    int64_t cols_u128, int64_t num_rows) {
  int64_t const row = blockIdx.x;
  if (row >= num_rows) {
    return;
  }
  int64_t const src_row = indices[row];
  const uint4* s = src + src_row * src_stride_u128;
  uint4* d = dst + row * dst_stride_u128;
  for (int64_t col = threadIdx.x; col < cols_u128; col += blockDim.x) {
    d[col] = s[col];
  }
}

__global__ __launch_bounds__(256) void row_scatter_u128_kernel(
    uint4* __restrict__ dst, const int64_t* __restrict__ indices,
    const uint4* __restrict__ src, int64_t dst_stride_u128,
    int64_t src_stride_u128, int64_t cols_u128, int64_t num_rows) {
  int64_t const row = blockIdx.x;
  if (row >= num_rows) {
    return;
  }
  int64_t const dst_row = indices[row];
  uint4* d = dst + dst_row * dst_stride_u128;
  const uint4* s = src + row * src_stride_u128;
  for (int64_t col = threadIdx.x; col < cols_u128; col += blockDim.x) {
    d[col] = s[col];
  }
}

}  // namespace

template <bool FuseCosine>
void checked_deepseek_v4_inv_rope(torch::Tensor& rope, torch::Tensor const& positions,
                                 torch::Tensor const& cos_sin_cache) {
  TORCH_CHECK(rope.is_cuda(), "rope must be CUDA/ROCm");
  TORCH_CHECK(positions.is_cuda(), "positions must be CUDA/ROCm");
  TORCH_CHECK(cos_sin_cache.is_cuda(), "cos_sin_cache must be CUDA/ROCm");
  TORCH_CHECK(rope.dtype() == torch::kBFloat16, "rope must be bf16");
  TORCH_CHECK(cos_sin_cache.dtype() == torch::kFloat32,
              "cos_sin_cache must be float32");
  TORCH_CHECK(rope.dim() == 3 && rope.size(2) == kRopeDim,
              "rope must be [num_tokens, num_heads, 64]");
  TORCH_CHECK(cos_sin_cache.dim() == 2 && cos_sin_cache.size(1) == kRopeDim,
              "cos_sin_cache must be [max_pos, 64]");
  TORCH_CHECK(positions.device() == rope.device() &&
                  cos_sin_cache.device() == rope.device(),
              "all inputs must be on the same device");
  TORCH_CHECK(positions.dim() == 1 && positions.size(0) == rope.size(0) &&
                  positions.is_contiguous(), "positions must be contiguous [num_tokens]");
  TORCH_CHECK(rope.stride(2) == 1 && rope.stride(1) >= kRopeDim &&
                  rope.stride(0) >= rope.size(1) * rope.stride(1) &&
                  cos_sin_cache.stride(1) == 1 && cos_sin_cache.stride(0) >= kRopeDim,
              "inverse RoPE requires nonoverlapping rows and a contiguous last dimension");
  TORCH_CHECK(rope.size(0) * rope.size(1) <=
                  std::numeric_limits<int32_t>::max() - kWarpsPerBlock,
              "inverse RoPE launch exceeds int32 indexing");
  at::assert_no_overlap(rope, positions);
  at::assert_no_overlap(rope, cos_sin_cache);

  at::cuda::OptionalCUDAGuard device_guard(device_of(rope));
  if (positions.dtype() == torch::kInt64) {
    launch_deepseek_v4_inv_rope<int64_t, FuseCosine>(rope, positions, cos_sin_cache);
  } else if (positions.dtype() == torch::kInt32) {
    launch_deepseek_v4_inv_rope<int32_t, FuseCosine>(rope, positions, cos_sin_cache);
  } else {
    TORCH_CHECK(false, "positions must be int32 or int64");
  }
}

void deepseek_v4_inv_rope(torch::Tensor& rope, torch::Tensor const& positions,
                          torch::Tensor const& cos_sin_cache, bool fuse_cosine) {
  if (fuse_cosine) {
    checked_deepseek_v4_inv_rope<true>(rope, positions, cos_sin_cache);
  } else {
    checked_deepseek_v4_inv_rope<false>(rope, positions, cos_sin_cache);
  }
}

void deepseek_v4_fwd_rope_bf16(const torch::Tensor& src, torch::Tensor& dst,
                               const torch::Tensor& positions,
                               const torch::Tensor& cos_sin_cache) {
  TORCH_CHECK(src.is_cuda() && dst.is_cuda() && positions.is_cuda() && cos_sin_cache.is_cuda(),
              "all inputs must be on CUDA/ROCm");
  TORCH_CHECK(src.dtype() == torch::kBFloat16 && dst.dtype() == torch::kBFloat16,
              "src and dst must be bf16");
  TORCH_CHECK(src.dim() == 3 && dst.dim() == 3 && src.sizes() == dst.sizes() &&
                  src.size(2) == 128,
              "src and dst must have matching [T, H, 128] shape");
  TORCH_CHECK(positions.dim() == 1 && positions.size(0) == src.size(0) &&
                  positions.is_contiguous(),
              "positions must be contiguous [T]");
  TORCH_CHECK(cos_sin_cache.dim() == 2 && cos_sin_cache.size(1) == kRopeDim &&
                  cos_sin_cache.stride(1) == 1,
              "cos_sin_cache must be [max_pos, 64] with unit last stride");
  TORCH_CHECK(src.stride(2) == 1 && dst.stride(2) == 1 &&
                  (src.stride(1) % 2 == 0) && (dst.stride(1) % 2 == 0) &&
                  (src.stride(0) % 2 == 0) && (dst.stride(0) % 2 == 0) &&
                  (reinterpret_cast<uintptr_t>(src.data_ptr()) % 4 == 0) &&
                  (reinterpret_cast<uintptr_t>(dst.data_ptr()) % 4 == 0),
              "src and dst must be 4-byte aligned with even row/head strides");

  int32_t const num_tokens = static_cast<int32_t>(src.size(0));
  int32_t const num_heads = static_cast<int32_t>(src.size(1));
  if (num_tokens == 0 || num_heads == 0) {
    return;
  }
  at::cuda::OptionalCUDAGuard device_guard(device_of(src));
  auto stream = at::cuda::getCurrentCUDAStream();

  auto dispatch_cache = [&](auto pos_tag) {
    using PosT = decltype(pos_tag);
    if (cos_sin_cache.dtype() == torch::kFloat32) {
      deepseek_v4_fwd_rope_bf16_kernel<PosT, float>
          <<<num_tokens, kTiledBlockSize, 0, stream>>>(
              src.data_ptr(), dst.data_ptr(), positions.data_ptr<PosT>(),
              cos_sin_cache.data_ptr<float>(), src.stride(0), src.stride(1),
              dst.stride(0), dst.stride(1), cos_sin_cache.stride(0),
              num_tokens, num_heads, cos_sin_cache.size(0));
    } else if (cos_sin_cache.dtype() == torch::kBFloat16) {
      deepseek_v4_fwd_rope_bf16_kernel<PosT, c10::BFloat16>
          <<<num_tokens, kTiledBlockSize, 0, stream>>>(
              src.data_ptr(), dst.data_ptr(), positions.data_ptr<PosT>(),
              cos_sin_cache.data_ptr<c10::BFloat16>(), src.stride(0), src.stride(1),
              dst.stride(0), dst.stride(1), cos_sin_cache.stride(0),
              num_tokens, num_heads, cos_sin_cache.size(0));
    } else {
      TORCH_CHECK(false, "cos_sin_cache must be float32 or bfloat16");
    }
  };

  if (positions.dtype() == torch::kInt64) {
    dispatch_cache(int64_t{});
  } else if (positions.dtype() == torch::kInt32) {
    dispatch_cache(int32_t{});
  } else {
    TORCH_CHECK(false, "positions must be int32 or int64");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void row_gather_u128(const torch::Tensor& src, const torch::Tensor& indices,
                     torch::Tensor& dst) {
  TORCH_CHECK(src.is_cuda() && indices.is_cuda() && dst.is_cuda(),
              "all inputs must be on CUDA/ROCm");
  TORCH_CHECK(src.dtype() == torch::kUInt8 && dst.dtype() == torch::kUInt8 &&
                  indices.dtype() == torch::kInt64,
              "row_gather_u128 expects uint8 buffers and int64 indices");
  TORCH_CHECK(src.dim() == 2 && dst.dim() == 2 && indices.dim() == 1 &&
                  indices.is_contiguous() && dst.size(0) == indices.size(0) &&
                  dst.size(1) == src.size(1),
              "row_gather_u128 shape mismatch");
  TORCH_CHECK(src.stride(1) == 1 && dst.stride(1) == 1 &&
                  (src.size(1) % 16 == 0) && (src.stride(0) % 16 == 0) &&
                  (dst.stride(0) % 16 == 0) &&
                  (reinterpret_cast<uintptr_t>(src.data_ptr()) % 16 == 0) &&
                  (reinterpret_cast<uintptr_t>(dst.data_ptr()) % 16 == 0),
              "row_gather_u128 requires 16-byte aligned pointers and strides");
  int64_t const num_rows = indices.size(0);
  int64_t const cols_u128 = src.size(1) / 16;
  if (num_rows == 0 || cols_u128 == 0) {
    return;
  }
  at::cuda::OptionalCUDAGuard device_guard(device_of(src));
  auto stream = at::cuda::getCurrentCUDAStream();
  row_gather_u128_kernel<<<static_cast<uint32_t>(num_rows), 256, 0, stream>>>(
      reinterpret_cast<const uint4*>(src.data_ptr()),
      indices.data_ptr<int64_t>(),
      reinterpret_cast<uint4*>(dst.data_ptr()),
      src.stride(0) / 16, dst.stride(0) / 16, cols_u128, num_rows);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void row_scatter_u128(torch::Tensor& dst, const torch::Tensor& indices,
                      const torch::Tensor& src) {
  TORCH_CHECK(src.is_cuda() && indices.is_cuda() && dst.is_cuda(),
              "all inputs must be on CUDA/ROCm");
  TORCH_CHECK(src.dtype() == torch::kUInt8 && dst.dtype() == torch::kUInt8 &&
                  indices.dtype() == torch::kInt64,
              "row_scatter_u128 expects uint8 buffers and int64 indices");
  TORCH_CHECK(src.dim() == 2 && dst.dim() == 2 && indices.dim() == 1 &&
                  indices.is_contiguous() && src.size(0) == indices.size(0) &&
                  src.size(1) == dst.size(1),
              "row_scatter_u128 shape mismatch");
  TORCH_CHECK(src.stride(1) == 1 && dst.stride(1) == 1 &&
                  (dst.size(1) % 16 == 0) && (dst.stride(0) % 16 == 0) &&
                  (src.stride(0) % 16 == 0) &&
                  (reinterpret_cast<uintptr_t>(src.data_ptr()) % 16 == 0) &&
                  (reinterpret_cast<uintptr_t>(dst.data_ptr()) % 16 == 0),
              "row_scatter_u128 requires 16-byte aligned pointers and strides");
  int64_t const num_rows = indices.size(0);
  int64_t const cols_u128 = dst.size(1) / 16;
  if (num_rows == 0 || cols_u128 == 0) {
    return;
  }
  at::cuda::OptionalCUDAGuard device_guard(device_of(dst));
  auto stream = at::cuda::getCurrentCUDAStream();
  row_scatter_u128_kernel<<<static_cast<uint32_t>(num_rows), 256, 0, stream>>>(
      reinterpret_cast<uint4*>(dst.data_ptr()),
      indices.data_ptr<int64_t>(),
      reinterpret_cast<const uint4*>(src.data_ptr()),
      dst.stride(0) / 16, src.stride(0) / 16, cols_u128, num_rows);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
