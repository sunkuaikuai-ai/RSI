// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#include <torch/extension.h>

void deepseek_v4_inv_rope(torch::Tensor& rope, const torch::Tensor& positions,
                          const torch::Tensor& cos_sin_cache, bool fuse_cosine);
void deepseek_v4_fwd_rope_bf16(const torch::Tensor& src, torch::Tensor& dst,
                               const torch::Tensor& positions,
                               const torch::Tensor& cos_sin_cache);
void row_gather_u128(const torch::Tensor& src, const torch::Tensor& indices,
                     torch::Tensor& dst);
void row_scatter_u128(torch::Tensor& dst, const torch::Tensor& indices,
                      const torch::Tensor& src);

TORCH_LIBRARY_FRAGMENT(hcu_vllm_das, m) {
  m.def("deepseek_v4_inv_rope(Tensor(a!) rope, Tensor position_ids, Tensor cos_sin_cache, bool fuse_cosine=True) -> ()");
  m.def("deepseek_v4_fwd_rope_bf16(Tensor src, Tensor(a!) dst, Tensor position_ids, Tensor cos_sin_cache) -> ()");
  m.def("row_gather_u128(Tensor src, Tensor indices, Tensor(a!) dst) -> ()");
  m.def("row_scatter_u128(Tensor(a!) dst, Tensor indices, Tensor src) -> ()");
}

TORCH_LIBRARY_IMPL(hcu_vllm_das, CUDA, m) {
  m.impl("deepseek_v4_inv_rope", &deepseek_v4_inv_rope);
  m.impl("deepseek_v4_fwd_rope_bf16", &deepseek_v4_fwd_rope_bf16);
  m.impl("row_gather_u128", &row_gather_u128);
  m.impl("row_scatter_u128", &row_scatter_u128);
}
