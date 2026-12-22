#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "mqa_logits/paged/paged_mqa_logits_fp4.h"

namespace at::native {
void topk_transform_512(
    const at::Tensor& scores,
    const at::Tensor& seq_lens,
    const at::Tensor& page_tables,
    at::Tensor& out_page_indices,
    int64_t page_size,
    std::optional<at::Tensor> out_raw_indices_opt);
void topk_transform_ragged_v2_interface(
    const at::Tensor& score,
    const at::Tensor& lengths,
    at::Tensor& output,
    const at::Tensor& offsets,
    std::optional<at::Tensor> row_starts_opt);
void topk_512_native_fused_interface(
    const at::Tensor& score,
    const at::Tensor& starts,
    const at::Tensor& ends,
    std::optional<at::Tensor> valid_lengths_opt,
    at::Tensor& output);
void topk_512_native_candidates_interface(
    const at::Tensor& score,
    std::optional<at::Tensor> valid_lengths_opt,
    at::Tensor& output);
}

PYBIND11_MODULE(_tra112_v4_lightop, m) {
    m.doc() = "TRA-112-v4 isolated LightOp FP4 Indexer + Top-512 overlay";
    m.attr("TRA112_V4_LIGHTOP") = true;
    m.def("paged_mqa_logits_fp4", &lightop::deep_gemm::paged_mqa_logits_fp4,
          pybind11::arg("q"), pybind11::arg("q_sf"), pybind11::arg("kv_cache"),
          pybind11::arg("weights"), pybind11::arg("context_lens"), pybind11::arg("block_table"),
          pybind11::arg("schedule_meta") = std::nullopt,
          pybind11::arg("max_context_len") = 0,
          pybind11::arg("table_block_size") = 64,
          pybind11::arg("out") = std::nullopt,
          pybind11::arg("rows_per_request") = 1);
    m.def("get_paged_mqa_logits_fp4_metadata", &lightop::deep_gemm::get_paged_mqa_logits_fp4_metadata,
          pybind11::arg("context_lens"), pybind11::arg("block_kv"),
          pybind11::arg("num_sms"), pybind11::arg("rows_per_request") = 1);
    m.def("topk_transform_512", &at::native::topk_transform_512,
          pybind11::arg("scores"), pybind11::arg("seq_lens"),
          pybind11::arg("page_tables"), pybind11::arg("out_page_indices"),
          pybind11::arg("page_size"), pybind11::arg("out_raw_indices") = std::nullopt);
    m.def("topk_transform_ragged_v2_interface", &at::native::topk_transform_ragged_v2_interface,
          pybind11::arg("score"), pybind11::arg("lengths"),
          pybind11::arg("output"), pybind11::arg("offsets"),
          pybind11::arg("row_starts") = std::nullopt);
    m.def("topk_512_native_fused_interface", &at::native::topk_512_native_fused_interface,
          pybind11::arg("score"), pybind11::arg("starts"), pybind11::arg("ends"),
          pybind11::arg("valid_lengths") = std::nullopt, pybind11::arg("output"));
    m.def("topk_512_native_candidates_interface", &at::native::topk_512_native_candidates_interface,
          pybind11::arg("score"), pybind11::arg("valid_lengths") = std::nullopt,
          pybind11::arg("output"));
}
