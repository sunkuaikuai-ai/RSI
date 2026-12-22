#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "params.h"
#include "gfx93/decode/sparse_fp8/splitkv_mla.h"
#include "gfx9/decode/get_decoding_sched_meta/get_decoding_sched_meta.h"
#include "gfx9/decode/combine/combine.h"

namespace gfx93::decode::sparse_fp8 {
#define STUB_INST(M, H) \
  template<> void run_flash_splitkv_mla_fp8_sparse_kernel<M, H>(const SparseAttnDecodeParams&) { TORCH_CHECK(false, "stub: unexpected non-MODEL1-H64 instantiation"); } \
  template<> void run_flash_fixed_splitkv_mla_fp8_sparse_kernel<M, H>(const SparseAttnDecodeParams&) { TORCH_CHECK(false, "stub: unexpected non-MODEL1-H64 fixed instantiation"); }
STUB_INST(ModelType::MODEL1, 16)
STUB_INST(ModelType::MODEL1, 32)
STUB_INST(ModelType::MODEL1, 128)
STUB_INST(ModelType::V32, 16)
STUB_INST(ModelType::V32, 32)
STUB_INST(ModelType::V32, 64)
STUB_INST(ModelType::V32, 128)
STUB_INST(ModelType::V32_ROPE_FP8, 16)
STUB_INST(ModelType::V32_ROPE_FP8, 32)
STUB_INST(ModelType::V32_ROPE_FP8, 64)
STUB_INST(ModelType::V32_ROPE_FP8, 128)
STUB_INST(ModelType::MODEL1_ROPE_FP8, 16)
STUB_INST(ModelType::MODEL1_ROPE_FP8, 32)
STUB_INST(ModelType::MODEL1_ROPE_FP8, 64)
STUB_INST(ModelType::MODEL1_ROPE_FP8, 128)
STUB_INST(ModelType::MODEL1_ROPE_E8M0, 16)
STUB_INST(ModelType::MODEL1_ROPE_E8M0, 32)
STUB_INST(ModelType::MODEL1_ROPE_E8M0, 64)
STUB_INST(ModelType::MODEL1_ROPE_E8M0, 128)
#undef STUB_INST
}
namespace gfx93::decode::sparse_bf16_dsa {
std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, std::optional<at::Tensor>>
run(const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const std::optional<at::Tensor>&, const std::optional<at::Tensor>&,
    std::optional<at::Tensor>&, std::optional<at::Tensor>&,
    const std::optional<at::Tensor>&, const std::optional<at::Tensor>&,
    const std::optional<at::Tensor>&, int, float) { TORCH_CHECK(false, "stub: bf16_dsa"); }
}
namespace msa128::stage3 {
struct DecodeArgs {
    const at::Tensor &q, &kv, &indices;
    const std::optional<at::Tensor> &topk_length, &attn_sink, &v, &q_scale, &k_scale, &v_scale, &p_scale;
    int d_v; float sm_scale;
};
std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, std::optional<at::Tensor>>
decode(const DecodeArgs&, std::optional<at::Tensor>&, std::optional<at::Tensor>&) { TORCH_CHECK(false, "stub: msa128"); }
}

#include "api/sparse_decode.h"

PYBIND11_MODULE(_tra112_v4_flashmla, m) {
    m.doc() = "TRA-112-v4 isolated FlashMLA MODEL1 H64 overlay";
    m.attr("TRA112_V4_FLASHMLA") = true;
    m.def(
        "sparse_decode_fwd",
        &sparse_attn_decode_interface,
        pybind11::arg("q"),
        pybind11::arg("kv"),
        pybind11::arg("indices"),
        pybind11::arg("topk_length") = pybind11::none(),
        pybind11::arg("attn_sink") = pybind11::none(),
        pybind11::arg("tile_scheduler_metadata") = pybind11::none(),
        pybind11::arg("num_splits") = pybind11::none(),
        pybind11::arg("extra_kv") = pybind11::none(),
        pybind11::arg("extra_indices") = pybind11::none(),
        pybind11::arg("extra_topk_length") = pybind11::none(),
        pybind11::arg("d_v") = 512,
        pybind11::arg("sm_scale") = 0.0f,
        pybind11::arg("v") = pybind11::none(),
        pybind11::arg("q_scale") = pybind11::none(),
        pybind11::arg("k_scale") = pybind11::none(),
        pybind11::arg("v_scale") = pybind11::none(),
        pybind11::arg("p_scale") = pybind11::none()
    );
}
