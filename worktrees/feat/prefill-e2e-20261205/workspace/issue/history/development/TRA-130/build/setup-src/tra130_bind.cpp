#include "mqa_logits/fp8_fp4/fp8_fp4_mqa_logits.h"
namespace at::native {
torch::Tensor dsv4_dequantize_sparse_topk_out(const torch::Tensor&,const torch::Tensor&,
 const torch::Tensor&,const torch::Tensor&,torch::Tensor&, int64_t,int64_t,bool);
torch::Tensor dsv4_dequantize_sparse_topk_unpadded_out(const torch::Tensor&,const torch::Tensor&,
 const torch::Tensor&,const torch::Tensor&,torch::Tensor&, int64_t,int64_t,bool);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
 m.def("mqa", &lightop::fp4_mqa::fp8_fp4_mqa_logits);
 m.def("sparse", &at::native::dsv4_dequantize_sparse_topk_out);
 m.def("unpadded", &at::native::dsv4_dequantize_sparse_topk_unpadded_out);
}
