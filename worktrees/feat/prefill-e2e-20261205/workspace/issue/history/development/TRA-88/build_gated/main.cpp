#include <torch/extension.h>

namespace at::native {
void fuse_silu_mul_clamp_quant(
    torch::Tensor&, torch::Tensor&, torch::Tensor&, double, bool,
    const c10::optional<torch::Tensor>&, const c10::optional<torch::Tensor>&,
    int, bool);
}
using at::native::fuse_silu_mul_clamp_quant;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
m.def("fuse_silu_mul_clamp_quant", torch::wrap_pybind_function(fuse_silu_mul_clamp_quant), "fuse_silu_mul_clamp_quant");
}