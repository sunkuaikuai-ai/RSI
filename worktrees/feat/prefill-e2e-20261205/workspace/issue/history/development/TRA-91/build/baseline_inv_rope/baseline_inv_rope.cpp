
#include <torch/extension.h>
void baseline_inv_rope(torch::Tensor& rope, const torch::Tensor& positions,
                       const torch::Tensor& cos_sin_cache, bool fuse_cosine);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("baseline_inv_rope", &baseline_inv_rope);
}
