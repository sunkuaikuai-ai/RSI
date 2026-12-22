#include <torch/extension.h>

void deepseek_v4_inv_rope(at::Tensor&, const at::Tensor&, const at::Tensor&, bool);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("run", &deepseek_v4_inv_rope); }
