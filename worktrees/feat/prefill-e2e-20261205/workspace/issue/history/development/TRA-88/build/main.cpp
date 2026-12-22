#include <torch/extension.h>

void launch_wave_2304(
    torch::Tensor input, torch::Tensor output, torch::Tensor scales,
    double limit, c10::optional<torch::Tensor> mask_m);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
m.def("launch_wave_2304", torch::wrap_pybind_function(launch_wave_2304), "launch_wave_2304");
}