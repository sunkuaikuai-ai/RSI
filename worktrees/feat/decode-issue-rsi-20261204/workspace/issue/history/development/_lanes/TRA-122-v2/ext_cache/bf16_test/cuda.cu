#include <torch/types.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <torch/extension.h>
#include <hip/hip_bf16.h>
__global__ void k(float* v, uint16_t* o1, uint16_t* o2) {
    int i = threadIdx.x;
    float x = v[i];
    o1[i] = __bfloat16_as_ushort(__float2bfloat16(x));
    uint32_t u = __float_as_uint(x);
    o2[i] = uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
std::pair<torch::Tensor, torch::Tensor> test(torch::Tensor v) {
    auto o1 = torch::empty({v.numel()}, v.options().dtype(torch::kUInt16));
    auto o2 = torch::empty_like(o1);
    k<<<1, v.numel()>>>(v.data_ptr<float>(), o1.data_ptr<uint16_t>(), o2.data_ptr<uint16_t>());
    return {o1, o2};
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("test", &test); }
