#include <torch/types.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <torch/extension.h>
#include <hip/hip_bf16.h>
__global__ void k(const c10::BFloat16* r, const float* c, const c10::BFloat16* x, const c10::BFloat16* y, float p, uint32_t* out_u, uint16_t* out_b) {
    float xf;
    {
        #pragma clang fp contract(off)
        xf = float(__hip_bfloat16(__float2bfloat16(float(x[0]) + float(y[0]))));
    }
    float mx = fmaf(float(r[0]), c[0], 0.f);
    mx = fmaf(float(r[1]), c[1], mx);
    mx = fmaf(float(r[2]), c[2], mx);
    mx = fmaf(float(r[3]), c[3], mx);
    float v_no, v_yes;
    {
        #pragma clang fp contract(off)
        v_no = mx + p * xf;
    }
    v_yes = fmaf(p, xf, mx);
    out_u[0] = __float_as_uint(v_no);
    out_u[1] = __float_as_uint(v_yes);
    out_b[0] = __bfloat16_as_ushort(__float2bfloat16(v_no));
    out_b[1] = __bfloat16_as_ushort(__float2bfloat16(v_yes));
}
std::pair<torch::Tensor, torch::Tensor> run(torch::Tensor r, torch::Tensor c, torch::Tensor x, torch::Tensor y, double p) {
    auto ou = torch::empty({2}, c.options().dtype(torch::kUInt32));
    auto ob = torch::empty({2}, c.options().dtype(torch::kUInt16));
    k<<<1, 1>>>(r.data_ptr<c10::BFloat16>(), c.data_ptr<float>(), x.data_ptr<c10::BFloat16>(), y.data_ptr<c10::BFloat16>(), float(p), ou.data_ptr<uint32_t>(), ob.data_ptr<uint16_t>());
    return {ou, ob};
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("run", &run); }
