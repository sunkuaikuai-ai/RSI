#include <torch/types.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <torch/extension.h>
#include <hip/hip_runtime.h>
template<int T, int R> __global__ void __launch_bounds__(T, 1) k_occ(int* out) {
    volatile int x = threadIdx.x;
    if (threadIdx.x == -1) out[0] = x;
}
std::vector<int> probe() {
    hipDeviceProp_t prop; hipGetDeviceProperties(&prop, 0);
    return {prop.regsPerBlock, prop.regsPerMultiprocessor, prop.maxThreadsPerMultiProcessor, prop.sharedMemPerMultiprocessor, prop.warpSize, prop.multiProcessorCount};
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("probe", &probe); }
