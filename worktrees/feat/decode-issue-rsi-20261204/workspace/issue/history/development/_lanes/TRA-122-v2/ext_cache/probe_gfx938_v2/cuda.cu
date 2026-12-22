#include <torch/types.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <torch/extension.h>
#include <hip/hip_runtime.h>
__global__ void __launch_bounds__(256, 4) k256(int* o) { volatile int x=threadIdx.x; if(x<0) o[0]=x; }
__global__ void __launch_bounds__(512, 2) k512(int* o) { volatile int x=threadIdx.x; if(x<0) o[0]=x; }
std::vector<int> probe() {
    hipDeviceProp_t p; (void)hipGetDeviceProperties(&p, 0);
    int b256=0, b512=0;
    (void)hipOccupancyMaxActiveBlocksPerMultiprocessor(&b256, k256, 256, 10768);
    (void)hipOccupancyMaxActiveBlocksPerMultiprocessor(&b512, k512, 512, 10256);
    return {p.regsPerBlock, p.regsPerMultiprocessor, p.maxThreadsPerMultiProcessor, (int)p.sharedMemPerMultiprocessor, p.warpSize, p.multiProcessorCount, b256, b512};
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("probe", &probe); }
