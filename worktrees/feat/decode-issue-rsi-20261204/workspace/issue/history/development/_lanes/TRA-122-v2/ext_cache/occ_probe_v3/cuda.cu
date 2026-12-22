#include <torch/types.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <torch/extension.h>
#include <hip/hip_runtime.h>
template<int T, int MIN_WG> __global__ void __launch_bounds__(T, MIN_WG) kd(int* o) {
    volatile int x = threadIdx.x;
    if (x < 0) o[0] = x;
}
// Force specific VGPR count via inline asm clobber? Or probe via hipModuleOccupancyMaxActiveBlocksPerMultiprocessor!
int occ_for(int threads, int min_wg, int lds) {
    int blk = 0;
    if (threads == 256 && min_wg == 3) (void)hipOccupancyMaxActiveBlocksPerMultiprocessor(&blk, kd<256, 3>, 256, lds);
    if (threads == 256 && min_wg == 4) (void)hipOccupancyMaxActiveBlocksPerMultiprocessor(&blk, kd<256, 4>, 256, lds);
    if (threads == 512 && min_wg == 3) (void)hipOccupancyMaxActiveBlocksPerMultiprocessor(&blk, kd<512, 3>, 512, lds);
    if (threads == 512 && min_wg == 2) (void)hipOccupancyMaxActiveBlocksPerMultiprocessor(&blk, kd<512, 2>, 512, lds);
    return blk;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("occ_for", &occ_for); }
