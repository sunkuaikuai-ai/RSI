#include <torch/types.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <torch/extension.h>
#include <hip/hip_runtime.h>
std::vector<int> mod_occ(py::bytes data, std::vector<std::string> names) {
    std::string buf = data;
    hipModule_t mod;
    (void)hipModuleLoadData(&mod, buf.data());
    std::vector<int> out;
    for (auto& n : names) {
        hipFunction_t fn;
        hipError_t e = hipModuleGetFunction(&fn, mod, n.c_str());
        if (e != hipSuccess) { out.push_back(-1); continue; }
        int blk = 0;
        int thr = (n.find("quant_only") != std::string::npos || n.find("Li4") != std::string::npos) ? 256 : 512;
        (void)hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(&blk, fn, thr, 0);
        out.push_back(blk);
    }
    (void)hipModuleUnload(mod);
    return out;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("mod_occ", &mod_occ); }
