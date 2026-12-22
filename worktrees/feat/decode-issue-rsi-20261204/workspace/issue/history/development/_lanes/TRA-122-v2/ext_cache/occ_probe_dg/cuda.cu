#include <torch/types.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <torch/extension.h>
template<int N> __global__ void __launch_bounds__(256) k256(float* o){ volatile float v[N]; for(int i=0;i<N;i++) v[i]=i; if(threadIdx.x==999) o[0]=v[0]; }
template<int N> __global__ void __launch_bounds__(512) k512(float* o){ volatile float v[N]; for(int i=0;i<N;i++) v[i]=i; if(threadIdx.x==999) o[0]=v[0]; }
void check(){
    int b;
    for(auto [name, fn, bs] : std::vector<std::tuple<const char*, const void*, int>>{
        {"256_v16", (void*)k256<16>, 256}, {"256_v32", (void*)k256<32>, 256},
        {"256_v48", (void*)k256<48>, 256}, {"256_v56", (void*)k256<56>, 256},
        {"256_v64", (void*)k256<64>, 256}, {"256_v72", (void*)k256<72>, 256},
        {"512_v40", (void*)k512<40>, 512}, {"512_v48", (void*)k512<48>, 512},
        {"512_v56", (void*)k512<56>, 512}, {"512_v64", (void*)k512<64>, 512}
    }){
        hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, fn, bs, 10768);
        printf("%s -> %d WGs/CU (%d waves/CU)\n", name, b, b*(bs/64));
    }
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){ m.def("check", &check); }
