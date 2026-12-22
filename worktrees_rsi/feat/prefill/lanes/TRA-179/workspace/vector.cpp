#include <hip/hip_runtime.h>
#include <tl_templates/hcu/common.h>
template<int L>
__global__ void convert(const float* a, unsigned int* b) {
    int i = (blockIdx.x*blockDim.x + threadIdx.x)*L;
    #pragma unroll
    for (int j=0; j<L; j+=2) {
        b[(i+j)/2] = __builtin_bit_cast(unsigned int,
            __builtin_hcu_cvt_pk_bf16_f32(a[i+j],a[i+j+1],false));
    }
}
extern "C" int launch(int lanes, const float* x, unsigned int* y, int n) {
    if(n % (lanes*64)) return -1;
    int blocks = n / (lanes*64);
    if (lanes == 2) convert<2><<<blocks,64>>>(x,y);
    if (lanes == 4) convert<4><<<blocks,64>>>(x,y);
    if (lanes == 8) convert<8><<<blocks,64>>>(x,y);
    return hipDeviceSynchronize();
}
