#include <hip/hip_runtime.h>
#include <stdint.h>

// The checksum covers every input byte. The output is 256 KiB for 32 MiB of weights.
template<int Blocks> __global__ void stream_weight(const uint4* weights, uint32_t* out) {
    const int lane = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr int stride = Blocks * 256;
    uint4 acc = {0,0,0,0};
    #pragma unroll 8
    for(int i = lane; i < (32 << 16); i += stride) {
        const uint4 v = weights[i];
        acc.x ^= v.x;
        acc.y ^= v.y;
        acc.z ^= v.z;
        acc.w ^= v.w;
    }
    out[lane] = acc.x^acc.y^acc.z^acc.w;
}
__global__ void empty_kernel() {}
extern "C" int launch(void** args, hipStream_t stream) {
    int blocks = *static_cast<int*>(args[2]);
    if(blocks==0) { empty_kernel<<<64,256,0,stream>>>(); return hipGetLastError(); }
    if(blocks==-1) return hipLaunchCooperativeKernel((void*)empty_kernel,64,256,nullptr,0,stream);
    if(blocks==128) stream_weight<128><<<128,256,0,stream>>>(*(uint4**)args[0],*(uint32_t**)args[1]);
    if(blocks==256) stream_weight<256><<<256,256,0,stream>>>(*(uint4**)args[0],*(uint32_t**)args[1]);
    if(blocks==512) stream_weight<512><<<512,256,0,stream>>>(*(uint4**)args[0],*(uint32_t**)args[1]);
    if(blocks==1024) stream_weight<1024><<<1024,256,0,stream>>>(*(uint4**)args[0],*(uint32_t**)args[1]);
    return hipGetLastError();
}
