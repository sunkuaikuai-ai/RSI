// Offline cooperative GateUp and per-token SwiGLU quantization, gfx938.
#include <hip/hip_runtime.h>
#include <hip/hip_cooperative_groups.h>
#include <stdint.h>
using i2 = int __attribute__((ext_vector_type(2)));
using i4 = int __attribute__((ext_vector_type(4)));
__device__ inline uint16_t bf(float x) {
    uint16_t result;
    asm("v_cvt_bf16_f32 %0, %1" : "=v"(result) : "v"(x));
    return result;
}
__device__ inline float fp(uint16_t x) { return __uint_as_float(uint32_t(x) << 16); }
template<bool Packed>
__global__ void gate_quant(const int8_t* a, const int8_t* w, const float* sa,
                           const float* sw, uint16_t* scratch, int8_t* q,
                           float* scales, int m) {
    constexpr int H = 2304, K = 5120, N = 2*H, W = 4;
    const int t=threadIdx.x, wave=t/64, idx=t%16, sub=(t%64)/16;
    const int tiles=H/(16*W);
    for (int tile=blockIdx.x; tile<((m+15)/16)*tiles; tile+=gridDim.x) {
        const int row0=tile/tiles*16;
        const int col=(tile%tiles*W+wave)*16+idx;
        i4 gate{},up{};
        const int row=min(row0+idx,m-1);
        #pragma unroll 8
        for (int k=0;k<K;k+=32) {
            const int kk=k+sub*8;
            i2 av=*reinterpret_cast<const i2*>(a+row*K+kk);
            const int pack=((((col / 16) * (K/32) + k/32) * 2) * 64 + (t%64)) * 8;
            const int8_t* gate_w = Packed ? w+pack : w+col*K+kk;
            const int8_t* up_w = Packed ? w+pack+512 : w+(col+H)*K+kk;
            i2 gv=*reinterpret_cast<const i2*>(gate_w);
            i2 uv=*reinterpret_cast<const i2*>(up_w);
            gate=__builtin_hcu_mmac_i32_16x16x32_i8_lit_clamp_lts(gv,av,gate,false,false,false);
            up=__builtin_hcu_mmac_i32_16x16x32_i8_lit_clamp_lts(uv,av,up,false,false,false);
        }
        for(int i=0;i<4;i++) {
            const int r=row0+sub+i*4;
            if(r<m) {
                float g=fminf(fp(bf(float(gate[i])*sa[r]*sw[col])),10.f);
                float u=fminf(10.f,fmaxf(-10.f,fp(bf(float(up[i])*sa[r]*sw[col+H]))));
                float silu=fp(bf(g/(1.f+__builtin_amdgcn_exp2f(-g*1.4426950408889634f))));
                scratch[r*H+col]=bf(silu*u);
            }
        }
    }
    cooperative_groups::this_grid().sync();
    __shared__ float maxwave[W];
    for (int r=blockIdx.x;r<m;r+=gridDim.x) {
        float vmax=1.e-10f;
        float v[9];
        for(int i=0;i<9;i++) {
            v[i]=fp(scratch[r*H+i*256+t]);
            vmax=fmaxf(vmax,fabsf(v[i]));
        }
        for(int d=32;d;d/=2) vmax=fmaxf(vmax,__shfl_xor(vmax,d));
        if((t%64)==0) maxwave[wave]=vmax;
        __syncthreads();
        vmax=fmaxf(fmaxf(maxwave[0],maxwave[1]),fmaxf(maxwave[2],maxwave[3]));
        if(t==0) scales[r]=vmax/127.f;
        float inv=127.f/vmax;
        for(int i=0;i<9;i++)
            q[r*H+i*256+t]=static_cast<int8_t>(nearbyintf(v[i]*inv));
        __syncthreads();
    }
}
#include "packed_gate.inc"
#include "packed_prefetch.inc"
extern "C" int launch(hipStream_t stream, const int8_t* a,const int8_t* w,const float* sa,
                       const float* sw,uint16_t* scratch,int8_t* q,float* scales,int m, int packed) {
    void* args[]={&a,&w,&sa,&sw,&scratch,&q,&scales,&m};
    if (packed==7) {
        void* fn=m<=16 ? reinterpret_cast<void*>(gate_registers<1>) :
                 m<=32 ? reinterpret_cast<void*>(gate_registers<2>) :
                         reinterpret_cast<void*>(gate_registers<3>);
        return hipLaunchCooperativeKernel(fn,144,512,args,0,stream);
    }
    if (packed==2) {
        void* fn=m<=16 ? reinterpret_cast<void*>(packed_gate_quant<1>) :
                 m<=32 ? reinterpret_cast<void*>(packed_gate_quant<2>) :
                         reinterpret_cast<void*>(packed_gate_quant<3>);
        return hipLaunchCooperativeKernel(fn,72,256,args,0,stream);
    }
    return hipLaunchCooperativeKernel(packed ? reinterpret_cast<void*>(gate_quant<true>) : reinterpret_cast<void*>(gate_quant<false>),64,256,args,0,stream);
}
