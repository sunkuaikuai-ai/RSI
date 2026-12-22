#include "phase_ticket.h"
#include <hip/hip_runtime.h>
#include <hip/hip_cooperative_groups.h>
#include <cstdint>
#include <cmath>

template <typename T, int N>
using vec_t = __attribute__((__vector_size__(N * sizeof(T)))) T;
using i32x2 = vec_t<int32_t, 2>;
using i32x4 = vec_t<int32_t, 4>;
using u32x4 = vec_t<uint32_t, 4>;

#define HCU_MMAC_I8(b, a, c) \
    __builtin_hcu_mmac_i32_16x16x32_i8_lit_clamp_lts((b), (a), (c), false, false, false)

__device__ __forceinline__ u32x4 make_rsrc_bound(const void* ptr, uint32_t num_bytes) {
    uint64_t p = reinterpret_cast<uint64_t>(ptr);
    u32x4 r;
    r[0] = __builtin_hcu_readfirstlane(static_cast<uint32_t>(p));
    r[1] = __builtin_hcu_readfirstlane(static_cast<uint32_t>(p >> 32)) & 0xFFFFu;
    r[2] = __builtin_hcu_readfirstlane(num_bytes);
    r[3] = 0x00027000u;
    return r;
}

template <bool SLC>
__device__ __forceinline__ u32x4 bload_x4(u32x4 rsrc, int s_off, int v_off) {
    u32x4 dst;
    if constexpr (SLC) {
        asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0 slc\n"
                     : "=v"(dst) : "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
    } else {
        asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0\n"
                     : "=v"(dst) : "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
    }
    return dst;
}

__device__ __forceinline__ uint16_t f32_to_bf16_u16(float x) {
    uint16_t b;
    asm volatile("v_cvt_bf16_f32 %0, %1\n\t" : "=v"(b) : "v"(x));
    return b;
}

__device__ __forceinline__ float bf16_u16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    __builtin_memcpy(&f, &u, sizeof(float));
    return f;
}

__device__ __forceinline__ u32x4 swap64_if(u32x4 v, int flg) {
    return flg ? u32x4{v[2], v[3], v[0], v[1]} : v;
}

template <int REMAIN>
__device__ __forceinline__ void wait_vmcnt() {
    if constexpr (REMAIN == 0)      asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
    else if constexpr (REMAIN == 1) asm volatile("s_waitcnt vmcnt(1)\n\t" ::: "memory");
    else if constexpr (REMAIN == 2) asm volatile("s_waitcnt vmcnt(2)\n\t" ::: "memory");
    else if constexpr (REMAIN == 3) asm volatile("s_waitcnt vmcnt(3)\n\t" ::: "memory");
    else if constexpr (REMAIN == 4) asm volatile("s_waitcnt vmcnt(4)\n\t" ::: "memory");
    else if constexpr (REMAIN == 5) asm volatile("s_waitcnt vmcnt(5)\n\t" ::: "memory");
    else if constexpr (REMAIN == 6) asm volatile("s_waitcnt vmcnt(6)\n\t" ::: "memory");
    else asm volatile("s_waitcnt vmcnt(%0)\n\t" :: "i"(REMAIN) : "memory");
}

__device__ __forceinline__ int rd_nobc_256(int r, int c_orig, int sub8) {
    return r * 256 + (c_orig ^ (r & 7)) * 16 + (sub8 ^ ((((r >> 3) ^ (r & 1)) & 1) * 8));
}

__device__ __forceinline__ float wave_max_f32(float v) {
    v = fmaxf(v, __shfl_xor(v, 1, 64));
    v = fmaxf(v, __shfl_xor(v, 2, 64));
    v = fmaxf(v, __shfl_xor(v, 4, 64));
    v = fmaxf(v, __shfl_xor(v, 8, 64));
    v = fmaxf(v, __shfl_xor(v, 16, 64));
    v = fmaxf(v, __shfl_xor(v, 32, 64));
    return v;
}

__device__ __forceinline__ float4 load_bf16x4_f32(const uint16_t* p) {
    uint64_t raw = *reinterpret_cast<const uint64_t*>(p);
    float4 f;
    f.x = bf16_u16_to_f32(static_cast<uint16_t>(raw & 0xFFFFu));
    f.y = bf16_u16_to_f32(static_cast<uint16_t>((raw >> 16) & 0xFFFFu));
    f.z = bf16_u16_to_f32(static_cast<uint16_t>((raw >> 32) & 0xFFFFu));
    f.w = bf16_u16_to_f32(static_cast<uint16_t>((raw >> 48) & 0xFFFFu));
    return f;
}

__device__ __forceinline__ int32_t quant4_pack(float4 v, float inv) {
    int8_t q[4];
    float f0 = fminf(fmaxf(nearbyintf(v.x * inv), -128.0f), 127.0f);
    float f1 = fminf(fmaxf(nearbyintf(v.y * inv), -128.0f), 127.0f);
    float f2 = fminf(fmaxf(nearbyintf(v.z * inv), -128.0f), 127.0f);
    float f3 = fminf(fmaxf(nearbyintf(v.w * inv), -128.0f), 127.0f);
    q[0] = static_cast<int8_t>(f0);
    q[1] = static_cast<int8_t>(f1);
    q[2] = static_cast<int8_t>(f2);
    q[3] = static_cast<int8_t>(f3);
    int32_t packed;
    __builtin_memcpy(&packed, q, 4);
    return packed;
}

// Kernel A1: Fast Input Quant [M, 8, 4096] BF16 -> [M*8, 4096] int8 + [M*8] fp32
// grid = (M, 8), block = 256. Each thread processes 16 elements = 4 x float4 (0 scratch bytes!).
__device__ __forceinline__
void woa_in_quant_kernel(
    const uint16_t* __restrict__ X,
    int8_t* __restrict__ XQ,
    float* __restrict__ XS, int row, int mt, bool live
) {
    const int m = blockIdx.x;
    const int g = blockIdx.y;
    const int tid = threadIdx.x % 256;

    const int col = tid * 16;
    const uint16_t* xp = X + static_cast<int64_t>(row) * 4096 + col;

    const float4 v0 = load_bf16x4_f32(xp + 0);
    const float4 v1 = load_bf16x4_f32(xp + 4);
    const float4 v2 = load_bf16x4_f32(xp + 8);
    const float4 v3 = load_bf16x4_f32(xp + 12);

    float lmax = fmaxf(
        fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))),
        fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w)))
    );
    lmax = fmaxf(lmax, fmaxf(
        fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))),
        fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w)))
    ));

    float wmax = wave_max_f32(lmax);
    __shared__ float s_max[8];
    if ((tid & 63) == 0) s_max[threadIdx.x >> 6] = wmax;
    __syncthreads();
    const float* sm = s_max + (threadIdx.x/256)*4;
    float amax = fmaxf(fmaxf(sm[0],sm[1]),fmaxf(sm[2],sm[3]));
    if (!live) return;
    amax = fmaxf(amax, 1e-10f);
    if (tid == 0) XS[row] = amax / 127.0f;
    const float inv = 127.0f / amax;

    u32x4 out_q;
    out_q[0] = static_cast<uint32_t>(quant4_pack(v0, inv));
    out_q[1] = static_cast<uint32_t>(quant4_pack(v1, inv));
    out_q[2] = static_cast<uint32_t>(quant4_pack(v2, inv));
    out_q[3] = static_cast<uint32_t>(quant4_pack(v3, inv));
    const int token=row/8, group=row%8, tile=group*mt+token/16;
    const int k64=col/64, pair=(col%64)/32, kg=(col%32)/8;
    auto* dst = reinterpret_cast<uint64_t*>(XQ) + ((tile*64+k64)*64 + kg*16+token%16)*2+pair;
    uint64_t pair0=(uint64_t(out_q[1])<<32)|out_q[0], pair1=(uint64_t(out_q[3])<<32)|out_q[2];
    dst[0]=pair0;
    dst[32]=pair1;
}

template<int MT>
__global__ __launch_bounds__(256, 4) void fused(const uint16_t* x, const int8_t* w, const float* sw,
    int8_t* aq, float* as, uint16_t* tmp, int8_t* zq, float* zs, int m, unsigned* state) {
    const int task=next_task(state), inputs=8*m;
    const int bid=task-inputs, tid=threadIdx.x, wave=tid/64, lane=tid%64;
    const int split=wave, tile=bid, col=tile*16+lane%16, group=col/1024;
    if (task<inputs) {
        woa_in_quant_kernel(x,aq,as,task,MT,true);
        publish_task(state+1);
        return;
    }
    if (bid<512) {
    const u32x4* weight=(const u32x4*)w + (split*16*512+tile)*64+lane;
    u32x4 prestage[16];
    #pragma unroll
    for (int k=0; k<16; ++k) {
        u32x4 v=weight[k*512*64];
        asm volatile("" : "+v"(v));
        prestage[k]=v;
    }
    wait_tasks(state+1,inputs);
    const u32x4* act=(const u32x4*)aq + group*MT*4096 + split*1024 +lane;
    i32x4 acc[MT]={};
    #pragma unroll
    for (int k=0;k<16;k++) {
        u32x4 bv=prestage[k];
        i32x2 b0={(int)bv[0],(int)bv[1]}, b1={(int)bv[2],(int)bv[3]};
        #pragma unroll
        for(int t=0;t<MT;t++){
            u32x4 av=act[t*4096+k*64];
            i32x2 a0={(int)av[0],(int)av[1]}, a1={(int)av[2],(int)av[3]};
            acc[t]=HCU_MMAC_I8(b0,a0,acc[t]);acc[t]=HCU_MMAC_I8(b1,a1,acc[t]);
        }
    }
    __shared__ i32x4 partial[4][64];
    for(int t=0;t<MT;t++){
        partial[split][lane] = acc[t];
        __syncthreads();
        if (!split) {
            i32x4 sum=partial[0][lane]+partial[1][lane]+partial[2][lane]+partial[3][lane];
            for(int j=0;j<4;j++){
                int row=t*16+lane/16+j*4;
                if(row<m) tmp[row*8192+col]=f32_to_bf16_u16((float(sum[j])*as[row*8+group])*sw[col]);
            }
        }
        __syncthreads();
    }
    publish_task(state+2);
    return;
    }
    wait_tasks(state+2,512);
    {
        int row=bid-512; float maximum=0;
        uint16_t v[32];
        #pragma unroll
        for(int i=0;i<32;i++){v[i]=tmp[row*8192+i*256+tid];maximum=fmaxf(maximum,fabsf(bf16_u16_to_f32(v[i])));}
        maximum=wave_max_f32(maximum);
        __shared__ float mx[8];
        if(!lane) mx[wave]=maximum;
        __syncthreads();
        maximum=0;
        for(int i=0;i<4;i++) maximum=fmaxf(maximum,mx[i]);
        if(!tid) zs[row]=maximum/127.f;
        float inv=maximum==0 ? 0 : 127.f/maximum;
        for(int i=0;i<32;i++) zq[row*8192+i*256+tid]=(int8_t)nearbyintf(bf16_u16_to_f32(v[i])*inv);
    }
    finish_task(state,m);
}
extern "C" int launch(void** args,hipStream_t stream) {
    int m=*(int*)args[8];
    return hipLaunchKernel(m<=16?(void*)fused<1>:m<=32?(void*)fused<2>:(void*)fused<3>,dim3(m*9+512),dim3(256),args,0,stream);
}
