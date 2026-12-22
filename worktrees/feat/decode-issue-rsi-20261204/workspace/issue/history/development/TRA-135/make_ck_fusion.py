"""Build a standalone cooperative specialization from this checkout's v30 mainloop."""
from pathlib import Path
import os

root=Path(os.environ["LANE"])
src=(root/"ext_cache/adapter_base/int8_hip_gemm.hip").read_text()
start=src.index("template <int M_TILES, int N_TILES, int WARPS_M, int WARPS_K, bool W_SLC, bool DBL_A>")
end=src.index("// Family 3:",start)
body=src[start:end]
body=body.replace("void v30_ck_2buf(", "void packed_ck(")
body=body.replace("uint16_t* __restrict__ Out, int M, int N, int K","uint16_t* __restrict__ scratch, int8_t* __restrict__ q, float* __restrict__ scales, int M")
body=body.replace("    constexpr int BM =", "    constexpr int N=4608, K=5120, H=2304;\n    constexpr int BM =")
body=body.replace("    uint16_t* Out_m = Out + static_cast<int64_t>(cta_m0) * N;","")
# Packed weights and per-channel scales both use [tile, gate/up, columns, K].
start_store=body.index("        constexpr int TH_PER_ROW")
body=body[:start_store]+'''        for (int idx=tid; idx<SLICE_ROWS*(BN/2); idx+=BLK_TH) {
            const int mr=idx/(BN/2), col=idx%(BN/2);
            const int r=cta_m0+mt_base*16+mr;
            if(r<M) {
                const float g=fminf(fp(s_out[mr*BN+col]),10.f);
                const float u=fminf(10.f,fmaxf(-10.f,fp(s_out[mr*BN+col+BN/2])));
                const float si=fp(f32_to_bf16_u16(g/(1.f+__builtin_amdgcn_exp2f(-g*1.4426950408889634f))));
                scratch[r*H+cta_n0/2+col]=f32_to_bf16_u16(si*u);
            }
        }
    }
    cooperative_groups::this_grid().sync();
    __shared__ float wave_max[4];
    for(int r=blockIdx.x;r<M;r+=gridDim.x) {
        float v[9],vmax=1.e-10f;
        for(int i=0;i<9;i++) {
            v[i]=fp(scratch[r*H+i*256+tid]);
            vmax=fmaxf(vmax,fabsf(v[i]));
        }
        for(int d=32;d;d/=2) vmax=fmaxf(vmax,__shfl_xor(vmax,d));
        if(lane==0) wave_max[wid]=vmax;
        __syncthreads();
        vmax=fmaxf(fmaxf(wave_max[0],wave_max[1]),fmaxf(wave_max[2],wave_max[3]));
        if(tid==0) scales[r]=vmax/127.f;
        float inv=127.f/vmax;
        for(int i=0;i<9;i++) q[r*H+256*i+tid]=static_cast<int8_t>(nearbyintf(v[i]*inv));
        __syncthreads();
    }
}
} // namespace
extern "C" int launch(hipStream_t s,const int8_t* a,const int8_t* w,const float* sa,const float* sw,
                      uint16_t* tmp,int8_t* q,float* scales,int m,int mode) {
    const void* bias=nullptr;
    int bias_kind=0;
    void* args[]={&a,&w,&sa,&sw,&bias,&bias_kind,&tmp,&q,&scales,&m};
    // 48 columns/CTA -> 96 CTAs. LDS occupancy permits a cooperative grid up
    // to two CTAs/CU on the 16-row specialization; use 80 columns otherwise.
    bool narrow = mode==3;
    void* fn;
    if(narrow) {
        fn = m<=16 ? reinterpret_cast<void*>(packed_ck<1,3,1,4,true,true>) :
             m<=32 ? reinterpret_cast<void*>(packed_ck<2,3,1,4,true,false>) :
                     reinterpret_cast<void*>(packed_ck<3,3,1,4,true,false>);
    } else {
        fn = m<=16 ? reinterpret_cast<void*>(packed_ck<1,5,1,4,true,false>) :
             m<=32 ? reinterpret_cast<void*>(packed_ck<2,5,1,4,true,false>) :
                     reinterpret_cast<void*>(packed_ck<3,5,1,4,true,false>);
    }
    return hipLaunchCooperativeKernel(fn,narrow?96:58,256,args,0,s);
}
'''
# Use 96 contiguous logical columns (48 gate,48 up) for variant 4: 48 CTAs,
# no padded channels, exact tiles and no unfilled LDS lanes at the tail.
body=body.replace("packed_ck<1,5","packed_ck<1,6").replace("packed_ck<2,5","packed_ck<2,6").replace("packed_ck<3,5","packed_ck<3,6").replace("narrow?96:58","narrow?96:48")
pre=src[:src.index("template <int BM, int BN, int BLK_TH")]
pre=pre.replace("#include <cstdint>","#include <cstdint>\n#include <hip/hip_cooperative_groups.h>")
pre+="\n__device__ inline float fp(uint16_t x) { return __uint_as_float(uint32_t(x)<<16); }\n"
# Keep each CTA's activated tile in LDS. Exchange only one FP32 row maximum
# per CTA through device memory; quantization consumes the original LDS tile.
a=body.index("                scratch[r*H+cta_n0/2+col]")
b=body.index("} // namespace",a)
tile=body[:a]+'''                local_values[(mt_base*16+mr)*(BN/2)+col]=f32_to_bf16_u16(si*u);
            }
        }
    }
    __syncthreads();
    const int waves=BLK_TH/64;
    auto* maxima=reinterpret_cast<float*>(scratch);
    for(int row=wid;row<M;row+=waves) {
        const float v=lane<BN/2 ? fp(local_values[row*(BN/2)+lane]) : 0.f;
        float mx=fmaxf(1.e-10f,fabsf(v));
        for(int d=32;d;d/=2) mx=fmaxf(mx,__shfl_xor(mx,d));
        if(lane==0) maxima[row*gridDim.x+blockIdx.x]=mx;
    }
    cooperative_groups::this_grid().sync();
    for(int row=wid;row<M;row+=waves) {
        float mx=0.f;
        for(int col=lane;col<gridDim.x;col+=64)
            mx=fmaxf(mx,maxima[row*gridDim.x+col]);
        for(int d=32;d;d/=2) mx=fmaxf(mx,__shfl_xor(mx,d));
        if(blockIdx.x==0 && lane==0) scales[row]=mx/127.f;
        if(lane<BN/2)
            q[row*H+cta_n0/2+lane]=static_cast<int8_t>(nearbyintf(
                fp(local_values[row*(BN/2)+lane])*(127.f/mx)));
    }
}
'''
tile=tile.replace("void packed_ck(", "void packed_ck_lds(")
tile=tile.replace("    #pragma unroll\n    for (int mt_base", """    // For a single epilogue pass all split-K reads have retired at the
    // activation barrier. In the sliced case reserve the unused tail of W LDS.
    uint16_t* local_values = reinterpret_cast<uint16_t*>(s.w) +
        (TILE_PER_PASS == M_TILES ? 0 : WARPS_K * SLICE_ROWS * BN * 2);
    static_assert(TILE_PER_PASS == M_TILES ||
        WARPS_K * SLICE_ROWS * BN * 4 + BM * BN <= sizeof(s.w));
    #pragma unroll
    for (int mt_base""")
body=body.replace("} // namespace",tile+"} // namespace",1)
body=body.replace("    return hipLaunchCooperativeKernel(fn,narrow?96:48,256,args,0,s);",'''    if(mode==6) {
        if (m>32) return hipErrorInvalidValue;
        fn = m<=16 ? reinterpret_cast<void*>(packed_ck_lds<1,3,1,4,true,false>) :
                     reinterpret_cast<void*>(packed_ck_lds<2,3,1,4,true,false>);
        return hipLaunchCooperativeKernel(fn,96,256,args,0,s);
    }
    if(mode==5) {
        fn = m<=16 ? reinterpret_cast<void*>(packed_ck_lds<1,6,1,4,true,false>) :
             m<=32 ? reinterpret_cast<void*>(packed_ck_lds<2,6,1,4,true,false>) :
                     reinterpret_cast<void*>(packed_ck_lds<3,6,1,4,true,false>);
    }
    return hipLaunchCooperativeKernel(fn,narrow?96:48,256,args,0,s);''')
(root/"build_lightop/ck_fused.hip").write_text(pre+body)
