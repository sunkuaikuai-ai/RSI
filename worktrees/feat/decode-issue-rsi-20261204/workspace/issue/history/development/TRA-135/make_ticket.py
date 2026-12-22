"""Specialize the blocked GateUp epilogue with a retiring wave per token."""
from pathlib import Path
import os
lane=Path(os.environ["LANE"])
p=lane/"build_lightop"/"ck_fused.hip"
s=p.read_text()
a=s.index("template <int M_TILES"); b=s.index("    cooperative_groups::this_grid().sync();",a)
body=s[:b].replace("void packed_ck(","void ticket_gate(").replace("float* __restrict__ scales, int M","float* __restrict__ scales, unsigned* __restrict__ arrivals, int M")
body+="""
    // Retire all LDS-to-global stores before publishing this tile. No CTA
    // waits for another CTA to become resident. The last wave for each row
    // owns its output and resets the counter for the next stream-ordered use.
    __threadfence();
    __syncthreads();
    for(int row=(wid+blockIdx.x)%4;row<M;row+=4) {
        unsigned ticket=0;
        if(lane==0) ticket=__hip_atomic_fetch_add(arrivals+row,1u,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT);
        ticket=__shfl(ticket,0);
        if(ticket==gridDim.x-1) {
            float values[36],mx=1.e-10f;
            for(int i=0;i<36;++i) {
                values[i]=fp(scratch[row*H+64*i+lane]);
                mx=fmaxf(mx,fabsf(values[i]));
            }
            for(int d=32;d;d/=2) mx=fmaxf(mx,__shfl_xor(mx,d));
            if(lane==0) {
                scales[row]=mx/127.f;
                __hip_atomic_store(arrivals+row,0u,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
            }
            for(int i=0;i<36;++i)
                q[row*H+64*i+lane]=static_cast<int8_t>(nearbyintf(values[i]*(127.f/mx)));
        }
    }
}
} // namespace
extern "C" int launch(hipStream_t s,const int8_t* a,const int8_t* w,const float* sa,
                      const float* sw,uint16_t* tmp,int8_t* q,float* scales,unsigned* arrivals,int m) {
#define RUN(R) hipLaunchKernelGGL((ticket_gate<R,3,1,4,true,false>),dim3(96),dim3(256),0,s,a,w,sa,sw,nullptr,0,tmp,q,scales,arrivals,m)
    if(m<=16) { RUN(1); } else if(m<=32) { RUN(2); } else { RUN(3); }
#undef RUN
    return hipGetLastError();
}
"""
(lane/"build_lightop/ticket.hip").write_text(body)
