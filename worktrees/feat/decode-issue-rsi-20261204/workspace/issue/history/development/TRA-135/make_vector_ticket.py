from pathlib import Path
import os
lane=Path(os.environ["LANE"])
src=(lane/"build_lightop/ticket.hip").read_text()
a=src.index('    for(int row=(wid+blockIdx.x)%4;'); b=src.index('\n}\n} // namespace',a)
src=src[:a]+"""
    const int group=(wid+blockIdx.x)%4;
    unsigned ticket=0;
    if(lane==0)
        ticket=__hip_atomic_fetch_add(arrivals+group,1u,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT);
    ticket=__shfl(ticket,0);
    if(ticket!=gridDim.x-1) return;
    for(int row=group;row<M;row+=4) {
        const auto* input=reinterpret_cast<const ulonglong1*>(scratch+row*H);
        auto* output=reinterpret_cast<uint32_t*>(q+row*H);
        float values[9][4], mx=1.e-10f;
        #pragma unroll
        for(int j=0;j<9;++j) {
            uint64_t bits=input[j*64+lane].x;
            #pragma unroll
            for(int t=0;t<4;++t) {
                values[j][t]=fp(uint16_t(bits>>(16*t)));
                mx=fmaxf(mx,fabsf(values[j][t]));
            }
        }
        for(int d=32;d;d/=2) mx=fmaxf(mx,__shfl_xor(mx,d));
        if(lane==0) scales[row]=mx/127.f;
        #pragma unroll
        for(int j=0;j<9;++j) {
            uint32_t bits=0;
            #pragma unroll
            for(int t=0;t<4;++t) {
                int val=int(nearbyintf(values[j][t]*(127.f/mx)));
                bits|=uint32_t(uint8_t(val))<<(8*t);
            }
            output[j*64+lane]=bits;
        }
    }
    if(lane==0)
        __hip_atomic_store(arrivals+group,0u,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
"""+src[b:]
(lane/"build_lightop/vector_ticket.hip").write_text(src)
