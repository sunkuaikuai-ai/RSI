// Every wave reads one packed, contiguous (K=32, N=16) operand. Two waves
// split K; the same weight fragment feeds all 16-row groups of the token tile.
template<int Rows>
__global__ void packed_gate_quant(const int8_t* a, const int8_t* w, const float* sa,
                                  const float* sw, uint16_t* scratch, int8_t* q,
                                  float* scales, int m) {
    constexpr int H=2304,K=5120;
    int t=threadIdx.x, wave=t/64, kn=wave/2, group=wave%2;
    int lane=t%64, idx=lane%16, sub=lane/16;
    __shared__ int partial[2][2][Rows][256];
    for(int tile=blockIdx.x; tile<72; tile+=gridDim.x) {
        int tile16=tile*2+group;
        i4 g[Rows]{},u[Rows]{};
        #pragma unroll 5
        for(int j=0;j<80;j++) {
            int kc=kn*80+j;
            int off=((tile16*160+kc)*2*64+lane)*8;
            i2 gw=*reinterpret_cast<const i2*>(w+off);
            i2 uw=*reinterpret_cast<const i2*>(w+off+512);
            #pragma unroll
            for(int r=0;r<Rows;r++) {
                i2 av=*reinterpret_cast<const i2*>(a+min(r*16+idx,m-1)*K+kc*32+sub*8);
                g[r]=__builtin_hcu_mmac_i32_16x16x32_i8_lit_clamp_lts(gw,av,g[r],false,false,false);
                u[r]=__builtin_hcu_mmac_i32_16x16x32_i8_lit_clamp_lts(uw,av,u[r],false,false,false);
            }
        }
        if(kn==1) {
            for(int r=0;r<Rows;r++)
                for(int v=0;v<4;v++) {
                    partial[group][0][r][v*64+lane]=g[r][v];
                    partial[group][1][r][v*64+lane]=u[r][v];
                }
        }
        __syncthreads();
        if(kn==0) {
            int col=tile16*16+idx;
            for(int r=0;r<Rows;r++) {
                for(int v=0;v<4;v++) {
                    int row=r*16+sub+4*v;
                    if(row<m) {
                        int gi=g[r][v]+partial[group][0][r][v*64+lane];
                        int ui=u[r][v]+partial[group][1][r][v*64+lane];
                        float gate=fminf(fp(bf(float(gi)*sa[row]*sw[col])),10.f);
                        float up=fminf(10.f,fmaxf(-10.f,fp(bf(float(ui)*sa[row]*sw[col+H]))));
                        float silu=fp(bf(gate/(1.f+__builtin_amdgcn_exp2f(-gate*1.4426950408889634f))));
                        scratch[row*H+col]=bf(silu*up);
                    }
                }
            }
        }
        __syncthreads();
    }
    cooperative_groups::this_grid().sync();
    __shared__ float wave_max[4];
    for(int r=blockIdx.x;r<m;r+=gridDim.x) {
        float v[9],vmax=1.e-10f;
        for(int i=0;i<9;i++) {
            v[i]=fp(scratch[r*H+i*256+t]);
            vmax=fmaxf(vmax,fabsf(v[i]));
        }
        for(int d=32;d;d/=2) vmax=fmaxf(vmax,__shfl_xor(vmax,d));
        if(lane==0) wave_max[wave]=vmax;
        __syncthreads();
        vmax=fmaxf(fmaxf(wave_max[0],wave_max[1]),fmaxf(wave_max[2],wave_max[3]));
        if(t==0) scales[r]=vmax/127.f;
        float inv=127.f/vmax;
        for(int i=0;i<9;i++) q[r*H+256*i+t]=static_cast<int8_t>(nearbyintf(v[i]*inv));
        __syncthreads();
    }
}
