// Interleave the two N=16 operands so each wave loads one contiguous 1 KiB
// segment. Eight waves split K. Weight registers feed every row tile directly.
template<int Rows>
__global__ __launch_bounds__(512) void gate_registers(const int8_t* a,const int8_t* w,const float* sa,
                               const float* sw,uint16_t* scratch,int8_t* q,float* scales,int m) {
    constexpr int H=2304, K=5120, Steps=20;
    const int tid=threadIdx.x, wave=tid/64, lane=tid%64, col=blockIdx.x*16+lane%16;
    i4 g[Rows]{},u[Rows]{};
    for(int batch=0;batch<Steps;batch+=5){
        i4 weights[5];
        i2 activ[5][Rows];
        #pragma unroll
        for(int j=0;j<5;++j) {
            int kc=(batch+j)*8+wave;
            weights[j]=reinterpret_cast<const i4*>(w)[(blockIdx.x*160+kc)*64+lane];
            #pragma unroll
            for(int r=0;r<Rows;++r)
                activ[j][r]=*reinterpret_cast<const i2*>(a+min(r*16+lane%16,m-1)*K+kc*32+lane/16*8);
        }
        #pragma unroll
        for(int j=0;j<5;++j) {
            i2 wg={weights[j][0],weights[j][1]},wu={weights[j][2],weights[j][3]};
            #pragma unroll
            for(int r=0;r<Rows;++r){
                g[r]=__builtin_hcu_mmac_i32_16x16x32_i8_lit_clamp_lts(wg,activ[j][r],g[r],false,false,false);
                u[r]=__builtin_hcu_mmac_i32_16x16x32_i8_lit_clamp_lts(wu,activ[j][r],u[r],false,false,false);
            }
        }
    }
    __shared__ i2 partial[8][256];
    for(int r=0;r<Rows;++r){
        for(int i=0;i<4;++i)
            partial[wave][i*64+lane]=i2{g[r][i],u[r][i]};
        __syncthreads();
        if(tid<256){
            i2 sum{};
            for(int b=0;b<8;++b) sum+=partial[b][tid];
            int row=16*r+tid/64*4+(tid%64)/16;
            if(row<m){
                float gate=fminf(fp(bf(sum[0]*sa[row]*sw[col])),10.f);
                float up=fminf(10.f,fmaxf(-10.f,fp(bf(sum[1]*sa[row]*sw[col+H]))));
                const float si=fp(bf(gate/(1.f+__builtin_amdgcn_exp2f(-gate*1.4426950408889634f))));
                scratch[row*H+col]=bf(si*up);
            }
        }
        __syncthreads();
    }
    cooperative_groups::this_grid().sync();
    // Partition each output row across three CTAs. Each independently reads
    // the (now cache-resident) BF16 row and publishes a disjoint INT8 segment.
    int row=blockIdx.x/3, segment=blockIdx.x%3;
    if(row>=m) return;
    float mx=1.e-10f;
    for(int i=tid;i<H;i+=512) mx=fmaxf(mx,fabsf(fp(scratch[row*H+i])));
    for(int d=32;d;d/=2) mx=fmaxf(mx,__shfl_xor(mx,d));
    __shared__ float max_by_wave[8];
    if(lane==0) max_by_wave[wave]=mx;
    __syncthreads();
    mx=0.f;
    for(int j=0;j<8;++j) mx=fmaxf(mx,max_by_wave[j]);
    if(tid==0 && segment==0) scales[row]=mx/127.f;
    for(int i=segment*768+tid;i<(segment+1)*768;i+=512)
        q[row*H+i]=static_cast<int8_t>(nearbyintf(fp(scratch[row*H+i])*(127.f/mx)));
}
