#!/usr/bin/env python3
import ctypes, re, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, torch

SRC = r'''
#include <hip/hip_runtime.h>
#include <cstdint>
template <typename T, int N> using vec_t = __attribute__((__vector_size__(N * sizeof(T)))) T;
using i32x2 = vec_t<int32_t, 2>; using i32x4 = vec_t<int32_t, 4>; using u32x4 = vec_t<uint32_t, 4>;
#define HCU_MMAC_I8(a, b, c) __builtin_hcu_mmac_i32_16x16x32_i8_lit_clamp_lts((a), (b), (c), false, false, false)

__device__ __forceinline__ u32x4 make_rsrc(const void* p, uint32_t nb) {
    uint64_t a = (uint64_t)p; u32x4 r;
    r[0] = __builtin_hcu_readfirstlane((uint32_t)a);
    r[1] = __builtin_hcu_readfirstlane((uint32_t)(a >> 32)) & 0xFFFFu;
    r[2] = __builtin_hcu_readfirstlane(nb); r[3] = 0x00027000u; return r;
}
__device__ __forceinline__ u32x4 bload(u32x4 r, int so, int vo) {
    u32x4 d; asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0\n" : "=v"(d) : "v"(vo), "s"(r), "s"(so) : "memory"); return d;
}
__device__ __forceinline__ i32x2 bload2(u32x4 r, int so, int vo) {
    i32x2 d; asm volatile("buffer_load_dwordx2 %0, %1, %2, %3 offen offset:0\n" : "=v"(d) : "v"(vo), "s"(r), "s"(so) : "memory"); return d;
}
__device__ __forceinline__ uint16_t bf16(float x) { uint16_t b; asm volatile("v_cvt_bf16_f32 %0, %1\n" : "=v"(b) : "v"(x)); return b; }

// Mode 0: Roof + Out store (no A LDS, no W LDS, no MMAC)
// Mode 1: Roof + ds_write A + ds_read A + 3 bar + Out store
// Mode 2: Mode 1 + ds_write W (NO ds_read W, NO MMAC) + Out store
// Mode 3: Mode 2 + ds_read W + MMAC (Full)
// Mode 4: Direct-L1-A (bload2 for A!) + dbl-buf W (s_w[2] -> 1 barrier!) + MMAC + Out store!
template <int BN, int MODE>
__global__ __launch_bounds__(256)
void iso(const int8_t* __restrict__ A, const int8_t* __restrict__ W, const float* __restrict__ SA, const float* __restrict__ SW, uint16_t* __restrict__ Out, int M, int N, int K) {
    constexpr int BM = 32, NT = BN / 64, W_ITERS = BN / 16;
    const int tid = threadIdx.x, wn = __builtin_hcu_readfirstlane(tid >> 6), lane = tid & 63, lane_id = lane & 15, kgrp = lane >> 4;
    const int cta_n0 = blockIdx.x * BN, warp_n0 = cta_n0 + wn * (NT * 16), total_k256 = K >> 8;
    __shared__ u32x4 s_buf_raw[(MODE == 4 ? BN * 512 : BN * 256) / 16]; int8_t* s_buf = (int8_t*)s_buf_raw;
    i32x4 acc[2][NT]; for(int m=0;m<2;++m) for(int n=0;n<NT;++n) acc[m][n]={0,0,0,0};
    const int r_lane = tid >> 4, c_lane = tid & 15, c_half = c_lane >> 3, c_in = c_lane & 7;
    const u32x4 rw = make_rsrc(W + (int64_t)cta_n0 * K, (uint32_t)min(BN, N - cta_n0) * K), ra = make_rsrc(A, (uint32_t)M * K);
    const int step = 16 * K, voff = r_lane * K + c_lane * 16;
    const int wlds = c_half * BN * 128 + r_lane * 128 + (c_in ^ (r_lane & 7)) * 16;
    const int alds = c_half * BM * 128 + r_lane * 128 + (c_in ^ (r_lane & 7)) * 16;
    const int lstep = 16 * 128, w_rd = wn * (NT * 16) + lane_id, sub8 = (kgrp & 1) * 8;
    const int a_voff_0 = lane_id * K + kgrp * 8, a_voff_1 = (16 + lane_id) * K + kgrp * 8;

    if constexpr (MODE <= 3) {
        for (int k = 0; k < total_k256; ++k) {
            int sk = k * 256;
            u32x4 w_reg[W_ITERS], a_reg[2];
            for (int i = 0; i < W_ITERS; ++i) w_reg[i] = bload(rw, sk + i * step, voff);
            for (int i = 0; i < 2; ++i) a_reg[i] = bload(ra, sk + i * step, voff);
            if constexpr (MODE == 0) {
                __syncthreads(); __syncthreads(); __syncthreads();
                asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
                for (int i = 0; i < W_ITERS; ++i) acc[0][0][0] += w_reg[i][0];
                acc[0][0][1] += a_reg[0][0] + a_reg[1][0];
            } else {
                asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
                for (int i = 0; i < 2; ++i) *(u32x4*)&s_buf[alds + i*lstep] = a_reg[i];
                __syncthreads();
                i32x2 af[2][8];
                for(int h=0;h<2;++h) for(int ks=0;ks<4;++ks) { int c=(ks<<1)+(kgrp>>1); for(int mt=0;mt<2;++mt) { int mr=mt*16+lane_id; af[mt][h*4+ks]=*(const i32x2*)&s_buf[h*BM*128+mr*128+(c^(mr&7))*16+sub8]; } }
                __syncthreads();
                if constexpr (MODE >= 2) {
                    for (int i = 0; i < W_ITERS; ++i) *(u32x4*)&s_buf[wlds + i*lstep] = w_reg[i];
                    __syncthreads();
                }
                if constexpr (MODE == 3) {
                    for(int h=0;h<2;++h) for(int ks=0;ks<4;++ks) { int c=(ks<<1)+(kgrp>>1); for(int nt=0;nt<NT;++nt) { int nr=w_rd+nt*16; i32x2 wf=*(const i32x2*)&s_buf[h*BN*128+nr*128+(c^(nr&7))*16+sub8]; for(int mt=0;mt<2;++mt) acc[mt][nt]=HCU_MMAC_I8(wf, af[mt][h*4+ks], acc[mt][nt]); } }
                } else {
                    acc[0][0][0] += af[0][0][0] + w_reg[0][0];
                }
                __syncthreads();
            }
        }
    } else {
        // MODE 4: Direct-L1-A + dbl-buf W (s_buf = [2][BN*256]), 1 barrier per iter!!
        u32x4 wr[W_ITERS]; i32x2 af[2][8];
        for(int i=0;i<W_ITERS;++i) wr[i] = bload(rw, i * step, voff);
        for(int h=0;h<2;++h) for(int ks=0;ks<4;++ks) { int so=h*128+ks*32; af[0][h*4+ks]=bload2(ra,so,a_voff_0); af[1][h*4+ks]=bload2(ra,so,a_voff_1); }
        asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
        for(int i=0;i<W_ITERS;++i) *(u32x4*)&s_buf[wlds + i*lstep] = wr[i];
        __syncthreads();
        int buf = 0;
        for (int k = 1; k < total_k256; ++k) {
            int sk = k * 256;
            i32x2 afn[2][8];
            for(int i=0;i<W_ITERS;++i) wr[i] = bload(rw, sk + i * step, voff);
            for(int h=0;h<2;++h) for(int ks=0;ks<4;++ks) { int so=sk+h*128+ks*32; afn[0][h*4+ks]=bload2(ra,so,a_voff_0); afn[1][h*4+ks]=bload2(ra,so,a_voff_1); }
            for(int h=0;h<2;++h) for(int ks=0;ks<4;++ks) { int c=(ks<<1)+(kgrp>>1); for(int nt=0;nt<NT;++nt) { int nr=w_rd+nt*16; i32x2 wf=*(const i32x2*)&s_buf[buf*(BN*256)+h*BN*128+nr*128+(c^(nr&7))*16+sub8]; for(int mt=0;mt<2;++mt) acc[mt][nt]=HCU_MMAC_I8(wf, af[mt][h*4+ks], acc[mt][nt]); } }
            asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
            for(int i=0;i<W_ITERS;++i) *(u32x4*)&s_buf[(buf^1)*(BN*256) + wlds + i*lstep] = wr[i];
            __syncthreads();
            buf ^= 1;
            for(int h=0;h<8;++h) { af[0][h]=afn[0][h]; af[1][h]=afn[1][h]; }
        }
        for(int h=0;h<2;++h) for(int ks=0;ks<4;++ks) { int c=(ks<<1)+(kgrp>>1); for(int nt=0;nt<NT;++nt) { int nr=w_rd+nt*16; i32x2 wf=*(const i32x2*)&s_buf[buf*(BN*256)+h*BN*128+nr*128+(c^(nr&7))*16+sub8]; for(int mt=0;mt<2;++mt) acc[mt][nt]=HCU_MMAC_I8(wf, af[mt][h*4+ks], acc[mt][nt]); } }
    }
    for(int nt=0;nt<NT;++nt) { int nc=warp_n0+nt*16+lane_id; if(nc<N) for(int mt=0;mt<2;++mt) for(int r=0;r<4;++r) { int mr=mt*16+kgrp+r*4; if(mr<M) Out[(int64_t)mr*N+nc]=bf16((float)acc[mt][nt][r]*SA[mr]*SW[nc]); } }
}
extern "C" void run_iso(int bn, int mode, const void* A, const void* W, const void* SA, const void* SW, void* Out, int M, int N, int K, void* st) {
    dim3 g((N+bn-1)/bn), b(256); hipStream_t s=(hipStream_t)st;
    if(bn==64&&mode==0) hipLaunchKernelGGL((iso<64,0>),g,b,0,s,(const int8_t*)A,(const int8_t*)W,(const float*)SA,(const float*)SW,(uint16_t*)Out,M,N,K);
    if(bn==64&&mode==1) hipLaunchKernelGGL((iso<64,1>),g,b,0,s,(const int8_t*)A,(const int8_t*)W,(const float*)SA,(const float*)SW,(uint16_t*)Out,M,N,K);
    if(bn==64&&mode==2) hipLaunchKernelGGL((iso<64,2>),g,b,0,s,(const int8_t*)A,(const int8_t*)W,(const float*)SA,(const float*)SW,(uint16_t*)Out,M,N,K);
    if(bn==64&&mode==3) hipLaunchKernelGGL((iso<64,3>),g,b,0,s,(const int8_t*)A,(const int8_t*)W,(const float*)SA,(const float*)SW,(uint16_t*)Out,M,N,K);
    if(bn==64&&mode==4) hipLaunchKernelGGL((iso<64,4>),g,b,0,s,(const int8_t*)A,(const int8_t*)W,(const float*)SA,(const float*)SW,(uint16_t*)Out,M,N,K);
    if(bn==128&&mode==0) hipLaunchKernelGGL((iso<128,0>),g,b,0,s,(const int8_t*)A,(const int8_t*)W,(const float*)SA,(const float*)SW,(uint16_t*)Out,M,N,K);
    if(bn==128&&mode==1) hipLaunchKernelGGL((iso<128,1>),g,b,0,s,(const int8_t*)A,(const int8_t*)W,(const float*)SA,(const float*)SW,(uint16_t*)Out,M,N,K);
    if(bn==128&&mode==2) hipLaunchKernelGGL((iso<128,2>),g,b,0,s,(const int8_t*)A,(const int8_t*)W,(const float*)SA,(const float*)SW,(uint16_t*)Out,M,N,K);
    if(bn==128&&mode==3) hipLaunchKernelGGL((iso<128,3>),g,b,0,s,(const int8_t*)A,(const int8_t*)W,(const float*)SA,(const float*)SW,(uint16_t*)Out,M,N,K);
    if(bn==128&&mode==4) hipLaunchKernelGGL((iso<128,4>),g,b,0,s,(const int8_t*)A,(const int8_t*)W,(const float*)SA,(const float*)SW,(uint16_t*)Out,M,N,K);
}
'''

d = Path(tempfile.mkdtemp()); (d/"i.hip").write_text(SRC)
r = subprocess.run(["/opt/dtk/bin/hipcc", "-std=c++17", "-O3", "--offload-arch=gfx938", "-mcode-object-version=6", "-Wno-return-type-void-func", "-Rpass-analysis=kernel-resource-usage", "-shared", "-fPIC", str(d/"i.hip"), "-o", str(d/"i.so")], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
if r.returncode != 0: print(r.stdout); sys.exit(1)
for b in r.stdout.split("remark: Function Name: ")[1:]:
    fn = b.splitlines()[0].split()[0]
    v = re.search(r"VGPRs:\s*(\d+)", b).group(1)
    occ = re.search(r"Occupancy.*:\s*(\d+)", b).group(1)
    lds = re.search(r"LDS.*:\s*(\d+)", b).group(1)
    print(f"  {fn[:28]:28s} VGPR={v:3s} Occ={occ} LDS={lds}")

lib = ctypes.CDLL(str(d/"i.so")); lib.run_iso.argtypes = [ctypes.c_int, ctypes.c_int]+[ctypes.c_void_p]*5+[ctypes.c_int]*3+[ctypes.c_void_p]
st=torch.cuda.Stream()
a=torch.randint(-8,9,(30,1280),device="cuda",dtype=torch.int8); w=torch.randint(-8,9,(256,1280),device="cuda",dtype=torch.int8)
sa=torch.rand(30,device="cuda",dtype=torch.float32); sw=torch.rand(256,device="cuda",dtype=torch.float32); o=torch.empty((30,256),device="cuda",dtype=torch.bfloat16)
ref=((a.float()@w.float().t())*sa[:,None]*sw[None,:]).bfloat16()
for bn in (64, 128):
    with torch.cuda.stream(st): lib.run_iso(bn, 4, a.data_ptr(), w.data_ptr(), sa.data_ptr(), sw.data_ptr(), o.data_ptr(), 30, 256, 1280, st.cuda_stream)
    st.synchronize(); assert torch.equal(o, ref), f"FAIL mode4 bn={bn}"
print("Mode 4 (Direct-L1-A + dbl-buf W) Parity PASSED!")

def bg(fn, nc):
    st=torch.cuda.Stream()
    with torch.cuda.stream(st): fn(st)
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=st): fn(st)
    st.synchronize()
    with torch.cuda.stream(st):
        for _ in range(4): g.replay()
    ss=[torch.cuda.Event(enable_timing=True) for _ in range(25)]; ee=[torch.cuda.Event(enable_timing=True) for _ in range(25)]
    with torch.cuda.stream(st):
        for i in range(25): ss[i].record(st); g.replay(); ee[i].record(st)
    st.synchronize(); g.reset()
    return float(np.median([s.elapsed_time(e)*1000/nc for s,e in zip(ss,ee)]))

for lbl, n, k in [("WQ-B",32768,1280),("LMHead",129280,5120)]:
    nr = 1 if n*k>=64*1024*1024 else 2
    ws=[torch.randint(-8,9,(n,k),device="cuda",dtype=torch.int8) for _ in range(nr)]
    sws=[torch.ones(n,device="cuda",dtype=torch.float32) for _ in range(nr)]
    a=torch.randint(-8,9,(30,k),device="cuda",dtype=torch.int8); sa=torch.ones(30,device="cuda",dtype=torch.float32); o=torch.empty((30,n),device="cuda",dtype=torch.bfloat16)
    for bn in (64, 128):
        vals = [bg(lambda s,bn=bn,md=md: [lib.run_iso(bn,md,a.data_ptr(),w.data_ptr(),sa.data_ptr(),sw.data_ptr(),o.data_ptr(),30,n,k,s.cuda_stream) for w,sw in zip(ws,sws)], nr) for md in range(5)]
        print(f"{lbl:7s} BN={bn:3d}: M0(Roof+Out)={vals[0]:.2f} | M1(+A_LDS)={vals[1]:.2f} | M2(+W_wr)={vals[2]:.2f} | M3(Full)={vals[3]:.2f} | M4(L1_A+DblW)={vals[4]:.2f}")
    del ws, sws; torch.cuda.empty_cache()
