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
    float* __restrict__ XS, int row
) {
    const int m = blockIdx.x;
    const int g = blockIdx.y;
    const int tid = threadIdx.x;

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
    __shared__ float s_max[4];
    if ((tid & 63) == 0) s_max[tid >> 6] = wmax;
    __syncthreads();
    float amax = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
    amax = fmaxf(amax, 1e-10f);
    if (tid == 0) XS[row] = amax / 127.0f;
    const float inv = 127.0f / amax;

    u32x4 out_q;
    out_q[0] = static_cast<uint32_t>(quant4_pack(v0, inv));
    out_q[1] = static_cast<uint32_t>(quant4_pack(v1, inv));
    out_q[2] = static_cast<uint32_t>(quant4_pack(v2, inv));
    out_q[3] = static_cast<uint32_t>(quant4_pack(v3, inv));
    *reinterpret_cast<u32x4*>(XQ + static_cast<int64_t>(row) * 4096 + col) = out_q;
}

template <int M_TILES>
__device__ __forceinline__
void woa_scoped_k(
    const uint16_t* __restrict__ A,
    const int8_t* __restrict__ W,
    const float* __restrict__ SA,
    const float* __restrict__ SW,
    uint16_t* __restrict__ Out,
    int M, int G, int N_g, int K
) {
    constexpr int BM = M_TILES * 16, BN = 64, BLK_TH = 256;
    constexpr int W_ROWS_PER_ITER = 16, W_LOAD_ITERS = 4, A_LOAD_ITERS = (BM + 15) / 16;

    const int tid = threadIdx.x, wn = __builtin_hcu_readfirstlane(tid >> 6);
    const int lane = tid & 63, lane_id = lane & 15, kgrp = lane >> 4;
    const int cta_n0 = (blockIdx.x % 16) * BN, grp = blockIdx.x / 16, valid_m = min(BM, M);
    const int a_stride = G * K;
    const uint16_t* A_mg = A + static_cast<int64_t>(grp) * K;
    const int8_t* W_gn = W + (static_cast<int64_t>(grp) * N_g + cta_n0) * K;

    __shared__ struct {
        alignas(16) int8_t w[BN * 256];
        alignas(16) int8_t a[BM * 256];
    } s;

    i32x4 acc[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) acc[mt] = {0, 0, 0, 0};

    const int r_lane = tid >> 4, c_lane = tid & 15, c_half = c_lane >> 3, c_in_128 = c_lane & 7;
    const u32x4 rsrc_w = make_rsrc_bound(W_gn, static_cast<uint32_t>(BN) * K);
    __shared__ float input_scale[BM], quant_inv[BM];
    for (int row=wn;row<valid_m;row+=4) {
        uint16_t maximum=0;
        #pragma unroll
        for(int chunk=0;chunk<8;++chunk){
            u32x4 raw=reinterpret_cast<const u32x4*>(A_mg + int64_t(row)*a_stride)[chunk*64+lane];
            #pragma unroll
            for(int i=0;i<4;++i){
                unsigned lo=raw[i]&0x7fff, hi=(raw[i]>>16)&0x7fff;
                maximum=max((unsigned)maximum,max(lo,hi));
            }
        }
        float mx=wave_max_f32(bf16_u16_to_f32(maximum));
        if(!lane) {
            mx=fmaxf(mx,1e-10f);
            input_scale[row]=mx/127.f;
            quant_inv[row]=127.f/mx;
        }
    }
    __syncthreads();
    auto load_input = [&](int tile,int k) {
        int row=r_lane+tile*16;
        u32x4 codes={};
        if (row<valid_m) {
            const uint16_t* xp=A_mg + int64_t(row)*a_stride + k + c_lane*16;
            #pragma unroll
            for(int j=0;j<4;++j)
                codes[j]=quant4_pack(load_bf16x4_f32(xp+j*4),quant_inv[row]);
        }
        return codes;
    };
    const int row_k_step = W_ROWS_PER_ITER * K, a_row_step = W_ROWS_PER_ITER * a_stride;
    const int w_voff0 = r_lane * K + c_lane * 16, a_voff0 = r_lane * a_stride + c_lane * 16;
    const int lds_off0 = r_lane * 256 + c_half * 128 + (c_in_128 ^ (r_lane & 7)) * 16;
    const int row_lds_step = W_ROWS_PER_ITER * 256;
    const int a_rd_row0 = lane_id, w_rd_row0 = wn * 16 + lane_id, sub8 = (kgrp & 1) * 8;
    const int wr_flg = ((r_lane >> 3) ^ (r_lane & 1)) & 1;

    u32x4 ar[A_LOAD_ITERS], wr[W_LOAD_ITERS];
    #pragma unroll
    for (int i = 0; i < A_LOAD_ITERS; ++i)
        if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM)
            ar[i] = load_input(i,0);
    #pragma unroll
    for (int i = 0; i < W_LOAD_ITERS; ++i)
        wr[i] = bload_x4<true>(rsrc_w, i * row_k_step, w_voff0);
    wait_vmcnt<0>();
    #pragma unroll
    for (int i = 0; i < A_LOAD_ITERS; ++i)
        if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM)
            *reinterpret_cast<u32x4*>(&s.a[lds_off0 + i * row_lds_step]) = swap64_if(ar[i], wr_flg);
    #pragma unroll
    for (int i = 0; i < W_LOAD_ITERS; ++i)
        *reinterpret_cast<u32x4*>(&s.w[lds_off0 + i * row_lds_step]) = swap64_if(wr[i], wr_flg);
    __syncthreads();

    auto do_half = [&](int h_off) __attribute__((always_inline)) {
        i32x2 af[M_TILES][4];
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c_orig = (ks << 1) + (kgrp >> 1), base = rd_nobc_256(a_rd_row0, c_orig, sub8) + h_off;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                af[mt][ks] = *reinterpret_cast<const i32x2*>(&s.a[base + mt * 4096]);
        }
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            i32x2 wf[2];
            #pragma unroll
            for (int k0 = 0; k0 < 2; ++k0) {
                int c_orig = ((g * 2 + k0) << 1) + (kgrp >> 1), base = rd_nobc_256(w_rd_row0, c_orig, sub8) + h_off;
                wf[k0] = *reinterpret_cast<const i32x2*>(&s.w[base]);
            }
            #pragma unroll
            for (int k0 = 0; k0 < 2; ++k0)
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt)
                    acc[mt] = HCU_MMAC_I8(wf[k0], af[mt][g * 2 + k0], acc[mt]);
        }
    };

    const int num_k = K >> 8;
    for (int k_idx = 1; k_idx < num_k; ++k_idx) {
        int s_k = k_idx * 256;
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM)
                ar[i] = load_input(i,s_k);
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i)
            wr[i] = bload_x4<true>(rsrc_w, s_k + i * row_k_step, w_voff0);
        do_half(0);
        do_half(128);
        __syncthreads();
        wait_vmcnt<0>();
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM)
                *reinterpret_cast<u32x4*>(&s.a[lds_off0 + i * row_lds_step]) = swap64_if(ar[i], wr_flg);
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i)
            *reinterpret_cast<u32x4*>(&s.w[lds_off0 + i * row_lds_step]) = swap64_if(wr[i], wr_flg);
        __syncthreads();
    }
    do_half(0);
    do_half(128);

    __syncthreads();
    uint16_t* s_out = reinterpret_cast<uint16_t*>(s.w);
    uint16_t* Out_mg = Out + grp * N_g;
    const float* SW_gn = SW + grp * N_g + cta_n0;
    int ln = wn * 16 + lane_id;
    float sw_val = SW_gn[ln];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int m_local = mt * 16 + kgrp + r * 4;
            if (m_local < valid_m)
                s_out[m_local * BN + ln] = f32_to_bf16_u16((static_cast<float>(acc[mt][r]) * input_scale[m_local]) * sw_val);
        }
    __syncthreads();
    constexpr int TH_PER_ROW = BN / 8, ROWS_PER_STEP = BLK_TH / TH_PER_ROW;
    const int rb = tid / TH_PER_ROW, c8 = (tid % TH_PER_ROW) * 8;
    if (tid < ROWS_PER_STEP * TH_PER_ROW) {
        for (int r = rb; r < valid_m; r += ROWS_PER_STEP)
            *reinterpret_cast<u32x4*>(&Out_mg[static_cast<int64_t>(r) * (G * N_g) + cta_n0 + c8]) =
                *reinterpret_cast<const u32x4*>(&s_out[r * BN + c8]);
    }
}

template<int MT>
__global__ __launch_bounds__(256) void fused(const uint16_t* x, const int8_t* w, const float* sw,
    int8_t* aq, float* as, uint16_t* tmp, int8_t* zq, float* zs, int m) {
    woa_scoped_k<MT>(x, w, nullptr, sw, tmp, m, 8, 1024, 4096);
    cooperative_groups::this_grid().sync();
    // One block owns the entire token, including its quantization scale.
    if (blockIdx.x < m) {
        int row = blockIdx.x, tid = threadIdx.x;
        float maximum = 0.f;
        u32x4 fragments[4];
        #pragma unroll
        for (int i=0; i<4; ++i) {
            fragments[i] = reinterpret_cast<const u32x4*>(tmp + row*8192)[i*256 + tid];
            #pragma unroll
            for (int j=0; j<4; ++j) {
                uint32_t pair = fragments[i][j];
                maximum = fmaxf(maximum, fabsf(bf16_u16_to_f32(pair)));
                maximum = fmaxf(maximum, fabsf(bf16_u16_to_f32(pair >> 16)));
            }
        }
        maximum = wave_max_f32(maximum);
        __shared__ float wave[4];
        if ((tid & 63) == 0) wave[tid >> 6] = maximum;
        __syncthreads();
        maximum = fmaxf(fmaxf(wave[0],wave[1]), fmaxf(wave[2],wave[3]));
        if (!tid) zs[row] = maximum / 127.f;
        float inv = maximum == 0 ? 0 : 127.f / maximum;
        #pragma unroll
        for (int i=0; i<4; ++i) {
            uint64_t codes=0;
            #pragma unroll
            for(int j=0; j<4; ++j) {
                uint32_t pair=fragments[i][j];
                uint8_t lo=(uint8_t)(int8_t)nearbyintf(bf16_u16_to_f32(pair)*inv);
                uint8_t hi=(uint8_t)(int8_t)nearbyintf(bf16_u16_to_f32(pair>>16)*inv);
                codes |= uint64_t(lo | (uint16_t(hi)<<8)) << (j*16);
            }
            reinterpret_cast<uint64_t*>(zq+row*8192)[i*256+tid]=codes;
        }
    }
}

extern "C" int launch(void** args, hipStream_t stream) {
    int m = *static_cast<int*>(args[8]);
    return hipLaunchCooperativeKernel(m <= 16 ? (void*)fused<1> : m<=32 ? (void*)fused<2> : (void*)fused<3>, dim3(128), dim3(256), args, 0, stream);
}
