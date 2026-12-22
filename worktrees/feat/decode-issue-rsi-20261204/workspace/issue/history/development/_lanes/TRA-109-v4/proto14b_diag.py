#!/usr/bin/env python3
"""Micro-ablation on HCU[6] at M=30:
1) Compare TRA-109-v3.1 baseline (hipBLASLt + Triton) in the SAME run!
2) Isolate Stage-1 ONLY vs Stage-1+Reduce on Q/KV-A, WO-B, SharedGateUp!
3) Isolate W-only load+LDS vs W+A+LDS (no MMAC) vs Full GEMM (with and without SLC, with BN=16/32/64/96/128)!
4) Test atomic_f32 reduction / single-CTA / wave-stagger / clock check!
"""
import ctypes, subprocess, sys
from pathlib import Path
import numpy as np, torch

DEV_ROOT = Path("/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/_lanes/TRA-109-v4/adapter-das")
sys.path.insert(0, str(DEV_ROOT))
from hcu_adapter.kernels.int8_small_m_triton import try_small_m_scaled_mm
from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm as try_lt_scaled_mm

HIP_SRC = r'''
#include <hip/hip_runtime.h>
#include <cstdint>

template <typename T, int N>
using vec_t = __attribute__((__vector_size__(N * sizeof(T)))) T;
using i32x2 = vec_t<int32_t, 2>;
using i32x4 = vec_t<int32_t, 4>;
using u32x4 = vec_t<uint32_t, 4>;

#define HCU_MMAC_I8(a, b, c) \
    __builtin_hcu_mmac_i32_16x16x32_i8_lit_clamp_lts((a), (b), (c), false, false, false)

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

__device__ __forceinline__ u32x4 swap64_if(u32x4 v, int flg) {
    return flg ? u32x4{v[2], v[3], v[0], v[1]} : v;
}

template <int REMAIN>
__device__ __forceinline__ void wait_vmcnt() {
    if constexpr (REMAIN == 0)      asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
    else if constexpr (REMAIN == 2) asm volatile("s_waitcnt vmcnt(2)\n\t" ::: "memory");
    else if constexpr (REMAIN == 4) asm volatile("s_waitcnt vmcnt(4)\n\t" ::: "memory");
    else if constexpr (REMAIN == 6) asm volatile("s_waitcnt vmcnt(6)\n\t" ::: "memory");
}

__device__ __forceinline__ int rd_nobc_256(int r, int c_orig, int sub8) {
    return r * 256 + (c_orig ^ (r & 7)) * 16 + (sub8 ^ ((((r >> 3) ^ (r & 1)) & 1) * 8));
}

// Pure weight streaming benchmark matching exact BN=64, 4W, 8-row-in-L1/SLC!
template <bool SLC>
__global__ __launch_bounds__(256, 1)
void pure_w_stream(const int8_t* __restrict__ W, uint16_t* __restrict__ Out, int N, int K, int GSK) {
    constexpr int BN = 64;
    int tid = threadIdx.x;
    int r_lane = tid >> 4;
    int c_lane = tid & 15;
    int cta_n0 = blockIdx.x * BN;
    int valid_n = min(BN, N - cta_n0);
    u32x4 rsrc_w = make_rsrc_bound(W + static_cast<int64_t>(cta_n0) * K, static_cast<uint32_t>(valid_n) * K);
    int total_k256 = K >> 8;
    int k_start = (blockIdx.y * total_k256) / GSK;
    int k_end = ((blockIdx.y + 1) * total_k256) / GSK;
    int row_k_step = 16 * K;
    int voff0 = r_lane * K + c_lane * 16;
    uint32_t acc = 0;
    for (int k = k_start; k < k_end; ++k) {
        int sk = k * 256;
        u32x4 wr0 = bload_x4<SLC>(rsrc_w, sk + 0 * row_k_step, voff0);
        u32x4 wr1 = bload_x4<SLC>(rsrc_w, sk + 1 * row_k_step, voff0);
        u32x4 wr2 = bload_x4<SLC>(rsrc_w, sk + 2 * row_k_step, voff0);
        u32x4 wr3 = bload_x4<SLC>(rsrc_w, sk + 3 * row_k_step, voff0);
        wait_vmcnt<0>();
        acc ^= wr0[0] ^ wr1[0] ^ wr2[0] ^ wr3[0];
    }
    if (acc == 0xDEADBEEFu) Out[tid] = 1;
}

// MODE: 0=Full, 1=SkipA_SkipMMAC (W->LDS->rd only), 2=SkipMMAC (W+A->LDS->rd only)
template <int M_TILES, int N_TILES, int WARPS_M, int WARPS_N, bool W_SLC, int MODE>
__global__ __launch_bounds__(WARPS_M * WARPS_N * 64, 1)
void ablate_h4(
    const int8_t* __restrict__ A, const int8_t* __restrict__ W,
    const float* __restrict__ SA, const float* __restrict__ SW,
    int32_t* __restrict__ Partial, uint16_t* __restrict__ Out,
    int M, int N, int K, int GSK
) {
    constexpr int BM = WARPS_M * M_TILES * 16;
    constexpr int BN = WARPS_N * N_TILES * 16;
    constexpr int BLK_TH = WARPS_M * WARPS_N * 64;
    constexpr int W_ROWS_PER_ITER = BLK_TH / 16;
    constexpr int W_LOAD_ITERS = BN / W_ROWS_PER_ITER;
    constexpr int A_LOAD_ITERS = BM / W_ROWS_PER_ITER;
    constexpr int SHARED_BYTES = (BN * 256 > BM * 256) ? (BN * 256) : (BM * 256);

    const int tid = threadIdx.x;
    const int wid = __builtin_hcu_readfirstlane(tid >> 6);
    const int wm = (WARPS_M == 1) ? 0 : (wid / WARPS_N);
    const int wn = (WARPS_M == 1) ? wid : (wid - wm * WARPS_N);
    const int lane = tid & 63;
    const int lane_id = lane & 15;
    const int kgrp = lane >> 4;
    const int gsk_id = blockIdx.y;
    const int cta_n0 = blockIdx.x * BN;
    const int warp_m0 = wm * (M_TILES * 16);
    const int warp_n0 = cta_n0 + wn * (N_TILES * 16);

    const int total_k256 = K >> 8;
    const int k_start = (gsk_id * total_k256) / GSK;
    const int k_end = ((gsk_id + 1) * total_k256) / GSK;

    __shared__ struct { alignas(16) int8_t buf[SHARED_BYTES]; } s;
    int8_t* s_buf = s.buf;

    i32x4 acc[M_TILES][N_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) acc[mt][nt] = {0, 0, 0, 0};

    const int r_lane = tid >> 4;
    const int c_lane = tid & 15;
    const int c_half = c_lane >> 3;
    const int c_in_128 = c_lane & 7;
    const int valid_n = min(BN, N - cta_n0);
    const u32x4 rsrc_w = make_rsrc_bound(W + static_cast<int64_t>(cta_n0) * K, static_cast<uint32_t>(valid_n) * K);
    const u32x4 rsrc_a = make_rsrc_bound(A, static_cast<uint32_t>(M) * K);

    const int row_k_step = W_ROWS_PER_ITER * K;
    const int w_voff0 = r_lane * K + c_lane * 16;
    const int lds_off0 = r_lane * 256 + c_half * 128 + (c_in_128 ^ (r_lane & 7)) * 16;
    const int row_lds_step = W_ROWS_PER_ITER * 256;
    const int a_rd_row0 = warp_m0 + lane_id;
    const int w_rd_row0 = wn * (N_TILES * 16) + lane_id;
    const int sub8 = (kgrp & 1) * 8;
    const int sub_flg = ((r_lane >> 3) ^ (r_lane & 1)) & 1;

    u32x4 ar[A_LOAD_ITERS];
    u32x4 wr[W_LOAD_ITERS];
    i32x2 af[M_TILES][8];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int q = 0; q < 8; ++q) af[mt][q] = {0, 0};

    auto store_a_read_af = [&]() __attribute__((always_inline)) {
        if constexpr (MODE != 1) {
            #pragma unroll
            for (int i = 0; i < A_LOAD_ITERS; ++i)
                *reinterpret_cast<u32x4*>(&s_buf[lds_off0 + i * row_lds_step]) = swap64_if(ar[i], sub_flg);
            __syncthreads();
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int c_orig = (ks << 1) + (kgrp >> 1);
                int base = rd_nobc_256(a_rd_row0, c_orig, sub8);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    af[mt][ks]     = *reinterpret_cast<const i32x2*>(&s_buf[base + mt * 4096]);
                    af[mt][4 + ks] = *reinterpret_cast<const i32x2*>(&s_buf[base + mt * 4096 + 128]);
                }
            }
            __syncthreads();
        }
    };
    auto store_w_barrier = [&]() __attribute__((always_inline)) {
        if constexpr (W_LOAD_ITERS == 4) {
            wait_vmcnt<2>();
            *reinterpret_cast<u32x4*>(&s_buf[lds_off0 + 0 * row_lds_step]) = swap64_if(wr[0], sub_flg);
            *reinterpret_cast<u32x4*>(&s_buf[lds_off0 + 1 * row_lds_step]) = swap64_if(wr[1], sub_flg);
            wait_vmcnt<0>();
            *reinterpret_cast<u32x4*>(&s_buf[lds_off0 + 2 * row_lds_step]) = swap64_if(wr[2], sub_flg);
            *reinterpret_cast<u32x4*>(&s_buf[lds_off0 + 3 * row_lds_step]) = swap64_if(wr[3], sub_flg);
        } else {
            wait_vmcnt<0>();
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i)
                *reinterpret_cast<u32x4*>(&s_buf[lds_off0 + i * row_lds_step]) = swap64_if(wr[i], sub_flg);
        }
        __syncthreads();
    };
    auto compute_half = [&](int h_off, int a_base) __attribute__((always_inline)) {
        i32x2 wf[4][N_TILES];
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c_orig = (ks << 1) + (kgrp >> 1);
            int base = rd_nobc_256(w_rd_row0, c_orig, sub8) + h_off;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt)
                wf[ks][nt] = *reinterpret_cast<const i32x2*>(&s_buf[base + nt * 4096]);
        }
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks)
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    if constexpr (MODE == 0)
                        acc[mt][nt] = HCU_MMAC_I8(wf[ks][nt], af[mt][a_base + ks], acc[mt][nt]);
                    else
                        acc[mt][nt][0] ^= wf[ks][nt][0] ^ af[mt][a_base + ks][0];
                }
    };

    if (k_start < k_end) {
        int s_k0 = k_start * 256;
        if constexpr (MODE != 1) {
            #pragma unroll
            for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, s_k0 + i * row_k_step, w_voff0);
        }
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, s_k0 + i * row_k_step, w_voff0);
        wait_vmcnt<W_LOAD_ITERS>();
        store_a_read_af();
        store_w_barrier();
        for (int k_idx = k_start + 1; k_idx < k_end; ++k_idx) {
            int s_k = k_idx * 256;
            if constexpr (MODE != 1) {
                #pragma unroll
                for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, s_k + i * row_k_step, w_voff0);
            }
            compute_half(0, 0);
            compute_half(128, 4);
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<W_SLC>(rsrc_w, s_k + i * row_k_step, w_voff0);
            __syncthreads();
            wait_vmcnt<W_LOAD_ITERS>();
            store_a_read_af();
            store_w_barrier();
        }
        compute_half(0, 0);
        compute_half(128, 4);
    }

    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        int n_col = warp_n0 + nt * 16 + lane_id;
        if (n_col < N) {
            float sw_val = (GSK == 1) ? SW[n_col] : 0.0f;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int m_row = warp_m0 + mt * 16 + kgrp + r * 4;
                    if (m_row < M) {
                        if (GSK == 1) Out[static_cast<int64_t>(m_row) * N + n_col] = f32_to_bf16_u16(static_cast<float>(acc[mt][nt][r]) * SA[m_row] * sw_val);
                        else Partial[(static_cast<int64_t>(gsk_id) * M + m_row) * N + n_col] = acc[mt][nt][r];
                    }
                }
        }
    }
}

template <int GSK>
__global__ __launch_bounds__(64)
void v22_reduce(const int32_t* __restrict__ Partial, const float* __restrict__ SA, const float* __restrict__ SW, uint16_t* __restrict__ Out, int M, int N) {
    int idx4 = (blockIdx.x * 64 + threadIdx.x) * 4;
    if (idx4 + 3 < M * N) {
        int m = idx4 / N, n = idx4 - m * N;
        i32x4 sum = {0, 0, 0, 0};
        #pragma unroll
        for (int g = 0; g < GSK; ++g) {
            i32x4 p = *reinterpret_cast<const i32x4*>(&Partial[(static_cast<int64_t>(g) * M + m) * N + n]);
            sum[0] += p[0]; sum[1] += p[1]; sum[2] += p[2]; sum[3] += p[3];
        }
        float sa_v = SA[m]; const float* swp = SW + n; uint16_t out4[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) out4[i] = f32_to_bf16_u16(static_cast<float>(sum[i]) * sa_v * swp[i]);
        *reinterpret_cast<uint64_t*>(&Out[idx4]) = *reinterpret_cast<const uint64_t*>(out4);
    }
}

extern "C" {
void launch_pw_s0(hipStream_t st, const int8_t* A, const int8_t* W, const float* SA, const float* SW, int32_t* P, uint16_t* O, int M, int N, int K, int GSK, int red) {
    (void)A;(void)SA;(void)SW;(void)P;(void)M;(void)red;
    dim3 g((N + 63) / 64, GSK, 1);
    pure_w_stream<false><<<g, 256, 0, st>>>(W, O, N, K, GSK);
}
void launch_pw_s1(hipStream_t st, const int8_t* A, const int8_t* W, const float* SA, const float* SW, int32_t* P, uint16_t* O, int M, int N, int K, int GSK, int red) {
    (void)A;(void)SA;(void)SW;(void)P;(void)M;(void)red;
    dim3 g((N + 63) / 64, GSK, 1);
    pure_w_stream<true><<<g, 256, 0, st>>>(W, O, N, K, GSK);
}
#define DEF_AB(TAG, MT, NT, WM, WN, SLC, MODE) \
void launch_##TAG(hipStream_t st, const int8_t* A, const int8_t* W, const float* SA, const float* SW, int32_t* P, uint16_t* O, int M, int N, int K, int GSK, int red) { \
    constexpr int BN = (WN) * (NT) * 16; \
    dim3 g((N + BN - 1) / BN, GSK, 1); \
    ablate_h4<MT, NT, WM, WN, SLC, MODE><<<g, (WM)*(WN)*64, 0, st>>>(A, W, SA, SW, P, O, M, N, K, GSK); \
    if (GSK > 1 && red) { \
        int blocks = ((M * N + 3) / 4 + 63) / 64; \
        if (GSK == 2) v22_reduce<2><<<blocks, 64, 0, st>>>(P, SA, SW, O, M, N); \
        else if (GSK == 3) v22_reduce<3><<<blocks, 64, 0, st>>>(P, SA, SW, O, M, N); \
        else if (GSK == 4) v22_reduce<4><<<blocks, 64, 0, st>>>(P, SA, SW, O, M, N); \
    } \
}
DEF_AB(full_s0,   1, 2, 2, 2, false, 0)
DEF_AB(nommac_s0, 1, 2, 2, 2, false, 2)
DEF_AB(noa_s0,    1, 2, 2, 2, false, 1)
DEF_AB(full_s1,   1, 2, 2, 2, true,  0)
}
'''

def build():
    out = Path("/tmp/proto14b.so")
    Path("/tmp/proto14b.hip").write_text(HIP_SRC)
    subprocess.run([
        "/opt/dtk/bin/hipcc", "-std=c++17", "-O3", "-shared", "-fPIC",
        "--offload-arch=gfx938", "-mcode-object-version=6", "-D_GLIBCXX_USE_CXX11_ABI=1",
        "/tmp/proto14b.hip", "-o", str(out),
    ], check=True)
    lib = ctypes.CDLL(str(out))
    for sym in ["pw_s0", "pw_s1", "full_s0", "nommac_s0", "noa_s0", "full_s1"]:
        getattr(lib, "launch_" + sym).argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
    return lib

def bench_graph(fn, n_calls, n_warmup=5, n_iters=25):
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st): fn()
    st.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=st): fn()
    st.synchronize()
    with torch.cuda.stream(st):
        for _ in range(n_warmup): g.replay()
    st.synchronize()
    ss = [torch.cuda.Event(enable_timing=True) for _ in range(n_iters)]
    ee = [torch.cuda.Event(enable_timing=True) for _ in range(n_iters)]
    with torch.cuda.stream(st):
        for i in range(n_iters): ss[i].record(st); g.replay(); ee[i].record(st)
    st.synchronize()
    med = float(np.median([s.elapsed_time(e) * 1000.0 / n_calls for s, e in zip(ss, ee)]))
    g.reset(); del g, ss, ee
    return med

def main():
    lib = build()
    M = 30
    partial = torch.empty((8, 64, 36864), device="cuda", dtype=torch.int32)
    for label, n, k, gsk in [
        ("Q/KV-A",       1792,   5120, 3),
        ("WQ-B",        32768,   1280, 1),
        ("WO-B",         5120,   8192, 3),
        ("SharedGateUp", 4608,   5120, 3),
        ("SharedDown",   5120,   2304, 1),
        ("LMHead",     129280,   5120, 1),
    ]:
        wb = n * k
        nr = 1 if wb >= 64 * 1024 * 1024 else max(2, (32 * 1024 * 1024 + wb - 1) // wb)
        ws = [torch.randint(-8, 9, (n, k), device="cuda", dtype=torch.int8) for _ in range(nr)]
        sws = [torch.ones((n,), device="cuda", dtype=torch.float32) * 0.01 for _ in range(nr)]
        a = torch.randint(-8, 9, (M, k), device="cuda", dtype=torch.int8)
        sa = torch.ones((M,), device="cuda", dtype=torch.float32) * 0.01
        out = torch.empty((M, n), device="cuda", dtype=torch.bfloat16)
        wps = [w.data_ptr() for w in ws]; swps = [s.data_ptr() for s in sws]
        ap, sap, pp, op = a.data_ptr(), sa.data_ptr(), partial.data_ptr(), out.data_ptr()

        # v3.1 baseline
        def run_v31():
            for idx in range(nr):
                if n >= 16384: try_small_m_scaled_mm(a, ws[idx], sa, sws[idx])
                else: try_lt_scaled_mm(a, ws[idx], sa, sws[idx], capture_group=0)
        t_v31 = bench_graph(run_v31, nr, 4, 20)

        vals = {}
        for tag, g, red in [
            ("pw_s0", gsk, 0), ("pw_s1", gsk, 0),
            ("noa_s0", gsk, 0), ("nommac_s0", gsk, 0),
            ("full_s0_nored", gsk, 0), ("full_s0", gsk, 1), ("full_s1", gsk, 1)
        ]:
            fn = getattr(lib, "launch_" + ("full_s0" if tag == "full_s0_nored" else tag))
            def r(fn=fn, g=g, red=red):
                s = torch.cuda.current_stream().cuda_stream
                for idx in range(nr): fn(s, ap, wps[idx], sap, swps[idx], pp, op, M, n, k, g, red)
            vals[tag] = bench_graph(r, nr, 4, 20)
        print(f"{label:12s} | v31:{t_v31:6.2f} | pw_s0:{vals['pw_s0']:6.2f} pw_s1:{vals['pw_s1']:6.2f} | noA:{vals['noa_s0']:6.2f} noMMAC:{vals['nommac_s0']:6.2f} stg1:{vals['full_s0_nored']:6.2f} full:{vals['full_s0']:6.2f} s1:{vals['full_s1']:6.2f}", flush=True)
        del ws, sws, a, sa, out
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
