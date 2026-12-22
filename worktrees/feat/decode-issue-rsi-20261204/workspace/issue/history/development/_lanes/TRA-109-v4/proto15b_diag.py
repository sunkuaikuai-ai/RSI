#!/usr/bin/env python3
"""Quick 15s diagnostic:
1) Why M=12 (33.08us) -> M=30 (40.24us) on WQ-B & LMHead: test h4_2x2_64 at M=12 vs M=30, and test noOut vs coalesced LDS Out!
2) Also benchmark lightop.fuse_silu_mul_clamp_quant standalone on (24,4608) and (30,4608) inside HCU[6]!
"""
import ctypes, subprocess
from pathlib import Path
import numpy as np, torch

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
}

__device__ __forceinline__ int rd_nobc_256(int r, int c_orig, int sub8) {
    return r * 256 + (c_orig ^ (r & 7)) * 16 + (sub8 ^ ((((r >> 3) ^ (r & 1)) & 1) * 8));
}

// EPILOGUE: 0=scalar Out, 1=noOut, 2=coalesced LDS-staged uint64_t (4 bf16) Out
template <int M_TILES, int N_TILES, int WARPS_M, int WARPS_N, int EPILOGUE>
__global__ __launch_bounds__(WARPS_M * WARPS_N * 64, 1)
void diag_h4(
    const int8_t* __restrict__ A, const int8_t* __restrict__ W,
    const float* __restrict__ SA, const float* __restrict__ SW,
    uint16_t* __restrict__ Out, int M, int N, int K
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
    const int lane = tid & 63, lane_id = lane & 15, kgrp = lane >> 4;
    const int cta_n0 = blockIdx.x * BN;
    const int warp_m0 = wm * (M_TILES * 16);
    const int warp_n0 = cta_n0 + wn * (N_TILES * 16);
    const int total_k256 = K >> 8;

    __shared__ struct { alignas(16) int8_t buf[SHARED_BYTES]; } s;
    int8_t* s_buf = s.buf;

    i32x4 acc[M_TILES][N_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) acc[mt][nt] = {0, 0, 0, 0};

    const int r_lane = tid >> 4, c_lane = tid & 15, c_half = c_lane >> 3, c_in_128 = c_lane & 7;
    const int valid_n = min(BN, N - cta_n0);
    const u32x4 rsrc_w = make_rsrc_bound(W + static_cast<int64_t>(cta_n0) * K, static_cast<uint32_t>(valid_n) * K);
    const u32x4 rsrc_a = make_rsrc_bound(A, static_cast<uint32_t>(M) * K);

    const int row_k_step = W_ROWS_PER_ITER * K;
    const int w_voff0 = r_lane * K + c_lane * 16;
    const int lds_off0 = r_lane * 256 + c_half * 128 + (c_in_128 ^ (r_lane & 7)) * 16;
    const int row_lds_step = W_ROWS_PER_ITER * 256;
    const int a_rd_row0 = warp_m0 + lane_id, w_rd_row0 = wn * (N_TILES * 16) + lane_id;
    const int sub8 = (kgrp & 1) * 8;
    const int sub_flg = ((r_lane >> 3) ^ (r_lane & 1)) & 1;

    u32x4 ar[A_LOAD_ITERS], wr[W_LOAD_ITERS];
    i32x2 af[M_TILES][8];

    auto store_a_read_af = [&]() __attribute__((always_inline)) {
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
                for (int nt = 0; nt < N_TILES; ++nt)
                    acc[mt][nt] = HCU_MMAC_I8(wf[ks][nt], af[mt][a_base + ks], acc[mt][nt]);
    };

    if (total_k256 > 0) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, i * row_k_step, w_voff0);
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<false>(rsrc_w, i * row_k_step, w_voff0);
        wait_vmcnt<W_LOAD_ITERS>();
        store_a_read_af();
        store_w_barrier();
        for (int k_idx = 1; k_idx < total_k256; ++k_idx) {
            int s_k = k_idx * 256;
            #pragma unroll
            for (int i = 0; i < A_LOAD_ITERS; ++i) ar[i] = bload_x4<false>(rsrc_a, s_k + i * row_k_step, w_voff0);
            compute_half(0, 0); compute_half(128, 4);
            #pragma unroll
            for (int i = 0; i < W_LOAD_ITERS; ++i) wr[i] = bload_x4<false>(rsrc_w, s_k + i * row_k_step, w_voff0);
            __syncthreads(); wait_vmcnt<W_LOAD_ITERS>();
            store_a_read_af(); store_w_barrier();
        }
        compute_half(0, 0); compute_half(128, 4);
    }

    if constexpr (EPILOGUE == 1) {
        if (tid == -1) Out[0] = static_cast<uint16_t>(acc[0][0][0]);
    } else if constexpr (EPILOGUE == 2) {
        // Coalesced LDS-staged BF16 store: stage BF16 (2 bytes/elem -> 32*64*2 = 4096 B!) into s_buf, then 256 threads write 64-bit/128-bit coalesced!
        __syncthreads();
        uint16_t* s_out = reinterpret_cast<uint16_t*>(s_buf);
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            int ln = wn * (N_TILES * 16) + nt * 16 + lane_id;
            int n_col = cta_n0 + ln;
            float sw_val = (n_col < N) ? SW[n_col] : 0.0f;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int m_row = warp_m0 + mt * 16 + kgrp + r * 4;
                    if (m_row < M)
                        s_out[m_row * BN + ln] = f32_to_bf16_u16(static_cast<float>(acc[mt][nt][r]) * SA[m_row] * sw_val);
                }
        }
        __syncthreads();
        // 4 elems (64-bit) per thread: 64/4 = 16 threads per row -> 256/16 = 16 rows per step!
        const int row_base = tid >> 4;
        const int col4 = (tid & 15) << 2;
        for (int r = row_base; r < M; r += 16) {
            if (cta_n0 + col4 + 3 < N) {
                *reinterpret_cast<uint64_t*>(&Out[static_cast<int64_t>(r) * N + cta_n0 + col4]) =
                    *reinterpret_cast<const uint64_t*>(&s_out[r * BN + col4]);
            }
        }
    } else {
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            int n_col = warp_n0 + nt * 16 + lane_id;
            if (n_col < N) {
                float sw_val = SW[n_col];
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt)
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        int m_row = warp_m0 + mt * 16 + kgrp + r * 4;
                        if (m_row < M)
                            Out[static_cast<int64_t>(m_row) * N + n_col] = f32_to_bf16_u16(static_cast<float>(acc[mt][nt][r]) * SA[m_row] * sw_val);
                    }
            }
        }
    }
}

extern "C" {
void launch_epi0(hipStream_t st, const int8_t* A, const int8_t* W, const float* SA, const float* SW, uint16_t* O, int M, int N, int K) {
    diag_h4<1, 2, 2, 2, 0><<<(N + 63)/64, 256, 0, st>>>(A, W, SA, SW, O, M, N, K);
}
void launch_epi1(hipStream_t st, const int8_t* A, const int8_t* W, const float* SA, const float* SW, uint16_t* O, int M, int N, int K) {
    diag_h4<1, 2, 2, 2, 1><<<(N + 63)/64, 256, 0, st>>>(A, W, SA, SW, O, M, N, K);
}
void launch_epi2(hipStream_t st, const int8_t* A, const int8_t* W, const float* SA, const float* SW, uint16_t* O, int M, int N, int K) {
    diag_h4<1, 2, 2, 2, 2><<<(N + 63)/64, 256, 0, st>>>(A, W, SA, SW, O, M, N, K);
}
void launch_m16_epi0(hipStream_t st, const int8_t* A, const int8_t* W, const float* SA, const float* SW, uint16_t* O, int M, int N, int K) {
    diag_h4<1, 1, 1, 4, 0><<<(N + 63)/64, 256, 0, st>>>(A, W, SA, SW, O, M, N, K);
}
}
'''

def build():
    out = Path("/tmp/proto15b.so")
    Path("/tmp/proto15b.hip").write_text(HIP_SRC)
    subprocess.run([
        "/opt/dtk/bin/hipcc", "-std=c++17", "-O3", "-shared", "-fPIC",
        "--offload-arch=gfx938", "-mcode-object-version=6", "-D_GLIBCXX_USE_CXX11_ABI=1",
        "/tmp/proto15b.hip", "-o", str(out),
    ], check=True)
    lib = ctypes.CDLL(str(out))
    for sym in ["epi0", "epi1", "epi2", "m16_epi0"]:
        getattr(lib, "launch_" + sym).argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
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
    for M in [12, 30]:
        print(f"\n=== M={M} Epilogue & Tile Comparison ===")
        for label, n, k in [("WQ-B", 32768, 1280), ("SharedDown", 5120, 2304), ("LMHead", 129280, 5120)]:
            wb = n * k
            nr = 1 if wb >= 64 * 1024 * 1024 else max(2, (32 * 1024 * 1024 + wb - 1) // wb)
            ws = [torch.randint(-8, 9, (n, k), device="cuda", dtype=torch.int8) for _ in range(nr)]
            sws = [torch.ones((n,), device="cuda", dtype=torch.float32) * 0.01 for _ in range(nr)]
            a = torch.randint(-8, 9, (M, k), device="cuda", dtype=torch.int8)
            sa = torch.ones((M,), device="cuda", dtype=torch.float32) * 0.01
            out = torch.empty((M, n), device="cuda", dtype=torch.bfloat16)
            wps = [w.data_ptr() for w in ws]; swps = [s.data_ptr() for s in sws]
            ap, sap, op = a.data_ptr(), sa.data_ptr(), out.data_ptr()
            res = {}
            for sym in (["epi0", "epi1", "epi2", "m16_epi0"] if M <= 16 else ["epi0", "epi1", "epi2"]):
                fn = getattr(lib, "launch_" + sym)
                def r(fn=fn):
                    s = torch.cuda.current_stream().cuda_stream
                    for idx in range(nr): fn(s, ap, wps[idx], sap, swps[idx], op, M, n, k)
                res[sym] = bench_graph(r, nr, 4, 20)
            print(f"{label:10s}: " + " | ".join(f"{k}:{v:.2f}us" for k, v in res.items()), flush=True)
            del ws, sws, a, sa, out
            torch.cuda.empty_cache()

    # Measure lightop.fuse_silu_mul_clamp_quant if available
    try:
        import lightop
        print("\n=== lightop.fuse_silu_mul_clamp_quant ===")
        for M in [24, 30]:
            xs = [torch.randn((M, 4608), device="cuda", dtype=torch.bfloat16) for _ in range(40)]
            q = torch.empty((M, 2304), device="cuda", dtype=torch.int8)
            qs = torch.empty((M,), device="cuda", dtype=torch.float32)
            def r_lo():
                for x in xs: lightop.fuse_silu_mul_clamp_quant(x, q, qs, 10.0, 1.0, 0.0)
            t = bench_graph(r_lo, 40, 5, 25)
            print(f"lightop M={M}: {t:.2f} us/call ({t*40/1000:.3f} ms/40L)")
    except Exception as e:
        print("lightop unavailable:", e)

if __name__ == "__main__":
    main()
