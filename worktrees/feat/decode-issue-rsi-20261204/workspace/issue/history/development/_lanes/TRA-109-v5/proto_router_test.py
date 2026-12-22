#!/usr/bin/env python3
"""Prototype & benchmark native gfx938 HIP MFMA Router + stream priority under SharedGateUp contention."""
import ctypes
import subprocess
import tempfile
from importlib import import_module
import torch

LANE = "/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/_lanes/TRA-109-v5"

HIP_SRC = r"""
#include <hip/hip_runtime.h>
#include <cstdint>

template <typename T, int N>
using vec_t = __attribute__((__vector_size__(N * sizeof(T)))) T;
using u32x4 = vec_t<uint32_t, 4>;
using bf16x4 = vec_t<int16_t, 4>;
using f32x4 = vec_t<float, 4>;

#define HCU_MMAC_BF16(b, a, c) \
    __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts((b), (a), (c), false, false)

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

template <int REMAIN>
__device__ __forceinline__ void wait_vmcnt() {
    if constexpr (REMAIN == 0)      asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
    else if constexpr (REMAIN == 1) asm volatile("s_waitcnt vmcnt(1)\n\t" ::: "memory");
    else if constexpr (REMAIN == 2) asm volatile("s_waitcnt vmcnt(2)\n\t" ::: "memory");
    else if constexpr (REMAIN == 3) asm volatile("s_waitcnt vmcnt(3)\n\t" ::: "memory");
    else if constexpr (REMAIN == 4) asm volatile("s_waitcnt vmcnt(4)\n\t" ::: "memory");
    else asm volatile("s_waitcnt vmcnt(%0)\n\t" :: "i"(REMAIN) : "memory");
}

// Single-launch In-CTA Cooperative Split-K BF16->FP32 MFMA kernel.
// BM=16*M_TILES, BN=16*N_TILES, BK_ELEMS=128 (256 bytes per row!).
// 128 elements * 2 bytes = 256 bytes! Identical LDS bank-free geometry to INT8 256B!
// Each u32x4 load = 8 BF16 elements. 16 threads per row * 8 BF16 = 128 BF16 = 256 bytes!
// Each bf16x4 fragment = 4 BF16 = 8 bytes (i32x2).
// In BK=128 BF16: 8 K-steps of 16 BF16 each (k0..7)!
// With WARPS_K=4: each warp handles 2 K-steps of 16 = 32 BF16 (8 bf16x4 ops? No: 16 BF16 = 4 kgrps * 4 BF16, so 1 bf16x4 per 16-K!).
// Wait: 128 / 16 = 8 MFMAs of 16x16x16 per BK=128 tile! Across WARPS_K=4, each warp does 2 MFMAs (ks=0,1)!
// Across WARPS_K=8, each warp does 1 MFMA (ks=0)!
__device__ __forceinline__ int rd_nobc_256b(int r, int c_orig, int sub8) {
    return r * 256 + (c_orig ^ (r & 7)) * 16 + (sub8 ^ ((((r >> 3) ^ (r & 1)) & 1) * 8));
}

__device__ __forceinline__ u32x4 swap64_if(u32x4 v, int flg) {
    return flg ? u32x4{v[2], v[3], v[0], v[1]} : v;
}

template <int M_TILES, int N_TILES, int WARPS_K, bool W_SLC>
__global__ __launch_bounds__(WARPS_K * 64, 2)
void router_ck_bf16_kernel(
    const int16_t* __restrict__ A,
    const int16_t* __restrict__ W,
    float* __restrict__ Out,
    int M, int N, int K
) {
    constexpr int BM = M_TILES * 16;
    constexpr int BN = N_TILES * 16;
    constexpr int BLK_TH = WARPS_K * 64;
    constexpr int BK = 128; // BF16 elements = 256 bytes!
    constexpr int W_ROWS_PER_ITER = BLK_TH / 16;
    constexpr int W_LOAD_ITERS = (BN + W_ROWS_PER_ITER - 1) / W_ROWS_PER_ITER;
    constexpr int A_LOAD_ITERS = (BM + W_ROWS_PER_ITER - 1) / W_ROWS_PER_ITER;
    constexpr int KS_SUB = 8 / WARPS_K;

    const int tid = threadIdx.x;
    const int wk = __builtin_hcu_readfirstlane(tid >> 6);
    const int lane = tid & 63, lane_id = lane & 15, kgrp = lane >> 4;
    const int cta_n0 = blockIdx.x * BN;
    const int cta_m0 = blockIdx.y * BM;
    if (cta_m0 >= M || cta_n0 >= N) return;
    const int valid_m = min(BM, M - cta_m0);
    const int valid_n = min(BN, N - cta_n0);

    const int16_t* A_m = A + static_cast<int64_t>(cta_m0) * K;
    float* Out_m = Out + static_cast<int64_t>(cta_m0) * N;

    __shared__ struct {
        alignas(16) uint8_t w[2][BN * 256];
        alignas(16) uint8_t a[2][BM * 256];
    } s;

    f32x4 acc[M_TILES][N_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) acc[mt][nt] = {0.f, 0.f, 0.f, 0.f};

    const int r_lane = tid >> 4, c_lane = tid & 15, c_half = c_lane >> 3, c_in_128 = c_lane & 7;
    const u32x4 rsrc_w = make_rsrc_bound(W + static_cast<int64_t>(cta_n0) * K, static_cast<uint32_t>(valid_n) * K * 2);
    const u32x4 rsrc_a = make_rsrc_bound(A_m, static_cast<uint32_t>(valid_m) * K * 2);

    const int row_byte_step = W_ROWS_PER_ITER * K * 2;
    const int voff0 = r_lane * K * 2 + c_lane * 16;
    const int lds_off0 = r_lane * 256 + c_half * 128 + (c_in_128 ^ (r_lane & 7)) * 16;
    const int row_lds_step = W_ROWS_PER_ITER * 256;
    const int sub8 = (kgrp & 1) * 8;

    auto wr_lds_flg = [&](int i) __attribute__((always_inline)) -> int {
        int r = r_lane + i * W_ROWS_PER_ITER;
        return ((r >> 3) ^ (r & 1)) & 1;
    };
    auto wr_lds_off = [&](int i) __attribute__((always_inline)) -> int {
        if constexpr (W_ROWS_PER_ITER % 8 == 0) return lds_off0 + i * row_lds_step;
        int r = r_lane + i * W_ROWS_PER_ITER;
        return r * 256 + c_half * 128 + (c_in_128 ^ (r & 7)) * 16;
    };
    auto issue = [&](int k_idx, u32x4 (&ar)[A_LOAD_ITERS], u32x4 (&wr)[W_LOAD_ITERS]) __attribute__((always_inline)) {
        int s_bytes = k_idx * 256;
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM)
                ar[i] = bload_x4<false>(rsrc_a, s_bytes + i * row_byte_step, voff0);
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i)
            if (BN % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BN)
                wr[i] = bload_x4<W_SLC>(rsrc_w, s_bytes + i * row_byte_step, voff0);
    };
    auto store_buf = [&](int buf, const u32x4 (&ar)[A_LOAD_ITERS], const u32x4 (&wr)[W_LOAD_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i)
            if (BM % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BM)
                *reinterpret_cast<u32x4*>(&s.a[buf][wr_lds_off(i)]) = swap64_if(ar[i], wr_lds_flg(i));
        #pragma unroll
        for (int i = 0; i < W_LOAD_ITERS; ++i)
            if (BN % W_ROWS_PER_ITER == 0 || (r_lane + i * W_ROWS_PER_ITER) < BN)
                *reinterpret_cast<u32x4*>(&s.w[buf][wr_lds_off(i)]) = swap64_if(wr[i], wr_lds_flg(i));
    };
    auto compute = [&](int buf) __attribute__((always_inline)) {
        bf16x4 af[KS_SUB][M_TILES], wf[KS_SUB][N_TILES];
        #pragma unroll
        for (int ks = 0; ks < KS_SUB; ++ks) {
            int c_tot = wk * (KS_SUB << 1) + (ks << 1) + (kgrp >> 1);
            int half_off = (c_tot >> 3) * 128;
            int abase = rd_nobc_256b(lane_id, c_tot & 7, sub8) + half_off;
            int wbase = rd_nobc_256b(lane_id, c_tot & 7, sub8) + half_off;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                af[ks][mt] = *reinterpret_cast<const bf16x4*>(&s.a[buf][abase + mt * 4096]);
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt)
                wf[ks][nt] = *reinterpret_cast<const bf16x4*>(&s.w[buf][wbase + nt * 4096]);
        }
        #pragma unroll
        for (int ks = 0; ks < KS_SUB; ++ks)
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt)
                    acc[mt][nt] = HCU_MMAC_BF16(wf[ks][nt], af[ks][mt], acc[mt][nt]);
    };

    const int total_bk = K / BK;
    // Wait count must not exceed minimum loads issued by any active wave in the next iteration!
    constexpr int NEXT_MIN_WAIT = ((W_ROWS_PER_ITER > BN) || (W_ROWS_PER_ITER > BM)) ? 1 : (A_LOAD_ITERS + W_LOAD_ITERS);
    if (total_bk > 0) {
        u32x4 ar0[A_LOAD_ITERS], wr0[W_LOAD_ITERS], ar1[A_LOAD_ITERS], wr1[W_LOAD_ITERS];
        issue(0, ar0, wr0);
        if (total_bk > 1) { issue(1, ar1, wr1); wait_vmcnt<NEXT_MIN_WAIT>(); }
        else wait_vmcnt<0>();
        store_buf(0, ar0, wr0);
        __syncthreads();
        int k = 0;
        for (; k + 3 < total_bk; k += 2) {
            issue(k + 2, ar0, wr0); compute(0); wait_vmcnt<NEXT_MIN_WAIT>();
            store_buf(1, ar1, wr1); __syncthreads();
            issue(k + 3, ar1, wr1); compute(1); wait_vmcnt<NEXT_MIN_WAIT>();
            store_buf(0, ar0, wr0); __syncthreads();
        }
        if (k + 1 < total_bk) {
            if (k + 2 < total_bk) issue(k + 2, ar0, wr0);
            compute(0);
            if (k + 2 < total_bk) wait_vmcnt<NEXT_MIN_WAIT>(); else wait_vmcnt<0>();
            store_buf(1, ar1, wr1); __syncthreads();
            compute(1);
            if (k + 2 < total_bk) { wait_vmcnt<0>(); store_buf(0, ar0, wr0); __syncthreads(); compute(0); }
        } else {
            compute(0);
        }
    }

    // Reduce acc across WARPS_K in LDS (in 16-row slices so it fits inside s.w)
    float* s_red = reinterpret_cast<float*>(&s.w[0][0]);
    constexpr int SLICE_ROWS = 16;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        __syncthreads();
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            int ln = nt * 16 + lane_id;
            int mr = kgrp;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                s_red[(wk * SLICE_ROWS + mr + r * 4) * BN + ln] = acc[mt][nt][r];
            }
        }
        __syncthreads();
        for (int idx = tid; idx < SLICE_ROWS * BN; idx += BLK_TH) {
            int mr = idx / BN;
            int ln = idx - mr * BN;
            int m_local = mt * 16 + mr;
            if (m_local < valid_m && (cta_n0 + ln) < N) {
                float tot = 0.0f;
                #pragma unroll
                for (int w = 0; w < WARPS_K; ++w) tot += s_red[(w * SLICE_ROWS + mr) * BN + ln];
                Out_m[static_cast<int64_t>(m_local) * N + cta_n0 + ln] = tot;
            }
        }
    }
}

extern "C" int run_router(hipStream_t s, int kid, const void* A, const void* W, void* Out, int M, int N, int K) {
    if (kid == 0) { // BM=16, BN=16, WARPS_K=4 -> 24 CTAs for M<=16, 48 for M<=32
        dim3 grid((N + 15) / 16, (M + 15) / 16);
        hipLaunchKernelGGL((router_ck_bf16_kernel<1, 1, 4, true>), grid, dim3(256), 0, s,
                           (const int16_t*)A, (const int16_t*)W, (float*)Out, M, N, K);
    } else if (kid == 1) { // BM=32, BN=16, WARPS_K=4 -> 24 CTAs for M<=32
        dim3 grid((N + 15) / 16, (M + 31) / 32);
        hipLaunchKernelGGL((router_ck_bf16_kernel<2, 1, 4, true>), grid, dim3(256), 0, s,
                           (const int16_t*)A, (const int16_t*)W, (float*)Out, M, N, K);
    } else if (kid == 2) { // BM=16, BN=16, WARPS_K=8 -> 24/48 CTAs, 512 threads!
        dim3 grid((N + 15) / 16, (M + 15) / 16);
        hipLaunchKernelGGL((router_ck_bf16_kernel<1, 1, 8, true>), grid, dim3(512), 0, s,
                           (const int16_t*)A, (const int16_t*)W, (float*)Out, M, N, K);
    } else if (kid == 3) { // BM=32, BN=16, WARPS_K=8 -> 24 CTAs, 512 threads!
        dim3 grid((N + 15) / 16, (M + 31) / 32);
        hipLaunchKernelGGL((router_ck_bf16_kernel<2, 1, 8, true>), grid, dim3(512), 0, s,
                           (const int16_t*)A, (const int16_t*)W, (float*)Out, M, N, K);
    } else if (kid == 4) { // BM=16, BN=32, WARPS_K=4 -> 12 CTAs
        dim3 grid((N + 31) / 32, (M + 15) / 16);
        hipLaunchKernelGGL((router_ck_bf16_kernel<1, 2, 4, true>), grid, dim3(256), 0, s,
                           (const int16_t*)A, (const int16_t*)W, (float*)Out, M, N, K);
    }
    return 0;
}
"""

def main():
    with tempfile.TemporaryDirectory() as d:
        src = d + "/r.hip"
        so = d + "/r.so"
        open(src, "w").write(HIP_SRC)
        p = subprocess.run(["/opt/dtk/bin/hipcc", "-std=c++17", "-O3", "-shared", "-fPIC",
                            "--offload-arch=gfx938", "-mcode-object-version=6",
                            "-Rpass-analysis=kernel-resource-usage", src, "-o", so],
                           capture_output=True, text=True)
        print("Compile rc:", p.returncode)
        print(p.stderr)
        lib = ctypes.CDLL(so)
        lib.run_router.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.run_router.restype = ctypes.c_int

        # Check parity
        for kid in range(5):
            for m in [1, 6, 18, 24, 30, 48]:
                a = torch.randn((m, 5120), dtype=torch.bfloat16, device="cuda")
                w = torch.randn((384, 5120), dtype=torch.bfloat16, device="cuda")
                out = torch.empty((m, 384), dtype=torch.float32, device="cuda")
                lib.run_router(torch.cuda.current_stream().cuda_stream, kid, a.data_ptr(), w.data_ptr(), out.data_ptr(), m, 384, 5120)
                ref = torch.mm(a.float(), w.float().t())
                err = (out - ref).abs().max().item()
                assert err < 1e-2, f"kid={kid} M={m} err={err}"
            print(f"kid={kid} parity PASS! (last M=48 err={err:.2e})")

        # Benchmark Solo & Concurrent across kids and stream priorities!
        import sys
        sys.path.insert(0, LANE + "/adapter-das")
        from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm
        lightop_fuse = import_module("lightop").fuse_silu_mul_clamp_quant

        r_ws = [torch.randn((384, 5120), dtype=torch.bfloat16, device="cuda") for _ in range(8)]
        ws_up = [torch.randint(-64, 64, (4608, 5120), dtype=torch.int8, device="cuda") for _ in range(4)]
        sw_up = torch.ones((4608, 1), dtype=torch.float32, device="cuda")
        ws_dn = [torch.randint(-64, 64, (5120, 2304), dtype=torch.int8, device="cuda") for _ in range(4)]
        sw_dn = torch.ones((5120, 1), dtype=torch.float32, device="cuda")

        aux_stream = torch.cuda.Stream(priority=0)
        main_p0 = torch.cuda.Stream(priority=0)
        main_p1 = torch.cuda.Stream(priority=-1)

        for m in [18, 24, 30]:
            a_r = torch.randn((m, 5120), dtype=torch.bfloat16, device="cuda")
            y_r = torch.empty((m, 384), dtype=torch.float32, device="cuda")
            a_mlp = torch.randint(-64, 64, (m, 5120), dtype=torch.int8, device="cuda")
            sa_mlp = torch.ones((m, 1), dtype=torch.float32, device="cuda")
            q_act = torch.empty((m, 2304), dtype=torch.int8, device="cuda")
            qs_act = torch.empty((m, 1), dtype=torch.float32, device="cuda")

            with torch.cuda.stream(aux_stream):
                for _ in range(3):
                    up = try_scaled_mm(a_mlp, ws_up[0], sa_mlp, sw_up)
                    lightop_fuse(up, 10.0, output=q_act, scales=qs_act)
                    _ = try_scaled_mm(q_act, ws_dn[0], qs_act, sw_dn)
            torch.cuda.synchronize()

            g_aux_head = torch.cuda.CUDAGraph()
            with torch.cuda.stream(aux_stream):
                with torch.cuda.graph(g_aux_head, stream=aux_stream):
                    for l in range(40):
                        idx = l % 4
                        up = try_scaled_mm(a_mlp, ws_up[idx], sa_mlp, sw_up)
                        lightop_fuse(up, 10.0, output=q_act, scales=qs_act)
                        _ = try_scaled_mm(q_act, ws_dn[idx], qs_act, sw_dn)
            g_aux160 = torch.cuda.CUDAGraph()
            with torch.cuda.stream(aux_stream):
                with torch.cuda.graph(g_aux160, stream=aux_stream):
                    for l in range(160):
                        idx = l % 4
                        up = try_scaled_mm(a_mlp, ws_up[idx], sa_mlp, sw_up)
                        lightop_fuse(up, 10.0, output=q_act, scales=qs_act)
                        _ = try_scaled_mm(q_act, ws_dn[idx], qs_act, sw_dn)
            torch.cuda.synchronize()

            for kid in [0, 1, 2, 3]:
                for prio_name, ms in [("p0", main_p0), ("p-1", main_p1)]:
                    g_r = torch.cuda.CUDAGraph()
                    with torch.cuda.stream(ms):
                        s_ptr = ms.cuda_stream
                        with torch.cuda.graph(g_r, stream=ms):
                            for l in range(40):
                                lib.run_router(s_ptr, kid, a_r.data_ptr(), r_ws[l % 8].data_ptr(), y_r.data_ptr(), m, 384, 5120)
                    torch.cuda.synchronize()

                    # Solo
                    es, ee = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    ts = []
                    for _ in range(10):
                        with torch.cuda.stream(ms):
                            es.record(ms); g_r.replay(); ee.record(ms)
                        torch.cuda.synchronize()
                        ts.append(es.elapsed_time(ee))
                    ts.sort()
                    solo = ts[5]

                    # Conc
                    ev_t0 = torch.cuda.Event(enable_timing=True)
                    ev_act = torch.cuda.Event(enable_timing=True)
                    ev_done = torch.cuda.Event(enable_timing=True)
                    rs = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
                    re = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
                    samples = []
                    for _ in range(8):
                        torch.cuda.synchronize()
                        with torch.cuda.stream(ms): ev_t0.record(ms)
                        with torch.cuda.stream(aux_stream):
                            aux_stream.wait_event(ev_t0)
                            g_aux_head.replay()
                            ev_act.record(aux_stream)
                            g_aux160.replay()
                            ev_done.record(aux_stream)
                        with torch.cuda.stream(ms):
                            ms.wait_event(ev_act)
                            for k in range(5):
                                rs[k].record(ms); g_r.replay(); re[k].record(ms)
                            ms.wait_event(ev_done)
                        torch.cuda.synchronize()
                        r_avg = sum(rs[k].elapsed_time(re[k]) for k in range(5)) / 5.0
                        aux_c = ev_act.elapsed_time(ev_done)
                        samples.append((r_avg, aux_c))
                    samples.sort(key=lambda x: x[0])
                    rc, ac = samples[4]
                    print(f"M={m} kid={kid} {prio_name:3s} | Solo={solo:.3f}ms ({solo*1000/40:.2f}us) | Conc={rc:.3f}ms ({rc*1000/40:.2f}us) | AuxConc160={ac:.3f}ms")

if __name__ == "__main__":
    main()
