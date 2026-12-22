#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPGuard.h>
#include <cstdint>
#include <cmath>

using bhalf_t = __hip_bfloat16;
template <typename T, int N>
using vec_t = __attribute__((__vector_size__(N * sizeof(T)))) T;
using i32x4 = vec_t<int32_t, 4>;
using u32x4 = vec_t<uint32_t, 4>;
using u32x2 = vec_t<uint32_t, 2>;
using f32x4 = vec_t<float, 4>;
using i8x8  = vec_t<int8_t, 8>;
using u16x8 = vec_t<uint16_t, 8>;

__device__ __forceinline__ u32x4 make_rsrc_u(const void* ptr) {
    uint64_t p = reinterpret_cast<uint64_t>(ptr);
    u32x4 r;
    r[0] = __builtin_hcu_readfirstlane(static_cast<uint32_t>(p));
    r[1] = __builtin_hcu_readfirstlane(static_cast<uint32_t>(p >> 32)) + 0x00800000u;
    r[2] = 0x80000000u;
    r[3] = 0x00020000u;
    return r;
}
template <bool SLC>
__device__ __forceinline__ void bload_x4(u32x4& dst, u32x4 rsrc, int s_off, int v_off) {
    if constexpr (SLC) asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0 slc\n" : "=v"(dst) : "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
    else               asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0\n"     : "=v"(dst) : "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
}
template <bool SLC>
__device__ __forceinline__ void bstore_x4(u32x4 val, u32x4 rsrc, int s_off, int v_off) {
    if constexpr (SLC) asm volatile("buffer_store_dwordx4 %0, %1, %2, %3 offen offset:0 slc\n" : : "v"(val), "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
    else               asm volatile("buffer_store_dwordx4 %0, %1, %2, %3 offen offset:0\n"     : : "v"(val), "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
}
template <bool SLC>
__device__ __forceinline__ void bstore_x2(u32x2 val, u32x4 rsrc, int s_off, int v_off) {
    if constexpr (SLC) asm volatile("buffer_store_dwordx2 %0, %1, %2, %3 offen offset:0 slc\n" : : "v"(val), "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
    else               asm volatile("buffer_store_dwordx2 %0, %1, %2, %3 offen offset:0\n"     : : "v"(val), "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
}
__device__ __forceinline__ void bload_x1_lds(void* lds_ptr, u32x4 rsrc, int s_off, int v_off) {
    int m0_val = __builtin_hcu_readfirstlane(static_cast<int>(reinterpret_cast<uintptr_t>(lds_ptr)));
    asm volatile("s_mov_b32 m0, %0\n\t" "buffer_load_dword %1, %2, %3 offen offset:0 lds\n" : : "s"(m0_val), "v"(v_off), "s"(rsrc), "s"(s_off) : "memory");
}
#define WVM(X) do { __builtin_hcu_sched_barrier(0); asm volatile("s_waitcnt vmcnt(" #X ")\n\t" ::: "memory"); __builtin_hcu_sched_barrier(0); } while(0)
#define WLGKM(X) do { __builtin_hcu_sched_barrier(0); asm volatile("s_waitcnt lgkmcnt(" #X ")\n\t" ::: "memory"); __builtin_hcu_sched_barrier(0); } while(0)

__device__ __forceinline__ void unpack_mmac(const u32x4& a_raw, const u32x4& b_raw, i32x4& c0, i32x4& c1) {
    union { uint32_t u[2]; i8x8 v; } av0, av1, bv;
    av0.u[0] = a_raw[0]; av0.u[1] = a_raw[1]; av1.u[0] = a_raw[2]; av1.u[1] = a_raw[3];
    { uint32_t pv = b_raw[0]; bv.u[0] = pv & 0xf0f0f0f0u; bv.u[1] = (pv << 4) & 0xf0f0f0f0u; c0 = __builtin_hcu_mmac_i32_16x16x32_i8(av0.v, bv.v, c0); }
    { uint32_t pv = b_raw[1]; bv.u[0] = pv & 0xf0f0f0f0u; bv.u[1] = (pv << 4) & 0xf0f0f0f0u; c0 = __builtin_hcu_mmac_i32_16x16x32_i8(av1.v, bv.v, c0); }
    { uint32_t pv = b_raw[2]; bv.u[0] = pv & 0xf0f0f0f0u; bv.u[1] = (pv << 4) & 0xf0f0f0f0u; c1 = __builtin_hcu_mmac_i32_16x16x32_i8(av0.v, bv.v, c1); }
    { uint32_t pv = b_raw[3]; bv.u[0] = pv & 0xf0f0f0f0u; bv.u[1] = (pv << 4) & 0xf0f0f0f0u; c1 = __builtin_hcu_mmac_i32_16x16x32_i8(av1.v, bv.v, c1); }
}
__device__ __forceinline__ float bf16_round_f32(float x) { uint16_t b; asm volatile("v_cvt_bf16_f32 %0, %1\n\t" : "=v"(b) : "v"(x)); return __uint_as_float(static_cast<uint32_t>(b) << 16); }
__device__ __forceinline__ uint16_t f32_to_bf16_u16(float x) { uint16_t b; asm volatile("v_cvt_bf16_f32 %0, %1\n\t" : "=v"(b) : "v"(x)); return b; }
__device__ __forceinline__ float bf16_u16_to_f32(uint16_t b) { return __uint_as_float(static_cast<uint32_t>(b) << 16); }
__device__ __forceinline__ float rne_f32(float x) { float r; asm volatile("v_rndne_f32 %0, %1\n\t" : "=v"(r) : "v"(x)); return r; }
__device__ __forceinline__ uint16_t clamped_silu_mul_bf16_u16(float gate_f32, float up_f32, float limit) {
    float g = fminf(bf16_round_f32(gate_f32), limit);
    float u = fminf(fmaxf(bf16_round_f32(up_f32), -limit), limit);
    float act = bf16_round_f32(__fdiv_rn(g, 1.0f + __builtin_amdgcn_exp2f(-g * 1.4426950408889634f)));
    return f32_to_bf16_u16(act * u);
}

// ADAPTIVE BM16/32, 8W, N_LOOP=2 FUSED W13+SiLU-Clamp+amax (9 blocks/expert, 1x A-load/warp, ~72 VGPRs!)
__global__ void __launch_bounds__(512, 2)
fad32_8w_silu_kernel(
    const int8_t* __restrict__ input,
    const int8_t* __restrict__ qweight,
    bhalf_t* __restrict__ ws_act,
    const float* __restrict__ input_scale,
    const float* __restrict__ weight_scale,
    const int32_t* __restrict__ masked_m,
    uint32_t* __restrict__ row_amax_u32,
    uint32_t size_m, uint32_t size_n, uint32_t size_k, uint32_t experts, float clamp_limit)
{
    constexpr int BM = 32, WARPS = 8, BLOCK_N = 256;
    const int tid = threadIdx.x;
    int warp_id = __builtin_hcu_readfirstlane(tid >> 6);
    int lane_id = tid & 63;
    int row_id  = lane_id & 15;
    int col_id  = lane_id >> 4;
    const int gw = warp_id & 3;
    const int st_w = warp_id >> 2;

    const int n_half     = static_cast<int>(size_n) >> 1;
    const int n_blocks   = n_half / BLOCK_N; // 9
    const int k_steps    = static_cast<int>(size_k) >> 6;
    const int k_stride_b = 32 * static_cast<int>(size_n);
    const int n_stride_b = n_half * 32;

    __shared__ alignas(16) int8_t s_a_lds[2][BM * 128];
    __shared__ int s_masked_m[256];
    __shared__ int s_prefix[257];
    __shared__ float s_amax[32][8];

    if (tid < static_cast<int>(experts)) s_masked_m[tid] = masked_m[tid];
    __syncthreads();
    if (experts <= 64) {
        if (tid < 64) {
            int vm = (tid < static_cast<int>(experts)) ? s_masked_m[tid] : 0;
            int val = (vm > 0) ? (((vm + 31) / 32) * n_blocks) : 0;
            int incl = val;
            #pragma unroll
            for (int d = 1; d < 64; d <<= 1) { int n = __shfl_up(incl, d, 64); if (tid >= d) incl += n; }
            if (tid < static_cast<int>(experts)) s_prefix[tid] = incl - val;
            if (tid == static_cast<int>(experts) - 1) s_prefix[experts] = incl;
        }
    } else if (tid == 0) {
        int acc = 0;
        for (int e = 0; e < static_cast<int>(experts); ++e) {
            s_prefix[e] = acc;
            int vm = s_masked_m[e];
            acc += (vm > 0) ? (((vm + 31) / 32) * n_blocks) : 0;
        }
        s_prefix[experts] = acc;
    }
    __syncthreads();
    const int total_tasks = __builtin_hcu_readfirstlane(s_prefix[experts]);

    int scan_e = 0;
    const int v_off_b = warp_id * 1024 + row_id * 16 + col_id * 256;

    for (int task = blockIdx.x; task < total_tasks; task += gridDim.x) {
        while (scan_e + 1 < static_cast<int>(experts) && s_prefix[scan_e + 1] <= task) scan_e++;
        int expert_id = __builtin_hcu_readfirstlane(scan_e);
        int valid_m   = __builtin_hcu_readfirstlane(s_masked_m[expert_id]);
        int local_tile = task - s_prefix[expert_id];
        int block_in_expert = __builtin_hcu_readfirstlane(local_tile / n_blocks);
        int bidy = __builtin_hcu_readfirstlane(local_tile - block_in_expert * n_blocks);
        int block_m_base = block_in_expert * BM;
        const int active_rows = min(BM, valid_m - block_m_base);

        const u32x4 rsrc_a = make_rsrc_u(input + static_cast<uint64_t>(expert_id) * size_m * size_k);
        const uint64_t ep_col = static_cast<uint64_t>(bidy) * BLOCK_N;
        const uint64_t b_base = (static_cast<uint64_t>(size_n) * (size_k >> 1)) * expert_id + ep_col * 32;
        const u32x4 rsrc_b = make_rsrc_u(qweight + b_base);

        i32x4 C00 = {0,0,0,0}, C10 = {0,0,0,0}, C01 = {0,0,0,0}, C11 = {0,0,0,0};
        i32x4 D00 = {0,0,0,0}, D10 = {0,0,0,0}, D01 = {0,0,0,0}, D11 = {0,0,0,0};
        const int has_mt1 = __builtin_hcu_readfirstlane((valid_m > block_m_base + 16) ? 1 : 0);

        int r0 = block_m_base + gw * 4 + col_id;
        int r1 = block_m_base + 16 + gw * 4 + col_id;
        int v_off_a0 = ((r0 < valid_m) ? r0 : block_m_base) * static_cast<int>(size_k) + row_id * 4;
        int v_off_a1 = ((r1 < valid_m) ? r1 : block_m_base) * static_cast<int>(size_k) + row_id * 4;

        u32x4 a_reg, b00, b01, b10, b11;
        int a_off = 0, b_off = 0;
        const int k_128 = k_steps >> 1;
        auto load_b = [&](u32x4& x0, u32x4& x1) __attribute__((always_inline)) {
            bload_x4<true>(x0, rsrc_b, b_off, v_off_b);
            bload_x4<true>(x1, rsrc_b, b_off + n_stride_b, v_off_b);
            b_off += k_stride_b;
        };

        if (!has_mt1) {
            bload_x1_lds(&s_a_lds[0][st_w * 2048 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a0); a_off += 128;
            load_b(b00, b01); load_b(b10, b11);
            WVM(4); __syncthreads();
            auto do_k1 = [&](int cb, int nb, bool pn) __attribute__((always_inline)) {
                a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][row_id * 64 + col_id * 16]);
                if (pn) { bload_x1_lds(&s_a_lds[nb][st_w * 2048 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a0); a_off += 128; WVM(3); } else { WVM(2); }
                WLGKM(0); unpack_mmac(a_reg, b00, C00, C10); unpack_mmac(a_reg, b01, C01, C11);
                a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][2048 + row_id * 64 + col_id * 16]);
                if (pn) { load_b(b00, b01); WVM(3); } else { WVM(0); }
                WLGKM(0); unpack_mmac(a_reg, b10, C00, C10); unpack_mmac(a_reg, b11, C01, C11);
                if (pn) { load_b(b10, b11); WVM(4); __syncthreads(); }
            };
            #pragma unroll 1
            for (int k = 0; k < k_128 - 2; k += 2) { do_k1(0, 1, true); do_k1(1, 0, true); }
            do_k1(0, 1, true); do_k1(1, 0, false);
        } else {
            bload_x1_lds(&s_a_lds[0][st_w * 2048 + gw * 256],        rsrc_a, a_off + st_w * 64, v_off_a0);
            bload_x1_lds(&s_a_lds[0][st_w * 2048 + 1024 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a1); a_off += 128;
            load_b(b00, b01); load_b(b10, b11);
            WVM(4); __syncthreads();
            auto do_k2 = [&](int cb, int nb, bool pn) __attribute__((always_inline)) {
                a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][row_id * 64 + col_id * 16]);
                if (pn) {
                    bload_x1_lds(&s_a_lds[nb][st_w * 2048 + gw * 256],        rsrc_a, a_off + st_w * 64, v_off_a0);
                    bload_x1_lds(&s_a_lds[nb][st_w * 2048 + 1024 + gw * 256], rsrc_a, a_off + st_w * 64, v_off_a1);
                    a_off += 128; WVM(4);
                } else { WVM(2); }
                WLGKM(0); unpack_mmac(a_reg, b00, C00, C10); unpack_mmac(a_reg, b01, C01, C11);
                a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][1024 + row_id * 64 + col_id * 16]);
                WLGKM(0); unpack_mmac(a_reg, b00, D00, D10); unpack_mmac(a_reg, b01, D01, D11);
                a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][2048 + row_id * 64 + col_id * 16]);
                if (pn) { load_b(b00, b01); WVM(4); } else { WVM(0); }
                WLGKM(0); unpack_mmac(a_reg, b10, C00, C10); unpack_mmac(a_reg, b11, C01, C11);
                a_reg = *reinterpret_cast<const u32x4*>(&s_a_lds[cb][3072 + row_id * 64 + col_id * 16]);
                WLGKM(0); unpack_mmac(a_reg, b10, D00, D10); unpack_mmac(a_reg, b11, D01, D11);
                if (pn) { load_b(b10, b11); WVM(4); __syncthreads(); }
            };
            #pragma unroll 1
            for (int k = 0; k < k_128 - 2; k += 2) { do_k2(0, 1, true); do_k2(1, 0, true); }
            do_k2(0, 1, true); do_k2(1, 0, false);
        }

        asm volatile("" : "+v"(row_id), "+v"(col_id), "+v"(lane_id),
                          "+s"(expert_id), "+s"(bidy), "+s"(block_m_base), "+s"(valid_m) :: "memory");

        const uint64_t bs_gate_base = static_cast<uint64_t>(expert_id) * size_n + ep_col + warp_id * 32 + col_id * 8;
        f32x4 bsg0 = *reinterpret_cast<const f32x4*>(&weight_scale[bs_gate_base]);
        f32x4 bsg1 = *reinterpret_cast<const f32x4*>(&weight_scale[bs_gate_base + 4]);
        f32x4 bsu0 = *reinterpret_cast<const f32x4*>(&weight_scale[bs_gate_base + n_half]);
        f32x4 bsu1 = *reinterpret_cast<const f32x4*>(&weight_scale[bs_gate_base + n_half + 4]);
        const uint64_t act_expert_base = static_cast<uint64_t>(expert_id) * size_m * n_half;
        const u32x4 rsrc_ws = make_rsrc_u(ws_act + act_expert_base + ep_col + warp_id * 32);

        auto do_epi_tile = [&](const i32x4& g0, const i32x4& g1, const i32x4& u0, const i32x4& u1, int mt_off) __attribute__((always_inline)) {
            const int row = block_m_base + mt_off + row_id;
            float lam = 0.0f;
            if (row < valid_m) {
                const float a_s = input_scale[static_cast<uint64_t>(expert_id) * size_m + row];
                u16x8 packed;
                auto elem = [&](int cg, int cu, float sg, float su, int i) __attribute__((always_inline)) {
                    uint16_t v = clamped_silu_mul_bf16_u16(float(cg)*a_s*sg, float(cu)*a_s*su, clamp_limit);
                    packed[i] = v; lam = fmaxf(lam, fabsf(bf16_u16_to_f32(v)));
                };
                elem(g0[0], u0[0], bsg0[0], bsu0[0], 0); elem(g1[0], u1[0], bsg0[1], bsu0[1], 1);
                elem(g0[1], u0[1], bsg0[2], bsu0[2], 2); elem(g1[1], u1[1], bsg0[3], bsu0[3], 3);
                elem(g0[2], u0[2], bsg1[0], bsu1[0], 4); elem(g1[2], u1[2], bsg1[1], bsu1[1], 5);
                elem(g0[3], u0[3], bsg1[2], bsu1[2], 6); elem(g1[3], u1[3], bsg1[3], bsu1[3], 7);
                u32x4 pv; __builtin_memcpy(&pv, &packed, 16);
                bstore_x4<true>(pv, rsrc_ws, 0, row * (n_half * 2) + col_id * 16);
            }
            lam = fmaxf(lam, __shfl_xor(lam, 16));
            lam = fmaxf(lam, __shfl_xor(lam, 32));
            if (col_id == 0) s_amax[mt_off + row_id][warp_id] = lam;
        };
        do_epi_tile(C00, C10, C01, C11, 0);
        if (has_mt1) do_epi_tile(D00, D10, D01, D11, 16);
        __syncthreads();

        if (tid < active_rows) {
            float m = s_amax[tid][0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) m = fmaxf(m, s_amax[tid][w]);
            const uint64_t r_idx = static_cast<uint64_t>(expert_id) * size_m + (block_m_base + tid);
            __hip_atomic_fetch_max(&row_amax_u32[r_idx], __float_as_uint(m), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

void run_fad32_8w(torch::Tensor a, torch::Tensor w, torch::Tensor ws, torch::Tensor as, torch::Tensor bs,
                  torch::Tensor mm, torch::Tensor ra, int grid) {
    const c10::cuda::OptionalCUDAGuard g(device_of(a));
    auto s = at::hip::getCurrentHIPStream();
    fad32_8w_silu_kernel<<<dim3(grid,1,1), dim3(512,1,1), 0, s>>>(
        a.data_ptr<int8_t>(), w.data_ptr<int8_t>(), reinterpret_cast<bhalf_t*>(ws.data_ptr()),
        as.data_ptr<float>(), bs.data_ptr<float>(), mm.data_ptr<int32_t>(),
        reinterpret_cast<uint32_t*>(ra.data_ptr<int32_t>()), a.size(1), bs.size(1), a.size(2), a.size(0), 10.0f);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("run_fad32_8w", &run_fad32_8w); }
