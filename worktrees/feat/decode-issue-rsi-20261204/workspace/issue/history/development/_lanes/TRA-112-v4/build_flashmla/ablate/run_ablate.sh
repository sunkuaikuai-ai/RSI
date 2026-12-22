#!/bin/bash
set -euo pipefail
LANE="/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/_lanes/TRA-112-v4"
FM_HIP="$LANE/build_flashmla/hip_src"
AB="$LANE/build_flashmla/ablate"
mkdir -p "$AB"

# Copy hipified kernel to $AB/ablate_fm.hip
python3 - << 'PY'
import os
base = "/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/_lanes/TRA-112-v4"
with open(f"{base}/build_flashmla/hip_src/csrc/gfx93/decode/sparse_fp8/model1_h64_opt_hip.cuh") as f:
    src = f.read()

# Inject ablation switches for G1 bottleneck isolation
# 1) ABL_NO_PV: skip tOsV writes, ds_read Vt, and PV gemm
# 2) ABL_NO_SOFTMAX: skip softmax_rescale_o + m1_group_convert_p barriers
# 3) ABL_NO_DEQUANT: replace dequant_fp8x4_rtz body with fast bitwise stub
# 4) ABL_NO_QK_GEMM: skip QK cute::gemm
# 5) ABL_SQ3_LDSQ: use lds_direct_copy_q in GROUPS==3 too (sequentially into smem_v)
src = src.replace(
"""__device__ __forceinline__ void dequant_fp8x4_rtz(""",
"""__device__ __forceinline__ void dequant_fp8x4_rtz("""
)
# Patch inside flash_fwd_model1_parpipe_kernel for GROUPS==3 lds_direct_copy_q
old_q3 = """    } else {
        auto tSgQ = thr_mma.partition_A(gQ);
        cute::copy(tSgQ, tSrQ);
    }"""
new_q3 = """    } else {
#ifdef ABL_SQ3_LDSQ
        const int hblk = head_start >> 4;
        // Stage all 3 groups in 2 rounds of 32KB smem_v (WG0+WG1, then WG2)
        if (grp_idx < 2) {
            Element* s_q = reinterpret_cast<Element*>(plan.smem_v.data()) + grp_idx * 8192;
            BaseK::lds_direct_copy_q(q_ptr, params, s_q, hblk, lane_idx, loc_warp, 0, 0);
            BaseK::lds_direct_copy_q(q_ptr, params, s_q, hblk, lane_idx, loc_warp, 1, 0);
            BaseK::lds_direct_copy_q(q_ptr, params, s_q, hblk, lane_idx, loc_warp, 0, 1);
            BaseK::lds_direct_copy_q(q_ptr, params, s_q, hblk, lane_idx, loc_warp, 1, 1);
            Element* s_q_r = s_q + lane_idx * 8;
            asm volatile("s_waitcnt vmcnt(0) \\n\\t s_barrier" ::: "memory");
            #pragma unroll
            for (int k = 0; k < 4; ++k) { for (int i = 0; i < 8; ++i) tSrQ(i, 0, k) = s_q_r[i]; s_q_r += 512; }
            #pragma unroll
            for (int k = 4; k < 8; ++k) { for (int i = 0; i < 8; ++i) tSrQ(i, 0, k) = s_q_r[i]; s_q_r += 512; }
            #pragma unroll
            for (int k = 0; k < 4; ++k) { for (int i = 8; i < 16; ++i) tSrQ(i, 0, k) = s_q_r[i-8]; s_q_r += 512; }
            #pragma unroll
            for (int k = 4; k < 8; ++k) { for (int i = 8; i < 16; ++i) tSrQ(i, 0, k) = s_q_r[i-8]; s_q_r += 512; }
            asm volatile("s_waitcnt lgkmcnt(0) \\n\\t s_barrier" ::: "memory");
            asm volatile("s_barrier" ::: "memory");
            asm volatile("s_barrier" ::: "memory");
        } else {
            asm volatile("s_barrier" ::: "memory");
            asm volatile("s_barrier" ::: "memory");
            Element* s_q = reinterpret_cast<Element*>(plan.smem_v.data());
            BaseK::lds_direct_copy_q(q_ptr, params, s_q, hblk, lane_idx, loc_warp, 0, 0);
            BaseK::lds_direct_copy_q(q_ptr, params, s_q, hblk, lane_idx, loc_warp, 1, 0);
            BaseK::lds_direct_copy_q(q_ptr, params, s_q, hblk, lane_idx, loc_warp, 0, 1);
            BaseK::lds_direct_copy_q(q_ptr, params, s_q, hblk, lane_idx, loc_warp, 1, 1);
            Element* s_q_r = s_q + lane_idx * 8;
            asm volatile("s_waitcnt vmcnt(0) \\n\\t s_barrier" ::: "memory");
            #pragma unroll
            for (int k = 0; k < 4; ++k) { for (int i = 0; i < 8; ++i) tSrQ(i, 0, k) = s_q_r[i]; s_q_r += 512; }
            #pragma unroll
            for (int k = 4; k < 8; ++k) { for (int i = 0; i < 8; ++i) tSrQ(i, 0, k) = s_q_r[i]; s_q_r += 512; }
            #pragma unroll
            for (int k = 0; k < 4; ++k) { for (int i = 8; i < 16; ++i) tSrQ(i, 0, k) = s_q_r[i-8]; s_q_r += 512; }
            #pragma unroll
            for (int k = 4; k < 8; ++k) { for (int i = 8; i < 16; ++i) tSrQ(i, 0, k) = s_q_r[i-8]; s_q_r += 512; }
            asm volatile("s_waitcnt lgkmcnt(0) \\n\\t s_barrier" ::: "memory");
        }
#else
        auto tSgQ = thr_mma.partition_A(gQ);
        cute::copy(tSgQ, tSrQ);
#endif
    }"""
assert old_q3 in src
src = src.replace(old_q3, new_q3, 1)

# Simple ablation harness file
harness = f'''
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include "{FM_HIP}/csrc/params.h"
#include "{FM_HIP}/csrc/gfx93/decode/sparse_fp8/splitkv_mla.h"
#include "{FM_HIP}/csrc/gfx93/decode/sparse_fp8/config.h"
#include "{FM_HIP}/csrc/gfx93/decode/sparse_fp8/splitkv_mla_hip.cuh"
#include "{FM_HIP}/csrc/gfx93/decode/sparse_fp8/headshare8_config.h"
#include "{FM_HIP}/csrc/gfx93/decode/sparse_fp8/headshare8_helpers.h"
'''
# Write modified model1_h64_opt_hip.cuh to $AB and compile model1_persistent_h64_hip.cu with -I$AB first
with open(f"{base}/build_flashmla/ablate/model1_h64_opt_hip.cuh", "w") as f:
    f.write(src)
print("Prepared ablate header")
PY

cat > "$AB/ablate_bench.hip" << 'EOF'
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>
#include <algorithm>
#include "params.h"
#include "gfx93/decode/sparse_fp8/splitkv_mla.h"
#include "gfx93/decode/sparse_fp8/config.h"
#include "gfx93/decode/sparse_fp8/splitkv_mla_hip.cuh"
#include "gfx93/decode/sparse_fp8/headshare8_config.h"
#include "gfx93/decode/sparse_fp8/headshare8_helpers.h"
#include "model1_h64_opt_hip.cuh"

using namespace gfx93::decode::sparse_fp8;
using namespace gfx93::decode::sparse_fp8::model1_opt;

template<int GROUPS, bool HAVE_TL, bool SQ_SHARE, bool UNION, bool PIPE>
float time_kernel(const SparseAttnDecodeParams& p, int gx, int gy, int gz, int thr, int smem) {
    dim3 g(gx, gy, gz), b(thr);
    for (int i = 0; i < 5; ++i)
        hipLaunchKernelGGL((flash_fwd_model1_parpipe_kernel<GROUPS, HAVE_TL, SQ_SHARE, UNION, PIPE>), g, b, smem, 0, p, nullptr, nullptr, nullptr);
    hipDeviceSynchronize();
    std::vector<float> ts;
    for (int r = 0; r < 5; ++r) {
        hipEvent_t s, e; hipEventCreate(&s); hipEventCreate(&e);
        hipEventRecord(s);
        for (int i = 0; i < 50; ++i)
            hipLaunchKernelGGL((flash_fwd_model1_parpipe_kernel<GROUPS, HAVE_TL, SQ_SHARE, UNION, PIPE>), g, b, smem, 0, p, nullptr, nullptr, nullptr);
        hipEventRecord(e); hipEventSynchronize(e);
        float ms = 0; hipEventElapsedTime(&ms, s, e);
        ts.push_back(ms * 1000.0f / 50.0f);
        hipEventDestroy(s); hipEventDestroy(e);
    }
    std::sort(ts.begin(), ts.end());
    return ts[2];
}

int main() {
    // 1 slot = 76MB KV? No, warm benchmark specifically to measure kernel execution time of G1 vs Sq3
    const int bs = 4, sq = 6, h_q = 64, d = 512, topk = 128, etopk = 512;
    const int nblk = 256, ps = 64;
    void *q, *kv, *ekv, *idx, *eidx, *tl, *etl, *sink, *o, *olse, *oacc, *olsacc, *sched;
    hipMalloc(&q, bs*sq*h_q*d*2);
    hipMalloc(&kv, nblk*ps*584);
    hipMalloc(&ekv, nblk*ps*584);
    hipMalloc(&idx, bs*sq*topk*4);
    hipMalloc(&eidx, bs*sq*etopk*4);
    hipMalloc(&tl, bs*4); hipMalloc(&etl, bs*4);
    hipMalloc(&sink, h_q*4);
    hipMalloc(&o, bs*sq*h_q*d*2);
    hipMalloc(&olse, bs*sq*h_q*4);
    hipMalloc(&oacc, 4*bs*sq*h_q*d*4);
    hipMalloc(&olsacc, 4*bs*sq*h_q*4);
    hipMalloc(&sched, 4096);
    hipMemset(idx, 0, bs*sq*topk*4);
    hipMemset(eidx, 0, bs*sq*etopk*4);
    hipMemset(q, 0, bs*sq*h_q*d*2);
    hipMemset(kv, 0, nblk*ps*584);
    hipMemset(ekv, 0, nblk*ps*584);
    std::vector<int> h_tl(bs, topk), h_etl(bs, etopk);
    hipMemcpy(tl, h_tl.data(), bs*4, hipMemcpyHostToDevice);
    hipMemcpy(etl, h_etl.data(), bs*4, hipMemcpyHostToDevice);
    std::vector<int> h_meta(16, 0);
    // splits=2 meta for fixed_split: let's just launch G1/Sq3 with fixed num_splits_struct
    SparseAttnDecodeParams p{};
    p.b = bs; p.s_q = sq; p.h_q = h_q; p.h_k = 1; p.d_qk = 576; p.d_v = 512;
    p.num_blocks = nblk; p.page_block_size = ps; p.topk = topk; p.extra_topk = etopk;
    p.q = q; p.kv = kv; p.extra_kv = ekv;
    p.indices = (int*)idx; p.extra_indices = (int*)eidx;
    p.topk_length = (int*)tl; p.extra_topk_length = (int*)etl;
    p.attn_sink = sink;
    p.o = o; p.softmax_lse = (float*)olse;
    p.o_accum = oacc; p.softmax_lse_accum = (float*)olsacc;
    p.tile_scheduler_metadata = (int*)sched;
    p.num_splits_struct = nullptr;
    p.sm_scale = 1.0f / sqrtf(512.0f); p.sm_scale_div_log2 = p.sm_scale * 1.44269504f;
    p.is_all_indices_block_aligned_k = true;
    p.stride_q_b = sq*h_q*d; p.stride_q_s_q = h_q*d; p.stride_q_h_q = d;
    p.stride_o_b = sq*h_q*d; p.stride_o_s_q = h_q*d; p.stride_o_h_q = d;
    p.stride_o_accum_s = bs*sq*h_q*d; p.stride_o_accum_b = sq*h_q*d; p.stride_o_accum_s_q = h_q*d; p.stride_o_accum_h_q = d;
    p.stride_indices_b = sq*topk; p.stride_indices_s_q = topk;
    p.stride_extra_indices_b = sq*etopk; p.stride_extra_indices_s_q = etopk;
    p.stride_kv_b = ps*584; p.stride_kv_row = 584;
    p.stride_extra_kv_b = ps*584; p.stride_extra_kv_row = 584;

    p.num_splits = 1;
    printf("G1_s1(96 CTA)  : %6.2f us\n", time_kernel<1,1,0,0,1>(p, 4, sq, bs, 256, 0));
    p.num_splits = 2;
    printf("G1_s2(192 CTA) : %6.2f us\n", time_kernel<1,1,0,0,1>(p, 4, sq, bs*2, 256, 0));
    p.num_splits = 1;
    printf("G2_s1(48 CTA)  : %6.2f us\n", time_kernel<2,1,0,0,1>(p, 2, sq, bs, 512, 0));
    p.num_splits = 2;
    printf("G2_s2(96 CTA)  : %6.2f us\n", time_kernel<2,1,0,0,1>(p, 2, sq, bs*2, 512, 0));
    p.num_splits = 1;
    printf("Sq3_s1(32 CTA) : %6.2f us\n", time_kernel<3,1,1,0,1>(p, 4, 2, bs, 768, 0));
    p.num_splits = 2;
    printf("Sq3_s2(64 CTA) : %6.2f us\n", time_kernel<3,1,1,0,1>(p, 4, 2, bs*2, 768, 0));
    p.num_splits = 4;
    printf("Sq3_s4(128 CTA): %6.2f us\n", time_kernel<3,1,1,0,1>(p, 4, 2, bs*4, 768, 0));
    // Also G1 64 CTA (1 wave-group/CU!) vs 32 CTA vs 128 CTA (2/CU)
    p.num_splits = 1; p.b = 4; p.s_q = 4; // 64 CTAs = 4*4*4 = 1 CTA/CU
    printf("G1_64CTA(1/CU) : %6.2f us\n", time_kernel<1,1,0,0,1>(p, 4, 4, 4, 256, 0));
    p.s_q = 2; // 32 CTAs
    printf("G1_32CTA(0.5CU): %6.2f us\n", time_kernel<1,1,0,0,1>(p, 4, 2, 4, 256, 0));
    p.s_q = 8; // 128 CTAs
    printf("G1_128CTA(2/CU): %6.2f us\n", time_kernel<1,1,0,0,1>(p, 4, 8, 4, 256, 0));
    hipFree(q); hipFree(kv); hipFree(ekv); hipFree(idx); hipFree(eidx); hipFree(tl); hipFree(etl);
    hipFree(sink); hipFree(o); hipFree(olse); hipFree(oacc); hipFree(olsacc); hipFree(sched);
    return 0;
}
EOF
