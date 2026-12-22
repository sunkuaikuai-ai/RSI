#include <hip/hip_runtime.h>
#include <ATen/dtk_macros.h>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <cmath>
#include "gfx93/decode/sparse_fp8/splitkv_mla_hip.cuh"
#include "model1_h64_opt_hip.cuh"

using namespace gfx93::decode::sparse_fp8;
using namespace gfx93::decode::sparse_fp8::model1_opt;

template<int GROUPS, bool HAVE_TL, bool SQ_SHARE, bool UNION, bool PIPE>
float time_kernel(const SparseAttnDecodeParams& p, int gx, int gy, int gz, int thr, int smem) {
    dim3 g(gx, gy, gz), b(thr);
    for (int i = 0; i < 5; ++i)
        hipLaunchKernelGGL((flash_fwd_model1_parpipe_kernel<GROUPS, HAVE_TL, SQ_SHARE, UNION, PIPE>), g, b, smem, 0, p, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, 0, p.b, 0);
    hipDeviceSynchronize();
    std::vector<float> ts;
    for (int r = 0; r < 5; ++r) {
        hipEvent_t s, e; hipEventCreate(&s); hipEventCreate(&e);
        hipEventRecord(s);
        for (int i = 0; i < 50; ++i)
            hipLaunchKernelGGL((flash_fwd_model1_parpipe_kernel<GROUPS, HAVE_TL, SQ_SHARE, UNION, PIPE>), g, b, smem, 0, p, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, 0, p.b, 0);
        hipEventRecord(e); hipEventSynchronize(e);
        float ms = 0; hipEventElapsedTime(&ms, s, e);
        ts.push_back(ms * 1000.0f / 50.0f);
        hipEventDestroy(s); hipEventDestroy(e);
    }
    std::sort(ts.begin(), ts.end());
    return ts[2];
}

int main() {
    const int bs = 4, sq = 6, h_q = 64, d = 512, topk = 128, etopk = 512;
    const int nblk = 256, ps = 64;
    void *q, *kv, *ekv, *idx, *eidx, *tl, *etl, *sink, *o, *olse, *oacc, *olsacc;
    hipMalloc(&q, bs*8*h_q*d*2);
    hipMalloc(&kv, nblk*ps*584);
    hipMalloc(&ekv, nblk*ps*584);
    hipMalloc(&idx, bs*8*topk*4);
    hipMalloc(&eidx, bs*8*etopk*4);
    hipMalloc(&tl, bs*8*4); hipMalloc(&etl, bs*8*4);
    hipMalloc(&sink, h_q*4);
    hipMalloc(&o, bs*8*h_q*d*2);
    hipMalloc(&olse, bs*8*h_q*4);
    hipMalloc(&oacc, 4*bs*8*h_q*d*4);
    hipMalloc(&olsacc, 4*bs*8*h_q*4);
    hipMemset(idx, 0, bs*8*topk*4);
    hipMemset(eidx, 0, bs*8*etopk*4);
    hipMemset(q, 0, bs*8*h_q*d*2);
    hipMemset(kv, 0, nblk*ps*584);
    hipMemset(ekv, 0, nblk*ps*584);
    std::vector<int> h_tl(bs*8, topk), h_etl(bs*8, etopk);
    hipMemcpy(tl, h_tl.data(), bs*8*4, hipMemcpyHostToDevice);
    hipMemcpy(etl, h_etl.data(), bs*8*4, hipMemcpyHostToDevice);

    SparseAttnDecodeParams p{};
    p.b = bs; p.s_q = sq; p.h_q = h_q; p.h_kv = 1; p.d_qk = 576; p.d_v = d;
    p.model_type = ModelType::MODEL1;
    p.num_blocks = nblk; p.page_block_size = ps; p.topk = topk;
    p.extra_num_blocks = nblk; p.extra_page_block_size = ps; p.extra_topk = etopk;
    p.q = (cutlass::bfloat16_t*)q;
    p.kv = (cutlass::bfloat16_t*)kv;
    p.extra_kv = (cutlass::bfloat16_t*)ekv;
    p.indices = (int*)idx; p.extra_indices = (int*)eidx;
    p.topk_length = (int*)tl; p.extra_topk_length = (int*)etl;
    p.attn_sink = (float*)sink;
    p.out = (cutlass::bfloat16_t*)o; p.lse = (float*)olse;
    p.o_accum = (float*)oacc; p.lse_accum = (float*)olsacc;
    p.sm_scale = 1.0f / sqrtf(512.0f); p.sm_scale_div_log2 = p.sm_scale * 1.44269504f;
    p.stride_q_b = sq*h_q*d; p.stride_q_s_q = h_q*d; p.stride_q_h_q = d;
    p.stride_o_b = sq*h_q*d; p.stride_o_s_q = h_q*d; p.stride_o_h_q = d;
    p.stride_lse_b = sq*h_q; p.stride_lse_s_q = h_q;
    p.stride_o_accum_split = bs*8*h_q*d; p.stride_o_accum_s_q = h_q*d; p.stride_o_accum_h_q = d;
    p.stride_lse_accum_split = bs*8*h_q; p.stride_lse_accum_s_q = h_q;
    p.stride_indices_b = sq*topk; p.stride_indices_s_q = topk;
    p.stride_extra_indices_b = sq*etopk; p.stride_extra_indices_s_q = etopk;
    p.stride_kv_block = ps*584/2; p.stride_kv_row = 584/2;
    p.stride_extra_kv_block = ps*584/2; p.stride_extra_kv_row = 584/2;
    p.use_fixed_split = 1;

    setbuf(stdout, nullptr);
    p.fixed_num_splits = 1;
    printf("G1_s1(96)  : %6.2f us\n", time_kernel<1,1,0,0,1>(p, 4, sq, bs, 256, 0));
    printf("Sq3_s1(32) : %6.2f us\n", time_kernel<3,1,1,0,1>(p, 4, 2, bs, 768, 0));
    p.s_q = 4;
    printf("G1_64(1/CU): %6.2f us\n", time_kernel<1,1,0,0,1>(p, 4, 4, 4, 256, 0));
    p.s_q = 8; p.stride_q_b = 8*h_q*d; p.stride_o_b = 8*h_q*d; p.stride_lse_b = 8*h_q;
    p.stride_indices_b = 8*topk; p.stride_extra_indices_b = 8*etopk;
    printf("G1_128(2CU): %6.2f us\n", time_kernel<1,1,0,0,1>(p, 4, 8, 4, 256, 0));
    p.s_q = 6; p.stride_q_b = 6*h_q*d; p.stride_o_b = 6*h_q*d; p.stride_lse_b = 6*h_q;
    p.stride_indices_b = 6*topk; p.stride_extra_indices_b = 6*etopk;
    p.b = 8;
    p.b = 4;
    std::vector<int> h_tl0(32, 0), h_etl0(32, 0);
    // 0 blocks check
    hipMemcpy(tl, h_tl0.data(), 32*4, hipMemcpyHostToDevice);
    hipMemcpy(etl, h_etl0.data(), 32*4, hipMemcpyHostToDevice);
    p.s_q = 4;
    printf("G1_64_0blk : %6.2f us\n", time_kernel<1,1,0,0,1>(p, 4, 4, 4, 256, 0));
    hipFree(q); hipFree(kv); hipFree(ekv); hipFree(idx); hipFree(eidx); hipFree(tl); hipFree(etl);
    hipFree(sink); hipFree(o); hipFree(olse); hipFree(oacc); hipFree(olsacc);
    return 0;
}
