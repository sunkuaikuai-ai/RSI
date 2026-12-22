#include <hip/hip_runtime.h>
#include <tl_templates/hcu/atomic.h>
#include <tl_templates/hcu/gemm.h>
#include <tl_templates/hcu/copy.h>
#include <tl_templates/hcu/reduce.h>
#include <tl_templates/hcu/scan.h>
#include <tl_templates/hcu/threadblock_swizzle.h>
#include <tl_templates/hcu/debug.h>
#include <tl_templates/hcu/barrier.h>

extern "C" __global__ void __launch_bounds__(128) mhc_pre_big_fuse_kernel(float* __restrict__ comb_mix, float* __restrict__ gemm_out_mul, float* __restrict__ gemm_out_sqrsum, bfloat16_t* __restrict__ layer_input, float* __restrict__ mhc_base, float* __restrict__ mhc_scale, float* __restrict__ post_mix, bfloat16_t* __restrict__ residual, int num_tokens) {
  extern __shared__ __align__(1024) uchar buf_dyn_shmem[];
  void* mixes_shared = ((void*)((char*)buf_dyn_shmem + 0));
  void* workspace = ((void*)((char*)buf_dyn_shmem + 0));
  float sqrsum[1];
  float rms[1];
  float mixes_pre[1];
  float mixes_aligned[1];
  float cm[1];
  float row_max[1];
  float row_sum[1];
  float col_sum[1];
  float pre_mix_shared[4];
  bfloat16_t xl[64];
  float ol[8];
  sqrsum[0] = gemm_out_sqrsum[(((((int64_t)((int)threadIdx.x)) & (int64_t)31) * ((int64_t)num_tokens)) + ((int64_t)((int)blockIdx.x)))];
  rms[0] = 0x0p+0f/*0.000000e+00*/;
  rms[0] = (rms[0] + sqrsum[0]);
  rms[0] = tl::AllReduce<tl::SumOp, 32, 1, 0>::run(rms[0]);
  rms[0] = (0x1p+0f/*1.000000e+00*/ / sqrtf(((rms[0] / 0x1.4p+14f/*2.048000e+04*/) + 0x1.0c6f7a0b5ed8dp-20f/*1.000000e-06*/)));
  mixes_pre[0] = 0x0p+0f/*0.000000e+00*/;
  if ((((int)threadIdx.x) & 31) < 24) {
    for (int r = 0; r < 8; ++r) {
      mixes_pre[0] = (mixes_pre[0] + gemm_out_mul[(((((int64_t)((int)blockIdx.x)) * (int64_t)24) + (((((((int64_t)((int)threadIdx.x)) >> (int64_t)5) * (int64_t)8) + ((int64_t)r)) * ((int64_t)num_tokens)) * (int64_t)24)) + (((int64_t)((int)threadIdx.x)) & (int64_t)31))]);
    }
  }
  mixes_aligned[0] = 0x0p+0f/*0.000000e+00*/;
  mixes_aligned[0] = (mixes_aligned[0] + mixes_pre[0]);
  mixes_aligned[0] = tl::AllReduce<tl::SumOp, 128, 32, 0>::run(mixes_aligned[0], (&(((float*)workspace)[0])));
  __syncthreads();
  if ((((int)threadIdx.x) >> 5) == 0) {
    if ((((int)threadIdx.x) & 31) < 24) {
      ((float*)mixes_shared)[(((int)threadIdx.x) & 31)] = (mixes_aligned[0] * rms[0]);
    }
  }
  __syncthreads();
  if (((int)threadIdx.x) < 64) {
    if (((int)threadIdx.x) < 4) {
      tl::hcu_buffer_store<float, 1, false>(tl::bit_cast<tl::thread_buffer<float, 1>>(((0x1p+0f/*1.000000e+00*/ / (0x1p+0f/*1.000000e+00*/ + expf((0x0p+0f/*0.000000e+00*/ - ((((float*)mixes_shared)[(((int)threadIdx.x) + 4)] * mhc_scale[1]) + mhc_base[(((int)threadIdx.x) + 4)]))))) * 0x1p+1f/*2.000000e+00*/)), reinterpret_cast<float*>(post_mix), ((((int64_t)((int)blockIdx.x)) * (int64_t)4) + ((int64_t)((int)threadIdx.x))), true, (num_tokens * 4));
    }
    cm[0] = ((((float*)mixes_shared)[((((int)threadIdx.x) & 15) + 8)] * mhc_scale[2]) + mhc_base[((((int)threadIdx.x) & 15) + 8)]);
    row_max[0] = -HUGE_VALF;
    row_max[0] = max(row_max[0], cm[0]);
    row_max[0] = tl::AllReduce<tl::MaxOp, 4, 1, 0>::run(row_max[0]);
    cm[0] = expf((cm[0] - row_max[0]));
    row_sum[0] = 0x0p+0f/*0.000000e+00*/;
    row_sum[0] = (row_sum[0] + cm[0]);
    row_sum[0] = tl::AllReduce<tl::SumOp, 4, 1, 0>::run(row_sum[0]);
    cm[0] = ((cm[0] / row_sum[0]) + 0x1.0c6f7a0b5ed8dp-20f/*1.000000e-06*/);
    col_sum[0] = 0x0p+0f/*0.000000e+00*/;
    col_sum[0] = (col_sum[0] + cm[0]);
    col_sum[0] = tl::AllReduce<tl::SumOp, 16, 4, 0>::run(col_sum[0]);
    cm[0] = (cm[0] / (col_sum[0] + 0x1.0c6f7a0b5ed8dp-20f/*1.000000e-06*/));
    for (int __1 = 0; __1 < 19; ++__1) {
      row_sum[0] = 0x0p+0f/*0.000000e+00*/;
      row_sum[0] = (row_sum[0] + cm[0]);
      row_sum[0] = tl::AllReduce<tl::SumOp, 4, 1, 0>::run(row_sum[0]);
      cm[0] = (cm[0] / (row_sum[0] + 0x1.0c6f7a0b5ed8dp-20f/*1.000000e-06*/));
      col_sum[0] = 0x0p+0f/*0.000000e+00*/;
      col_sum[0] = (col_sum[0] + cm[0]);
      col_sum[0] = tl::AllReduce<tl::SumOp, 16, 4, 0>::run(col_sum[0]);
      cm[0] = (cm[0] / (col_sum[0] + 0x1.0c6f7a0b5ed8dp-20f/*1.000000e-06*/));
    }
    bool pred = ((((int)threadIdx.x) >> 4) == 0);
    tl::hcu_buffer_store<float, 1, true>(tl::bit_cast<tl::thread_buffer<float, 1>>(cm[0]), reinterpret_cast<float*>(comb_mix), ((((int64_t)((int)blockIdx.x)) * (int64_t)16) + (((int64_t)((int)threadIdx.x)) & (int64_t)15)), pred, (num_tokens * 16));
  } else {
    for (int j = 0; j < 4; ++j) {
      pre_mix_shared[j] = ((0x1p+0f/*1.000000e+00*/ / (0x1p+0f/*1.000000e+00*/ + expf((0x0p+0f/*0.000000e+00*/ - ((((float*)mixes_shared)[j] * mhc_scale[0]) + mhc_base[j]))))) + 0x1.0c6f7a0b5ed8dp-20f/*1.000000e-06*/);
    }
    for (int i_mhc = 0; i_mhc < 4; ++i_mhc) {
      *(uint4*)(xl + (i_mhc * 8)) = *(uint4*)&(tl::hcu_buffer_load<unsigned short, 8, false>(reinterpret_cast<const unsigned short*>(residual), ((((((int64_t)((int)blockIdx.x)) * (int64_t)20480) + (((int64_t)i_mhc) * (int64_t)5120)) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)) - (int64_t)512), true, (num_tokens * 20480)).get());
    }
    for (int i0_h = 0; i0_h < 9; ++i0_h) {
      for (int i_mhc_1 = 0; i_mhc_1 < 4; ++i_mhc_1) {
        *(uint4*)(xl + ((((i0_h + 1) & 1) * 32) + (i_mhc_1 * 8))) = *(uint4*)&(tl::hcu_buffer_load<unsigned short, 8, false>(reinterpret_cast<const unsigned short*>(residual), ((((((int64_t)((int)blockIdx.x)) * (int64_t)20480) + (((int64_t)i_mhc_1) * (int64_t)5120)) + (((int64_t)i0_h) * (int64_t)512)) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)), true, (num_tokens * 20480)).get());
      }
      for (int v = 0; v < 2; ++v) {
        float broadcast_var = 0x0p+0f/*0.000000e+00*/;
        *(float4*)(ol + (v * 4)) = make_float4(broadcast_var, broadcast_var, broadcast_var, broadcast_var);
      }
      for (int i_mhc_2 = 0; i_mhc_2 < 4; ++i_mhc_2) {
        float pre = pre_mix_shared[i_mhc_2];
        for (int v_1 = 0; v_1 < 2; ++v_1) {
          float4 __2{};
            float4 v_ = *(float4*)(ol + (v_1 * 4));
            float4 __3{};
              float4 v__1 = make_float4(pre, pre, pre, pre);
              float4 __4;
              uint2 v__2 = *(uint2*)(xl + ((((i0_h & 1) * 32) + (i_mhc_2 * 8)) + (v_1 * 4)));
              __4.x = (float)(((bfloat16x2*)(&(v__2.x)))->x);
              __4.y = (float)(((bfloat16x2*)(&(v__2.x)))->y);
              __4.z = (float)(((bfloat16x2*)(&(v__2.y)))->x);
              __4.w = (float)(((bfloat16x2*)(&(v__2.y)))->y);
              *(float2*)(&(__3.x)) = tl::mul2(*(float2*)(&(v__1.x)), *(float2*)(&(__4.x)));
              *(float2*)(&(__3.z)) = tl::mul2(*(float2*)(&(v__1.z)), *(float2*)(&(__4.z)));
            *(float2*)(&(__2.x)) = tl::add2(*(float2*)(&(v_.x)), *(float2*)(&(__3.x)));
            *(float2*)(&(__2.z)) = tl::add2(*(float2*)(&(v_.z)), *(float2*)(&(__3.z)));
          *(float4*)(ol + (v_1 * 4)) = __2;
        }
      }
      {
        bfloat16_t layer_input_local_cast[8];
        for (int v_2 = 0; v_2 < 2; ++v_2) {
          uint2 __5;
            float4 v__3 = *(float4*)(ol + (v_2 * 4));
            __5.x = __builtin_bit_cast(unsigned int, __builtin_hcu_cvt_pk_bf16_f32(v__3.x, v__3.y, false));
            __5.y = __builtin_bit_cast(unsigned int, __builtin_hcu_cvt_pk_bf16_f32(v__3.z, v__3.w, false));
          *(uint2*)(layer_input_local_cast + (v_2 * 4)) = __5;
        }
        tl::hcu_buffer_store<unsigned short, 8, false>(tl::bit_cast<tl::thread_buffer<unsigned short, 8>>(*(uint4*)(layer_input_local_cast + 0)), reinterpret_cast<unsigned short*>(layer_input), ((((((int64_t)((int)blockIdx.x)) * (int64_t)5120) + (((int64_t)i0_h) * (int64_t)512)) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)) - (int64_t)512), true, (num_tokens * 5120));
      }
    }
    for (int v_3 = 0; v_3 < 2; ++v_3) {
      float broadcast_var_1 = 0x0p+0f/*0.000000e+00*/;
      *(float4*)(ol + (v_3 * 4)) = make_float4(broadcast_var_1, broadcast_var_1, broadcast_var_1, broadcast_var_1);
    }
    for (int i_mhc_3 = 0; i_mhc_3 < 4; ++i_mhc_3) {
      float pre_1 = pre_mix_shared[i_mhc_3];
      for (int v_4 = 0; v_4 < 2; ++v_4) {
        float4 __6{};
          float4 v__4 = *(float4*)(ol + (v_4 * 4));
          float4 __7{};
            float4 v__5 = make_float4(pre_1, pre_1, pre_1, pre_1);
            float4 __8;
            uint2 v__6 = *(uint2*)(xl + (((i_mhc_3 * 8) + (v_4 * 4)) + 32));
            __8.x = (float)(((bfloat16x2*)(&(v__6.x)))->x);
            __8.y = (float)(((bfloat16x2*)(&(v__6.x)))->y);
            __8.z = (float)(((bfloat16x2*)(&(v__6.y)))->x);
            __8.w = (float)(((bfloat16x2*)(&(v__6.y)))->y);
            *(float2*)(&(__7.x)) = tl::mul2(*(float2*)(&(v__5.x)), *(float2*)(&(__8.x)));
            *(float2*)(&(__7.z)) = tl::mul2(*(float2*)(&(v__5.z)), *(float2*)(&(__8.z)));
          *(float2*)(&(__6.x)) = tl::add2(*(float2*)(&(v__4.x)), *(float2*)(&(__7.x)));
          *(float2*)(&(__6.z)) = tl::add2(*(float2*)(&(v__4.z)), *(float2*)(&(__7.z)));
        *(float4*)(ol + (v_4 * 4)) = __6;
      }
    }
    {
      bfloat16_t layer_input_local_cast_1[8];
      for (int v_5 = 0; v_5 < 2; ++v_5) {
        uint2 __9;
          float4 v__7 = *(float4*)(ol + (v_5 * 4));
          __9.x = __builtin_bit_cast(unsigned int, __builtin_hcu_cvt_pk_bf16_f32(v__7.x, v__7.y, false));
          __9.y = __builtin_bit_cast(unsigned int, __builtin_hcu_cvt_pk_bf16_f32(v__7.z, v__7.w, false));
        *(uint2*)(layer_input_local_cast_1 + (v_5 * 4)) = __9;
      }
      tl::hcu_buffer_store<unsigned short, 8, false>(tl::bit_cast<tl::thread_buffer<unsigned short, 8>>(*(uint4*)(layer_input_local_cast_1 + 0)), reinterpret_cast<unsigned short*>(layer_input), (((((int64_t)((int)blockIdx.x)) * (int64_t)5120) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)) + (int64_t)4096), true, (num_tokens * 5120));
    }
  }
}

