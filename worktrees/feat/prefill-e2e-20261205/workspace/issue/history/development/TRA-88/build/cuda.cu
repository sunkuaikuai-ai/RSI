#include <torch/types.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>
#include <cmath>
#include <cstdint>

__device__ __forceinline__ c10::BFloat16 swiglu_clamp_bf16(
    c10::BFloat16 gate, c10::BFloat16 up, float limit) {
  float gate_f = static_cast<float>(gate);
  float up_f = static_cast<float>(up);
  gate_f = gate_f > limit ? limit : gate_f;
  up_f = up_f < -limit ? -limit : (up_f > limit ? limit : up_f);
  const c10::BFloat16 gate_clamped = static_cast<c10::BFloat16>(gate_f);
  const c10::BFloat16 up_clamped = static_cast<c10::BFloat16>(up_f);
  constexpr float log2e = 1.44269504088896340736f;
  const float exp_value = __builtin_amdgcn_exp2f(-static_cast<float>(gate_clamped) * log2e);
  const float activated_fp32 = static_cast<float>(gate_clamped) / (1.0f + exp_value);
  const c10::BFloat16 activated = static_cast<c10::BFloat16>(activated_fp32);
  return static_cast<c10::BFloat16>(activated * up_clamped);
}

template <int kHidden, int kWaves>
__global__ void swiglu_clamp_quant_2d_wave_kernel(
    const c10::BFloat16* __restrict__ input,
    int8_t* __restrict__ output,
    float* __restrict__ scales,
    int64_t max_rows,
    float limit,
    const int32_t* __restrict__ mask_m) {
  using BF16 = c10::BFloat16;
  constexpr int kVec = 4;
  constexpr int kChunks = kHidden / (64 * kVec);
  struct alignas(8) InputVec4 { BF16 v[kVec]; };
  struct alignas(4) OutputVec4 { int8_t v[kVec]; };

  int64_t valid_rows = max_rows;
  if (mask_m != nullptr) {
    int64_t m = static_cast<int64_t>(mask_m[0]);
    if (m < 0) m = 0;
    if (m < valid_rows) valid_rows = m;
  }

  const int wave = threadIdx.x >> 6;
  const int lane = threadIdx.x & 63;
  const int64_t row_stride = static_cast<int64_t>(gridDim.x) * kWaves;

  for (int64_t row = static_cast<int64_t>(blockIdx.x) * kWaves + wave;
       row < valid_rows; row += row_stride) {
    const int64_t in_base = row * (2 * kHidden);
    const int64_t out_base = row * kHidden;
    BF16 vals[kChunks][kVec];
    float row_max = 0.0f;

#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
      const int col = (c * 64 + lane) * kVec;
      const InputVec4 g = *reinterpret_cast<const InputVec4*>(input + in_base + col);
      const InputVec4 u = *reinterpret_cast<const InputVec4*>(input + in_base + kHidden + col);
#pragma unroll
      for (int j = 0; j < kVec; ++j) {
        const BF16 v = swiglu_clamp_bf16(g.v[j], u.v[j], limit);
        vals[c][j] = v;
        row_max = fmaxf(row_max, fabsf(static_cast<float>(v)));
      }
    }

#pragma unroll
    for (int delta = 32; delta > 0; delta >>= 1) {
      row_max = fmaxf(row_max, __shfl_xor(row_max, delta, 64));
    }

    row_max = fmaxf(row_max, 1.0e-10f);
    if (lane == 0) {
      scales[row] = row_max / 127.0f;
    }
    const float inv_scale = 127.0f / row_max;

#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
      const int col = (c * 64 + lane) * kVec;
      OutputVec4 q;
#pragma unroll
      for (int j = 0; j < kVec; ++j) {
        float x = rintf(static_cast<float>(vals[c][j]) * inv_scale);
        x = x < -128.0f ? -128.0f : (x > 127.0f ? 127.0f : x);
        q.v[j] = static_cast<int8_t>(x);
      }
      *reinterpret_cast<OutputVec4*>(output + out_base + col) = q;
    }
  }
}

void launch_wave_2304(
    torch::Tensor input, torch::Tensor output, torch::Tensor scales,
    double limit, c10::optional<torch::Tensor> mask_m) {
  const at::cuda::OptionalCUDAGuard guard(device_of(input));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  constexpr int kWaves = 4;
  const int64_t max_rows = input.size(0);
  const int32_t* mask_ptr = mask_m.has_value() ? mask_m.value().data_ptr<int32_t>() : nullptr;
  const int64_t need_blocks = (max_rows + kWaves - 1) / kWaves;
  const uint32_t blocks = static_cast<uint32_t>(
      std::max<int64_t>(1, mask_ptr ? std::min<int64_t>(need_blocks, 4096) : need_blocks));
  swiglu_clamp_quant_2d_wave_kernel<2304, kWaves><<<blocks, kWaves * 64, 0, stream>>>(
      input.data_ptr<c10::BFloat16>(), output.data_ptr<int8_t>(),
      scales.data_ptr<float>(), max_rows, static_cast<float>(limit), mask_ptr);
}
