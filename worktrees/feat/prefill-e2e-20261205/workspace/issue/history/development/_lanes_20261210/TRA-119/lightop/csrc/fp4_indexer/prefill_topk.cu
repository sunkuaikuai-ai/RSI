// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <hip/hip_runtime.h>
#include "../kernels/topk/adaptive_topk.h"

namespace {
namespace adaptive = at::native::adaptive_topk_detail;
constexpr int Threads = 256;
constexpr int Samples = 1024;

// Zero is the padding key. In descending order equal FP32 scores use the
// lowest window-local ID first, including both signs of zero.
__device__ uint64_t ranked(float x, int id) {
  uint32_t bits = __float_as_uint(x);
  if (bits == 0xff800000u) return 0;
  uint32_t mag = bits & 0x7fffffffu;
  uint32_t high = mag > 0x7f800000u ? UINT32_MAX :
      mag == 0 ? 0x80000000u : adaptive::key(x);
  return (uint64_t(high) << 32) | ~uint32_t(id);
}

struct Window {
  const float* data;
  const uint32_t* blocks;
  int capacity;
  bool edge;

  __device__ uint64_t operator[](int id) const {
    // The FP4 block bank groups eight local tokens. An overflow block pins
    // the final storage column, which still has to lie in the live window.
    if (blocks && !(blocks[id >> 8] & (1u << ((id >> 3) & 31))) &&
        !(edge && id == capacity - 1)) return 0;
    return ranked(data[id], id);
  }
};

template<int K, bool MaskBlocks>
__global__ void prefill_topk_kernel(const float* logits, int64_t pitch, int width,
    const int* starts, const int* lengths, int* output, int64_t out_pitch,
    const int* bank, int64_t bank_pitch, int bank_size) {
  constexpr int Capacity = 2 * K;
  using SampleSort = hipcub::BlockRadixSort<uint64_t, Threads, Samples / Threads>;
  using Sort = hipcub::BlockRadixSort<uint64_t, Threads, Capacity / Threads>;
  using Scan = hipcub::BlockScan<int, Threads>;
  __shared__ union {
    struct {
      union {
        typename SampleSort::TempStorage sample;
        typename Scan::TempStorage scan;
      } tmp;
      uint64_t candidates[Capacity];
    } selection;
    typename Sort::TempStorage sort;
  } storage;
  auto& tmp = storage.selection.tmp;
  auto& candidates = storage.selection.candidates;
  __shared__ uint64_t pivot;
  __shared__ int count, rank, hist[256];
  __shared__ uint32_t flags[MaskBlocks ? 257 : 1];
  const int t = threadIdx.x;
  const int64_t row = blockIdx.x;
  const int start = starts ? starts[row] : 0;
  const int length = lengths[row];
  int* out = output + row * out_pitch;
  if (start < 0 || start >= width || length <= 0 || length > width - start) {
    for (int i = t; i < K; i += Threads) out[i] = -1;
    return;
  }
  if constexpr (MaskBlocks) {
    const int num_blocks = (width - start + 7) / 8;
    for (int i = t; i <= num_blocks / 32; i += Threads) flags[i] = 0;
    __syncthreads();
    for (int i = t; i < bank_size; i += Threads) {
      const int block = min(num_blocks, bank[row * bank_pitch + i]);
      if (block >= 0) atomicOr(flags + (block >> 5), 1u << (block & 31));
    }
    __syncthreads();
  }
  const int edge_slot = (width - start + 7) / 8;
  Window window{logits + row * pitch + start, MaskBlocks ? flags : nullptr,
                width - start, MaskBlocks && (flags[edge_slot >> 5] & (1u << (edge_slot & 31)))};
  if (length <= K) {
    // Compact valid lanes in strictly increasing local order.
    int written = 0;
    for (int base = 0; base < length; base += Threads) {
      const int i = base + t;
      const int valid = i < length && window[i] != 0;
      int pos, total;
      Scan(tmp.scan).ExclusiveSum(valid, pos, total);
      if (valid) out[written + pos] = i;
      written += total;
      __syncthreads();
    }
    for (int i = written + t; i < K; i += Threads) out[i] = -1;
    return;
  }

  if (length <= Capacity) {
    for (int i = t; i < Capacity; i += Threads)
      candidates[i] = i < length ? window[i] : 0;
    if (!t) count = Capacity;
  } else {
    // Propose a boundary from stratified samples. The full scan certifies
    // the proposal and retains enough keys to finish in LDS.
    uint64_t sample[Samples / Threads];
    for (int j = 0; j < Samples / Threads; ++j)
      sample[j] = window[(int64_t(t + j * Threads) * length) / Samples];
    SampleSort(tmp.sample).SortDescending(sample);
    int target = min(Samples - 1, (K + K / 2) * Samples / length);
    if (t == target / (Samples / Threads)) pivot = sample[target % (Samples / Threads)];
    if (!t) count = 0;
    __syncthreads();
    const uint64_t proposed = pivot;
    for (int base = 0; base < length; base += Threads) {
      int i = base + t;
      uint64_t key = i < length ? window[i] : 0;
      bool keep = key && key >= proposed;
      int slot = adaptive::reserve_wave(keep, &count);
      if (keep && slot < Capacity) candidates[slot] = key;
    }
    __syncthreads();
    const bool retry = count > Capacity || (proposed != 0 && count < K);
    __syncthreads();
    if (retry) {
      // An adversarial row can defeat sampling. Find the exact kth score
      // byte by byte, then take the earliest required ties in source order.
      if (!t) { pivot = 0; rank = K; }
      __syncthreads();
      for (int shift = 24; shift >= 0; shift -= 8) {
        hist[t] = 0;
        __syncthreads();
        const uint32_t prefix = pivot;
        const uint32_t mask = shift == 24 ? 0 : UINT32_MAX << (shift + 8);
        for (int base = 0; base < length; base += Threads) {
          int i = base + t;
          uint32_t high = i < length ? window[i] >> 32 : 0;
          adaptive::histogram_add(hist, i < length && (high & mask) == prefix,
                                  (high >> shift) & 255);
        }
        __syncthreads();
        const int population = hist[255 - t];
        int above;
        Scan(tmp.scan).ExclusiveSum(population, above);
        const int remaining = rank;
        __syncthreads();
        if (above < remaining && remaining <= above + population) {
          pivot = prefix | (uint32_t(255 - t) << shift);
          rank = remaining - above;
        }
        __syncthreads();
      }
      if (!t) count = 0;
      __syncthreads();
      int equal_pos = K - rank;
      for (int base = 0; base < length; base += Threads) {
        int i = base + t;
        uint64_t key = i < length ? window[i] : 0;
        uint32_t high = key >> 32;
        bool strict = high > pivot;
        int slot = adaptive::reserve_wave(strict, &count);
        if (strict) candidates[slot] = key;
        int equal = i < length && high == pivot;
        int pos, total;
        Scan(tmp.scan).ExclusiveSum(equal, pos, total);
        if (equal && equal_pos + pos < K) candidates[equal_pos + pos] = key;
        equal_pos += total;
        __syncthreads();
      }
      if (!t) count = K;
    }
  }
  __syncthreads();
  uint64_t keys[Capacity / Threads];
  for (int j = 0; j < Capacity / Threads; ++j) {
    int i = t + j * Threads;
    keys[j] = i < count ? candidates[i] : 0;
  }
  __syncthreads();
  Sort(storage.sort).SortDescendingBlockedToStriped(keys);
  for (int j = 0; j < K / Threads; ++j)
    out[t + j * Threads] = keys[j] ? int(~uint32_t(keys[j])) : -1;
}

bool prefill_topk(const at::Tensor& scores, const c10::optional<at::Tensor>& starts,
    const at::Tensor& lengths, const at::Tensor& out,
    const c10::optional<at::Tensor>& bank, int64_t block_size) {
  if (!scores.is_cuda() || scores.dim() != 2 || scores.scalar_type() != at::kFloat ||
      scores.layout() != at::kStrided || scores.is_neg()) return false;
  int64_t rows = scores.size(0), width = scores.size(1);
  auto ints = [&](const at::Tensor& x) {
    return x.device() == scores.device() && x.layout() == at::kStrided &&
        x.scalar_type() == at::kInt && !x.is_neg() && x.size(0) == rows;
  };
  auto vector = [&](const at::Tensor& x) {
    return x.dim() == 1 && ints(x) && x.is_contiguous();
  };
  auto matrix = [&](const at::Tensor& x) {
    return x.dim() == 2 && ints(x) && x.stride(1) == 1 && x.stride(0) >= x.size(1);
  };
  if (width <= 0 || width > 65536 || rows > INT_MAX || scores.stride(1) != 1 ||
      scores.stride(0) < width || !vector(lengths) || (starts && !vector(*starts)) ||
      !matrix(out) || (bank && (!matrix(*bank) || block_size != 8 || bank->size(1) > INT_MAX)))
    return false;
  if (out.size(1) != 512 && out.size(1) != 1024 && out.size(1) != 2048) return false;
  if (!rows) return true;
  c10::cuda::CUDAGuard guard(scores.device());
  if (at::cuda::getCurrentDeviceProperties()->warpSize != 64) return false;
  auto stream = at::cuda::getCurrentCUDAStream();
  auto launch = [&](auto k, auto masked) {
    prefill_topk_kernel<k.value, masked.value><<<rows, Threads, 0, stream>>>(
        scores.data_ptr<float>(), scores.stride(0), width,
        starts ? starts->data_ptr<int>() : nullptr, lengths.data_ptr<int>(), out.data_ptr<int>(),
        out.stride(0), bank ? bank->data_ptr<int>() : nullptr,
        bank ? bank->stride(0) : 0, bank ? bank->size(1) : 0);
  };
  auto dispatch = [&](auto k) {
    if (bank) launch(k, std::true_type{});
    else launch(k, std::false_type{});
  };
  switch (out.size(1)) {
    case 512: dispatch(std::integral_constant<int, 512>{}); break;
    case 1024: dispatch(std::integral_constant<int, 1024>{}); break;
    case 2048: dispatch(std::integral_constant<int, 2048>{}); break;
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return true;
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("prefill_topk", &prefill_topk, "Select ordered window-local FP4 prefill indices into out");
}
