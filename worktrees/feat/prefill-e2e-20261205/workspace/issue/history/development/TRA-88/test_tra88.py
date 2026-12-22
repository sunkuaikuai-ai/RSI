#!/usr/bin/env python3
"""TRA-88 GPU Parity + Microbench Test Suite (Parts A, B, C).

Runs on a single free GPU on nmz30 inside container vllm_033_1126_laibao.
Uses isolated lane2 sources and isolated build directory under TRA-88/build.
"""
import importlib.util
import os
import sys
import time
import torch
import lightop
from torch.utils.cpp_extension import load_inline

BASE = "/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/prefill-e2e-20261205/workspace/issue/history/development"
LANE2 = f"{BASE}/_lanes/lane2"
BUILD_DIR = f"{BASE}/TRA-88/build"
os.makedirs(BUILD_DIR, exist_ok=True)

# Prepend lane2 packages so we test our isolated edits, never system copies
sys.path.insert(0, f"{LANE2}/adapter-das")
sys.path.insert(0, f"{LANE2}/vllm-hcu/adapter_extension/src")


def bench_ms(fn, warmup=10, iters=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def rms_norm_ref(x, w, eps):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()).to(x.dtype)


def test_part_a():
    print("\n================ TRA-88 Part A: MLA QKV_A RMSNorm + INT8 Quant ================")
    from hcu_adapter import rms_int8_scope

    device = torch.device("cuda")
    eps = 1e-6
    for num_tokens, q_cols, kv_cols in [
        (832, 1280, 512),
        (4096, 1280, 512),
        (6656, 1280, 512),
        (4096, 1536, 512),
    ]:
        torch.manual_seed(42)
        packed_orig = torch.randn(num_tokens, q_cols + kv_cols, device=device, dtype=torch.bfloat16)
        q_w = (1.0 + 0.1 * torch.randn(q_cols, device=device, dtype=torch.bfloat16)).contiguous()
        kv_w = (1.0 + 0.1 * torch.randn(kv_cols, device=device, dtype=torch.bfloat16)).contiguous()

        # Reference: vLLM unfused 2x rms_norm + scaled_int8_quant
        from vllm import _custom_ops as ops
        q_ref = rms_norm_ref(packed_orig[:, :q_cols], q_w, eps)
        kv_ref = rms_norm_ref(packed_orig[:, q_cols:], kv_w, eps)
        q_int8_ref, q_scale_ref, _ = ops.scaled_int8_quant(q_ref.contiguous(), symmetric=True)

        # Fused LightOp
        packed_fused = packed_orig.clone()
        q_int8, q_scales = lightop.mla_qkv_a_rms_norm_dynamic_per_token_quant_sglang(
            packed_input=packed_fused,
            q_weight=q_w,
            kv_weight=kv_w,
            q_epsilon=eps,
            kv_epsilon=eps,
        )
        qr_out, kv_out = packed_fused.split([q_cols, kv_cols], dim=-1)

        # Verify rms_int8_scope publish_qr / lookup
        with rms_int8_scope.attention_norm_scope():
            rms_int8_scope.publish_qr(qr_out, q_int8, q_scales)
            got = rms_int8_scope.lookup(qr_out)
            assert got is not None and got[0] is q_int8 and got[1] is q_scales

        q_max_diff = (qr_out.float() - q_ref.float()).abs().max().item()
        kv_max_diff = (kv_out.float() - kv_ref.float()).abs().max().item()
        int8_max_diff = (q_int8.to(torch.int16) - q_int8_ref.to(torch.int16)).abs().max().item()
        scale_rel = ((q_scales - q_scale_ref).abs() / q_scale_ref.clamp_min(1e-12)).max().item()
        assert q_max_diff <= 2e-2, f"q_max_diff={q_max_diff}"
        assert kv_max_diff <= 2e-2, f"kv_max_diff={kv_max_diff}"
        assert int8_max_diff <= 1, f"int8_max_diff={int8_max_diff}"
        assert scale_rel <= 2e-3, f"scale_rel={scale_rel}"

        # Benchmark baseline (2x vllm rms_norm + 1x contiguous + 1x per_token_dynamic_quant_int8)
        buf_q = torch.empty((num_tokens, q_cols), device=device, dtype=torch.bfloat16)
        buf_kv = torch.empty((num_tokens, kv_cols), device=device, dtype=torch.bfloat16)
        buf_i8 = torch.empty((num_tokens, q_cols), device=device, dtype=torch.int8)
        buf_sc = torch.empty((num_tokens, 1), device=device, dtype=torch.float32)

        def run_unfused():
            q_v, kv_v = packed_orig.split([q_cols, kv_cols], dim=-1)
            q_c = q_v.contiguous()
            kv_c = kv_v.contiguous()
            torch.ops._C.rms_norm(buf_q, q_c, q_w, eps)
            torch.ops._C.rms_norm(buf_kv, kv_c, kv_w, eps)
            ops.scaled_int8_quant(buf_q, symmetric=True)

        packed_bench = packed_orig.clone()

        def run_fused():
            lightop.mla_qkv_a_rms_norm_dynamic_per_token_quant_sglang(
                packed_input=packed_bench,
                q_weight=q_w,
                kv_weight=kv_w,
                q_epsilon=eps,
                kv_epsilon=eps,
            )

        t_unfused = bench_ms(run_unfused)
        t_fused = bench_ms(run_fused)
        print(
            f"  [{num_tokens}, {q_cols}+{kv_cols}]: unfused={t_unfused:.4f} ms -> "
            f"fused={t_fused:.4f} ms ({t_unfused/t_fused:.2f}x) | "
            f"q_diff={q_max_diff:.4f}, kv_diff={kv_max_diff:.4f}, "
            f"int8_diff={int8_max_diff}, scale_rel={scale_rel:.2e}"
        )


def test_part_b():
    print("\n================ TRA-88 Part B: Zero-Copy FlashMLA Output & In-Place rotate_bf16 ================")
    from hcu_adapter.kernels.mla_sparse_prefill_dtk import try_prefill, zero_copy_output_scope
    from hcu_vllm_das.fp4_indexer_lightop import rotate_bf16

    device = torch.device("cuda")
    # 1. Test zero-copy storage swap on [4096, 64, 512] BF16 (268 MB)
    s_q, h_q, d_v = 4096, 64, 512
    q = torch.randn(s_q, h_q, d_v, device=device, dtype=torch.bfloat16)
    kv = torch.randn(128, 1, d_v, device=device, dtype=torch.bfloat16)
    indices = torch.zeros(s_q, 1, 128, device=device, dtype=torch.int32)
    fake_result = torch.randn(s_q, h_q, d_v, device=device, dtype=torch.bfloat16)

    def fake_provider(q_, kv_, dense_, scale_, dv_, sink_, topk_len_):
        return fake_result, None, None

    # Baseline copy_
    root_copy = torch.empty_like(fake_result)
    view_copy = root_copy[0:]
    ok = try_prefill(q, kv, indices, None, 1.0, 512, 448, 64, None, view_copy, provider=fake_provider)
    assert ok and torch.equal(root_copy, fake_result)
    assert root_copy.data_ptr() != fake_result.data_ptr()

    # Zero-copy set_
    root_zc = torch.empty_like(fake_result)
    view_zc = root_zc[0:]
    with zero_copy_output_scope(root_zc):
        ok = try_prefill(q, kv, indices, None, 1.0, 512, 448, 64, None, view_zc, provider=fake_provider)
    assert ok and torch.equal(root_zc, fake_result)
    assert root_zc.data_ptr() == fake_result.data_ptr(), "Zero-copy swap did not activate!"

    # Partial slice fallback (must NOT swap root!)
    root_partial = torch.zeros_like(fake_result)
    sub_res = fake_result[:1024]
    def sub_provider(*args):
        return sub_res, None, None
    with zero_copy_output_scope(root_partial):
        ok = try_prefill(q[:1024], kv, indices[:1024], None, 1.0, 512, 448, 64, None,
                         root_partial[:1024], provider=sub_provider)
    assert ok and torch.equal(root_partial[:1024], sub_res)
    assert root_partial[1024:].abs().sum().item() == 0.0

    # Benchmark 268 MB copy_ vs set_
    dst_copy = torch.empty_like(fake_result)
    dst_zc = torch.empty_like(fake_result)
    t_copy = bench_ms(lambda: dst_copy.copy_(fake_result))
    t_set = bench_ms(lambda: dst_zc.set_(fake_result))
    print(f"  [4096, 64, 512] (268 MB): output.copy_={t_copy:.4f} ms -> root.set_={t_set:.4f} ms ({t_copy/max(t_set,1e-6):.1f}x) | bit-exact PASS")

    # 2. Test rotate_bf16 inplace=True vs inplace=False
    q_idx = torch.randn(4096, 64, 128, device=device, dtype=torch.bfloat16)
    pos = torch.arange(4096, device=device, dtype=torch.int32)
    rope = torch.randn(8192, 64, device=device, dtype=torch.bfloat16)
    out_clone = rotate_bf16(q_idx, pos, rope, inplace=False)
    q_in = q_idx.clone()
    out_inplace = rotate_bf16(q_in, pos, rope, inplace=True)
    assert out_inplace.data_ptr() == q_in.data_ptr()
    assert torch.equal(out_clone, out_inplace), "rotate_bf16 inplace mismatch!"
    t_rot_clone = bench_ms(lambda: rotate_bf16(q_idx, pos, rope, inplace=False))
    t_rot_in = bench_ms(lambda: rotate_bf16(q_in, pos, rope, inplace=True))
    print(f"  rotate_bf16 [4096, 64, 128]: clone={t_rot_clone:.4f} ms -> inplace={t_rot_in:.4f} ms ({t_rot_clone/t_rot_in:.2f}x) | bit-exact PASS")


def test_part_c():
    print("\n================ TRA-88 Part C: Wave-per-Row swiglu_clamp_quant HIP Kernel ================")
    # Compile isolated HIP extension containing our new swiglu_clamp_quant_2d_wave_kernel
    cuda_src = r"""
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
"""
    cpp_src = """
void launch_wave_2304(
    torch::Tensor input, torch::Tensor output, torch::Tensor scales,
    double limit, c10::optional<torch::Tensor> mask_m);
"""
    mod = load_inline(
        name="tra88_swiglu_wave_ext",
        cpp_sources=cpp_src,
        cuda_sources=cuda_src,
        functions=["launch_wave_2304"],
        build_directory=BUILD_DIR,
        extra_cuda_cflags=["-O3"],
        verbose=False,
    )

    device = torch.device("cuda")
    limit = 10.0
    for num_tokens, valid_tokens in [
        (4096, None),
        (32768, 32768),
        (65536, 53248),
        (65536, 65536),
    ]:
        torch.manual_seed(123)
        x = torch.randn(num_tokens, 4608, device=device, dtype=torch.bfloat16) * 3.0
        mask_t = (
            torch.tensor([valid_tokens], device=device, dtype=torch.int32)
            if valid_tokens is not None
            else None
        )
        out_ref = torch.empty((num_tokens, 2304), device=device, dtype=torch.int8)
        sc_ref = torch.empty((num_tokens, 1), device=device, dtype=torch.float32)
        out_new = torch.empty_like(out_ref)
        sc_new = torch.empty_like(sc_ref)

        # Call installed lightop op directly (preallocated, no Python alloc overhead)
        def run_ref():
            if mask_t is not None:
                lightop.op.fuse_silu_mul_clamp_quant(
                    x, out_ref, sc_ref, limit, False, None, mask_t, 4096, True
                )
            else:
                lightop.op.fuse_silu_mul_clamp_quant(
                    x, out_ref, sc_ref, limit, False, None, None, -1, True
                )

        def run_new():
            mod.launch_wave_2304(x, out_new, sc_new, limit, mask_t)

        run_ref()
        run_new()
        torch.cuda.synchronize()

        n_check = valid_tokens if valid_tokens is not None else num_tokens
        max_q_diff = (out_new[:n_check].to(torch.int16) - out_ref[:n_check].to(torch.int16)).abs().max().item()
        max_s_diff = (sc_new[:n_check] - sc_ref[:n_check]).abs().max().item()
        assert max_q_diff == 0, f"INT8 mismatch: max_q_diff={max_q_diff}"
        assert max_s_diff == 0.0, f"Scale mismatch: max_s_diff={max_s_diff}"

        t_ref = bench_ms(run_ref)
        t_new = bench_ms(run_new)
        tag = f"M={num_tokens}" + (f" (valid={valid_tokens})" if valid_tokens else "")
        print(
            f"  {tag}, D=2304: baseline={t_ref:.4f} ms -> wave_kernel={t_new:.4f} ms "
            f"({t_ref/t_new:.2f}x) | max_q_diff={max_q_diff}, max_s_diff={max_s_diff:.1e} (BIT-EXACT)"
        )


if __name__ == "__main__":
    print(f"Device: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).gcnArchName})")
    test_part_a()
    test_part_b()
    test_part_c()
    print("\nTRA-88 ALL TESTS PASSED!")
