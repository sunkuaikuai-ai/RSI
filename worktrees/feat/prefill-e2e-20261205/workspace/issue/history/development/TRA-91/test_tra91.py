#!/usr/bin/env python3
"""TRA-91 GPU Parity + Microbench Test Suite (RoPE/InvRoPE + Vectorized Page Copy).

Runs on a single free GPU on nmz30 inside container vllm_033_1126_laibao.
Uses isolated lane2 sources and isolated build directory under TRA-91/build.
"""
import os
import sys
import torch
from torch.utils.cpp_extension import load

BASE = "/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/prefill-e2e-20261205/workspace/issue/history/development"
MAIN = "/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/prefill-e2e-20261205"
LANE2 = f"{BASE}/_lanes/lane2"
BUILD_DIR = f"{BASE}/TRA-91/build"
os.makedirs(BUILD_DIR, exist_ok=True)
os.environ["TORCH_EXTENSIONS_DIR"] = BUILD_DIR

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


def load_baseline_inv_rope():
    """Compile the unmodified baseline inverse_rope.cu into an isolated build dir for A/B timing."""
    bdir = f"{BUILD_DIR}/baseline_inv_rope"
    os.makedirs(bdir, exist_ok=True)
    src_cu = f"{MAIN}/vllm-hcu/adapter_extension/src/hcu_vllm_das/csrc/inverse_rope.cu"
    # Stage into bdir with a distinct op namespace so it never collides with lane2
    cu_txt = open(src_cu).read().replace("deepseek_v4_inv_rope", "baseline_inv_rope")
    cpp_txt = """
#include <torch/extension.h>
void baseline_inv_rope(torch::Tensor& rope, const torch::Tensor& positions,
                       const torch::Tensor& cos_sin_cache, bool fuse_cosine);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("baseline_inv_rope", &baseline_inv_rope);
}
"""
    cu_path = f"{bdir}/baseline_inv_rope.cu"
    cpp_path = f"{bdir}/baseline_inv_rope.cpp"
    if not os.path.exists(cu_path) or open(cu_path).read() != cu_txt:
        open(cu_path, "w").write(cu_txt)
    if not os.path.exists(cpp_path) or open(cpp_path).read() != cpp_txt:
        open(cpp_path, "w").write(cpp_txt)
    return load(
        name="tra91_baseline_inv_rope",
        sources=[cpp_path, cu_path],
        build_directory=bdir,
        extra_cuda_cflags=["-O3", "-ffp-contract=off"],
        verbose=False,
    ).baseline_inv_rope


def test_part1_inv_rope():
    print("\n================ TRA-91 Part 1: Token-Tiled Vectorized InvRoPE / PCP Q RoPE ================")
    from hcu_vllm_das.inverse_rope_hcu import load_operator

    base_op = load_baseline_inv_rope()
    new_op = load_operator()
    device = torch.device("cuda")
    max_pos = 131072
    cos_sin = torch.randn(max_pos, 64, device=device, dtype=torch.float32)

    for num_tokens in [4096, 6656, 16384, 65536]:
        torch.manual_seed(7)
        x_orig = torch.randn(num_tokens, 64, 512, device=device, dtype=torch.bfloat16)
        pos = torch.arange(num_tokens, device=device, dtype=torch.int64)

        for fuse_cosine in (True, False):
            x_base = x_orig.clone()
            x_new = x_orig.clone()
            base_op(x_base[..., -64:], pos, cos_sin, fuse_cosine)
            new_op(x_new[..., -64:], pos, cos_sin, fuse_cosine)
            torch.cuda.synchronize()
            assert torch.equal(x_base, x_new), (
                f"InvRoPE mismatch at T={num_tokens}, fuse_cosine={fuse_cosine}!"
            )

            t_base = bench_ms(lambda: base_op(x_base[..., -64:], pos, cos_sin, fuse_cosine))
            t_new = bench_ms(lambda: new_op(x_new[..., -64:], pos, cos_sin, fuse_cosine))
            print(
                f"  T={num_tokens:5d}, H=64, D=512 (fuse_cosine={str(fuse_cosine):5s}): "
                f"baseline={t_base:.4f} ms -> tiled={t_new:.4f} ms ({t_base/t_new:.2f}x) | BIT-EXACT PASS"
            )


def test_part2_fwd_rope():
    print("\n================ TRA-91 Part 2: Fused Forward GPT-J RoPE (rotate_bf16) ================")
    from hcu_vllm_das.fp4_indexer_lightop import rotate_bf16

    def ref_rotate_bf16(q, positions, rope):
        pairs = q[..., -64:].float().reshape(*q.shape[:2], 32, 2)
        cs = rope.index_select(0, positions.long()).float().unsqueeze(1)
        even, odd = pairs[..., 0], pairs[..., 1]
        out = q.clone()
        out[..., -64:] = torch.stack(
            (even * cs[..., :32] - odd * cs[..., 32:],
             odd * cs[..., :32] + even * cs[..., 32:]), -1
        ).flatten(-2).bfloat16()
        return out

    device = torch.device("cuda")
    rope = torch.randn(131072, 64, device=device, dtype=torch.bfloat16)

    with torch.inference_mode():
        for num_tokens in [4096, 16384, 65536]:
            torch.manual_seed(11)
            q = torch.randn(num_tokens, 64, 128, device=device, dtype=torch.bfloat16)
            pos = torch.arange(num_tokens, device=device, dtype=torch.int32)

            ref = ref_rotate_bf16(q, pos, rope)
            got = rotate_bf16(q, pos, rope)
            torch.cuda.synchronize()
            # Check exact match or <=1 BF16 ULP
            exact = torch.equal(ref, got)
            max_diff = (ref.float() - got.float()).abs().max().item()
            assert max_diff <= 1e-2, f"rotate_bf16 max_diff={max_diff}"

            t_ref = bench_ms(lambda: ref_rotate_bf16(q, pos, rope))
            t_new = bench_ms(lambda: rotate_bf16(q, pos, rope))
            print(
                f"  T={num_tokens:5d}, H=64, D=128: unfused={t_ref:.4f} ms -> fused={t_new:.4f} ms "
                f"({t_ref/t_new:.2f}x) | exact={exact}, max_diff={max_diff:.2e}"
            )


def test_part3_page_copy():
    print("\n================ TRA-91 Part 3: 16B Vectorized Row Gather/Scatter (_broadcast_pages) ================")
    from hcu_vllm_das.inverse_rope_hcu import load_row_copy_operators

    gather_u128, scatter_u128 = load_row_copy_operators()
    device = torch.device("cuda")

    for label, num_blocks, pages, page_bytes in [
        ("FP4 Indexer (4352B)", 2048, 256, 4352),
        ("SWA / KV Cache (32KB)", 2048, 256, 32768),
        ("Compressed KV (64KB)", 2048, 512, 65536),
    ]:
        torch.manual_seed(19)
        pool_ref = torch.randint(0, 256, (num_blocks, page_bytes), device=device, dtype=torch.uint8)
        pool_new = pool_ref.clone()
        ids = torch.randperm(num_blocks, device=device, dtype=torch.int64)[:pages].contiguous()
        wire_ref = torch.empty((pages, page_bytes), device=device, dtype=torch.uint8)
        wire_new = torch.empty((pages, page_bytes), device=device, dtype=torch.uint8)

        # Gather parity
        torch.index_select(pool_ref, 0, ids, out=wire_ref)
        gather_u128(pool_new, ids, wire_new)
        torch.cuda.synchronize()
        assert torch.equal(wire_ref, wire_new), f"Gather mismatch for {label}"

        # Scatter parity
        payload = torch.randint(0, 256, (pages, page_bytes), device=device, dtype=torch.uint8)
        pool_ref.index_copy_(0, ids, payload)
        scatter_u128(pool_new, ids, payload)
        torch.cuda.synchronize()
        assert torch.equal(pool_ref, pool_new), f"Scatter mismatch for {label}"

        t_g_ref = bench_ms(lambda: torch.index_select(pool_ref, 0, ids, out=wire_ref))
        t_g_new = bench_ms(lambda: gather_u128(pool_new, ids, wire_new))
        t_s_ref = bench_ms(lambda: pool_ref.index_copy_(0, ids, payload))
        t_s_new = bench_ms(lambda: scatter_u128(pool_new, ids, payload))
        print(
            f"  {label:22s} ({pages:3d} pages): "
            f"gather {t_g_ref:.4f} -> {t_g_new:.4f} ms ({t_g_ref/t_g_new:.2f}x) | "
            f"scatter {t_s_ref:.4f} -> {t_s_new:.4f} ms ({t_s_ref/t_s_new:.2f}x) | BIT-EXACT PASS"
        )


if __name__ == "__main__":
    print(f"Device: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).gcnArchName})")
    test_part1_inv_rope()
    test_part2_fwd_rope()
    test_part3_page_copy()
    print("\nTRA-91 ALL TESTS PASSED!")
