import time
import torch
import deepgemm
from deepgemm.configs.w4a8_masked_hipc import select_w4a8_hipc_masked_config
import sys

# Import _clamped_int8_2304 from isolated vllm-hcu clone
sys.path.insert(
    0,
    "/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/"
    "worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/"
    "_lanes/TRA-122/vllm-hcu/adapter_extension/src",
)
from hcu_vllm_das.moe.clamped_int8_triton import clamped_int8_2304

torch.manual_seed(42)
device = torch.device("cuda:0")
props = torch.cuda.get_device_properties(device)
print(f"Device: {props.name}, arch={props.gcnArchName}, CUs={props.multi_processor_count}, L2={props.L2_cache_size//1024//1024}MB")

# 1. Measure raw HBM bandwidth (read+write copy & read-only sum)
def bench_fn(fn, warmup=10, iters=50, use_graph=True):
    if use_graph:
        fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        torch.cuda.synchronize()
        for _ in range(warmup):
            g.replay()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            g.replay()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) * 1000.0 / iters
    else:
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
        return start.elapsed_time(end) * 1000.0 / iters

# Measure raw HBM BW with 512MB copy and 512MB float sum
buf_a = torch.empty((128 * 1024 * 1024,), dtype=torch.float32, device=device).fill_(1.0)
buf_b = torch.empty_like(buf_a)
copy_us = bench_fn(lambda: buf_b.copy_(buf_a), warmup=5, iters=30)
print(f"Raw HBM copy (512MB R + 512MB W = 1024MB): {copy_us:.2f} us -> {1024e-3 / (copy_us * 1e-6):.1f} GB/s")
buf_out = torch.empty((), dtype=torch.float32, device=device)
# 512MB read-only sum
sum_us = bench_fn(lambda: torch.sum(buf_a, dim=0, out=buf_out), warmup=5, iters=30)
print(f"Raw HBM read-only sum (512MB R): {sum_us:.2f} us -> {512e-3 / (sum_us * 1e-6):.1f} GB/s")
del buf_a, buf_b, buf_out
torch.cuda.empty_cache()

# 2. Construct realistic DSV4.1 Flash target MoE tensors
E = 48
M_pad = 2048
K13 = 5120
N13 = 4608
K2 = 2304
N2 = 5120

# Pack dummy weights with real HIPC packer
a1 = torch.randint(-127, 127, (E, M_pad, K13), dtype=torch.int8, device=device)
a1_scale = torch.rand((E, M_pad, 1), dtype=torch.float32, device=device) * 0.05 + 0.01

w13_raw = torch.randint(-128, 127, (E, N13, K13 // 2), dtype=torch.int8, device=device)
w13 = deepgemm.pack_w4a8_moe_hipc_weight(w13_raw)
w13_n32 = deepgemm.view_w4a8_moe_hipc_weight_n32_layout(w13)
w13_scale = torch.rand((E, N13, 1), dtype=torch.float32, device=device) * 0.01 + 0.001

w2_raw = torch.randint(-128, 127, (E, N2, K2 // 2), dtype=torch.int8, device=device)
w2 = deepgemm.pack_w4a8_moe_hipc_weight(w2_raw)
w2_n32 = deepgemm.view_w4a8_moe_hipc_weight_n32_layout(w2)
w2_scale = torch.rand((E, N2, 1), dtype=torch.float32, device=device) * 0.01 + 0.001

gateup = torch.empty((E, M_pad, N13), dtype=torch.bfloat16, device=device)
mid_i8 = torch.empty((E, M_pad, K2), dtype=torch.int8, device=device)
mid_scale = torch.empty((E, M_pad, 1), dtype=torch.float32, device=device)
out = torch.empty((E, M_pad, N2), dtype=torch.bfloat16, device=device)

# L2 flush buffer (32MB >> 8MB L2)
l2_flush_a = torch.empty((8 * 1024 * 1024,), dtype=torch.float32, device=device).fill_(1.0)
l2_flush_b = torch.empty_like(l2_flush_a)

# Note: W13 weights alone = 566.23MB (70x L2), W2 weights = 283.12MB (35x L2).
# So even without extra flush, W13 and W2 are Cold-L2 every call!
print(f"\nW13 weight bytes: {w13.numel()/1e6:.2f} MB; W2 weight bytes: {w2.numel()/1e6:.2f} MB; Total: {(w13.numel()+w2.numel())/1e6:.2f} MB")

# Count distributions
gen = torch.Generator(device="cpu").manual_seed(1234)
# uniform_3p75: 180 tokens across 48 experts (matches BS=30, DP=8, topk=6, E_global=384)
idx_u = torch.randint(0, E, (180,), generator=gen)
c_u = torch.bincount(idx_u, minlength=E).to(torch.int32).to(device)
# skewed_17: 44 active experts, 4 hot experts with 17..22 tokens
c_sk = c_u.clone()
c_sk[0] = 18; c_sk[7] = 20; c_sk[19] = 17; c_sk[33] = 22
# skewed_1hot: only 1 expert has 18, rest ~3-4
c_1hot = torch.full((E,), 4, dtype=torch.int32, device=device)
c_1hot[5] = 18

dists = {
    "all4": torch.full((E,), 4, dtype=torch.int32, device=device),
    "uniform_3p75": c_u,
    "skewed_1hot": c_1hot,
    "skewed_4hot": c_sk,
    "all16": torch.full((E,), 16, dtype=torch.int32, device=device),
    "all24": torch.full((E,), 24, dtype=torch.int32, device=device),
    "half_empty": torch.tensor([4 if i % 2 == 0 else 0 for i in range(E)], dtype=torch.int32, device=device),
}

for name, c in dists.items():
    nz = int((c > 0).sum())
    gt16 = int((c > 16).sum())
    print(f"Dist {name:14s}: sum={int(c.sum()):4d} active={nz:2d}/48 max={int(c.max()):2d} >16={gt16:2d}")

# 3. Stock baseline full pipeline (W13 + _clamped_int8_2304 + W2)
print("\n=== STOCK BASELINE (MODE=1162, PM=8, expected_m=16) ===")
cfg_stock = {"MODE": 1162, "PERSISTENT_MULTIPLIER": 8}
for name, counts in dists.items():
    w13_us = bench_fn(lambda: deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((a1, a1_scale), (w13_n32, w13_scale), gateup, counts, 16, config=cfg_stock), warmup=5, iters=30)
    # Run once to populate gateup with valid finite values for clamp_quant
    deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((a1, a1_scale), (w13_n32, w13_scale), gateup, counts, 16, config=cfg_stock)
    torch.cuda.synchronize()
    cq_us = bench_fn(lambda: clamped_int8_2304(gateup, counts, masked=True, expected_m=16, output=mid_i8), warmup=5, iters=40)
    mid_q, mid_s = clamped_int8_2304(gateup, counts, masked=True, expected_m=16, output=mid_i8)
    torch.cuda.synchronize()
    w2_us = bench_fn(lambda: deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((mid_q, mid_s), (w2_n32, w2_scale), out, counts, 16, config=cfg_stock), warmup=5, iters=30)
    def full_step():
        deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((a1, a1_scale), (w13_n32, w13_scale), gateup, counts, 16, config=cfg_stock)
        mq, ms = clamped_int8_2304(gateup, counts, masked=True, expected_m=16, output=mid_i8)
        deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((mq, ms), (w2_n32, w2_scale), out, counts, 16, config=cfg_stock)
    tot_us = bench_fn(full_step, warmup=5, iters=25)
    bw13 = (w13.numel() * (int((counts > 0).sum()) / E)) / (w13_us * 1e-6) / 1e9
    bw2 = (w2.numel() * (int((counts > 0).sum()) / E)) / (w2_us * 1e-6) / 1e9
    print(f"  {name:14s}: W13={w13_us:6.2f}us ({bw13:6.1f} GB/s)  CQ={cq_us:5.2f}us  W2={w2_us:6.2f}us ({bw2:6.1f} GB/s)  E2E={tot_us:6.2f}us  40L={tot_us*40/1000:.3f}ms")

# 4. Sweep all existing deepgemm modes & persistent multipliers on all4, uniform_3p75, skewed_4hot!
print("\n=== SWEEP EXISTING DEEPGEMM MODES (W13: 5120->4608, W2: 2304->5120) ===")
modes_persistent = [
    (1161, [1, 2, 3, 4, 6, 8, 12]),
    (1162, [1, 2, 3, 4, 6, 8, 12]),
    (1164, [1, 2, 3, 4, 6, 8]),
    (1321, [1, 2, 3, 4, 6, 8]),
    (1322, [1, 2, 3, 4, 6, 8]),
    (1324, [1, 2, 3, 4]),
    (1641, [1, 2, 4, 8]),
    (1642, [1, 2, 4, 8]),
    (1643, [1, 2, 4, 8]),
    (1662, [1, 2, 4, 8]),
    (1663, [1, 2, 4, 8]),
]
# Note: N=4608: /128=36, /256=18, /384=12, /512=9 (all exact!)
# Note: N=5120: /128=40, /256=20, /384=13.33 (NOT divisible by 384!), /512=10 (exact!)
# Also test non-persistent mode 1002 (BM64, N_LOOP=4)
test_dists = ["all4", "uniform_3p75", "skewed_4hot"]
print("\n--- W13 (E=48, K=5120, N=4608) ---")
print(f"{'Mode':>6s} {'PM':>3s} | " + " | ".join(f"{d:>12s}" for d in test_dists))
for mode, pms in modes_persistent:
    for pm in pms:
        cfg = {"MODE": mode, "PERSISTENT_MULTIPLIER": pm}
        vals = []
        for d in test_dists:
            try:
                us = bench_fn(lambda c=dists[d], cf=cfg: deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((a1, a1_scale), (w13_n32, w13_scale), gateup, c, 16, config=cf), warmup=3, iters=15)
                vals.append(f"{us:9.2f} us")
            except Exception as e:
                vals.append(f"{'ERR':>12s}")
        print(f"{mode:6d} {pm:3d} | " + " | ".join(vals))

print("\n--- W2 (E=48, K=2304, N=5120) ---")
print(f"{'Mode':>6s} {'PM':>3s} | " + " | ".join(f"{d:>12s}" for d in test_dists))
for mode, pms in modes_persistent:
    if mode in (1643, 1663):
        continue
    for pm in pms:
        cfg = {"MODE": mode, "PERSISTENT_MULTIPLIER": pm}
        vals = []
        for d in test_dists:
            try:
                us = bench_fn(lambda c=dists[d], cf=cfg: deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((mid_i8, mid_scale), (w2_n32, w2_scale), out, c, 16, config=cf), warmup=3, iters=15)
                vals.append(f"{us:9.2f} us")
            except Exception as e:
                vals.append(f"{'ERR':>12s}")
        print(f"{mode:6d} {pm:3d} | " + " | ".join(vals))
