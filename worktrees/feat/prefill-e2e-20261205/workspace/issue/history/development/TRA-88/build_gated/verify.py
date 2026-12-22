from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from statistics import median
import os

import lightop
import torch
from torch.utils.cpp_extension import load_inline

build = Path(__file__).resolve().parent
repo = Path(os.environ.get(
    "TRA88_LIGHTOP_REPO", str(build.parents[1] / "_fix3_wt/lightop")
))
source = repo / "csrc/kernels/gated_activation/fuse_silu_mul_clamp_quant.cu"
header = repo / "csrc/include/reduce.h"
if source.is_file():
    module = load_inline(
        "tra88_gated", cpp_sources="""
    namespace at::native {
    void fuse_silu_mul_clamp_quant(
        torch::Tensor&, torch::Tensor&, torch::Tensor&, double, bool,
        const c10::optional<torch::Tensor>&, const c10::optional<torch::Tensor>&,
        int, bool);
    }
    using at::native::fuse_silu_mul_clamp_quant;
    """,
        cuda_sources=source.read_text().replace(
            '#include "../../include/reduce.h"', header.read_text()),
        functions=["fuse_silu_mul_clamp_quant"], build_directory=str(build),
        extra_cuda_cflags=["-O3", "-DTORCH_VERSION_OVER_2120",
                           "--gpu-max-threads-per-block=1024",
                           "-mllvm", "-enable-num-vgprs-512=true",
                           "-DHIP_ENABLE_WARP_SYNC_BUILTINS=1"], verbose=True,
    )
else:
    spec = spec_from_file_location("tra88_gated", build / "tra88_gated.so")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)

if os.environ.get("TRA88_BUILD_ONLY") == "1":
    raise SystemExit
assert torch.cuda.device_count() == 1
print(torch.cuda.get_device_properties(0), flush=True)

def bench(call):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(40):
        call()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 40

torch.manual_seed(123)
for m, valid in [(4096, 4096), (8191, 8191), (8192, 8192),
                  (32768, 32768), (65536, 53248), (65536, 65536)]:
    x = torch.randn((m, 4608), device="cuda", dtype=torch.bfloat16) * 3
    mask = torch.tensor([valid], device="cuda", dtype=torch.int32)
    q = torch.full((m, 2304), -128, device="cuda", dtype=torch.int8)
    s = torch.full((m, 1), -1, device="cuda", dtype=torch.float32)
    q_new, s_new = q.clone(), s.clone()
    def stock():
        lightop.op.fuse_silu_mul_clamp_quant(x, q, s, 10, False, None, mask, 4096, True)
    def gated():
        module.fuse_silu_mul_clamp_quant(
            x, q_new, s_new, 10, False, None, mask, 4096, True)
    for _ in range(10):
        stock()
        gated()
    q_diff = (q.to(torch.int16) - q_new.to(torch.int16)).abs().max().item()
    s_diff = (s - s_new).abs().max().item()
    assert q_diff == 0 and s_diff == 0
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as prof:
        gated()
        torch.cuda.synchronize()
    names = [event.name for event in prof.events() if "swiglu_clamp_quant" in event.name]
    expected = "swiglu_clamp_quant_2d_wave_kernel" if m >= 8192 else "swiglu_clamp_quant_kernel"
    assert any(expected in name for name in names), names
    stock_samples = []
    gated_samples = []
    for repeat in range(6):
        if repeat % 2 == 0:
            stock_samples.append(bench(stock))
            gated_samples.append(bench(gated))
        else:
            gated_samples.append(bench(gated))
            stock_samples.append(bench(stock))
    ref, new = median(stock_samples), median(gated_samples)
    print(f"M={m} valid={valid} path={expected} stock={ref:.4f}ms "
          f"gated={new:.4f}ms speedup={ref/new:.3f}x "
          f"max_q_diff={q_diff} max_s_diff={s_diff}", flush=True)
