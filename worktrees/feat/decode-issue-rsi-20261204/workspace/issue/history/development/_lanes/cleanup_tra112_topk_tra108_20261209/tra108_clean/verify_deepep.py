import os
import re
import subprocess
import sys
from pathlib import Path
from sysconfig import get_paths
import torch

OUT = Path("/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/_lanes/cleanup_tra112_topk_tra108_20261209")
DEEPEP = OUT / "src/DeepEP"
BASE = Path("/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204")

sys.path.insert(0, str(DEEPEP))
import deep_ep
from deep_ep import deep_ep_cpp

assert str(deep_ep.__file__).startswith(str(DEEPEP)), f"Imported wrong deep_ep: {deep_ep.__file__}"
assert str(deep_ep_cpp.__file__).startswith(str(DEEPEP)), f"Imported wrong deep_ep_cpp: {deep_ep_cpp.__file__}"
print("Imported deep_ep:", deep_ep.__file__)
print("Imported deep_ep_cpp:", deep_ep_cpp.__file__)

# 1. API symbols check
for attr in ("set_low_latency_layout_num_experts", "get_low_latency_layout_num_experts", "get_low_latency_buffer_idx"):
    assert hasattr(deep_ep.Buffer, attr), f"Missing Buffer.{attr}"
    assert hasattr(deep_ep_cpp.Buffer, attr), f"Missing C++ Buffer.{attr}"
print("Buffer pinned-layout methods present: OK")

# 2. Host + Device IR/Kernel symbol audit on release build
so_path = Path(deep_ep_cpp.__file__)
nm_out = subprocess.check_output(["nm", "-C", str(so_path)], text=True, stderr=subprocess.STDOUT)
expected_kernels = [
    "dispatch_ipc_fast",
    "combine_ipc_fast",
    "dispatch_send_ipc_fast_kernel",
    "dispatch_recv_ipc_fast_kernel",
    "dispatch_full_ipc_fast_kernel",
    "combine_send_ipc_fast_kernel",
    "combine_recv_ipc_fast_kernel",
    "combine_full_ipc_fast_kernel",
    "set_low_latency_layout_num_experts",
]
for sym in expected_kernels:
    assert sym in nm_out, f"Missing symbol {sym} in {so_path}"
print("Host/stub symbols in deep_ep_cpp.so: ALL PRESENT")


def inspect_ll_obj_ir(obj_path: Path):
    bc_path = Path("/tmp/ll_inspect_gfx938.bc")
    if bc_path.exists():
        bc_path.unlink()
    subprocess.run([
        "/opt/dtk/aillvm/bin/clang-offload-bundler",
        "--type=o",
        "--targets=hipv4-amdgcn-amd-amdhsa--gfx938",
        f"--input={obj_path}",
        f"--output={bc_path}",
        "--unbundle",
    ], check=True)
    llvm_dis = "/opt/dtk/aillvm/bin/llvm-dis"
    if not os.path.exists(llvm_dis):
        llvm_dis = "/opt/dtk/llvm/bin/llvm-dis"
    ir = subprocess.check_output([llvm_dis, str(bc_path), "-o", "-"], text=True)
    bc_path.unlink()
    # Extract IR bodies for each *ipc_fast_kernel* definition
    bodies = {}
    cur_name = None
    cur_lines = []
    for line in ir.splitlines():
        if line.startswith("define ") and "ipc_fast_kernel" in line:
            cur_name = line
            cur_lines = [line]
        elif cur_name is not None:
            cur_lines.append(line)
            if line.strip() == "}":
                bodies[cur_name] = "\n".join(cur_lines)
                cur_name = None
                cur_lines = []
    return ir, bodies


def find_timeout_str_syms(ir_text: str):
    syms = []
    for ln in ir_text.splitlines():
        if "Warning: DeepEP timeout for combine receive" in ln and ln.startswith("@"):
            syms.append(ln.split("=")[0].strip())
    return syms


rel_ir, rel_bodies = inspect_ll_obj_ir(DEEPEP / "build_/internode_ll.o")
rel_timeout_syms = find_timeout_str_syms(rel_ir)
for k in (
    "dispatch_send_ipc_fast_kernel",
    "dispatch_recv_ipc_fast_kernel",
    "dispatch_full_ipc_fast_kernel",
    "combine_send_ipc_fast_kernel",
    "combine_recv_ipc_fast_kernel",
    "combine_full_ipc_fast_kernel",
):
    assert any(k in name for name in rel_bodies), f"Device kernel {k} missing from release gfx938 IR"

printf_hits = []
for name, body in rel_bodies.items():
    if any(tok in body.lower() for tok in ("printf", "hostcall", "__ockl_fprintf")) or any(s in body for s in rel_timeout_syms):
        printf_hits.append(name)
assert not printf_hits, f"Unexpected timeout printf/hostcall in release ipc_fast kernels: {printf_hits}"
print(f"Release gfx938 device IR audit: {len(rel_bodies)} ipc_fast kernels -> ZERO timeout printf/hostcall refs (str_syms={rel_timeout_syms})")

# 3. Verify -DDEEPEP_IPC_DEBUG=1 compiles cleanly AND references timeout warning ONLY in kHasStats=true combine ipc_fast kernels
tmp_dbg_o = Path("/tmp/test_internode_ll_ipc_debug.o")
if tmp_dbg_o.exists():
    tmp_dbg_o.unlink()
shmem = BASE / "workspace/issue/history/development/_lanes/TRA-108-v3/DeepEP/third-party/rocshmem_install"
inc = [
    f"-I{DEEPEP}/csrc/",
    f"-I{shmem}/include/",
    "-I/opt/mpi/include",
    f"-I{get_paths()['platlib']}/torch/include",
    f"-I{get_paths()['platlib']}/torch/include/torch/csrc/api/include",
    f"-I{get_paths()['platlib']}/torch/include/TH",
    f"-I{get_paths()['platlib']}/torch/include/THC",
    f"-I{get_paths()['platlib']}/torch/include/THH",
    "-I/opt/dtk/include",
    f"-I{get_paths()['include']}",
]
subprocess.run([
    "hipcc", "-DDEEPEP_IPC_DEBUG=1", *inc, "-c",
    str(DEEPEP / "csrc/kernels/internode_ll.cu"), "-o", str(tmp_dbg_o),
    "-fPIC", "-D__HIP_PLATFORM_AMD__=1", "-DUSE_ROCM=1", "-DHIPBLAS_V2",
    "-DCUDA_HAS_FP16=1", "-O3", "-fgpu-rdc", "-D_GLIBCXX_USE_CXX11_ABI=1",
    "--offload-arch=gfx938", "-std=c++17", "-Wno-return-type",
], check=True)
dbg_ir, dbg_bodies = inspect_ll_obj_ir(tmp_dbg_o)
tmp_dbg_o.unlink()
dbg_timeout_syms = find_timeout_str_syms(dbg_ir)
dbg_stats_printf = [
    n for n, b in dbg_bodies.items()
    if "combine" in n and "Lb1E" in n and any(s in b for s in dbg_timeout_syms)
]
dbg_nostats_printf = [
    n for n, b in dbg_bodies.items()
    if "combine" in n and "Lb0E" in n and any(s in b for s in dbg_timeout_syms)
]
assert dbg_stats_printf and not dbg_nostats_printf, (
    f"Expected timeout warning ONLY in kHasStats=true: stats={len(dbg_stats_printf)}, nostats={len(dbg_nostats_printf)}"
)
print(f"-DDEEPEP_IPC_DEBUG=1 verification: builds cleanly, timeout string referenced ONLY in kHasStats=true ({len(dbg_stats_printf)} kernels, 0 in kHasStats=false)")

# 4. 1-GPU live torch + deep_ep.Buffer low-latency buffer sanity check (1 rank)
import torch.distributed as dist
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29547")
os.environ.setdefault("RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")
dist.init_process_group(backend="gloo", rank=0, world_size=1)
try:
    num_rdma_bytes = deep_ep.Buffer.get_low_latency_rdma_size_hint(
        num_max_dispatch_tokens_per_rank=16, hidden=5120, num_ranks=1, num_experts=384
    )
    buf = deep_ep.Buffer(
        dist.group.WORLD,
        num_nvl_bytes=0,
        num_rdma_bytes=num_rdma_bytes,
        low_latency_mode=True,
        num_qps_per_rank=384,
        allow_nvlink_for_low_latency_mode=True,
        allow_mnnvl=False,
        explicitly_destroy=True,
    )
    assert buf.get_low_latency_layout_num_experts() == 0
    buf.set_low_latency_layout_num_experts(384)
    assert buf.get_low_latency_layout_num_experts() == 384
    buf.clean_low_latency_buffer(16, 5120, 384, quant_group_size=0, num_topk=6)
    x = torch.randn((4, 5120), dtype=torch.bfloat16, device="cuda:0")
    topk_idx = torch.randint(0, 384, (4, 6), dtype=torch.int64, device="cuda:0")
    topk_w = torch.ones((4, 6), dtype=torch.float32, device="cuda:0") / 6.0
    recv_x, recv_count, handle, event, hook = buf.low_latency_dispatch(
        x, topk_idx, topk_w, num_max_dispatch_tokens_per_rank=16, num_experts=384,
        quant_type=0, quant_group_size=0,
    )
    comb_x, _, _ = buf.low_latency_combine(
        recv_x, topk_idx, topk_w, handle
    )
    torch.cuda.synchronize()
    assert comb_x.shape == x.shape
    max_err = (comb_x.float() - x.float()).abs().max().item()
    assert max_err < 5e-2, f"1-GPU roundtrip mismatch: {max_err}"
    assert buf.get_low_latency_buffer_idx() in (0, 1)
    buf.destroy()
    print(f"1-GPU live deep_ep.Buffer dispatch+combine+pinned_layout sanity: PASS (rdma_bytes={num_rdma_bytes}, max_err={max_err:.6f})")
finally:
    dist.destroy_process_group()
