"""Run from the shared host: python3 test_tra132.py [--build-only].

The host stages the two base revisions, gates GPU 7, then starts one container
process. All JIT sources, binaries and temporary files live in the lane output.
"""
import argparse
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import sys

OUT = Path(__file__).resolve().parent
LANE = OUT.parent / "_lanes_20261210_batch2" / "TRA-132"
DAS = Path("adapter_extension/src/hcu_vllm_das")
INV = DAS / "csrc/inverse_rope.cu"
KV = Path("csrc/kernels/kvcache/fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert_pcp_kernel.cu")
BUILD = OUT / "build"
FLAG = "HCU_INV_ROPE_TOKEN_TILED"


def stage(path, data):
    if not path.exists() or path.read_bytes() != data:
        path.write_bytes(data)


def host(build_only):
    for repo, rev, path, name in (
        ("vllm-hcu", "f201e578738e91df54327605083b72c86379ef74", INV, "base_inv"),
        ("lightop", "a190be7af48e41dae522c29743795a406e9664f1", KV, "base_kv"),
    ):
        d = BUILD / name
        d.mkdir(parents=True, exist_ok=True)
        data = subprocess.check_output(["git", "-C", LANE / repo, "show", f"{rev}:{path}"])
        stage(d / path.name, data)
    (BUILD / "tmp").mkdir(exist_ok=True)
    cmd = ["docker", "exec"]
    for value in ("HIP_VISIBLE_DEVICES=7", f"TORCH_EXTENSIONS_DIR={OUT}/torch_ext",
                  f"PYTHONPATH={LANE}/vllm-hcu/{DAS.parent}:{BUILD}",
                  "PYTHONDONTWRITEBYTECODE=1", f"TMPDIR={BUILD}/tmp", "MAX_JOBS=3",
                  "PYTORCH_ROCM_ARCH=gfx938", f"XDG_CACHE_HOME={BUILD}/cache"):
        cmd.extend(["-e", value])
    cmd += ["vllm_033_1126_laibao", "timeout", "30m", "python3", "-u",
            str(OUT / "test_tra132.py"), "--worker"]
    if build_only:
        cmd.append("--build-only")
    guard = """
set -eu
snap=$(/opt/hyhal/bin/hy-smi --showpids)
echo "$snap"
case "$snap" in *'End of SMI Log'*) ;; *) echo 'incomplete smi'; exit 74;; esac
if echo "$snap" | grep -E 'HCU Index:' | grep -Eq '(^|[^0-9])7([^0-9]|$)'; then
    echo 'BLOCKED: external KFD on HCU Index 7'; exit 75
fi
"""
    return subprocess.run(["ssh", "-o", "BatchMode=yes", "nmz30", "bash", "-s"],
                          input=guard + "exec " + shlex.join(cmd) + "\n", text=True).returncode


def build():
    import torch
    from torch.utils.cpp_extension import load
    from hcu_vllm_das import inverse_rope_hcu
    assert Path(inverse_rope_hcu.__file__).resolve().parent == (LANE / "vllm-hcu" / DAS).resolve()
    print("LOAD_MEMORY", memory_trial(inverse_rope_hcu.load_operator, 1), flush=True)
    op = inverse_rope_hcu.load_operator()
    refs = []
    for name, filename in (("base_inv", INV.name), ("base_kv", KV.name), ("trial_kv", KV.name)):
        d = BUILD / name
        d.mkdir(exist_ok=True)
        if name == "trial_kv":
            # Offline-only experiment, retained after dropping the LightOp change.
            measured = (BUILD / "measured_lightop.cu").read_bytes()
            assert hashlib.sha256(measured).hexdigest() == "c2a50d68f2c8973073a67f33bc558d6870c44cd288a2d0b2803bc1cb1aae684c"
            stage(d / KV.name, measured)
        if name == "base_inv":
            binding = """
void deepseek_v4_inv_rope(at::Tensor&, const at::Tensor&, const at::Tensor&, bool);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("run", &deepseek_v4_inv_rope); }
"""
            flags = ["-O3", "-ffp-contract=off"]
        else:
            func = KV.stem.removesuffix("_kernel")
            sig = "(at::Tensor&,const at::Tensor&,at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,double,int64_t);"
            binding = ("namespace at { namespace native {void " + func + sig +
                       "void " + func + "_int32" + sig + "}}\n" +
                       'PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("i64",&at::native::' +
                       func + ');m.def("i32",&at::native::' + func + "_int32);}")
            flags = ["-O3", "-mllvm", "-enable-num-vgprs-512=true"]
        wrapper = d / "binding.cpp"
        stage(wrapper, ("#include <torch/extension.h>\n" + binding).encode())
        mod = load(name="tra132_" + name, sources=[str(wrapper), str(d / filename)],
                   extra_cuda_cflags=flags, extra_ldflags=["-Wl,-Bsymbolic-functions"],
                   build_directory=str(d), verbose=False)
        refs.append(mod)
        print("BUILT", mod.__file__, flush=True)
    print("PROVIDER", inverse_rope_hcu.__file__, "op", op, flush=True)
    return op, *refs


def memory_trial(fn, repeats=16):
    import torch
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    stats = torch.cuda.memory_stats()
    alloc = torch.cuda.memory_allocated()
    reserved = torch.cuda.memory_reserved()
    for _ in range(repeats):
        fn()
    torch.cuda.synchronize()
    after = torch.cuda.memory_stats()
    result = {
        "allocated_delta": torch.cuda.memory_allocated() - alloc,
        "reserved_delta": torch.cuda.memory_reserved() - reserved,
        "peak_alloc_delta": torch.cuda.max_memory_allocated() - alloc,
        "peak_reserved_delta": torch.cuda.max_memory_reserved() - reserved,
        "alloc_calls": after["allocation.all.allocated"] - stats["allocation.all.allocated"],
        "retries": after["num_alloc_retries"] - stats["num_alloc_retries"],
        "oom": after["num_ooms"] - stats["num_ooms"],
    }
    assert not any(result.values()), result
    return result


def paired_times(fns, reset, repeats=11, batch=8):
    # Graphs keep Python dispatch out of short GPU intervals. Restore inputs
    # before every warmup and timed replay on the same stream.
    import torch
    import statistics
    graphs = []
    for fn in fns:
        reset()
        fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(batch):
                fn()
        graphs.append(g)
        for _ in range(3):
            reset()
            g.replay()
    times = [[], []]
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for i in range(repeats):
        for j in (i % 2, 1 - i % 2):
            reset()
            start.record()
            graphs[j].replay()
            end.record()
            end.synchronize()
            times[j].append(start.elapsed_time(end) / batch)
    return [statistics.median(t) for t in times]


def setmode(enabled):
    if enabled:
        os.environ.pop(FLAG, None)
    else:
        os.environ[FLAG] = "0"


def equal_storage(a, b):
    # Include untouched NoPE, head/token padding and offset guards.
    import torch
    for x, y in zip(a.reshape(-1).split(8 << 20), b.reshape(-1).split(8 << 20)):
        assert torch.equal(x, y) and torch.equal(x.view(torch.int16), y.view(torch.int16))


def inverse_case(op, ref, tokens, heads, pitch, gap, offset, benchmark, all_dtypes=True):
    import torch
    import json
    token_stride = heads * pitch + gap
    backing = torch.full((tokens * token_stride + offset + 1,), 7,
                         dtype=torch.bfloat16, device="cuda")
    def tail(buf):
        return buf.as_strided((tokens, heads, 64), (token_stride, pitch, 1), offset)
    x = tail(backing)
    x.normal_()
    expected = backing.clone()
    y = tail(expected)
    original = x.clone()
    angles = torch.randn(tokens + 1, 32, device="cuda")
    cache = torch.empty((tokens + 1, 67), device="cuda")[:, 1:65]
    cache[:, :32] = angles.cos()
    cache[:, 32:] = angles.sin()
    for dtype in ((torch.int32, torch.int64) if all_dtypes else (torch.int64,)):
        # Reverse positions and include the final valid row.
        pos = torch.arange(tokens, 0, -1, device="cuda", dtype=dtype)
        for fuse in (False, True):
            x.copy_(original)
            y.copy_(original)
            ref.run(y, pos, cache, fuse)
            setmode(True)
            op(x, pos, cache, fuse)
            equal_storage(backing, expected)
            x.copy_(original)
            setmode(False)
            op(x, pos, cache, fuse)
            equal_storage(backing, expected)
            setmode(True)
            mem = memory_trial(lambda: op(x, pos, cache, fuse))
            row = dict(t=tokens, h=heads, head_pitch=pitch, token_gap=gap, offset=offset,
                       dtype=str(dtype), fuse=fuse, equal=True, memory=mem)
            if benchmark:
                def bench(enabled):
                    setmode(enabled)
                    op(x, pos, cache, fuse)
                before, after = paired_times((lambda: bench(False), lambda: bench(True)),
                                             lambda: x.copy_(original))
                row.update(old_ms=before, new_ms=after)
            print("INV", json.dumps(row), flush=True)
    setmode(True)


def kv_case(base, trial, global_tokens, slots32, edge=False, half=False):
    import torch
    import json
    nq = global_tokens // 8 if not edge else 13
    heads, page = (64, 64) if not edge else (7, 16)
    q = torch.randn(nq, heads, 512, dtype=torch.float16 if half else torch.bfloat16, device="cuda")
    source = q.clone()
    q_ref = q.clone()
    kv = torch.randn(global_tokens, 528 if edge else 512, dtype=q.dtype, device="cuda")[:, :512]
    geo = torch.randn(global_tokens, 32, device="cuda")
    table = torch.cat([geo.cos(), geo.sin()], -1)
    pos = torch.arange(global_tokens, device="cuda", dtype=torch.int64)
    local = pos[global_tokens - nq:].contiguous()
    slots = pos.flip([0]).to(torch.int32 if slots32 else torch.int64)
    if edge:
        slots[::7] = -1
    full = torch.full(((global_tokens + page - 1) // page, page * 584 + (128 if edge else 0)),
                      0xa5, dtype=torch.uint8, device="cuda")
    actual = full.clone()
    def args(query, cache):
        return query, kv, cache[:, :page * 584], slots, local, pos, table, 1e-6, page
    fn0, fn1 = (base.i32, trial.i32) if slots32 else (base.i64, trial.i64)
    refargs = args(q_ref, full)
    testargs = args(q, actual)
    if edge:
        for fn, inputs in ((fn0, refargs), (fn1, testargs)):
            try:
                fn(*inputs)
            except RuntimeError as exc:
                assert "kv must be contiguous CUDA" in str(exc)
            else:
                raise AssertionError("the frozen API rejects non-contiguous KV")
        kv = kv.contiguous()
        refargs, testargs = args(q_ref, full), args(q, actual)
    fn0(*refargs)
    fn1(*testargs)
    equal_storage(q, q_ref)
    assert torch.equal(full, actual)
    # Compare on identical addresses, including cache page pitch.
    a, b = paired_times((lambda: fn0(*testargs), lambda: fn1(*testargs)), lambda: q.copy_(source))
    print("KV", json.dumps(dict(nq=nq, nkv=global_tokens, heads=heads, slots32=slots32,
                                page=page, dtype=str(q.dtype), equal=True, old_ms=a, new_ms=b)), flush=True)


def run(op, ref, kv_base, kv_trial):
    import torch
    import warnings
    torch.manual_seed(132)
    setmode(True)
    with torch.inference_mode(), warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        for t in (672, 768, 4096, 16384, 32768, 65536):
            inverse_case(op, ref, t, 64, 512, 0, 448, True, t >= 4096)
        for case in ((137, 9, 80, 4, 2), (129, 11, 65, 1, 0), (131, 9, 80, 1, 0),
                     (128, 8, 80, 0, 1), (127, 64, 64, 0, 0), (129, 1, 64, 0, 0),
                     (0, 64, 512, 0, 0), (128, 0, 64, 0, 0)):
            inverse_case(op, ref, *case, False)
        for t in (4096, 16384, 32768, 65536):
            for slots32 in (False, True):
                kv_case(kv_base, kv_trial, t, slots32)
        for slots32 in (False, True):
            for half in (False, True):
                kv_case(kv_base, kv_trial, 131, slots32, edge=True, half=half)
        assert not records, [str(w.message) for w in records]
    print("PASS; Python warnings=0", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--build-only", action="store_true")
    options = parser.parse_args()
    if not options.worker:
        sys.exit(host(options.build_only))
    assert os.environ.get("HIP_VISIBLE_DEVICES") == "7"
    import torch
    assert torch.cuda.device_count() == 1
    print("DEVICE", torch.__version__, torch.version.hip, torch.cuda.get_device_properties(0))
    modules = build()
    if not options.build_only:
        run(*modules)
