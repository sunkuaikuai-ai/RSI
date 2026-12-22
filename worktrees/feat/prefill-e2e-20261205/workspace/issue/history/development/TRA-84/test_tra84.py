#!/usr/bin/env python3
"""Run with the patched plugin on PYTHONPATH and the serving Tensile library."""
from collections import Counter
import hashlib
import inspect
import json
import os
from statistics import median
import textwrap
from types import SimpleNamespace

import torch
from hcu_vllm_das.dsv41 import compressor_gemm as gemm, prefill_runtime as runtime
from vllm.models.deepseek_v41.attention import DeepseekV4Attention
from vllm.models.deepseek_v41.amd.rocm import DeepseekV41ROCMAiterMLAAttention

MIB = 1024**2
NAME = "_run_parallel_input_projections"

def emit(**values):
    print(json.dumps(values), flush=True)

def bench(call):
    for _ in range(8):
        call()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(25):
        call()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 25

def fixture(rows, columns, dyadic=False):
    shape = (rows, columns)
    if dyadic:
        return torch.randint(-16, 17, shape, device="cuda").to(torch.bfloat16) / 128
    return torch.randn(shape, dtype=torch.bfloat16, device="cuda") * 0.1

def stock(x, w):
    return torch.mm(x, w.T, out_dtype=torch.float32)

def stress(device):
    torch.cuda.empty_cache()
    x, w = fixture(4096, 5120), fixture(1024, 5120)
    ref = stock(x, w)
    # Initialize rocBLAS and prime the exact allocator bins used by Split-N.
    gemm.compressor_kv_score_mm(x, w)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    reusable = [
        torch.empty(size * MIB, dtype=torch.uint8, device=device) for size in (8, 8, 16, 64)
    ]
    held = []
    for size in (4096, 1024, 256, 64, 16, 4):
        while torch.cuda.mem_get_info(device)[0] >= (size + 36) * MIB:
            held.append(torch.empty(size * MIB, dtype=torch.uint8, device=device))
    reusable.clear()
    raw = torch.cuda.mem_get_info(device)[0]
    headroom = gemm.caching_allocator_headroom_bytes(device)
    reserved = torch.cuda.memory_reserved(device)
    before = Counter(torch.cuda.memory_stats(device))
    y = gemm.compressor_kv_score_mm(x, w)
    backend = gemm.get_last_backend()
    torch.cuda.synchronize()
    after = Counter(torch.cuda.memory_stats(device))
    held.clear()
    diff = (y - ref).abs().max().item()
    emit(test="allocator", raw_free_mib=raw/MIB, headroom_mib=headroom/MIB,
         reserved_gib=reserved / 1024**3, backend=backend, max_diff=diff,
         retries=after["num_alloc_retries"]-before["num_alloc_retries"],
         ooms=after["num_ooms"]-before["num_ooms"])
    assert raw < 48 * MIB <= headroom
    assert backend == "split_n" and diff < 2e-5
    assert after["num_alloc_retries"] == before["num_alloc_retries"]
    assert after["num_ooms"] == before["num_ooms"]
    # Prove the stock path at insufficient estimated headroom.
    from unittest.mock import patch
    with patch.object(gemm, "caching_allocator_headroom_bytes", return_value=0):
        assert torch.equal(gemm.compressor_kv_score_mm(x, w), ref)
        assert gemm.get_last_backend() == "torch"

def main():
    assert torch.cuda.device_count() == 1
    assert os.path.isfile(os.path.join(os.environ["ROCBLAS_TENSILE_LIBPATH"],
                                      "TensileLibrary_lazy_gfx938.dat"))
    assert gemm.MODE_ENV not in os.environ
    assert gemm._runner._lib is None
    base = getattr(DeepseekV4Attention, NAME)
    amd = getattr(DeepseekV41ROCMAiterMLAAttention, NAME)
    for owner, method, count in ((DeepseekV4Attention, base, 1),
                                 (DeepseekV41ROCMAiterMLAAttention, amd, 0)):
        source = inspect.getsource(method)
        actual_count = textwrap.dedent(source).count(runtime._COMPRESSOR_KV_SCORE_OLD)
        emit(owner=owner.__name__, sha256=hashlib.sha256(source.encode()).hexdigest(),
             dedented_sha256=hashlib.sha256(textwrap.dedent(source).encode()).hexdigest(),
             exact_target_count=actual_count)
        assert actual_count == count
    runtime.install()
    installed = getattr(DeepseekV4Attention, NAME)
    runtime.install()
    assert getattr(DeepseekV4Attention, NAME) is installed and installed.__wrapped__ is base
    assert getattr(DeepseekV41ROCMAiterMLAAttention, NAME) is amd

    torch.manual_seed(42)
    for m, n in ((512, 1024), (832, 1024), (4096, 1024), (4096, 512)):
        x, w = fixture(m, 5120), fixture(n, 5120)
        layer = SimpleNamespace(
            aux_stream_list=None, indexer=None, ln_events=[torch.cuda.Event() for _ in range(3)],
            compressor=SimpleNamespace(fused_wkv_wgate=SimpleNamespace(weight=w)),
            _fused_wqa_wkv_gemm=lambda h: h,
        )
        ref = stock(x, w)
        y = installed(layer, x)[1]
        backend = gemm.get_last_backend()
        expected = "split_n" if n == 1024 and m >= 832 else "torch"
        assert backend == expected
        ref64 = x.double() @ w.double().T
        diff = (y - ref).abs().max().item()
        err = (y.double() - ref64).abs().max().item()
        ref_err = (ref.double() - ref64).abs().max().item()
        assert diff < 2e-5 and err < 2e-5
        x_exact, w_exact = fixture(m, 5120, True), fixture(n, 5120, True)
        y_exact = gemm.compressor_kv_score_mm(x_exact, w_exact)
        assert torch.equal(y_exact, stock(x_exact, w_exact))
        assert torch.equal(y_exact.double(), x_exact.double() @ w_exact.double().T)
        base_ms = median(bench(lambda: stock(x, w)) for _ in range(3))
        candidate_ms = median(bench(lambda: gemm.compressor_kv_score_mm(x, w)) for _ in range(3))
        emit(shape=[m, 5120, n], backend=backend, stock_ms=base_ms,
             candidate_ms=candidate_ms, speedup=base_ms/candidate_ms,
             saved_3layers_ms=3*(base_ms-candidate_ms), max_diff=diff,
             fp64_error=err, stock_fp64_error=ref_err, exact_fixture_bitwise=True)
    stress(torch.device("cuda:0"))
    assert gemm._runner._lib is None and not gemm._runner._handles
    emit(status="PASS", hipblaslt_handle_count=0,
         device=torch.cuda.get_device_properties(0).gcnArchName,
         libpath=os.environ["ROCBLAS_TENSILE_LIBPATH"])

if __name__ == "__main__":
    main()
