"""Run via run_single_gpu.sh inside the isolated TRA-123 lane."""
import os
import statistics
from types import SimpleNamespace

import torch
from lightop.quant import per_token_quant_int8
from hcu_vllm_das.moe import dsv41_w4a8_megamoe as mega
from vllm import _custom_ops as ops
import triton
import triton.language as tl
from triton.language.extra import libdevice


def buffer(rows, hidden):
    return SimpleNamespace(
        x=torch.empty(rows, hidden, dtype=torch.int8, device="cuda"),
        x_sf=torch.empty(rows, device="cuda"),
        topk_idx=torch.empty(rows, 6, device="cuda", dtype=torch.int64),
        topk_weights=torch.empty(rows, 6, device="cuda"))


def timing(fn, reps=21):
    for _ in range(5):
        fn()
    pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
             for _ in range(reps)]
    for a, b in pairs:
        a.record()
        fn()
        b.record()
    torch.cuda.synchronize()
    return statistics.median(a.elapsed_time(b) for a, b in pairs)


def inputs(rows, hidden):
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
    ids = torch.randint(384, (rows, 6), device="cuda")
    w = torch.rand(rows, 6, device="cuda")
    return x, ids, w


def tune():
    for n in (128, 256, 512, 1024, 2048, 4096, 16384, 32768, 65536):
        x, ids, w = inputs(n, 5120)
        buf = buffer(n, 5120)
        x[0].zero_()
        x[1].fill_(1e-12)
        x[2, :5] = x.new_tensor([127, 1.5, -1.5, 2.5, -2.5])
        q, sf = per_token_quant_int8(x)
        cq, cs, _ = ops.scaled_int8_quant(x)
        print("providers", n, sf[:3].flatten().tolist(), cs[:3].flatten().tolist(),
              (q[2:] != cq[2:]).sum().item(), (sf[2:] != cs[2:]).sum().item())
        for warps in (8, 4, 2, 1, 16):
            def run():
                mega._stage_native_w4a8_kernel[(n,)](
                    x, ids, w, buf.x, buf.x_sf, buf.topk_idx, buf.topk_weights,
                    5120, 6, 8192, 8, num_warps=warps, num_stages=1)
            t = timing(run)
            assert torch.equal(buf.x, q) and torch.equal(buf.x_sf, sf.flatten())
            print("warps", n, warps, t)


def exact(name, actual, expected):
    assert actual.dtype == expected.dtype and actual.shape == expected.shape, name
    bits = {torch.bfloat16: torch.int16, torch.float32: torch.int32}.get(actual.dtype, actual.dtype)
    a, b = actual.view(bits), expected.view(bits)
    if not torch.equal(a, b):
        where = torch.nonzero(a != b)[0].tolist()
        k = tuple(where)
        raise AssertionError(f"{name}: {where} actual={actual[k]} expected={expected[k]}")


@triton.jit
def _baseline_kernel(
    x, ids, weights, quantized, scales, output_ids, output_weights,
    hidden: tl.constexpr, topk: tl.constexpr, hidden_block: tl.constexpr,
    topk_block: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, hidden_block)
    offsets = row * hidden + col
    values = tl.load(x + offsets, col < hidden, other=0).to(tl.float32)
    # Match LightOp's symmetric token quantizer, including zero-row handling.
    absmax = tl.maximum(tl.max(tl.abs(values), 0), 1e-10)
    q = libdevice.nearbyint(values * (127 / absmax)).to(tl.int8)
    tl.store(quantized + offsets, q, col < hidden)
    tl.store(scales + row, absmax / 127)

    slot = tl.arange(0, topk_block)
    route = row * topk + slot
    tl.store(output_ids + route, tl.load(ids + route, slot < topk, other=0), slot < topk)
    tl.store(
        output_weights + route,
        tl.load(weights + route, slot < topk, other=0),
        slot < topk,
    )


def baseline(buf, x, ids, w):
    # Verbatim kernel from f201e57 with a separate JIT symbol.
    if x.shape[0]:
        _baseline_kernel[(x.shape[0],)](
            x, ids, w, buf.x, buf.x_sf, buf.topk_idx, buf.topk_weights,
            x.shape[1], 6, triton.next_power_of_2(x.shape[1]), 8,
            num_warps=8, num_stages=1)


def bit_patterns():
    # All finite positive BF16 maxima, both signs, mantissas across the
    # rounding boundary. Chunk to avoid full-size FP32 temporaries.
    cols = torch.arange(5120, device="cuda", dtype=torch.int32)
    for start in range(1, 0x7f80, 512):
        maximum = torch.arange(start, min(start + 512, 0x7f80), device="cuda",
                               dtype=torch.int32).unsqueeze(1)
        words = (maximum - cols % 1280).clamp_min(0) | ((cols // 1280 % 2) << 15)
        x = words.to(torch.int16).view(torch.bfloat16)
        m = x.shape[0]
        buf = buffer(m, 5120)
        ids = torch.zeros_like(buf.topk_idx)
        w = torch.ones_like(buf.topk_weights)
        ct = (torch.empty_like(buf.x), torch.empty_like(buf.x_sf).view(m, 1))
        mega.stage_ct_w4a8(buf, x, ids, w, ct_pair=ct)
        q, sf = per_token_quant_int8(x)
        cq, cs, _ = ops.scaled_int8_quant(x)
        exact(f"routed codes bits {start}", buf.x, q)
        exact(f"routed scale bits {start}", buf.x_sf, sf.flatten())
        exact(f"CT codes bits {start}", ct[0], cq)
        exact(f"CT scale bits {start}", ct[1], cs)
    print("BF16 sweep PASS: 32639 finite nonzero maxima, signed mantissa neighbourhoods")


def stage_tests():
    x, ids, w = inputs(0,5120)
    buf = buffer(1,5120)
    buf.x.fill_(42)
    q, sf = mega.stage_ct_w4a8(buf, x, ids, w, return_quantized=True)
    assert q.shape == (0,5120) and sf.shape == (0,1) and (buf.x == 42).all()
    for n, h in [(17, 5119), (1, 5121), (257, 5120)] + [
            (n, 5120) for n in (4096, 16384, 32768, 65536)]:
        x, ids, w = inputs(n, h)
        if h % 2:
            storage = x.new_empty(x.numel() + 1)
            x = storage[1:].view_as(x).copy_(x)
            assert x.data_ptr() % 16 != 0
        x[0].zero_()
        if n >= 6:
            x[1].fill_(1e-12)
            x[2].zero_()
            x[2, :5] = x.new_tensor([127, 1.5, -1.5, 2.5, -2.5])
            x[3, :2] = x.new_tensor([torch.finfo(x.dtype).max, -torch.finfo(x.dtype).max])
            x[4].fill_(torch.finfo(x.dtype).tiny)
            x[4, :2] = x.new_tensor([0, -torch.finfo(x.dtype).tiny])
            x[5].uniform_(-1e-10, 1e-10)
        buf = buffer(n + 1, h)
        for t in vars(buf).values():
            t.fill_(-5)
        q, sf = per_token_quant_int8(x)
        nativeq, natives, _ = ops.scaled_int8_quant(x)
        baseline(buf, x, ids, w)
        exact("baseline routed codes", buf.x[:n], q)
        exact("baseline routed scale", buf.x_sf[:n], sf.flatten())
        cq = torch.empty_like(q)
        cs = torch.empty_like(sf)
        rq, rs = mega.stage_ct_w4a8(buf, x, ids, w, ct_pair=(cq, cs), return_quantized=True)
        assert rq.data_ptr() == buf.x.data_ptr() and rs.data_ptr() == buf.x_sf.data_ptr()
        exact("routed codes", rq, q)
        exact("routed scale", rs, sf)
        exact("ids", buf.topk_idx[:n], ids)
        exact("weights", buf.topk_weights[:n], w)
        for t in vars(buf).values():
            assert (t[-1] == -5).all()
        exact("CT codes", cq, nativeq)
        exact("CT scale", cs, natives)
        print("parity PASS", n, h)
        if n >= 4096:
            def dual():
                pair = (torch.empty_like(q), torch.empty_like(sf))
                mega.stage_ct_w4a8(buf, x, ids, w, ct_pair=pair)
            def both(fn, quantize):
                fn(buf, x, ids, w)
                quantize(x)
            fns = dict(base=lambda: baseline(buf, x, ids, w),
                       tuned=lambda: mega.stage_ct_w4a8(buf, x, ids, w),
                       base_lightop=lambda: both(baseline, per_token_quant_int8),
                       base_ct=lambda: both(baseline, ops.scaled_int8_quant),
                       tuned_lightop=lambda: both(mega.stage_ct_w4a8, per_token_quant_int8),
                       tuned_ct=lambda: both(mega.stage_ct_w4a8, ops.scaled_int8_quant),
                       dual_ct=dual)
            print("median_ms", n, {k: round(timing(fn), 6) for k, fn in fns.items()})
            peaks = {}
            for key in ("tuned_ct", "dual_ct"):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = torch.cuda.memory_allocated()
                fns[key]()
                torch.cuda.synchronize()
                peaks[key] = torch.cuda.max_memory_allocated() - start
            print("staging_peak_allocated_bytes", n, peaks)


def bare(cls):
    instance = object.__new__(cls)
    torch.nn.Module.__init__(instance)
    return instance


def shared_projection(cls, k, widths):
    from vllm.model_executor.kernels.linear.scaled_mm.ScaledMMLinearKernel import Int8ScaledMMLinearLayerConfig
    from vllm.model_executor.kernels.linear.scaled_mm.triton import TritonInt8ScaledMMLinearKernel
    from hcu_vllm_das.quantization.dsv41_int8_linear import HcuDSV41Int8LinearMethod, CompressedTensorsW8A8Int8
    layer = bare(cls)
    n = sum(widths)
    layer.tp_rank, layer.tp_size = 0, 1
    layer.logical_widths = layer.output_partition_sizes = widths
    layer.input_size_per_partition, layer.output_size_per_partition = k, n
    layer.skip_bias_add = layer.gather_output = layer.reduce_results = False
    layer.input_is_parallel = layer.return_bias = True
    layer.bias = layer.input_scale = layer.input_zero_point = None
    layer.weight = torch.nn.Parameter(torch.randint(-63, 64, (n, k), dtype=torch.int8, device="cuda"), False)
    layer.weight_scale = torch.nn.Parameter(torch.rand(n, 1, device="cuda") / 512, False)
    layer.scheme = CompressedTensorsW8A8Int8("channel", False, True)
    layer.scheme.kernel = TritonInt8ScaledMMLinearKernel(
        Int8ScaledMMLinearLayerConfig(False, True, True),
        ["weight", "weight_scale", "input_scale", "input_zero_point", "azp_adj"])
    layer.quant_method = HcuDSV41Int8LinearMethod(None)
    layer.quant_method.process_weights_after_loading(layer)
    return layer


class LocalExperts(mega.W4A8MegaExperts):
    """Six real local HIPC expert MLPs. Tile staging/IPC launch seam stays explicit."""
    def launch(self, out):
        import deepgemm
        from lightop import fuse_silu_mul_clamp_quant
        m = out.shape[0]
        self.launch_sizes.append(m)
        if not m:
            return
        padded = triton.cdiv(m, 128) * 128
        buf = self.buffer
        rows = torch.arange(padded, device="cuda").clamp(max=m-1).repeat(6)
        group = torch.arange(6, dtype=torch.int32, device="cuda").repeat_interleave(padded)
        gu = out.new_empty((rows.numel(), 4608))
        deepgemm.m_grouped_w4a8_gemm_nt_contiguous_hipc(
            (buf.x[rows], buf.x_sf[rows, None]), self.l1, gu, group)
        aq, asc = fuse_silu_mul_clamp_quant(gu, limit=10.)
        y = out.new_empty(rows.numel(), 5120)
        deepgemm.m_grouped_w4a8_gemm_nt_contiguous_hipc((aq, asc), self.l2, y, group)
        local_weights = torch.zeros_like(buf.topk_weights[:m])
        local_weights.scatter_(1, buf.topk_idx[:m], buf.topk_weights[:m])
        out.copy_((y.view(6, padded, 5120)[:, :m].transpose(0, 1).float()
                   * local_weights.unsqueeze(-1)).sum(1))


def layer_tests():
    import deepgemm
    from unittest.mock import patch
    from hcu_adapter.rms_int8_scope import lookup
    from hcu_vllm_das.moe.dsv41_w4a8_shared import W4A8SharedKernel
    from hcu_vllm_das.quantization.ct_w4a8_weights import hipc_channel_scale
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear, RowParallelLinear
    from vllm.model_executor.layers.activation import SiluAndMulWithClamp
    from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExperts, SharedExpertsOrder
    from vllm.models.deepseek_v4.amd.model import DeepseekV4MLP

    def pack(n, k):
        packed = torch.randint(-128, 128, (6, n, k//2), device="cuda", dtype=torch.int8)
        return deepgemm.pack_w4a8_moe_hipc_weight(packed), hipc_channel_scale(torch.rand(6,n,1,device="cuda")/64)

    mlp = bare(DeepseekV4MLP)
    mlp._gateup_scale = None
    mlp.gate_up_proj = shared_projection(MergedColumnParallelLinear, 5120, [2304,2304])
    mlp.down_proj = shared_projection(RowParallelLinear, 2304, [5120])
    mlp.act_fn = bare(SiluAndMulWithClamp)
    mlp.act_fn.swiglu_limit, mlp.act_fn.alpha, mlp.act_fn.beta = 10., 1., 0.
    mlp.act_fn.op = torch.ops._C.silu_and_mul_with_clamp
    mlp.act_fn._forward_method = mlp.act_fn.forward_hip
    ex = object.__new__(LocalExperts)
    ex.l1, ex.l2 = pack(4608, 5120), pack(5120, 2304)
    par = SimpleNamespace(dp_size=1, enable_eplb=False, use_fi_nvl_two_sided_kernels=False)
    ex.moe_config = SimpleNamespace(hidden_dim=5120, experts_per_token=6, moe_parallel_config=par)
    ex.quant_config = SimpleNamespace(gemm1_clamp_limit=10.)
    ex.buffer = buffer(64,5120)
    ex.buffer.num_max_tokens_per_rank = 64
    ex.launch_sizes = []
    kernel = W4A8SharedKernel(mega.MegaPrepare(), ex, False, False)
    sh = SharedExperts(mlp, ex.moe_config, False, lambda: kernel.can_overlap_shared_experts)
    sh._stream = torch.cuda.Stream()
    events = []
    actual_quant = ops.scaled_int8_quant

    def check_gate(proj, args):
        events.append((lookup(args[0]) is not None, torch.cuda.current_stream() == sh._stream))

    def count_quant(x, *args, **kwargs):
        calls.append(x.shape[-1])
        return actual_quant(x, *args, **kwargs)

    def routed(x, ids, w, shared, value):
        return kernel.apply(x, None, None, w, ids, None, 6, None, False, shared, value)

    mlp.gate_up_proj.register_forward_pre_hook(check_gate)
    noise = torch.cuda.Stream()
    checks = []
    for iteration in range(16):
        n = [37, 63, 5, 19][iteration % 4]
        x, _, w = inputs(n, 5120)
        x[0].fill_(1e-12)
        x[1].zero_()
        ids = torch.rand(n,6,device="cuda").argsort(dim=1)
        w = w.softmax(dim=1)
        # Force tile-tail and empty-peer launch without a process group.
        extent, cap = (8, 3) if iteration % 4 == 2 else (n, 64)
        ex.buffer.num_max_tokens_per_rank = cap
        desc = SimpleNamespace(batch_descriptor=SimpleNamespace(num_tokens=extent))
        with patch.object(mega, "is_forward_context_available", return_value=True), \
             patch.object(mega, "get_forward_context", return_value=desc):
            ref_r = routed(x, ids, w, None, None)
            distinct = iteration % 4 == 3
            source = x.neg() if distinct else x.view_as(x)
            ref_s = mlp(source)
            for reuse, aux in ((True, False), (False, True), (True, True)):
                kernel.reuse, kernel.aux = reuse, aux
                calls = []
                with torch.cuda.stream(noise):
                    pressure = torch.empty(8*1024*1024, device="cuda").fill_(iteration)
                    del pressure
                assert not sh.maybe_forward_async(source)
                sh(source, SharedExpertsOrder.NO_OVERLAP)
                ex.launch_sizes.clear()
                with patch.object(ops, "scaled_int8_quant", count_quant):
                    actual_r = routed(x, ids, w, sh, source)
                actual_s = sh.output
                assert sh._output[0] is None
                expect_reuse = reuse and not distinct
                assert events[-1] == (expect_reuse, aux), (events[-1], expect_reuse, aux)
                assert calls == ([2304] if expect_reuse else [5120, 2304]), calls
                if cap == 3:
                    assert ex.launch_sizes == [3, 2, 0]
                checks.extend([("shared",actual_s,ref_s), ("routed",actual_r,ref_r),
                               ("sum",actual_s+actual_r,ref_s+ref_r)])
    noise.synchronize()
    # Reverse the allocation stream on the next forward and drop the shared
    # result immediately. Churn similarly sized allocations before checking.
    caller = torch.cuda.Stream()
    caller.wait_stream(torch.cuda.current_stream())
    scratch_checks = []
    for i in range(24):
        with torch.cuda.stream(caller):
            x, _, w = inputs(43, 5120)
            ids = torch.rand_like(w).argsort(dim=1)
            ref_s = mlp(x)
            r = routed(x, ids, w, sh, x)
            s = sh.output
            result = r + s
            scratch_checks.append((result, r + ref_s))
            del r, s, ref_s, result, x
        with torch.cuda.stream(sh._stream):
            torch.empty(43, 5120, device="cuda", dtype=torch.bfloat16).fill_(i)
    torch.cuda.current_stream().wait_stream(caller)
    for actual, expected in scratch_checks:
        exact("stream/allocator reuse", actual, expected)
    for name, actual, expected in checks:
        exact(name, actual, expected)
    # A host failure after aux enqueue must leave the runner slot reusable.
    with patch.object(ex, "launch", side_effect=RuntimeError("injected after fork")):
        try:
            x, _, w = inputs(43, 5120)
            routed(x, ids, w, sh, x)
        except RuntimeError as exc:
            assert str(exc) == "injected after fork"
        else:
            raise AssertionError("missing injected failure")
    assert sh._output[0] is None
    routed(x, ids, w, sh, x)
    exact("after exception", sh.output, mlp(x))
    # Exercise Core's actual scheduling/output-slot entry with local routes.
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
    from types import MethodType
    carrier = SimpleNamespace(_shared_experts=sh,
        _quant_method=SimpleNamespace(topk_indices_dtype=torch.int64),
        router=SimpleNamespace(select_experts=lambda **kw: (w, ids)),
        routed_experts=SimpleNamespace(quant_method=SimpleNamespace(is_monolithic=False),
            forward_modular=lambda x, topk_weights, topk_ids, shared_experts, shared_experts_input:
                routed(x, topk_ids, topk_weights, shared_experts, shared_experts_input)))
    carrier._maybe_apply_shared_experts = MethodType(MoERunner._maybe_apply_shared_experts, carrier)
    for reuse, aux in ((True,False), (False,True), (True,True)):
        kernel.reuse, kernel.aux = reuse, aux
        early = sh.maybe_forward_async(x)
        prev = len(events)
        shared_out, routed_out = MoERunner._apply_quant_method(carrier, x, x, x, None, early)
        assert len(events) == prev + 1 and events[-1] == (reuse, aux)
        exact("Core runner shared", shared_out, mlp(x))
        exact("Core runner routed", routed_out, routed(x, ids, w, None, None))
    # Use the measured 1-warp specialization together with real CT and routed GEMMs.
    x, _, w = inputs(4096,5120)
    ids = torch.rand_like(w).argsort(dim=1)
    w = w.softmax(dim=1)
    ex.buffer = buffer(4096,5120)
    ex.buffer.num_max_tokens_per_rank = 4096
    ref_s, ref_r = mlp(x), routed(x, ids, w, None, None)
    for aux in (False, True):
        kernel.reuse, kernel.aux = True, aux
        calls = []
        with patch.object(ops, "scaled_int8_quant", count_quant):
            r = routed(x, ids, w, sh, x)
        assert calls == [2304] and events[-1] == (True, aux)
        s = sh.output
        exact("4K shared", s, ref_s)
        exact("4K routed", r, ref_r)
        exact("4K sum", s + r, ref_s + ref_r)
    print("4K layer PASS: actual gate/down, six HIPC experts, aux off/on")
    print("Core MoERunner._apply_quant_method PASS: one shared call/slot in all three modes")
    print("allocator PASS: 24 extra forwards on an alternate caller stream; exception recovery PASS")
    print("layer PASS: 16 random forwards x 3 modes, 144 bitwise comparisons,",
          "counted gate/down quant calls, checked actual stream, alias/mismatch, tiled empty peer")


if __name__ == "__main__":
    import sys
    from importlib.metadata import version
    print("wheels", {name: version(name) for name in ("torch", "triton", "vllm", "lightop", "deepgemm")})
    assert os.environ["HIP_VISIBLE_DEVICES"] == "2" and torch.cuda.device_count() == 1
    torch.manual_seed(123)
    print(torch.__version__, torch.cuda.get_device_properties(0), mega.__file__)
    if "--unit" in sys.argv:
        import pytest
        root = "vllm-hcu/tests/vllm033/"
        sys.exit(pytest.main(["-q", "-p", "no:cacheprovider", "--basetemp",
                 os.path.join(os.environ["TORCH_EXTENSIONS_DIR"], "pytest-tmp"),
                 root + "test_dsv41_w4a8_megamoe_cpu.py",
                 root + "gfx938/test_dsv41_megamoe_staging.py::test_staging_writes_only_active_rows"]))
    if "--tune" in sys.argv:
        tune()
    else:
        with torch.inference_mode():
            if "--layer" not in sys.argv:
                bit_patterns()
                stage_tests()
            if "--stage" not in sys.argv:
                layer_tests()
