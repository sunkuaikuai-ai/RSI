"""Single-device WO-A qualification. Run via build/run_gpu.sh from this directory."""
import argparse
import importlib
import json
import os
import statistics
from pathlib import Path

import torch
import triton
from hcu_adapter.kernels import dsv41_grouped_int8_triton as op


def baseline_gemm(q, w, s, ws, y, rows):
    if rows == 64:
        # grouped_projection's 64-CU small-row schedule for M=64.
        bm, bn, bk, warps = 64, 64, 256, 4
    else:
        bm, bn, bk, warps = 128, 256, 64, 8
    op._grouped_int8[(triton.cdiv(rows, bm), 1024 // bn, 8)](
        q, w, s, ws, y, rows, q.shape[1], 8, 1024, 4096,
        bm, bn, bk, num_warps=warps)


def profile_pairs(old, new):
    # Preallocated buffers. Capture eight repetitions to amortize event and
    # dispatch overhead. Alternate A/B order on every timed sample.
    graphs = []
    repeats = 8
    for fn in (old, new):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(repeats):
                fn()
        graphs.append(graph)
    samples = [[], []]
    for i in range(19):
        for j in ((0, 1) if i % 2 == 0 else (1, 0)):
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start.record()
            graphs[j].replay()
            end.record()
            end.synchronize()
            if i >= 4:
                samples[j].append(start.elapsed_time(end) / repeats)
    return [statistics.median(t) for t in samples]


def fp32_reference(x, q, s, w, ws, y):
    # BF16 -> FP32 symmetric activation quantization, full rows/channels.
    # Each 512-wide integer dot fits exactly in FP32. Combine its eight
    # partial sums in INT32 before the specified FP32 scale epilogue.
    scale_error = 0.
    for start in range(0, len(x), 128):
        sl = slice(start, start + 128)
        xf = x[sl].float()
        peak = xf.abs().amax(-1, keepdim=True).clamp_min_(1e-10)
        inverse = torch.div(torch.full_like(peak, 127), peak)
        ref_q = (xf * inverse).round().to(torch.int8)
        ref_s = torch.div(peak, torch.full_like(peak, 127))
        torch.testing.assert_close(q[sl], ref_q, rtol=0, atol=0)
        scale_error = max(scale_error, (s[sl] - ref_s).abs().max().item())
        torch.testing.assert_close(s[sl], ref_s, rtol=0, atol=0)
        a = ref_q.float().transpose(0, 1)
        acc = torch.zeros((8, a.shape[1], 1024), dtype=torch.int32, device=x.device)
        for k in range(0, 4096, 512):
            acc += torch.bmm(a[:, :, k:k+512], w[:, :, k:k+512].transpose(1, 2)).int()
        ref = (acc.transpose(0, 1).float() * ref_s * ws).bfloat16()
        assert torch.isfinite(ref).all()
        torch.testing.assert_close(y[sl], ref, rtol=0, atol=0)
    return scale_error


def qualify(rows, stride, w, ws, wf, do_timing):
    pitch = 4160 if rows >= 2048 else 4096
    x = torch.randn(rows, 8, stride, dtype=torch.bfloat16, device='cuda')[:, :, :4096]
    x[0].zero_()
    # Include maxima, exact half-integers/ties of both signs, and tiny/clamped rows.
    x[1].zero_()
    x[1, :, :7] = x.new_tensor([127., -127., 0.5, 1.5, -0.5, -1.5, 2.5])
    x[2].mul_(2.**-45)
    x[3].fill_(65536)
    x[3, 1::2].neg_()
    x[-1].zero_()
    x[-1, :, 0] = torch.finfo(x.dtype).max
    x[-1, 1::2, 0].neg_()
    dense = x if x.is_contiguous() else torch.empty_like(x, memory_format=torch.contiguous_format)
    q0 = torch.empty((rows*8, 4096), dtype=torch.int8, device='cuda')
    s0 = torch.empty(rows*8, device='cuda')
    y0 = x.new_empty((rows, 8, 1024))
    q1 = torch.empty((rows * 8, pitch), dtype=torch.int8, device=x.device)
    codes = q1[:, :4096].view(rows, 8, 4096)
    s1 = torch.empty_like(s0)
    y1 = torch.empty_like(y0)
    original = op._quantizer()
    assert original is not None

    def old_q():
        if dense is not x:
            dense.copy_(x)
        original[(rows*8,)](dense, q0, s0, 4096, 4096, 4096, 4096, num_warps=8, num_stages=1)

    def old_g():
        baseline_gemm(q0, w, s0, ws, y0, rows)

    def new_q():
        op._wo_a_quantize(x, q1, s1)

    def new_g():
        op._wo_a_gemm(q1, w, s1, ws, y1)

    old_q()
    old_g()
    new_q()
    new_g()
    torch.testing.assert_close(q0[:, :4096].view(rows, 8, 4096), codes, rtol=0, atol=0)
    torch.testing.assert_close(s0, s1, rtol=0, atol=0)
    torch.testing.assert_close(y1, y0, rtol=0, atol=0)
    for entry in (op.try_grouped_projection, op.grouped_projection):
        z = entry(x, w, ws)
        assert z.is_contiguous() and z.flatten(1).data_ptr() == z.data_ptr()
        torch.testing.assert_close(z, y0, rtol=0, atol=0)
    op._FAST_WO_A = False
    try:
        torch.testing.assert_close(op.grouped_projection(x, w, ws), y0, rtol=0, atol=0)
        cached = op.try_grouped_projection(x, w, ws)
        if stride == 4096 and rows >= 128:
            torch.testing.assert_close(cached, y0, rtol=0, atol=0)
        else:
            assert cached is None
    finally:
        op._FAST_WO_A = True
    scale_error = fp32_reference(x, codes, s1.view(rows, 8, 1), wf, ws.view(8, 1024), y1)
    result = dict(M=rows, x_pitch=stride, code_strides=codes.stride(), code_max_abs=0,
                  scale_max_abs=scale_error, baseline_bf16_max_abs=0, fp32_ref_bf16_max_abs=0)
    if do_timing:
        def old():
            old_q()
            old_g()

        def new():
            new_q()
            new_g()
        for name, pair in [('q_ms', (old_q, new_q)), ('gemm_ms', (old_g, new_g)),
                           ('total_ms', (old, new))]:
            result[name] = profile_pairs(*pair)
        base, cand = result['total_ms']
        result.update(base_x40=40*base, candidate_x40=40*cand, saved_x40=40*(base-cand))
    x.zero_()
    new_q()
    assert torch.count_nonzero(codes).item() == 0
    assert torch.all(s1 == torch.div(torch.tensor(1e-10, device=x.device),
                                     torch.tensor(127., device=x.device)))
    for entry in (op.try_grouped_projection, op.grouped_projection):
        assert torch.count_nonzero(entry(x, w, ws)).item() == 0
    result['all_zero'] = 'PASS'
    print('RESULT', json.dumps(result), flush=True)


@torch.inference_mode()
def main():
    assert os.environ.get('HIP_VISIBLE_DEVICES') == '1'
    assert torch.cuda.device_count() == 1
    assert op.supports_grouped_projection(torch.device('cuda', 0))
    expected = Path(__file__).resolve().parent.parent / '_lanes_20261210_batch2/TRA-128/adapter-das'
    assert Path(op.__file__).resolve().is_relative_to(expected)
    parser = argparse.ArgumentParser()
    parser.add_argument('rows', nargs='*', type=int, default=[64,512,640,768,2048,4096,8192,513])
    args = parser.parse_args()
    flag = 'HCU_DSV41_WO_A_INT8_FAST'
    original_value = os.environ.get(flag)
    try:
        os.environ[flag] = '0'
        assert not importlib.reload(op)._FAST_WO_A
    finally:
        if original_value is None:
            del os.environ[flag]
        else:
            os.environ[flag] = original_value
        importlib.reload(op)
    assert op._FAST_WO_A
    print('PASS startup switch')
    torch.manual_seed(128)
    torch.backends.cuda.matmul.allow_tf32 = False
    w = torch.randint(-128, 128, (8192,4096), device='cuda', dtype=torch.int8)
    # Keep the finfo.max case finite through the pre-channel-scale multiplication.
    w[::1024].fill_(127)
    w[1::1024].fill_(-128)
    w[:, 0] = 1
    ws = torch.rand((8192, 1), device='cuda') * .015625
    wf = w.view(8,1024,4096).float()
    print(torch.__version__, triton.__version__, torch.cuda.get_device_properties(0), op.__file__)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        # A gap between tokens cannot be expressed by a single flattened row stride.
        # Check that the normal entry materializes this input using the generic path.
        padded_heads = torch.randn(64, 16, 4096, dtype=torch.bfloat16, device='cuda')[:, :8]
        assert op.try_grouped_projection(padded_heads, w, ws) is None
        torch.testing.assert_close(op.grouped_projection(padded_heads, w, ws),
                                   op.grouped_projection(padded_heads.contiguous(), w, ws),
                                   rtol=0, atol=0)
        print('PASS padded head stride fallback')
        for m in args.rows:
            for stride in [4096, 4160]:
                print('CASE', m, stride, flush=True)
                qualify(m, stride, w, ws, wf, m != 513)
    print('PASS')

if __name__ == '__main__':
    main()
