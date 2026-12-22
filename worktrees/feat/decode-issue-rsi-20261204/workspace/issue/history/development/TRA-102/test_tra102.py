#!/usr/bin/env python3
"""Single-card TRA-102 validation inside the Decode container.

Use the patched adapter-das and the installed vLLM, AITER and LightOp wheels.
Example: HIP_VISIBLE_DEVICES=0 python3 test_tra102.py --model /model/checkpoint
"""

import argparse
from importlib import import_module
import json
import math
from pathlib import Path
import statistics
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hcu_adapter.kernels import mhc_decode_lightop as lightop_mhc
from hcu_adapter.kernels.mhc_aiter import MhcAiterRuntime, load_provider
from hcu_adapter.kernels.mhc_boundary_triton import boundary as triton_boundary
from vllm.config import CUDAGraphMode
from vllm.forward_context import ForwardContext, override_forward_context
from vllm.model_executor.kernels.mhc.triton import hc_collapse_triton, mhc_pre_mix_triton


BUCKETS = (6, 12, 18, 24, 30, 36, 42, 48, 60, 72, 84, 96, 108, 120,
           144, 168, 192, 216, 240, 252)
TAILS = (1, 31, 32, 33, 63, 64, 65, 127, 128, 129, 251)
TIMED_ROWS = (6, 12, 42, 48, 72, 252)
HIDDEN = 5120
WIDTH = 4 * HIDDEN
PREFIX = 'test.attn.swa'
FP32_NAMES = ('post', 'comb', 'next_pre')


def weights(model, device):
    if model is None:
        yield ('synthetic', torch.randn(24, WIDTH, device=device) / math.sqrt(WIDTH),
               torch.tensor([0.7, 1.1, 0.5], device=device),
               torch.randn(24, device=device), 1e-6, 1e-6, 20)
        return

    from safetensors import safe_open

    config = json.loads((model / 'config.json').read_text())
    config = {**config, **config.get('text_config', {})}
    index = json.loads((model / 'model.safetensors.index.json').read_text())['weight_map']
    for layer in sorted({0, config['num_hidden_layers'] // 2, config['num_hidden_layers'] - 1}):
        for kind in ('attn', 'ffn'):
            suffix = f'layers.{layer}.hc_{kind}_fn'
            names = [name for name in index if name == suffix or name.endswith('.' + suffix)]
            if len(names) != 1:
                raise ValueError(f'Expected one checkpoint entry for {suffix}, got {names}')
            name = names[0]
            values = []
            for ending in ('fn', 'scale', 'base'):
                key = name[:-2] + ending
                with safe_open(model / index[key], framework='pt', device='cpu') as shard:
                    value = shard.get_tensor(key)
                assert value.dtype == torch.float32, (key, value.dtype)
                values.append(value.to(device))
            yield (name, *values, config['rms_norm_eps'], config['hc_eps'], config['hc_sinkhorn_iters'])


def make_inputs(rows, data, pattern='normal'):
    _, fn, scale, base, rms_eps, eps, repeat = data
    device = fn.device
    residual = torch.randn(rows, 4, HIDDEN, device=device, dtype=torch.bfloat16)
    x = torch.randn(rows, HIDDEN, device=device, dtype=torch.bfloat16)
    if pattern == 'zero':
        residual.zero_()
        x.zero_()
    elif pattern == 'wide':
        magnitude = torch.exp2(torch.linspace(-8, 8, HIDDEN, device=device))
        residual.mul_(magnitude)
        x.mul_(magnitude)
    elif pattern == 'cancel':
        residual[:, 1::2].copy_(-residual[:, ::2])
    previous = torch.rand((rows, 4), device=device)
    post = 2 * torch.rand((rows, 4, 1), device=device)
    comb = torch.softmax(torch.randn(rows, 4, 4, device=device), dim=-1)
    return residual, fn, scale, base, previous, x, post, comb, rms_eps, eps, eps, 2.0, repeat


def context(rows, mode=CUDAGraphMode.NONE, *, prefills=0, prefix=PREFIX):
    swa = SimpleNamespace(num_decodes=rows, num_prefills=prefills, num_decode_tokens=rows)
    return ForwardContext(no_compile_layers={}, attn_metadata={prefix: swa}, slot_mapping={},
                          cudagraph_runtime_mode=mode)


def check_outputs(value, reference, *, exact=False):
    assert len(value) == 5
    metrics = {}
    for name, actual, expected in zip(('residual', 'post', 'comb', 'layer', 'next_pre'), value, reference):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        assert actual.device == expected.device
        if exact or name not in FP32_NAMES:
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        else:
            torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
        metrics[name] = (actual.float() - expected.float()).abs().max().item()
    return metrics


def gates_reference(updated, inputs):
    _, fn, scale, base, _, _, _, _, rms, eps, _, post_mult, repeat = inputs
    value = updated.flatten(1).double()
    logits = (value @ fn.double().T) * torch.rsqrt(value.square().mean(1, keepdim=True) + rms)
    scale, base = scale.double(), base.double()
    pre = (torch.sigmoid(logits[:, :4] * scale[0] + base[:4]) + eps).float()
    post = (post_mult * torch.sigmoid(logits[:, 4:8] * scale[1] + base[4:8])).float().unsqueeze(-1)
    scores = (logits[:, 8:] * scale[2] + base[8:]).reshape(-1, 4, 4)
    comb = scores.softmax(dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(repeat - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb.float()


def base_triton(inputs):
    residual, fn, scale, base, previous, x, post, comb, rms, eps, _, mult, repeat = inputs
    return triton_boundary(residual, fn, scale, base, previous, x, post, comb,
                           rms, eps=eps, post_mult=mult, repeat=repeat)


def check_fallbacks(runtime, data):
    inputs = make_inputs(42, data)
    with override_forward_context(context(42)), patch.object(lightop_mhc, '_enabled', False):
        assert lightop_mhc.try_boundary(*inputs) is None
        expected = runtime.boundary(*inputs)
    for metadata in (None, context(42, prefills=1), context(42, prefix='absent'),
                     context(42, CUDAGraphMode.PIECEWISE)):
        with override_forward_context(metadata):
            assert lightop_mhc.try_boundary(*inputs) is None
            check_outputs(runtime.boundary(*inputs), expected, exact=True)

    bad_inputs = (
        make_inputs(0, data), make_inputs(253, data),
        (inputs[0].transpose(1, 2), *inputs[1:]),
        (inputs[0], inputs[1].clone(), *inputs[2:]),
        (*inputs[:4], None, *inputs[5:]),
        (*inputs[:5], inputs[5].float(), *inputs[6:]),
        (*inputs[:5], inputs[5].T.contiguous().T, *inputs[6:]),
        (*inputs[:8], 0.0, *inputs[9:]),
        (*inputs[:10], 2 * inputs[10], *inputs[11:]),
        (*inputs[:11], 1.0, inputs[12]),
        (*inputs[:12], 0),
    )
    with override_forward_context(context(42)):
        for args in bad_inputs:
            assert lightop_mhc.try_boundary(*args) is None
    print('FALLBACK PASS disabled, prefill, piecewise, missing metadata/weight, invalid inputs')


def prepare_fixture(fn):
    fake_model = torch.nn.Module()
    fake_model.hc_ffn_fn = torch.nn.Parameter(fn, requires_grad=False)
    fake_model.attn = SimpleNamespace(swa_cache_layer=SimpleNamespace(prefix=PREFIX))
    config = SimpleNamespace(
        model_config=SimpleNamespace(architectures=['DeepseekV41ForCausalLM']),
        kv_transfer_config=SimpleNamespace(kv_role='kv_both', kv_connector='DecodeBenchConnector'),
    )
    worker = SimpleNamespace(vllm_config=config, device=fn.device, get_model=lambda: fake_model)
    assert lightop_mhc.prepare_for_worker(worker) == 1
    assert not lightop_mhc.enabled(), 'warm packs alone must not enable dispatch'
    assert lightop_mhc.prepare_for_worker(worker, enable=True) == 1
    return fake_model.hc_ffn_fn


def capture(call, stream, calls=1):
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            call()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for _ in range(calls):
            output = call()
    return graph, output


def sample_us(call, calls, events):
    start, end = events
    start.record()
    for _ in range(calls):
        call()
    end.record()
    end.synchronize()
    return 1000 * start.elapsed_time(end) / calls


def bench_pair(base, candidate, samples, calls, replay_group=1):
    events = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    timings = {'base': [], 'lightop': []}
    variants = (('base', base), ('lightop', candidate))
    for i in range(samples):
        for name, call in (variants if i % 2 == 0 else reversed(variants)):
            timings[name].append(sample_us(call, calls, events) / replay_group)
    return {name: {'median_us': statistics.median(values), 'samples_us': values}
            for name, values in timings.items()}


def verify_graph(runtime, data, rows, stream, samples, repeats):
    static = make_inputs(rows, data)
    current = context(rows)  # V2 also passes NONE while recording a FULL graph.

    def candidate():
        return runtime.boundary(*static)

    def base():
        return base_triton(static)

    with override_forward_context(current):
        try_boundary = lightop_mhc.try_boundary

        def require_hit(*args):
            output = try_boundary(*args)
            assert output is not None, f'M={rows} did not admit LightOp'
            return output

        with patch.object(lightop_mhc, 'try_boundary', require_hit):
            graph, output = capture(candidate, stream)
        for replay_index in range(3):
            if replay_index:
                changed = make_inputs(rows, data, 'cancel' if replay_index == 1 else 'wide')
                for index in (0, 4, 5, 6, 7):
                    static[index].copy_(changed[index])
            graph.replay()
            expected = candidate()
            check_outputs(output, expected, exact=True)
            check_outputs(output, base())
        print(f'GRAPH PASS M={rows} three replays including changed inputs')
        if rows not in TIMED_ROWS:
            return
        eager = bench_pair(base, candidate, samples, repeats)
        base_graph, _ = capture(base, stream, repeats)
        candidate_graph, _ = capture(candidate, stream, repeats)
        # Warm graph replay itself before collecting event timings.
        base_graph.replay()
        candidate_graph.replay()
        replay = bench_pair(base_graph.replay, candidate_graph.replay, samples, 1, repeats)
        print(json.dumps({'rows': rows, 'baseline': 'two-stage Triton boundary',
                          'eager': eager, 'graph': replay}), flush=True)


@torch.inference_mode()
def run(args):
    if not torch.version.hip or not torch.cuda.is_available():
        raise SystemExit('This test requires a gfx938 HIP device in the Decode container.')
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    arch = torch.cuda.get_device_properties(device).gcnArchName.split(':')[0]
    if arch != 'gfx938':
        raise SystemExit(f'TRA-102 targets gfx938; visible device is {arch}.')
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(102)
    provider = load_provider()
    kernels = import_module('vllm.model_executor.kernels.mhc.torch')
    runtime = MhcAiterRuntime(provider, kernels, None, mhc_pre_mix_triton, hc_collapse_triton)
    lightop_mhc.load_provider()
    print(f'TRA-102 {torch.__version__=} {torch.version.hip=} {arch=} '
          f'lightop={import_module("lightop").op.__file__}', flush=True)
    stream = torch.cuda.Stream(device=device)
    for group, data in enumerate(weights(args.model, device)):
        label, fn, *_ = data
        fn = prepare_fixture(fn)
        data = (label, fn, *data[2:])
        try:
            if group == 0:
                check_fallbacks(runtime, data)
            for rows in args.rows:
                for pattern in ('normal', 'zero', 'wide', 'cancel') if rows in TIMED_ROWS else ('normal',):
                    inputs = make_inputs(rows, data, pattern)
                    with override_forward_context(context(rows, CUDAGraphMode.FULL)):
                        direct = lightop_mhc.try_boundary(*inputs)
                        assert direct is not None, (label, rows, pattern)
                        actual = runtime.boundary(*inputs)
                        reference = base_triton(inputs)
                        check_outputs(actual, direct, exact=True)
                        errors = check_outputs(actual, reference)
                        pre, post, comb = gates_reference(reference[0], inputs)
                        check_outputs(actual, (reference[0], post, comb, reference[3], pre))
                        if pattern == 'normal' and rows in TIMED_ROWS:
                            with patch.object(lightop_mhc, '_enabled', False):
                                serving_base = runtime.boundary(*inputs)
                            check_outputs(actual, serving_base)
                    print(json.dumps({'weight': label, 'rows': rows, 'pattern': pattern,
                                      'abs_max_vs_triton': errors}), flush=True)
            # M=1 verifies the initial Sinkhorn row/column normalization.
            single = make_inputs(1, (*data[:-1], 1))
            with override_forward_context(context(1)):
                check_outputs(runtime.boundary(*single), base_triton(single))
            if group == 0:
                for rows in args.rows:
                    if rows in BUCKETS:
                        verify_graph(runtime, data, rows, stream, args.samples, args.repeats)
        finally:
            torch.cuda.synchronize(device)
            lightop_mhc.invalidate_before_weight_update(enforce_eager=True)
    print('TRA-102 PASS')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, help='Optional checkpoint for deployed mHC weights')
    parser.add_argument('--rows', nargs='+', type=int, default=sorted(set(BUCKETS + TAILS)))
    parser.add_argument('--samples', type=int, default=9, help='Alternating samples per variant')
    parser.add_argument('--repeats', type=int, default=20, help='Calls per sample or captured graph')
    args = parser.parse_args()
    if min(args.samples, args.repeats) < 1 or any(not 1 <= n <= 252 for n in args.rows):
        parser.error('Expected positive sample/repeat counts and 1 <= rows <= 252')
    run(args)


if __name__ == '__main__':
    main()
