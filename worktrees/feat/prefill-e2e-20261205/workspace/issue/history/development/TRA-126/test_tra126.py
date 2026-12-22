"""Reproduce with bash build/run-gpu.sh on a shared mount visible to nmz30."""
import os
import statistics
from collections import Counter
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile


def main():
    assert os.environ['HIP_VISIBLE_DEVICES'] == '3' and torch.cuda.device_count() == 1
    from hcu_vllm_das import fp4_query_rope as impl

    root = Path(__file__).resolve().parent
    expected = root.parent / '_lanes_20261210/TRA-126/vllm-hcu/adapter_extension/src'
    assert Path(impl.__file__).resolve().is_relative_to(expected)
    print(torch.__version__, torch.version.hip, torch.cuda.get_device_properties(0), impl.__file__)
    switch = 'VLLM_HCU_FUSED_FP4_QUERY_ROPE'
    torch.manual_seed(126)

    def set_mode(mode):
        if mode == 'off':
            os.environ[switch] = '0'
        else:
            os.environ.pop(switch, None)

    for tokens, table_type, index_type in [
        (640, torch.float32, torch.int64), (768, torch.float32, torch.int64),
        (4096, torch.float32, torch.int64), (768, torch.bfloat16, torch.int32),
    ]:
        q = torch.randn(tokens, 32, 128, device='cuda', dtype=torch.bfloat16)
        positions = torch.randint(0, 65536, (tokens,), device='cuda', dtype=index_type)
        positions[:3] = torch.tensor([0, 65535, 65535], device='cuda')
        rope = torch.randn(65536, 64, device='cuda', dtype=table_type)
        original = q.clone()

        def run():
            return impl.rotate_bf16(q, positions, rope)

        set_mode('off')
        ref = run()
        set_mode('on')
        actual = run()
        assert torch.equal(ref.view(torch.int16), actual.view(torch.int16))
        assert actual.is_contiguous() and q.data_ptr() != actual.data_ptr()
        assert torch.equal(q.view(torch.int16), original.view(torch.int16))
        samples = {'off': [], 'on': []}
        counts = {}
        for mode in samples:
            set_mode(mode)
            for _ in range(10):
                run()
        torch.cuda.synchronize()
        for rep in range(41):
            for mode in (('on', 'off') if rep % 2 else ('off', 'on')):
                set_mode(mode)
                start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                start.record()
                run()
                end.record()
                end.synchronize()
                samples[mode].append(start.elapsed_time(end))
        for mode in samples:
            set_mode(mode)
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                run()
                torch.cuda.synchronize()
            names = [e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
            copies = sum('memcpy' in name.lower() for name in names)
            counts[mode] = (len(names) - copies, copies)
            print(mode, dict(Counter(name[:100] for name in names)))
        medians = {mode: round(statistics.median(times), 6) for mode, times in samples.items()}
        print(f'T={tokens} H=32 D=128 rope={table_type} pos={index_type} bit_exact=PASS '
              f'median_gpu_ms={medians} launches_(kernel,memcpy)={counts}')
        assert counts['off'][0] > 1 and counts['on'] == (1, 0)

    # Non-contiguous Q must retain eager semantics.
    view = q.transpose(0, 1).contiguous().transpose(0, 1)
    assert not view.is_contiguous()
    assert torch.equal(impl.rotate_bf16(view, positions, rope), impl._eager_rotate(view, positions, rope))
    print('strided fallback PASS')


if __name__ == '__main__':
    with torch.inference_mode():
        main()
