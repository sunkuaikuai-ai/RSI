import statistics

import torch
from hcu_vllm_das import pcp_q_rope
from vllm.platforms import current_platform


@torch.inference_mode()
def run():
    current_platform.import_kernels()
    device = torch.device("cuda", 0)
    print("free and total before cap", torch.cuda.mem_get_info())
    assert torch.cuda.mem_get_info()[0] > 3 * 1024 ** 3
    torch.cuda.set_per_process_memory_fraction(0.028)
    print("provider", pcp_q_rope.__file__, "witness", pcp_q_rope._matches_packed_forward(device))
    torch.manual_seed(160)
    angles = torch.randn(524288, 32, device=device)
    table = torch.cat((angles.cos(), angles.sin()), dim=1)
    del angles
    cache = torch.zeros(1, 64 * 584, device=device, dtype=torch.uint8)
    for rows in (257, 511, 4096, 4102, 4128):
        source = torch.randn(rows, 64, 512, device=device, dtype=torch.bfloat16)
        positions = torch.randint(0, 524288, (rows,), device=device, dtype=torch.int64)
        positions[:3] = torch.tensor([0, 524287, 0], device=device)
        latent = torch.randn(rows, 512, device=device, dtype=source.dtype)

        def bounded(query):
            for first in range(0, rows, 256):
                part = slice(first, first + 256)
                query[part].copy_(torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
                    query[part], latent[part], cache, positions[:0], positions[part], table,
                    64, 1e-6, 64, False, False, True, False))

        def fast(query):
            pcp_q_rope._packed_forward(query, positions, table)

        native = source.clone()
        bounded(native)
        result = source.clone()
        fast(result)
        mismatch = native.view(torch.int16) != result.view(torch.int16)
        count = mismatch.sum().item()
        if count:
            print("mismatch", rows, count, mismatch[..., 448:].sum((0, 1)).tolist())
            raise AssertionError("Q is not bitwise equal")
        del native, mismatch
        times = {"bounded": [], "fast": []}
        peak = {}
        for trial in range(14):
            variants = [bounded, fast] if trial % 2 == 0 else [fast, bounded]
            for variant in variants:
                result.copy_(source)
                torch.cuda.reset_peak_memory_stats()
                before = torch.cuda.memory_allocated()
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                variant(result)
                end.record()
                end.synchronize()
                peak[variant.__name__] = torch.cuda.max_memory_allocated() - before
                if trial >= 4:
                    times[variant.__name__].append(start.elapsed_time(end))
        print("rows", rows, "diff", count, "peak", peak, "median_ms",
              {name: round(statistics.median(group), 5) for name, group in times.items()})
        del result, source, latent
    assert pcp_q_rope._matches_packed_forward(device)
    print("PASS probe")


if __name__ == "__main__":
    run()
