"""Time 40 normal-entry WO-A calls with the two full-step row counts from rank 0."""
import os
import statistics

import torch
from hcu_adapter.kernels import dsv41_grouped_int8_triton as op


@torch.inference_mode()
def main():
    assert os.environ['HIP_VISIBLE_DEVICES'] == '1' and torch.cuda.device_count() == 1
    assert op.supports_grouped_projection(torch.device('cuda', 0)) and op._FAST_WO_A
    torch.manual_seed(128)
    with torch.cuda.stream(torch.cuda.Stream()):
        inputs = [torch.randn(m, 8, 4096, device='cuda', dtype=torch.bfloat16) for m in (4096, 768)]
        layers = [(torch.randint(-128, 128, (8192, 4096), dtype=torch.int8, device='cuda'),
                   torch.rand(8192, 1, device='cuda')) for _ in range(20)]
        graphs = []
        for enabled in [False, True]:
            op._FAST_WO_A = enabled
            for x in inputs:
                op.grouped_projection(x, *layers[0])
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for x in inputs:
                    for weight, scale in layers:
                        op.grouped_projection(x, weight, scale)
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
                    samples[j].append(start.elapsed_time(end))
        base, candidate = map(statistics.median, samples)
        print('paired_ms', samples)
        print('MIXED', base, candidate, base-candidate, 100*(base-candidate)/base)

if __name__ == '__main__':
    main()
