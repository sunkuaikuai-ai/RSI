#!/usr/bin/env python3
"""Summarize archived device intervals and model the candidate payload separately."""
import json
from pathlib import Path
import re
from statistics import median

HERE = Path(__file__).resolve().parent


def stats(values):
    return dict(min=min(values), median=median(values), max=max(values))


def payload(rows, logits):
    row_bytes = 5120 * 2
    stock = 4 * rows * row_bytes
    candidate = (rows + logits) * row_bytes
    return dict(per_rank_input_bytes_stock=stock, per_rank_input_bytes_candidate=candidate,
                per_rank_output_bytes_stock=8 * stock, per_rank_output_bytes_candidate=8 * candidate,
                row_padding=rows, logits_rows=logits, input_reduction_fraction=1 - candidate / stock)


def main():
    ranks = json.loads((HERE / 'trace-audit.json').read_text())['ranks']
    assert [rank['rank'] for rank in ranks] == list(range(8))
    assert all(len(rank['steps']) == 5 for rank in ranks)
    steps = []
    for group in zip(*(rank['steps'] for rank in ranks), strict=True):
        phase = group[0]['phase']
        assert all(step['phase'] == phase for step in group)
        assert all(step['prompt_logprobs_compute_logits_calls'] == step['draft_query_calls'] == 0
                   for step in group)
        assert all(len(step['four_gathers']) == 4 for step in group)
        contracts = [[(g['Seq'], g['In msg nelems'], g['Group size'], g['dtype'])
                      for g in step['four_gathers']] for step in group]
        assert all(contract == contracts[0] for contract in contracts)
        rows, = {nelems // 5120 for _, nelems, width, dtype in contracts[0]
                 if width == 8 and dtype == 'BFloat16'}
        reqs = int(re.match(r'execute_context_(\d+)\(', phase)[1])
        steps.append(dict(
            phase=phase,
            stock_four_gather_kernel_ms_across_ranks=stats(
                [sum(g['gpu_us'] for g in step['four_gathers']) / 1000 for step in group]),
            stock_main_proj_gemm_kernel_ms_across_ranks=stats(
                [step['projection']['gpu_us'] / 1000 for step in group]),
            payload_model_assuming_one_logit_row_per_request=payload(rows, reqs)))
    print(json.dumps(dict(
        trace_metric='Sum of durations of the four kernels on each rank, including cross-rank wait; no critical-path or candidate latency inference.',
        payload_metric='Logical BF16 tensor bytes submitted to and returned from all-gather per rank; excludes protocol, topology and temporary tensor allocations.',
        archived_steps=steps, synthetic_4k_eight_request_payload_model=payload(4096, 8),
    ), indent=2))


if __name__ == '__main__':
    main()
