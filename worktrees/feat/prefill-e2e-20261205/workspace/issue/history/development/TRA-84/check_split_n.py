"""Probe the math of two N=512 outputs on CPU with BF16 operand values."""
import json
import os

import torch


def stats(matrix, reference):
    error = (matrix.double() - reference).abs()
    return {'max_abs_error': float(error.max()), 'mean_abs_error': float(error.mean())}


def compare(rows, hidden, cancellation):
    rng = torch.Generator().manual_seed(184 + rows + hidden)
    x = (torch.randn(rows, hidden, generator=rng) / hidden**0.5).bfloat16()
    w = torch.randn(1024, hidden, generator=rng).bfloat16()
    if cancellation:
        x[:, hidden//2:] = x[:, :hidden//2]
        w[:, hidden//2:] = -w[:, :hidden//2]
    lhs, weight = x.float(), w.float()
    whole = lhs @ weight.T
    split = torch.cat([lhs @ half.T for half in weight.split(512)], dim=1)
    exact = lhs.double() @ weight.double().T
    return {'assumed_shape': [rows, 1024, hidden], 'cancellation': cancellation,
            'equal': bool(torch.equal(whole, split)),
            'unequal_entries': int((whole != split).sum()),
            'max_split_vs_whole': float((whole - split).abs().max()),
            'single_vs_fp64': stats(whole, exact), 'split_vs_fp64': stats(split, exact)}


if __name__ == '__main__':
    assert all(os.environ.get(k) == '' for k in
               ('CUDA_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES'))
    assert torch.version.cuda is None and torch.version.hip is None
    torch.set_num_threads(4)
    print(json.dumps({'torch': torch.__version__, 'compute': 'CPU fp32 on exact BF16 values',
                      'cases': [compare(4096, 5120, False), compare(64, 5120, True)]}, indent=2))
