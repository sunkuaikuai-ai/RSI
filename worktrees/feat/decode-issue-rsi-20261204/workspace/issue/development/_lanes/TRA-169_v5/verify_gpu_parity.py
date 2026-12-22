#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone GPU numerical parity, profiler & microbenchmark suite for TRA-169.

Use --lane-dir . to overlay verified sparse inputs on the installed packages.
Without --lane-dir, check installed modules against the lane beside this script.
Run in fresh processes with LIGHTOP_FAST_TOPK512=0 and 1.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import hashlib
import importlib
from importlib.machinery import PathFinder
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch


def parse_args():
    p = argparse.ArgumentParser(description='TRA-169 GPU parity & benchmark check')
    p.add_argument('--lane-dir', type=Path, default=None,
                   help='Candidate root with ready.sha256 and the four runtime files')
    p.add_argument('--adapter-das-dir', type=Path, default=None,
                   help='Optional adapter-das root to prepend onto sys.path')
    p.add_argument('--vllm-hcu-ext-dir', type=Path, default=None,
                   help='Optional vllm-hcu/adapter_extension/src root to prepend')
    p.add_argument('--skip-vllm', action='store_true',
                   help='Skip fp4_indexer_lightop.execute integration check')
    p.add_argument('--bench-iters', type=int, default=20)
    p.add_argument('--bench-warmup', type=int, default=5)
    p.add_argument('--json-out', type=Path, default=None)
    return p.parse_args()


RUNTIME_MODULES = {
    'hcu_adapter.kernels.indexer_topk_lightop': 'adapter-das/hcu_adapter/kernels/indexer_topk_lightop.py',
    'hcu_adapter.kernels.indexer_prefill_wide_topk_triton':
        'adapter-das/hcu_adapter/kernels/indexer_prefill_wide_topk_triton.py',
    'hcu_adapter.features.dsv41.v41_fp8_indexer':
        'adapter-das/hcu_adapter/features/dsv41/v41_fp8_indexer.py',
    'hcu_vllm_das.fp4_indexer_lightop':
        'vllm-hcu/adapter_extension/src/hcu_vllm_das/fp4_indexer_lightop.py',
}


def _checked_inputs(lane):
    hashes = {}
    for line in (lane / 'ready.sha256').read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        digest, filename = line.split(maxsplit=1)
        relative = Path(filename.removeprefix('*')).as_posix()
        if relative in hashes:
            raise ValueError(f'duplicate ready.sha256 entry: {relative}')
        hashes[relative] = digest
    inputs = {}
    for name, relative in RUNTIME_MODULES.items():
        path = (lane / relative).resolve(strict=True)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if not path.is_relative_to(lane) or digest != hashes.get(relative):
            raise ValueError(f'candidate SHA256 mismatch or missing entry: {relative}')
        inputs[name] = (path, digest)
    return inputs


class _LaneFinder:
    """Bind just the candidate leaves, keeping the host's regular packages."""

    def __init__(self, inputs, overlay):
        self.inputs = inputs
        self.overlay = overlay

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in self.inputs:
            return None
        source = self.inputs[fullname][0]
        if not self.overlay:
            installed = PathFinder.find_spec(fullname, path)
            if installed is None or not installed.origin:
                raise ImportError(f'missing installed module {fullname}')
            source = Path(installed.origin).resolve(strict=True)
        return importlib.util.spec_from_file_location(fullname, source, loader=self)

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        # Compile exactly the verified bytes, bypassing stale bytecode caches.
        path = Path(module.__file__)
        expected = self.inputs[module.__name__][1]
        source = path.read_bytes()
        if hashlib.sha256(source).hexdigest() != expected:
            raise RuntimeError(f'wrong runtime module {module.__name__}: {path}')
        exec(compile(source, str(path), 'exec', dont_inherit=True), module.__dict__)


def _bind_modules(args):
    lane = (args.lane_dir or Path(__file__).parent).resolve(strict=True)
    inputs = _checked_inputs(lane)
    if args.skip_vllm:
        del inputs['hcu_vllm_das.fp4_indexer_lightop']
    preloaded = inputs.keys() & sys.modules.keys()
    if preloaded:
        raise RuntimeError(f'candidate modules already loaded, use a fresh process: {sorted(preloaded)}')
    for root in (args.vllm_hcu_ext_dir, args.adapter_das_dir):
        if root is not None:
            sys.path.insert(0, str(root.resolve(strict=True)))
    finder = _LaneFinder(inputs, overlay=args.lane_dir is not None)
    sys.meta_path.insert(0, finder)
    report = {}
    try:
        for name, (source, expected) in inputs.items():
            module = importlib.import_module(name)
            actual = Path(module.__file__).resolve(strict=True)
            digest = hashlib.sha256(actual.read_bytes()).hexdigest()
            if digest != expected or (args.lane_dir is not None and actual != source):
                raise RuntimeError(f'wrong runtime module {name}: {actual} ({digest}), expected {source} ({expected})')
            report[name] = {'path': str(actual), 'sha256': digest, 'input': str(source)}
        if not args.skip_vllm:
            indexer = importlib.import_module('hcu_vllm_das.v41_indexer')
            owner = sys.modules['hcu_adapter.features.dsv41.v41_fp8_indexer']
            if indexer._impl is not owner or indexer._select is not owner.build()['select']:
                raise RuntimeError('Plugin _select is not bound to the verified Adapter')
    finally:
        sys.meta_path.remove(finder)
    return report


def _reference_topk(scores, starts, ends, k=512):
    """Exact PyTorch mbtopk reference + finish_topk / CPU-identical postproc."""
    import torch
    from hcu_adapter.kernels.indexer_topk_post_triton import finish_topk

    rows, width = scores.shape
    values, indices = scores.topk(min(k, width), dim=-1)
    fused = finish_topk(values, indices, starts, ends, k, width)
    if fused is not None:
        return fused
    out = torch.full((rows, k), -1, dtype=torch.int32, device=scores.device)
    selected = (indices - starts[:, None]).to(torch.int32)
    selected.masked_fill_(values == -float('inf'), -1)
    ordered = indices.masked_fill(values == -float('inf'), width).sort(-1).values
    ordered = (ordered - starts[:, None]).to(torch.int32).masked_fill(ordered == width, -1)
    out[:, :indices.shape[1]] = torch.where((ends - starts <= k)[:, None], ordered, selected)
    return out


def _assert_bit_equal(actual, expected, label):
    import torch

    if torch.equal(actual, expected):
        return
    mismatch = actual != expected
    bad_rows = mismatch.any(dim=1).nonzero(as_tuple=False).flatten()[:4].tolist()
    details = []
    for r in bad_rows:
        cols = mismatch[r].nonzero(as_tuple=False).flatten()[:8].tolist()
        details.append(
            f'row={r} cols={cols} actual={actual[r, cols].tolist()} expected={expected[r, cols].tolist()}'
        )
    raise AssertionError(f'{label}: mismatch ({mismatch.sum().item()} elems): ' + '; '.join(details))


def test_grid_matrix():
    import torch
    from hcu_adapter.kernels.indexer_prefill_wide_topk_triton import select_wide_prefill_topk

    device = 'cuda'
    widths = [32772, 40960, 65536, 98304, 98308, 131072, 222692, 262144, 524288]
    rows_list = [2, 7, 8, 16, 32, 64, 84, 85, 127, 128]
    cases = 0

    for width in widths:
        cols = torch.arange(width, device=device)[None, :]
        for rows in rows_list:
            gen = torch.Generator(device=device).manual_seed(169000 + width + rows)
            for bounded in (True, False):
                scores = torch.randn((rows, width), generator=gen, device=device)
                ends = torch.randint(
                    1, width + 1, (rows,), generator=gen, device=device, dtype=torch.int32
                )
                starts = torch.zeros_like(ends)
                # Inject edge row lengths + starts > 0 when enough rows exist.
                ends[0] = 0
                ends[1] = 19
                if rows >= 3:
                    ends[2] = 511
                if rows >= 4:
                    ends[3] = 512
                if rows >= 5:
                    ends[4] = width
                if rows >= 6:
                    starts[5] = 97
                    ends[5] = width + 9
                if rows >= 7:
                    starts[6] = 400
                    ends[6] = 750  # ends - starts == 350 <= 512

                scores.masked_fill_(cols < starts[:, None], -float('inf'))
                ref_scores = scores.masked_fill(cols >= ends[:, None], -float('inf'))
                if bounded:
                    # Poison invalid tail with NaNs so any boundedness leak fails immediately.
                    scores.masked_fill_(cols >= ends[:, None], float('nan'))
                else:
                    # Exercise both -inf tail (row % 2 == 0) and unmasked finite whole-row scan
                    # (matching local_topk(..., valid_lengths=None) semantics).
                    even = (torch.arange(rows, device=device) % 2 == 0)[:, None]
                    ref_scores = torch.where(even, ref_scores, scores)
                    scores = ref_scores.clone()

                out = torch.empty((rows, 512), dtype=torch.int32, device=device)
                ok = select_wide_prefill_topk(scores, starts, ends, out, bounded=bounded)
                assert ok, f'select_wide_prefill_topk returned False for rows={rows}, width={width}, bounded={bounded}'
                expected = _reference_topk(ref_scores, starts, ends, 512)
                _assert_bit_equal(out, expected, f'grid(rows={rows}, width={width}, bounded={bounded})')
                cases += 1

                del scores, ref_scores, expected, out, starts, ends
        del cols
        torch.cuda.empty_cache()
    return cases


def test_adversarial_edge_cases():
    import torch
    from hcu_adapter.kernels.indexer_prefill_wide_topk_triton import select_wide_prefill_topk

    device = 'cuda'
    cases = 0
    for width in (40960, 98304, 131072):
        cols = torch.arange(width, device=device)[None, :]
        for rows in (2, 7, 64, 127):
            gen = torch.Generator(device=device).manual_seed(42169 + width + rows)
            # Construct a torture suite over rows >= 2 (matching mbtopk parity).
            scenarios = [
                'ties_over_1024',
                'ties_under_1024',
                'ties_across_distant_columns',
                'late_positive_zero',
                'signed_zero_cutoff_neg',
                'signed_zero_cutoff_pos',
                'signed_zero_below_cutoff',
                'nan_few',
                'nan_neg_payload',
                'nan_over_1024_and_inf',
                'all_neginf',
                'subnormals',
                'short_lengths_and_starts',
            ]
            for scen_idx, scen in enumerate(scenarios):
                scores = torch.full((rows, width), -10.0, dtype=torch.float32, device=device)
                starts = torch.zeros((rows,), dtype=torch.int32, device=device)
                ends = torch.full((rows,), width - 17, dtype=torch.int32, device=device)
                if scen == 'ties_over_1024':
                    scores[:, ::19] = 1.5
                    scores[:, 100:250] = 3.0  # 150 strict winners + >2000 ties at 1.5
                elif scen == 'ties_under_1024':
                    scores[:, :200] = 4.0
                    scores[:, 200:900] = 2.0  # 700 ties (<= 1024) spanning cutoff at 512
                elif scen == 'ties_across_distant_columns':
                    scores[:, 50:200] = 3.0
                    for boundary in (0, 32768, 65536, 98304):
                        if boundary + 400 < width - 17:
                            scores[:, max(0, boundary - 200):boundary + 200] = 1.5
                elif scen == 'late_positive_zero':
                    scores[:, :600] = -0.0
                    scores[:, width - 300:width - 40] = 0.0
                    scores[:, 4096] = 3.0
                elif scen == 'signed_zero_cutoff_neg':
                    scores.fill_(-5.0)
                    scores[:, 10:150] = 1.0
                    scores[:, 200:350] = 0.0   # +0.0 (positive + +0 < 512)
                    scores[:, 500:1900] = -0.0  # -0.0 spans cutoff
                elif scen == 'signed_zero_cutoff_pos':
                    scores.fill_(-0.0)
                    scores[:, 3:120] = 2.5
                    scores[:, ::97] = 0.0  # ~420..1350 +0.0s; for 98304/131072 > 1000 +0.0s
                elif scen == 'signed_zero_below_cutoff':
                    scores.fill_(-2.0)
                    scores[:, 5:100] = 0.0    # 95 +0.0s
                    scores[:, 100:220] = -0.0  # 120 -0.0s
                    scores[:, 220:700] = -0.25  # cutoff strictly < -0.0 (zero_cutoff == False)
                    # Mix index positions so -0.0 appears at lower column indices than +0.0!
                    scores[:, 50:120] = 0.0
                    scores[:, 10:50] = -0.0
                elif scen == 'nan_few':
                    scores = torch.randn((rows, width), generator=gen, device=device)
                    scores[:, ::307] = float('nan')  # ~130-427 NaNs (<512)
                elif scen == 'nan_neg_payload':
                    scores = torch.randn((rows, width), generator=gen, device=device)
                    scores[:, ::997] = float('inf')
                    scores.view(torch.int32)[:, :width - 17:313] = -4194303  # 0xffc00001
                elif scen == 'nan_over_1024_and_inf':
                    scores = torch.randn((rows, width), generator=gen, device=device)
                    scores[:, ::79] = float('nan')  # > 518 NaNs even at 40960
                    scores[:, ::193] = float('inf')
                elif scen == 'all_neginf':
                    scores.fill_(-float('inf'))
                elif scen == 'subnormals':
                    scores.fill_(-1e-45)
                    scores[:, ::131] = 0.0
                    scores[:, ::137] = -0.0
                    scores[:, ::211] = 1e-45
                elif scen == 'short_lengths_and_starts':
                    scores = torch.randn((rows, width), generator=gen, device=device)
                    short_vals = [0, 1, 19, 127, 511, 512, 513]
                    for r in range(rows):
                        sv = short_vals[(r + scen_idx) % len(short_vals)]
                        if r % 2 == 1 and width > 1000:
                            starts[r] = 97
                            ends[r] = min(width, 97 + sv)
                        else:
                            ends[r] = sv

                scores.masked_fill_(cols < starts[:, None], -float('inf'))
                ref_scores = scores.masked_fill(cols >= ends[:, None], -float('inf'))
                # Bounded=True with NaN poison outside valid prefix
                scores_bounded = ref_scores.masked_fill(cols >= ends[:, None], float('nan'))
                out = torch.empty((rows, 512), dtype=torch.int32, device=device)
                if scen == 'nan_neg_payload':
                    for tensor in (scores_bounded, ref_scores):
                        assert (tensor.view(torch.int32)[:, :width - 17:313] == -4194303).all()
                assert select_wide_prefill_topk(scores_bounded, starts, ends, out, bounded=True)
                expected = _reference_topk(ref_scores, starts, ends, 512)
                _assert_bit_equal(out, expected, f'adv({scen}, rows={rows}, width={width}, bounded=True)')

                # Bounded=False with -inf outside valid prefix
                assert select_wide_prefill_topk(ref_scores, starts, ends, out, bounded=False)
                _assert_bit_equal(out, expected, f'adv({scen}, rows={rows}, width={width}, bounded=False)')
                cases += 2
                del scores, scores_bounded, ref_scores, expected, out
        del cols
        torch.cuda.empty_cache()

    # Contract rejection checks (must return False cleanly without corrupting out)
    logits = torch.zeros((4, 40960), dtype=torch.float32, device=device)
    starts = torch.zeros((4,), dtype=torch.int32, device=device)
    ends = torch.full((4,), 40960, dtype=torch.int32, device=device)
    out = torch.empty((4, 512), dtype=torch.int32, device=device)
    sentinel_out = torch.full((4, 512), -7, dtype=torch.int32, device=device)
    out.copy_(sentinel_out)
    assert not select_wide_prefill_topk(logits[:, :32768], starts, ends, out)
    assert not select_wide_prefill_topk(logits[:0], starts[:0], ends[:0], out[:0])
    assert not select_wide_prefill_topk(logits[:1], starts[:1], ends[:1], out[:1])
    non_contig_ends = torch.arange(8, dtype=torch.int32, device=device)[::2]
    assert not select_wide_prefill_topk(logits, starts, non_contig_ends, out)
    non_contig_starts = torch.zeros((8,), dtype=torch.int32, device=device)[::2]
    assert not select_wide_prefill_topk(logits, non_contig_starts, ends, out)
    # Non-contiguous logits stride(1) != 1 rejected in select_topk_candidates
    strided_logits = torch.zeros((4, 81920), dtype=torch.float32, device=device)[:, ::2]
    assert not select_wide_prefill_topk(strided_logits, starts, ends, out)
    assert torch.equal(out, sentinel_out)
    cases += 6

    # Optional negative-view metadata rejection check (if supported on this torch build)
    if hasattr(torch, '_neg_view'):
        for cand_name, tensor_obj in (('ends', ends), ('logits', logits)):
            try:
                nv = torch._neg_view(tensor_obj)
            except RuntimeError:
                nv = None
            if nv is not None and nv.is_neg():
                if cand_name == 'ends':
                    assert not select_wide_prefill_topk(logits, starts, nv, out)
                else:
                    assert not select_wide_prefill_topk(nv, starts, ends, out)
                cases += 1

    # Numerically negative lengths (ends.neg(), is_neg() == False): zero-sync clamp to 0 -> all -1
    neg_lengths = ends.neg()
    assert not neg_lengths.is_neg()
    assert select_wide_prefill_topk(logits, starts, neg_lengths, out, bounded=True)
    expected_neg = torch.full((4, 512), -1, dtype=torch.int32, device=device)
    _assert_bit_equal(out, expected_neg, 'neg_lengths_clamp_all_neg1')
    expected_ref = _reference_topk(torch.full_like(logits, -float('inf')), starts, neg_lengths, 512)
    _assert_bit_equal(out, expected_ref, 'neg_lengths_clamp_vs_mbtopk')
    cases += 2
    del logits, strided_logits, starts, ends, non_contig_ends, non_contig_starts, out, sentinel_out, neg_lengths, expected_neg, expected_ref
    return cases


def test_direct_scratch():
    """Inspect the live prefix at the actual ragged ABI, then run the real op."""
    import torch
    native = importlib.import_module('lightop.fuse_topk_transform')
    from hcu_adapter.kernels.indexer_prefill_wide_topk_triton import select_wide_prefill_topk

    rows, width = 8, 131072
    boundary = 32768
    starts = torch.zeros(rows, dtype=torch.int32, device='cuda')
    ends = torch.tensor([width, width, 0, 1, boundary - 1, boundary, boundary + 1, width - 17],
                        dtype=torch.int32, device='cuda')
    cols = torch.arange(width, device='cuda')[None, :]
    original = native.topk_transform_ragged_v2
    calls = 0

    def check(scores, lengths, **kwargs):
        nonlocal calls
        assert scores.shape == (rows, width)
        assert kwargs['out_indices'].shape == (rows, 512)
        assert torch.equal(kwargs['out_offsets'], torch.zeros_like(ends))
        limit = ends if bounded else torch.full_like(ends, width)
        assert torch.equal(lengths, limit)
        live = cols < lengths[:, None]
        assert not torch.isnan(scores[live]).any(), 'NaN reached LightOp ragged TopK'
        calls += 1
        return original(scores, lengths, **kwargs)

    with patch.object(native, 'topk_transform_ragged_v2', check):
        for count in (1, 511, 512, 513, 1025):
            # Padded row strides and nonzero storage offsets, including the output.
            scores = torch.full((rows, width + 8), -1., device='cuda', dtype=torch.float32)[:, 4:4 + width]
            bits = scores.view(torch.int32)
            bits[:, :7] = torch.tensor([0x7f800000, 0x7f7fffff, 1, 0, -2147483648,
                                         -2147483647, -8388608], dtype=torch.int32, device='cuda')
            for row, start in enumerate((16, boundary - count // 2)):
                bits[row, start:start + count:2] = -4194303
                bits[row, start + 1:start + count:2] = 0x7fc00001
            ref = scores.masked_fill(cols >= ends[:, None], -float('inf'))
            scores.masked_fill_(cols >= ends[:, None], float('nan'))
            expected = _reference_topk(ref, starts, ends)
            out = torch.empty((rows, 520), device='cuda', dtype=torch.int32)[:, 4:516]
            for bounded, tensor in ((True, scores), (False, ref)):
                assert (tensor.view(torch.int32)[:2] == -4194303).sum() == 2 * ((count + 1) // 2)
                assert select_wide_prefill_topk(tensor, starts, ends, out, bounded=bounded)
                _assert_bit_equal(out, expected, f'direct_scratch({count}, bounded={bounded})')
    assert calls == 10
    return calls


def test_local_topk_and_profiler():
    import torch
    from torch.profiler import ProfilerActivity, profile
    from hcu_adapter.features.dsv41.v41_fp8_indexer import build

    device = 'cuda'
    local_topk = build()['local_topk']
    configs = [
        (1, 98304), (2, 98304), (2, 524288),
        (16, 524288), (64, 131072), (85, 98304), (127, 40960),
    ]
    kernel_summary = []

    for rows, width in configs:
        gen = torch.Generator(device=device).manual_seed(9900 + rows + width)
        logits = torch.randn((rows, width), generator=gen, device=device)
        starts = torch.zeros((rows,), dtype=torch.int32, device=device)
        ends = torch.randint(1, width + 1, (rows,), generator=gen, device=device, dtype=torch.int32)
        if rows > 1:
            ends[0] = 127
            ends[1] = width
        cols = torch.arange(width, device=device)[None, :]
        logits.masked_fill_(cols >= ends[:, None], -float('inf'))
        ref = _reference_topk(logits, starts, ends, 512)

        # Warmup before profiling
        out = local_topk(logits, starts, ends, 512, valid_lengths=None)
        _assert_bit_equal(out, ref, f'local_topk(rows={rows}, width={width})')
        torch.cuda.synchronize()

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            out_prof = local_topk(logits, starts, ends, 512, valid_lengths=None)
            torch.cuda.synchronize()
        _assert_bit_equal(out_prof, ref, f'local_topk_prof(rows={rows}, width={width})')

        cuda_events = [e.key for e in prof.key_averages() if getattr(e, 'device_time_total', 0) > 0 or getattr(e, 'cuda_time_total', 0) > 0]
        all_names = [e.key for e in prof.key_averages()]
        combined = set(cuda_events) | set(all_names)
        bad_mbtopk = [
            name for name in combined
            if any(tok in name.lower() for tok in ('mbtopk', 'gathertopk', 'radixfindkth'))
        ]
        if rows > 1:
            assert not bad_mbtopk and 'aten::topk' not in combined, f'unexpected torch.topk: {bad_mbtopk}'
        has_live = any('_topk_live_scores' in n for n in combined)
        has_order = any('_order_wide_top512' in n for n in combined)
        assert not any('_split_live_scores' in n or '_merge_split_topk' in n for n in combined), combined
        has_fast512 = any('fast_topk512' in n for n in combined)
        if rows == 1:
            assert 'aten::topk' in combined, f'missing single-row torch.topk: {combined}'
            assert not (has_live or has_order or has_fast512)
            route = 'torch_topk'
        else:
            assert has_live and has_order, combined
            if os.getenv('LIGHTOP_FAST_TOPK512') == '0':
                assert not has_fast512 and any('adaptive_topk_kernel' in n for n in combined), combined
            else:
                for stage in ('proposal', 'compact', 'finalize'):
                    assert any(f'fast_topk512_{stage}_kernel' in n for n in combined), combined
            route = 'direct_top512'
        kernel_summary.append({
            'rows': rows,
            'width': width,
            'route': route,
            'mbtopk_hits': len(bad_mbtopk),
            'saw_topk_live_scores': has_live,
            'saw_order_wide_top512': has_order,
            'saw_fast_topk512': has_fast512,
        })
        del logits, ref, out, out_prof, cols, starts, ends
        torch.cuda.empty_cache()

    return kernel_summary


@contextmanager
def _noop_pages():
    yield None


def _fp4_cases():
    # Keep the original full chunks, then exercise the final single query.
    yield 32, 98304, 512, None, None
    yield 32, 131072, 512, None, None
    for budget in (32, 128):
        for width, length in ((65536, 0), (131072, 511), (262144, 512), (524288, 513)):
            yield budget, width, 512, 'ties', length
        for pattern in ('unique', 'cutoff', 'ties', 'zeros', 'neginf', 'nan'):
            yield budget, 524288, 512, pattern, 524288
    for k in (1024, 2048):
        yield 128, 524288, k, 'ties', 524288


def _set_tail(row, pattern):
    import torch

    if pattern == 'unique':
        row.copy_(torch.arange(row.numel(), dtype=row.dtype, device=row.device))
    elif pattern == 'cutoff':
        row.fill_(1.)
        row[:511] = 2.
    elif pattern == 'ties':
        row.fill_(1.)
    elif pattern == 'zeros':
        row.zero_()
        row[::2] = -0.
    elif pattern == 'neginf':
        row.fill_(-float('inf'))
    elif pattern == 'nan':
        row[::127] = float('inf')
        row.view(torch.int32)[::313] = -4194303
        assert (row.view(torch.int32)[::313] == -4194303).all()
    else:
        raise ValueError(pattern)


def test_fp4_lightop_execute_dispatch():
    """Check actual FP4 chunk routing and every output index against per-chunk Torch."""
    import torch
    from torch.profiler import ProfilerActivity, profile
    from hcu_vllm_das import fp4_indexer_lightop as lightop, v41_indexer
    from hcu_vllm_das.dsa_prefill_pages import PrefillPages, prefill_pages_scope
    from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadata

    device = 'cuda'
    results = []
    for budget, width, k, pattern, length in _fp4_cases():
        capacity = budget * 1024**2 // (4 * width)
        rows = capacity + int(pattern is not None)
        expected_kernel = '_order_wide_top512'
        label = f'{budget}MiB:{rows}x{width}:k={k}:{pattern}:{length}'
        total_seq_lens = width
        gen = torch.Generator(device=device).manual_seed(16977 + rows + width)
        mock_scores = torch.randn((rows, width), generator=gen, device=device)
        mock_scores[:, 10:250] = 0.0
        mock_scores[:, 250:500] = -0.0

        # Dummy tensors satisfying _validate() without touching real model weights/cache.
        k_cache_view = torch.zeros((2, 64, 68), dtype=torch.uint8, device=device)
        hidden = torch.empty((rows, 1), dtype=torch.bfloat16, device=device)
        q_packed = torch.zeros((rows, 32, 64), dtype=torch.uint8, device=device)
        q_scale = torch.zeros((rows, 32), dtype=torch.int32, device=device)
        q_bf16 = torch.zeros((rows, 32, 128), dtype=torch.bfloat16, device=device)
        query = lightop.Fp4Query(q_packed, q_scale, q_bf16)
        weights = torch.zeros((rows, 32), dtype=torch.float32, device=device)
        topk_buf = torch.full((rows, k + 8), -99, dtype=torch.int32, device=device)

        ks = torch.zeros((rows,), dtype=torch.int32, device=device)
        ke = torch.linspace(127, total_seq_lens, rows, device=device, dtype=torch.int32)
        ke[0] = 0
        ke[1] = 19
        ke[2] = 512
        if pattern is not None:
            ke[-1] = length
            _set_tail(mock_scores[-1], pattern)

        cols = torch.arange(width, device=device)[None, :]
        ref_scores = mock_scores.masked_fill(cols >= ke[:, None], -float('inf'))
        poisoned_scores = ref_scores.masked_fill(cols >= ke[:, None], float('nan'))
        # The 1-row Torch tie policy depends on the batch shape.
        expected = torch.cat([
            _reference_topk(ref_scores[i:i + capacity], ks[i:i + capacity], ke[i:i + capacity], k)
            for i in range(0, rows, capacity)
        ])

        chunk = SimpleNamespace(
            token_start=0,
            token_end=rows,
            total_seq_lens=total_seq_lens,
            max_seqlen_k=total_seq_lens,
            skip_kv_gather=False,
            block_table=torch.zeros((1, (total_seq_lens + 63) // 64), dtype=torch.int32, device=device),
            token_to_seq=torch.zeros((total_seq_lens,), dtype=torch.int32, device=device),
            cu_seq_lens=torch.zeros((2,), dtype=torch.int32, device=device),
            cu_seqlen_ks=ks,
            cu_seqlen_ke=ke,
        )

        class _FakeMeta(DeepseekV32IndexerMetadata):
            def __init__(self):
                self.num_decode_tokens = 0
                self.num_prefill_tokens = rows
                self.decode = None
                self.prefill = SimpleNamespace(chunks=[chunk])

        meta = _FakeMeta()
        layer = SimpleNamespace(
            k_cache=SimpleNamespace(kv_cache=k_cache_view, prefix='layer.0'),
            topk_indices_buffer=topk_buf,
            topk_tokens=k,
            max_model_len=width,
            candidate_blocks=None,
            candidate_write=False,
            candidate_block_size=8,
            fp4_max_logits_bytes=budget * 1024 * 1024,
            fp4_widen_short_prefill=False,
        )

        def prefill(q_in, kv, w, cu_ks, cu_ke, mask, pw, cb, cql):
            start = cu_ke.storage_offset() - ke.storage_offset()
            assert pw == width and start in (0, capacity)
            return poisoned_scores[start:start + len(cu_ke)].clone()

        fake_providers = lightop.Providers(
            gather=lambda flat, slots, pr: torch.empty((0,), dtype=torch.uint8, device=device),
            prefill=prefill,
            decode=lambda *a, **kw: None,
            native=None,
        )
        forward_ctx = SimpleNamespace(attn_metadata={'layer.0': meta})

        pages_variants = [
            ('pages=None', None),
            ('has_cached_prefix=False', PrefillPages({}, {}, complete_prompts=False, has_cached_prefix=False)),
            ('has_cached_prefix=True', PrefillPages({}, {}, complete_prompts=True, has_cached_prefix=True)),
        ]
        with patch.object(lightop, 'get_forward_context', return_value=forward_ctx), \
             patch.object(lightop, 'providers', return_value=fake_providers):
            for name, pages in pages_variants:
                cm = _noop_pages() if pages is None else prefill_pages_scope(pages)
                with cm:
                    lightop.execute(layer, hidden, query, weights)
                    _assert_bit_equal(topk_buf[:, :k], expected, f'{label}:{name}')
                    torch.cuda.synchronize()
                    with patch.object(v41_indexer, '_select', wraps=v41_indexer._select) as select:
                        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                            lightop.execute(layer, hidden, query, weights)
                            torch.cuda.synchronize()
                    _assert_bit_equal(topk_buf[:, :k], expected, f'{label}:{name}:profile')
                    assert (topk_buf[:, k:] == -99).all(), 'output padding overwritten'
                    fallback_rows = [capacity] if k != 512 else []
                    if pattern is not None:
                        fallback_rows.append(1)
                    assert [call.args[0].shape[0] for call in select.call_args_list] == fallback_rows
                    assert all(not call.kwargs.get('bounded', False) for call in select.call_args_list)
                    counts = {e.key: e.count for e in prof.key_averages()}
                    assert counts.get('aten::topk', 0) == len(fallback_rows), (label, counts)
                    assert not any('_topk_native_output' in n for n in counts), (label, counts)
                    if k == 512:
                        assert any(expected_kernel in n for n in counts), (label, expected_kernel, counts)
                    if not fallback_rows:
                        bad = [n for n in counts if any(t in n.lower() for t in
                                                        ('mbtopk', 'gathertopk', 'radixfindkth'))]
                        assert not bad, f'{label}:{name} hit mbtopk: {bad}'
                    results.append({'case': label, 'pages': name, 'torch_rows': fallback_rows,
                                    'kernel': expected_kernel if k == 512 else 'torch_topk'})
                    del select

        del mock_scores, ref_scores, poisoned_scores, expected, k_cache_view, chunk, cols, ks, ke
        torch.cuda.empty_cache()
    return results


def benchmark_and_memory(iters=20, warmup=5):
    import torch
    from hcu_adapter.kernels.indexer_prefill_wide_topk_triton import select_wide_prefill_topk
    from hcu_adapter.kernels.indexer_topk_post_triton import finish_topk

    device = 'cuda'
    # 32/128 MiB chunks, including a non-divisible width and minimum admitted rows.
    shapes = [
        (64, 524288),
        (150, 222692),
        (127, 65540),
        (85, 98304),
        (64, 131072),
        (32, 262144),
        (16, 524288),
        (2, 524288),
    ]
    rows_out = []

    cases = [(r, w, w - 37) for r, w in shapes]
    # Wide storage with a short live prefix can invert the measured speedup.
    cases.extend((24, 131072, length) for length in (3073, 8192, 131072))
    for rows, width, live in cases:
        gen = torch.Generator(device=device).manual_seed(777 + rows + width)
        logits = torch.randn((rows, width), generator=gen, device=device)
        starts = torch.zeros((rows,), dtype=torch.int32, device=device)
        ends = torch.full((rows,), live, dtype=torch.int32, device=device)
        cols = torch.arange(width, device=device)[None, :]
        logits.masked_fill_(cols >= ends[:, None], -float('inf'))
        out = torch.empty((rows, 512), dtype=torch.int32, device=device)

        # Warmup both paths so Triton JIT and allocator blocks settle before memory probe.
        for _ in range(warmup):
            assert select_wide_prefill_topk(logits, starts, ends, out, bounded=True)
            v, i = logits.topk(512, dim=-1)
            _ = finish_topk(v, i, starts, ends, 512, width)
            del v, i
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

        before_alloc = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        assert select_wide_prefill_topk(logits, starts, ends, out, bounded=True)
        torch.cuda.synchronize()
        after_alloc = torch.cuda.memory_allocated(device)
        peak_delta_mb = (torch.cuda.max_memory_allocated(device) - before_alloc) / (1024 * 1024)
        persistent_delta = after_alloc - before_alloc
        assert persistent_delta == 0, f'Persistent memory leaked {persistent_delta} bytes for ({rows}, {width})'

        _assert_bit_equal(out, _reference_topk(logits, starts, ends),
                          f'benchmark(rows={rows}, width={width}, live={live})')
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            select_wide_prefill_topk(logits, starts, ends, out, bounded=True)
        ev1.record()
        torch.cuda.synchronize()
        wide_ms = ev0.elapsed_time(ev1) / iters

        ev0.record()
        for _ in range(iters):
            v, i = logits.topk(512, dim=-1)
            res = finish_topk(v, i, starts, ends, 512, width)
            del v, i, res
        ev1.record()
        torch.cuda.synchronize()
        mbtopk_ms = ev0.elapsed_time(ev1) / iters

        rows_out.append({
            'rows': rows,
            'width': width,
            'route': 'direct_top512',
            'valid_length': live,
            'logits_mb': round(rows * width * 4 / (1024 * 1024), 2),
            'wide_ms': round(wide_ms, 4),
            'mbtopk_ms': round(mbtopk_ms, 4),
            'speedup': round(mbtopk_ms / max(wide_ms, 1e-6), 2),
            'transient_peak_delta_mb': round(peak_delta_mb, 2),
            'persistent_delta_bytes': persistent_delta,
        })
        del logits, cols, starts, ends, out
        torch.cuda.empty_cache()

    return rows_out


def main():
    args = parse_args()
    if not __debug__:
        raise RuntimeError('parity checks require Python assertions')
    modules = _bind_modules(args)
    print('[modules]', json.dumps(modules, sort_keys=True))

    import torch
    import triton
    from lightop import op
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA/HIP GPU is required inside the 160 container')
    props = torch.cuda.get_device_properties(0)
    arch = getattr(props, 'gcnArchName', 'unknown')

    binary = Path(op.__file__).resolve(strict=True)
    with binary.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    t0 = time.perf_counter()
    report = {
        'env': {
            'lane': 'TRA-169_v5',
            'lightop_op': {'path': str(binary), 'sha256': digest},
            'torch': torch.__version__,
            'triton': triton.__version__,
            'hip': torch.version.hip,
            'device': props.name,
            'gcnArchName': arch,
            'multi_processor_count': props.multi_processor_count,
            'modules': modules,
            'LIGHTOP_FAST_TOPK512': os.getenv('LIGHTOP_FAST_TOPK512', 'default'),
            'skip_vllm': args.skip_vllm,
        }
    }
    print(f"[env] device={props.name} arch={arch} sms={props.multi_processor_count}")

    n_grid = test_grid_matrix()
    print(f"[PASS] grid_matrix: {n_grid} cases bit-exact vs PyTorch mbtopk")
    report['grid_matrix_cases'] = n_grid

    n_adv = test_adversarial_edge_cases()
    print(f"[PASS] adversarial_edge_cases: {n_adv} checks bit-exact + contract guards")
    report['adversarial_cases'] = n_adv

    report['direct_scratch_cases'] = test_direct_scratch()
    prof_summary = test_local_topk_and_profiler()
    print(f"[PASS] local_topk_profiler: {len(prof_summary)} configs including single-row Torch fallback")
    report['local_topk_profiler'] = prof_summary

    if not args.skip_vllm:
        exec_variants = test_fp4_lightop_execute_dispatch()
        print(f"[PASS] fp4_lightop_execute: {len(exec_variants)} cases")
        report['fp4_lightop_execute'] = exec_variants
    else:
        report['fp4_lightop_execute'] = 'explicitly skipped with --skip-vllm'

    bench = benchmark_and_memory(iters=args.bench_iters, warmup=args.bench_warmup)
    report['benchmark'] = bench
    for row in bench:
        print(
            f"[BENCH] ({row['rows']:3d}, {row['width']:6d}) [{row['route']}] live={row['valid_length']} logits={row['logits_mb']:5.2f}MB | "
            f"wide={row['wide_ms']:6.3f}ms vs mbtopk={row['mbtopk_ms']:6.3f}ms ({row['speedup']:5.2f}x) | "
            f"peak_delta={row['transient_peak_delta_mb']:5.2f}MB persistent={row['persistent_delta_bytes']}B"
        )
    report['elapsed_sec'] = round(time.perf_counter() - t0, 2)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        print(f"[INFO] wrote report to {args.json_out}")


if __name__ == '__main__':
    main()
