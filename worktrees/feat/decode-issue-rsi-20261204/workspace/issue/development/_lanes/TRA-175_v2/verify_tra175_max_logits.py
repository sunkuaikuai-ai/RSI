#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone GPU parity & MAX_LOGITS_MB sweep harness for TRA-175.

Designed to run inside the 160 ROCm/gfx938 container (NOT on bw47):
  python3 -B -u /lane/verify_tra175_max_logits.py \
    --lane-dir /tra169 \
    --json-out /out/tra175_sweep_result.json
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import hashlib
import importlib
import importlib.util
import inspect
import json
import math
from pathlib import Path
import struct
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch


def parse_args():
    p = argparse.ArgumentParser(description='TRA-175 VLLM_SPARSE_INDEXER_MAX_LOGITS_MB GPU parity & sweep')
    lane = p.add_mutually_exclusive_group()
    lane.add_argument('--lane-dir', type=Path, help='TRA-169 sparse lane or merged source root')
    lane.add_argument('--tra169-dir', '--tra169-lane-dir', type=Path, help='Alias for --lane-dir')
    p.add_argument('--adapter-das-dir', type=Path, default=None,
                   help='Optional adapter-das root to prepend onto sys.path')
    p.add_argument('--vllm-hcu-ext-dir', type=Path, default=None,
                   help='Optional vllm-hcu/adapter_extension/src root to prepend onto sys.path')
    p.add_argument('--widths', type=str, default='65536,131072,222690,262144,524288',
                   help='Comma-separated TRA-164 prefill widths to benchmark')
    p.add_argument('--mbs', type=str, default='32,64,128,256',
                   help='Comma-separated MAX_LOGITS_MB values (first value must be 32 for baseline parity)')
    p.add_argument('--mq', type=int, default=4096,
                   help='Query token count M_q (default 4096 = 32768 / PCP8)')
    p.add_argument('--max-model-len', type=int, default=524288,
                   help='Layer max_model_len passed to prefill_chunk_rows (default 524288)')
    p.add_argument('--diag-rows', type=str, default='148,300,696',
                   help='Comma-separated TRA-164 chunk row counts for 1_stage vs split_k check')
    p.add_argument('--iters', type=int, default=5,
                   help='Timed iterations per (width, MAX_LOGITS_MB) cell')
    p.add_argument('--warmup', type=int, default=2,
                   help='Warmup iterations per (width, MAX_LOGITS_MB) cell')
    p.add_argument('--memory-fraction', type=float, default=None,
                   help='Optional per-process VRAM fraction (e.g. 0.045 matching check169v3.py)')
    p.add_argument('--min-free-gib', type=float, default=1.5,
                   help='Minimum free GPU GiB preflight guard (default 1.5)')
    p.add_argument('--skip-vllm', action='store_true',
                   help='Skip fp4_indexer_lightop.execute integration check')
    p.add_argument('--allow-exact-score-ties', action='store_true',
                   help='Allow Top512 index ties only when recomputed FP32 scores are bitwise identical')
    p.add_argument('--json-out', type=Path, default=None,
                   help='Optional JSON output report path')
    return p.parse_args()


def _parse_int_csv(raw: str) -> list[int]:
    vals = [int(part.strip()) for part in raw.split(',') if part.strip()]
    if not vals:
        raise ValueError(f'Expected non-empty integer CSV, got {raw!r}')
    return vals


RUNTIME_MODULES = {
    'hcu_adapter.kernels.indexer_topk_lightop': 'adapter-das/hcu_adapter/kernels/indexer_topk_lightop.py',
    'hcu_adapter.kernels.indexer_prefill_wide_topk_triton':
        'adapter-das/hcu_adapter/kernels/indexer_prefill_wide_topk_triton.py',
    'hcu_adapter.features.dsv41.v41_fp8_indexer':
        'adapter-das/hcu_adapter/features/dsv41/v41_fp8_indexer.py',
    'hcu_vllm_das.fp4_indexer_lightop':
        'vllm-hcu/adapter_extension/src/hcu_vllm_das/fp4_indexer_lightop.py',
}


def _lane_root(args):
    explicit = args.lane_dir or args.tra169_dir
    if explicit is not None:
        return explicit.resolve(strict=True)
    siblings = Path(__file__).resolve().parent.parent
    for root in (siblings / 'TRA-169_v3', Path('/tra169'), siblings / 'TRA-169_v4'):
        if root.is_dir():
            return root.resolve()
    raise FileNotFoundError('Supply --lane-dir with the TRA-169 candidate to verify')


def _checked_inputs(root):
    root = root.resolve(strict=True)
    inputs = {}
    for name, relative in RUNTIME_MODULES.items():
        path = (root / relative).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError(f'candidate file outside lane: {relative}')
        inputs[name] = (path, hashlib.sha256(path.read_bytes()).hexdigest())

    ready = root / 'ready.sha256'
    if ready.is_file():
        hashes = {}
        for line in ready.read_text().splitlines():
            if not line.strip():
                continue
            digest, filename = line.split(maxsplit=1)
            relative = Path(filename.removeprefix('*')).as_posix()
            if relative in hashes:
                raise ValueError(f'duplicate ready.sha256 entry: {relative}')
            hashes[relative] = digest
        for name, relative in RUNTIME_MODULES.items():
            if hashes.get(relative) != inputs[name][1]:
                raise ValueError(f'missing or mismatched SHA256: {relative}')
    else:
        # A merged tree may lack the lane inventory. Require one complete known set.
        known = json.loads(Path(__file__).with_name('manifest.json').read_text())['companion_sha256']
        if {name: digest for name, (_, digest) in inputs.items()} not in known.values():
            raise ValueError('unrecognized TRA-169 sources without ready.sha256')
    return inputs


class _LaneFinder:
    """Bind just the candidate leaves, keeping the host's regular packages."""

    def __init__(self, inputs):
        self.inputs = inputs

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in self.inputs:
            return None
        source = self.inputs[fullname][0]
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
    lane = _lane_root(args)
    inputs = _checked_inputs(lane)
    preloaded = inputs.keys() & sys.modules.keys()
    if preloaded:
        raise RuntimeError(f'candidate modules already loaded, use a fresh process: {sorted(preloaded)}')
    for root in (args.adapter_das_dir or lane / 'adapter-das',
                 args.vllm_hcu_ext_dir or lane / 'vllm-hcu/adapter_extension/src'):
        sys.path.insert(0, str(root.resolve(strict=True)))
    finder = _LaneFinder(inputs)
    sys.meta_path.insert(0, finder)
    report = {}
    try:
        for name, (source, expected) in inputs.items():
            module = importlib.import_module(name)
            actual = Path(module.__file__).resolve(strict=True)
            digest = hashlib.sha256(actual.read_bytes()).hexdigest()
            if digest != expected or actual != source or module.__loader__ is not finder:
                raise RuntimeError(f'wrong runtime module {name}: {actual} ({digest}), expected {source} ({expected})')
            report[name] = {'path': str(actual), 'sha256': digest, 'input': str(source)}
        from hcu_adapter.kernels import indexer_prefill_wide_topk_triton as wide
        from hcu_adapter.kernels import indexer_topk_lightop as topk
        inspect.signature(wide.select_wide_prefill_topk).bind(None, None, None, None, bounded=True)
        inspect.signature(topk.select_split_topk_candidates).bind(None, None, None, valid_lengths=None)
        if (wide.select_split_topk_candidates is not topk.select_split_topk_candidates
                or wide.select_topk_candidates is not topk.select_topk_candidates
                or not hasattr(wide, '_merge_split_topk')):
            raise RuntimeError('incompatible TRA-169 TopK bindings')
        if not args.skip_vllm:
            indexer = importlib.import_module('hcu_vllm_das.v41_indexer')
            owner = sys.modules['hcu_adapter.features.dsv41.v41_fp8_indexer']
            if indexer._impl is not owner or indexer._select is not owner.build()['select']:
                raise RuntimeError('Plugin _select is not bound to the verified Adapter')
    finally:
        sys.meta_path.remove(finder)
    return report


def _make_fp4_inputs(mq: int, width: int, device: str, seed: int):
    import torch

    prefill_width = (width + 3) // 4 * 4
    gen = torch.Generator(device=device).manual_seed(seed)
    q_bf16 = (torch.randn((mq, 32, 128), generator=gen, device=device, dtype=torch.float32) * 0.5).to(
        torch.bfloat16
    ).contiguous()
    k_data = torch.randint(-128, 128, (prefill_width, 64), generator=gen, device=device, dtype=torch.int8).contiguous()
    # Valid finite UE8M0 scale exponents in [122, 132] (avoids 0x00 underflow / 0xff NaN).
    scale_bytes = torch.randint(122, 133, (prefill_width, 4), generator=gen, device=device, dtype=torch.int32)
    k_scale = (
        scale_bytes[:, 0]
        | (scale_bytes[:, 1] << 8)
        | (scale_bytes[:, 2] << 16)
        | (scale_bytes[:, 3] << 24)
    ).contiguous()
    weights = (torch.rand((mq, 32), generator=gen, device=device, dtype=torch.float32) * 0.20 + 0.05).contiguous()

    base = max(0, width - mq)
    ks = torch.zeros((mq,), device=device, dtype=torch.int32)
    ke = torch.arange(base + 1, base + mq + 1, device=device, dtype=torch.int32).clamp_(max=width).contiguous()
    return prefill_width, q_bf16, k_data, k_scale, weights, ks, ke


def _planned_route(rows, width):
    if rows < 2 or width <= 32768:
        return 'select_topk'
    return 'split_k' if rows < 85 or width > 98304 else '1_stage'


def _record(routes, logits, route):
    if routes is not None:
        rows, width = logits.shape
        routes.append({'rows': rows, 'width': width, 'planned_route': _planned_route(rows, width),
                       'route': route})


@contextmanager
def _observe_wide(wide):
    """Observe candidate providers in the selector's own namespace, outside timed passes."""
    routes = []
    selected = None
    original = wide.select_wide_prefill_topk

    def observe(provider, route):
        def call(*args, **kwargs):
            nonlocal selected
            result = provider(*args, **kwargs)
            if result is not None:
                selected = route
            return result
        return call

    def select(logits, *args, **kwargs):
        nonlocal selected
        selected = None
        success = original(logits, *args, **kwargs)
        if success:
            if selected is None:
                raise AssertionError('wide selector succeeded without an observed candidate provider')
            _record(routes, logits, selected)
        return success

    split = observe(wide.select_split_topk_candidates, 'split_k')
    single = observe(wide.select_topk_candidates, '1_stage')
    with (patch.object(wide, 'select_split_topk_candidates', split),
          patch.object(wide, 'select_topk_candidates', single),
          patch.object(wide, 'select_wide_prefill_topk', select)):
        yield routes


def _route_summary(routes, mq, chunk_rows, width):
    expected = [min(chunk_rows, mq - start) for start in range(0, mq, chunk_rows)]
    if [r['rows'] for r in routes] != expected or any(r['width'] != width for r in routes):
        raise AssertionError(f'incomplete chunk trace: expected {expected} x {width}, saw {routes}')
    counts = dict.fromkeys(('1_stage', 'split_k', 'select_topk', 'torch'), 0)
    for chunk in routes:
        counts[chunk['route']] += 1
    return {'route_counts': counts, 'chunk_routes': routes}


def _dispatch_topk(logits, starts, lengths, out, *, wide_mod, select_topk, finish_topk, routes=None):
    import torch

    rows, width = logits.shape
    if width > 32768 and rows >= 2 and wide_mod is not None:
        if wide_mod.select_wide_prefill_topk(logits, starts, lengths, out, bounded=True):
            return
    selected = select_topk(logits, starts, lengths, 512, valid_lengths=lengths.clamp(0, width))
    if selected is not None:
        out.copy_(selected)
        _record(routes, logits, 'select_topk')
        return
    # clean_logits=False leaves the suffix undefined. Mask it before the Torch fallback.
    columns = torch.arange(width, device=logits.device)
    logits.masked_fill_(columns[None, :] >= lengths[:, None], -float('inf'))
    vals, idx = logits.topk(min(512, width), dim=-1)
    finished = finish_topk(vals, idx, starts, lengths, 512, width)
    if finished is not None:
        out.copy_(finished)
    else:
        indices = idx.masked_fill(vals == -float('inf'), width)
        ordered = indices.sort(dim=-1).values
        indices = torch.where((lengths <= 512)[:, None], ordered, indices)
        out.fill_(-1)
        out[:, :idx.shape[1]].copy_(indices.masked_fill(indices == width, -1))
    _record(routes, logits, 'torch')


def _run_chunked_fp4_pass(
    q_bf16,
    k_data,
    k_scale,
    weights,
    ks,
    ke,
    out,
    *,
    prefill_width: int,
    chunk_rows: int,
    fp8_fp4_mqa_logits,
    wide_mod,
    select_topk,
    finish_topk,
    routes=None,
    collect_timing: bool = False,
):
    import torch

    mq = q_bf16.shape[0]
    device = q_bf16.device
    out.fill_(-1)
    chunks = 0
    if collect_timing:
        pass_start = torch.cuda.Event(enable_timing=True)
        pass_end = torch.cuda.Event(enable_timing=True)
        ev_pairs = []
        pass_start.record()

    for row_start in range(0, mq, chunk_rows):
        row_end = min(mq, row_start + chunk_rows)
        chunks += 1
        if collect_timing:
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev2 = torch.cuda.Event(enable_timing=True)
            ev0.record()

        logits = fp8_fp4_mqa_logits(
            (q_bf16[row_start:row_end].contiguous(), None),
            (k_data, k_scale),
            weights[row_start:row_end].contiguous(),
            ks[row_start:row_end],
            ke[row_start:row_end],
            False,
            prefill_width,
        )
        if collect_timing:
            ev1.record()

        n = row_end - row_start
        starts = torch.zeros((n,), dtype=torch.int32, device=device)
        lengths = (ke[row_start:row_end] - ks[row_start:row_end]).contiguous()
        _dispatch_topk(
            logits,
            starts,
            lengths,
            out[row_start:row_end],
            routes=routes,
            wide_mod=wide_mod,
            select_topk=select_topk,
            finish_topk=finish_topk,
        )
        del logits, starts, lengths
        if collect_timing:
            ev2.record()
            ev_pairs.append((ev0, ev1, ev2))

    if not collect_timing:
        return chunks, 0.0, 0.0, 0.0

    pass_end.record()
    torch.cuda.synchronize()
    mqa_ms = sum(ev0.elapsed_time(ev1) for ev0, ev1, _ in ev_pairs)
    topk_ms = sum(ev1.elapsed_time(ev2) for _, ev1, ev2 in ev_pairs)
    e2e_ms = pass_start.elapsed_time(pass_end)
    return chunks, mqa_ms, topk_ms, e2e_ms


def _validate_indices(indices, length, label, row):
    live = min(length, len(indices))
    if (any(i < 0 or i >= length for i in indices[:live])
            or any(i != -1 for i in indices[live:])
            or len(set(indices[:live])) != live):
        raise AssertionError(f'{label}: invalid, duplicate or missing index at row={row} length={length}')


def _check_parity(actual, expected, *, q_bf16, k_data, k_scale, weights, ks, ke,
                  prefill_width, fp8_fp4_mqa_logits, label, allow_exact_ties: bool):
    if actual.shape != expected.shape or actual.shape != (q_bf16.shape[0], 512):
        raise AssertionError(f'{label}: unexpected Top512 shapes {actual.shape}, {expected.shape}')
    if ks.shape != (actual.shape[0],) or ke.shape != ks.shape:
        raise AssertionError(f'{label}: expected one window per Top512 row')
    lengths = (ke - ks).tolist()
    bad_rows = []
    mismatch_elems = 0
    sample = []
    # Bound host staging even when the whole sweep differs. Indices are relative to ks.
    for start in range(0, len(lengths), 128):
        block = slice(start, start + 128)
        pairs = zip(actual[block].tolist(), expected[block].tolist(), strict=True)
        for row, (got, ref) in enumerate(pairs, start):
            length = lengths[row]
            if not 0 <= length <= prefill_width:
                raise AssertionError(f'{label}: invalid live length at row={row}: {length}')
            _validate_indices(ref, length, f'{label} reference', row)
            if got == ref:
                continue
            _validate_indices(got, length, label, row)
            bad_rows.append(row)
            cols = [c for c, (a, b) in enumerate(zip(got, ref)) if a != b]
            mismatch_elems += len(cols)
            if len(sample) < 4:
                sample.append((row, [(c, got[c], ref[c]) for c in cols[:8]]))

    result = {'mismatch_elems': mismatch_elems, 'mismatch_rows': len(bad_rows), 'max_score_diff': 0.0}
    if not bad_rows:
        return result
    if not allow_exact_ties:
        raise AssertionError(f'{label}: parity mismatch rows={len(bad_rows)} elems={mismatch_elems}, '
                             f'sample (row, col/actual/expected)={sample}')

    for offset in range(0, len(bad_rows), 4):
        rows = bad_rows[offset:offset + 4]
        logits = fp8_fp4_mqa_logits(
            (q_bf16[rows].contiguous(), None), (k_data, k_scale), weights[rows].contiguous(),
            ks[rows], ke[rows], False, prefill_width,
        )
        got, ref = actual[rows], expected[rows]
        got_scores = logits.gather(1, got.clamp_min(0).long()).tolist()
        ref_scores = logits.gather(1, ref.clamp_min(0).long()).tolist()
        del logits
        for row, a, b in zip(rows, got_scores, ref_scores, strict=True):
            for col in range(min(lengths[row], 512)):
                if (not math.isfinite(a[col]) or not math.isfinite(b[col])
                        or struct.pack('f', a[col]) != struct.pack('f', b[col])):
                    raise AssertionError(f'{label}: non-tie row={row} col={col} '
                                         f'scores={a[col]}, {b[col]} sample={sample}')
    result['note'] = 'exact score ties only'
    return result


def run_sweep(args, *, fp4_workspace, fp8_fp4_mqa_logits, wide_mod, select_topk, finish_topk):
    import torch

    device = 'cuda'
    widths = _parse_int_csv(args.widths)
    mbs = _parse_int_csv(args.mbs)
    if mbs[0] != 32:
        raise ValueError(f'--mbs must start with 32 as baseline, got {mbs}')

    rows_out = []
    by_width_mb = {}

    for width in widths:
        prefill_width, q_bf16, k_data, k_scale, weights, ks, ke = _make_fp4_inputs(
            args.mq, width, device, seed=175000 + width
        )
        out_ref = torch.empty((args.mq, 512), dtype=torch.int32, device=device)
        out_cur = torch.empty((args.mq, 512), dtype=torch.int32, device=device)
        baseline_peak_mb = None
        baseline_8layer_ms = None

        for mb in mbs:
            max_logits_bytes = mb * 1024 * 1024
            chunk_rows = fp4_workspace.prefill_chunk_rows(
                args.max_model_len, prefill_width, max_logits_bytes, widen_short_prefill=False
            )
            dst = out_ref if mb == 32 else out_cur

            # 1. Warmup + settle caching allocator blocks cleanly before memory probe.
            for _ in range(args.warmup):
                _run_chunked_fp4_pass(
                    q_bf16, k_data, k_scale, weights, ks, ke, out_cur,
                    prefill_width=prefill_width, chunk_rows=chunk_rows,
                    fp8_fp4_mqa_logits=fp8_fp4_mqa_logits,
                    wide_mod=wide_mod,
                    select_topk=select_topk, finish_topk=finish_topk,
                    collect_timing=False,
                )
            torch.cuda.synchronize()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

            # 2. Exact parity + transient peak + persistent leak check (no events inside pass).
            base_alloc = torch.cuda.memory_allocated(device)
            base_requested = torch.cuda.memory_stats(device)['requested_bytes.all.current']
            torch.cuda.reset_peak_memory_stats(device)

            with _observe_wide(wide_mod) as routes:
                chunks_per_layer, _, _, _ = _run_chunked_fp4_pass(
                    q_bf16, k_data, k_scale, weights, ks, ke, dst,
                    prefill_width=prefill_width, chunk_rows=chunk_rows,
                    fp8_fp4_mqa_logits=fp8_fp4_mqa_logits, wide_mod=wide_mod,
                    select_topk=select_topk, finish_topk=finish_topk, routes=routes,
                )
            torch.cuda.synchronize()
            after_alloc = torch.cuda.memory_allocated(device)
            after_requested = torch.cuda.memory_stats(device)['requested_bytes.all.current']
            peak_alloc = torch.cuda.max_memory_allocated(device)

            transient_peak_delta_bytes = peak_alloc - base_alloc
            transient_peak_delta_mb = transient_peak_delta_bytes / (1024.0 * 1024.0)
            persistent_alloc_delta = after_alloc - base_alloc
            persistent_requested_delta = after_requested - base_requested
            assert persistent_alloc_delta == 0, (
                f'Persistent allocated leak {persistent_alloc_delta} B for width={width} MB={mb}'
            )
            assert persistent_requested_delta == 0, (
                f'Persistent requested leak {persistent_requested_delta} B for width={width} MB={mb}'
            )

            parity = _check_parity(
                dst, out_ref,
                q_bf16=q_bf16, k_data=k_data, k_scale=k_scale, weights=weights, ks=ks, ke=ke,
                prefill_width=prefill_width, fp8_fp4_mqa_logits=fp8_fp4_mqa_logits,
                label=f'width={width} mb={mb}', allow_exact_ties=args.allow_exact_score_ties,
            )
            if mb == 32:
                baseline_peak_mb = transient_peak_delta_mb

            # 3. Timed benchmark iterations (fp4_mqa + topk + full e2e loop).
            mqa_samples = []
            topk_samples = []
            e2e_samples = []
            for _ in range(args.iters):
                _, mqa_ms, topk_ms, e2e_ms = _run_chunked_fp4_pass(
                    q_bf16, k_data, k_scale, weights, ks, ke, out_cur,
                    prefill_width=prefill_width, chunk_rows=chunk_rows,
                    fp8_fp4_mqa_logits=fp8_fp4_mqa_logits,
                    wide_mod=wide_mod,
                    select_topk=select_topk, finish_topk=finish_topk,
                    collect_timing=True,
                )
                mqa_samples.append(mqa_ms)
                topk_samples.append(topk_ms)
                e2e_samples.append(e2e_ms)

            mean_mqa_ms = sum(mqa_samples) / len(mqa_samples)
            mean_topk_ms = sum(topk_samples) / len(topk_samples)
            mean_e2e_ms = sum(e2e_samples) / len(e2e_samples)
            est_8layer_ms = mean_e2e_ms * 8.0
            if mb == 32:
                baseline_8layer_ms = est_8layer_ms

            record = {
                'width': width,
                'prefill_width': prefill_width,
                'mq': args.mq,
                'max_logits_mb': mb,
                'chunk_rows': chunk_rows,
                'chunks_per_layer': chunks_per_layer,
                'logits_chunk_mb': round(min(args.mq, chunk_rows) * prefill_width * 4 / (1024.0 * 1024.0), 2),
                **_route_summary(routes, args.mq, chunk_rows, prefill_width),
                'fp4_mqa_1layer_ms': round(mean_mqa_ms, 4),
                'topk_1layer_ms': round(mean_topk_ms, 4),
                'e2e_1layer_ms': round(mean_e2e_ms, 4),
                'est_8layer_ms': round(est_8layer_ms, 3),
                'est_delta_vs_32_8layer_ms': round(est_8layer_ms - baseline_8layer_ms, 3),
                'transient_peak_delta_bytes': int(transient_peak_delta_bytes),
                'transient_peak_delta_mb': round(transient_peak_delta_mb, 2),
                'peak_delta_vs_32_mb': round(transient_peak_delta_mb - baseline_peak_mb, 2),
                'persistent_alloc_delta_bytes': int(persistent_alloc_delta),
                'persistent_requested_delta_bytes': int(persistent_requested_delta),
                'parity': parity,
            }
            rows_out.append(record)
            by_width_mb[(width, mb)] = record

        del q_bf16, k_data, k_scale, weights, ks, ke, out_ref, out_cur
        gc.collect()
        torch.cuda.empty_cache()

    # DSv4.1 heterogeneous 8-layer estimate (5x ratio-1 full width + 3x ratio-2 compressed width).
    mix_summary = []
    for full_w, half_w in ((131072, 65536), (262144, 131072), (524288, 262144)):
        if (full_w, 32) not in by_width_mb or (half_w, 32) not in by_width_mb:
            continue
        base_mix = 5.0 * by_width_mb[(full_w, 32)]['e2e_1layer_ms'] + 3.0 * by_width_mb[(half_w, 32)]['e2e_1layer_ms']
        for mb in mbs:
            cur_mix = 5.0 * by_width_mb[(full_w, mb)]['e2e_1layer_ms'] + 3.0 * by_width_mb[(half_w, mb)]['e2e_1layer_ms']
            mix_summary.append({
                'ratio1_width': full_w,
                'ratio2_width': half_w,
                'max_logits_mb': mb,
                'mix_8layer_ms': round(cur_mix, 3),
                'mix_delta_vs_32_ms': round(cur_mix - base_mix, 3),
            })

    return rows_out, mix_summary


def run_diag_rows(args, *, fp8_fp4_mqa_logits, wide_mod, topk_lightop_mod, finish_topk):
    import torch

    device = 'cuda'
    diag_rows = _parse_int_csv(args.diag_rows)
    widths = _parse_int_csv(args.widths)
    results = []
    max_bytes = 256 * 1024 * 1024
    sms = max(1, torch.cuda.get_device_properties(device).multi_processor_count)

    for width in widths:
        for rows in diag_rows:
            prefill_width = (width + 3) // 4 * 4
            if rows * prefill_width * 4 > max_bytes:
                continue
            _, q_bf16, k_data, k_scale, weights, ks, ke = _make_fp4_inputs(
                rows, width, device, seed=175500 + rows + width
            )
            starts = torch.zeros((rows,), dtype=torch.int32, device=device)
            lengths = (ke - ks).contiguous()
            out = torch.empty((rows, 512), dtype=torch.int32, device=device)

            def _run_splitk_only(logits_tensor):
                split_cand = topk_lightop_mod.select_split_topk_candidates(
                    logits_tensor, starts, lengths, valid_lengths=lengths
                )
                if split_cand is None:
                    return False
                idx = torch.empty((rows, 512), dtype=torch.int64, device=device)
                wide_mod._merge_split_topk[(rows,)](
                    logits_tensor, split_cand, lengths, idx, logits_tensor.stride(0), split_cand.shape[1], num_warps=8
                )
                del split_cand
                vals = logits_tensor.gather(1, idx.clamp_min(0)).masked_fill_(idx < 0, -float('inf'))
                scores, perm = vals.sort(dim=1, descending=True, stable=True)
                res = finish_topk(scores, idx.gather(1, perm), starts, lengths, 512, prefill_width)
                return res is not None

            def dispatch(logits, routes=None):
                _dispatch_topk(logits, starts, lengths, out, wide_mod=wide_mod, routes=routes,
                               select_topk=topk_lightop_mod.select_topk, finish_topk=finish_topk)

            with _observe_wide(wide_mod) as routes:
                logits = fp8_fp4_mqa_logits((q_bf16, None), (k_data, k_scale), weights, ks, ke, False, prefill_width)
                dispatch(logits, routes)
                del logits
            summary = _route_summary(routes, rows, rows, prefill_width)
            compare_split = rows >= 2 and 32768 < prefill_width <= 98304
            for _ in range(args.warmup):
                logits = fp8_fp4_mqa_logits((q_bf16, None), (k_data, k_scale), weights, ks, ke, False, prefill_width)
                dispatch(logits)
                if compare_split:
                    compare_split = _run_splitk_only(logits)
                del logits

            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev2 = torch.cuda.Event(enable_timing=True)
            mqa_list, topk_list, splitk_list = [], [], []
            for _ in range(args.iters):
                ev0.record()
                logits = fp8_fp4_mqa_logits((q_bf16, None), (k_data, k_scale), weights, ks, ke, False, prefill_width)
                ev1.record()
                dispatch(logits)
                ev2.record()
                torch.cuda.synchronize()
                mqa_list.append(ev0.elapsed_time(ev1))
                topk_list.append(ev1.elapsed_time(ev2))
                if compare_split:
                    ev1.record()
                    compare_split = _run_splitk_only(logits)
                    ev2.record()
                    torch.cuda.synchronize()
                    if compare_split:
                        splitk_list.append(ev1.elapsed_time(ev2))
                del logits

            splits, chunk_w = topk_lightop_mod._split_topk_plan(rows, prefill_width)
            subrows = rows * splits
            grid_tiles = max(1, min((chunk_w + 4095) // 4096, (sms * 4 + subrows - 1) // subrows))
            entry = {
                'rows': rows,
                'width': width,
                'prefill_width': prefill_width,
                **summary,
                'route': routes[0]['route'],
                'split_plan': {'splits': splits, 'chunk_w': chunk_w, 'subrows': subrows, 'grid_tiles': grid_tiles},
                'logits_mb': round(rows * prefill_width * 4 / (1024.0 * 1024.0), 2),
                'fp4_mqa_ms': round(sum(mqa_list) / len(mqa_list), 4),
                'topk_ms': round(sum(topk_list) / len(topk_list), 4),
            }
            if compare_split and splitk_list:
                entry['alt_split_k_ms'] = round(sum(splitk_list) / len(splitk_list), 4)
            results.append(entry)
            del q_bf16, k_data, k_scale, weights, ks, ke, starts, lengths, out
            torch.cuda.empty_cache()
    return results


def _check_profile(events, summary):
    names = [event.key for event in events]
    bad = [n for n in names if any(t in n.lower() for t in ('mbtopk', 'gathertopk', 'radixfindkth'))]
    if bad:
        raise AssertionError(f'unexpected fallback TopK kernels: {bad}')
    mqa = [n for n in names if 'bf16_fp4' in n or 'mqa_logits' in n]
    if not mqa:
        raise AssertionError(f'missing bf16_fp4 MQA kernel: {names[:15]}')
    for chunk in summary['chunk_routes']:
        if chunk['route'] != chunk['planned_route'] or chunk['route'] not in ('1_stage', 'split_k'):
            raise AssertionError(f'unexpected profiler gate route: {chunk}')
    counts = summary['route_counts']
    expected = {'_unsorted_indices': counts['1_stage'], '_split_live_scores': counts['split_k'],
                '_merge_split_topk': counts['split_k']}
    hits = {key: sum(e.count for e in events if key in e.key) for key in expected}
    if hits != expected:
        raise AssertionError(f'profiler kernel counts {hits} disagree with chunk trace {expected}')
    return {
        'mqa_kernels': mqa[:4], 'saw_fp4_mqa': True, 'mbtopk_hits': 0,
        'saw_unsorted_indices': bool(hits['_unsorted_indices']),
        'saw_split_live_scores': bool(hits['_split_live_scores']),
        'saw_merge_split_topk': bool(hits['_merge_split_topk']),
        'kernel_counts': hits, **summary,
    }


def run_profiler_gate(*, fp4_workspace, fp8_fp4_mqa_logits, wide_mod, select_topk, finish_topk):
    import torch
    from torch.profiler import ProfilerActivity, profile

    device = 'cuda'
    gate_summary = []
    for width, mb, mq in ((65536, 256, 512), (65536, 128, 512), (98304, 128, 4096),
                          (222690, 128, 512), (524288, 128, 512)):
        prefill_width, q_bf16, k_data, k_scale, weights, ks, ke = _make_fp4_inputs(
            mq, width, device, seed=175900 + width + mb
        )
        chunk_rows = fp4_workspace.prefill_chunk_rows(524288, prefill_width, mb * 1024 * 1024)
        out = torch.empty((mq, 512), dtype=torch.int32, device=device)

        _run_chunked_fp4_pass(
            q_bf16, k_data, k_scale, weights, ks, ke, out,
            prefill_width=prefill_width, chunk_rows=chunk_rows,
            fp8_fp4_mqa_logits=fp8_fp4_mqa_logits,
            wide_mod=wide_mod,
            select_topk=select_topk, finish_topk=finish_topk,
            collect_timing=False,
        )
        torch.cuda.synchronize()
        with _observe_wide(wide_mod) as routes, profile(activities=[ProfilerActivity.CUDA]) as prof:
            _run_chunked_fp4_pass(
                q_bf16, k_data, k_scale, weights, ks, ke, out,
                prefill_width=prefill_width, chunk_rows=chunk_rows,
                fp8_fp4_mqa_logits=fp8_fp4_mqa_logits,
                wide_mod=wide_mod,
                select_topk=select_topk, finish_topk=finish_topk,
                routes=routes,
            )
            torch.cuda.synchronize()

        summary = _route_summary(routes, mq, chunk_rows, prefill_width)
        gate_summary.append({
            'width': width, 'max_logits_mb': mb, 'chunk_rows': chunk_rows,
            **_check_profile(prof.key_averages(), summary),
        })
        del q_bf16, k_data, k_scale, weights, ks, ke, out
        torch.cuda.empty_cache()
    return gate_summary


def run_fp4_lightop_execute_check(*, fp8_fp4_mqa_logits, allow_exact_ties: bool):
    import torch
    from torch.profiler import ProfilerActivity, profile
    from hcu_adapter.kernels import indexer_prefill_wide_topk_triton as wide_mod
    from hcu_vllm_das import fp4_indexer_lightop as lightop
    from hcu_vllm_das.dsa_prefill_pages import prefill_pages_scope
    from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadata

    device = 'cuda'
    mq, width = 512, 222690
    prefill_width, q_bf16, k_data, k_scale, weights, ks, ke = _make_fp4_inputs(
        mq, width, device, seed=175777
    )
    k_cache_view = torch.zeros((2, 64, 68), dtype=torch.uint8, device=device)
    hidden = torch.empty((mq, 1), dtype=torch.bfloat16, device=device)
    q_packed = torch.zeros((mq, 32, 64), dtype=torch.uint8, device=device)
    q_scale = torch.zeros((mq, 32), dtype=torch.int32, device=device)
    query = lightop.Fp4Query(q_packed, q_scale, q_bf16)

    chunk = SimpleNamespace(
        token_start=0,
        token_end=mq,
        total_seq_lens=width,
        max_seqlen_k=width,
        skip_kv_gather=False,
        block_table=torch.zeros((1, (width + 63) // 64), dtype=torch.int32, device=device),
        token_to_seq=torch.zeros((width,), dtype=torch.int32, device=device),
        cu_seq_lens=torch.zeros((2,), dtype=torch.int32, device=device),
        cu_seqlen_ks=ks,
        cu_seqlen_ke=ke,
    )

    class _Meta(DeepseekV32IndexerMetadata):
        def __init__(self):
            self.num_decode_tokens = 0
            self.num_prefill_tokens = mq
            self.decode = None
            self.prefill = SimpleNamespace(chunks=[chunk])

    meta = _Meta()
    fake_providers = lightop.Providers(
        gather=lambda flat, slots, pr: (k_data, k_scale),
        prefill=fp8_fp4_mqa_logits,
        decode=lambda *a, **kw: None,
        native=None,
    )
    forward_ctx = SimpleNamespace(attn_metadata={'layer.0': meta})

    outputs = {}
    checked = []
    with patch.object(lightop, 'get_forward_context', return_value=forward_ctx), \
         patch.object(lightop, 'providers', return_value=fake_providers), \
         prefill_pages_scope(None):
        for mb in (32, 128, 256):
            topk_buf = torch.full((mq, 512), -99, dtype=torch.int32, device=device)
            layer = SimpleNamespace(
                k_cache=SimpleNamespace(kv_cache=k_cache_view, prefix='layer.0'),
                topk_indices_buffer=topk_buf,
                topk_tokens=512,
                max_model_len=524288,
                candidate_blocks=None,
                candidate_write=False,
                candidate_block_size=8,
                fp4_max_logits_bytes=mb * 1024 * 1024,
                fp4_widen_short_prefill=False,
            )
            lightop.execute(layer, hidden, query, weights)
            torch.cuda.synchronize()
            with _observe_wide(wide_mod) as routes, profile(activities=[ProfilerActivity.CUDA]) as prof:
                lightop.execute(layer, hidden, query, weights)
                torch.cuda.synchronize()
            chunk_rows = lightop.prefill_chunk_rows(layer.max_model_len, prefill_width, layer.fp4_max_logits_bytes)
            summary = _route_summary(routes, mq, chunk_rows, prefill_width)
            profile_info = _check_profile(prof.key_averages(), summary)
            outputs[mb] = topk_buf.clone()
            parity = _check_parity(
                outputs[mb], outputs[32],
                q_bf16=q_bf16, k_data=k_data, k_scale=k_scale, weights=weights, ks=ks, ke=ke,
                prefill_width=prefill_width, fp8_fp4_mqa_logits=fp8_fp4_mqa_logits,
                label=f'execute width={width} mb={mb}', allow_exact_ties=allow_exact_ties,
            )
            checked.append({'mq': mq, 'width': width, 'max_logits_mb': mb, 'parity': parity, **profile_info})

    del q_bf16, k_data, k_scale, weights, ks, ke, k_cache_view, hidden, q_packed, q_scale, outputs
    torch.cuda.empty_cache()
    return checked


def main():
    args = parse_args()
    overlay = _bind_modules(args)
    print('[verified modules]', json.dumps(overlay, sort_keys=True))

    import torch
    import triton
    from lightop.gemmopt import fp8_fp4_mqa_logits
    from hcu_vllm_das import fp4_workspace
    from hcu_vllm_das import fp4_indexer_lightop as fp4_lightop_mod
    from hcu_adapter.features.dsv41 import v41_fp8_indexer as fp8_mod
    from hcu_adapter.kernels import indexer_topk_lightop as topk_lightop_mod
    from hcu_adapter.kernels import indexer_prefill_wide_topk_triton as wide_mod
    from hcu_adapter.kernels.indexer_topk_post_triton import finish_topk

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA/HIP GPU is required inside the 160 container')
    if args.memory_fraction is not None:
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, 0)
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    free_gib = free_bytes / (1024.0 ** 3)
    total_gib = total_bytes / (1024.0 ** 3)
    if free_gib < args.min_free_gib:
        raise RuntimeError(f'Insufficient free VRAM: {free_gib:.2f} GiB < {args.min_free_gib:.2f} GiB')

    props = torch.cuda.get_device_properties(0)
    arch = getattr(props, 'gcnArchName', 'unknown')

    t0 = time.perf_counter()
    report = {
        'env': {
            'torch': torch.__version__,
            'triton': triton.__version__,
            'hip': torch.version.hip,
            'device': props.name,
            'gcnArchName': arch,
            'multi_processor_count': props.multi_processor_count,
            'free_gib': round(free_gib, 3),
            'total_gib': round(total_gib, 3),
            'memory_fraction': args.memory_fraction,
            'overlay_paths': [str(_lane_root(args))],
            'verified_modules': overlay,
            'fp4_workspace_mod': fp4_workspace.__file__,
            'fp4_lightop_mod': fp4_lightop_mod.__file__,
            'fp8_mod': fp8_mod.__file__,
            'topk_lightop_mod': topk_lightop_mod.__file__,
            'wide_mod': wide_mod.__file__,
        }
    }
    print(
        f"[env] device={props.name} arch={arch} free={free_gib:.2f}/{total_gib:.2f}GiB "
        f"wide_mod={wide_mod.__file__}"
    )

    sweep_rows, mix_summary = run_sweep(
        args,
        fp4_workspace=fp4_workspace,
        fp8_fp4_mqa_logits=fp8_fp4_mqa_logits,
        wide_mod=wide_mod,
        select_topk=topk_lightop_mod.select_topk,
        finish_topk=finish_topk,
    )
    report['sweep'] = sweep_rows
    report['mix_8layer'] = mix_summary

    for r in sweep_rows:
        print(
            f"[SWEEP] w={r['width']:6d} MB={r['max_logits_mb']:3d} rows={r['chunk_rows']:4d} chunks={r['chunks_per_layer']:3d} "
            f"[{r['route_counts']}] | mqa={r['fp4_mqa_1layer_ms']:6.3f}ms topk={r['topk_1layer_ms']:6.3f}ms "
            f"e2e={r['e2e_1layer_ms']:6.3f}ms (8L={r['est_8layer_ms']:6.2f}ms delta={r['est_delta_vs_32_8layer_ms']:+6.2f}ms) | "
            f"peak={r['transient_peak_delta_mb']:6.2f}MB (+{r['peak_delta_vs_32_mb']:5.2f}MB) "
            f"persist=({r['persistent_alloc_delta_bytes']}B,{r['persistent_requested_delta_bytes']}B) "
            f"mismatch={r['parity']['mismatch_elems']}"
        )
    for m in mix_summary:
        print(
            f"[MIX8L] ratio1={m['ratio1_width']} ratio2={m['ratio2_width']} MB={m['max_logits_mb']:3d} | "
            f"8L_mix={m['mix_8layer_ms']:6.2f}ms delta={m['mix_delta_vs_32_ms']:+6.2f}ms"
        )

    diag = run_diag_rows(
        args,
        fp8_fp4_mqa_logits=fp8_fp4_mqa_logits,
        wide_mod=wide_mod,
        topk_lightop_mod=topk_lightop_mod,
        finish_topk=finish_topk,
    )
    report['diag_rows'] = diag
    for d in diag:
        extra = f" alt_split_k={d['alt_split_k_ms']:.3f}ms" if 'alt_split_k_ms' in d else ''
        print(
            f"[DIAG] rows={d['rows']:3d} w={d['width']:6d} [{d['route']:7s}] plan={d['split_plan']} "
            f"logits={d['logits_mb']:6.2f}MB | mqa={d['fp4_mqa_ms']:6.3f}ms topk={d['topk_ms']:6.3f}ms{extra}"
        )

    gate = run_profiler_gate(
        fp4_workspace=fp4_workspace,
        fp8_fp4_mqa_logits=fp8_fp4_mqa_logits,
        wide_mod=wide_mod,
        select_topk=topk_lightop_mod.select_topk,
        finish_topk=finish_topk,
    )
    report['profiler_gate'] = gate
    print(f"[PASS] profiler_gate: {len(gate)} shapes saw bf16_fp4 mqa and 0 mbtopk")

    if args.skip_vllm:
        report['fp4_lightop_execute'] = 'explicitly skipped with --skip-vllm'
    else:
        checked = run_fp4_lightop_execute_check(
            fp8_fp4_mqa_logits=fp8_fp4_mqa_logits,
            allow_exact_ties=args.allow_exact_score_ties,
        )
        report['fp4_lightop_execute'] = checked
        print(f"[PASS] fp4_lightop_execute: {checked}")

    report['elapsed_sec'] = round(time.perf_counter() - t0, 2)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        print(f"[INFO] wrote report to {args.json_out}")


if __name__ == '__main__':
    main()
