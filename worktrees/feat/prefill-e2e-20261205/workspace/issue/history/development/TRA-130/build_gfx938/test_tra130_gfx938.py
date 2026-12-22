"""TRA-130. Run 'python3 test_tra130.py' on the host. --offline checks imports and the trace manifest."""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

OUT = Path(__file__).resolve().parent.parent


def emit(**record):
    print(json.dumps(record, ensure_ascii=False), flush=True)


def check_bits(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    word = torch.int32 if a.dtype == torch.float else torch.int16
    for i in range(0, a.shape[0], 1024):
        left = a[i:i+1024].contiguous().view(word)
        right = b[i:i+1024].contiguous().view(word)
        if not torch.equal(left, right):
            x, y = a[i:i+1024].float(), b[i:i+1024].float()
            finite = x.isfinite() & y.isfinite()
            err = (x[finite] - y[finite]).abs().max().item() if finite.any().item() else None
            raise AssertionError(f'rows [{i},{i + len(left)}): bit_mismatches={(left != right).sum().item()}, '
                                 f'max_finite_abs_error={err}, nan_mask_mismatches={(x.isnan()!=y.isnan()).sum().item()}')


def timed(pair, names, repeats):
    # Alternate the two versions. GPU events include allocation/launch gaps between the endpoints.
    for _ in range(4):
        for op in pair:
            op()
    torch.cuda.synchronize()
    api = [[], []]
    for rep in range(repeats):
        for j in ((0, 1) if rep % 2 == 0 else (1, 0)):
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            start.record()
            pair[j]()
            stop.record()
            stop.synchronize()
            api[j].append(start.elapsed_time(stop))
    # Collect separate profiles for kernel-only device times, outside the event-timed run.
    result = []
    for j, op in enumerate(pair):
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as profile:
            for _ in range(repeats):
                op()
            torch.cuda.synchronize()
        times = {'api': statistics.median(api[j])}
        for label, pattern in names.items():
            samples = [event.device_time_total / 1000 for event in profile.events()
                       if event.device_type != torch.autograd.DeviceType.CPU and pattern in event.name]
            if len(samples) != repeats:
                raise RuntimeError(f'{label}: expected {repeats} device events, found {len(samples)}')
            times[label] = statistics.median(samples)
        result.append(times)
    return result


def mqa_case(t, k, width, copies, tag, repeats, exceptional=False):
    q = torch.randn(t, 32, 128, device='cuda', dtype=torch.bfloat16)
    payload = torch.randint(-128, 128, (k, 64), device='cuda', dtype=torch.int8)
    scale = torch.randint(119, 132, (k, 4), device='cuda', dtype=torch.uint8)
    if exceptional:
        scale[:4] = torch.tensor([0, 1, 253, 255], device='cuda', dtype=torch.uint8)
    kv = payload, scale.view(torch.int32).reshape(k)
    weights = torch.randn(t, 32, device='cuda')
    # Simulated consecutive request windows over the gathered K bank. Exercise unaligned ks.
    span = min(k, width)
    row = torch.arange(t, device='cuda', dtype=torch.int32)
    starts = (row // 32 * span).clamp(max=k-span)
    ends = (starts + span - (t-1-row) % min(span, 128)).clamp(max=k)
    if tag == 'sweep':
        ends[0] = starts[0]
        if t > 1:
            starts[1] += 3
    args = ((q, None), kv, weights, starts, ends, False, width)
    base = lambda: baseline.fp8_fp4_mqa_logits(*args)
    cand = lambda: candidate.mqa(*args, None, None)
    check_bits(base(), cand())
    times = timed([base, cand], {'mqa': 'bf16_fp4_persistent128_q16_kernel'}, repeats)
    emit(case=tag, t=t, k=k, width=width, mtail=bool(t % 32), ntail=bool(k % 128),
         count=copies, max_abs_error=0, bit_mismatches=0, median_ms=times)
    return {label: copies*(times[0][label]-times[1][label]) for label in times[0]}


def sparse_case(n, q, width, topk, page, copies, repeats, *, edge=False, fnuz=False,
                strided=False, all_empty=False, id64=False, scattered=True):
    # Performance cases use one physical row per logical row (page permutation); edge cases
    # also cover physical aliases, exceptional scale bytes and unaligned output.
    pages = (n + page-1)//page
    stride = page*584 + (4 if edge else 320 if page == 32 else 0)
    cache = torch.randint(0, 256, (pages, stride), dtype=torch.uint8, device='cuda')
    if not edge:
        cache[:, page*576:page*584].fill_(127)
    row = torch.arange(n, dtype=torch.int32, device='cuda')
    page_order = torch.randperm(pages, device='cuda', dtype=torch.int32)
    ids = page_order[(row // page).long()]*page + row % page
    if edge:
        ids = ids % min(n,17)
    if id64:
        ids = ids.long()
    data = torch.empty((q, width + (3 if edge else 0)), dtype=torch.int32, device='cuda')[:, :width]
    col = torch.arange(width, dtype=torch.int32, device='cuda')
    query = torch.arange(q, dtype=torch.int32, device='cuda')
    if scattered:
        # Six request-local banks with sparse repeated choices across neighboring queries.
        bank = max(1, n//6)
        data.copy_((query[:, None]%6)*bank + (query[:, None]//6*31 + col*97)%bank)
    else:
        data.copy_((query[:, None]*topk + col) % n)
    data[:, topk:] = n + col[topk:]
    data[:, 0] = n-1
    data[:, 1] = 0
    data[:, 2] = 0
    data[:, 3] = -1
    lens = torch.full((q,), width, device='cuda', dtype=torch.int32)
    lens[::37] = 0
    if q == 1:
        lens.fill_(width)
    if edge:
        lens[-1] = min(width, topk-1)
    if all_empty:
        lens.zero_()
    active = data[(col[None, :] < lens[:, None]) & (data >= 0) & (data < n)].long().unique()
    mask = torch.zeros(n, dtype=torch.bool, device='cuda')
    mask[active] = True
    def output():
        x = torch.full((n, 1, 513 if strided else 512), -3.5, dtype=torch.bfloat16, device='cuda')
        return x[:, :, 1:] if strided else x
    ref, new = output(), output()
    needs_padding = n > q*topk
    def base():
        inds, lengths = data, lens
        if needs_padding:
            rows = (n+topk-1)//topk
            inds = torch.empty((rows, width), device='cuda', dtype=torch.int32)
            lengths = torch.zeros(rows, device='cuda', dtype=torch.int32)
            inds[:q].copy_(data)
            lengths[:q].copy_(lens)
        return workspace.dsv4_dequantize_sparse_topk_out(cache, ids, inds, lengths, ref, topk, page, fnuz)
    op = candidate.unpadded if needs_padding else candidate.sparse
    cand = lambda: op(cache, ids, data, lens, new, topk, page, fnuz)
    assert base().item() == cand().item() == active.numel()
    check_bits(ref, new)
    if edge:
        assert torch.all(new[~mask] == -3.5).item()
        # Compare selected rows to dense native decoding independently of bitmap construction.
        dense = torch.empty_like(new.contiguous())
        workspace.dequantize_k_cache_paged_hcu_counted(cache, ids, dense, page, fnuz,
                                                      torch.tensor([n], device='cuda', dtype=torch.int32))
        check_bits(dense[active], new[active])
    times = timed([base, cand], {'bitmap': 'dsv4_mark_bitmap_gfx936',
                                'dequant': 'dequantize_selected_wave_kernel'}, repeats)
    emit(case='sparse', n=n, q=q, width=width, page=page, topk=topk, union=active.numel(),
         fnuz=fnuz, strided=strided, count=copies, max_abs_error=0, bit_mismatches=0,
         # 576 payload + 7 scale bytes + 1024 output bytes per selected row.
         logical_GBps=[active.numel()*1607 / (m['dequant']*1e6) for m in times], median_ms=times)
    return {label: copies*(times[0][label]-times[1][label]) for label in times[0]}


def check_fragment_layout():
    # Model the base producer LDS writes on CPU and compare all consumer slots with
    # the direct-register (row, packed-word, scale-byte) address calculation.
    def lds(row, col, panel):
        wrap = row % 4
        slot = (row % 32) // 4
        kslot = col // 8
        rot = (kslot % 4)*2 + kslot//4
        bank = wrap*2 ^ (slot % 2) ^ rot ^ (panel*4)
        return ((row//32*4 + wrap)*512 + (slot*8 + bank)*8 + col % 8)

    producers = {}
    for row in range(64):
        for chunk in range(4):
            panel = chunk // 2
            for group in range(4):
                pos = lds(row, (chunk % 2)*32 + group*8, panel)
                key = panel, pos
                assert key not in producers
                producers[key] = (row*16 + chunk*4 + group, chunk)
    seen = set()
    for half in range(2):
        for tid in range(256):
            row = (tid//64)*16 + tid % 16
            for frag in range(4):
                key = frag//2, lds(row, (frag % 2)*32 + (tid%64//16)*8, frag//2)
                old_word, old_scale = producers[key]
                word = (half*64 + row)*16 + frag*4 + tid%64//16
                assert (old_word + half*64*16, old_scale) == (word, frag)
                seen.add(word)
    assert len(seen) == 128*16
    emit(cpu_layout='PASS', packed_word_and_scale_slots=len(seen))


def check_dequant_layout():
    def columns(values):
        layout = []
        for thread in range(512 // values):
            first = thread*values
            for j in range(values):
                col = first + j
                if first < 448:
                    layout.append((col, first//64))
                else:
                    layout.append((448 + (col-448)*2, None))
        return layout
    assert columns(4) == columns(8)
    for active in (0, 1, 2, 3, 4, 31, 512, 4095, 4097):
        for grid in (1, 64):
            slots = [slot for block in range(grid) for half in range(2)
                     for slot in range(block*2+half, active, grid*2)]
            assert sorted(slots) == list(range(active))
    emit(cpu_dequant_layout='PASS', packed_columns=512, active_grid_pairs=18)


def worker(offline, repeats):
    global torch, candidate, baseline, workspace
    import torch
    from lightop import op as baseline
    from lightop.kvcache.topk_workspace import _get_workspace_native
    import tra130_native as candidate
    workspace = _get_workspace_native()
    assert Path(candidate.__file__).resolve().parent == OUT/'build_gfx938'
    for native in [baseline, workspace]:
        assert 'site-packages/lightop' in str(Path(native.__file__).resolve())
    for mod, names in [(baseline,['fp8_fp4_mqa_logits']), (candidate,['mqa','sparse','unpadded']),
                       (workspace,['dsv4_dequantize_sparse_topk_out','dequantize_k_cache_paged_hcu_counted'])]:
        assert all(callable(getattr(mod,name)) for name in names)
    step = json.loads((OUT/'build/step.json').read_text())
    assert sum(r['count'] for r in step['mqa']) == 127
    assert sum(r['count'] for r in step['sparse'] if r['kernel']=='bitmap') == 38
    emit(torch=torch.__version__, mqa_ref=baseline.__file__, sparse_ref=workspace.__file__,
         candidate=candidate.__file__, mode='CPU import/manifest' if offline else 'GPU')
    if offline:
        assert torch.autograd.DeviceType.CPU is not None
        check_fragment_layout()
        check_dequant_layout()
        return
    assert os.environ['HIP_VISIBLE_DEVICES']=='3' and torch.cuda.device_count()==1
    assert torch.cuda.get_device_properties(0).gcnArchName.split(':')[0] in ('gfx936', 'gfx938')
    torch.manual_seed(130)
    with torch.inference_mode():
        for length in [4096, 16384, 32768, 65536]:
            for mt in (0, 1):
                for nt in (0, 1):
                    mqa_case(128+mt, length-nt, length, 0, 'sweep', repeats,
                             exceptional=(length==4096 and nt==1))
        for flags in [dict(), dict(fnuz=True, strided=True, id64=True), dict(all_empty=True)]:
            sparse_case(129, 5, 37, 32, 8, 0, repeats, edge=True, **flags)
        sparse_case(4097, 3, 67, 64, 32, 0, repeats, edge=True, scattered=False)
        weighted = []
        for r in step['mqa']:
            k = r['k_upper']
            # Nonaligned gathers admit a 16-row interval. Use the upper endpoint preserving the tail.
            if r['tail'].endswith('true') and k % 128 == 0:
                k -= 1
            width = min(k + (-k % 4), r['width_upper'] or 65536)
            weighted.append(mqa_case(r['t'], k, width, r['count'], 'trace_geometry', repeats))
        for r in step['sparse']:
            if r['kernel']=='bitmap':
                q = 672 if r['q_grid']==1413 else r['q_grid']
                weighted.append(sparse_case(r['n_upper'], q, 640, 512, 32, r['count'], repeats))
        delta = {key: sum(x.get(key,0) for x in weighted) for key in ('api','mqa','bitmap','dequant')}
        emit(status='PASS', modeled_step_saved_ms=delta,
             target_kernel_sum_ms=sum(delta[k] for k in ('mqa','bitmap','dequant')),
             note='127 + 38 weighted synthetic replay; real ks/ke, physical IDs and TopK values were not recorded')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--repeats', type=int, default=15)
    args = parser.parse_args()
    if args.repeats < 3:
        parser.error('at least 3 timing repetitions required')
    if not args.worker:
        if args.offline:
            cmd = [OUT/'build/offline.sh','env',f'PYTHONPATH={OUT}/build']
        else:
            cmd = [OUT/'build/on_gpu3.sh']
        sys.exit(subprocess.call([*cmd,'python','-u',str(Path(__file__).resolve()),'--worker',*sys.argv[1:]]))
    worker(args.offline, args.repeats)
