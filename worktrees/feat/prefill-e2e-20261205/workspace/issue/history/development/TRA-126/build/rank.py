"""Rank GPU dispatches in extracted windows. No latency cutoff."""
import csv
import gzip
from collections import defaultdict
from pathlib import Path

here = Path(__file__).resolve().parent


def family(row):
    k, op, s = row['kernel'], row['ops'], row['stack']
    if any(x in k for x in ('Cijk_', 'w4a8_wasp_kernel', '_grouped_int8', 'mls_resident', 'persistent128_q16', 'mega_mhc_main', 'mhc_pre_gemm')):
        return 'Main GEMM / attention'
    if 'nccl' in k or 'deep_ep::intranode' in k:
        return 'Collective + notification'
    if 'Memcpy' in k:
        return k.split(' (')[0]
    if 'FillFunctor' in k or 'fill_unwritten_logits' in k:
        return 'Fill / sentinel'
    if 'aten::contiguous' in op:
        return 'contiguous materialization'
    if 'aten::clone' in op:
        return 'clone kernel'
    if 'aten::_to_copy' in op:
        return 'dtype/device conversion'
    if 'aten::cat' in op or 'aten::stack' in op:
        return 'cat / stack'
    if 'aten::copy_' in op:
        return 'other copy_ kernel'
    if 'index_copy_' in op or 'index_select' in op or 'aten::gather' in op or 'aten::index' in op:
        return 'indexed movement'
    if 'swiglu_clamp_quant' in k or 'act_and_mul_kernel' in k:
        return 'activation / gated quant'
    if any(x in k for x in ('per_token_quant', 'per_token_dynamic_quant')):
        return 'INT8 input quant'
    if 'mhc' in k or 'hc_head_reduce' in k:
        return 'mHC reduce / mix / post'
    if 'engram' in k:
        return 'Engram hash / lookup / gate'
    if ('adaptive_topk' in k or k.startswith(('_live', '_prefill_block', '_store_prefill', '_topk'))):
        return 'Indexer TopK / candidates'
    if any(x in k.lower() for x in ('rope', 'rms_norm', 'compress_norm')) or (k == 'Kernel' and ('q_kv_rmsnorm' in s or 'fused_indexer_q' in s)):
        return 'RoPE / RMSNorm + insert'
    if any(x in k for x in ('scatter_fixed', 'fixed_ht_gather', 'aligned_starts', 'count_expert', 'get_dispatch_layout')):
        return 'HT expert layout / permute'
    if any(x in k for x in ('_build_full_ids', 'dsv4_clear_bitmap', 'dsv4_mark_bitmap','dequantize','_mask_prefill_selectors','_gather_paged_fp4')) or ('combine_topk_swa_indices' in s and k=='Kernel'):
        return 'KV / selector / page gather'
    if 'eplb_map' in k or 'topkGating' in k:
        return 'MoE router / EPLB'
    if 'elementwise' in k:
        return 'other elementwise'
    return 'other reductions / metadata'


def scope(row):
    s, k = row['stack'], row['kernel']
    if 'rotate_bf16' in s:
        return 'TRA-126 rotate_bf16'
    if ('deep_ep/buffer' in s or 'ct_w4a8_runtime' in s or 'ct_w4a8_fixed' in s
            or '/prepare_finalize/deepep_ht' in s or ': _fused_experts' in s
            or ': moe_kernel_quantize_input' in s):
        return 'Routed modular HT path (replaced)'
    if 'engram' in s.lower():
        return 'Engram'
    if 'fp4_indexer_lightop.py' in s and ': execute' in s:
        return 'FP4 reader including TopK'
    if '/dsv41/prefill_workspace.py' in s:
        return 'LayerSplit sparse reader'
    if 'dsa_cache_layer_split.py' in s:
        return 'LayerSplit page exchange'
    if 'compressor_gemm.py' in s:
        return 'Compressor projection'
    if 'mhc' in s:
        return 'mHC'
    if 'moe' in s or 'experts' in s:
        return 'Other MoE incl shared / router'
    return 'Other'


def add(table, key, row):
    pair = table.setdefault(key, [0, 0.])
    pair[0] += 1
    pair[1] += float(row['us']) / 1000


groups, details = {}, {}
for path in sorted(here.glob('2026*.tsv.gz')):
    with gzip.open(path, 'rt') as stream:
        for r in csv.DictReader(stream, delimiter='\t'):
            f, s = family(r), scope(r)
            step = int(r['step'])
            for axis, label in (('family', f), ('scope', s), ('total', 'ALL')):
                add(groups, (path.name.split('.')[0], step, axis, label), r)
            add(details, (path.name.split('.')[0], step, f, s, r['stack'].split('|')[-1], r['ops'], r['kernel']), r)

for file, table, header in [('rank.tsv', groups, ['run','full_step','axis','group']),
                              ('dispatch_groups.tsv', details, ['run','full_step','family','scope','leaf','cpu_ops','device_name'])]:
    with (here / file).open('w') as dst:
        out = csv.writer(dst, delimiter='\t')
        out.writerow(header + ['count','sum_gpu_ms'])
        for key, (n, ms) in sorted(table.items(), key=lambda x: (*x[0][:2], -x[1][1])):
            out.writerow([*key, n, f'{ms:.6f}'])
