"""Find normal source-layer latent all-gathers in the archived torch Prof."""
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
TRACE = HERE.parents[3] / 'ifb/p/test_prof_p/20261205_005143_K2h2KS/torch_profiler'
NAMES = re.compile(
    rb'"name": "(?:record_param_comms"|execute_context_|'
    rb'.*attention\.py\(\d+\): _prepare_and_attn"|.*: HcuPcpDSparkCompressor_\d+"|'
    rb'.*v41_pcp_layer_split\.py\(\d+\): _broadcast_compressed_cache"|'
    rb'.*dsa_prefill_pages\.py\(\d+\): finish_transfer")'
)


def records(path):
    with gzip.open(path, 'rb') as stream:
        previous = b''
        for line in stream:
            if not NAMES.search(line):
                previous = line
                continue
            parts = [b'{']
            if previous.lstrip().startswith(b'"cat":'):
                parts.append(previous)
            parts.append(line)
            previous = b''
            for item in stream:
                if item.startswith(b'  }'):
                    parts.append(b'}')
                    break
                parts.append(item)
            yield json.loads(b''.join(parts))


def inside(inner, outer):
    return (inner['tid'] == outer['tid'] and outer['ts'] <= inner['ts']
            and inner['ts'] + inner['dur'] <= outer['ts'] + outer['dur'])


def trace_rank(path):
    events = list(records(path))
    prepare = [e for e in events if e['name'].endswith(': _prepare_and_attn')]
    compressor = [e for e in events if e['name'].startswith('nn.Module: HcuPcpDSparkCompressor_')]
    broadcasts = [e for e in events if e['name'].endswith(': _broadcast_compressed_cache')]
    planned = [e for e in events if e['name'].endswith(': finish_transfer')]
    gathers = [e for e in events if e['name'] == 'record_param_comms'
               and e['args'].get('Collective name') == '_allgather_base'
               and e['args'].get('dtype') == 'BFloat16' and e['args'].get('Group size') == 8]
    steps = sorted((e for e in events if e['name'].startswith('execute_context_')
                    and e.get('cat') == 'user_annotation'), key=lambda e: e['ts'])
    result = []
    for step in steps:
        operations = []
        for prep in prepare:
            if not inside(prep, step):
                continue
            source = [c for c in compressor if inside(c, prep)]
            if not source:
                continue
            assert len(source) == 1
            finished = source[0]['ts'] + source[0]['dur']
            after_compress = [g for g in gathers if inside(g, prep) and g['ts'] >= finished]
            assert len(after_compress) == 1, (path.name, prep, after_compress)
            g = after_compress[0]
            args = g['args']
            inputs = args['In msg nelems']
            assert inputs % 512 == 0 and args['Out msg nelems'] == 8 * inputs
            main_broadcasts = [b for b in broadcasts if inside(b, prep)]
            assert len(main_broadcasts) == 1
            planned_main = any(inside(p, main_broadcasts[0]) for p in planned)
            operations.append({'compressor': source[0]['name'], 'collective_seq': args['Seq'],
                               'bf16_rows_per_rank': inputs // 512,
                               'planned_main_transfer': planned_main,
                               'logical_bytes_all_gather': 56 * inputs * 2,
                               'logical_bytes_owner_gather': 7 * inputs * 2})
        result.append({'step': step['name'], 'operations': operations})
    assert len(result) == 5 and all(len(step['operations']) == 4 for step in result), result
    return {'trace': path.name, 'steps': result}


if __name__ == '__main__':
    files = sorted(TRACE.glob('*.pt.trace.json.gz'))
    assert len(files) == 8
    with ProcessPoolExecutor(max_workers=4) as pool:
        reports = list(pool.map(trace_rank, files))
    for report in reports[1:]:
        assert report['steps'] == reports[0]['steps']
    print(json.dumps({'matched_ranks': len(reports), 'per_rank': reports}, indent=2))
