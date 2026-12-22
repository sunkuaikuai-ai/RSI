#!/usr/bin/env python3
"""Bind a stock-output TRA-81 RSI plan to a parent-owned phase file."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from textwrap import dedent, indent

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from freeze_candidate import COMPRESSOR, DSPARK, PCP, SWA, replace, sha


def shadow_source(module, stock, formal, phase_file):
    if module == PCP:
        helpers = (HERE / 'compare.py.inc').read_text().replace('__TRA81_PHASE_PATH__', repr(str(phase_file)))
        formal = replace(formal, '\ndef _set_local_pcp_metadata_layout(', '\n' + helpers + '\n\ndef _set_local_pcp_metadata_layout(')
        formal = replace(formal, '    layout = _PCPMetadataLayout(\n',
                         '    receipt = _tra81_shadow_begin(manager, batch)\n'
                         '    if receipt is None:\n'
                         '        return\n'
                         '    layout = _PCPMetadataLayout(\n')
        return replace(formal, '    tables = manager._block_tables\n',
                       '    layout.shadow_receipt = receipt\n'
                       '    layout.shadow_ordinal = 0\n'
                       '    layout.shadow_compare = _tra81_shadow_compare\n'
                       '    tables = manager._block_tables\n')
    if module == SWA:
        return replace(formal, '''            if packet is not None and packet[0].local_positions is cm.positions:
                metadata.cache_positions = _local_pcp_cache_positions(packet[0])
            else:
                metadata.cache_positions = get_pcp_group().all_gather(cm.positions, dim=0)
''', '''            metadata.cache_positions = get_pcp_group().all_gather(cm.positions, dim=0)
            if packet is not None and packet[0].local_positions is cm.positions:
                layout = packet[0]
                layout.shadow_compare(
                    layout, 'swa_positions', {'positions': metadata.cache_positions},
                    lambda: {'positions': _local_pcp_cache_positions(layout)},
                )
''')
    if module == COMPRESSOR:
        return formal
    helper = formal[formal.index('def _local_pcp_ring_keys('):formal.index('class HcuPcpDSparkCompressorMetadataBuilder(')]
    tail_start = stock.index('        sorted_keys, order = gathered.sort(stable=True)')
    tail_end = stock.index('\n\n\nclass HcuPcpDSparkCompressorBackend', tail_start)
    tail = dedent(stock[tail_start:tail_end])
    tail = replace(tail, 'metadata.gather_tokens = gather_tokens[:num_rows].flatten()\n', '')
    tail = replace(tail, 'metadata.ring_write_slots = ring_write_slots\n', '')
    tail = replace(tail, 'metadata.prev_row_indices = torch.where(has_prev, order[found], -1)',
                   'return ring_write_slots, torch.where(has_prev, order[found], -1)')
    helper += ('def _tra81_shadow_ring_result(gathered, metadata, starts, positions, nonempty, capacity):\n'
               + indent(tail.replace('self.capacity', 'capacity'), '    ') + '\n\n\n')
    shadow_tail = '''        metadata.gather_tokens = gather_tokens[:num_rows].flatten()
        metadata.ring_write_slots, metadata.prev_row_indices = _tra81_shadow_ring_result(
            gathered, metadata, starts, positions, nonempty, self.capacity)
        packet = getattr(metadata, '_local_pcp_metadata', None)
        if packet is not None:
            layout = packet[0]
            layout.shadow_ring_capacity = self.capacity

            def build():
                keys = _local_pcp_ring_keys(packet, num_rows, self.capacity)
                writes, previous = _tra81_shadow_ring_result(
                    keys, metadata, starts, positions, nonempty, self.capacity)
                return {'packed_keys': keys, 'ring_write_slots': writes, 'prev_row_indices': previous}

            layout.shadow_compare(layout, 'ring_keys', {
                'packed_keys': gathered, 'ring_write_slots': metadata.ring_write_slots,
                'prev_row_indices': metadata.prev_row_indices,
            }, build)
'''
    stock = stock[:tail_start] + shadow_tail.rstrip() + stock[tail_end:]
    return replace(stock, '\nclass HcuPcpDSparkCompressorMetadataBuilder(',
                   '\n' + helper + 'class HcuPcpDSparkCompressorMetadataBuilder(')


def build(output, phase_file):
    manifest = json.loads((HERE.parent / 'candidate.json').read_text())
    output.mkdir(parents=True, exist_ok=True)
    for module, item in manifest['modules'].items():
        base = Path(item['base']).read_bytes()
        formal = Path(item['candidate']).read_bytes()
        assert sha(base) == item['base_sha256'] and sha(formal) == item['candidate_sha256'], module
        shadow = shadow_source(module, base.decode(), formal.decode(), phase_file)
        compile(shadow, module, 'exec')
        candidate = output / f'{module}.shadow.py'
        candidate.write_text(shadow)
        item['candidate'] = str(candidate)
        item['candidate_sha256'] = sha(shadow.encode())
        item['candidate_blob'] = hashlib.sha1(f'blob {len(shadow.encode())}\0'.encode() + shadow.encode()).hexdigest()
    manifest.pop('patches', None)
    manifest.update(ticket='TRA-81-shadow', phase_file=str(phase_file), shots_per_phase=2,
                    phase2_deadline_s=20, witness=[PCP + ':_tra81_shadow_compare'],
                    dataset={'4k': {'input_tokens': 4096, 'cached_tokens': 0, 'seed': 43},
                             '64k': {'input_tokens': 65536, 'cached_tokens': 58880, 'seed': 42},
                             'concurrency': 16, 'requests': 64, 'output_tokens': 1})
    (output / 'candidate.json').write_text(json.dumps(manifest, indent=2) + '\n')
    plan = {name: {**item['rsi'], 'on': item['on'], 'source': Path(item['candidate']).read_text()}
            for name, item in manifest['modules'].items()}
    (output / 'rsi-plan.json').write_text(json.dumps({'modules': plan}, indent=2) + '\n')
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--phase-file', type=Path, required=True)
    args = parser.parse_args()
    build(args.output.resolve(), args.phase_file.resolve())
