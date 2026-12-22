"""Validate matched TRA-81 shadow receipts against the parent service identity."""
from collections import Counter
import json
from pathlib import Path
import sys

DATASETS = {'4k': (0, 4096, 4096), '64k': (58880, 6656, 65536)}
COUNTS = {'swa_positions': 2, 'ring_keys': 1}
TENSORS = {'swa_positions': {'positions'},
           'ring_keys': {'packed_keys', 'ring_write_slots', 'prev_row_indices'}}
ORDER = ('swa_positions', 'swa_positions', 'ring_keys')


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def summarize(directory, workers):
    directory = Path(directory)
    require(len(workers) == 8 and len({worker['pid'] for worker in workers}) == 8,
            'Expected eight distinct worker PIDs')
    batches = {}
    for rank, worker in enumerate(workers):
        path = directory / f'shadow-rank{rank}.jsonl'
        for line in path.read_text().splitlines():
            row = json.loads(line)
            require(row['rank'] == rank and row['pid'] == worker['pid'], f'{path}: wrong worker identity')
            phase, shot, ordinal, kind = (row[k] for k in ('phase', 'shot', 'ordinal', 'kind'))
            key = (phase, shot, ordinal, kind)
            require(phase in DATASETS and 1 <= shot <= 2 and 0 <= ordinal < len(ORDER)
                    and kind == ORDER[ordinal], key)
            require(DATASETS[phase] in zip(row['start_positions'], row['scheduled_tokens'],
                                           row['prompt_tokens']), f'{key}: actual device cursor/shape mismatch')
            require(row['status'] == 'compared' and row['equal'] and row['first_difference'] is None,
                    f'{key} rank {rank}: {row.get("error") or row["first_difference"]}')
            require(set(row['stock_sha256']) == TENSORS[kind]
                    and row['stock_sha256'] == row['candidate_sha256'], f'{key}: operand hashes differ')
            if kind == 'swa_positions':
                require(row['padding_zero'] and 0 <= row['padding_rows'] <= 8 * row['padded_rows'],
                        f'{key}: padding contract failed')
            else:
                require(row['unique_ring_writes'] and row['ring_capacity'] > 0
                        and 0 <= row['ring_write_count'] <= row['valid_ring_keys'] <= row['ring_key_count'],
                        f'{key}: ring contract failed')
            batches.setdefault(key, []).append(row)
    by_shot = {}
    for (phase, shot, ordinal, kind), rows in batches.items():
        key = (phase, shot, ordinal, kind)
        require(sorted(row['rank'] for row in rows) == list(range(8)), f'{key}: missing or duplicate rank')
        for name in ('batch', 'padded_rows', 'scheduled_tokens', 'start_positions', 'prompt_tokens'):
            require(all(row[name] == rows[0][name] for row in rows), f'{key}: cross-rank {name} mismatch')
        for tensor in TENSORS[kind] - {'prev_row_indices'}:
            require(len({row['stock_sha256'][tensor] for row in rows}) == 1, f'{key}: cross-rank {tensor} mismatch')
        by_shot.setdefault((phase, shot), []).append((ordinal, kind, rows[0]['batch']))
    full = Counter()
    for (phase, shot), items in by_shot.items():
        require(sorted(x[0] for x in items) == list(range(len(ORDER)))
                and Counter(x[1] for x in items) == COUNTS
                and all(x[2] == items[0][2] for x in items), f'{(phase, shot)}: incomplete step')
        full[phase] += 1
    result = {phase: full[phase] for phase in DATASETS}
    return {'full_rank_shots': result, 'comparisons_per_rank_per_shot': COUNTS,
            'passed': all(result.values())}


if __name__ == '__main__':
    print(json.dumps(summarize(Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())['workers']), indent=2))
