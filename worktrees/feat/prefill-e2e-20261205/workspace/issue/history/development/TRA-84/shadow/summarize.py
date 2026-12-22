"""Check the one-shot receipt for the parent worker-only shadow_trial."""

import json
import math
from pathlib import Path


def summarize(directory, workers):
    path = Path(directory) / 'shadow-rank0.jsonl'
    try:
        if len(workers) != 8 or len({worker['pid'] for worker in workers}) != 8:
            raise ValueError('expected eight distinct worker PIDs')
        if list(path.parent.glob('shadow-rank*.jsonl')) != [path]:
            raise ValueError('expected a rank-0-only comparison receipt')
        row, = (json.loads(line) for line in path.read_text().splitlines())
        if (row['rank'], row['pid'], row['phase'], row['shot'], row['shape']) != (
            0, workers[0]['pid'], '64k', 1, [4096, 5120, 1024]
        ) or '.layers.2.' not in row['prefix']:
            raise ValueError('wrong worker or projection domain')
        if row['status'] != 'compared':
            return {'passed': False, 'receipt': row, 'error': row.get('error', 'no comparison')}
        stock, split = row['stock_ms'], row['split_ms']
        if not all(math.isfinite(value) and value > 0 for value in (stock, split)):
            raise ValueError('invalid device event timing')
        errors = (row['max_abs'], row['mean_abs'], row['rms_error'])
        if (row['elements'] != 4096 * 1024 or not 0 <= row['unequal'] <= row['elements']
                or not all(math.isfinite(value) and value >= 0 for value in errors)):
            raise ValueError('invalid FP32 elementwise comparison')
        projected = 3 * (stock - split)
        return {'passed': projected >= 10, 'receipt': row,
                'measured_local_delta_ms': stock - split,
                'extrapolated_three_projection_ms': projected,
                'fp32_exact_equal': row['unequal'] == 0}
    except (OSError, ValueError, KeyError, TypeError) as error:
        return {'passed': False, 'error': str(error)}
