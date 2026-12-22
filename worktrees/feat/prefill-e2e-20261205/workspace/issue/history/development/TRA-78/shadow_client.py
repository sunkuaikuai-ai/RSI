"""Mark evaluation phases around the unmodified fixed client batches."""

from pathlib import Path
import runpy
import sys


phase_file = Path(sys.argv.pop(1))
entrypoint = sys.argv[1]
sys.argv = sys.argv[1:]
app = runpy.run_path(entrypoint, run_name='tra78_shadow_client')
namespace = app['benchmark'].__globals__
stock_batch = namespace['run_batch']


def phase(value):
    temporary = phase_file.with_suffix('.next')
    temporary.write_text(value + '\n')
    temporary.replace(phase_file)


async def run_batch(session, args, completions, body_head, suffixes, log_path, **kwargs):
    phase({'smoke_cold.log': '4k', 'smoke.log': '64k'}[log_path.name])
    try:
        return await stock_batch(session, args, completions, body_head, suffixes, log_path, **kwargs)
    finally:
        phase('idle')


namespace['run_batch'] = run_batch
phase('idle')
app['main']()
