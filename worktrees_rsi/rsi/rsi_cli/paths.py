import os
from pathlib import Path


def project_root():
    configured = os.environ.get('RSI_PROJECT_ROOT')
    if configured:
        return Path(configured).expanduser().resolve()

    checkout = Path(__file__).resolve().parents[2]
    if checkout.name == 'worktrees_rsi':
        return checkout.parent

    cwd = Path.cwd()
    for path in (cwd, *cwd.parents):
        if (path / 'worktrees_rsi/rsi/rsi_cli').is_dir():
            return path
    return cwd


PROJECT = project_root()
ROOT = PROJECT / 'worktrees_rsi'
TOOLS = Path('rsi/tools')


def stage_repo(root, stage, name):
    if name == 'rsibox' and (root / TOOLS).is_dir():
        return root / TOOLS / name
    return root / 'feat' / stage / name
