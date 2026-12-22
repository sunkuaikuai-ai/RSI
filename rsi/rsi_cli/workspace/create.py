"""Create one Lane: adapter-das and vllm-hcu worktrees, shared rsibox, optional kernels."""
from pathlib import Path
import json
import re
import subprocess

from ..paths import stage_repo

CORE = ('adapter-das', 'vllm-hcu')
KERNELS = ('DeepEP', 'deepgemm', 'flashmla', 'lightop')


def git(repo, *args, check=True):
    return subprocess.run(['git', '--no-optional-locks', '-C', str(repo), *args],
                          text=True, capture_output=True, check=check)


def branch_for(stage, lane):
    return f'rsi/{stage[0]}-{lane}'


def head(repo):
    return git(repo, 'rev-parse', 'HEAD').stdout.strip()


def add_worktree(plan, stage_root, name, base_branch, branch):
    source = stage_root / name
    target = Path(plan['lane_dir']) / name
    if not source.is_dir():
        raise ValueError('缺少阶段基线仓库：' + str(source))
    if target.exists():
        raise ValueError('目标已存在，拒绝覆盖：' + str(target))
    if git(source, 'show-ref', '--verify', '--quiet', f'refs/heads/{branch}', check=False).returncode == 0:
        raise ValueError(f'分支已存在：{branch}')
    cmd = ['git', '--no-optional-locks', '-C', str(source), 'worktree', 'add', '-b', branch,
           str(target), base_branch]
    plan['commands'].append(cmd)
    plan['worktrees'][name] = dict(path=str(target), branch=branch,
                                   base=head(source), base_branch=base_branch)
    return target


def create_plan(a):
    if not re.fullmatch(r'TRA-[1-9][0-9]*(-[A-Za-z0-9._-]+)?', a.lane):
        raise ValueError('Lane 名称应为 TRA-序号，可加后缀')
    root = a.root.resolve(strict=True)
    stage_root = root / 'feat' / a.stage
    lane_dir = stage_root / 'lanes' / a.lane
    if lane_dir.exists() or lane_dir.is_symlink():
        raise ValueError('Lane 已存在，拒绝覆盖：' + str(lane_dir))
    shared_rsibox = stage_repo(root, a.stage, 'rsibox')
    if not shared_rsibox.is_dir():
        raise ValueError('缺少共享 rsibox：' + str(shared_rsibox))
    kernels = tuple(dict.fromkeys(a.kernel or ()))
    unknown = set(kernels) - set(KERNELS)
    if unknown:
        raise ValueError('未知算子仓库：' + ', '.join(sorted(unknown)))
    base_branch = a.base_branch
    branch = branch_for(a.stage, a.lane)
    plan = dict(lane=str(a.lane), stage=a.stage, lane_dir=str(lane_dir), branch=branch,
                rsibox=dict(mode='shared', path=str(shared_rsibox), head=head(shared_rsibox)),
                worktrees={}, kernels=list(kernels), commands=[], dry_run=not a.apply)
    for name in CORE:
        add_worktree(plan, stage_root, name, base_branch, branch)
    for name in kernels:
        add_worktree(plan, stage_root, f'kernels/{name}', base_branch, branch)
    return plan


def execute(a):
    plan = create_plan(a)
    if not a.apply:
        return plan
    try:
        for cmd in plan['commands']:
            subprocess.run(cmd, check=True, text=True, capture_output=True)
        from .commands import init_ifb
        init_ifb_args = type('Args', (), dict(root=a.root, stage=a.stage, lane=a.lane, apply=True))()
        plan['ifb'] = init_ifb(init_ifb_args)
    except (subprocess.CalledProcessError, ValueError) as exc:
        detail = getattr(exc, 'stderr', None) or str(exc)
        raise ValueError(f'创建失败，保留现场以便核对：{detail.strip()[:400]}')
    manifest = {k: v for k, v in plan.items() if k not in ('commands', 'dry_run')}
    manifest['lane_dir'] = str(plan['lane_dir'])
    manifest['git_worktrees'] = sorted(plan['worktrees'])
    manifest['rsibox'] = plan['rsibox']
    lane_path = Path(plan['lane_dir'])
    (lane_path / 'workspace' / 'rsibox.path').write_text(plan['rsibox']['path'] + '\n')
    (lane_path / 'workspace' / 'lane.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    plan['manifest'] = str(lane_path / 'workspace/lane.json')
    return plan
