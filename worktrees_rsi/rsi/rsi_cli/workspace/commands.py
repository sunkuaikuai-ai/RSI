"""Lane creation and IFB copying. Never launches services or touches Feishu."""
from pathlib import Path
import json
import re
import subprocess

from ..paths import ROOT
from .create import execute as create

STAGES = ('prefill', 'decode')
TARGETS = (*STAGES, 'base')


def register(groups):
    commands = groups.add_parser('workspace', help='工作区与 Lane').add_subparsers(required=True)
    p = commands.add_parser('list', help='查看 P/D 的 Lane 和 IFB 状态')
    p.set_defaults(handler=list_lanes)
    p.add_argument('--root', type=Path, default=ROOT)
    p = commands.add_parser('create', help='建 Lane：adapter/vllm-hcu 独立 Worktree，rsibox 共享；默认预览')
    p.set_defaults(handler=create)
    p.add_argument('stage', choices=STAGES)
    p.add_argument('lane', help='TRA-序号，可加后缀')
    p.add_argument('--kernel', action='append', choices=('DeepEP', 'deepgemm', 'flashmla', 'lightop'),
                   help='按需创建算子 Worktree，可重复')
    p.add_argument('--base-branch', default='rsi/base', help='阶段仓库的起始分支')
    p.add_argument('--root', type=Path, default=ROOT)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--apply', action='store_true', help='实际创建；失败保留现场')
    mode.add_argument('--dry-run', action='store_true')
    p = commands.add_parser('init-ifb', help='复制 IFB；base 同时含 P/D，不创建 Git 工作树；默认预览')
    p.set_defaults(handler=init_ifb)
    p.add_argument('stage', choices=TARGETS)
    p.add_argument('lane')
    p.add_argument('--root', type=Path, default=ROOT)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--apply', action='store_true', help='实际复制，Prefill 含大型算子库')
    mode.add_argument('--dry-run', action='store_true')


def list_lanes(a):
    result = {}
    for stage in STAGES:
        directory = a.root / 'feat' / stage / 'lanes'
        result[stage] = [{'lane': lane.name, 'ifb': (lane / 'workspace/ifb/runtime.sh').is_file()}
                         for lane in sorted(directory.iterdir()) if lane.is_dir() and not lane.is_symlink()]
    for stage in STAGES:
        for lane in (a.root / 'feat' / stage / 'lanes').glob('*/workspace/lane.json'):
            entry = next(item for item in result[stage] if item['lane'] == lane.parents[1].name)
            data = json.loads(lane.read_text())
            entry['worktrees'] = data.get('git_worktrees', [])
            entry['rsibox'] = data.get('rsibox', {}).get('mode')
    base = a.root / 'base/workspace/ifb'
    result['base'] = {'ifb': (base / 'runtime.sh').is_file(),
                      'p': (base / 'p/bench_p.sh').is_file(),
                      'd': (base / 'd/bench_d.sh').is_file()}
    return result


def init_base_ifb(a, root):
    dest = root / 'base/workspace/ifb'
    if dest.exists() or dest.is_symlink():
        raise ValueError('目标存在或包含软链接，拒绝覆盖')
    p_src = root / 'feat/prefill/workspace/ifb'
    d_src = root / 'feat/decode/workspace/ifb'
    for src, side in ((p_src, 'p'), (d_src, 'd')):
        required = [src / 'runtime.sh', *(src / side / f'{name}_{side}.sh' for name in ('bench', 'serve'))]
        if not all(f.is_file() for f in required) or not any((src / side).glob('*.py')):
            raise ValueError(f'缺少 {side} 侧 IFB 模板：{src}')
    assets = p_src / 'assets/prof_p'
    if not any(assets.glob('*.json')) or not (assets / 'dpsk-v41-dp8ep8-lib').is_dir():
        raise ValueError('缺少 Prefill 调优资产')
    if a.apply:
        cmd = ['bash', Path(__file__).with_name('init_base.sh'), root]
        result = subprocess.run(cmd, text=True, capture_output=True)
        if result.returncode:
            raise ValueError(result.stderr.strip() or '初始化失败')
    return dict(source={'p': str(p_src), 'd': str(d_src)}, target=str(dest),
                dry_run=not a.apply, git_worktree_created=False)


def init_ifb(a):
    if not re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9._-]*', a.lane):
        raise ValueError('无效的 Lane 名称')
    root = a.root.resolve(strict=True)
    if a.stage == 'base':
        return init_base_ifb(a, root)
    stage = root / 'feat' / a.stage
    dest = stage / 'lanes' / a.lane / 'workspace/ifb'
    if dest.resolve() != dest or dest.exists():
        raise ValueError('目标存在或包含软链接，拒绝覆盖')
    src = stage / 'workspace/ifb'
    side = a.stage[0]
    required = [src / 'runtime.sh', *(src / side / f'{name}_{side}.sh' for name in ('bench', 'serve'))]
    if not (stage / 'lanes').is_dir() or not all(f.is_file() for f in required):
        raise ValueError('缺少 Lane 根目录或 IFB 入口脚本')
    if not any((src / side).glob('*.py')):
        raise ValueError('缺少 IFB Python 脚本')
    if side == 'p':
        assets = src / 'assets/prof_p'
        if not any(assets.glob('*.json')) or not (assets / 'dpsk-v41-dp8ep8-lib').is_dir():
            raise ValueError('缺少 Prefill 调优资产')
    if a.apply:
        cmd = ['bash', Path(__file__).with_name('init_lane.sh'), a.stage, a.lane, root]
        result = subprocess.run(cmd, text=True, capture_output=True)
        if result.returncode:
            raise ValueError(result.stderr.strip() or '初始化失败')
    return dict(source=str(src), target=str(dest), dry_run=not a.apply, git_worktree_created=False)
