"""Verification policy and explicit Base regression entrypoint."""
import json
from pathlib import Path
import subprocess
import sys

from ..paths import ROOT, TOOLS
from .routing import POLICIES, SIDES, plan, route

MODES = {'p': 'perf-p', 'd': 'perf-d', 'pd': 'acc-pd'}


def register(groups):
    commands = groups.add_parser('verify', help='验证路由与 Base 回归').add_subparsers(required=True)
    p = commands.add_parser('plan', help='查看各类工单的验证步骤与责任方')
    p.add_argument('type', nargs='?', choices=POLICIES, help='省略时列出全部工单类型')
    p.add_argument('--stage', choices=SIDES, default='prefill', help='Performance 的阶段，默认 prefill')
    p.set_defaults(handler=show_plan)
    p = commands.add_parser('route', help='按工单类型和已有证据决定下一步，仅读取规范化 JSON')
    p.add_argument('--file', default='-', help='默认从 stdin 读取')
    p.set_defaults(handler=next_step)
    p = commands.add_parser('base', help='Base 集成测试；默认预览，不连接容器', allow_abbrev=False)
    p.set_defaults(handler=base)
    p.add_argument('mode', choices=MODES)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--profile', action='store_true', help='独立诊断采样，不作正式性能结论')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true')
    mode.add_argument('--check', action='store_true', help='仅离线检查脚本和打包')
    mode.add_argument('--run', metavar='CONTAINER', help='须与 RSI_CONTAINER 一致；实际提交将重启指定容器')


def show_plan(a):
    if a.type:
        return plan(a.type, a.stage)
    return [plan(kind, a.stage) for kind in POLICIES]


def next_step(a):
    data = json.load(sys.stdin) if a.file == '-' else json.loads(Path(a.file).read_text())
    return route(data)


def base(a):
    root = a.root.resolve()
    tools = root / TOOLS
    if not tools.is_dir():
        tools = root / 'base/workspace/tool'
    tool = tools / 'test_run_docker/test.sh'
    if not tool.is_file():
        raise ValueError(f'缺少 Base 回归入口：{tool}')
    cmd = ['bash', str(tool), a.mode, MODES[a.mode]]
    if a.profile:
        cmd.append('--profile')
    if a.run is not None:
        if not a.run.strip():
            raise ValueError('需要明确的容器名')
        result = subprocess.run([*cmd, '--run', a.run], cwd=tool.parent, stdout=sys.stderr)
        if result.returncode:
            raise ValueError(f'提交命令退出码 {result.returncode}；请先核对运行状态')
        return {'mode': a.mode, 'submitted': True, 'verified': False}
    result = subprocess.run([*cmd, '--check' if a.check else '--dry-run'], cwd=tool.parent,
                            text=True, capture_output=True, timeout=60)
    if result.returncode:
        raise ValueError(result.stderr.strip() or 'Base 检查失败')
    return json.loads(result.stdout)
