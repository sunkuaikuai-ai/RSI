"""One CLI for ticketing, isolated workspace preparation and verification."""
import argparse
import json
import subprocess
import sys

from .issue import commands as issue
from .workspace import commands as workspace
from .verification import commands as verification


def parser():
    root = argparse.ArgumentParser(prog='rsi', description='RSI：工单、工作区与验证。支持 --json。')
    groups = root.add_subparsers(dest='group', required=True)
    issue.register(groups)
    workspace.register(groups)
    verification.register(groups)
    return root


def display(data, machine):
    if machine:
        return json.dumps(data, ensure_ascii=False, allow_nan=False)
    if isinstance(data, str):
        return data.rstrip()
    if isinstance(data, list) and data and isinstance(data[0], dict) and '标题' in data[0]:
        return '\n'.join(f"{d['工单编号']}\t{','.join(d['状态'] or [])}\t{d['负责人'] or '-'}\t{d['标题']}" for d in data)
    return json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    machine = '--json' in argv
    if machine:
        argv.remove('--json')
    cmd = parser()
    a = cmd.parse_args(argv)
    try:
        result = a.handler(a) if hasattr(a, 'handler') else issue.run(a)
        if getattr(a, 'action', None) == 'template' and a.list and not machine:
            result = chr(10).join(f"{k:16} {v['name']}" for k, v in result.items())
        print(display(result, machine))
        return 0
    except (KeyError, ValueError, RuntimeError, OSError, TypeError, subprocess.TimeoutExpired) as exc:
        message = '外部命令超时，请核实远端状态后再重试' if isinstance(exc, subprocess.TimeoutExpired) else str(exc)
        print(display({'error': message}, machine), file=sys.stderr)
        return 2
