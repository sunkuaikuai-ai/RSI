"""Single-host Base smoke regression. Offline by default, no global account configuration."""
import argparse
import ipaddress
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile

TOOL = Path(__file__).resolve().parent
BASE = TOOL.parents[2] / 'base'
PROFILE = TOOL / 'run-docker-linux/profiling'
MODES = {'p': 'perf-p', 'd': 'perf-d', 'pd': 'acc-pd'}
REPOS = ('adapter-das', 'vllm-hcu', 'rsibox', 'kernels/DeepEP', 'kernels/deepgemm',
         'kernels/flashmla', 'kernels/lightop')


def snapshot(strict):
    commits = {}
    for name in REPOS:
        shared = name == 'rsibox'
        repo = (TOOL.parent if shared else BASE) / name
        cmd = ['git', '--no-optional-locks', '-C', str(repo)]
        def git(*args):
            return subprocess.check_output(cmd + list(args), universal_newlines=True).strip()
        if not (repo / '.git').exists() or Path(git('rev-parse', '--show-toplevel')) != repo:
            raise ValueError('缺少独立的 Git 工作树：' + str(repo))
        expected = 'HEAD' if shared else 'rsi/base'
        if strict and (git('status', '--porcelain') or git('rev-parse', '--abbrev-ref', 'HEAD') != expected):
            raise ValueError(f'{repo} 需要干净的工作树，预期版本为 {expected}')
        commits[name] = git('rev-parse', 'HEAD')
    return commits


def required(mode):
    keys = ['RSI_CONTAINER', 'RSI_HOST_IP', 'RSI_MODEL_PATH', 'RSI_SERVER_ASSETS',
            'RSI_RUNNER', 'RUN_DOCKER_CONFIG']
    if 'p' in mode:
        keys.extend(['RSI_P_DEVICES', 'RSI_EXPERT_MAP'])
    if 'd' in mode:
        keys.append('RSI_D_DEVICES')
    if mode == 'pd':
        keys.extend(['RSI_ROUTER_SITE', 'RSI_ROUTER_LIB_DIR', 'RSI_ACC_DATA_PATH'])
    return keys


def environment(mode, commits, folder, live):
    # Offline packaging uses inert values; no implicit live nodes, containers or models.
    def value(key, fallback='/unset'):
        return os.environ.get('RSI_' + key, fallback) if live else fallback
    ip = value('HOST_IP', '127.0.0.1')
    model = value('MODEL_PATH')
    d_cards = value('D_DEVICES', '4,5,6,7')
    env = dict(CONTAINER=value('CONTAINER', 'offline'), P_IP=ip, D_IP=ip,
               P_PORT='20141', D_PORT='20142', ROUTER_PORT='10140', ROUTER_METRICS_PORT='29000',
               P_BOOTSTRAP_PORT='18998', P_KV_PORT='14579', D_KV_PORT='14580',
               SERVER_READY_TIMEOUT='3600', ROUTER_READY_TIMEOUT='180',
               P_MODEL_PATH=model, D_MODEL_PATH=model, MODEL_PATH=model, SERVED_MODEL_NAME='dsv41-flash',
               P_HIP_DEVICES=value('P_DEVICES', '0,1,2,3'), D_HIP_DEVICES=d_cards,
               D_COLOCATED_HIP_DEVICES=d_cards, PD_MAX_MODEL_LEN='1048576',
               PD_P_MAX_BATCHED_TOKENS='32768', PD_P_DEEPEP_BUFFER_SIZE_MB='2048',
               BASE_ROOT=str(BASE), TOOL=str(TOOL), SERVER_ASSETS=value('SERVER_ASSETS'),
               P_EXPERT_MAP=value('EXPERT_MAP'), ROUTER_SITE=value('ROUTER_SITE'),
               ROUTER_LIB_DIR=value('ROUTER_LIB_DIR'), ACC_DATA_PATH=value('ACC_DATA_PATH'),
               EXPECTED_ADAPTER=commits['adapter-das'], EXPECTED_PLUGIN=commits['vllm-hcu'],
               OUT_DIR=str(folder/'results'), DECODE_OUT_DIR=str(folder/'results'),
               ACC_OUT_DIR=str(folder/'eval'), SERVER_LOG_DIR=str(folder/'server_logs'),
               RUN_ID=folder.name, RUN_DOCKER_PROFILE='0', AUTO_SYNC_ENABLED='0', DOCKER_SEND_REPORT='0')
    port = env[{'p':'P_PORT', 'd':'D_PORT', 'pd':'ROUTER_PORT'}[mode]]
    env['BASE_URL'] = f'http://{ip}:{port}'
    return env


def launchers(args, commits, folder, live):
    env = environment(args.mode, commits, folder, live)
    client = ['bash', str(TOOL/'client.sh'), args.client]
    if args.profile:
        sys.path.insert(0, str(PROFILE))
        import settings
        urls = ['http://' + env['P_IP'] + ':' + env[side.upper()+'_PORT'] for side in args.mode]
        env.update(settings.environment(settings.reserve(folder/'profiles', urls, 0)))
        client = ['python3', str(PROFILE/'control.py'), '--', *client]
    server = ['python3', '-Bu', str(TOOL/'server/orchestrate.py'), args.mode, '--in-container']
    prefix = '#!/usr/bin/env bash\nset -eu\n' + ''.join(
        'export ' + key + '=' + shlex.quote(val) + '\n' for key, val in env.items())
    for name, cmd in [('server', server), ('client', client)]:
        path = folder / (name + '.sh')
        marker = '' if name == 'server' else ('# evalscope eval\n' if args.mode == 'pd' else '# vllm bench serve\n')
        path.write_text(prefix + marker + 'exec ' + ' '.join(map(shlex.quote, cmd)) + ' "$@"\n')
        path.chmod(0o755)
        subprocess.run(['bash', '-n', str(path)], check=True)


def preflight(args, missing):
    if missing:
        raise ValueError('缺少显式运行配置: ' + ', '.join(missing))
    env = os.environ
    if args.run != env['RSI_CONTAINER'] or not re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9_.-]*', args.run):
        raise ValueError('--run 须与 RSI_CONTAINER 完全匹配')
    ip = str(ipaddress.IPv4Address(env['RSI_HOST_IP']))
    if ip not in subprocess.check_output(['hostname','-I'], universal_newlines=True).split():
        raise ValueError('只允许在目标宿主机本地提交')
    used = set()
    for side in args.mode:
        cards = env['RSI_' + side.upper() + '_DEVICES']
        if not re.fullmatch(r'[0-9]+(,[0-9]+){3}', cards):
            raise ValueError('每个阶段须指定四个 HIP 设备序号')
        ids = set(map(int, cards.split(',')))
        if len(ids) != 4 or used & ids:
            raise ValueError('设备序号重复')
        used.update(ids)
    for key in required(args.mode):
        if key.endswith(('_PATH','_ASSETS','_MAP','_SITE','_DIR','_RUNNER','_CONFIG')) and not Path(env[key]).is_absolute():
            raise ValueError(key + ' 须为绝对路径')
    if not Path(env['RUN_DOCKER_CONFIG']).is_file() or not os.access(env['RSI_RUNNER'], os.X_OK):
        raise ValueError('找不到显式配置或可执行的 run-docker')


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('mode', choices=MODES)
    p.add_argument('client', choices=MODES.values())
    p.add_argument('--profile', action='store_true')
    group = p.add_mutually_exclusive_group()
    group.add_argument('--dry-run', action='store_true')
    group.add_argument('--check', action='store_true', help='仅离线检查；不探测容器和设备')
    group.add_argument('--run', metavar='CONTAINER', help='实际提交，会重启目标容器')
    args = p.parse_args()
    if MODES[args.mode] != args.client:
        p.error('服务与客户端模式不匹配')
    live = args.run is not None
    missing = [key for key in required(args.mode) if not os.environ.get(key)]
    if live:
        preflight(args, missing)
    commits = snapshot(live)
    plan = dict(mode=args.mode, client=args.client, base=str(BASE), commits=commits,
                profile=args.profile, missing_config=missing, submitted=False,
                topology={'p':'PCP4', 'd':'DP4 synthetic', 'pd':'PCP4 + DP4 GPQA Diamond'}[args.mode])
    if args.check or live:
        for filename in ('server/orchestrate.py', 'server/common.sh', 'server/router.sh',
                         'server/prefill.sh', 'server/decode.sh', 'client.sh',
                         'performance/vllmlc.sh', 'performance/vllm_bench_config.py',
                         'acc/client-evalscope-gpqa.sh', 'run-docker-linux/profiling/settings.py',
                         'run-docker-linux/profiling/control.py'):
            if not (TOOL / filename).is_file():
                raise ValueError('缺少回归脚本：' + filename)
        for pattern in ('*.sh','server/*.sh','performance/*.sh','acc/*.sh'):
            for script in TOOL.glob(pattern):
                subprocess.run(['bash', '-n', str(script)], check=True)
        for pattern in ('server/*.py','performance/*.py','run-docker-linux/profiling/*.py'):
            for script in TOOL.glob(pattern):
                compile(script.read_bytes(), str(script), 'exec')
        with tempfile.TemporaryDirectory() as tmp:
            launchers(args, commits, Path(tmp), False)
        plan['offline_check'] = 'passed'
    if not live:
        print(json.dumps(plan, ensure_ascii=False))
        return
    runs = BASE / 'workspace/verification/test_run_docker'
    runs.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(dir=str(runs), prefix=args.mode+'-'))
    folder.chmod(0o755)
    launchers(args, commits, folder, True)
    (folder/'plan.json').write_text(json.dumps(plan, indent=2))
    print('提交目录:', folder, flush=True)
    # Only an explicitly confirmed run may contact a container.
    subprocess.run(['docker','exec',args.run,'bash',str(folder/'server.sh'),'--check'],check=True)
    env = dict(os.environ, AUTO_SYNC_ENABLED='0', DOCKER_SEND_REPORT='0', RUN_DOCKER_LOCAL_ONLY='1')
    subprocess.run([env['RSI_RUNNER'],args.run,str(folder/'server.sh'),str(folder/'client.sh'),'0','-re'],
                   cwd=str(folder), env=env, check=True)
    plan['submitted'] = True
    (folder/'submission.json').write_text(json.dumps(plan, indent=2))


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
