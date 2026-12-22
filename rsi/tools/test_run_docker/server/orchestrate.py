"""Run the selected vLLM topology from one node."""

import argparse
import getpass
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener


CONFIG_KEYS = (
    'CONTAINER', 'P_IP', 'D_IP', 'P_PORT', 'D_PORT', 'P_BOOTSTRAP_PORT',
    'P_KV_PORT', 'D_KV_PORT', 'ROUTER_PORT', 'ROUTER_METRICS_PORT',
    'P_MODEL_PATH', 'D_MODEL_PATH', 'SERVED_MODEL_NAME',
    'SERVER_READY_TIMEOUT', 'ROUTER_READY_TIMEOUT',
    'P_HIP_DEVICES', 'D_HIP_DEVICES', 'D_COLOCATED_HIP_DEVICES',
    'EXPECTED_ADAPTER', 'EXPECTED_PLUGIN', 'BASE_ROOT', 'SERVER_ASSETS', 'P_EXPERT_MAP', 'ROUTER_SITE', 'ROUTER_LIB_DIR',
)
PD_CONFIG_KEYS = ('PD_MAX_MODEL_LEN', 'PD_P_MAX_BATCHED_TOKENS', 'PD_P_DEEPEP_BUFFER_SIZE_MB')
ROLES = {'p': ['prefill'], 'd': ['decode'], 'pd': ['prefill', 'decode', 'router']}
SCRIPTS = Path(__file__).resolve().parent

# The supervisor sends a heartbeat on stdin. Closing the pipe or losing SSH
# stops this lease and reaps the service's process group inside the container.
WORKER = r'''
set -euo pipefail
exec 3<&0
setsid bash -c "$1" </dev/null 3<&- &
service=$!
while IFS= read -r -t 30 heartbeat <&3; do :; done &
lease=$!
cleanup() {
    trap '' HUP INT TERM
    kill "$lease" 2>/dev/null || true
    kill -TERM -- "-$service" 2>/dev/null || kill -TERM "$service" 2>/dev/null || true
    for ((i=0; i<25; i++)); do
        kill -0 -- "-$service" 2>/dev/null || break
        sleep 0.2
    done
    kill -KILL -- "-$service" 2>/dev/null || true
    wait "$service" 2>/dev/null || true
    wait "$lease" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 143' HUP INT TERM
wait -n
'''

def shell_command(arguments):
    return " ".join(shlex.quote(arg) for arg in arguments)


def log(message):
    print(message, flush=True)


class Topology:
    def __init__(self, mode, in_container):
        self.mode = mode
        config_keys = CONFIG_KEYS + PD_CONFIG_KEYS if mode == 'pd' else CONFIG_KEYS
        missing = [key for key in config_keys if not os.environ.get(key)]
        if missing:
            raise ValueError('缺少启动配置: {}'.format(', '.join(missing)))
        self.env = {key: os.environ[key] for key in config_keys}
        if os.environ.get('RUN_DOCKER_PROFILE') == '1':
            directory = os.environ.get('RUN_DOCKER_PROFILE_DIR', '')
            if not Path(directory).is_absolute():
                raise ValueError('RUN_DOCKER_PROFILE_DIR 须为共享绝对路径')
            self.env.update(RUN_DOCKER_PROFILE='1', RUN_DOCKER_PROFILE_DIR=directory)
        self.env['SERVER_MODE'] = mode
        self.submit_role = 'p' if mode == 'p' else 'd'
        self.roles = ROLES[mode]
        for key, value in self.env.items():
            if key.endswith("_PORT") and (not value.isdigit() or not 1 <= int(value) <= 65535):
                raise ValueError("{} 须为 1 到 65535 的整数".format(key))
        for key in ("SERVER_READY_TIMEOUT", "ROUTER_READY_TIMEOUT"):
            if not self.env[key].isdigit() or int(self.env[key]) <= 0:
                raise ValueError("{} 须为正整数".format(key))
        self.in_container = in_container
        addresses = subprocess.check_output(["hostname", "-I"], universal_newlines=True).split()
        self.local_roles = {role for role in ('p', 'd') if self.env[role.upper() + '_IP'] in addresses}
        if not self.local_roles or (in_container and self.submit_role not in self.local_roles):
            raise ValueError('请在本模式的提交节点运行容器入口: {}'.format(self.submit_role.upper()))
        self.targets = {'prefill': 'p', 'decode': 'd', 'router': 'd'}
        colocated = mode == 'pd' and self.env['P_IP'] == self.env['D_IP']
        device_keys = {}
        if 'prefill' in self.roles:
            device_keys['prefill'] = 'P_HIP_DEVICES'
        if 'decode' in self.roles:
            device_keys['decode'] = 'D_COLOCATED_HIP_DEVICES' if colocated else 'D_HIP_DEVICES'
        devices = {}
        for service, key in device_keys.items():
            ordinals = self.env[key].split(',')
            if (len(ordinals) != 4 or any(not item.isascii() or not item.isdecimal() for item in ordinals)
                    or len(set(map(int, ordinals))) != 4):
                raise ValueError('{} 须为 4 个不重复的 HIP 设备序号'.format(key))
            devices[service] = set(map(int, ordinals))
        if colocated and devices['prefill'] & devices['decode']:
            raise ValueError('单节点 PD 的 P/D HIP 设备不能重叠')
        self.processes = {}
        self.logs = {}
        self.opener = build_opener(ProxyHandler({}))

    def command(self, service, *args, interactive=False):
        role = self.targets[service]
        if self.in_container and role in self.local_roles:
            return list(args)
        docker = ["docker", "exec"]
        if interactive:
            docker.append("-i")
        docker.extend([self.env["CONTAINER"], *args])
        if role in self.local_roles:
            return docker

        default_user = os.environ.get("SERVER_SSH_USER") or getpass.getuser()
        destination = os.environ.get(role.upper() + "_SSH") or "{}@{}".format(
            default_user, self.env[role.upper() + "_IP"]
        )
        ssh = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
               "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=2"]
        if os.environ.get("SERVER_SSH_CONFIG"):
            ssh.extend(["-F", os.environ["SERVER_SSH_CONFIG"]])
        if os.environ.get("SERVER_SSH_IDENTITY"):
            ssh.extend(["-o", "IdentitiesOnly=yes", "-i", os.environ["SERVER_SSH_IDENTITY"]])
        if os.environ.get("SERVER_SSH_KNOWN_HOSTS"):
            ssh.extend(["-o", "UserKnownHostsFile=" + os.environ["SERVER_SSH_KNOWN_HOSTS"]])
        return ssh + ["--", destination, shell_command(docker)]

    def service_script(self, service):
        env = dict(self.env)
        if env.get('RUN_DOCKER_PROFILE') == '1' and service != 'router':
            sys.path.insert(0, str(SCRIPTS.parent / 'run-docker-linux/profiling'))
            from settings import profiler_config
            directory = Path(env['RUN_DOCKER_PROFILE_DIR']) / 'torch_profiler' / service
            env['RUN_DOCKER_PROFILE_CONFIG'] = json.dumps(profiler_config(directory))
            env['RUN_DOCKER_PROFILE_ROLE_DIR'] = str(directory)
        exports = '\n'.join('export {}={}'.format(key, shlex.quote(value)) for key, value in env.items())
        script = (SCRIPTS / (service + '.sh')).read_text(encoding='utf-8')
        if service == 'router':
            return '\n'.join((exports, script))

        common = (SCRIPTS / 'common.sh').read_text(encoding='utf-8')
        return '\n'.join((exports, common, script))

    def check(self):
        failures = []
        for service in self.roles:
            role = self.targets[service]
            address = self.env[role.upper() + "_IP"]
            location = 'local' if role in self.local_roles else 'ssh'
            log('[server] check {} at {} ({})'.format(service, address, location))
            try:
                subprocess.run(self.command(service, 'bash', '-c', self.service_script(service), 'check', '--check'),
                               stdin=subprocess.DEVNULL, check=True, timeout=30)
            except (OSError, subprocess.SubprocessError) as error:
                log("[server] {} ({}) 检查失败: {}".format(service, address, type(error).__name__))
                failures.append(service)
            else:
                log("[server] {} ({}) 容器和文件检查通过".format(service, address))
        if failures:
            raise RuntimeError("启动检查未通过: {}".format(", ".join(failures)))

    def endpoint(self, service):
        port = {"prefill": "P_PORT", "decode": "D_PORT", "router": "ROUTER_PORT"}[service]
        return "http://{}:{}".format(self.env[self.targets[service].upper() + "_IP"], self.env[port])

    def check_ports(self):
        port_keys = {}
        if 'prefill' in self.roles:
            port_keys['p'] = ['P_PORT']
        if 'decode' in self.roles:
            port_keys['d'] = ['D_PORT']
        if self.mode == 'pd':
            port_keys['p'] += ['P_BOOTSTRAP_PORT', 'P_KV_PORT']
            port_keys['d'] += ['D_KV_PORT', 'ROUTER_PORT', 'ROUTER_METRICS_PORT']
        ports_by_address = {}
        for role, keys in port_keys.items():
            address = self.env[role.upper() + '_IP']
            ports = ports_by_address.setdefault(address, {})
            for key in keys:
                port = int(self.env[key])
                if port in ports:
                    raise ValueError('{}:{} 的服务端口设置重复: {} 与 {}'.format(address, port, ports[port], key))
                ports[port] = key
        for address, ports in ports_by_address.items():
            for port in ports:
                try:
                    connection = socket.create_connection((address, port), timeout=0.5)
                except OSError:
                    continue
                connection.close()
                raise RuntimeError('{}:{} 已有服务监听'.format(address, port))
            log('[server] {} ports checked: {}'.format(
                address, ', '.join('{}={}'.format(key, port) for port, key in ports.items())))

    def model_ready(self, service):
        try:
            with self.opener.open(self.endpoint(service) + "/v1/models", timeout=2) as response:
                models = json.load(response)["data"]
            if not any(model.get("id") == self.env["SERVED_MODEL_NAME"] for model in models):
                return False
            if service == 'prefill' and self.mode == 'pd':
                bootstrap = "http://{}:{}/query".format(self.env["P_IP"], self.env["P_BOOTSTRAP_PORT"])
                with self.opener.open(bootstrap, timeout=2) as response:
                    workers = json.load(response)
                return bool(workers) and all(worker.get("worker_addr") for worker in workers.values())
            return True
        except (URLError, OSError, ValueError, AttributeError, KeyError, TypeError):
            return False

    def start(self, service, log_dir):
        script = self.service_script(service)
        logfile = log_dir / (service + '.log')
        log("[server] 启动 {}，日志 {}".format(service, logfile))
        with logfile.open("wb") as output:
            process = subprocess.Popen(
                self.command(service, 'bash', '-c', WORKER, 'server-worker', script, interactive=True),
                stdin=subprocess.PIPE, stdout=output, stderr=subprocess.STDOUT, start_new_session=True,
            )
        self.processes[service] = process
        self.logs[service] = logfile

    def heartbeat(self):
        for service, process in self.processes.items():
            if process.poll() is None:
                try:
                    process.stdin.write(b"\n")
                    process.stdin.flush()
                    continue
                except BrokenPipeError:
                    pass
            with self.logs[service].open("rb") as logfile:
                logfile.seek(max(0, self.logs[service].stat().st_size - 4096))
                print(logfile.read().decode(errors="replace"), file=sys.stderr)
            raise RuntimeError("{} 提前退出（exit={}），见 {}".format(service, process.poll(), self.logs[service]))

    def wait_ready(self, services, timeout):
        deadline = time.monotonic() + timeout
        next_update = 0
        pending = list(services)
        while pending:
            self.heartbeat()
            pending = [service for service in pending if not self.model_ready(service)]
            if not pending:
                break
            now = time.monotonic()
            if now >= deadline:
                raise RuntimeError("等待 /v1/models 超时: {}".format(", ".join(pending)))
            if now >= next_update:
                log("[server] 等待 {} 就绪".format(", ".join(pending)))
                next_update = now + 30
            time.sleep(2)

    def run(self):
        base = Path(os.environ.get("SERVER_LOG_DIR") or "server_logs")
        base.mkdir(parents=True, exist_ok=True)
        log_dir = Path(tempfile.mkdtemp(prefix=self.mode + "_", dir=str(base))).resolve()
        workers = ['decode', 'prefill'] if self.mode == 'pd' else self.roles
        for service in workers:
            self.start(service, log_dir)
            self.wait_ready([service], int(self.env['SERVER_READY_TIMEOUT']))
        api = workers[0]
        if self.mode == 'pd':
            api = 'router'
            self.start(api, log_dir)
            self.wait_ready([api], int(self.env['ROUTER_READY_TIMEOUT']))
        # Expose the final API only after its model list is ready for run-docker.
        log("Starting vLLM server on {}".format(self.endpoint(api)))
        log("Application startup complete.")
        log("[server] BASE_URL={}  日志目录 {}".format(self.endpoint(api), log_dir))
        while True:
            self.heartbeat()
            time.sleep(2)

    def close(self):
        for process in self.processes.values():
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
        for process in self.processes.values():
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                process.terminate()


def stopped(signum, frame):
    raise SystemExit(128 + signum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=ROLES)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--in-container', action='store_true')
    parser.add_argument("--bundle-dir", help=argparse.SUPPRESS)
    args = parser.parse_args()
    for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, stopped)
    topology = None
    try:
        topology = Topology(args.mode, args.in_container)
        topology.check()
        topology.check_ports()
        if not args.check:
            topology.run()
        return 0
    except (ValueError, RuntimeError, OSError) as error:
        print("ERROR: {}".format(error), file=sys.stderr)
        return 1
    finally:
        if topology is not None:
            topology.close()
        if args.bundle_dir:
            shutil.rmtree(args.bundle_dir)


if __name__ == "__main__":
    sys.exit(main())
