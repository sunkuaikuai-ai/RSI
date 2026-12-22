#!/usr/bin/env python3
"""Capture a bounded or full-client profile and flush it before client cleanup."""
import argparse
import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.request import ProxyHandler, Request, build_opener

from settings import endpoints, seconds


class Interrupted(Exception):
    def __init__(self, signum):
        self.signum = signum


def stamp():
    return datetime.datetime.now().isoformat()


def post(url, action, timeout):
    # Never send local profiler-control requests through HTTP_PROXY.
    request = Request(url + '/' + action, data=b'', method='POST')
    with build_opener(ProxyHandler({})).open(request, timeout=timeout) as response:
        response.read()


def traces(directory):
    return sorted(str(p) for p in Path(directory).glob('torch_profiler/**/*')
                  if p.is_file() and ('.trace.json' in p.name or p.suffix == '.pt'))


def save(path, state):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2) + '\n')
    os.replace(str(temporary), str(path))


def capture(urls, directory, duration, command, timeout=300):
    urls = endpoints(urls)
    duration = seconds(duration)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'profile_status.json'
    # One owner per batch; a second client must not stop another capture.
    import fcntl
    lock = (directory / 'capture.lock').open('a')
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError('Another profiler client owns ' + str(directory))
    state = dict(status='starting', urls=urls, seconds=duration, with_stack=True,
                 started_at=stamp(), client_exit_code=None, errors=[], endpoints={})
    attempted = []
    process = None
    original_handlers = {}
    interrupted = None

    def on_signal(signum, frame):
        raise Interrupted(signum)

    def terminate_client(signum):
        try:
            os.killpg(process.pid, signum)
        except ProcessLookupError:
            pass  # The client can exit between poll() and killpg().

    def stop():
        if not attempted:
            return
        state['status'] = 'stopping'
        save(path, state)
        # Stop P and D concurrently: flushing large rank traces can take time.
        with ThreadPoolExecutor(max_workers=len(attempted)) as pool:
            pending = [(url, pool.submit(post, url, 'stop_profile', timeout)) for url in attempted]
            for url, future in pending:
                try:
                    future.result()
                    state['endpoints'][url]['stopped'] = True
                except Exception as exc:
                    state['errors'].append('stop_profile %s: %s' % (url, exc))
        attempted[:] = []
        state['stopped_at'] = stamp()
        state['trace_files'] = traces(directory)
        state['status'] = 'captured' if not state['errors'] else 'failed'
        save(path, state)

    try:
        for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            original_handlers[signum] = signal.signal(signum, on_signal)
        save(path, state)
        for url in urls:
            attempted.append(url)  # Also stop a start request whose response was lost.
            state['endpoints'][url] = dict(started=False, stopped=False)
            post(url, 'start_profile', timeout)
            state['endpoints'][url]['started'] = True
            save(path, state)
        state['status'] = 'recording'
        state['recording_at'] = stamp()
        save(path, state)
        print('[profile] recording %s -> %s' % (', '.join(urls), directory), flush=True)
        process = subprocess.Popen(command, start_new_session=True)
        deadline = time.monotonic() + duration if duration else None
        while process.poll() is None:
            if deadline is not None and time.monotonic() >= deadline:
                stop()
                deadline = None
                print('[profile] capture window finished; client continues', flush=True)
            time.sleep(0.1)
        state['client_exit_code'] = process.returncode
    except Interrupted as exc:
        interrupted = exc.signum
        state['errors'].append('Interrupted by signal %d' % exc.signum)
    except Exception as exc:
        state['errors'].append(str(exc))
    finally:
        # A repeated termination signal must not interrupt stop/trace flushing.
        for signum in original_handlers:
            signal.signal(signum, signal.SIG_IGN)
        if process is not None and process.poll() is None:
            terminate_client(signal.SIGTERM)
        try:
            stop()
        except Exception as exc:
            state['errors'].append('Profiler cleanup: ' + str(exc))
        if process is not None and process.poll() is None:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                terminate_client(signal.SIGKILL)
                process.wait()
        if process is not None:
            state['client_exit_code'] = process.returncode
        state['trace_files'] = traces(directory)
        if not state['trace_files']:
            state['errors'].append('No trace files found in shared torch_profiler directory')
        state['finished_at'] = stamp()
        state['status'] = 'complete' if not state['errors'] else 'failed'
        save(path, state)
        for signum, handler in original_handlers.items():
            signal.signal(signum, handler)
        lock.close()
    for error in state['errors']:
        print('[profile] ERROR: ' + error, file=sys.stderr)
    if interrupted:
        return 128 + interrupted
    code = state['client_exit_code']
    if code:
        return code if code > 0 else 128 - code
    return 70 if state['errors'] else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', default=os.environ.get('RUN_DOCKER_PROFILE_DIR'))
    parser.add_argument('--urls-json', default=os.environ.get('RUN_DOCKER_PROFILE_URLS'))
    parser.add_argument('--seconds', type=seconds, default=os.environ.get('RUN_DOCKER_PROFILE_SECONDS', '0'))
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not args.directory or not args.urls_json or not command:
        parser.error('directory, urls-json and a client command are required')
    raise SystemExit(capture(json.loads(args.urls_json), args.directory, args.seconds, command))


if __name__ == '__main__':
    main()
