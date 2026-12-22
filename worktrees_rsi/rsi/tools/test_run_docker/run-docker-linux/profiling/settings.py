"""Shared Torch profiler configuration; compatible with host Python 3.6."""
import json
import math
import os
from pathlib import Path
import tempfile
import datetime
from urllib.parse import urlsplit, urlunsplit


def seconds(value):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError('profile seconds must be finite and >= 0 (0 = entire client)')
    return value


def endpoints(values):
    result = []
    for value in values:
        parsed = urlsplit(value)
        if (parsed.scheme not in ('http', 'https') or not parsed.hostname or
                parsed.username or parsed.password or parsed.query or parsed.fragment or
                parsed.path.rstrip('/') not in ('', '/v1')):
            raise ValueError('Profile URL must be an HTTP service root or /v1 URL: ' + value)
        if parsed.port is not None and not 1 <= parsed.port <= 65535:
            raise ValueError('Invalid profile service port')
        root = urlunsplit((parsed.scheme, parsed.netloc, '', '', ''))
        if root not in result:
            result.append(root)
    if not result:
        raise ValueError('At least one profile service URL is required')
    return result


def profiler_config(directory):
    # Match IFB's short-Prefill sampling and retain Python stacks for all ranks.
    return dict(profiler='torch', torch_profiler_dir=str(directory),
                ignore_frontend=True, wait_iterations=0, warmup_iterations=0,
                delay_iterations=0, max_iterations=0, torch_profiler_dump_cuda_time_total=False,
                torch_profiler_with_stack=True, torch_profiler_record_shapes=False,
                torch_profiler_with_memory=False)


def reserve(parent, urls, duration):
    parent = Path(parent)
    if not parent.is_absolute():
        raise ValueError('--profile-dir must be an absolute shared directory')
    urls = endpoints(urls)
    duration = seconds(duration)
    parent.mkdir(parents=True, exist_ok=True)
    name = datetime.datetime.now().strftime('%Y%m%d_%H%M%S_')
    run = Path(tempfile.mkdtemp(prefix=name, dir=str(parent))).resolve()
    run.chmod(0o755)
    metadata = dict(enabled=True, directory=str(run), urls=urls, seconds=duration,
                    with_stack=True, created_at=datetime.datetime.now().isoformat())
    config = run / 'profile_config.json'
    config.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n')
    config.chmod(0o644)
    return run


def environment(run):
    metadata = json.loads((Path(run) / 'profile_config.json').read_text())
    return dict(RUN_DOCKER_PROFILE='1', RUN_DOCKER_PROFILE_DIR=str(run),
                RUN_DOCKER_PROFILE_SECONDS=str(metadata['seconds']),
                RUN_DOCKER_PROFILE_URLS=json.dumps(metadata['urls']))
