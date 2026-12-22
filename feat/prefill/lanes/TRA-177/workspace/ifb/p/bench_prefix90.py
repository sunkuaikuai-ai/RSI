#!/usr/bin/env python3
"""Run a warmed single-P benchmark, optionally followed by matched profiling."""

import argparse
import asyncio
import gzip
import json
import os
import random
import re
import signal
import statistics
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

import aiohttp


PROFILER_CUTOFF_MARKER = b'Max profiling iterations reached. Stopping profiler...'
PROFILER_LOG_POLL_S = 0.05


@dataclass
class RequestResult:
    input_len: int = 0
    output_len: int = 0
    cached_tokens: int | None = None
    ttft_ms: float | None = None
    error: str = ""
    status: str = 'skipped'


class ProfilerCutoff:
    def __init__(self, stream):
        self.stream = stream
        self.stream.seek(0, os.SEEK_END)
        self.partial = b''
        self.reached = False

    def poll(self):
        # Read only bytes appended to this run's log since the last poll.
        stat = os.fstat(self.stream.fileno())
        remaining = stat.st_size - self.stream.tell()
        if remaining < 0 or not stat.st_nlink:
            raise OSError('Profiler server log was truncated or removed')
        while remaining:
            chunk = self.stream.read(min(remaining, 64 * 1024))
            if not chunk:
                raise OSError('Profiler server log ended before its reported size')
            remaining -= len(chunk)
            lines, _, self.partial = (self.partial + chunk).rpartition(b'\n')
            if PROFILER_CUTOFF_MARKER in lines:
                self.reached = True
                return True
        return False


def json_bytes(value):
    return json.dumps(value, separators=(",", ":")).encode()


def save_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def check_trace(path):
    # Kineto can emit multi-GB traces. Scan in chunks without loading the JSON.
    markers = {
        'events': re.compile(rb'"traceEvents"\s*:\s*\['),
        'gpu_kernel': re.compile(rb'"cat"\s*:\s*"kernel"'),
        'stack': re.compile(rb'"cat"\s*:\s*"python_function"|"Call stack"\s*:\s*"[^"\r\n]'),
    }
    found = set()
    size = path.stat().st_size
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rb') as stream:
        tail = b''
        while chunk := stream.read(4 * 1024 * 1024):
            data = tail + chunk
            found.update(key for key, pattern in markers.items()
                         if key not in found and pattern.search(data))
            tail = data[-256:]
            if len(found) == len(markers) and path.suffix != '.gz':
                stream.seek(max(0, size - 256))
                tail = stream.read()
                break
    return {'file': path.name, 'bytes': size, **{key: key in found for key in markers},
            'closed': tail.rstrip().endswith(b'}')}


async def check_response(response):
    if response.status != 200:
        detail = (await response.content.read(400)).decode(errors='replace')
        raise RuntimeError(f'HTTP {response.status}: {detail}')


async def benchmark(args, tokens):
    total = args.input_len
    cached = args.cached_tokens
    rng = random.Random(args.seed)
    prefix = rng.choices(tokens, k=cached)
    # Pair requests using identical tails but distinct prefix-boundary tokens.
    count = args.num_prompts
    starts = rng.sample(tokens, 2 * count + 1)
    tails = [rng.choices(tokens, k=total - cached - 1) for _ in range(count)]
    smoke_suffixes, prof_suffixes = [
        [json_bytes([start] + tail)[1:] for start, tail in zip(group, tails)]
        for group in (starts[1:count + 1], starts[count + 1:])
    ]
    options = dict(model=args.served_model_name, max_tokens=1, temperature=0.6,
                   top_p=0.95, ignore_eos=True, add_special_tokens=False,
                   cache_salt=uuid.uuid4().hex)
    body_head = json_bytes(dict(options, stream=True, stream_options={'include_usage': True}))[:-1]
    body_head += b',"prompt":' + json_bytes(prefix)[:-1] + b','
    base_url = args.base_url.rstrip('/')
    completions = base_url + '/v1/completions'
    common = dict(backend='vllm', seed=args.seed, cache_salt=options['cache_salt'],
                  num_prompts=count, max_concurrency=args.max_concurrency,
                  target_input_len=total, target_output_len=1, target_cached_tokens=cached)
    smoke = dict(common, profiling=False, warmup=None, errors=[])
    smoke_log = args.smoke_output_file.with_name('smoke.log')
    smoke_batch = None
    async with aiohttp.ClientSession(
        headers={'Content-Type': 'application/json'},
        connector=aiohttp.TCPConnector(limit=args.max_concurrency),
        timeout=aiohttp.ClientTimeout(total=args.timeout),
    ) as session:
        try:
            # One extra token leaves the last full block at the prefix boundary.
            log(smoke_log, f'Sending cold warmup ({cached + 1} input tokens)')
            async with session.post(completions, data=json_bytes(dict(
                options, prompt=prefix + [starts[0]], stream=False,
            ))) as response:
                await check_response(response)
                warmup = await response.json()
            usage = warmup.get('usage') or {}
            smoke['warmup'] = usage
            warm_cached = (usage.get('prompt_tokens_details') or {}).get('cached_tokens')
            if (type(usage.get('prompt_tokens')) is not int or usage['prompt_tokens'] != cached + 1
                    or type(usage.get('completion_tokens')) is not int or usage['completion_tokens'] != 1
                    or (warm_cached is not None and (type(warm_cached) is not int or warm_cached != 0))):
                raise RuntimeError(f'Unexpected cold warmup usage: {usage}')
            log(smoke_log, 'Cold warmup completed')
        except (Exception, asyncio.CancelledError) as error:
            smoke['errors'].append(f'warmup: {type(error).__name__}: {error}')
        else:
            smoke_batch = await run_batch(session, args, completions, body_head, smoke_suffixes, smoke_log)
        if not save_batch(smoke, smoke_batch, args.smoke_output_file, smoke_log):
            log(smoke_log, 'Unprofiled batch failed')
            return 1
        if args.bench_only:
            return 0

        prof_log = args.output_file.with_name('bench.log')
        lifecycle = {}
        prof = dict(common, profiling=True, warmup=smoke['warmup'], profiler=lifecycle, traces=[], errors=[])
        trace_glob = '*.pt.trace.json*'
        existing = set(args.trace_dir.glob(trace_glob))
        prof_batch = None
        try:
            with args.server_log.open('rb') as server_log:
                cutoff = ProfilerCutoff(server_log)
                try:
                    await profile(session, base_url, 'start_profile', lifecycle, prof_log)
                    prof_batch = await run_batch(session, args, completions, body_head,
                                                 prof_suffixes, prof_log, cutoff=cutoff)
                finally:
                    # A failed start response can still leave workers profiling.
                    await stop_and_flush(session, base_url, prof, prof_log)
        except (Exception, asyncio.CancelledError) as error:
            prof['errors'].append(f'profiled batch: {type(error).__name__}: {error}')

    for path in sorted(set(args.trace_dir.glob(trace_glob)) - existing):
        try:
            trace = check_trace(path)
            prof['traces'].append(trace)
            if not all(trace[key] for key in ('events', 'gpu_kernel', 'stack', 'closed')):
                prof['errors'].append(f'Trace does not contain complete GPU and stack data: {path.name}')
        except (OSError, EOFError) as error:
            prof['errors'].append(f'Cannot read trace {path.name}: {error}')
    if len(prof['traces']) != args.expected_traces:
        prof['errors'].append(f'Expected {args.expected_traces} new worker traces, got {len(prof["traces"])}')
    return 0 if save_batch(prof, prof_batch, args.output_file, prof_log) else 1


def log(path, message):
    with path.open('a') as stream:
        print(message, file=stream)
    print(message, flush=True)


async def profile(session, base_url, action, lifecycle, log_path):
    record = lifecycle[action] = {'status': None}
    try:
        async with session.post(base_url + '/' + action) as response:
            record['status'] = response.status
            await check_response(response)
            await response.read()
    except (Exception, asyncio.CancelledError) as error:
        record['error'] = f'{type(error).__name__}: {error}'
        raise
    log(log_path, f'{action}: HTTP {record["status"]}')


async def stop_and_flush(session, base_url, report, log_path):
    stop = asyncio.create_task(profile(session, base_url, 'stop_profile', report['profiler'], log_path))
    # A signal during the stop RPC must still let the workers finish exporting.
    while True:
        try:
            await asyncio.shield(stop)
            return
        except asyncio.CancelledError:
            report['errors'].append('Interrupted while stopping profiler')
            if stop.cancelled():
                return
        except Exception as error:
            report['errors'].append(f'stop profiler: {type(error).__name__}: {error}')
            return


async def run_batch(session, args, completions, body_head, suffixes, log_path, *, cutoff=None):
    active = peak = 0
    results = [RequestResult() for _ in suffixes]
    errors = []

    async def request(index, suffix):
        nonlocal active, peak
        body = body_head + suffix + b'}'
        unfinished = results[index] = RequestResult(status='failed', error='request did not finish')
        active += 1
        peak = max(peak, active)
        started = time.perf_counter()
        first_token = usage = None
        done = False
        try:
            async with session.post(completions, data=body) as response:
                # Preserve a known HTTP failure even if cutoff interrupts its body.
                if response.status != 200:
                    results[index] = RequestResult(status='failed', error=f'HTTP {response.status}')
                await check_response(response)
                async for line in response.content:
                    if not line.startswith(b'data:'):
                        continue
                    event = line[5:].strip()
                    if event == b'[DONE]':
                        done = True
                        break
                    data = json.loads(event)
                    if data.get('error'):
                        raise RuntimeError(data['error'])
                    if first_token is None and data.get('choices'):
                        first_token = (time.perf_counter() - started) * 1000
                    if data.get('usage') is not None:
                        usage = data['usage']
                if not done or first_token is None or usage is None:
                    raise RuntimeError('Incomplete vLLM stream: expected a token, final usage and [DONE]')
                # Save usage before the HTTP context exits, which can itself await.
                results[index] = RequestResult(
                    status='completed',
                    input_len=usage['prompt_tokens'], output_len=usage['completion_tokens'],
                    cached_tokens=(usage.get('prompt_tokens_details') or {}).get('cached_tokens'),
                    ttft_ms=first_token,
                )
        except asyncio.CancelledError:
            if cutoff is not None and cutoff.reached and results[index] is unfinished:
                results[index] = RequestResult(status='canceled')
            raise
        except (aiohttp.ClientError, TimeoutError, ValueError, KeyError, TypeError,
                AttributeError, RuntimeError) as error:
            results[index] = RequestResult(status='failed', error=f'{type(error).__name__}: {error}')
        finally:
            active -= 1

    log(log_path, f'Formal batch dispatching (up to {len(suffixes)} requests, c{args.max_concurrency})')
    started = time.perf_counter()
    try:
        async with asyncio.timeout(args.timeout):
            async with asyncio.TaskGroup() as requests:
                pending = set()
                next_index = 0
                while True:
                    if cutoff is not None:
                        # Check before refilling, including when a response and
                        # the marker become visible at the same time.
                        try:
                            stop_dispatch = cutoff.poll()
                        except OSError as error:
                            errors.append(f'Profiler log watcher: {error}')
                            stop_dispatch = True
                        if stop_dispatch:
                            for task in pending:
                                task.cancel()
                            break
                    while len(pending) < args.max_concurrency and next_index < len(suffixes):
                        pending.add(requests.create_task(request(next_index, suffixes[next_index])))
                        next_index += 1
                    if not pending:
                        break
                    _, pending = await asyncio.wait(
                        pending, timeout=PROFILER_LOG_POLL_S if cutoff is not None else None,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
    except (Exception, asyncio.CancelledError) as error:
        errors.append(f'Formal batch: {type(error).__name__}: {error}')
    reached = cutoff is not None and cutoff.reached
    if reached:
        log(log_path, 'Profiler step limit reached; request dispatch stopped and in-flight streams closed')
    return results, time.perf_counter() - started, peak, errors, reached


def save_batch(report, batch, output_file, log_path):
    count = report['num_prompts']
    errors = report['errors']
    if batch is None:
        results = [RequestResult() for _ in range(count)]
        duration, peak, cutoff = None, 0, False
    else:
        results, duration, peak, batch_errors, cutoff = batch
        errors.extend(batch_errors)
    wrong_usage = [i for i, item in enumerate(results) if item.status == 'completed' and (
        type(item.input_len) is not int or item.input_len != report['target_input_len']
        or type(item.output_len) is not int or item.output_len != report['target_output_len']
        or type(item.cached_tokens) is not int or item.cached_tokens != report['target_cached_tokens'])]
    for index in wrong_usage:
        results[index].status = 'failed'
        results[index].error = 'response usage does not match the token contract'
    completed = [item for item in results if item.status == 'completed']
    failed = sum(item.status == 'failed' for item in results)
    canceled = sum(item.status == 'canceled' for item in results)
    skipped = sum(item.status == 'skipped' for item in results)
    if not cutoff and batch is not None and len(completed) != count:
        errors.append(f'Expected {count} valid completions, got {len(completed)}')
    if failed:
        errors.append(f'{failed} request(s) failed, including {len(wrong_usage)} token contract mismatch(es)')

    ttfts = [item.ttft_ms for item in completed]
    p95 = (statistics.quantiles(ttfts, n=100, method='inclusive')[94]
           if len(ttfts) > 1 else next(iter(ttfts), None))
    input_tokens = sum(item.input_len for item in completed if type(item.input_len) is int)
    output_tokens = sum(item.output_len for item in completed if type(item.output_len) is int)
    cached_tokens = (sum(item.cached_tokens for item in completed)
                     if completed and all(type(item.cached_tokens) is int for item in completed) else None)
    uncached_tokens = input_tokens - cached_tokens if cached_tokens is not None else None
    report.update(
        duration=duration, target=count, dispatched=count - skipped, completed=len(completed),
        failed=failed, canceled=canceled, skipped=skipped, cutoff=cutoff,
        max_concurrent_requests=peak, mean_ttft_ms=statistics.mean(ttfts) if ttfts else None,
        p95_ttft_ms=p95, total_input_tokens=input_tokens, total_output_tokens=output_tokens,
        total_cached_tokens=cached_tokens, total_uncached_input_tokens=uncached_tokens,
        cache_hit_rate_pct=100 * cached_tokens / input_tokens if cached_tokens is not None and input_tokens else None,
        request_throughput=len(completed) / duration if duration else None,
        input_throughput=input_tokens / duration if duration else None,
        uncached_input_throughput=uncached_tokens / duration if duration and uncached_tokens is not None else None,
        output_throughput=output_tokens / duration if duration else None,
        total_throughput=(input_tokens + output_tokens) / duration if duration else None,
        wrong_usage_indices=wrong_usage, requests=[asdict(item) for item in results],
        passed=not errors,
    )
    save_json(output_file, report)
    summary = (f'{len(completed)}/{count} completed, '
               f'cache_hit_pct={report["cache_hit_rate_pct"]}, wrong_usage={len(wrong_usage)}')
    if report['profiling']:
        log(log_path, f'Profiler batch (diagnostic): target={count}, dispatched={count - skipped}, '
                      f'completed={len(completed)}, failed={failed}, canceled={canceled}, '
                      f'skipped={skipped}, cutoff={cutoff}, cache_hit_pct={report["cache_hit_rate_pct"]}, '
                      f'wrong_usage={len(wrong_usage)}, traces={len(report["traces"])}')
    else:
        log(log_path, f'Smoke batch: {summary}, duration={duration}, '
                      f'mean_ttft_ms={report["mean_ttft_ms"]}, req/s={report["request_throughput"]}')
    for error in errors:
        log(log_path, error)
    return report['passed']


async def run(args, tokens):
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()
    loop.add_signal_handler(signal.SIGTERM, task.cancel)
    try:
        return await benchmark(args, tokens)
    finally:
        loop.remove_signal_handler(signal.SIGTERM)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', required=True)
    parser.add_argument('--model', required=True, help='Local model/tokenizer path')
    parser.add_argument('--served-model-name', required=True)
    for name in ('input-len', 'cached-tokens', 'num-prompts', 'max-concurrency', 'seed', 'timeout'):
        parser.add_argument('--' + name, type=int, required=True)
    parser.add_argument('--bench-only', action='store_true', help='Skip the profiler batch')
    parser.add_argument('--expected-traces', type=int)
    parser.add_argument('--smoke-output-file', type=Path, required=True)
    parser.add_argument('--output-file', type=Path, help='Profiler batch result')
    parser.add_argument('--trace-dir', type=Path)
    parser.add_argument('--server-log', type=Path, help='Current IFB run vllm_server.log')
    args = parser.parse_args()
    if not args.bench_only and not (args.output_file and args.trace_dir and args.server_log
                                    and args.expected_traces and args.expected_traces > 0):
        parser.error('Profiling requires --output-file, --trace-dir, --server-log and positive --expected-traces')
    if not (0 < args.cached_tokens < args.input_len and args.num_prompts > 0
            and 0 < args.max_concurrency <= args.num_prompts
            and args.timeout > 0):
        parser.error('Invalid token, batch, trace or timeout settings')
    from vllm.tokenizers import get_tokenizer

    tokenizer = get_tokenizer(args.model)
    special_ids = set(tokenizer.all_special_ids)
    tokens = [token for token in range(tokenizer.vocab_size) if token not in special_ids]
    return asyncio.run(run(args, tokens))


if __name__ == '__main__':
    raise SystemExit(main())
