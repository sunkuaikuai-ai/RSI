# SPDX-License-Identifier: Apache-2.0
"""Dedicated ProcessGroup & Stream manager for async PCP collectives.

TRA-117 (same-layer PCP KV all_gather overlapped with wq_b) and TRA-118
(cross-layer LayerSplit KV/Indexer cache broadcast prefetch) each run on
their own lazily-created ``torch.distributed.new_group`` and dedicated CUDA
stream, isolated from ``get_pcp_group().device_group`` and from each other.
Never submit concurrent collectives on the same RCCL communicator across
multiple streams.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
import threading
from typing import Any

import torch
import torch.distributed as dist

from .environment import _flag

KV_ALL_GATHER_CHANNEL = "kv_all_gather"
LAYER_SPLIT_BCAST_CHANNEL = "layer_split_bcast"

PCP_ASYNC_KV_GATHER_ENV = "VLLM_HCU_PCP_ASYNC_KV_GATHER"
LAYER_SPLIT_ASYNC_BCAST_ENV = "VLLM_HCU_LAYER_SPLIT_ASYNC_BCAST"

_VALID_CHANNELS = frozenset({KV_ALL_GATHER_CHANNEL, LAYER_SPLIT_BCAST_CHANNEL})
_lock = threading.RLock()
_channels: dict[tuple[int, str], AsyncCommChannel] = {}


@dataclass(frozen=True)
class AsyncCommChannel:
    """Dedicated ProcessGroup + Stream pair for one async collective channel."""

    name: str
    group: Any
    stream: Any
    ranks: tuple[int, ...]
    pcp_id: int


@dataclass
class AsyncKvGatherHandle:
    """In-flight async PCP KV all_gather handle on the kv_all_gather channel."""

    output: torch.Tensor
    src: torch.Tensor
    done_event: Any
    stream: Any
    waited: bool = False

    def wait(self, main_stream: Any = None) -> torch.Tensor:
        if not self.waited:
            stream = (
                torch.cuda.current_stream(self.output.device)
                if main_stream is None
                else main_stream
            )
            stream.wait_event(self.done_event)
            _record_stream(self.output, stream)
            self.waited = True
        return self.output


def pcp_async_kv_gather_enabled() -> bool:
    """TRA-117 switch: default on ('1'); set '0' to fall back to sync gather."""
    return _flag(PCP_ASYNC_KV_GATHER_ENV, default=True)


def layer_split_async_bcast_enabled() -> bool:
    """TRA-118 switch: default on ('1'); set '0' to fall back to sync bcast."""
    return _flag(LAYER_SPLIT_ASYNC_BCAST_ENV, default=True)


def is_stream_capturing() -> bool:
    """Return True when the current CUDA stream is capturing a graph."""
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except (RuntimeError, AssertionError):
        return False


def _record_stream(tensor: torch.Tensor, stream: Any) -> None:
    if tensor.is_cuda:
        tensor.record_stream(stream)


def _resolve_backend(pcp: Any) -> str | None:
    device_group = getattr(pcp, "device_group", None)
    if device_group is not None:
        try:
            return dist.get_backend(device_group)
        except Exception:
            pass
    return getattr(pcp, "backend", None)


def resolve_global_rank(pcp: Any, local_rank: int) -> int:
    """Map a PCP group-local rank to its global distributed rank."""
    ranks = getattr(pcp, "ranks", None)
    if not ranks or not 0 <= local_rank < len(ranks):
        raise ValueError(
            f"Invalid PCP local_rank={local_rank} for ranks={ranks!r}"
        )
    return int(ranks[local_rank])


def get_async_comm_channel(
    pcp: Any,
    channel_name: str,
    *,
    device: torch.device | int | None = None,
    prime_kv_gather: bool = False,
) -> AsyncCommChannel:
    """Lazily create and cache an isolated (ProcessGroup, Stream) for channel_name.

    Keyed by ``(id(pcp), channel_name)`` so ``kv_all_gather`` and
    ``layer_split_bcast`` never share an RCCL communicator with each other or
    with ``pcp.device_group``.
    """
    if channel_name not in _VALID_CHANNELS:
        raise ValueError(f"Unknown PCP async comm channel: {channel_name!r}")
    if is_stream_capturing():
        raise RuntimeError(
            f"Cannot create or use async comm channel {channel_name!r} "
            "during CUDA Graph capture"
        )
    ranks = tuple(int(r) for r in getattr(pcp, "ranks", ()))
    if len(ranks) < 2:
        raise ValueError(
            f"Async PCP comm channel {channel_name!r} requires world_size >= 2; "
            f"got ranks={ranks!r}"
        )
    key = (id(pcp), channel_name)
    with _lock:
        existing = _channels.get(key)
        if existing is not None and existing.ranks == ranks:
            return existing
        backend = _resolve_backend(pcp)
        kwargs = {"backend": backend} if backend is not None else {}
        if prime_kv_gather:
            kwargs["timeout"] = timedelta(seconds=180)
        group = dist.new_group(ranks=list(ranks), **kwargs)
        stream = (
            torch.cuda.Stream(device=device)
            if device is not None
            else torch.cuda.Stream()
        )
        if prime_kv_gather:
            with torch.cuda.stream(stream):
                probe = torch.zeros(1, dtype=torch.float32, device=device)
                gathered = torch.empty(len(ranks), dtype=probe.dtype, device=device)
                dist.all_gather_into_tensor(gathered, probe, group=group)
            stream.synchronize()
        channel = AsyncCommChannel(
            name=channel_name,
            group=group,
            stream=stream,
            ranks=ranks,
            pcp_id=id(pcp),
        )
        _channels[key] = channel
        return channel


def initialize_async_kv_gather(pcp: Any) -> None:
    """Allocate the RCCL gather resources before model profiling sizes the KV cache."""
    if pcp_async_kv_gather_enabled() and getattr(pcp, "world_size", 1) > 1:
        get_async_comm_channel(
            pcp,
            KV_ALL_GATHER_CHANNEL,
            device=torch.device("cuda", torch.cuda.current_device()),
            prime_kv_gather=True,
        )


def launch_async_kv_all_gather(
    pcp: Any,
    local_kv: torch.Tensor,
) -> AsyncKvGatherHandle | None:
    """Enqueue PCP KV all_gather on the dedicated kv_all_gather stream.

    Returns ``None`` when TRA-117 is disabled, during CUDA Graph capture,
    or when ``world_size <= 1`` / empty tensor, leaving the caller on the
    original synchronous path without creating any async stream or group.
    """
    if (
        not pcp_async_kv_gather_enabled()
        or is_stream_capturing()
        or getattr(pcp, "world_size", 1) <= 1
        or local_kv.numel() == 0
    ):
        return None
    src = local_kv.contiguous()
    out = torch.empty(
        (pcp.world_size * src.shape[0], *src.shape[1:]),
        dtype=src.dtype,
        device=src.device,
    )
    channel = get_async_comm_channel(
        pcp, KV_ALL_GATHER_CHANNEL, device=src.device
    )
    main_stream = torch.cuda.current_stream(src.device)
    ready_event = torch.cuda.Event()
    ready_event.record(main_stream)
    _record_stream(src, channel.stream)
    _record_stream(out, channel.stream)
    with torch.cuda.stream(channel.stream):
        channel.stream.wait_event(ready_event)
        dist.all_gather_into_tensor(out, src, group=channel.group)
        done_event = torch.cuda.Event()
        done_event.record(channel.stream)
    return AsyncKvGatherHandle(
        output=out,
        src=src,
        done_event=done_event,
        stream=channel.stream,
    )


def reset_async_comm_cache() -> None:
    """Clear cached channels (for unit tests)."""
    with _lock:
        _channels.clear()
