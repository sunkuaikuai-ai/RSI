# SPDX-License-Identifier: Apache-2.0
"""Native gfx938 HIP BF16->FP32 Split-K router projection for low dual-stream contention."""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import os
import subprocess
from pathlib import Path

import torch

_EXPERTS = 384
_HIDDEN = 5120
_MAX_TOKENS = 256
_OFF_VALUES = frozenset({"0", "false", "no", "off"})

_HIP_PATH = Path(__file__).with_name("router_hip.hip")
_CACHED_LIB: ctypes.CDLL | None = None
_COMPILE_FAILED = False


def _hip_enabled() -> bool:
    raw = os.environ.get("HCU_ROUTER_HIP_FUSED", "1").strip().lower()
    return raw not in _OFF_VALUES


def _is_gfx938_device(device: torch.device) -> bool:
    if device.type != "cuda" or torch.version.hip is None:
        return False
    arch = torch.cuda.get_device_properties(device).gcnArchName.split(":", 1)[0]
    return arch == "gfx938"


def _resolve_cache_dir() -> Path:
    base = os.environ.get("TORCH_EXTENSIONS_DIR")
    if base:
        return Path(base) / "hcu_router_hip"
    return Path.home() / ".cache" / "torch_extensions" / "hcu_router_hip"


def _load_library() -> ctypes.CDLL | None:
    global _CACHED_LIB, _COMPILE_FAILED
    if _CACHED_LIB is not None:
        return _CACHED_LIB
    if _COMPILE_FAILED or not _HIP_PATH.is_file() or torch.cuda.is_current_stream_capturing():
        return None

    hipcc = os.environ.get("HIPCC", "/opt/dtk/bin/hipcc")
    src_bytes = _HIP_PATH.read_bytes()
    digest = hashlib.sha256(src_bytes).hexdigest()[:16]
    cache_dir = _resolve_cache_dir() / digest
    cache_dir.mkdir(parents=True, exist_ok=True)
    so_path = cache_dir / "router_hip.so"
    lock_path = cache_dir / ".build.lock"

    with lock_path.open("w") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        if not so_path.is_file():
            tmp_so = cache_dir / f".router_hip.{os.getpid()}.so"
            cmd = [
                hipcc,
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                "--offload-arch=gfx938",
                "-mcode-object-version=6",
                "-D_GLIBCXX_USE_CXX11_ABI=1",
                "-Wno-return-type-void-func",
                str(_HIP_PATH),
                "-o",
                str(tmp_so),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                _COMPILE_FAILED = True
                return None
            tmp_so.replace(so_path)

    lib = ctypes.CDLL(str(so_path))
    lib.hcu_router_project.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int]
    lib.hcu_router_project.restype = ctypes.c_int
    _CACHED_LIB = lib
    return _CACHED_LIB


def supported(a: torch.Tensor, w: torch.Tensor) -> bool:
    if (
        not _hip_enabled()
        or not isinstance(a, torch.Tensor)
        or not isinstance(w, torch.Tensor)
        or torch.is_grad_enabled()
        or torch.is_autocast_enabled("cuda")
        or a.ndim != 2
        or w.ndim != 2
        or a.device.type != "cuda"
        or a.device != w.device
        or a.dtype != torch.bfloat16
        or w.dtype != torch.bfloat16
        or not a.is_contiguous()
        or not w.is_contiguous()
        or a.shape[1] != _HIDDEN
        or tuple(w.shape) != (_EXPERTS, _HIDDEN)
        or not (0 <= a.shape[0] <= _MAX_TOKENS)
    ):
        return False
    return _is_gfx938_device(a.device)


def try_project(a: torch.Tensor, w: torch.Tensor) -> torch.Tensor | None:
    """Compute ``a @ w.T -> FP32`` using native gfx938 HIP Split-K kernels."""
    if not supported(a, w):
        return None
    m = a.shape[0]
    dev = a.device
    if m == 0:
        return torch.empty((0, _EXPERTS), device=dev, dtype=torch.float32)

    lib = _load_library()
    if lib is None:
        return None

    split_k = 16 if m <= 24 else 8 if m <= 32 else 10
    partials = torch.empty((split_k, m, _EXPERTS), device=dev, dtype=torch.float32)
    out = torch.empty((m, _EXPERTS), device=dev, dtype=torch.float32)
    stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
    rc = lib.hcu_router_project(
        stream_ptr,
        ctypes.c_void_p(a.data_ptr()),
        ctypes.c_void_p(w.data_ptr()),
        ctypes.c_void_p(partials.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        m,
    )
    if rc != 0:
        return None
    return out


def warmup() -> bool:
    """Eagerly compile and load the native HIP library outside graph capture."""
    if not _hip_enabled() or torch.version.hip is None or not torch.cuda.is_available():
        return False
    return _load_library() is not None


__all__ = ["supported", "try_project", "warmup"]
