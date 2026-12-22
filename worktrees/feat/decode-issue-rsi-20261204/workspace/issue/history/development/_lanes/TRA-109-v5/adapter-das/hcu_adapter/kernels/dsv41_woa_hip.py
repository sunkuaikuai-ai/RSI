# SPDX-License-Identifier: Apache-2.0
"""Native gfx938 HIP MFMA grouped INT8 WO-A projection + dynamic symmetric quantizers."""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import os
import subprocess
from pathlib import Path

import torch

_GROUPS = 8
_RANK = 1024
_WIDTH = 4096
_MAX_DECODE_QUANT_ROWS = 64
_MAX_DECODE_BF16_ROWS = 32
_OFF_VALUES = frozenset({"0", "false", "no", "off"})

_HIP_PATH = Path(__file__).with_name("dsv41_woa_hip.hip")
_CACHED_LIB: ctypes.CDLL | None = None
_COMPILE_FAILED = False


def _hip_enabled() -> bool:
    raw = os.environ.get("HCU_WOA_HIP_FUSED", "1").strip().lower()
    return raw not in _OFF_VALUES


def _is_gfx938_device(device: torch.device) -> bool:
    if device.type != "cuda" or torch.version.hip is None:
        return False
    arch = torch.cuda.get_device_properties(device).gcnArchName.split(":", 1)[0]
    return arch == "gfx938"


def _resolve_cache_dir() -> Path:
    base = os.environ.get("TORCH_EXTENSIONS_DIR")
    if base:
        return Path(base) / "hcu_dsv41_woa_hip"
    return Path.home() / ".cache" / "torch_extensions" / "hcu_dsv41_woa_hip"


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
    so_path = cache_dir / "dsv41_woa_hip.so"
    lock_path = cache_dir / ".build.lock"

    with lock_path.open("w") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        if not so_path.is_file():
            tmp_so = cache_dir / f".dsv41_woa_hip.{os.getpid()}.so"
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
    lib.hcu_woa_bf16.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int]
    lib.hcu_woa_bf16.restype = ctypes.c_int
    lib.hcu_woa_quantized.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int]
    lib.hcu_woa_quantized.restype = ctypes.c_int
    _CACHED_LIB = lib
    return _CACHED_LIB


def _check_contract(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    max_rows: int,
) -> bool:
    if (
        not _hip_enabled()
        or not isinstance(x, torch.Tensor)
        or not isinstance(weight, torch.Tensor)
        or not isinstance(scale, torch.Tensor)
        or not x.is_cuda
        or x.ndim != 3
        or not (1 <= x.shape[0] <= max_rows)
        or x.shape[1:] != (_GROUPS, _WIDTH)
        or not x.is_contiguous()
        or x.dtype != torch.bfloat16
        or weight.shape != (_GROUPS * _RANK, _WIDTH)
        or weight.dtype != torch.int8
        or not weight.is_contiguous()
        or scale.shape != (_GROUPS * _RANK, 1)
        or scale.dtype != torch.float32
        or not scale.is_contiguous()
        or x.device != weight.device
        or x.device != scale.device
        or not _is_gfx938_device(x.device)
    ):
        return False
    return True


def try_grouped_projection_quantized(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Compute fused WO-A + per-token symmetric INT8 quantization on gfx938."""
    if not _check_contract(x, weight, scale, _MAX_DECODE_QUANT_ROWS):
        return None
    lib = _load_library()
    if lib is None:
        return None

    rows = x.shape[0]
    dev = x.device
    xq = torch.empty((rows * _GROUPS, _WIDTH), dtype=torch.int8, device=dev)
    xs = torch.empty((rows * _GROUPS,), dtype=torch.float32, device=dev)
    zb = torch.empty((rows, _GROUPS, _RANK), dtype=torch.bfloat16, device=dev)
    zq = torch.empty((rows, _GROUPS * _RANK), dtype=torch.int8, device=dev)
    zs = torch.empty((rows, 1), dtype=torch.float32, device=dev)
    stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
    rc = lib.hcu_woa_quantized(
        stream_ptr,
        ctypes.c_void_p(x.data_ptr()),
        ctypes.c_void_p(xq.data_ptr()),
        ctypes.c_void_p(weight.data_ptr()),
        ctypes.c_void_p(xs.data_ptr()),
        ctypes.c_void_p(scale.data_ptr()),
        ctypes.c_void_p(zb.data_ptr()),
        ctypes.c_void_p(zq.data_ptr()),
        ctypes.c_void_p(zs.data_ptr()),
        rows,
    )
    if rc != 0:
        return None
    return zq, zs


def try_grouped_projection(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor | None:
    """Compute WO-A BF16 projection on gfx938 for small decode batches (1..32)."""
    if not _check_contract(x, weight, scale, _MAX_DECODE_BF16_ROWS):
        return None
    lib = _load_library()
    if lib is None:
        return None

    rows = x.shape[0]
    dev = x.device
    xq = torch.empty((rows * _GROUPS, _WIDTH), dtype=torch.int8, device=dev)
    xs = torch.empty((rows * _GROUPS,), dtype=torch.float32, device=dev)
    out = torch.empty((rows, _GROUPS, _RANK), dtype=torch.bfloat16, device=dev)
    stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
    rc = lib.hcu_woa_bf16(
        stream_ptr,
        ctypes.c_void_p(x.data_ptr()),
        ctypes.c_void_p(xq.data_ptr()),
        ctypes.c_void_p(weight.data_ptr()),
        ctypes.c_void_p(xs.data_ptr()),
        ctypes.c_void_p(scale.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        rows,
    )
    if rc != 0:
        return None
    return out


def warmup() -> bool:
    """Eagerly compile and load the native HIP library outside graph capture."""
    if not _hip_enabled() or torch.version.hip is None or not torch.cuda.is_available():
        return False
    return _load_library() is not None


__all__ = [
    "try_grouped_projection",
    "try_grouped_projection_quantized",
    "warmup",
]
