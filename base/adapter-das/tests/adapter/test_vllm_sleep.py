# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise sleep bookkeeping with a CPU double for ROCm VMM and DMA."""

from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest

pytest.importorskip("vllm")

from vllm.distributed.device_communicators import cuda_wrapper

# This file tests Python sleep bookkeeping, with VMM and DMA doubles below.
# Core constructs its runtime wrapper while importing cumem; keep that import
# inside the same CPU boundary without changing the production HIP resolver.
# cumem retains this runtime double in this fresh, per-file pytest process;
# the official constructor is restored immediately after import. Runtime ABI
# admission is covered separately by test_vllm_runtime_abi and real serving.
_runtime_constructor = cuda_wrapper.CudaRTLibrary
with patch.object(cuda_wrapper, "CudaRTLibrary", return_value=NS()):
    from vllm.device_allocator import cumem, get_mem_allocator_instance

from hcu_adapter.bridges import vllm_sleep as bridge


def test_import_restores_official_runtime_constructor():
    assert cuda_wrapper.CudaRTLibrary is _runtime_constructor


class RocmMemory:
    def __init__(self):
        self.values = {}
        self.events = []
        self.failed_copy = None

    def register(self, allocator, ptr, tag, value):
        allocator.current_tag = tag
        allocator.python_malloc_callback((0, 1, ptr, [(ptr, 1)]))
        self.values[ptr] = value

    def unmap(self, handle):
        ptr = handle[2]
        self.events.append(("unmap", ptr))
        del self.values[ptr]

    def map(self, handle):
        ptr = handle[2]
        self.events.append(("map", ptr))
        assert ptr not in self.values
        self.values[ptr] = 0xA5

    def run(self, device, ptr, size, backup, *, to_host=False):
        operation = "save" if to_host else "restore"
        self.events.append((operation, ptr))
        if self.failed_copy == (operation, ptr):
            raise RuntimeError(f"{operation} failed")
        if to_host:
            backup[0] = self.values[ptr]
        else:
            assert ptr in self.values
            self.values[ptr] = int(backup[0]) if backup is not None else 0


@pytest.fixture
def sleep_config(monkeypatch):
    monkeypatch.setattr(cumem, "PIN_MEMORY", True)
    monkeypatch.setattr(cumem, "cumem_available", True)
    monkeypatch.setattr(cumem.current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(cumem.current_platform, "is_cuda_alike", lambda: True)
    monkeypatch.setattr(bridge, "detect_hcu", lambda: NS(detected=True))
    monkeypatch.setattr(bridge, "version", lambda _: "0.33.0+test")
    names = ("__init__", "sleep", "wake_up", "discard", "_python_free_callback")
    for name in names:
        monkeypatch.setattr(
            cumem.CuMemAllocator, name, getattr(cumem.CuMemAllocator, name)
        )
    monkeypatch.setattr(
        cumem.CuMemAllocator, "_hcu_sleep_installed", False, raising=False
    )
    monkeypatch.setattr(cumem.CuMemAllocator, "instance", None)
    monkeypatch.delattr(cumem.CuMemAllocator, "_wake_up_rocm", raising=False)
    return NS(model_config=NS(enable_sleep_mode=True))


@pytest.fixture
def rocm_allocator(monkeypatch, sleep_config):
    memory = RocmMemory()
    monkeypatch.setattr(bridge, "_Transfer", lambda: memory)
    assert bridge.install(sleep_config)
    monkeypatch.setattr(cumem, "create_and_map", memory.map)
    monkeypatch.setattr(cumem, "unmap_and_release", memory.unmap)
    monkeypatch.setattr(cumem.torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(cumem.torch.accelerator, "synchronize", lambda *_: None)
    return cumem.CuMemAllocator(), memory


@pytest.mark.parametrize("disabled", ["sleep mode", "non-HCU", "v0.32", "pin memory"])
def test_install_leaves_core_untouched_outside_its_scope(
    monkeypatch, sleep_config, disabled
):
    cls = cumem.CuMemAllocator
    original_sleep, original_wake = cls.sleep, cls.wake_up
    if disabled == "sleep mode":
        sleep_config.model_config.enable_sleep_mode = False
    elif disabled == "non-HCU":
        monkeypatch.setattr(bridge, "detect_hcu", lambda: NS(detected=False))
    elif disabled == "v0.32":
        monkeypatch.setattr(bridge, "version", lambda _: "0.32.0+test")
    else:
        monkeypatch.setattr(cumem, "PIN_MEMORY", False)

    assert bridge.install(sleep_config) is False
    assert (cls.sleep, cls.wake_up) == (original_sleep, original_wake)


def test_install_preserves_core_owned_fix(monkeypatch, sleep_config):
    cls = cumem.CuMemAllocator
    original_sleep, original_wake = cls.sleep, cls.wake_up
    monkeypatch.setattr(cls, "_wake_up_rocm", lambda *_: None, raising=False)

    assert bridge.install(sleep_config) is False
    assert (cls.sleep, cls.wake_up) == (original_sleep, original_wake)


def test_install_rejects_existing_unpatched_singleton(sleep_config):
    cls = cumem.CuMemAllocator
    original_sleep, original_wake = cls.sleep, cls.wake_up
    allocator = get_mem_allocator_instance()
    callback = allocator.python_free_callback

    with pytest.raises(
        bridge.VllmCompatibilityError, match="before allocator construction"
    ):
        bridge.install(sleep_config)

    assert get_mem_allocator_instance() is allocator
    assert allocator.python_free_callback is callback
    assert (cls.sleep, cls.wake_up) == (original_sleep, original_wake)


def test_install_is_idempotent_and_keeps_official_getters(monkeypatch, sleep_config):
    cls = cumem.CuMemAllocator
    cached_getter = cls.get_instance
    monkeypatch.setattr(bridge, "_Transfer", RocmMemory)

    assert bridge.install(sleep_config) is True
    allocator = get_mem_allocator_instance()
    callback = allocator.python_free_callback
    installed_sleep, installed_wake = cls.sleep, cls.wake_up
    assert bridge.install(sleep_config) is False

    assert cumem.CuMemAllocator is cls
    assert get_mem_allocator_instance() is cached_getter() is allocator
    assert allocator.python_free_callback is callback
    assert callback.__func__ is cls._python_free_callback
    assert (cls.sleep, cls.wake_up) == (installed_sleep, installed_wake)


def test_sleep_saves_every_backup_before_releasing_any_mapping(rocm_allocator):
    allocator, memory = rocm_allocator
    memory.register(allocator, 10, "kv_cache", 11)
    memory.register(allocator, 20, "weights", 22)
    memory.register(allocator, 30, "weights", 33)

    allocator.sleep("weights")

    assert memory.events == [
        ("save", 20),
        ("save", 30),
        ("unmap", 10),
        ("unmap", 20),
        ("unmap", 30),
    ]
    assert memory.values == {}
    memory.events.clear()

    allocator.wake_up()

    assert memory.events == [
        ("map", 10),
        ("map", 20),
        ("map", 30),
        ("restore", 10),
        ("restore", 20),
        ("restore", 30),
    ]
    assert memory.values == {10: 0, 20: 22, 30: 33}


def test_failed_backup_leaves_allocations_mapped_and_can_be_discarded(rocm_allocator):
    allocator, memory = rocm_allocator
    memory.register(allocator, 20, "weights", 22)
    memory.register(allocator, 30, "weights", 33)
    memory.failed_copy = ("save", 30)

    with pytest.raises(RuntimeError, match="save failed"):
        allocator.sleep("weights")

    assert memory.values == {20: 22, 30: 33}
    assert all(
        data.cpu_backup_tensor is None for data in allocator.pointer_to_data.values()
    )
    allocator.discard("weights")
    allocator.wake_up()
    assert memory.values == {20: 0, 30: 0}


def test_failed_restore_retries_only_unfinished_copy(rocm_allocator):
    allocator, memory = rocm_allocator
    memory.register(allocator, 20, "weights", 22)
    memory.register(allocator, 30, "weights", 33)
    memory.register(allocator, 40, "kv_cache", 44)
    allocator.sleep("weights")
    memory.failed_copy = ("restore", 30)

    with pytest.raises(RuntimeError, match="restore failed"):
        allocator.wake_up(["weights"])

    assert memory.values == {20: 22, 30: 0xA5}
    memory.events.clear()
    with pytest.raises(RuntimeError, match="unfinished tags"):
        allocator.wake_up(["kv_cache"])
    with pytest.raises(RuntimeError, match="restoration before sleeping"):
        allocator.sleep("weights")
    with pytest.raises(RuntimeError, match="restoration before sleeping or discarding"):
        allocator.discard("weights")
    assert memory.events == []
    memory.failed_copy = None

    allocator.wake_up(["weights"])

    assert memory.events == [("restore", 30)]
    assert memory.values == {20: 22, 30: 33}


def test_free_releases_mapping_awaiting_restore(rocm_allocator):
    allocator, memory = rocm_allocator
    memory.register(allocator, 20, "weights", 22)
    memory.register(allocator, 40, "kv_cache", 44)
    allocator.sleep("weights")
    memory.failed_copy = ("restore", 20)
    with pytest.raises(RuntimeError, match="restore failed"):
        allocator.wake_up(["weights"])

    # The native free callback must get the mapped region's original handles.
    handle = allocator.python_free_callback(20)
    assert handle == (0, 1, 20, [(20, 1)])
    memory.unmap(handle)
    allocator.wake_up(["kv_cache"])

    assert set(allocator.pointer_to_data) == {40}
    assert memory.values == {40: 0}
