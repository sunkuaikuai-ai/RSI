# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from sgl_kernel import kvcacheio as K


@contextmanager
def _patch_native_op(name: str):
    op = Mock()
    fake_torch = SimpleNamespace(
        ops=SimpleNamespace(
            sgl_kernel=SimpleNamespace(**{name: SimpleNamespace(default=op)})
        )
    )
    with patch.object(K, "torch", fake_torch):
        yield op


class MlaAotBridgeTests(unittest.TestCase):
    def test_per_layer_keeps_native_arguments_and_block_quota(self):
        src, dst = torch.empty(3, 32), torch.empty(3, 32)
        idx = torch.tensor([1], dtype=torch.int64)
        with _patch_native_op("transfer_kv_per_layer_mla") as op:
            with patch.dict(os.environ, {"SGLANG_HICACHE_BLOCK_QUOTA": "7"}):
                K.transfer_kv_per_layer_mla(src, dst, idx, idx, 32, num_warps_per_block=8)
            op.assert_called_once_with(src, dst, idx, idx, 32, 7, 8)

    def test_all_layer_pointer_tables_use_native_operator(self):
        src = torch.tensor([1024, 2048], dtype=torch.uint64)
        dst = torch.tensor([4096, 8192], dtype=torch.uint64)
        idx = torch.tensor([1], dtype=torch.int64)
        with _patch_native_op("transfer_kv_all_layer_mla") as op:
            K.transfer_kv_all_layer_mla(src, dst, idx, idx, 32, 2, 4, 8)
            op.assert_called_once_with(src, dst, idx, idx, 32, 2, 4, 8)

    def test_page_first_keeps_native_arguments(self):
        src, dst = torch.empty(3, 2, 32), torch.empty(3, 32)
        idx = torch.tensor([1], dtype=torch.int64)
        with _patch_native_op("transfer_kv_per_layer_mla_pf_lf") as op:
            K.transfer_kv_per_layer_mla_pf_lf(src, dst, idx, idx, 1, 32, 64, 4, 8)
            op.assert_called_once_with(src, dst, idx, idx, 1, 32, 64, 4, 8)

    def test_all_layer_lf_pf_keeps_native_arguments(self):
        src = torch.tensor([1024, 2048], dtype=torch.uint64)
        dst = torch.empty(3, 2, 32)
        idx = torch.tensor([1], dtype=torch.int64)
        with _patch_native_op("transfer_kv_all_layer_mla_lf_pf") as op:
            K.transfer_kv_all_layer_mla_lf_pf(src, dst, idx, idx, 32, 64, 2, 4, 8)
            op.assert_called_once_with(src, dst, idx, idx, 32, 64, 2, 4, 8)

    def test_missing_native_op_raises_actionable_error(self):
        src, dst = torch.empty(3, 32), torch.empty(3, 32)
        idx = torch.tensor([1], dtype=torch.int64)
        fake_torch = SimpleNamespace(ops=SimpleNamespace(sgl_kernel=SimpleNamespace()))
        with patch.object(K, "torch", fake_torch):
            with self.assertRaisesRegex(RuntimeError, "requires native AOT ops"):
                K.transfer_kv_per_layer_mla(src, dst, idx, idx, 32)

    def test_empty_transfers_do_not_launch(self):
        x = torch.empty(0)
        idx = torch.empty(0, dtype=torch.int64)
        cases = {
            "transfer_kv_per_layer_mla": (x, x, idx, idx, 32),
            "transfer_kv_per_layer_mla_pf_lf": (x, x, idx, idx, 0, 32, 64),
            "transfer_kv_all_layer_mla": (x, x, idx, idx, 32, 2),
            "transfer_kv_all_layer_mla_lf_pf": (x, x, idx, idx, 32, 64, 2),
        }
        for name, args in cases.items():
            with self.subTest(name=name), _patch_native_op(name) as op:
                getattr(K, name)(*args)
                op.assert_not_called()


@unittest.skipUnless(os.environ.get("HICACHE_TEST_GPU") == "1", "GPU opt-in required")
class MlaAotGpuTests(unittest.TestCase):
    def test_roundtrip_noncontiguous_pages_and_layers(self):
        for size in (32, 40, 656, 17408, 149760):
            for layers in (1, 3):
                for layout in ("page_first", "layer_first"):
                    with self.subTest(size=size, layers=layers, layout=layout):
                        self.roundtrip(size, layers, layout)

    def roundtrip(self, size, layers, layout):
        dev = torch.device("cuda:0")
        src = [torch.arange(7 * size, device=dev).add(13 * l).remainder(251).to(torch.uint8).reshape(7, size) for l in range(layers)]
        dst = [torch.full_like(x, 253) for x in src]
        host = torch.full((7, layers, size), 254, dtype=torch.uint8, pin_memory=True) if layout == "page_first" else [torch.full((7, size), 254, dtype=torch.uint8, pin_memory=True) for _ in src]
        si = torch.tensor([4, 0, 6], dtype=torch.int64, device=dev)
        hi = torch.tensor([1, 5, 2], dtype=torch.int64, device=dev)
        di = torch.tensor([6, 3, 0], dtype=torch.int64, device=dev)
        sp = torch.tensor([x.data_ptr() for x in src], dtype=torch.uint64, device=dev)
        hp = None if layout == "page_first" else torch.tensor([K.get_device_accessible_ptr(x, 0) for x in host], dtype=torch.uint64, device=dev)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            if layout == "page_first":
                K.transfer_kv_all_layer_mla_lf_pf(sp, host, si, hi, size, layers * size, layers)
                for l in range(layers):
                    K.transfer_kv_per_layer_mla_pf_lf(host, dst[l], hi, di, l, size, layers * size)
            else:
                K.transfer_kv_all_layer_mla(sp, hp, si, hi, size, layers)
                for l in range(layers):
                    K.transfer_kv_per_layer_mla(host[l], dst[l], hi, di, size)
            done = torch.cuda.Event()
            done.record()
        done.synchronize()
        for l in range(layers):
            expected_host = torch.full((7, size), 254, dtype=torch.uint8)
            expected_host[[1, 5, 2]] = src[l].cpu()[[4, 0, 6]]
            actual_host = host[:, l] if layout == "page_first" else host[l]
            self.assertTrue(torch.equal(actual_host, expected_host))
            expected_dst = torch.full((7, size), 253, dtype=torch.uint8)
            expected_dst[[6, 3, 0]] = src[l].cpu()[[4, 0, 6]]
            self.assertTrue(torch.equal(dst[l].cpu(), expected_dst))


if __name__ == "__main__":
    unittest.main()
