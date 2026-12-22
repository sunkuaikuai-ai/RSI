"""CPU dispatch and numerical checks for the TRA-114 adapter patch."""

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ["TRITON_INTERPRET"] = "1"
import torch
import triton.language as tl
from triton.runtime.interpreter import InterpreterBuilder, TensorHandle

REPO = Path(os.environ.get("TRA114_ADAPTER_REPO",
                          Path(__file__).resolve().parent.parent / "_lanes/TRA-114/adapter-das"))
MODULE = "hcu_adapter/kernels/mhc_boundary_triton.py"
BASE = "a625e68f65b3170516321d0a6d7059124a37c7a8"
EPS = 1e-6


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def make_inputs(m, *, post=True, collapse=True):
    rand = torch.Generator().manual_seed(114 + m)
    residual = torch.randn(m, 4, 5120, generator=rand).bfloat16()
    fn = torch.randn(24, 20480, generator=rand) / 64
    scale = torch.tensor([1.0, 1.25, 0.75])
    base = torch.randn(24, generator=rand) / 2
    previous = torch.rand(m, 4, generator=rand) if collapse else None
    x = torch.randn(m, 5120, generator=rand).bfloat16() if post else None
    post_in = torch.rand(m, 4, 1, generator=rand) if post else None
    comb_in = torch.randn(m, 4, 4, generator=rand) / 2 if post else None
    return residual, fn, scale, base, previous, x, post_in, comb_in


def reference(args, repeat):
    residual, fn, scale, base, previous, x, post_in, comb_in = args
    updated = residual
    if x is not None:
        mixed = torch.zeros_like(residual, dtype=torch.float32)
        for copy in range(4):
            term = residual[:, copy, None, :].double() * comb_in[:, copy, :, None].double()
            mixed = (mixed.double() + term).float()
        updated = (mixed + x[:, None, :].float() * post_in).bfloat16()
    if previous is None:
        layer = updated[:, 0].clone()
    else:
        accum = torch.zeros_like(updated[:, 0], dtype=torch.float32)
        for copy in range(4):
            accum += updated[:, copy].float() * previous[:, copy, None]
        layer = accum.bfloat16()
    flat = updated.flatten(1).double()
    logits = (flat @ fn.double().T) * (flat.square().mean(1, keepdim=True) + 1e-20).rsqrt()
    pre = (logits[:, :4] * scale[0] + base[:4]).sigmoid() + EPS
    post = 2 * (logits[:, 4:8] * scale[1] + base[4:8]).sigmoid()
    comb = (logits[:, 8:] * scale[2] + base[8:]).reshape(-1, 4, 4).softmax(2) + EPS
    comb = comb / (comb.sum(1, keepdim=True) + EPS)
    for _ in range(repeat - 1):
        comb = comb / (comb.sum(2, keepdim=True) + EPS)
        comb = comb / (comb.sum(1, keepdim=True) + EPS)
    return updated, post.float().unsqueeze(2), comb.float(), layer, pre.float()


class LaunchRecorder:
    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def record(*args, **kwargs):
            self.calls.append((grid, args, kwargs))
        return record


def serving_bf16(original):
    def convert(builder, src, dst, *args):
        if src.dtype.scalar == tl.float32 and dst.scalar == tl.bfloat16:
            bits = torch.tensor(src.data).bfloat16().view(torch.int16).numpy().view("uint16")
            return TensorHandle(bits, tl.bfloat16)
        return original(builder, src, dst, *args)
    return convert


class BoundaryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.candidate = load_module("tra114_candidate", REPO / MODULE)
        tmp = cls.enterClassContext(TemporaryDirectory(dir=REPO))
        base_path = Path(tmp) / "base.py"
        base_path.write_bytes(subprocess.check_output(["git", "-C", str(REPO), "show", f"{BASE}:{MODULE}"]))
        cls.base = load_module("tra114_base", base_path)

    def setUp(self):
        self.enterContext(patch.object(torch.Tensor, "is_cuda", property(lambda _: True)))
        self.enterContext(patch.object(torch.cuda, "get_device_properties",
                                       return_value=SimpleNamespace(gcnArchName="gfx938:sramecc+")))
        # The CPU interpreter truncates some FP32-to-BF16 casts. Mock that
        # conversion with serving round-to-nearest-even for both kernel versions.
        for name in ("cast_impl", "create_fp_to_fp"):
            self.enterContext(patch.object(InterpreterBuilder, name,
                                           serving_bf16(getattr(InterpreterBuilder, name))))

    def test_dispatch_and_shapes(self):
        first, second = LaunchRecorder(), LaunchRecorder()
        cases = ((1, {}, False), (29, {}, False), (30, {}, True),
                 (36, {}, True), (42, {}, True), (43, {}, False), (64, {}, False),
                 (36, {"block_k": 128}, False), (36, {"warps": 2}, False),
                 (36, {"eps": 1e-5}, False))
        with patch.multiple(self.candidate, _boundary_partials=first, _mix_reduce=second):
            for m, kwargs, small in cases:
                with self.subTest(m=m, kwargs=kwargs):
                    args = make_inputs(m, collapse=m != 36)
                    result = self.candidate.boundary(*args, **kwargs)
                    expected = [(m, 4, 5120), (m, 4, 1), (m, 4, 4), (m, 5120), (m, 4)]
                    self.assertEqual([tuple(t.shape) for t in result], expected)
                    self.assertEqual([t.dtype for t in result], [
                        torch.bfloat16, torch.float32, torch.float32, torch.bfloat16, torch.float32])
                    self.assertNotEqual(result[3].data_ptr(), result[0].data_ptr())
                    grid, _, options = first.calls[-1]
                    block_k = kwargs.get("block_k", 64)
                    self.assertEqual(grid, ((m + 15) // 16, 5120 // block_k))
                    self.assertEqual(options["BLOCK_K"], block_k)
                    self.assertEqual(options["num_warps"], kwargs.get("warps", 4))
                    grid, mix_args, options = second.calls[-1]
                    self.assertEqual(grid, (m,))
                    self.assertIs(mix_args[2] is None, small)
                    self.assertEqual(options["num_warps"], 1 if small else 4)
        self.assertEqual(len(first.calls), len(cases))
        self.assertEqual(len(second.calls), len(cases))

    def test_math_against_base_and_reference(self):
        for m, has_post, collapse, repeat in ((30, True, True, 20), (36, True, True, 1),
                                              (42, True, False, 20), (43, False, False, 20)):
            with self.subTest(m=m, post=has_post, collapse=collapse, repeat=repeat):
                args = make_inputs(m, post=has_post, collapse=collapse)
                if not has_post:
                    args[0][0, 0, 0] = -0.0
                out = self.candidate.boundary(*args, repeat=repeat)
                base = self.base.boundary(*args, repeat=repeat)
                expected = reference(args, repeat)
                names = ("updated", "post", "comb", "layer", "pre")
                for name, val, original, ref in zip(names, out, base, expected):
                    with self.subTest(output=name):
                        if val.dtype == torch.bfloat16:
                            torch.testing.assert_close(val.view(torch.int16), original.view(torch.int16))
                            torch.testing.assert_close(val.view(torch.int16), ref.view(torch.int16))
                        else:
                            torch.testing.assert_close(val, original, atol=2e-6, rtol=1e-5)
                            torch.testing.assert_close(val, ref, atol=2e-6, rtol=1e-5)

    def test_sinkhorn_saturated_logits(self):
        m, slices = 36, 80
        mix = torch.zeros(slices, m, 24)
        square = torch.full((slices, m), 20480.0 / slices)
        scale = torch.ones(3)
        base = torch.zeros(24)
        # Three rows prefer the same column and the fourth is uniform.
        base[8:] = torch.tensor([[80.0, -80.0, -80.0, -80.0]] * 3 + [[0.0] * 4]).flatten()

        def run(module, scratch, warps):
            pre, post, comb = torch.empty(m, 4), torch.empty(m, 4), torch.empty(m, 4, 4)
            module._mix_reduce[(m,)](
                mix, square, scratch, scale, base, pre, post, comb, m, 1 / 20480, 1e-20,
                MIX=24, HC=4, NUM_SLICES=slices, SLICES_PAD=128, ITERS=20, EPS=EPS,
                POST_MULT=2.0, num_warps=warps, enable_fp_fusion=False)
            return comb

        combined = run(self.candidate, None, 1)
        original = run(self.base, torch.empty(m, 32), 4)
        torch.testing.assert_close(combined, original, atol=2e-6, rtol=1e-5)
        self.assertTrue(torch.isfinite(combined).all())
        self.assertTrue((combined > 0).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
