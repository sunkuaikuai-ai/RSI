# SPDX-License-Identifier: Apache-2.0
"""CPU-only check of the real Triton kernels with a surrogate LightOp ABI."""
import json
import os
from pathlib import Path
import runpy
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch


def main():
    if os.environ.get('TRITON_INTERPRET') != '1' or not __debug__:
        raise RuntimeError('Run with TRITON_INTERPRET=1 and assertions enabled')
    import torch
    import triton

    root = Path(__file__).resolve().parent
    base = Path(json.loads((root / 'manifest.json').read_text())['baseline']['worktree'])
    # Load sparse kernels without running the full Adapter package initializer.
    package = ModuleType('lane_kernels')
    package.__path__ = [str(root / 'adapter-das/hcu_adapter/kernels'),
                        str(base / 'adapter-das/hcu_adapter/kernels')]
    sys.modules['lane_kernels'] = package
    import lane_kernels.indexer_topk_lightop as native
    import lane_kernels.indexer_prefill_wide_topk_triton as wide
    from lane_kernels.indexer_topk_post_triton import _indexer_topk_post

    assert Path(wide.__file__).resolve().is_relative_to(root)
    assert Path(native.__file__).resolve().is_relative_to(root)
    reference = runpy.run_path(str(root / 'adapter-das/tests/test_wide_prefill_topk_cpu.py'))
    torch.set_num_threads(1)
    torch.manual_seed(169)
    print('CPU Triton interpreter', triton.__version__, 'torch', torch.__version__,
          'LightOp replaced by ordered FP32-key selection')

    def ragged(scores, lengths, *, out_indices, out_offsets):
        assert scores.shape == (rows, (width + 3) // 4 * 4)
        assert out_indices.shape == (rows, 512) and not out_offsets.any()
        out_indices.fill_(-1)
        for r, n in enumerate(lengths.tolist()):
            prefix = scores[r, :n]
            assert not prefix.isnan().any()
            bits = prefix.view(torch.int32).long()
            keys = torch.where(bits < 0, ~bits, bits | 0x80000000)
            # Lower column wins a tie. Reverse the result to stress unspecified ordering.
            ids = keys.argsort(descending=True, stable=True)[:512].flip(0)
            out_indices[r, :len(ids)] = ids

    def finish(values, indices, starts, ends, k, width):
        out = torch.empty_like(indices, dtype=torch.int32)
        _indexer_topk_post[(len(values),)](values, indices, starts, ends, out, k)
        return out

    device = SimpleNamespace(multi_processor_count=64)
    sys.modules['lightop.fuse_topk_transform'] = SimpleNamespace(topk_transform_ragged_v2=ragged)
    rows, width = 16, 32773
    lengths = torch.tensor([0, 1, 511, 512, 513, 8192, 3073, 2048, width, width - 7,
                            4096, 4096, 4096, width + 19, 500, 600], dtype=torch.int32)
    starts = torch.zeros_like(lengths)
    starts[-3:] = 97
    data = torch.randn(rows, width + 9)[:, 3:3 + width]
    data[5].round_()
    data[6].fill_(float('-inf'))
    data[7, :1500] = float('nan')
    data[8, ::3] = 30.
    data[9, ::83] = float('inf')
    data[9].view(torch.int32)[::37] = -4194303
    for r, count in enumerate((0, 200, 600), 10):
        data[r].fill_(-2.)
        data[r, :300] = 1.
        data[r, 300:1300] = -0.
        data[r, 1900:1900 + count] = 0.
    data[13].fill_(-1.)
    data[13, 200:300:2] = -0.
    data[13, 201:301:2] = 0.
    data[13].view(torch.int32)[400:405] = torch.tensor([1, -2147483647, 0x7f7fffff, 0x7f800000, -4194303])
    cols = torch.arange(width)[None, :]
    data.masked_fill_(cols < starts[:, None], -float('inf'))
    with patch.object(native, '_validate_candidates_inputs', return_value=True), \
            patch.object(native, '_supported_device', return_value=True), \
            patch.object(torch.cuda, 'get_device_properties', return_value=device), \
            patch.object(wide, 'finish_topk', side_effect=finish):
        for bounded in (True, False):
            ref = data.masked_fill(cols >= lengths[:, None], -float('inf')) if bounded else data
            scores = data.masked_fill(cols >= lengths[:, None], float('nan')) if bounded else data
            expected = torch.tensor([reference['_mbtopk_reference'](row, start, end)
                                     for row, start, end in zip(ref.tolist(), starts.tolist(), lengths.tolist())])
            storage = torch.full((rows, 516), -99, dtype=torch.int32)
            out = storage[:, 2:514]
            assert wide.select_wide_prefill_topk(scores, starts, lengths, out, bounded=bounded)
            torch.testing.assert_close(out.long(), expected, rtol=0, atol=0)
            assert (storage[:, :2] == -99).all() and (storage[:, 514:] == -99).all()
            print(f'bounded={bounded}  {rows} rows x 512 IDs matched, output padding intact')


if __name__ == '__main__':
    main()
