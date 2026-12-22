"""Run the repository's independent reference check through the public FlashMLA wrapper."""
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path('flashmla/tests').resolve()))
from test_flash_mla_sparse_decoding import test_flash_mla, RawTestParam

torch.set_default_dtype(torch.bfloat16)
torch.set_default_device('cuda:0')
torch.cuda.set_device(0)
torch.set_float32_matmul_precision('high')
for bs in (2,3,4,5,8):
    p = RawTestParam(bs, 64, 6, 1, 8192, True, 128, extra_s_k=8192,
                     extra_topk=512, have_topk_length=True, have_extra_topk_length=True,
                     block_size=64, extra_block_size=64, d_qk=512, d_v=512,
                     num_runs=0, check_correctness=True, seed=134+bs).to_test_param()
    assert test_flash_mla(p).is_correct, bs
    print('FlashMLA reference PASS', bs, flush=True)
