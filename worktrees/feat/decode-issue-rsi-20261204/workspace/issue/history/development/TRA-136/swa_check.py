"""Exercise the actual installed ROCm builder with preallocated per-layer buffers."""
import argparse
import collections
from types import SimpleNamespace

import torch
from vllm.models.deepseek_v41.amd.rocm import DeepseekV41ROCMAiterSparseSWAMetadataBuilder as Native
from bench import measure


def make(cls, m, causal):
    b = cls.__new__(cls)
    b.device = torch.device('cuda',0)
    b._max_tokens = 256
    b.pcp_size = 1
    b.is_dspark = True
    b._use_aiter_sparse_mla = False
    b.max_image_tokens = 0
    b.window_size = 128
    b.noncausal_index_width = 134
    b.block_size = 64
    b.decode_threshold = 6
    def array(*shape, dtype=torch.int32):
        return torch.zeros(shape, device='cuda', dtype=dtype)
    b.decode_swa_lens = array(256)
    b.is_valid_token = array(256,dtype=torch.bool)
    b.decode_swa_indices = array(256,1,128)
    b.decode_swa_indices_noncausal = array(256,1,134)
    b.decode_swa_ragged_indices_buffer = array(256*134)
    b.decode_swa_ragged_indptr_buffer = array(257)
    b.token_to_req_indices = array(256)
    b.build_tile_scheduler = lambda n: collections.defaultdict(lambda: None)
    b.no_replay_start = array(256)
    starts = torch.arange(0,m,6,dtype=torch.int32).tolist()+[m]
    qcpu = torch.tensor(starts,dtype=torch.int32)
    mapping = torch.repeat_interleave(torch.arange(len(starts)-1,dtype=torch.int32),qcpu.diff()).cuda()
    n = len(starts)-1
    lens = torch.arange(n,dtype=torch.int32)*13+130
    cam = SimpleNamespace(causal=causal, slot_mapping=torch.arange(m,device='cuda'), num_reqs=n,
        num_actual_tokens=m, max_query_len=min(6,m), query_start_loc_cpu=qcpu, query_start_loc=qcpu.cuda(),
        seq_lens=lens.cuda(), seq_lens_cpu_upper_bound=lens, block_table_tensor=torch.arange(
            n*16,dtype=torch.int32,device='cuda').view(n,16), mm_req_doc_ranges=None,
        token_to_req_indices=lambda _:mapping)
    cam.slot_mapping[1::5]=-1
    return b,cam


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--candidate',action='store_true')
    args=parser.parse_args()
    for m in (5,6,12,18,24,30,48):
        for causal in (True,False):
            base,cm=make(Native,m,causal)
            def run_base(): return base.build(0,cm)
            if args.candidate:
                from hcu_vllm_das.swa_decode import DecodeBuilder
                from hcu_vllm_das.fp4_indexer import Fp4Attention
                cls = Fp4Attention.swa_backend_cls.get_builder_cls()
                assert cls is DecodeBuilder
                b,_=make(cls,m,causal)
                def run(): return b.build(0,cm)
                assert b._hcu_fused_swa is not None
                for offset in (0,64):
                    base.no_replay_start.fill_(offset)
                    b.no_replay_start.fill_(offset)
                    exp,got=run_base(),run()
                    for key in ('is_valid_token','decode_swa_indices','decode_swa_lens','decode_swa_ragged_indptr'):
                        assert torch.equal(getattr(got,key),getattr(exp,key)),(m,causal,key)
                    end=int(exp.decode_swa_ragged_indptr[-1])
                    assert torch.equal(got.decode_swa_ragged_indices[:end],exp.decode_swa_ragged_indices[:end])
                    assert got.decode_swa_ragged_indices.data_ptr()==b.decode_swa_ragged_indices_buffer.data_ptr()
                    assert torch.equal(b.decode_swa_lens,base.decode_swa_lens)
            else: run=run_base
            print('SWA',m,causal,measure([run]),flush=True)
