"""Oracle extensions are immutable copies from build.sh on the clean phase2-base."""
import argparse
import importlib.util
import os
from pathlib import Path
import torch
from bench import capture, flash_args, fm, index_layer, op, select_topk, I


def oracle(repo):
    so = next(Path('build_'+repo).glob('_tra134*.so'))
    name = so.name.split('.')[0]
    spec = importlib.util.spec_from_file_location('oracle.'+name, so)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def base_adapter(module):
    path = Path("verify_base/adapter-das/hcu_adapter/kernels") / (module + ".py")
    spec = importlib.util.spec_from_file_location("hcu_adapter.kernels.tra134_base_" + module, path)
    mod = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def same(x, y):
    assert x.shape == y.shape and x.dtype == y.dtype
    if x.dtype in (torch.float32, torch.bfloat16):
        kind = torch.int32 if x.dtype == torch.float32 else torch.int16
        bits = torch.iinfo(kind).bits
        def rank(t):
            v = t.contiguous().view(kind).long()
            return torch.where(v < 0, -(1 << (bits-1)) - v, v)
        assert torch.equal(torch.isfinite(x), torch.isfinite(y))
        assert torch.equal(torch.isnan(x), torch.isnan(y))
        mask = torch.isfinite(x)
        assert torch.equal(x[~mask].contiguous().view(kind),y[~mask].contiguous().view(kind))
        return int((rank(x)-rank(y)).abs().masked_fill(~mask,0).max())
    assert torch.equal(x,y)
    return 0


def check_a():
    ref = oracle('flashmla')
    for bs in (2,3,4,5,8):
        for mode in ('broadcast','shared','shared-tail','partial','disjoint','flat','optional','forced-split'):
            os.environ.pop('FLASH_MLA_FP8_FIXED_SPLITS', None)
            if mode == 'forced-split':
                os.environ['FLASH_MLA_FP8_FIXED_SPLITS'] = '3'
            a = flash_args(bs, .5 if mode=='partial' else 0., pages=2048 if mode=='partial' else 128)
            if mode == 'optional':
                a[3] = a[9] = a[4] = None
            if mode in ('broadcast','shared','shared-tail'):
                for k in (2,8):
                    v = a[k][:,:1].expand_as(a[k])
                    a[k] = v if mode=='broadcast' else v.contiguous()
            if mode == 'flat':
                for k in (0,2,8):
                    a[k]=a[k].reshape(bs*6,1,*a[k].shape[2:])
                for k in (3,9):
                    a[k]=a[k].repeat_interleave(6)
            os.environ['FLASH_MLA_SQ6_SHARED_KV']='1'
            g, stream, actual = capture(lambda: fm.sparse_decode_fwd(*a))
            worst = [0,0]
            for replay in range(3):
                if replay:
                    a[0].normal_()
                    for idx, lim, width in ((2,3,128),(8,9,512)):
                        if mode=='broadcast':
                            v=a[idx][:,0]
                        else:
                            v=a[idx]
                        v[...,::17]=-1
                        v[...,1::19]=v[...,0:1]
                        lengths=[0,1,63,64,65,width-1,width]
                        if a[lim] is None:
                            continue
                        a[lim].copy_(torch.tensor([lengths[(j+replay)%7] for j in range(len(a[lim]))], **I))
                    if mode=='shared-tail':
                        a[8][:,1,7] = 23
                expected = ref.sparse_decode_fwd(*a)
                os.environ['FLASH_MLA_SQ6_SHARED_KV']='0'
                fallback = fm.sparse_decode_fwd(*a)
                assert all(same(x,y)==0 for x,y in zip(expected[:2],fallback[:2]))
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    g.replay()
                stream.synchronize()
                diff=[same(x,y) for x,y in zip(expected[:2],actual[:2])]
                worst=list(map(max,zip(worst,diff)))
                assert max(diff)<=1, (bs,mode,replay,diff)
            print('A',bs,mode,'out/lse max ULP',worst,flush=True)


def check_b():
    base=oracle('lightop')
    assert hasattr(op,'try_indexer_topk512')
    base_stage = base_adapter('fp4_staging_triton').stage_decode_pages
    base_topk = base_adapter('indexer_topk_lightop').select_topk
    def stock_selector(*args,**kwargs):
        os.environ['LIGHTOP_INDEXER_RAW_TOPK512']='0'
        from unittest.mock import patch
        import importlib
        native_api = importlib.import_module('lightop.fuse_topk_transform')
        try:
            with patch.object(native_api, 'op', base):
                return base_topk(*args,**kwargs)
        finally:
            os.environ['LIGHTOP_INDEXER_RAW_TOPK512']='1'
    for bs in (2,3,4,5,8):
        for width,records in ((4097,32),(131072,64)):
            run,lens=index_layer(bs,width,records)
            g,stream,actual=capture(run)
            peak = 0
            for r in range(3):
                if r:
                    limits=[0,1,63,64,65,511,512,513,3072,3073,width-1,width]
                    vals=torch.tensor([limits[(i+r)%len(limits)] for i in range(len(lens))], **I)
                    # Staging takes the longest row in each request.
                    lens.copy_(vals.view(-1,6).sort(1).values.flatten())
                s,idx=run(base,stock_selector,base_stage)
                sref=s.clone()
                from unittest.mock import patch
                switches = dict(LIGHTOP_FP4_REQUEST_GRID='0', LIGHTOP_FP4_PACKED_REDUCE='0',
                                LIGHTOP_FP4_WORD_STAGE='0', LIGHTOP_INDEXER_RAW_TOPK512='0')
                with patch.dict(os.environ, switches):
                    off_scores, off_ids = run()
                mask=torch.arange(width,device='cuda')[None,:]<lens[:,None]
                assert torch.equal(sref[mask].view(torch.int32), off_scores[mask].view(torch.int32))
                assert torch.equal(idx, off_ids)
                # Poison live positions to catch a missing write in replay.
                actual[0].fill_(-9876.)
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    g.replay()
                stream.synchronize()
                ulp=same(sref[mask],actual[0][mask])
                peak = max(peak, ulp)
                assert ulp<=1 and torch.equal(actual[1],idx), (bs,width,r,ulp,int((actual[1]!=idx).sum()))
                assert (actual[0][~mask]==-9876.).all()
            print('B',bs,width,records,'3 replays; max logits ULP', peak, 'token mismatches 0; switches off bit-exact',flush=True)
        width=8193
        x=torch.zeros((bs*6,width),device='cuda')
        x[:,1::4]=-0.
        x[:,::37]=float('nan')
        x[:,::73]=-float('inf')
        x[:,::41]=float('inf')
        x[:,::29]=torch.finfo(x.dtype).tiny
        ends=torch.full((bs*6,),width,**I)
        starts=torch.arange(bs*6,**I)
        y=stock_selector(x,starts,ends,512,valid_lengths=ends)
        z=select_topk(x,starts,ends,512,valid_lengths=ends)
        assert torch.equal(y,z), 'ties/nonfinite'
        print('B',bs,'signed-zero/NaN/inf cutoff ties PASS',flush=True)


if __name__=='__main__':
    torch.manual_seed(134)
    arg=argparse.ArgumentParser()
    arg.add_argument('track',choices=['A','B'])
    (check_a if arg.parse_args().track=='A' else check_b)()
