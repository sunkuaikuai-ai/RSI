"""Check every Target WO-A checkpoint weight/scale on actual grouped projection."""
import json
import torch
from safetensors import safe_open
from checkpoint_seams import MODEL
from wo_probe import prepare
from bench import rand,wo

mapping = json.loads((MODEL/'model.safetensors.index.json').read_text())['weight_map']
torch.manual_seed(136)
stream=torch.cuda.Stream()
with torch.cuda.stream(stream):
    for layer in range(40):
        prefix=f'layers.{layer}.attn.wo_a.'
        tensors=[]
        for name in ('weight','weight_scale'):
            key=prefix+name
            with safe_open(str(MODEL/mapping[key]),framework='pt') as source:
                tensors.append(source.get_tensor(key).cuda())
        w,s=tensors
        assert w.dtype==torch.int8 and w.shape==(8192,4096)
        s=s.float()
        for m in (5,6,12,18,24,30,48):
            x=rand(m,8,4096,bf=True)
            x[0].zero_()
            call=prepare(x,w,s)
            call()
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=stream):
                got=call()
            for _ in range(2):
                x[-1].normal_()
                ref=wo.grouped_projection_quantized(x,w,s)
                before=torch.cuda.memory_stats()['allocation.all.allocated']
                g.replay()
                stream.synchronize()
                assert before==torch.cuda.memory_stats()['allocation.all.allocated']
                for a,b in zip(ref,got,strict=True):
                    assert torch.equal(a,b),(layer,m,(a!=b).sum().item())
        print('WO-A exact + graph 7 buckets x2 layer',layer,flush=True)
