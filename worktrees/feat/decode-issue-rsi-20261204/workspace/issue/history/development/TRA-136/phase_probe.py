"""Build a diagnostic copy of each single-launch candidate and expose per-CTA elapsed cycles."""
import argparse
import ctypes
import os
from pathlib import Path
from statistics import median

out = Path(__file__).resolve().parent

def instrument(name, source, signature, entry, captures, end):
    text = source.read_text()
    i = text.index(signature)
    text = text[:i]+text[i:].replace(signature,signature[:-1]+', unsigned long long* stamps)',1)
    i = text.index(entry,i)
    text = text[:i]+text[i:].replace(entry,entry+'\n    if (!threadIdx.x) stamps[blockIdx.x*8]=clock64();\n',1)
    i += len(entry)+1
    for j,anchor in enumerate(captures,1):
        i = text.index(anchor,i) + len(anchor)
        stamp = f'\n    if (!threadIdx.x) stamps[blockIdx.x*8+{j}]=clock64();\n'
        text = text[:i]+stamp+text[i:]
        i += len(stamp)
    i=text.index(end,i)
    text=text[:i]+f'    __syncthreads();\n    if (!threadIdx.x) stamps[blockIdx.x*8+{len(captures)+1}]=clock64();\n'+text[i:]
    (out/(name+'.cu')).write_text(text)

def generate():
    instrument('mhc_cycles',out/'mhc_coop_fixed.cu','float norm_eps, int iters)', '{',
        ['if (m_base + M_CAP < M) __syncthreads();\n    }','cooperative_groups::this_grid().sync();'],
        '}\n\nextern "C"')
    instrument('wo_cycles',out/'wo_scoped.cu','int8_t* zq, float* zs, int m)', '{',
        ['__syncthreads();\n    }','cooperative_groups::this_grid().sync();',
         'woa_scoped_k<MT>(aq, w, as, sw, tmp, m, 8, 1024, 4096);',
         'cooperative_groups::this_grid().sync();'], '}\n\nextern "C"')

def run():
    import torch
    import mhc_probe, wo_probe
    from bench import mhc_call, wo_call
    torch.manual_seed(136)
    for op, name, grid, count, labels in [(mhc_probe,'mhc_cycles',64,4,['stage1','grid','stage2']),
            (wo_probe,'wo_cycles',128,6,['input_quant','grid1','gemm','grid2','output_quant'])]:
        counters=torch.empty(grid,8,device='cuda',dtype=torch.int64)
        original=op.execute
        def launch(unused,args):
            original(name,args+[ctypes.c_void_p(counters.data_ptr())])
        op.execute=launch
        call=mhc_call(24,True,True) if grid==64 else wo_call(24,True)
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            buf=torch.ones(64<<20,dtype=torch.float32,device='cuda')
            call()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                owned=call()
            samples=[]
            for _ in range(31):
                buf.add_(1.)
                graph.replay()
                samples.append(counters.cpu()[:,:count].clone())
            med=torch.stack(samples).median(dim=0).values
            for i,label in enumerate(labels):
                delta=torch.stack([(s[:,i+1]-s[:,i]) for s in samples]).median(dim=0).values
                print(name,label,'per_CTA_median_cycles',int(delta.median()),'max',int(delta.max()),flush=True)
        op.execute=original

if __name__=='__main__':
    import sys
    generate() if '--generate' in sys.argv else run()
