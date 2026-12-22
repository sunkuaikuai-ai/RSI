"""Run with Python in the 1218 HCU container. Each invocation has an empty cache."""
import json, os, subprocess, sys, tempfile, shutil, traceback
from pathlib import Path
root = Path(sys.argv[1]).resolve()
root.mkdir()
os.environ['TILELANG_CACHE_DIR'] = tempfile.mkdtemp(prefix='tl-')
os.environ['TILELANG_TMP_DIR'] = tempfile.mkdtemp(prefix='tl-build-')
os.environ['TILELANG_DISABLE_CACHE'] = '1'
import torch
import tilelang
from aiter.ops.tilelang.mhc.pre_big_fuse_kernel import pre_big_fuse_tilelang
print(tilelang.__file__, torch.cuda.get_device_properties(0), os.environ['TILELANG_CACHE_DIR'])
real = subprocess.Popen
count = 0
class Capture(real):
    def __init__(self, cmd, *args, **kwargs):
        global count
        self.ident = None
        if isinstance(cmd, (tuple, list)) and any(str(x).startswith('--offload-arch=') for x in cmd):
            for f in cmd:
                if str(f).endswith(('.cc','.cpp','.hip')) and Path(f).is_file():
                    count += 1
                    self.ident = f'{count}-rows{rows}'
                    dest = root / (self.ident + Path(f).suffix)
                    shutil.copyfile(f, dest)
                    (root / (self.ident + '.json')).write_text(json.dumps(cmd))
                    print(self.ident, cmd, flush=True)
        super().__init__(cmd, *args, **kwargs)
    def communicate(self, *args, **kwargs):
        a,b = super().communicate(*args, **kwargs)
        if self.ident:
            (root / (self.ident + '.diagnostic')).write_text(str(self.returncode)+'\n'+
                ''.join(x.decode(errors='replace') if isinstance(x,bytes) else x or '' for x in (a,b)))
        return a,b
subprocess.Popen = Capture
torch.manual_seed(1219)
def case(n):
    h, eps = 5120, 1e-6
    split = 32 if n <= 64 else 1
    def rand(*shape):
        return torch.randn(*shape, device='cuda')
    res = rand(n, 4, h).bfloat16()
    mul = rand(split, n, 24)/split**.5
    sq = torch.rand(split, n, device='cuda')*h*8/split
    scale, base = rand(3)*.3, rand(24)*.3
    post, comb, y = rand(n,4), rand(n,16), rand(n,h).bfloat16()
    pre_big_fuse_tilelang(mul,sq,scale,base,res,post,comb,y,h,eps,eps,eps,2.,20,split,4)
    torch.cuda.synchronize()
    mix = mul.sum(0) * (sq.sum(0)/(4*h) + eps).rsqrt()[:,None]
    pre = (mix[:,:4]*scale[0]+base[:4]).sigmoid()+eps
    p = (mix[:,4:8]*scale[1]+base[4:8]).sigmoid()*2
    c = (mix[:,8:]*scale[2]+base[8:]).view(-1,4,4).softmax(-1)+eps
    c /= c.sum(-2,keepdim=True)+eps
    for _ in range(19):
        c /= c.sum(-1,keepdim=True)+eps
        c /= c.sum(-2,keepdim=True)+eps
    layer = (res.float()*pre[:,:,None]).sum(1).bfloat16()
    for name,got,ref in [('post',post,p),('comb',comb,c.flatten(1)),('layer',y,layer)]:
        a,b = got.float(),ref.float()
        diff = (a-b).square().sum()/(a.square().sum()+b.square().sum())
        print(n,split,name,'calc_diff',diff.item(),'max_abs',(a-b).abs().max().item(),flush=True)
        assert torch.isfinite(a).all() and diff < 5e-5
        if name != 'layer':
            torch.testing.assert_close(a,b,atol=1e-5,rtol=1e-5)
fail = 0
for rows in (64,65,4096):
    try:
        case(rows)
    except Exception:
        traceback.print_exc()
        fail += 1
print('compiler invocations',count,'failures',fail)
assert count >= 2 and not fail
