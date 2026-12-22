import json,torch,subprocess,ctypes,tempfile
from pathlib import Path
from ctypes import c_int,c_void_p
root=Path('candidate')
include='-I'+str(Path('overlay.path').read_text().strip())+'/tilelang/src'
with tempfile.TemporaryDirectory() as td:
    for f in sorted(root.glob('*.json')):
        cmd=json.loads(f.read_text())
        cmd[cmd.index('-o')+1]=td+'/test.hsaco'
        cmd[-1]=str(f.with_suffix('.cc'))
        cmd[cmd.index('--offload-arch=gfx936')]='--offload-arch=gfx938'
        cmd=[include if x.startswith('-I') and x.endswith('/src') else x for x in cmd]
        print(cmd,flush=True)
        subprocess.run(cmd,check=True)
        print('cross-compile PASS',f)
    for arch in ['gfx938','gfx936']:
        cmd=['aicc','-O3','--offload-arch='+arch,'-std=c++17',include,'-fPIC','--shared','vector.cpp','-o',td+'/vector.so']
        print(cmd,flush=True)
        subprocess.run(cmd,check=True)
    lib=ctypes.CDLL(td+'/vector.so')
    lib.launch.argtypes=[c_int,c_void_p,c_void_p,c_int]
    # Exercise ties on even/odd BF16 mantissas, signed zeros, normal and subnormal values.
    x=torch.arange(65536,dtype=torch.int64).view(-1,1)*65536+torch.tensor([0,1,0x7fff,0x8000,0x8001,0xffff])
    x[(x & 0x7f800000)==0x7f800000]=0
    x=x.flatten()[torch.randperm(x.numel(),generator=torch.Generator().manual_seed(1219))]
    ref=((x+0x7fff+((x>>16)&1))>>16).to(torch.int16)
    x=x.to(torch.int32).view(torch.float32).cuda()
    for lanes in (2,4,8):
        y=torch.empty_like(x,dtype=torch.int16)
        assert lib.launch(lanes,x.data_ptr(),y.data_ptr(),x.numel())==0
        bad=(ref!=y.cpu())
        print(lanes,x.numel(),'mismatched',int(bad.sum()),flush=True)
        assert not bad.any()
