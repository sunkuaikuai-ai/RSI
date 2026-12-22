"""Insert the existing packed gate+quant prototype into the otherwise identical link benchmark."""
from pathlib import Path
import sys
source,out=map(Path,sys.argv[1:])
s=source.read_text()
marker="    def layer(layer_idx,mode):"
assert s.count(marker)==1
s=s.replace(marker,'''    from fusion import fused, pack
    uw=torch.stack([pack(w,9) for w in uw])
    su=pack(su,9)

'''+marker)
marker='''            up=mm(a,uw[i],sa,su)
            q,scale=fuse_silu_mul_clamp_quant(up,10.)'''
assert s.count(marker)==1
s=s.replace(marker,'            q,scale=fused(a,uw[i],sa,su,9)')
out.write_text(s)
