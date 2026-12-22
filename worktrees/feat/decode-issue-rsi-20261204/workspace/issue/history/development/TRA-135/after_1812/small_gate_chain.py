import os
from pathlib import Path
import runpy
import sys
dev=Path(os.environ["DEV"])
sys.path.insert(0,str(dev))
import bench_ab
current=bench_ab.mm
def gate(a,w,sa,sw,kid=None):
    if a.shape[0]<=32 and tuple(w.shape)==(4608,5120):
        y=bench_ab.vendor.try_scaled_mm(a,w,sa,sw)
        assert y is not None
        return y
    return current(a,w,sa,sw,kid)
bench_ab.mm=gate
runpy.run_path(str(dev/"chain.py"),run_name="__main__")
