"""Test vendor GateUp across small M against the phase2-base INT8/scale oracle."""
import os
from pathlib import Path
import runpy
import sys

dev=Path(os.environ["DEV"])
sys.path.insert(0,str(dev))
import bench_ab
original=bench_ab.hip.try_hip_scaled_mm
def prefer_vendor(a,w,sa,sw,*args,**kwargs):
    if w.shape==(4608,5120):
        return None
    return original(a,w,sa,sw,*args,**kwargs)
bench_ab.hip.try_hip_scaled_mm=prefer_vendor
runpy.run_path(str(dev/"l1_tail.py"), run_name="__main__")
