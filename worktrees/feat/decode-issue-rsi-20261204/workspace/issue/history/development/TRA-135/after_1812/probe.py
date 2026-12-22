"""Use the original chain harness, independently selecting GEMM and router implementations."""
import importlib.util
import os
from pathlib import Path
import runpy
import sys

dev = Path(os.environ["DEV"])
sys.path.insert(0, str(dev))
import bench_ab

def base_module(name):
    path = Path(os.environ["LANE"]) / "ext_cache/adapter_base" / (name + ".py")
    spec = importlib.util.spec_from_file_location("ablation_base_" + name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module

if os.environ["GEMM"] == "base":
    bench_ab.hip = base_module("int8_hip_gemm")
if os.environ["GEMM"] in ("native_up", "native_down"):
    candidate = bench_ab.mm
    def mixed(a, w, sa, sw, kid=None):
        native = (w.shape[0] == 4608) == (os.environ["GEMM"] == "native_up")
        if a.shape[0] != 48 or native:
            return candidate(a, w, sa, sw, kid)
        result = bench_ab.vendor.try_scaled_mm(a, w, sa, sw)
        assert result is not None
        return result
    bench_ab.mm = mixed
if os.environ["ROUTER"] == "base":
    bench_ab.project = base_module("router_stagger_triton").project
import bench_ipc
print(f"providers choice={os.environ['GEMM']} gemm={bench_ab.hip.__file__} router={bench_ab.project.__module__} ipc={bench_ipc.deep_ep.deep_ep_cpp.__file__}", flush=True)
driver = os.environ.get("CHAIN_DRIVER") or (Path(os.environ["LANE"]) / "ext_cache/chain_1812_dispatch.py" if "dispatch" in sys.argv else dev / "chain.py")
runpy.run_path(str(driver), run_name="__main__")
