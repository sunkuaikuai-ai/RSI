"""Exercise the installed vLLM scaled-mm custom op on the frozen chain workload."""
import os
from pathlib import Path
import runpy
import sys
from importlib import import_module
dev=Path(os.environ["DEV"])
sys.path.insert(0,str(dev))
import bench_ab
from hcu_adapter.bridges import vllm_scaled_mm
from hcu_vllm_das.moe import ct_w4a8_overlap
from bench_ipc import deep_ep

bench_ab.torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
vllm_scaled_mm.install()
backend=import_module("vllm.model_executor.kernels.linear.scaled_mm.triton")
assert getattr(backend,vllm_scaled_mm._MARKER)[0] is backend.triton_scaled_mm
print("product providers", vllm_scaled_mm.__file__, ct_w4a8_overlap.__file__, deep_ep.deep_ep_cpp.__file__, flush=True)

def dispatch(a,w,sa,sw,kid=None):
    assert kid is None
    return backend.triton_scaled_mm(a,w.t(),sa,sw,bench_ab.torch.bfloat16)

bench_ab.mm=dispatch
driver = Path(os.environ["CHAIN_DRIVER"])
if os.getenv("TRACE_PRODUCT") != "1":
    flavor = "scoped" if "scoped" in driver.name else "plain"
    driver = Path(os.environ["LANE"]) / f"ext_cache/chain_1812_warm_{flavor}.py"
print("chain driver", driver, flush=True)
runpy.run_path(str(driver),run_name="__main__")
