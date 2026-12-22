"""Hold SPLIT_K and accumulation order fixed while changing only CTA tiling/order."""
from pathlib import Path
import os,runpy,sys
dev=Path(os.environ["DEV"])
sys.path.insert(0,str(dev))
from hcu_adapter.kernels import router_stagger_triton as router
orig=router._select_splitk_config
configs={"n64":(32,64,128,8,4,2,0), "kfirst":(32,16,128,8,2,2,1)}
cfg=configs[os.environ["ROUTER_EXPERIMENT"]]
router._select_splitk_config=lambda m: cfg if m==24 else orig(m)
print("M=24 config",cfg,flush=True)
target=dev/"l1_router.py" if os.getenv("CHECK_L1") else dev/"after_1812/product_probe.py"
runpy.run_path(str(target),run_name="__main__")
