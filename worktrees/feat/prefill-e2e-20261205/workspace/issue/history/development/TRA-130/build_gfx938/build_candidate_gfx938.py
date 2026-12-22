"""Build isolated gfx938 TRA-130 LightOp native extension without modifying TRA-130/build."""
import os
import runpy
import shutil
import sys
from pathlib import Path
import setuptools

out = Path(os.environ["OUT_DIR"])
src = out.parent / "_lanes_20261210_batch2/TRA-130/lightop"
build = out / "build_gfx938"
stage = build / "setup-src"
(build / "objects").mkdir(parents=True, exist_ok=True)
(build / "tmp").mkdir(parents=True, exist_ok=True)
(build / "cache").mkdir(parents=True, exist_ok=True)
stage.mkdir(parents=True, exist_ok=True)
for name in ("csrc", "python", "third_party"):
    shutil.copytree(src / name, stage / name, dirs_exist_ok=True)
for name in ("setup.py", "get_version.py"):
    shutil.copyfile(src / name, stage / name)
os.chdir(stage)
sys.path.insert(0, str(stage))
original_setup = setuptools.setup
names = {"fp8_fp4_mqa_logits", "dsv4_topk_workspace", "dequantize_k_cache_paged"}
binding = stage / "tra130_bind.cpp"
binding.write_text('''#include "mqa_logits/fp8_fp4/fp8_fp4_mqa_logits.h"
namespace at::native {
torch::Tensor dsv4_dequantize_sparse_topk_out(const torch::Tensor&,const torch::Tensor&,
 const torch::Tensor&,const torch::Tensor&,torch::Tensor&, int64_t,int64_t,bool);
torch::Tensor dsv4_dequantize_sparse_topk_unpadded_out(const torch::Tensor&,const torch::Tensor&,
 const torch::Tensor&,const torch::Tensor&,torch::Tensor&, int64_t,int64_t,bool);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
 m.def("mqa", &lightop::fp4_mqa::fp8_fp4_mqa_logits);
 m.def("sparse", &at::native::dsv4_dequantize_sparse_topk_out);
 m.def("unpadded", &at::native::dsv4_dequantize_sparse_topk_unpadded_out);
}
''')


def targeted_setup(**options):
    op = next(ext for ext in options["ext_modules"] if ext.name == "lightop.op")
    targets = [p for p in op.sources if Path(p).stem.removesuffix("_hip") in names]
    assert len(targets) == 3, targets
    print("production translation units", targets, flush=True)
    op.name = "tra130_native"
    op.sources = targets + [str(binding)]
    # Isolate any overlapping exported host symbols from the built-in baseline.
    op.extra_link_args = [*op.extra_link_args, "-Wl,-Bsymbolic"]
    options["ext_modules"] = [op]
    original_setup(**options)


setuptools.setup = targeted_setup
sys.argv = ["setup.py", "build_ext", "--build-temp", str(build / "objects"), "--build-lib", str(build)]
runpy.run_path("setup.py", run_name="__main__")
