#!/usr/bin/env bash
set -euo pipefail
REPO="$LANE/build_lightop/base/lightop"
BUILD="$LANE/build_lightop"
SITE="$LANE/py_overlay/lightop"
mkdir -p "$BUILD" "$SITE"
INCS=$(python3 - << 'PY'
import sysconfig
from torch.utils import cpp_extension
paths = list(cpp_extension.include_paths()) + [sysconfig.get_paths()['include']]
print(' '.join(f'-I{p}' for p in paths))
PY
)
LIB_DIR=$(python3 -c "import torch, os; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))")
ABI_FLAG=$(python3 -c "import torch; print('-D_GLIBCXX_USE_CXX11_ABI=' + str(int(torch._C._GLIBCXX_USE_CXX11_ABI)))")
EXT_SUFFIX=$(python3 -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
PROJ_INCS="-I$REPO/csrc -I$REPO/csrc/include -I/opt/dtk/include"

COMMON_DEFS="-fPIC $ABI_FLAG -D__HIP_PLATFORM_HCC__=1 -D__HIP_PLATFORM_AMD__=1 -DUSE_ROCM=1 -DCUDA_HAS_FP16=1 -DHIP_ENABLE_WARP_SYNC_BUILTINS -DTORCH_VERSION_OVER_110 -DTORCH_VERSION_OVER_290 -DTORCH_VERSION_OVER_2120"
HIP_FLAGS="-O3 -std=c++17 -w --offload-arch=gfx938 -fno-gpu-rdc --gpu-max-threads-per-block=1024 -mllvm -enable-num-vgprs-512=true -Rpass-analysis=kernel-resource-usage"

echo "=== Compiling csrc/kernels/mhc_stage2_dual.cu (gfx938) ==="
hipcc $PROJ_INCS $INCS $COMMON_DEFS $HIP_FLAGS \
  -c "$REPO/csrc/kernels/mhc_stage2_dual.cu" \
  -o "$BUILD/mhc_stage2_dual.o" 2>&1 | tee "$BUILD/mhc_stage2_dual.compile.log"

echo "=== Compiling focused export.cpp (_mhc_stage2_dual) ==="
g++ -O3 -std=c++17 $PROJ_INCS $INCS $COMMON_DEFS -w \
  -DLIGHTOP_MHC_STAGE2_DUAL_ONLY -DTORCH_EXTENSION_NAME=_mhc_stage2_dual \
  -c "$REPO/csrc/pybind/export.cpp" -o "$BUILD/bind.o"

echo "=== Linking $BUILD/_mhc_stage2_dual${EXT_SUFFIX} ==="
g++ -shared "$BUILD/bind.o" "$BUILD/mhc_stage2_dual.o" \
  -L"$LIB_DIR" -Wl,-rpath,"$LIB_DIR" -lc10 -lc10_hip -ltorch -ltorch_cpu -ltorch_hip -ltorch_python \
  -L/opt/dtk/lib -Wl,-rpath,/opt/dtk/lib -lamdhip64 \
  -o "$BUILD/_mhc_stage2_dual${EXT_SUFFIX}"

sys=/usr/local/lib/python3.12/site-packages/lightop
ln -sfn "$sys.libs" "$LANE/py_overlay/lightop.libs"
for item in "$sys"/* "$REPO"/python/lightop/*; do
    name=$(basename "$item")
    [[ $name == __pycache__ ]] || ln -sfnT "$item" "$SITE/$name"
done
ln -sfn "$BUILD/_mhc_stage2_dual${EXT_SUFFIX}" "$SITE/_mhc_stage2_dual${EXT_SUFFIX}"
