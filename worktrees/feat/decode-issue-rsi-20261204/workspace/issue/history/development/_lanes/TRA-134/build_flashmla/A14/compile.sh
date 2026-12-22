set -eu
BUILD_FM="$PWD/build_flashmla"
TRIAL="$BUILD_FM/A14"
FM_HIP="$BUILD_FM/hip_src"
CXX11_ABI=$(python3 -c "import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))")
EXT_SUFFIX=$(python3 -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
LIB_DIR=$(python3 -c "import torch, os; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))")
INCS=$(python3 - << 'PY'
import sysconfig
from torch.utils import cpp_extension
paths = list(cpp_extension.include_paths()) + [sysconfig.get_paths()['include']]
print(' '.join(f'-I{p}' for p in paths))
PY
)
COV=5
if [ -f /opt/dtk/dcc/dccgcn/bitcode/oclc_abi_version_600.bc ]; then COV=6; fi
echo "=== Build env: CXX11_ABI=${CXX11_ABI} EXT_SUFFIX=${EXT_SUFFIX} COV=${COV} ==="

FM_PROJ_INCS="-I${FM_HIP}/csrc -I${FM_HIP}/csrc/kerutils/include -I${FM_HIP}/csrc/gfx93 -I${FM_HIP}/csrc/cutlass/cutlass_3.2.1/include -I/opt/dtk/include"
FM_COMMON_DEFS="-D__HIP_PLATFORM_AMD__=1 -DUSE_ROCM=1 -DHIPBLAS_V2 -DPYTORCH_DTK_VERSION=261000 -D_GLIBCXX_USE_CXX11_ABI=${CXX11_ABI} -fPIC -DCUDA_HAS_FP16=1 -D__HIP_NO_HALF_OPERATORS__=1 -D__HIP_NO_HALF_CONVERSIONS__=1 -DHIP_ENABLE_WARP_SYNC_BUILTINS=1 -DFLASH_MLA_BF16_TYPE=1 -DDCU_ASM -DNDEBUG"
AICC_FLAGS="-O3 -std=c++20 -ffast-math -ftemplate-backtrace-limit=0 -Rpass-analysis=kernel-resource-usage -w --offload-arch=gfx938 -mcode-object-version=${COV} -mllvm=-support-768-vgprs=true -mllvm=-disable-machine-sink -mllvm=-disable-code-sink -mllvm=-amdgpu-enable-rewrite-partial-reg-uses=false -mllvm=-allow-gvn-convergent-call=true -mllvm=-disallow-uniform-vmed3-combine=true -mllvm=-hcu-pre-emit-load-store-opt=false -mllvm=-amdgpu-early-inline-all=true -mllvm=-amdgpu-function-calls=false -fno-finite-math-only --gpu-max-threads-per-block=1024 -Wno-missing-template-arg-list-after-template-kw -fno-gpu-rdc"

aicc ${FM_PROJ_INCS} ${INCS} ${FM_COMMON_DEFS} ${AICC_FLAGS} -c "${TRIAL}/src/instantiations/model1_persistent_h64.hip" -o "${TRIAL}/model1_h64.o" > "${TRIAL}/model1_h64.compile.log" 2>&1
  g++ -shared "${BUILD_FM}/bind.o" "${TRIAL}/model1_h64.o" "${BUILD_FM}/sched_meta.o" "${BUILD_FM}/combine.o" \
    -L"${LIB_DIR}" -Wl,-rpath,"${LIB_DIR}" -lc10 -lc10_hip -ltorch -ltorch_cpu -ltorch_hip -ltorch_python \
    -L/opt/dtk/lib -Wl,-rpath,/opt/dtk/lib -lamdhip64 \
    -o "${TRIAL}/_tra134_flashmla${EXT_SUFFIX}"
