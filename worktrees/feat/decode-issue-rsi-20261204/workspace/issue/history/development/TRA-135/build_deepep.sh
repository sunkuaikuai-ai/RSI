#!/usr/bin/env bash
set -euo pipefail

DEEP_EP_DIR="${DEEP_EP_SOURCE:-$LANE/DeepEP}"
build="${DEEP_EP_OBJ_DIR:-$LANE/build_deepep}"
pkg="${DEEP_EP_OUTPUT_DIR:-$LANE/py_overlay/deep_ep}"
cd "$DEEP_EP_DIR"

export amd_comgr_DIR="${ROCM_PATH:-/opt/dtk}/lib64/cmake"
llvm_path="${ROCM_PATH:-/opt/dtk}/llvm/lib/clang/17.0.0"
mkdir -p "$build" "$pkg"
cp deep_ep/*.py "$pkg/"

PYTHON_INCLUDE=$(python3 -c "from sysconfig import get_paths; print(get_paths()['include'])")
PYTHON_PLATLIB=$(python3 -c "from sysconfig import get_paths; print(get_paths()['platlib'])")
SHMEM_INSTALL_PREFIX="$LANE/../TRA-108-v4/DeepEP/third-party/rocshmem_install"
DETECTED_ARCH="--offload-arch=gfx938"

COMPILE_OPTIONS="-fPIC -D__HIP_PLATFORM_AMD__=1 -DUSE_ROCM=1 -DHIPBLAS_V2 -DCUDA_HAS_FP16=1 -O3 -fgpu-rdc -DTORCH_API_INCLUDE_EXTENSION_H -DPYBIND11_COMPILER_TYPE=\"_gcc\" -DPYBIND11_STDLIB=\"_libstdcpp\" -DPYBIND11_BUILD_ABI=\"_cxxabi1014\" -DTORCH_EXTENSION_NAME=deep_ep_cpp -D_GLIBCXX_USE_CXX11_ABI=1 ${DETECTED_ARCH} -std=c++17 -Wno-return-type"
INCLUDE_PATHS="-Icsrc/ -I${SHMEM_INSTALL_PREFIX}/include/ -I/opt/mpi/include -I${PYTHON_PLATLIB}/torch/include -I${PYTHON_PLATLIB}/torch/include/torch/csrc/api/include -I${PYTHON_PLATLIB}/torch/include/TH -I${PYTHON_PLATLIB}/torch/include/THC -I${PYTHON_PLATLIB}/torch/include/THH -I/opt/dtk/include -I${PYTHON_INCLUDE}"
SHMEM_LINK_OPTIONS="-Wl,-rpath,${SHMEM_INSTALL_PREFIX}/lib/ -l:librocshmem.a"

SOURCES=(
    "csrc/deep_ep.cu"
    "csrc/p2p_internode.cpp"
    "csrc/kernels/runtime.cu"
    "csrc/kernels/layout.cu"
    "csrc/kernels/intranode.cu"
    "csrc/kernels/internode.cu"
    "csrc/kernels/internode_ll.cu"
    "csrc/kernels/internode_ll_develop.cu"
)

OBJECTS=()
pids=()
FORCE_ALL="${1:-0}"
MODE="${2:-all}"

if [[ "$MODE" != "link" ]]; then
    for src in "${SOURCES[@]}"; do
        obj="$build/$(basename "${src%.cu}.o")"
        OBJECTS+=("$obj")
        if [[ "$FORCE_ALL" == "1" ]] || [[ ! -f "$obj" ]] || [[ "$src" -nt "$obj" ]] || \
           [[ "$src" == "csrc/kernels/internode_ll.cu" && "csrc/kernels/internode_ll_ipc_fast.cuh" -nt "$obj" ]] || \
           [[ "$src" == "csrc/deep_ep.cu" && ( "csrc/deep_ep.hpp" -nt "$obj" || "csrc/kernels/api.cuh" -nt "$obj" || "csrc/config.hpp" -nt "$obj" ) ]]; then
            echo "Compiling $src -> $obj"
            hipcc ${INCLUDE_PATHS} -c "$src" -o "$obj" ${COMPILE_OPTIONS} &
            pids+=("$!")
        else
            echo "Skipping $src (up to date)"
        fi
    done

    for pid in "${pids[@]}"; do
        wait "$pid" || exit 1
    done
else
    for src in "${SOURCES[@]}"; do
        OBJECTS+=("$build/$(basename "${src%.cu}.o")")
    done
fi

if [[ "$MODE" == "compile" ]]; then
    echo "Compile complete."
    exit 0
fi

ext_suffix=$(python3 -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
OUTPUT="$pkg/deep_ep_cpp$ext_suffix"
echo "Linking -> $OUTPUT"
hipcc -Wno-unused-result -Wsign-compare -DNDEBUG -g -fwrapv -O2 -Wall -g -fstack-protector-strong -Wformat -Werror=format-security -g -fwrapv -O2 -shared -Wl,-O1 -Wl,-Bsymbolic-functions "${OBJECTS[@]}" -L${SHMEM_INSTALL_PREFIX}/lib/ -L/opt/mpi/lib -L/opt/dtk/hip/lib -L/usr/lib/x86_64-linux-gnu -lhipblaslt -lamdhip64 -o "$OUTPUT" -Wl,-rpath,/opt/dtk/lib -fgpu-rdc --hip-link ${DETECTED_ARCH} -shared -Wl,-soname,"$(basename "$OUTPUT")" -L"${llvm_path}/include/../lib/linux" -lclang_rt.builtins-x86_64 /opt/dtk/hip/lib/libgalaxyhip.so ${llvm_path}/lib/linux/libclang_rt.builtins-x86_64.a /opt/hyhal/lib/libhsa-runtime64.so -L${PYTHON_PLATLIB}/torch/lib -L/opt/dtk/lib -L/opt/dtk/hip/lib -L/usr/local/lib -lc10 -ltorch -ltorch_cpu -ltorch_python -lamdhip64 -lc10_hip -ltorch_hip -lrocm-core -lrocm_smi64 ${SHMEM_LINK_OPTIONS} -fgpu-rdc --hip-link -lamdhip64 -lhsa-runtime64 -l:libmpi.so -Wl,-rpath,/opt/mpi/lib/ -libverbs
if [[ ${SAVE_PHASE2_BASE:-0} == 1 ]]; then
    pkg="$build/phase2_base/deep_ep"
    mkdir -p "$pkg"
    cp deep_ep/*.py "$pkg/"
    cp "$OUTPUT" "$build/base.so"
    ln -sfn ../../base.so "$pkg/$(basename "$OUTPUT")"
fi
echo "Build complete: $OUTPUT"
