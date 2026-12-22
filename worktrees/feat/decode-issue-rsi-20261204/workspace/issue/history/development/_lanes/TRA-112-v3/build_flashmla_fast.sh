#!/bin/bash
set -euo pipefail
LANE=/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/_lanes/TRA-112-v3
REPO="$LANE/flashmla"
BUILD="$LANE/build_flashmla"
HIP_SRC="$BUILD/hip_src"
mkdir -p "$BUILD" "$HIP_SRC/csrc"

# Sync cutlass only once!
if [ ! -d "$HIP_SRC/csrc/cutlass/cutlass_3.2.1/include" ]; then
  mkdir -p "$HIP_SRC/csrc/cutlass"
  cp -a "$REPO/csrc/cutlass/cutlass_3.2.1" "$HIP_SRC/csrc/cutlass/"
fi

# Sync non-cutlass csrc quickly
rsync -a --delete --exclude='cutlass' --exclude='*_hip.*' --exclude='*.hip' "$REPO/csrc/" "$HIP_SRC/csrc/"

cat > "$HIP_SRC/bind_sparse_decode.cu" << 'EOF'
#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "params.h"
#include "gfx93/decode/sparse_fp8/splitkv_mla.h"
#include "gfx9/decode/get_decoding_sched_meta/get_decoding_sched_meta.h"
#include "gfx9/decode/combine/combine.h"

namespace gfx93::decode::sparse_fp8 {
#define STUB_INST(M, H) \
  template<> void run_flash_splitkv_mla_fp8_sparse_kernel<M, H>(const SparseAttnDecodeParams&) { TORCH_CHECK(false, "stub"); } \
  template<> void run_flash_fixed_splitkv_mla_fp8_sparse_kernel<M, H>(const SparseAttnDecodeParams&) { TORCH_CHECK(false, "stub"); }
STUB_INST(ModelType::MODEL1, 16)
STUB_INST(ModelType::MODEL1, 32)
STUB_INST(ModelType::MODEL1, 128)
STUB_INST(ModelType::V32, 16)
STUB_INST(ModelType::V32, 32)
STUB_INST(ModelType::V32, 64)
STUB_INST(ModelType::V32, 128)
STUB_INST(ModelType::V32_ROPE_FP8, 16)
STUB_INST(ModelType::V32_ROPE_FP8, 32)
STUB_INST(ModelType::V32_ROPE_FP8, 64)
STUB_INST(ModelType::V32_ROPE_FP8, 128)
STUB_INST(ModelType::MODEL1_ROPE_FP8, 16)
STUB_INST(ModelType::MODEL1_ROPE_FP8, 32)
STUB_INST(ModelType::MODEL1_ROPE_FP8, 64)
STUB_INST(ModelType::MODEL1_ROPE_FP8, 128)
STUB_INST(ModelType::MODEL1_ROPE_E8M0, 16)
STUB_INST(ModelType::MODEL1_ROPE_E8M0, 32)
STUB_INST(ModelType::MODEL1_ROPE_E8M0, 64)
STUB_INST(ModelType::MODEL1_ROPE_E8M0, 128)
#undef STUB_INST
}
namespace gfx93::decode::sparse_bf16_dsa {
std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, std::optional<at::Tensor>>
run(const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const std::optional<at::Tensor>&, const std::optional<at::Tensor>&,
    std::optional<at::Tensor>&, std::optional<at::Tensor>&,
    const std::optional<at::Tensor>&, const std::optional<at::Tensor>&,
    const std::optional<at::Tensor>&, int, float) { TORCH_CHECK(false, "stub"); }
}
namespace msa128::stage3 {
struct DecodeArgs {
    const at::Tensor &q, &kv, &indices;
    const std::optional<at::Tensor> &topk_length, &attn_sink, &v, &q_scale, &k_scale, &v_scale, &p_scale;
    int d_v; float sm_scale;
};
std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, std::optional<at::Tensor>>
decode(const DecodeArgs&, std::optional<at::Tensor>&, std::optional<at::Tensor>&) { TORCH_CHECK(false, "stub"); }
}

#include "api/sparse_decode.h"

PYBIND11_MODULE(flashmla_tra112_v3, m) {
    m.def(
        "sparse_decode_fwd",
        &sparse_attn_decode_interface,
        pybind11::arg("q"),
        pybind11::arg("kv"),
        pybind11::arg("indices"),
        pybind11::arg("topk_length") = pybind11::none(),
        pybind11::arg("attn_sink") = pybind11::none(),
        pybind11::arg("tile_scheduler_metadata") = pybind11::none(),
        pybind11::arg("num_splits") = pybind11::none(),
        pybind11::arg("extra_kv") = pybind11::none(),
        pybind11::arg("extra_indices") = pybind11::none(),
        pybind11::arg("extra_topk_length") = pybind11::none(),
        pybind11::arg("d_v") = 512,
        pybind11::arg("sm_scale") = 0.0f,
        pybind11::arg("v") = pybind11::none(),
        pybind11::arg("q_scale") = pybind11::none(),
        pybind11::arg("k_scale") = pybind11::none(),
        pybind11::arg("v_scale") = pybind11::none(),
        pybind11::arg("p_scale") = pybind11::none()
    );
}
EOF

python3 - << PY
from pathlib import Path
from torch.utils.hipify import hipify_python

hip_dir = Path("$HIP_SRC")
sources = [
    str(hip_dir / "bind_sparse_decode.cu"),
    str(hip_dir / "csrc/gfx93/decode/sparse_fp8/instantiations/model1_persistent_h64.cu"),
    str(hip_dir / "csrc/gfx9/decode/get_decoding_sched_meta/get_decoding_sched_meta.cu"),
    str(hip_dir / "csrc/gfx9/decode/combine/combine.cu"),
]
hipify_python.hipify(
    project_directory=str(hip_dir),
    output_directory=str(hip_dir),
    header_include_dirs=[
        str(hip_dir / "csrc"),
        str(hip_dir / "csrc/kerutils/include"),
        str(hip_dir / "csrc/gfx93"),
        str(hip_dir / "csrc/cutlass/cutlass_3.2.1/include"),
    ],
    includes=[str(hip_dir / "*")],
    extra_files=sources,
    show_detailed=False,
    is_pytorch_extension=True,
    hipify_extra_files_only=True,
)
PY

INCS=$(python3 - << 'PY'
import sysconfig
from torch.utils import cpp_extension
paths = list(cpp_extension.include_paths()) + [sysconfig.get_paths()['include']]
print(' '.join(f'-I{p}' for p in paths))
PY
)
LIB_DIR=$(python3 -c "import torch, os; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))")
PROJ_INCS="-I$HIP_SRC/csrc -I$HIP_SRC/csrc/kerutils/include -I$HIP_SRC/csrc/gfx93 -I$HIP_SRC/csrc/cutlass/cutlass_3.2.1/include -I/opt/dtk/include"

COMMON_DEFS="-D__HIP_PLATFORM_AMD__=1 -DUSE_ROCM=1 -DHIPBLAS_V2 -DPYTORCH_DTK_VERSION=260400 -fPIC -DCUDA_HAS_FP16=1 -D__HIP_NO_HALF_OPERATORS__=1 -D__HIP_NO_HALF_CONVERSIONS__=1 -DHIP_ENABLE_WARP_SYNC_BUILTINS=1 -DFLASH_MLA_BF16_TYPE=1 -DDCU_ASM -DNDEBUG"
COV=5
if [ -f /opt/dtk/dcc/dccgcn/bitcode/oclc_abi_version_600.bc ]; then COV=6; fi
AICC_FLAGS="-O3 -std=c++20 -ffast-math -ftemplate-backtrace-limit=0 -Rpass-analysis=kernel-resource-usage -w --offload-arch=gfx938 -mcode-object-version=$COV -mllvm=-support-768-vgprs=true -mllvm=-disable-machine-sink -mllvm=-disable-code-sink -mllvm=-amdgpu-enable-rewrite-partial-reg-uses=false -mllvm=-allow-gvn-convergent-call=true -mllvm=-disallow-uniform-vmed3-combine=true -mllvm=-hcu-pre-emit-load-store-opt=false -mllvm=-amdgpu-early-inline-all=true -mllvm=-amdgpu-function-calls=false -fno-finite-math-only --gpu-max-threads-per-block=1024 -Wno-missing-template-arg-list-after-template-kw -fno-gpu-rdc"

aicc $PROJ_INCS $INCS $COMMON_DEFS $AICC_FLAGS -c "$HIP_SRC/csrc/gfx93/decode/sparse_fp8/instantiations/model1_persistent_h64.hip" -o "$BUILD/model1_h64.o" 2>&1 | tee "$BUILD/model1_h64.compile.log" &
P1=$!
aicc $PROJ_INCS $INCS $COMMON_DEFS $AICC_FLAGS -c "$HIP_SRC/csrc/gfx9/decode/get_decoding_sched_meta/get_decoding_sched_meta.hip" -o "$BUILD/sched_meta.o" 2>&1 &
P2=$!
aicc $PROJ_INCS $INCS $COMMON_DEFS $AICC_FLAGS -c "$HIP_SRC/csrc/gfx9/decode/combine/combine.hip" -o "$BUILD/combine.o" 2>&1 &
P3=$!
aicc $PROJ_INCS $INCS $COMMON_DEFS -O3 -std=c++20 -w --offload-arch=gfx938 -mcode-object-version=$COV -fno-gpu-rdc -c "$HIP_SRC/bind_sparse_decode.hip" -o "$BUILD/bind.o" 2>&1 &
P4=$!

wait $P1 $P2 $P3 $P4

g++ -shared "$BUILD/bind.o" "$BUILD/model1_h64.o" "$BUILD/sched_meta.o" "$BUILD/combine.o" \
  -L"$LIB_DIR" -Wl,-rpath,"$LIB_DIR" -lc10 -lc10_hip -ltorch -ltorch_cpu -ltorch_hip -ltorch_python \
  -L/opt/dtk/lib -Wl,-rpath,/opt/dtk/lib -lamdhip64 \
  -o "$BUILD/flashmla_tra112_v3.so"
echo "Built $BUILD/flashmla_tra112_v3.so successfully!"
