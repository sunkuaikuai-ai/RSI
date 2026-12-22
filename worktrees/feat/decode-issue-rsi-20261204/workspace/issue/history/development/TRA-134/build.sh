#!/bin/bash
set -euo pipefail
umask 002

ROOT="/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204"
DEV="${ROOT}/workspace/issue/history/development"
LANE="${DEV}/_lanes/TRA-134"
OVERLAY="${LANE}/py_overlay"
BUILD_FM="${LANE}/build_flashmla"
BUILD_LO="${LANE}/build_lightop"
FM_REPO="${LANE}/flashmla"
LO_REPO="${LANE}/lightop"
if [[ "${TRA134_SOURCE:-opt}" == base ]]; then
  BUILD_FM="${BUILD_FM}/oracle"
  BUILD_LO="${BUILD_LO}/oracle"
  OVERLAY="${OVERLAY}/base"
  FM_REPO="${LANE}/verify_base/flashmla"
  LO_REPO="${LANE}/verify_base/lightop"
elif [[ "${TRA134_SOURCE:-opt}" == patch-audit ]]; then
  audit_id=${TRA134_AUDIT_ID:?missing isolated build ID}
  [[ "$audit_id" =~ ^audit[.][A-Za-z0-9]+$ ]]
  BUILD_FM="$BUILD_FM/$audit_id"
  BUILD_LO="$BUILD_LO/$audit_id"
  OVERLAY="$OVERLAY/$audit_id"
  FM_REPO="$BUILD_FM/source"
  LO_REPO="$BUILD_LO/source"
fi

mkdir -p "${OVERLAY}/flash_mla" "${OVERLAY}/lightop" "${BUILD_FM}/hip_src/csrc" "${BUILD_LO}/hip_src/csrc/kernels/topk" "${LANE}/ext_cache"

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

# ------------------------------------------------------------------------------
# 1. Stage FlashMLA hip_src (gfx938 only)
# ------------------------------------------------------------------------------
FM_HIP="${BUILD_FM}/hip_src"
if [ ! -d "${FM_HIP}/csrc/cutlass/cutlass_3.2.1/include" ]; then
  mkdir -p "${FM_HIP}/csrc/cutlass"
  if [ -d "${FM_REPO}/csrc/cutlass/cutlass_3.2.1/include" ]; then
    cp -a "${FM_REPO}/csrc/cutlass/cutlass_3.2.1" "${FM_HIP}/csrc/cutlass/"
  else
    cp -a "${DEV}/_lanes/TRA-112-v4/build_flashmla/hip_src/csrc/cutlass/cutlass_3.2.1" "${FM_HIP}/csrc/cutlass/"
  fi
fi
rsync -a --delete --exclude='cutlass' --exclude='*_hip.*' --exclude='*.hip' "${FM_REPO}/csrc/" "${FM_HIP}/csrc/"

cat > "${FM_HIP}/bind_sparse_decode.cu" << 'EOF'
#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "params.h"
#include "gfx93/decode/sparse_fp8/splitkv_mla.h"
#include "gfx9/decode/get_decoding_sched_meta/get_decoding_sched_meta.h"
#include "gfx9/decode/combine/combine.h"

namespace gfx93::decode::sparse_fp8 {
#define STUB_INST(M, H) \
  template<> void run_flash_splitkv_mla_fp8_sparse_kernel<M, H>(const SparseAttnDecodeParams&) { TORCH_CHECK(false, "stub: unexpected non-MODEL1-H64 instantiation"); } \
  template<> void run_flash_fixed_splitkv_mla_fp8_sparse_kernel<M, H>(const SparseAttnDecodeParams&) { TORCH_CHECK(false, "stub: unexpected non-MODEL1-H64 fixed instantiation"); }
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
    const std::optional<at::Tensor>&, int, float) { TORCH_CHECK(false, "stub: bf16_dsa"); }
}
namespace msa128::stage3 {
struct DecodeArgs {
    const at::Tensor &q, &kv, &indices;
    const std::optional<at::Tensor> &topk_length, &attn_sink, &v, &q_scale, &k_scale, &v_scale, &p_scale;
    int d_v; float sm_scale;
};
std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, std::optional<at::Tensor>>
decode(const DecodeArgs&, std::optional<at::Tensor>&, std::optional<at::Tensor>&) { TORCH_CHECK(false, "stub: msa128"); }
}

#include "api/sparse_decode.h"

PYBIND11_MODULE(_tra134_flashmla, m) {
    m.doc() = "TRA-134 isolated FlashMLA MODEL1 H64 overlay";
    m.attr("TRA134_FLASHMLA") = true;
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

python3 - "${FM_HIP}" << 'PY'
import sys
from pathlib import Path
from torch.utils.hipify import hipify_python

hip_dir = Path(sys.argv[1])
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

# ------------------------------------------------------------------------------
# 2. Stage LightOp hip_src (FP4 Indexer + Top-512, gfx938 only)
# ------------------------------------------------------------------------------
LO_HIP="${BUILD_LO}/hip_src"
rm -f "${LO_HIP}/csrc/kernels/topk/fuse_topk_transform.hip"
cp -a "${LO_REPO}/csrc/kernels/topk/fuse_topk_transform.cu" "${LO_HIP}/csrc/kernels/topk/"
cp -a "${LO_REPO}/csrc/kernels/topk/adaptive_topk.h" "${LO_HIP}/csrc/kernels/topk/"

python3 - "${LO_HIP}" << 'PY'
import sys
from pathlib import Path
from torch.utils.hipify import hipify_python

hip_dir = Path(sys.argv[1])
hipify_python.hipify(
    project_directory=str(hip_dir),
    output_directory=str(hip_dir),
    header_include_dirs=[str(hip_dir / "csrc"), str(hip_dir / "csrc/kernels/topk")],
    includes=[str(hip_dir / "*")],
    extra_files=[str(hip_dir / "csrc/kernels/topk/fuse_topk_transform.cu")],
    show_detailed=False,
    is_pytorch_extension=True,
    hipify_extra_files_only=True,
)
PY

cat > "${BUILD_LO}/bind_lightop.cpp" << 'EOF'
#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "mqa_logits/paged/paged_mqa_logits_fp4.h"

namespace at::native {
void topk_transform_512(
    const at::Tensor& scores,
    const at::Tensor& seq_lens,
    const at::Tensor& page_tables,
    at::Tensor& out_page_indices,
    int64_t page_size,
    std::optional<at::Tensor> out_raw_indices_opt);
void topk_transform_ragged_v2_interface(
    const at::Tensor& score,
    const at::Tensor& lengths,
    at::Tensor& output,
    const at::Tensor& offsets,
    std::optional<at::Tensor> row_starts_opt);
}

PYBIND11_MODULE(_tra134_lightop, m) {
    m.doc() = "TRA-134 isolated LightOp FP4 Indexer + Top-512 overlay";
    m.attr("TRA134_LIGHTOP") = true;
    m.def("paged_mqa_logits_fp4", &lightop::deep_gemm::paged_mqa_logits_fp4,
          pybind11::arg("q"), pybind11::arg("q_sf"), pybind11::arg("kv_cache"),
          pybind11::arg("weights"), pybind11::arg("context_lens"), pybind11::arg("block_table"),
          pybind11::arg("schedule_meta") = std::nullopt,
          pybind11::arg("max_context_len") = 0,
          pybind11::arg("table_block_size") = 64,
          pybind11::arg("out") = std::nullopt,
          pybind11::arg("rows_per_request") = 1);
    m.def("get_paged_mqa_logits_fp4_metadata", &lightop::deep_gemm::get_paged_mqa_logits_fp4_metadata,
          pybind11::arg("context_lens"), pybind11::arg("block_kv"),
          pybind11::arg("num_sms"), pybind11::arg("rows_per_request") = 1);
    m.def("topk_transform_512", &at::native::topk_transform_512,
          pybind11::arg("scores"), pybind11::arg("seq_lens"),
          pybind11::arg("page_tables"), pybind11::arg("out_page_indices"),
          pybind11::arg("page_size"), pybind11::arg("out_raw_indices") = std::nullopt);
    m.def("topk_transform_ragged_v2_interface", &at::native::topk_transform_ragged_v2_interface,
          pybind11::arg("score"), pybind11::arg("lengths"),
          pybind11::arg("output"), pybind11::arg("offsets"),
          pybind11::arg("row_starts") = std::nullopt);
}
EOF

# ------------------------------------------------------------------------------
if grep -q 'bool try_indexer_topk512(' "${LO_REPO}/csrc/kernels/topk/fuse_topk_transform.cu"; then
  sed -i '/^namespace at::native {/a bool try_indexer_topk512(const at::Tensor\& scores, const at::Tensor\& lengths, at::Tensor\& ids);' "${BUILD_LO}/bind_lightop.cpp"
  sed -i '/^PYBIND11_MODULE(_tra134_lightop, m) {/a\    m.def("try_indexer_topk512", \&at::native::try_indexer_topk512);' "${BUILD_LO}/bind_lightop.cpp"
fi
# 3. Compile (only requested targets or all)
# ------------------------------------------------------------------------------
TARGET="${1:-all}"

FM_PROJ_INCS="-I${FM_HIP}/csrc -I${FM_HIP}/csrc/kerutils/include -I${FM_HIP}/csrc/gfx93 -I${FM_HIP}/csrc/cutlass/cutlass_3.2.1/include -I/opt/dtk/include"
FM_COMMON_DEFS="-D__HIP_PLATFORM_AMD__=1 -DUSE_ROCM=1 -DHIPBLAS_V2 -DPYTORCH_DTK_VERSION=261000 -D_GLIBCXX_USE_CXX11_ABI=${CXX11_ABI} -fPIC -DCUDA_HAS_FP16=1 -D__HIP_NO_HALF_OPERATORS__=1 -D__HIP_NO_HALF_CONVERSIONS__=1 -DHIP_ENABLE_WARP_SYNC_BUILTINS=1 -DFLASH_MLA_BF16_TYPE=1 -DDCU_ASM -DNDEBUG"
AICC_FLAGS="-O3 -std=c++20 -ffast-math -ftemplate-backtrace-limit=0 -Rpass-analysis=kernel-resource-usage -w --offload-arch=gfx938 -mcode-object-version=${COV} -mllvm=-support-768-vgprs=true -mllvm=-disable-machine-sink -mllvm=-disable-code-sink -mllvm=-amdgpu-enable-rewrite-partial-reg-uses=false -mllvm=-allow-gvn-convergent-call=true -mllvm=-disallow-uniform-vmed3-combine=true -mllvm=-hcu-pre-emit-load-store-opt=false -mllvm=-amdgpu-early-inline-all=true -mllvm=-amdgpu-function-calls=false -fno-finite-math-only --gpu-max-threads-per-block=1024 -Wno-missing-template-arg-list-after-template-kw -fno-gpu-rdc"

LO_PROJ_INCS="-I${LO_REPO}/csrc -I${LO_REPO}/csrc/include -I/opt/dtk/include"
LO_COMMON_DEFS="-fPIC -D_GLIBCXX_USE_CXX11_ABI=${CXX11_ABI} -D__HIP_PLATFORM_HCC__=1 -D__HIP_PLATFORM_AMD__=1 -DUSE_ROCM=1 -DCUDA_HAS_FP16=1 -DHIP_ENABLE_WARP_SYNC_BUILTINS -DTORCH_VERSION_OVER_110 -DTORCH_VERSION_OVER_290 -DTORCH_VERSION_OVER_2120"
HIP_FLAGS="-O3 -std=c++17 -w --offload-arch=gfx938 -fno-gpu-rdc --gpu-max-threads-per-block=1024 -mllvm -enable-num-vgprs-512=true -Rpass-analysis=kernel-resource-usage"

P1=""; P2=""; P3=""; P4=""; P5=""; P6=""; P7=""
if [[ "$TARGET" == "all" || "$TARGET" == "fm" ]]; then
  aicc ${FM_PROJ_INCS} ${INCS} ${FM_COMMON_DEFS} ${AICC_FLAGS} -c "${FM_HIP}/csrc/gfx93/decode/sparse_fp8/instantiations/model1_persistent_h64.hip" -o "${BUILD_FM}/model1_h64.o" > "${BUILD_FM}/model1_h64.compile.log" 2>&1 &
  P1=$!
  if [ ! -f "${BUILD_FM}/sched_meta.o" ] || [[ "$TARGET" == "all" ]]; then
    aicc ${FM_PROJ_INCS} ${INCS} ${FM_COMMON_DEFS} ${AICC_FLAGS} -c "${FM_HIP}/csrc/gfx9/decode/get_decoding_sched_meta/get_decoding_sched_meta.hip" -o "${BUILD_FM}/sched_meta.o" > "${BUILD_FM}/sched_meta.compile.log" 2>&1 &
    P2=$!
  fi
  if [ ! -f "${BUILD_FM}/combine.o" ] || [[ "$TARGET" == "all" ]]; then
    aicc ${FM_PROJ_INCS} ${INCS} ${FM_COMMON_DEFS} ${AICC_FLAGS} -c "${FM_HIP}/csrc/gfx9/decode/combine/combine.hip" -o "${BUILD_FM}/combine.o" > "${BUILD_FM}/combine.compile.log" 2>&1 &
    P3=$!
  fi
  aicc ${FM_PROJ_INCS} ${INCS} ${FM_COMMON_DEFS} -O3 -std=c++20 -w --offload-arch=gfx938 -mcode-object-version=${COV} -fno-gpu-rdc -c "${FM_HIP}/bind_sparse_decode.hip" -o "${BUILD_FM}/bind.o" > "${BUILD_FM}/bind.compile.log" 2>&1 &
  P4=$!
fi

if [[ "$TARGET" == "all" || "$TARGET" == "lo" || "$TARGET" == "fp4" ]]; then
  hipcc ${LO_PROJ_INCS} ${INCS} ${LO_COMMON_DEFS} ${HIP_FLAGS} -c "${LO_REPO}/csrc/mqa_logits/paged/paged_mqa_logits_fp4.cu" -o "${BUILD_LO}/fp4.o" > "${BUILD_LO}/fp4.compile.log" 2>&1 &
  P5=$!
fi
if [[ "$TARGET" == "all" || "$TARGET" == "lo" || "$TARGET" == "topk" ]]; then
  hipcc -I"${LO_HIP}/csrc" -I"${LO_HIP}/csrc/kernels/topk" ${LO_PROJ_INCS} ${INCS} ${LO_COMMON_DEFS} ${HIP_FLAGS} -c "${LO_HIP}/csrc/kernels/topk/fuse_topk_transform.hip" -o "${BUILD_LO}/topk.o" > "${BUILD_LO}/topk.compile.log" 2>&1 &
  P6=$!
fi
if [[ "$TARGET" == "all" || "$TARGET" == "lo" ]]; then
  g++ -O3 -std=c++17 ${LO_PROJ_INCS} ${INCS} ${LO_COMMON_DEFS} -w -c "${BUILD_LO}/bind_lightop.cpp" -o "${BUILD_LO}/bind.o" > "${BUILD_LO}/bind.compile.log" 2>&1 &
  P7=$!
fi

build_rc=0
for pid in $P1 $P2 $P3 $P4 $P5 $P6 $P7; do
  if [ -n "$pid" ]; then wait "$pid" || build_rc=$?; fi
done

(( build_rc == 0 )) || exit "$build_rc"
FM_SO="${OVERLAY}/flash_mla/_tra134_flashmla${EXT_SUFFIX}"
LO_SO="${OVERLAY}/lightop/_tra134_lightop${EXT_SUFFIX}"

if [[ "$TARGET" == "all" || "$TARGET" == "fm" ]]; then
  g++ -shared "${BUILD_FM}/bind.o" "${BUILD_FM}/model1_h64.o" "${BUILD_FM}/sched_meta.o" "${BUILD_FM}/combine.o" \
    -L"${LIB_DIR}" -Wl,-rpath,"${LIB_DIR}" -lc10 -lc10_hip -ltorch -ltorch_cpu -ltorch_hip -ltorch_python \
    -L/opt/dtk/lib -Wl,-rpath,/opt/dtk/lib -lamdhip64 \
    -o "${FM_SO}.new"
  mv -f "${FM_SO}.new" "${FM_SO}"
fi

if [[ "$TARGET" == "all" || "$TARGET" == "lo" || "$TARGET" == "fp4" || "$TARGET" == "topk" ]]; then
  g++ -shared "${BUILD_LO}/bind.o" "${BUILD_LO}/fp4.o" "${BUILD_LO}/topk.o" \
    -L"${LIB_DIR}" -Wl,-rpath,"${LIB_DIR}" -lc10 -lc10_hip -ltorch -ltorch_cpu -ltorch_hip -ltorch_python \
    -L/opt/dtk/lib -Wl,-rpath,/opt/dtk/lib -lamdhip64 \
    -o "${LO_SO}.new"
  mv -f "${LO_SO}.new" "${LO_SO}"
fi

# ------------------------------------------------------------------------------
# 4. Assemble isolated Python overlays in py_overlay/{flash_mla,lightop}
# ------------------------------------------------------------------------------
SYS_FM="/usr/local/lib/python3.12/site-packages/flash_mla"
SYS_LO="/usr/local/lib/python3.12/site-packages/lightop"

for item in "${SYS_FM}"/*; do
  name=$(basename "$item")
  if [[ "$name" == "__init__.py" || "$name" == "__pycache__" ]]; then continue; fi
  ln -sfn "$item" "${OVERLAY}/flash_mla/${name}"
done

cat > "${OVERLAY}/flash_mla/__init__.py" << 'EOF'
__version__ = "1.2.0"

import os
import torch

from . import cuda as _cuda
from . import _tra134_flashmla as _tra134_flashmla

_stock_sparse_decode_fwd = _cuda.sparse_decode_fwd
_opt_sparse_decode_fwd = _tra134_flashmla.sparse_decode_fwd


def _tra134_sparse_decode_fwd(
    q, kv, indices, topk_length=None, attn_sink=None,
    tile_scheduler_metadata=None, num_splits=None,
    extra_kv=None, extra_indices=None, extra_topk_length=None,
    d_v=512, sm_scale=0.0, v=None, q_scale=None, k_scale=None, v_scale=None, p_scale=None,
):
    if (q.ndim == 4 and q.shape[2] == 64 and q.shape[3] == 512 and d_v == 512
            and kv.ndim == 4 and kv.shape[3] == 584
            and kv.dtype in (torch.float8_e4m3fn, torch.int8, torch.uint8)
            and v is None):
        return _opt_sparse_decode_fwd(
            q, kv, indices, topk_length, attn_sink,
            tile_scheduler_metadata, num_splits,
            extra_kv, extra_indices, extra_topk_length,
            d_v, sm_scale, v, q_scale, k_scale, v_scale, p_scale,
        )
    return _stock_sparse_decode_fwd(
        q, kv, indices, topk_length, attn_sink,
        tile_scheduler_metadata, num_splits,
        extra_kv, extra_indices, extra_topk_length,
        d_v, sm_scale, v, q_scale, k_scale, v_scale, p_scale,
    )


_tra134_sparse_decode_fwd._tra134_overlay = True
_cuda.sparse_decode_fwd = _tra134_sparse_decode_fwd
_cuda.TRA134_FLASHMLA = True

from flash_mla.flash_mla_interface import (
    get_mla_metadata,
    flash_mla_with_kvcache,
    flash_mla_sparse_fwd,
    get_mla_decoding_metadata_dense_fp8,
    flash_mla_with_kvcache_quantization,
    flash_mla_with_kvcache_q_nope_pe,
    flash_mla_with_kvcache_quantization_q_nope_pe,
    flash_mla_with_kvcache_fp8,
    flash_mla_with_kvcache_fp8_with_cat
)

from flash_mla.msa_interface import (
    expand_kv_block_indexes_to_token_indices,
    msa128_stage1_page_max,
    msa128_stage2_topk_select,
    msa128_expand_block_indexes,
    msa128_kv_to_kernel_layout,
    prepare_msa128_sparse_token_indices,
    apply_msa_sparse_token_masks,
    remap_logical_tokens_through_page_table,
    packed_q_batch_ids_and_pos,
    build_msa128_page_table_from_kv_indices,
)

__all__ = [
    "get_mla_metadata",
    "flash_mla_with_kvcache",
    "flash_mla_sparse_fwd",
    "get_mla_decoding_metadata_dense_fp8",
    "flash_mla_with_kvcache_quantization",
    "flash_mla_with_kvcache_q_nope_pe",
    "flash_mla_with_kvcache_quantization_q_nope_pe",
    "flash_mla_with_kvcache_fp8",
    "flash_mla_with_kvcache_fp8_with_cat",
    "expand_kv_block_indexes_to_token_indices",
    "msa128_stage1_page_max",
    "msa128_stage2_topk_select",
    "msa128_expand_block_indexes",
    "msa128_kv_to_kernel_layout",
    "prepare_msa128_sparse_token_indices",
    "apply_msa_sparse_token_masks",
    "remap_logical_tokens_through_page_table",
    "packed_q_batch_ids_and_pos",
    "build_msa128_page_table_from_kv_indices",
]

FLASH_MLA_ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ["FLASH_MLA_ROOT_DIR"] = FLASH_MLA_ROOT_DIR + "/asm/"
EOF

for item in "${SYS_LO}"/*; do
  name=$(basename "$item")
  if [[ "$name" == "__init__.py" || "$name" == "fuse_topk_transform.py" || "$name" == "__pycache__" ]]; then
    continue
  fi
  ln -sfn "$item" "${OVERLAY}/lightop/${name}"
done
cp -a "${LO_REPO}/python/lightop/fuse_topk_transform.py" "${OVERLAY}/lightop/fuse_topk_transform.py"

python3 - "${SYS_LO}/__init__.py" "${OVERLAY}/lightop/__init__.py" << 'PY'
import sys
src = open(sys.argv[1]).read()
needle = "op = importlib.import_module('.op', __name__)"
assert needle in src, f"Missing expected line in {sys.argv[1]}"
patch = needle + """
_tra134_op = importlib.import_module('._tra134_lightop', __name__)
for _sym in (
    "paged_mqa_logits_fp4",
    "get_paged_mqa_logits_fp4_metadata",
    "topk_transform_512",
    "topk_transform_ragged_v2_interface",
):
    setattr(op, _sym, getattr(_tra134_op, _sym))
if hasattr(_tra134_op, "try_indexer_topk512"):
    op.try_indexer_topk512 = _tra134_op.try_indexer_topk512
op.TRA134_LIGHTOP = True
"""
src = src.replace(needle, patch, 1)
open(sys.argv[2], "w").write(src)
PY

if [ -d "/usr/local/lib/python3.12/site-packages/lightop.libs" ]; then
  ln -sfn "/usr/local/lib/python3.12/site-packages/lightop.libs" "${OVERLAY}/lightop.libs"
fi

sha256sum "$FM_SO" "$LO_SO"
sha256sum "$FM_REPO/csrc/gfx93/decode/sparse_fp8/splitkv_mla.cuh" \
  "$LO_REPO/csrc/mqa_logits/paged/paged_mqa_logits_fp4.cu" \
  "$LO_REPO/csrc/kernels/topk/adaptive_topk.h" "$LO_REPO/csrc/kernels/topk/fuse_topk_transform.cu"
if [[ -f "$FM_REPO/csrc/gfx93/decode/sparse_fp8/sq6_shared.cuh" ]]; then
  sha256sum "$FM_REPO/csrc/gfx93/decode/sparse_fp8/sq6_shared.cuh"
fi
echo "=== TRA134_BUILD_COMPLETE (${TARGET}) ==="
ls -lh "${FM_SO}" "${LO_SO}" 2>/dev/null || true
