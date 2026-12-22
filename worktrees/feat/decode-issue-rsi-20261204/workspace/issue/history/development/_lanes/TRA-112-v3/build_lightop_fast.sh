#!/bin/bash
set -euo pipefail
LANE=/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/_lanes/TRA-112-v3
REPO="$LANE/lightop"
BUILD="$LANE/build_lightop"
HIP_SRC="$BUILD/hip_src"
mkdir -p "$BUILD" "$HIP_SRC/csrc/kernels/topk" "$HIP_SRC/csrc/mqa_logits/paged" "$HIP_SRC/csrc/include"

if [ "$REPO/csrc/kernels/topk/fuse_topk_transform.cu" -nt "$HIP_SRC/csrc/kernels/topk/fuse_topk_transform.hip" ]; then
  rm -f "$HIP_SRC/csrc/kernels/topk/fuse_topk_transform.hip"
fi
cp -a "$REPO/csrc/kernels/topk/fuse_topk_transform.cu" "$HIP_SRC/csrc/kernels/topk/"
cp -a "$REPO/csrc/kernels/topk/adaptive_topk.h" "$HIP_SRC/csrc/kernels/topk/"

python3 - << PY
from pathlib import Path
from torch.utils.hipify import hipify_python

hip_dir = Path("$HIP_SRC")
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

cat > "$BUILD/bind_lightop.cpp" << 'EOF'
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
void topk_512_native_fused_interface(
    const at::Tensor& score,
    const at::Tensor& starts,
    const at::Tensor& ends,
    std::optional<at::Tensor> valid_lengths_opt,
    at::Tensor& output);
void topk_512_native_candidates_interface(
    const at::Tensor& score,
    std::optional<at::Tensor> valid_lengths_opt,
    at::Tensor& output);
}

PYBIND11_MODULE(lightop_tra112_v3, m) {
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
    m.def("topk_512_native_fused_interface", &at::native::topk_512_native_fused_interface,
          pybind11::arg("score"), pybind11::arg("starts"), pybind11::arg("ends"),
          pybind11::arg("valid_lengths") = std::nullopt, pybind11::arg("output"));
    m.def("topk_512_native_candidates_interface", &at::native::topk_512_native_candidates_interface,
          pybind11::arg("score"), pybind11::arg("valid_lengths") = std::nullopt,
          pybind11::arg("output"));
}
EOF

INCS=$(python3 - << 'PY'
import sysconfig
from torch.utils import cpp_extension
paths = list(cpp_extension.include_paths()) + [sysconfig.get_paths()['include']]
print(' '.join(f'-I{p}' for p in paths))
PY
)
LIB_DIR=$(python3 -c "import torch, os; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))")
PROJ_INCS="-I$REPO/csrc -I$REPO/csrc/include -I/opt/dtk/include"

COMMON_DEFS="-fPIC -D__HIP_PLATFORM_HCC__=1 -D__HIP_PLATFORM_AMD__=1 -DUSE_ROCM=1 -DCUDA_HAS_FP16=1 -DHIP_ENABLE_WARP_SYNC_BUILTINS -DTORCH_VERSION_OVER_110 -DTORCH_VERSION_OVER_290 -DTORCH_VERSION_OVER_2120"
HIP_FLAGS="-O3 -std=c++17 -w --offload-arch=gfx938 -fno-gpu-rdc --gpu-max-threads-per-block=1024 -mllvm -enable-num-vgprs-512=true -Rpass-analysis=kernel-resource-usage"

P1=""
P2=""
P3=""
if [ ! -f "$BUILD/fp4.o" ] || [ "$REPO/csrc/mqa_logits/paged/paged_mqa_logits_fp4.cu" -nt "$BUILD/fp4.o" ]; then
  hipcc $PROJ_INCS $INCS $COMMON_DEFS $HIP_FLAGS -c "$REPO/csrc/mqa_logits/paged/paged_mqa_logits_fp4.cu" -o "$BUILD/fp4.o" 2>&1 | tee "$BUILD/fp4.compile.log" &
  P1=$!
fi
if [ ! -f "$BUILD/topk.o" ] || [ "$REPO/csrc/kernels/topk/fuse_topk_transform.cu" -nt "$BUILD/topk.o" ] || [ "$REPO/csrc/kernels/topk/adaptive_topk.h" -nt "$BUILD/topk.o" ]; then
  hipcc -I"$HIP_SRC/csrc" -I"$HIP_SRC/csrc/kernels/topk" $PROJ_INCS $INCS $COMMON_DEFS $HIP_FLAGS -c "$HIP_SRC/csrc/kernels/topk/fuse_topk_transform.hip" -o "$BUILD/topk.o" 2>&1 | tee "$BUILD/topk.compile.log" &
  P2=$!
fi
if [ ! -f "$BUILD/bind.o" ] || [ "$BUILD/bind_lightop.cpp" -nt "$BUILD/bind.o" ]; then
  g++ -O3 -std=c++17 $PROJ_INCS $INCS $COMMON_DEFS -w -c "$BUILD/bind_lightop.cpp" -o "$BUILD/bind.o" 2>&1 &
  P3=$!
fi

[ -n "$P1" ] && wait $P1
[ -n "$P2" ] && wait $P2
[ -n "$P3" ] && wait $P3

g++ -shared "$BUILD/bind.o" "$BUILD/fp4.o" "$BUILD/topk.o" \
  -L"$LIB_DIR" -Wl,-rpath,"$LIB_DIR" -lc10 -lc10_hip -ltorch -ltorch_cpu -ltorch_hip -ltorch_python \
  -L/opt/dtk/lib -Wl,-rpath,/opt/dtk/lib -lamdhip64 \
  -o "$BUILD/lightop_tra112_v3.so"
echo "Built $BUILD/lightop_tra112_v3.so successfully!"
