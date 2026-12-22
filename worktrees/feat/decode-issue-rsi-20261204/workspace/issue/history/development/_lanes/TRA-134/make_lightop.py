from pathlib import Path
p=Path('lightop/csrc/kernels/topk/adaptive_topk.h')
s=p.read_text()
i=s.index('__device__ __forceinline__ uint32_t fast_key(')
s=s[:i]+s[i:].replace('__device__ __forceinline__ uint32_t fast_key','template <bool Indexer>\n__device__ __forceinline__ uint32_t fast_key',1)
i=s.index('  return (bits',i)
s=s[:i]+'''  if constexpr (Indexer) {
    // The indexer promotes all NaNs and treats both signed zeros as one rank.
    const uint32_t magnitude = bits & 0x7fffffffu;
    if (magnitude > 0x7f800000u) return UINT_MAX;
    if (magnitude == 0) return 0x80000000u;
  }
'''+s[i:]
i=s.index('template <bool SelectingID>\n__device__ uint32_t fast_refine_uncached_512')
a=s[i:].replace('fast_key(', 'fast_key<Indexer>(').replace('template <bool SelectingID>', 'template <bool SelectingID, bool Indexer>',1).replace('__device__ void fast_exact_select_uncached_512','template <bool Indexer>\n__device__ void fast_exact_select_uncached_512',1)
a=a.replace('fast_refine_uncached_512<true>', 'fast_refine_uncached_512<true, Indexer>').replace('fast_refine_uncached_512<false>', 'fast_refine_uncached_512<false, Indexer>').replace('      fast_exact_select_uncached_512(', '      fast_exact_select_uncached_512<Indexer>(')
a=a.replace('template <bool PhysicalPages>\n__global__ __launch_bounds__(fast_topk512_detail', 'template <bool PhysicalPages, bool Indexer = false>\n__global__ __launch_bounds__(fast_topk512_detail')
p.write_text(s[:i]+a)
p=Path('lightop/csrc/kernels/topk/fuse_topk_transform.cu')
s=p.read_text().replace('template <bool PhysicalPages>\nvoid launch_fast_topk512_impl', 'template <bool PhysicalPages, bool Indexer = false>\nvoid launch_fast_topk512_impl')
for k in ('proposal','compact','finalize'):
    s=s.replace(f'fast_topk512_{k}_kernel<PhysicalPages>',f'fast_topk512_{k}_kernel<PhysicalPages, Indexer>')
decl='bool try_indexer_topk512(const at::Tensor& scores, const at::Tensor& lengths, at::Tensor& ids)'
i=s.index('void topk_transform_ragged_v2_interface(')
s=s[:i]+decl+''' {
#ifdef USE_ROCM
  const char* enabled = std::getenv("LIGHTOP_INDEXER_RAW_TOPK512");
  if ((enabled && std::strcmp(enabled, "0") == 0) || !use_fast_topk512() ||
      scores.dim() != 2 || scores.size(1) <= 4096) return false;
  const auto rows = scores.size(0);
  TORCH_CHECK(scores.is_cuda() && scores.scalar_type() == at::kFloat &&
              scores.stride(1) == 1 && scores.stride(0) >= scores.size(1) &&
              scores.size(1) <= INT_MAX - 4096 && rows <= INT_MAX / 512,
              "Invalid indexer Top512 score layout");
  TORCH_CHECK(lengths.device() == scores.device() && lengths.scalar_type() == at::kInt &&
              lengths.dim() == 1 && lengths.size(0) == rows && lengths.is_contiguous(),
              "Expected one contiguous int32 prefix length per row");
  TORCH_CHECK(ids.device() == scores.device() && ids.scalar_type() == at::kInt &&
              ids.dim() == 2 && ids.size(0) == rows && ids.size(1) == 512 &&
              ids.is_contiguous() && !ids.is_alias_of(scores) && !ids.is_alias_of(lengths),
              "Expected independent contiguous int32 indexer output [rows,512]");
  const c10::cuda::CUDAGuard guard(scores.device());
  if (at::cuda::getCurrentDeviceProperties()->warpSize != 64) return false;
  launch_fast_topk512_impl<false, true>(
      scores, lengths.data_ptr<int>(), nullptr, nullptr, 0, 0, 0, nullptr, nullptr,
      ids.data_ptr<int>(), at::cuda::getCurrentCUDAStream().stream());
  return true;
#else
  return false;
#endif
}

'''+s[i:]
p.write_text(s)
p=Path('lightop/csrc/pybind/export.cpp')
s=p.read_text().replace('void topk_transform_ragged_v2_interface(',decl+';\nvoid topk_transform_ragged_v2_interface(',1)
i=s.index(' m.def("topk_transform_ragged_v2_interface"')
p.write_text(s[:i]+' m.def("try_indexer_topk512", &at::native::try_indexer_topk512);\n'+s[i:])
p=Path('adapter-das/hcu_adapter/kernels/indexer_topk_lightop.py')
s=p.read_text()
i=s.index('    pitch = max(k,')
s=s[:i]+'''    if valid_lengths is not None and k == 512 and width > 4096:
        from lightop import op
        native = getattr(op, 'try_indexer_topk512', None)
        if callable(native):
            indices = torch.empty((rows, k), dtype=torch.int32, device=logits.device)
            if native(logits, valid_lengths, indices):
                return indices
'''+s[i:]
p.write_text(s)
p=Path('../../TRA-134/build.sh')
s=p.read_text()
i=s.index('# 3. Compile')
s=s[:i]+'''if grep -q 'bool try_indexer_topk512(' "${LO_REPO}/csrc/kernels/topk/fuse_topk_transform.cu"; then
  sed -i '/^namespace at::native {/a bool try_indexer_topk512(const at::Tensor\& scores, const at::Tensor\& lengths, at::Tensor\& ids);' "${BUILD_LO}/bind_lightop.cpp"
  sed -i '/^PYBIND11_MODULE(_tra134_lightop, m) {/a\\    m.def("try_indexer_topk512", \&at::native::try_indexer_topk512);' "${BUILD_LO}/bind_lightop.cpp"
fi
'''+s[i:]
s=s.replace('op.TRA134_LIGHTOP = True','if hasattr(_tra134_op, "try_indexer_topk512"):\n    op.try_indexer_topk512 = _tra134_op.try_indexer_topk512\nop.TRA134_LIGHTOP = True')
p.write_text(s)
