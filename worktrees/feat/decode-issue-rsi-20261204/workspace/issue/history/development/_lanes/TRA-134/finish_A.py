from pathlib import Path
d=Path('flashmla/csrc/gfx93/decode/sparse_fp8')
s=Path('sq6_A6.txt').read_text()
s=s.replace('// MODEL1 H64 on gfx938. Each eight-wave CTA decodes a KV tile once.\n// When two selector slices match, four waves consume it for each query.\n// Otherwise they consume it for two head tiles of the same query.', '''// MODEL1 H64 on gfx938. A pair of four-wave groups cooperatively
// decodes one 64-token KV tile. Matching selector slices use the tile
// for two queries; different slices use it for two head tiles. The
// single-group variant consumes its own decoded K directly in VGPRs.''')
s=s.replace('// VMCnt-preserving (lgkmcnt-only) group allreduce & P layout conversion so\n// prefetched global KV loads for blk+1 stay in flight across Softmax + PV!', '// Only LDS completion is required by the group reductions and P transpose.')
s=s.replace('    const int req = blockIdx.z / params.fixed_num_splits;\n    const int split_idx = blockIdx.z % params.fixed_num_splits;', '''    // Queue the first partition of every request before the shorter final
    // partitions. Output slots retain their original request/split order.
    const int requests = Flat ? params.b / 6 : params.b;
    const int split_idx = blockIdx.z / requests;
    const int req = blockIdx.z - split_idx * requests;''')
s=s.replace('    constexpr int plane = 0;\n','').replace('shared_memory + plane + ', 'shared_memory + ').replace('shared_memory + plane)', 'shared_memory)')
s=s.replace('        // Stage the full 64x512 BF16 tile. The high 32 KiB becomes P/row\n        // scratch after both groups have read their transposed V fragments.', '''        // Reuse the same 32 KiB for both halves of V, then for P and
        // the row reductions once all transposed V fragments are in VGPRs.''')
s=s.replace('        store_half(std::false_type{}, tOsV);\n', '''        store_half(std::false_type{}, tOsV);
        if constexpr (Groups == 2) {
            if (blk + 1 < end_block) fetch(blk + 1, tile);
        }
''')
s=s.replace('        __syncthreads();\n        if (blk + 1 < end_block) fetch(blk + 1, tile);', '''        __syncthreads();
        if constexpr (Groups == 1) {
            if (blk + 1 < end_block) fetch(blk + 1, tile);
        }''')
a=s.index('    for (int blk = start_block;'); b=s.index('    // ---- Epilogue',a)
s=s[:a]+s[a:b].replace('__syncthreads();','lds_barrier<Groups>();')+s[b:]
s=s.replace('template<bool Flat, int Groups>', '''template<int Groups>
__device__ __forceinline__ void lds_barrier() {
    if constexpr (Groups == 2) {
        asm volatile("s_waitcnt lgkmcnt(0) \\n\\t s_barrier" ::: "memory");
    } else {
        __syncthreads();
    }
}

template<bool Flat, int Groups>''')
s=s.replace('static constexpr int HEAD_DIM_NOPE = 448;\nstatic constexpr int HEAD_DIM_ROPE = 64;\n','').replace('using Fp8_storage = BaseK::Fp8_storage;\nusing bf16_storage = BaseK::bf16_storage;\n','').replace('\n\n\n','\n\n')
# All device-only helpers are specific to the AMD code object.
s=s.replace('namespace gfx93::decode::sparse_fp8::sq6 {','#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)\nnamespace gfx93::decode::sparse_fp8::sq6 {')+'#endif\n'
(d/'sq6_shared.cuh').write_text(s)
p=d/'splitkv_mla.cuh';s=p.read_text()
a=s.index('    if constexpr (MODEL_TYPE == ModelType::MODEL1 && NUM_HEADS == 64) {',s.index('void run_flash_fixed_splitkv_mla_fp8_sparse_kernel('))
b=s.index('    if (params.topk_length != nullptr)',a)
s=s[:a]+'''#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    if constexpr (MODEL_TYPE == ModelType::MODEL1 && NUM_HEADS == 64) {
        const bool flat = params.s_q == 1 && params.b % 6 == 0;
        const int requests = flat ? params.b / 6 : params.b;
        const char* enabled = std::getenv("FLASH_MLA_SQ6_SHARED_KV");
        if ((params.s_q == 6 || flat) && requests >= 2 && requests <= 8 &&
            params.topk == 128 && params.extra_topk == 512 && params.extra_kv &&
            params.page_block_size == 64 && params.extra_page_block_size == 64 &&
            params.stride_kv_row == 584 && params.stride_extra_kv_row == 584 &&
            reinterpret_cast<uintptr_t>(params.q) % 16 == 0 &&
            (params.stride_q_b | params.stride_q_h_q | params.stride_q_s_q) % 8 == 0 &&
            (!enabled || std::strcmp(enabled, "0") != 0) && current_device_is_gfx938()) {
            const bool broadcast = (flat ? params.stride_indices_b : params.stride_indices_s_q) == 0 &&
                (flat ? params.stride_extra_indices_b : params.stride_extra_indices_s_q) == 0;
            const int partitions = requests * params.fixed_num_splits;
            // A paired CTA serves two query/head tiles. Once its twelve CTAs
            // per partition overflow a 64-CU wave, the 256-thread kernel offers
            // a lighter tail. Broadcast selectors amortize the paired decode.
            const bool pair = broadcast || (params.fixed_num_splits == 1 && 12 * partitions <= 64);
            if (pair) {
                auto fn = flat ? sq6::flash_sq6_shared_kv<true,2> : sq6::flash_sq6_shared_kv<false,2>;
                fn<<<dim3(4,3,partitions), 512, 32768, params.stream>>>(params);
            } else {
                auto fn = flat ? sq6::flash_sq6_shared_kv<true,1> : sq6::flash_sq6_shared_kv<false,1>;
                fn<<<dim3(4,6,partitions), 256, 32768, params.stream>>>(params);
            }
            CHECK_CUDA_KERNEL_LAUNCH();
            return;
        }
    }
#endif
'''+s[b:];p.write_text(s)
