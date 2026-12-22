from pathlib import Path
p=Path('flashmla/csrc/gfx93/decode/sparse_fp8/sq6_shared.cuh')
s=Path('sq6_A6.txt').read_text()
# Kernel wrapper checks uniform pair compatibility. If selectors differ but
# the partition sizes are identical, run two independent register-QK groups
# inside the same CTA. Inactive partitions of unequal length use head sharing.
s=s.replace('template<typename E0, typename L0, typename E1, typename L1, typename Op>','template<int Groups, typename E0, typename L0, typename E1, typename L1, typename Op>')
s=s.replace('const int group = threadIdx.x >> 8;', 'const int group = (threadIdx.x >> 8) % Groups;')
s=s.replace('struct M1GroupSoftmax {','template<int Groups>\nstruct M1GroupSoftmax {').replace('m1_group_allreduce(row_','m1_group_allreduce<Groups>(row_')
a=s.index('    const bool is_no_split =')
b=s.index('#endif\n}',a)
body=s[a:b].replace('    M1GroupSoftmax softmax;', '    M1GroupSoftmax<Groups> softmax;')
sig='''template<int Groups>
__device__ __forceinline__ void compute_sq6_tile(
        const SparseAttnDecodeParams& params, char* shared_memory,
        const int* main, const int* extra, int out_b, int out_sq, int head_start,
        int topk_len, int extra_len, int num_orig_blocks, int start_block, int end_block) {
    constexpr int BLOCK_M = 16;
    const int loc_tidx = threadIdx.x & 255, lane_idx = threadIdx.x & 63;
    const int grp_idx = Groups == 1 ? 0 : __builtin_amdgcn_readfirstlane(threadIdx.x >> 8);
    const int loc_warp = __builtin_amdgcn_readfirstlane(loc_tidx >> 6);
    const int col_idx = lane_idx >> 4;
    const int split_idx = blockIdx.z % params.fixed_num_splits;
    const int fixed_num_splits = params.fixed_num_splits;
'''
idx=s.index('template<bool Flat, int Groups>')
s=s[:idx]+sig+body+'}\n\n'+s[idx:a]+'''    if constexpr (Groups == 2) {
        if (!share && topk_len == second_main && extra_len == second_extra &&
            length(params.topk_length, b0, params.topk) == second_main &&
            length(params.extra_topk_length, b0, params.extra_topk) == second_extra) {
            const int sub = tidx >> 8;
            compute_sq6_tile<1>(params, shared_memory + sub * 32768,
                main + (sub-selector)*stride, extra + (sub-selector)*estride,
                Flat ? b0 + sub : req, Flat ? 0 : pair + sub, int(blockIdx.x)*16,
                topk_len, extra_len, num_orig_blocks, start_block, end_block);
            return;
        }
    }
    compute_sq6_tile<Groups>(params, shared_memory, main, extra, out_b, out_sq, head_start,
                           topk_len, extra_len, num_orig_blocks, start_block, end_block);
'''+s[b:]
p.write_text(s)
p=p.with_name('splitkv_mla.cuh')
p.write_text(p.read_text().replace('four ? 1024 : 512, 32768','four ? 1024 : 512, four ? 32768 : 65536'))
