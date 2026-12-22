from pathlib import Path
d = Path('flashmla/csrc/gfx93/decode/sparse_fp8')
ref = Path('../TRA-112-v4')/d/'model1_h64_opt.cuh'
lines = ref.read_text().splitlines(True)
def part(a,b): return ''.join(lines[a-1:b])
s = '''#pragma once
// MODEL1 H64 on gfx938. Each eight-wave CTA decodes a KV tile once.
// When two selector slices match, four waves consume it for each query.
// Otherwise they consume it for two head tiles of the same query.
namespace gfx93::decode::sparse_fp8::sq6 {

''' + part(29,188)
s=s[:s.index('template<int',s.index('struct KvAddrHelper'))] if 'template<int' in s[s.index('struct KvAddrHelper'):] else s
s=s[:s.rindex('};')+3]
s += r'''
template<bool Flat>
__global__ void __launch_bounds__(512, 1)
flash_sq6_shared_kv(const SparseAttnDecodeParams params) {
#if defined(__gfx938__)
    constexpr int BLOCK_M = 16;
    const int tidx = threadIdx.x, lane_idx = tidx & 63, loc_tidx = tidx & 255;
    const int grp_idx = __builtin_amdgcn_readfirstlane(tidx >> 8);
    const int loc_warp = __builtin_amdgcn_readfirstlane(loc_tidx >> 6);
    const int col_idx = lane_idx >> 4;
    const int req = blockIdx.z / params.fixed_num_splits;
    const int split_idx = blockIdx.z % params.fixed_num_splits;
    const int pair = blockIdx.y * 2;
    const int b0 = Flat ? 6 * req + pair : req;
    const int b1 = b0 + Flat;
    const int64_t stride = Flat ? params.stride_indices_b : params.stride_indices_s_q;
    const int64_t estride = Flat ? params.stride_extra_indices_b : params.stride_extra_indices_s_q;
    const int* main = params.indices + int64_t(b0) * params.stride_indices_b
                    + (Flat ? 0 : pair * stride);
    const int* extra = params.extra_indices + int64_t(b0) * params.stride_extra_indices_b
                     + (Flat ? 0 : pair * estride);
    auto length = [](const int* lengths, int b, int capacity) {
        return lengths ? min(max(lengths[b], 0), capacity) : capacity;
    };
    int topk_len = length(params.topk_length, b0, params.topk);
    int extra_len = length(params.extra_topk_length, b0, params.extra_topk);
    const int second_main = length(params.topk_length, b1, params.topk);
    const int second_extra = length(params.extra_topk_length, b1, params.extra_topk);
    const int fixed_num_splits = params.fixed_num_splits;
    auto partition = [&](int ml, int el, int& orig, int& begin, int& end) {
        orig = max(1, (ml + 63) / 64);
        const int tiles = orig + (el + 63) / 64;
        const int per = (tiles + fixed_num_splits - 1) / fixed_num_splits;
        begin = split_idx * per;
        end = min(tiles, begin + per);
    };
    int num_orig_blocks, start_block, end_block;
    partition(topk_len, extra_len, num_orig_blocks, start_block, end_block);
    bool share = topk_len == second_main && extra_len == second_extra;
    if (share && (stride || estride)) {
        bool differs = false;
        for (int j = start_block * 64 + tidx; j < end_block * 64; j += 512) {
            const int k = j - num_orig_blocks * 64;
            if (k < 0 && stride && j < topk_len) differs |= main[j] != main[stride+j];
            if (k >= 0 && estride && k < extra_len) differs |= extra[k] != extra[estride+k];
        }
        share = !__syncthreads_or(differs);
    }
    const int query = share ? grp_idx : int(blockIdx.x & 1);
    const int head_start = (share ? int(blockIdx.x) : int(blockIdx.x & ~1u) + grp_idx) * 16;
    const int out_b = Flat ? b0 + query : req;
    const int out_sq = Flat ? 0 : pair + query;
    const int selector = share ? 0 : query;
    main += selector * stride;
    extra += selector * estride;
    if (selector) {
        topk_len = second_main;
        extra_len = second_extra;
        partition(topk_len, extra_len, num_orig_blocks, start_block, end_block);
    }
    const bool is_no_split = fixed_num_splits == 1;
    extern __shared__ char shared_memory[];
    auto& plan = *reinterpret_cast<BaseK::SharedMemoryPlan*>(shared_memory);
'''
s+=part(428,439) # check generated header
s=s[:s.index('    // Both WG0') ] if '    // Both WG0' in s else s
s=s[:s.index('    if constexpr (GROUPS')] if '    if constexpr (GROUPS' in s else s
s+=part(441,476)
s=s[:s.index('    } else {\n        auto tSgQ')] if '    } else {\n        auto tSgQ' in s else s
s+=part(482,509)
s=s[:s.index('    Element* sP_ptr')] if '    Element* sP_ptr' in s else s
s+=r'''
    auto sP = make_tensor(make_smem_ptr(reinterpret_cast<Element*>(shared_memory + 32768) + grp_idx * 1024), BaseK::SmemLayoutP{});
    using Rows = Layout<Shape<Int<128>>, Stride<_1>>;
    auto sRow_max = make_tensor(make_smem_ptr(reinterpret_cast<float*>(shared_memory + 36864)), Rows{});
    auto sRow_sum = make_tensor(make_smem_ptr(reinterpret_cast<float*>(shared_memory + 37376)), Rows{});
    KvAddrHelper caches[2];
    caches[0].init(params, false);
    caches[1].init(params, true);
    auto tScS = thr_mma.partition_C(make_identity_tensor(Shape<Int<16>, Int<64>>{}));
    for (int blk = start_block; blk < end_block; ++blk) {
        const bool e = blk >= num_orig_blocks;
        const int pos = (e ? blk - num_orig_blocks : blk) * 64 + loc_warp * 16 + (lane_idx & 15);
        const int token = pos < (e ? extra_len : topk_len) ? (e ? extra : main)[pos] : -1;
        const uint8_t *data, *scales;
        caches[e].token_ptrs(max(token,0), data, scales);
        uint2 scale = token < 0 ? uint2{0,0} : *reinterpret_cast<const uint2*>(scales);
        auto acc_s = partition_fragment_C(tiled_mma, Shape<Int<16>, Int<64>>{});
        clear(acc_s);
        // Preserve the base MMAC reduction order (4..7, then 0..3).
        // Both wave groups issue independent halves of the same KV load.
        auto phase = [&](auto High) {
            constexpr int offset = High ? 4 : 0;
            for (int j = 0; j < 2; ++j) {
                const int chunk = grp_idx * 2 + j;
                const int k = offset + chunk;
                Element frag[16];
                if (High && k == 7) {
                    auto* rope = reinterpret_cast<const uint4*>(data + 448 + col_idx*32);
                    uint4 words[2] = {};
                    if (token >= 0) { words[0] = rope[0]; words[1] = rope[1]; }
                    __builtin_memcpy(frag, words, 32);
                } else {
                    uint4 words = {};
                    if (token >= 0) words = *reinterpret_cast<const uint4*>(data + k*64 + col_idx*16);
                    const float sf = unpack_e8m0(High ? scale.y : scale.x, chunk);
                    for (int t = 0; t < 4; ++t)
                        dequant_fp8x4_rtz(reinterpret_cast<const uint32_t*>(&words)[t], sf,
                                          frag[4*t], frag[4*t+1], frag[4*t+2], frag[4*t+3]);
                }
                for (int t = 0; t < 16; ++t) tOsV(t&7,0,2*chunk+(t>>3)) = frag[t];
            }
            __syncthreads();
            for (int k = 0; k < 4; ++k) {
                for (int t = 0; t < 16; ++t) tSrK(t,0,0) = tOsV(t&7,0,2*k+(t>>3));
                cute::gemm(tiled_mma, tSrQ(_,_,offset+k), tSrK(_,_,_0{}), acc_s);
            }
        };
        phase(std::true_type{});
'''
s+=part(743,751)
s=s[:s.rindex('flash::__ds_read_m32x16_row_col_rrow_alt<1, 3, 3>')]+ 'flash::__ds_read_m32x16_row_col_rrow_alt<1, 3, 3>(tOsVt, tOrVt_copy_view);\n'
s+='        __syncthreads();\n        phase(std::false_type{});\n'+part(895,898)
s+='        __syncthreads();\n        const uint64_t masked = __ballot(token < 0);\n'+part(925,948)
s+='        __syncthreads();\n    }\n'+part(968,1036)
s=s.replace('M1OPT_L2E_F','1.442695041F')
s+='\n} // namespace gfx93::decode::sparse_fp8::sq6\n'
(d/'sq6_shared.cuh').write_text(s)
