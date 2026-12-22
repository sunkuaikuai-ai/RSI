from pathlib import Path
d=Path('flashmla/csrc/gfx93/decode/sparse_fp8')
p=d/'sq6_shared.cuh'
s=Path('sq6_A1.txt').read_text().replace('template<bool Flat>','template<bool Flat, int Groups>').replace('__launch_bounds__(512, 1)','__launch_bounds__(Groups * 256, 1)')
s=s.replace('    bool share', '    extern __shared__ char shared_memory[];\n    bool share',1).replace('j += 512','j += Groups * 256').replace('        share = !__syncthreads_or(differs);','''        auto* mismatch = reinterpret_cast<int*>(shared_memory);
        if (tidx == 0) *mismatch = 0;
        __syncthreads();
        if (__ballot(differs) && lane_idx == 0) atomicOr(mismatch, 1);
        __syncthreads();
        share = *mismatch == 0;
        __syncthreads();''')
s=s.replace('share ? grp_idx : int(blockIdx.x & 1)','share ? grp_idx % 2 : int(blockIdx.x & 1)').replace('(share ? int(blockIdx.x) : int(blockIdx.x & ~1u) + grp_idx)', '(share ? int(blockIdx.x) * (Groups/2) + grp_idx / 2 : int(blockIdx.x / 2) * Groups + grp_idx)')
s=s.replace('    extern __shared__ char shared_memory[];\n    auto& plan','    auto& plan')
i=s.index('        Element* s_q =')
e=s.index('    Tensor gK',i)
s=s[:i]+'''    const Element* head_q = q_ptr + int64_t(lane_idx & 15) * params.stride_q_h_q + col_idx * 16;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint4 words[2] = {reinterpret_cast<const uint4*>(head_q + k*64)[0],
                          reinterpret_cast<const uint4*>(head_q + k*64)[1]};
        #pragma unroll
        for (int j = 0; j < 16; ++j) tSrQ(j,0,k) = reinterpret_cast<Element*>(words)[j];
    }
'''+s[e:]
s=s.replace('Int<128>>, Stride', 'Int<Groups * 64>>, Stride').replace('shared_memory + 36864','shared_memory + 32768 + Groups*2048').replace('shared_memory + 37376','shared_memory + 32768 + Groups*2304')
i=s.index('        // Preserve the base')
e=s.index('        const uint64_t masked',i)
block=s[i:e]
# Separate shared planes for the two halves of a KV tile.
hi=s[s.index('        flash::__ds_read_m32x16_row_col_rrow_alt<0, 0, 2>'):s.index('        __syncthreads();\n        phase(std::false_type')]
lo=s[s.index('        flash::__ds_read_m32x16_row_col_rrow_alt<0, 0, 0>'):e]
a=block.index('            for (int j = 0; j < 2;')
b=block.index('            __syncthreads();',a)
fill=block[a:b].replace('int j = 0; j < 2;', 'int j = 0; j < 4/Groups;').replace('grp_idx * 2 + j','grp_idx * (4/Groups) + j').replace('tOsV(t&7','dst(t&7')
s=s[:i]+'''        // Stage the full 64x512 BF16 tile. The high 32 KiB becomes P/row
        // scratch after both groups have read their transposed V fragments.
        auto store_half = [&](auto High, auto& dst) {
            constexpr int offset = High ? 4 : 0;
'''+fill+'''        };
        auto hiK = make_tensor(make_smem_ptr(reinterpret_cast<Element*>(shared_memory + 32768)), BaseK::SmemLayoutK{});
        auto dst_hi = smem_thr_copy_K.partition_S(hiK);
        store_half(std::true_type{}, dst_hi);
        store_half(std::false_type{}, tOsV);
        __syncthreads();
        auto qk = [&](auto offset, auto& src) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                #pragma unroll
                for (int t = 0; t < 16; ++t) tSrK(t,0,0) = src(t&7,0,2*k+(t>>3));
                cute::gemm(tiled_mma, tSrQ(_,_,offset+k), tSrK(_,_,_0{}), acc_s);
            }
        };
        auto hiV = make_tensor(make_smem_ptr(reinterpret_cast<Element*>(shared_memory + 32768)), BaseK::SmemLayoutVtransposed{});
        auto src_hi = smem_thr_copy_V.partition_S(hiV);
        qk(Int<4>{}, dst_hi);
'''+hi.replace('(tOsVt,','(src_hi,')+'''        qk(Int<0>{}, tOsV);
'''+lo+s[e:]
p.write_text(s)
p=d/'splitkv_mla.cuh'
s=p.read_text()
i=s.index('            dim3 grid(4, 3, requests')
e=s.index('            CHECK_CUDA',i)
s=s[:i]+'''            const bool four = std::getenv("FLASH_MLA_SQ6_GROUP4") != nullptr;
            dim3 grid(four ? 2 : 4, 3, requests * params.fixed_num_splits);
            auto fn = four ? (flat ? sq6::flash_sq6_shared_kv<true,4> : sq6::flash_sq6_shared_kv<false,4>) :
                             (flat ? sq6::flash_sq6_shared_kv<true,2> : sq6::flash_sq6_shared_kv<false,2>);
            fn<<<grid, four ? 1024 : 512, 65536, params.stream>>>(params);
'''+s[e:]
p.write_text(s)
