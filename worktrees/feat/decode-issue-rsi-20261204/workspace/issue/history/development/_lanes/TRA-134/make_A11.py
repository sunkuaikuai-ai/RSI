from pathlib import Path
d=Path('flashmla/csrc/gfx93/decode/sparse_fp8')
s=Path('sq6_final0.txt').read_text().replace('template<bool Flat, int Groups>','template<bool Flat, int Groups, bool SingleSplit>')
s=s.replace('const int split_idx = blockIdx.z / requests;','const int split_idx = SingleSplit ? 0 : blockIdx.z / requests;').replace('const int fixed_num_splits = params.fixed_num_splits;', 'const int fixed_num_splits = SingleSplit ? 1 : params.fixed_num_splits;')
s=s.replace('    if (start_block < end_block) fetch(start_block, tile);','    if constexpr (Groups != 4) {\n        if (start_block < end_block) fetch(start_block, tile);\n    }').replace('        const int token = tile.token;', '        if constexpr (Groups == 4) fetch(blk, tile);\n        const int token = tile.token;')
(d/'sq6_shared.cuh').write_text(s)
p=d/'splitkv_mla.cuh'
s=Path('splitkv_final0.txt').read_text()
a=s.index('            const bool pair = broadcast');b=s.index('            CHECK_CUDA_KERNEL_LAUNCH();',a)
s=s[:a]+'''            const bool pair = 12 * partitions <= 64 && (broadcast || params.fixed_num_splits == 1);
            const bool single = params.fixed_num_splits == 1;
            if (single && requests >= 6) {
                auto fn = flat ? sq6::flash_sq6_shared_kv<true,4,true> : sq6::flash_sq6_shared_kv<false,4,true>;
                fn<<<dim3(2,3,partitions), 1024, 32768, params.stream>>>(params);
            } else if (pair) {
                auto fn = single
                    ? (flat ? sq6::flash_sq6_shared_kv<true,2,true> : sq6::flash_sq6_shared_kv<false,2,true>)
                    : (flat ? sq6::flash_sq6_shared_kv<true,2,false> : sq6::flash_sq6_shared_kv<false,2,false>);
                fn<<<dim3(4,3,partitions), 512, 32768, params.stream>>>(params);
            } else {
                auto fn = flat ? sq6::flash_sq6_shared_kv<true,1,false> : sq6::flash_sq6_shared_kv<false,1,false>;
                fn<<<dim3(4,6,partitions), 256, 32768, params.stream>>>(params);
            }
'''+s[b:]
p.write_text(s)
