from pathlib import Path
p=Path('flashmla/csrc/gfx93/decode/sparse_fp8/sq6_shared.cuh')
s=p.read_text()
s=s.replace('bool share = topk_len ==', 'bool share = Groups != 1 && topk_len ==')
s=s.replace('const int pair = blockIdx.y * 2;', 'const int pair = Groups == 1 ? blockIdx.y : blockIdx.y * 2;')
s=s.replace('const int b1 = b0 + Flat;', 'const int b1 = b0 + (Flat && Groups != 1);')
s=s.replace('const int query = share ?', 'const int query = Groups == 1 ? 0 : share ?').replace('const int head_start = (share ?', 'const int head_start = (Groups == 1 ? int(blockIdx.x) : share ?')
s=s.replace('    auto sP =', '    constexpr int plane = Groups == 1 ? 0 : 32768;\n    auto sP =').replace('shared_memory + 32768', 'shared_memory + plane')
s=s.replace('                for (int t = 0; t < 16; ++t) dst', '''                if constexpr (Groups == 1) {
                    for (int t = 0; t < 16; ++t) tSrK(t,0,0) = frag[t];
                    cute::gemm(tiled_mma, tSrQ(_,_,k), tSrK(_,_,_0{}), acc_s);
                }
                for (int t = 0; t < 16; ++t) dst''')
s=s.replace('        store_half(std::false_type{}, tOsV);','        if constexpr (Groups != 1) store_half(std::false_type{}, tOsV);')
s=s.replace('        qk(Int<4>{}, dst_hi);','        if constexpr (Groups != 1) qk(Int<4>{}, dst_hi);')
s=s.replace('        qk(Int<0>{}, tOsV);','''        if constexpr (Groups == 1) {
            __syncthreads();
            store_half(std::false_type{}, tOsV);
            __syncthreads();
        } else {
            qk(Int<0>{}, tOsV);
        }''')
p.write_text(s)
p=p.with_name('splitkv_mla.cuh')
s=p.read_text().replace('            dim3 grid(four', '''            const bool one = std::getenv("FLASH_MLA_SQ6_GROUP1") != nullptr;
            if (one) {
                auto fn = flat ? sq6::flash_sq6_shared_kv<true,1> : sq6::flash_sq6_shared_kv<false,1>;
                fn<<<dim3(4,6,requests * params.fixed_num_splits), 256, 32768, params.stream>>>(params);
                CHECK_CUDA_KERNEL_LAUNCH();
                return;
            }
            dim3 grid(four''')
p.write_text(s)
