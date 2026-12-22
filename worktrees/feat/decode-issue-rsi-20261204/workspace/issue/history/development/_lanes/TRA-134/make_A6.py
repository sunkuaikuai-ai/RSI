from pathlib import Path
p=Path('flashmla/csrc/gfx93/decode/sparse_fp8/sq6_shared.cuh')
s=p.read_text().replace('grp_idx = __builtin','grp_idx = Groups == 1 ? 0 : __builtin')
s=s.replace('constexpr int plane = Groups == 1 ? 0 : 32768;', 'constexpr int plane = 0;')
s=s.replace('        if constexpr (Groups != 1) store_half(std::false_type{}, tOsV);\n','')
s=s.replace('''        if constexpr (Groups == 1) {
            __syncthreads();
            store_half(std::false_type{}, tOsV);
            __syncthreads();
        } else {
''','''        __syncthreads();
        store_half(std::false_type{}, tOsV);
        __syncthreads();
        if constexpr (Groups != 1) {
''')
start=s.index('        // ---- PV (interleaved')
end=s.index('        asm volatile',start)
pv=s[start:end]
before=''.join(l+'\n' for l in pv.splitlines() if 'row_col_alt' in l)
s=s[:start]+''.join(l+'\n' for l in pv.splitlines() if 'cute::gemm' in l)+s[end:]
s=s.replace('        __syncthreads();\n        if (blk + 1',before+'        __syncthreads();\n        if (blk + 1')
p.write_text(s)
p=p.with_name('splitkv_mla.cuh')
p.write_text(p.read_text().replace('four ? 1024 : 512, 65536','four ? 1024 : 512, 32768'))
