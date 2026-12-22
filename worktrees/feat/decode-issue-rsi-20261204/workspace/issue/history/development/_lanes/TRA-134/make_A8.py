from pathlib import Path
p=Path('flashmla/csrc/gfx93/decode/sparse_fp8/sq6_shared.cuh')
s=Path('sq6_A6.txt').read_text()
s=s.replace('        if (blk + 1 < end_block) fetch(blk + 1, tile);\n','')
s=s.replace('        store_half(std::false_type{}, tOsV);\n', '        store_half(std::false_type{}, tOsV);\n        if (blk + 1 < end_block) fetch(blk + 1, tile);\n')
a=s.index('    for (int blk = start_block;')
b=s.index('    // ---- Epilogue',a)
s=s[:a]+s[a:b].replace('__syncthreads();', 'asm volatile("s_waitcnt lgkmcnt(0) \\n\\t s_barrier" ::: "memory");')+s[b:]
p.write_text(s)
