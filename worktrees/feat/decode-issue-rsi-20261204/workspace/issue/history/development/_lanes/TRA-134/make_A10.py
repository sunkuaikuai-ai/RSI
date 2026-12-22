from pathlib import Path
d=Path('flashmla/csrc/gfx93/decode/sparse_fp8')
s=Path('sq6_final0.txt').read_text()
a=s.index('    #pragma unroll\n    for (int k = 0; k < 8;',s.index('const Element* head_q'))
b=s.index('    Tensor gK',a)
s=s[:a]+'''    if constexpr (Groups == 1) {
'''+s[a:b]+'    }\n'+s[b:]
a=s.index('                cute::gemm(tiled_mma, tSrQ(_,_,offset+k)')
b=s.index('\n',a)
s=s[:a]+'''                // Four waves read the same Q tile. A cached, short-lived
                // fragment leaves registers for a second paired CTA on the CU.
                using QWords = uint32_t __attribute__((ext_vector_type(4)));
                const auto* qwords = reinterpret_cast<volatile const QWords*>(head_q + (offset+k)*64);
                const QWords words[2] = {qwords[0], qwords[1]};
                #pragma unroll
                for (int j = 0; j < 16; ++j)
                    tSrQ(j,0,0) = Element::bitcast(static_cast<uint16_t>(words[j/8][(j/2)%4] >> (16*(j&1))));
                cute::gemm(tiled_mma, tSrQ(_,_,_0{}), tSrK(_,_,_0{}), acc_s);'''+s[b:]
(d/'sq6_shared.cuh').write_text(s)
p=d/'splitkv_mla.cuh'
s=Path('splitkv_final0.txt').read_text().replace('broadcast || (params.fixed_num_splits == 1 && 12 * partitions <= 64)', 'broadcast || params.fixed_num_splits == 1')
p.write_text(s)
