from pathlib import Path
d=Path('flashmla/csrc/gfx93/decode/sparse_fp8')
p=d/'sq6_shared.cuh';s=p.read_text()
a=s.index('    #pragma unroll\n    for (int k = 0; k < 8;',s.index('const Element* head_q'))
b=s.index('    Tensor gK',a)
s=s[:a]+'''    using QVec = unsigned __attribute__((ext_vector_type(4)));
    // One copy of the lower Q half per head group in LDS. All four waves
    // reuse it, leaving enough registers for a sixteen-wave CTA.
    QVec* qlds = reinterpret_cast<QVec*>(shared_memory + 32768) + grp_idx * 512 + lane_idx * 2;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const auto* src = reinterpret_cast<const QVec*>(head_q + k*64);
        if (Groups == 4 && k < 4) {
            if (loc_warp == 0) {
                qlds[k*128] = src[0];
                qlds[k*128+1] = src[1];
            }
        } else {
            const QVec words[2] = {src[0],src[1]};
            #pragma unroll
            for (int j = 0; j < 16; ++j)
                tSrQ(j,0,k) = Element::bitcast(uint16_t(words[j/8][(j/2)%4] >> (16*(j&1))));
        }
    }
    if constexpr (Groups == 4) __syncthreads();
'''+s[b:]
s=s.replace('                cute::gemm(tiled_mma, tSrQ(_,_,offset+k),','''                if constexpr (Groups == 4 && decltype(offset)::value == 0) {
                    const volatile QVec* src = qlds + k*128;
                    const QVec words[2] = {src[0], src[1]};
                    #pragma unroll
                    for (int j = 0; j < 16; ++j)
                        tSrQ(j,0,k) = Element::bitcast(uint16_t(words[j/8][(j/2)%4] >> (16*(j&1))));
                }
                cute::gemm(tiled_mma, tSrQ(_,_,offset+k),''')
p.write_text(s)
p=d/'splitkv_mla.cuh';p.write_text(p.read_text().replace('1024, 32768,','1024, 65536,'))
