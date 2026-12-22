import subprocess
from pathlib import Path
p=Path('lightop/csrc/mqa_logits/paged/paged_mqa_logits_fp4.cu')
s=subprocess.check_output(['git','-C','lightop','show','phase2-base:'+str(p.relative_to('lightop'))],text=True)
i=s.index('// H=32, R=6 VGPR')
s=s[:i]+'''// The MMAC emits four heads per lane at stride four. Transpose the
// weights once per request so each group can read an aligned vector.
template<bool Packed>
__device__ __forceinline__ float req6_head_sum(const floatx4 (&acc)[2],
                                              const float* w, int group) {
    if constexpr (!Packed) return head_sum_lds<2>(acc, w, group);
    using F2 = float __attribute__((ext_vector_type(2)));
    F2 sum = {0.f, 0.f};
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        floatx4 weight = reinterpret_cast<const floatx4*>(w)[h * 4 + group];
        floatx4 v = __builtin_elementwise_max(acc[h], floatx4{0.f,0.f,0.f,0.f});
        sum = __builtin_elementwise_fma(v.xy, weight.xy, sum);
        sum = __builtin_elementwise_fma(v.zw, weight.zw, sum);
    }
    float result = sum.x + sum.y;
    result += __shfl_xor(result, 16, 64);
    result += __shfl_xor(result, 32, 64);
    return result;
}

'''+s[i:]
i=s.index('// H=32, R=6 VGPR')
a=s[i:].replace('template<bool Persistent>', 'template<bool Persistent, bool Packed = false>',1).replace('__shared__ float s_w[R][H];','__shared__ __align__(16) float s_w[R][H];',1)
a=a.replace('for (int idx = tid; idx < R * H; idx += 256)\n                s_w[idx / H][idx % H] = a.weights[(first + idx / H) * a.w_stride + (idx % H)];','''for (int idx = tid; idx < R * H; idx += 256) {
                const int h = idx % H;
                const int dest = Packed ? (h & 16) + ((h & 3) << 2) + ((h & 15) >> 2) : h;
                s_w[idx / H][dest] = a.weights[(first + idx / H) * a.w_stride + h];
            }''',1)
a=a.replace('head_sum_lds<HT>(acc[ci]', 'req6_head_sum<Packed>(acc[ci]').replace('head_sum_lds<HT>(acc,','req6_head_sum<Packed>(acc,')
a=a.replace('if (persistent) fp4_paged_logits_req6_gfx938<true>','''const char* packed = std::getenv("LIGHTOP_FP4_PACKED_REDUCE");
        if (persistent && (!packed || packed[0] != '0')) {
            fp4_paged_logits_req6_gfx938<true,true><<<grid, 256, 0, stream>>>(a);
        } else if (persistent) fp4_paged_logits_req6_gfx938<true>''')
p.write_text(s[:i]+a)
