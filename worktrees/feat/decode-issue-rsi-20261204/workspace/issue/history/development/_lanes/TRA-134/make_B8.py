from pathlib import Path
p=Path('lightop/csrc/mqa_logits/paged/paged_mqa_logits_fp4.cu')
s=p.read_text()
s=s.replace('const int start = int(int64_t(total) * blockIdx.x / gridDim.x);\n        const int end = int(int64_t(total) * (blockIdx.x + 1) / gridDim.x);', '''const int shift = __ffs(gridDim.x) - 1;
        const int start = int((uint64_t(total) * blockIdx.x) >> shift);
        const int end = int((uint64_t(total) * (blockIdx.x + 1)) >> shift);''')
s=s.replace('const dim3 request_grid((256 + groups - 1) / groups, groups);','const unsigned target = (256 + groups - 1) / groups;\n            const dim3 request_grid(1u << (31 - __builtin_clz(target)), groups);')
a=s.index('template<bool Persistent, bool Packed');b=s.index('torch::Tensor paged_mqa_logits_fp4',a)
chunk=s[a:b].replace('if (loaded != first) {','if (RequestGrid || loaded != first) {').replace('            loaded = first;', '            if constexpr (!RequestGrid) loaded = first;')
p.write_text(s[:a]+chunk+s[b:])
