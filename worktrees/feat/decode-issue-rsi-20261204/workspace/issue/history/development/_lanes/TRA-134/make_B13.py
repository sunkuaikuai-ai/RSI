from pathlib import Path
p=Path('lightop/csrc/mqa_logits/paged/paged_mqa_logits_fp4.cu');s=Path('fp4_B10.txt').read_text()
a=s.index('        // All waves derive');b=s.index('    } else if constexpr (Persistent)',a)
s=s[:a]+'''        r = end_r = blockIdx.y;
        begin_split = blockIdx.x;
        end_split = INT_MAX;
'''+s[b:]
a=s.index('template<bool Persistent, bool Packed');b=s.index('torch::Tensor paged_mqa_logits_fp4',a)
c=s[a:b].replace('for (int split = begin_split; split < stop; ++split)', 'for (int split = begin_split; split < stop; split += (RequestGrid ? int(gridDim.x) : 1))')
s=s[:a]+c+s[b:]
s=s.replace('            const unsigned groups = (routes + 7) / 8;\n','').replace('const dim3 request_grid((budget + groups - 1) / groups, groups);','const dim3 request_grid((budget + routes - 1) / routes, routes);')
p.write_text(s)
