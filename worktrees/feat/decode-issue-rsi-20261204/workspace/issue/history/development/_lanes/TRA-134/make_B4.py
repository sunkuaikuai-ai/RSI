from pathlib import Path
p=Path('lightop/csrc/mqa_logits/paged/paged_mqa_logits_fp4.cu')
s=p.read_text()
a=s.index('template<bool Persistent, bool Packed')
b=s.index('torch::Tensor paged_mqa_logits_fp4',a)
chunk=s[a:b]
chunk=chunk.replace('C = 3, G = R / C', 'C = Packed ? R : 3, G = R / C')
chunk=chunk.replace('                    if (base + tile * kTile >= reach) break;\n                    run_tile', '                    run_tile')
chunk=chunk.replace('                    if (base + tile * kTile >= reach) break;\n                    const int pk', '                    const int pk')
s=s[:a]+chunk+s[b:];p.write_text(s)
