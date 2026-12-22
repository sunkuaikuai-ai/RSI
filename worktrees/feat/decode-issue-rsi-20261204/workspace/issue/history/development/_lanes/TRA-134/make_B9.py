from pathlib import Path
p=Path('lightop/csrc/mqa_logits/paged/paged_mqa_logits_fp4.cu')
s=Path('fp4_final0.txt').read_text().replace('const dim3 request_grid((256 + groups - 1) / groups, groups);','''const char* tune = std::getenv("TRA134_TUNE_CTAS");
            const unsigned budget = tune ? std::max(64, std::min(2048, std::atoi(tune))) : 256;
            const dim3 request_grid((budget + groups - 1) / groups, groups);''')
# Move the per-split exponents to the slow-path LDS table only when needed.
# q_pq is uniform within a wave; let the slow path read shared q metadata
# rather than keeping q_pq live across a rare BF16 iteration.
s=s.replace('const int ei = q_pq[i] + pk - 127;', 'const int ei = s_q_pq[i] + pk - 127;')
p.write_text(s)
