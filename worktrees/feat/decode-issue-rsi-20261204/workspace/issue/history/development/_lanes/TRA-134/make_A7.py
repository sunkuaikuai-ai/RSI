from pathlib import Path
p=Path('flashmla/csrc/gfx93/decode/sparse_fp8/sq6_shared.cuh')
s=p.read_text()
s=s.replace('''        uint2 scale;
        uint4 high[Chunks], low[Chunks], rope;''','''        uint2 scale;
        const uint8_t* data;
        uint4 high[Chunks], rope;''')
s=s.replace('auto fetch = [&](int blk, PackedTile& next) {','auto read_token = [&](int blk) {')
s=s.replace('''        next.token = pos < (e ? extra_len : topk_len) ? (e ? extra : main)[pos] : -1;
        const uint8_t *data, *scales;''','''        return pos < (e ? extra_len : topk_len) ? (e ? extra : main)[pos] : -1;
    };
    auto fetch = [&](int blk, int tok, PackedTile& next) {
        const bool e = blk >= num_orig_blocks;
        next.token = tok;
        const uint8_t *data, *scales;''')
s=s.replace('        next.scale =', '        next.data = data;\n        next.scale =').replace('            next.low[j] = next.token < 0 ? uint4{} : *reinterpret_cast<const uint4*>(data + chunk*64 + col_idx*16);\n','')
s=s.replace('fetch(start_block, tile)', 'fetch(start_block, read_token(start_block), tile)').replace('        const int token = tile.token;', '''        const int next_tok = blk + 1 < end_block ? read_token(blk + 1) : -1;
        const int token = tile.token;
        uint4 low[Chunks];
        #pragma unroll
        for (int j = 0; j < Chunks; ++j) {
            low[j] = token < 0 ? uint4{} : *reinterpret_cast<const uint4*>(
                tile.data + (grp_idx*Chunks + j)*64 + col_idx*16);
        }''').replace('tile.low[j]', 'low[j]').replace('fetch(blk + 1, tile)', 'fetch(blk + 1, next_tok, tile)')
# The low V row-1 lies above the softmax scratch area (the baseline uses
# the same union); delay row-1 reads to avoid holding all V fragments live.
a=s.index('        flash::__ds_read_m32x16_row_col_alt<1, 0>');b=s.index('        __syncthreads();',a)
tail=s[a:b];s=s[:a]+s[b:]
s=s.replace('        cute::gemm(tiled_mma_o, tOrP(_, _, 0)',tail+'        cute::gemm(tiled_mma_o, tOrP(_, _, 0)')
p.write_text(s)
