from pathlib import Path
p=Path('flashmla/csrc/gfx93/decode/sparse_fp8/sq6_shared.cuh')
s=p.read_text()
a=s.index('    for (int blk = start_block;')
b=s.index('        auto acc_s =',a)
s=s[:a]+'''    // Load the next physical tile before computing softmax and PV on the
    // current one. Keep packed bytes in registers until a group consumes them.
    constexpr int Chunks = 4 / Groups;
    struct PackedTile {
        int token;
        uint2 scale;
        uint4 high[Chunks], low[Chunks], rope;
    };
    auto fetch = [&](int blk, PackedTile& next) {
        const bool e = blk >= num_orig_blocks;
        const int pos = (e ? blk - num_orig_blocks : blk) * 64 + loc_warp * 16 + (lane_idx & 15);
        next.token = pos < (e ? extra_len : topk_len) ? (e ? extra : main)[pos] : -1;
        const uint8_t *data, *scales;
        caches[e].token_ptrs(max(next.token,0), data, scales);
        next.scale = next.token < 0 ? uint2{} : *reinterpret_cast<const uint2*>(scales);
        #pragma unroll
        for (int j = 0; j < Chunks; ++j) {
            const int chunk = grp_idx * Chunks + j;
            next.low[j] = next.token < 0 ? uint4{} : *reinterpret_cast<const uint4*>(data + chunk*64 + col_idx*16);
            const uint8_t* high = chunk == 3 ? data + 448 + col_idx*32 : data + (4+chunk)*64 + col_idx*16;
            next.high[j] = next.token < 0 ? uint4{} : *reinterpret_cast<const uint4*>(high);
            if (chunk == 3) next.rope = next.token < 0 ? uint4{} : reinterpret_cast<const uint4*>(high)[1];
        }
    };
    PackedTile tile;
    if (start_block < end_block) fetch(start_block, tile);
    for (int blk = start_block; blk < end_block; ++blk) {
        const int token = tile.token;
'''+s[b:]
a=s.index('            for (int j = 0; j < 4/Groups;')
b=s.index('                if constexpr (Groups == 1)',a)
s=s[:a]+'''            #pragma unroll
            for (int j = 0; j < Chunks; ++j) {
                const int chunk = grp_idx * Chunks + j;
                const int k = offset + chunk;
                Element frag[16];
                if (High && k == 7) {
                    __builtin_memcpy(frag, &tile.high[j], 16);
                    __builtin_memcpy(frag + 8, &tile.rope, 16);
                } else {
                    uint4 words = High ? tile.high[j] : tile.low[j];
                    const float sf = unpack_e8m0(High ? tile.scale.y : tile.scale.x, chunk);
                    #pragma unroll
                    for (int t = 0; t < 4; ++t)
                        dequant_fp8x4_rtz(reinterpret_cast<const uint32_t*>(&words)[t], sf,
                                          frag[4*t], frag[4*t+1], frag[4*t+2], frag[4*t+3]);
                }
'''+s[b:]
s=s.replace('        const uint64_t masked', '        if (blk + 1 < end_block) fetch(blk + 1, tile);\n        const uint64_t masked')
s=s.replace('                if constexpr (Groups == 1) {\n                    for', '                if constexpr (Groups == 1) {\n                    #pragma unroll\n                    for').replace('                for (int t = 0; t < 16; ++t) dst','                #pragma unroll\n                for (int t = 0; t < 16; ++t) dst')
s=s.replace('        __syncthreads();\n    }\n    // ---- Epilogue','        asm volatile("s_waitcnt lgkmcnt(0) \\n\\t s_barrier" ::: "memory");\n    }\n    // ---- Epilogue')
p.write_text(s)
