from pathlib import Path
p=Path('lightop/csrc/mqa_logits/paged/paged_mqa_logits_fp4.cu')
s=Path('fp4_B3.txt').read_text()
s=s.replace('''        r = end_r = blockIdx.y;
        begin_split = 0;
        end_split = INT_MAX;''','''        // All waves derive the same interval from the live request lengths.
        // The public metadata may describe individual rows, pairs or requests.
        // For this small grid each lane owns one request in the prefix scan.
        int reach = 0;
        if (lane < a.routes) {
            #pragma unroll
            for (int i = 0; i < R; ++i)
                reach = max(reach, visible_len<64>(a, lane * R + i));
        }
        int prefix = (reach + kSplitKV - 1) / kSplitKV;
        #pragma unroll
        for (int d = 1; d < 8; d *= 2) {
            const int n = __shfl_up(prefix, d, 64);
            if (lane >= d) prefix += n;
        }
        const int total = __shfl(prefix, a.routes - 1, 64);
        const int start = int(int64_t(total) * blockIdx.x / gridDim.x);
        const int end = int(int64_t(total) * (blockIdx.x + 1) / gridDim.x);
        if (start == end) return;
        r = __popcll(__ballot(lane < a.routes && prefix <= start));
        end_r = __popcll(__ballot(lane < a.routes && prefix <= end));
        const int prev = __shfl(prefix, max(r-1, 0), 64);
        const int last = __shfl(prefix, max(end_r-1, 0), 64);
        begin_split = start - (r ? prev : 0);
        end_split = end - (end_r ? last : 0);''')
a=s.index('        if constexpr (RequestGrid) {\n            // Partition')
b=s.index('        const int stop',a);s=s[:a]+s[b:]
s=s.replace('if (persistent && use_request_grid()) {\n            unsigned stripes = (256 + routes - 1) / routes;\n            dim3 request_grid(stripes, static_cast<unsigned>(routes));','if (persistent && routes <= 8 && use_request_grid()) {\n            const dim3 request_grid(256);')
s=s.replace('(!use_request_grid() || batch64 > kPagedMqaLogitsFp4MaxScheduleRows)', '(!use_request_grid() || batch64 / 6 > 8)')
# Keep handling legacy (non-request) schedules for the general ABI as well.
p.write_text(s)
