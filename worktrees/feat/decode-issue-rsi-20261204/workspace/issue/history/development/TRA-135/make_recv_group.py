"""Arrange a local expert's rank counts in a wave and prefix-sum its segment offsets."""
import sys
from pathlib import Path
p=Path(sys.argv[1])
s=p.read_text()
a=s.index('void dispatch_recv_ipc_fast_body('); b=s.index('void\ndispatch_send_ipc_fast_kernel(',a)
part=s[a:b]
old='    const int experts_per_cta = (num_experts + num_sms - 1) / num_sms;'
new='''    const int locals_per_cta = (num_local_experts + num_sms - 1) / num_sms;
    const bool group_ranks = (num_ranks == 2 || num_ranks == 4 || num_ranks == 8) &&
                             locals_per_cta * num_ranks <= 64;
    const int experts_per_cta = group_ranks ? locals_per_cta * num_ranks :
                                             (num_experts + num_sms - 1) / num_sms;'''
assert part.count(old)==1
part=part.replace(old,new)
part=part.replace('const int src_rank = expert / num_local_experts;', 'const int src_rank = group_ranks ? expert % num_ranks : expert / num_local_experts;').replace('const int local_expert_idx = expert % num_local_experts;', 'const int local_expert_idx = group_ranks ? expert / num_ranks : expert % num_local_experts;')
part=part.replace('            begin_idx = atomicAdd(packed_recv_count + local_expert_idx, num_recv_tokens);','''            if (group_ranks) {
                // One contiguous group acquires all count flags for its local
                // expert. Reserve the packed ranges in source-rank order.
                int prefix = num_recv_tokens;
                for (int offset = 1; offset < num_ranks; offset *= 2) {
                    const int prev = __shfl_up(prefix, offset, kWarpSize);
                    if (src_rank >= offset)
                        prefix += prev;
                }
                begin_idx = prefix - num_recv_tokens;
                if (src_rank == num_ranks - 1)
                    packed_recv_count[local_expert_idx] = prefix;
            } else {
                begin_idx = atomicAdd(packed_recv_count + local_expert_idx, num_recv_tokens);
            }''')
assert part.count('group_ranks ? expert % num_ranks')==3
p.write_text(s[:a]+part+s[b:])
