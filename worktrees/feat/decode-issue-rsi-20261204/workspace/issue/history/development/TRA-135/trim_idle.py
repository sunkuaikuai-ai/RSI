from pathlib import Path
import sys
p=Path(sys.argv[1]);s=p.read_text()
a=s.index('#define DISPATCH_IPC_FAST_CASE')
old='        SETUP_LAUNCH_CONFIG(num_sms, kNumThreads, stream);'
assert old in s[a:]
s=s[:a]+s[a:].replace(old,'''        const int blocks = num_ranks == 1 && phases == LOW_LATENCY_SEND_PHASE                   \\
                         ? min(num_sms, max(1, num_tokens)) : num_sms;                          \\
        SETUP_LAUNCH_CONFIG(blocks, kNumThreads, stream);''',1)
a=s.index('#define LAUNCH_COMBINE_RECV_IPC_FAST')
old='        SETUP_LAUNCH_CONFIG(num_sms, kRecvThreads, stream);'
s=s[:a]+s[a:].replace(old,'''        const int64_t chunks = static_cast<int64_t>(num_combined_tokens) * (H / 512);           \\
        const int blocks = num_ranks == 1 && !has_stats                                         \\
                         ? static_cast<int>(min(static_cast<int64_t>(num_sms),                   \\
                             max(int64_t{1}, (chunks+kRecvWarps-1)/kRecvWarps))) : num_sms;     \\
        SETUP_LAUNCH_CONFIG(blocks, kRecvThreads, stream);''',1)
p.write_text(s)
