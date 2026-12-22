#!/usr/bin/env python3
"""Replay the closest documented PCP8 workload with the local HCUSim wheel."""
import json

from hcusim.hcusim import hcusim


result = hcusim(
    framework='vllm', gpu='bw1101', model='deepseek_v4_1_flash_channel_int4_w4a8',
    prefill_tp=1, prefill_dp=1, prefill_pp=1, prefill_pcp=8, prefill_dcp=1,
    decode_tp=1, decode_dp=8, decode_pp=1, decode_pcp=1, decode_dcp=1,
    enable_expert_parallel=True, all2all_backend='deepep_high_throughput',
    batch_size=16, seq_len=65536, output_length=1, chunk_prefill_size=32768,
    prefix_cache_hit_rate=58880/65536, decoder_swa_bounded_replay=True,
    dspark_param='5', skip_memory_check=True,
)
print(json.dumps(result, default=str, indent=2))
