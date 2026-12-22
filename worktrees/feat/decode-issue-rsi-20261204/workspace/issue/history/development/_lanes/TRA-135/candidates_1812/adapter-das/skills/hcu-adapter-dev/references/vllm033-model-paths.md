# vLLM 0.33 model paths on HCU

## GLM-5.2 W4A8 sparse FlashMLA

For a compatible SlimQuant checkpoint with explicit `--attention-backend FLASHMLA_SPARSE`,
Adapter selects the CLI-aware Core GLM implementation on gfx936 and gfx938. It
reuses `SparseAttnIndexer`, the existing Graph split and current-stream logical
top-k conversion. Use `--kv-cache-dtype fp8_ds_mla` for the sparse packed layout
with E4M3 NoPE and BF16 RoPE. Admission rejects an explicit `fp8_e5m2` request
before Core can normalize it to the packed dtype. Plugin provides checkpoint-driven
SlimQuant registration and AITER packed INT4 `moe_c`. [Adapter #268](https://github.com/HYGON-AI/adapter-das/pull/268) · [Plugin #578](https://github.com/HYGON-AI/vllm-plugin-das/pull/578)

Validate the main KV layout and the DSA index cache separately. Check the
effective backend, index conversion, native provider calls and both Graph modes.
The full checkpoint and 64/64 HumanEval at concurrency 64 were verified on
gfx936 TP8. The gfx938 qualification covers portable configuration and admission.
[Server command and evidence](https://github.com/HYGON-AI/adapter-das/pull/268#server-command)

## DeepSeek-R1 W4A8 dense FlashMLA and GLM-4.7 W8A8 FlashAttention

The gfx936 DeepSeek-R1 W4A8 recipe uses `--attention-backend FLASHMLA` with
`--kv-cache-dtype fp8_e5m2`. Adapter owns the dense registry entry, E5M2 writes
and prefix gather, per-token MTP causal lengths, and the Core-aligned persistent
block table. Plugin owns rank-local SlimQuant AITER EP. The TP8 + EP8 recipe was
checked with native operator numerics, changed-input replay and four live chat
requests. The gfx938 dense E4M3 path has separate portable qualification.
[Adapter #273](https://github.com/HYGON-AI/adapter-das/pull/273) · [Plugin #580 server command](https://github.com/HYGON-AI/vllm-plugin-das/pull/580#server-command)

The gfx936 GLM-4.7 W8A8 recipe selects ordinary `--attention-backend FLASH_ATTN`
with `fp8_e5m2`. The paged Triton dispatch for long multi-token Graph capture
lives in the Plugin-owned FlashAttention implementation and guards the DTK
16,384-token gather workspace. Verify the actual selected backend and run a
near-limit request after replay. The gfx936 run generated 24 tokens from a
131,000-token input.
[Plugin #584 server command and evidence](https://github.com/HYGON-AI/vllm-plugin-das/pull/584#server-command)

## HY4 Flash HiSparse and DFly5

Adapter supplies the native HIP residency and swap operations for HY4 through
the `ensure_hisparse_ops()` boundary. Plugin owns `HCUHiSparseConnector`, its
planner, and the early engine-config hook. Core owns scheduler limits and the
target block-table allocation. In the paired gfx936 TP4 text profile,
`--attention-config` supplies `hisparse_config` and `--kv-transfer-config`
selects the connector. The INT4 W4A8 checkpoint uses `fp8_ds_mla` KV in this
profile. Verify worker V2 selection, actual host-to-device KV
bytes, and changed-input replay with the shared target/draft slot storage sized
for both token budgets. The 64K model trial and the adapter-only provider suite
are separate evidence. [Adapter #229](https://github.com/HYGON-AI/adapter-das/pull/229) · [Plugin #549](https://github.com/HYGON-AI/vllm-plugin-das/pull/549) · [Plugin #554](https://github.com/HYGON-AI/vllm-plugin-das/pull/554)

For the gfx936 TP4 single-image profile, the Plugin's native V2 Graph path pairs
DFly5 with prefix caching and one image per prompt. It uses the device-resident
KV path, with video and encoder Graph disabled. Qualify with real image inputs
and image-sensitive prefix hits. [Plugin #560 server command and evidence](https://github.com/HYGON-AI/vllm-plugin-das/pull/560#server)
