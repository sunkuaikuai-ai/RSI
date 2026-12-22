# GLM4 BF16 Linear NN layout
Default enabled for this model-local Plugin on gfx936, BF16 glm4, PP1. Core logical weight shape, parameter identity and loader metadata remain [N,K]; post-load storage is contiguous [K,N] viewed as [N,K]. Only selected UnquantizedLinearMethod instances use NN matmul/addmm; no global Core GEMM or loader replacement. Model lifecycle uses the paired Adapter synchronous uni/mp post-load seam. Batch invariant execution and PP>1 are refused; quantized GLM4 and other model types are not converted. This model-local extension needs the paired Adapter lifecycle API and installed Plugin entry-point metadata; do not infer arbitrary worker/executor compatibility.
Rollback in a fresh process: HCU_DISABLE_OPS=glm4_linear_nn bash test.sh. Changing the flag in a running process does not undo packed weights.
The paired Plugin uses `register_post_model_load(..., applies_to=...)` to select
the model before the shared Worker/executor admission. The optional synchronous
scope must return an exact boolean. Unselected owners do not trigger admission;
selected and unscoped owners still require the existing supported load boundary.
Callback/scope identities are jointly owned, and fork preserves both declarations.
This API remains framework-neutral; GLM4 model/hardware policy belongs to Plugin.

The Plugin leaves `enable_sleep_mode=True` on the Core layout so post-load
allocation cannot escape the weights pool. Its instance-local sharded export
passes a contiguous logical CPU snapshot to Core without replacing live state
dict tensors. This follow-up has CPU lifecycle and real Core export/load tests,
not a new full-model GPU export or sleep/wake result. Install the paired Plugin
and Adapter revisions together for the scoped callback API.
028 source: Plugin52c7bf4 linear.py, feature introduction3e119f0. Reuse official033 loaders and only transform after loading rather than copying the old Linear hierarchy.
Validation2026-12-09: TP2 FLASH_ATTN service and HumanEval145/164=88.41%, versus prior143/164=87.20%; same max_tokens30000, temperature0, top_p1, batch8, seed42. Full Graph/compile model execution succeeded. Real rank0/rank1 computation graphs reference glm4_nn.nn_gemm for QKV/o_proj/gate_up/down_proj. Component BF16 CPU/GPU, changed-input Graph, parameter identity/reload and actual Core QKV/merged/row parameter loaders at TP2/TP8 passed. Source evidence in model workspace tool/glm4-nn-validation; report run/20261209_151400/20261209_152837/reports/default_model/humaneval.json.
This qualifies this model/configuration and NN migration, not all028 shared optimizations, other checkpoints/topologies or a performance speedup. No controlled throughput/latency A/B was run. Retain the user's test.sh command array unchanged; test used physical2,3 and port8203 to preserve original service.


## Reproduce the validated serving configuration
Prepare the three-repo source environment and matched gfx936 native extensions first (the model workspace test.sh does this). Use the same `GLM4_PORT` in the serving and evaluation terminals; both examples default to 8202:

    export GLM4_PORT="${GLM4_PORT:-8202}"
    vllm serve /public/opendas/DL_DATA/llm-models/GLM-4-32B-0414 --tensor-parallel-size 2 --host 127.0.0.1 --port "${GLM4_PORT}" --served-model-name default_model --trust-remote-code --attention-backend FLASH_ATTN --enable-prefix-caching --max-model-len 32768 --max-num-batched-tokens 16384 --max-num-seqs 64

Model dtype resolves to BF16 and KV cache dtype to auto, exactly as the user's script. The NN validation used physical GPUs2,3 and port8203 to leave the baseline service alone. Core3e7a4fe40edcd2d4a3a19641c27413612dd3cb0d; Adapter base2a6f61963edd08ea9a3ec8b80c218a830db7dce4; Plugin base3be495445675bd018ebf75fdec6ecdeb71016d8d. Installed/native/source combinations remain separate qualification boundaries.

In the evaluation terminal, set `GLM4_PORT` to the same value before connecting.
The historical run's port 8203 is evidence only, not a second endpoint for this recipe.

    export GLM4_PORT="${GLM4_PORT:-8202}"
    evalscope eval --model default_model --api-url "http://127.0.0.1:${GLM4_PORT}/v1" --api-key EMPTY --eval-type openai_api --generation-config '{"timeout":6000,"max_tokens":30000,"temperature":0,"top_p":1}' --eval-batch-size 8 --timeout 6000 --limit 164 --work-dir /path/to/results --datasets humaneval --seed 42

AI assistance was used; human review is required before submission.
