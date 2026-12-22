# vLLM CI Gates Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans in this session. Steps use checkbox syntax for tracking.

**Goal:** Add Adapter-owned vLLM upstream and real-server validation, with auditable results.

**Architecture:** Separate vLLM manifests and standard-library controllers reuse existing CI runners and result notification. Upstream tests run unchanged against installed DTK Core; model tests launch an owned vllm serve process group.

**Tech Stack:** Python standard library, pytest result plugin, Bash, GitHub Actions.

**Spec:** docs/superpowers/specs/2026-12-06-vllm-ci-gates-design.md (approved by user).

## Global Constraints

- All changes belong to Adapter. No Core, Plugin or upstream test modifications.
- Initial upstream binding is v0.33.0; record exact commit and selected source hashes.
- Empty selection, missing results, unexpected skips and timeouts never become PASS.
- L2 initially covers the existing three local Qwen models and four smoke gates; this is not a HumanEval/GPQA benchmark claim.
- L2 runs nightly/manually, not for routine PRs. Clean only owned processes.

## Review Focus

1. Upstream pytest imports must not shadow installed Core.
2. setup skips, collection errors and missing reports must fail even with rc=0.
3. A pre-existing server must not be mistaken for the newly launched process.
4. Model failures must emit all four gate states and preserve logs.
5. CI labels and notifications must distinguish frameworks and observe candidates.

## Task 1: L1.5 upstream execution

**Files:** tools/vllm_upstream_gate.py, tools/vllm_gate_pytest.py, tests/manifests/vllm_l15_v033.json, tests/adapter/test_ci_vllm_upstream.py.

**Interfaces:** validate_manifest(manifest), evaluate_result(expected, report, returncode), run(manifest, upstream, output). JSON artifacts include items, verdict, commands and source identities.

- [x] Write CPU tests for malformed manifests, mismatched source hashes, empty/missing/extra nodeids, skip/error/timeout and real report handling; observe RED first.
- [x] Implement manifest validation, installed runtime provenance, exact-nodeid collection and per-file execution with the pytest plugin.
- [x] Verify CPU contracts and collect the real upstream selection. Only hardware-verified cases may enter blocking.

## Task 2: L2 real-server execution

**Files:** tools/vllm_model_suite.py, tests/manifests/vllm_l2_models.json, tests/adapter/test_ci_vllm_models.py.

**Interfaces:** load_models(path), server_argv(case, model_root, port), judge_completion(response), run_case(case, options). Result contains G1-launch/G2-generation/G3-precision/G4-long and process/source provenance.

- [x] Write CPU tests using an owned fake HTTP process for launch, generation, anchor, long context, invalid JSON, missing weights and existing port; observe RED first.
- [x] Implement bounded readiness, warmup, robust JSON requests and exact owned-process-group cleanup, using vllm serve for real runs.
- [x] Verify all failure paths remain non-green and output artifacts survive exceptions.

## Task 3: CI integration and documentation

**Files:** .github/workflows/hcu-nightly-test.yml, .github/workflows/pr-hcu-test.yml, ci/feishu_notify.py, docs/ci.md, docs/frameworks/vllm-ci-gates.md, tests/manifests/cpu_contracts.json, workflow/notification regression tests.

- [x] Add regression tests for framework-specific jobs, explicit L2 resources, upstream source binding and notification result handling; observe RED first.
- [x] Wire L1.5 into PR vLLM execution and nightly; add a separate nightly/manual vLLM L2 job using existing installation logic.
- [x] Update result labels, command documentation and CPU classifications, then run L0 and all affected CPU tests.

## Task 4: Review and submission

- [x] Review the complete diff and resolve findings. Record source CPU and available hardware evidence separately.
- [ ] Publish a dedicated Ready MR when source checks pass, include runnable server/client/gate commands and any remaining hardware validation limitations.

## Execution rulings

The user approved implementation and MR submission. Execute inline without further workflow confirmation. Use a dedicated checkout; keep #293 fixture fixes separate. Do not consume occupied business GPUs for broad native/model tests.
