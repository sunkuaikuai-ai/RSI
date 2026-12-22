#!/usr/bin/env bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd -P)
lane=$(cd "$d/../_lanes/TRA-136" && pwd -P)
cd "$lane"
result=$(mktemp -d "$d/verify_XXXXXXXX")
echo "Verification logs: $result"
run() {
    local name=$1
    shift
    if "$d/run_card.sh" "$@" > "$result/$name.log" 2>&1; then
        echo "$name PASS"
    else
        local rc=$?
        echo "$name FAIL ($rc)" >&2
        return "$rc"
    fi
}
case "${1:-}" in
    build)
        run build_base bash "$d/build_base.sh"
        run columns_exact_build env STAGE2_VARIANT=columns_exact bash "$d/build_stationary.sh"
        for name in mhc_coop mhc_coop_fixed wo_coop wo_scoped wo_ticket weight_bandwidth; do
            run "${name}_rebuild" bash "$d/build_probe.sh" "$name"
        done
        ;;
    checkpoint)
        run checkpoint_base python -S "$d/cold_graph.py" --checkpoint A
        run columns_exact_l1 env STAGE2_VARIANT=columns_exact python "$d/stationary.py"
        run checkpoint_columns_exact_l1 env STAGE2_VARIANT=columns_exact TRA136_MHC_KERNEL=mhc_coop_fixed python "$d/checkpoint_l1.py"
        run checkpoint_columns_exact_cold env STAGE2_VARIANT=columns_exact bash "$d/with_stage2.sh" python -S "$d/cold_graph.py" --shipped --checkpoint A
        run wo_cold_checkpoint_base python -S "$d/cold_graph.py" --checkpoint B
        run wo_checkpoint_l1 env TRA136_WO_KERNEL=wo_scoped python "$d/wo_checkpoint_l1.py"
        ;;
    graph)
        run graph_nodes_final env HIP_GRAPH_ACCUMULATE_DISPATCH=0 python "$d/graph_nodes.py"
        ;;
    suites)
        run vllm_tests python -m pytest -p no:cacheprovider --rootdir="$lane/vllm-hcu" --basetemp="$lane/ext_cache/tmp/pytest_vllm" -q vllm-hcu/tests/vllm033/{test_dsv41_dspark_context_kv.py,gfx938/test_dspark_ct_fusions.py,gfx938/test_dspark_qkv_split_hcu.py,gfx938/test_router_stagger_contract_hcu.py,gfx938/test_target_uniform_router.py}
        run adapter_tests python -m pytest -p no:cacheprovider --rootdir="$lane/adapter-das" --basetemp="$lane/ext_cache/tmp/pytest_adapter" -q adapter-das/tests/kernels/{test_router_stagger.py,test_dsv41_grouped_int8_tiles.py}
        ;;
    extra)
        run extra_suites bash "$d/with_stage2.sh" python -m pytest -p no:cacheprovider --basetemp="$lane/ext_cache/tmp/pytest_extra" -q adapter-das/tests/adapter/{test_mhc_stage2_routing.py,test_vllm_mhc_bridge.py} vllm-hcu/tests/vllm033/test_swa_cache_layer_split.py
        ;;
    swa)
        run swa_base python "$d/swa_check.py"
        run swa_final python "$d/swa_check.py" --candidate
        ;;
    cold)
        run cold_base python -S "$d/cold_graph.py" A B C1 C2
        run cold_candidate python -S "$d/cold_graph.py" --candidate A B C1 C2
        ;;
    uniform)
        run uniform_base env VLLM_MOE_ROUTING_SIMULATION_STRATEGY=uniform_random python -S "$d/cold_graph.py" S
        run uniform_candidate env VLLM_MOE_ROUTING_SIMULATION_STRATEGY=uniform_random python -S "$d/cold_graph.py" --shipped S
        ;;
    binding)
        run draft_binding_worker env HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 VLLM_PLUGINS=hcu_adapter HCU_ADAPTER_HOST=vllm VLLM_HCU_USE_CUSTOM_OPS=1 VLLM_USE_V2_MODEL_RUNNER=1 VLLM_HCU_DSPARK_ALLOW_DECODE_BENCH=1 python "$d/draft_binding.py"
        ;;
    l1)
        run mhc_coop_graph python "$d/mhc_probe.py"
        run wo_l1 python "$d/wo_probe.py"
        ;;
    *) echo 'expected build | suites | swa | cold | binding | l1 | checkpoint | graph | extra | uniform' >&2; exit 2;;
esac
