#!/usr/bin/env python3
"""Generate the two RSI plans and source manifests entirely offline."""

import argparse
import ast
import difflib
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[4]
PLUGIN = WORKSPACE.parent / 'vllm-hcu'
PREFIX = 'adapter_extension/src/'
PREPARE = 'hcu_vllm_das.moe.ct_w4a8_prepare'
EXPERTS = 'hcu_vllm_das.moe.ct_w4a8_runtime'
RUNNER = 'hcu_vllm_das.dsv41.w4a8_profile'
SCATTER = 'hcu_vllm_das.moe.ct_w4a8_fixed_int8_scatter'
PLUGIN_SHA = '947c66a38e6e539961da3640e49b04ba48da2dae'
ADAPTER_SHA = '6a1648f1389a5aeb3ca8bf8886215ccccdb494ba'
CORE_SHA = 'ac16089b56c7b870d45c377adedb673c2342ae77'
DEEPEP_SHA = '70d2b2301fe2832745870bfd180dc30112652bdf'
TXN = 'txn-a6cf8a0d'
ANCHORED = {
    PREPARE: ('HcuCTHTPrepareAndFinalize._dispatch_fixed',),
    EXPERTS: ('HcuCTContiguousExperts.apply',),
    RUNNER: ('W4A8PcpProfileRunner.execute_model',),
}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def git(repo, *args):
    return subprocess.check_output(['git', '-C', str(repo), *args])


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + '\n')


def path_for(module):
    return PREFIX + module.replace('.', '/') + '.py'


def replace(text, anchor, replacement):
    if text.count(anchor) != 1:
        raise ValueError(f'Unexpected source anchor {anchor!r}')
    return text.replace(anchor, replacement)


def prepare(text, mode, shadow_dir):
    additions = (HERE / 'common.inc').read_text() + '\n\n' + (HERE / (mode + '.inc')).read_text()
    additions = additions.replace('__SHADOW_DIR__', repr(str(shadow_dir)))
    anchor = 'class HcuCTHTPrepareAndFinalize(DeepEPHTPrepareAndFinalize):'
    text = replace(text, anchor, additions + '\n\n' + anchor)
    anchor = '        self.handles[dbo_current_ubatch_id()] = handle\n\n        def receive():'
    text = replace(text, anchor, '''        self.handles[dbo_current_ubatch_id()] = handle
        step = _tra82_state().get() if sender_int8 else None
        invocation = None
        if step is not None:
            ordinal = step['ordinal']
            step['ordinal'] += 1
            invocation = (self, handle, configs, step, ordinal, capacity, source_shape[0])

        def receive():''')
    anchor = '                return x, scale, FixedHTInt8ExpertTokens(counts, None), local_ids, weights'
    text = replace(text, anchor, '''                meta = FixedHTInt8ExpertTokens(counts, None)
                if invocation is not None:
                    meta._tra82_invocation = invocation
                return x, scale, meta, local_ids, weights''')
    anchor = '\n\nclass HcuCTLLPrepareAndFinalize(DeepEPLLPrepareAndFinalize):'
    return replace(text, anchor, '''

    def _finalize(self, output, fused_expert_output, topk_weights, topk_ids,
                  apply_router_weight_on_input, weight_and_reduce_impl, do_async):
        from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import TopKWeightAndReduceNoOP

        handle = self.handles[dbo_current_ubatch_id()]
        armed = handle is not None and len(handle) == 6 and getattr(handle[2], '_tra82_armed', False)
        payload = getattr(fused_expert_output, '_tra82_aa', None)
        if not armed:
            if payload is not None:
                raise RuntimeError('TRA-82 payload arrived without an admitted handle')
            return super()._finalize(output, fused_expert_output, topk_weights, topk_ids,
                apply_router_weight_on_input, weight_and_reduce_impl, do_async)
        del handle[2]._tra82_armed
        if (payload is None or dbo_enabled() or handle is not payload[0]
                or type(weight_and_reduce_impl) is not TopKWeightAndReduceNoOP):
            raise RuntimeError('TRA-82 admitted invocation lost its payload, handle or finalizer ABI')
        del fused_expert_output._tra82_aa
        return _tra82_finalize_selected(self, payload, output, fused_expert_output, do_async)
''' + anchor)


def experts(text):
    anchor = 'from .ct_w4a8_hints import expected_m, masked_gemm\n'
    text = replace(text, anchor, anchor + 'from . import ct_w4a8_prepare as tra82_prepare\n')
    anchor = '''        if (e == 52 and isinstance(expert_tokens_meta, FixedHTInt8ExpertTokens)
                and self._gather is deepgemm_unpermute_and_reduce
                and _try_fixed_ht_gather_5120(down, topk_ids, weights, inverse, output)):
'''
    return replace(text, anchor, '''        stock_gather = (e == 52 and k == 5120 and topk == 6 and m >= 4096
                        and global_num_experts == 416 and expert_map is None
                        and not apply_router_weight_on_input
                        and self._gather is deepgemm_unpermute_and_reduce)
        invocation = getattr(expert_tokens_meta, '_tra82_invocation', None)
        if invocation is not None and tra82_prepare._tra82_select(
                invocation, output, down, inverse, topk_ids, weights, stock_gather):
            return
''' + anchor)


def runner(text):
    anchor = '''        if not profile_target:
            with fixed_ht_batch_capacity(capacity):
                return super().execute_model(scheduler_output, *args, **kwargs)
'''
    return replace(text, anchor, '''        if not profile_target:
            from ..moe import ct_w4a8_prepare as tra82_prepare

            # The installed Core registers PCP's global batch before the raw
            # eager main-model call. Bind it to this scheduler invocation only.
            state = tra82_prepare._tra82_state()
            token = state.set(tra82_prepare._tra82_step(
                self, scheduler_output, capacity, kwargs.get('dummy_run'), kwargs.get('is_profile')))
            try:
                with fixed_ht_batch_capacity(capacity):
                    return super().execute_model(scheduler_output, *args, **kwargs)
            finally:
                state.reset(token)
''')


def base_line(text, name):
    nodes = ast.parse(text).body
    for part in name.split('.'):
        node, = (node for node in nodes if getattr(node, 'name', None) == part)
        nodes = node.body
    return min(n.lineno for n in (node, *node.decorator_list))


def generate(mode, shadow_dir, output_dir):
    history = HERE.parents[2]
    retained = history / 'rps-nmz30-TRA-80-formal-20261206_142038-VCqSm7Yp'
    readback = json.loads((retained / 'retained-source-binding.json').read_text())
    if (readback['verified_heads'] != {'vllm': CORE_SHA, 'vllm-hcu': PLUGIN_SHA, 'adapter-das': ADAPTER_SHA}
            or readback['service_txns'] != [TXN] or not readback['committed_files_match_measured_payloads']):
        raise ValueError('The retained service source binding changed')
    if git(PLUGIN, 'rev-parse', 'HEAD').decode().strip() != PLUGIN_SHA:
        raise ValueError('Plugin checkout moved')
    if git(WORKSPACE.parent / 'adapter-das', 'rev-parse', 'HEAD').decode().strip() != ADAPTER_SHA:
        raise ValueError('Adapter checkout moved')
    directory = output_dir / mode
    directory.mkdir(parents=True, exist_ok=True)
    modules, plan, patches = {}, {}, []
    edits = {PREPARE: lambda text: prepare(text, mode, shadow_dir), EXPERTS: experts, RUNNER: runner}
    pins = {}
    for module in (*edits, SCATTER):
        file = path_for(module)
        raw = git(PLUGIN, 'show', f'{PLUGIN_SHA}:{file}')
        blob = git(PLUGIN, 'rev-parse', f'{PLUGIN_SHA}:{file}').decode().strip()
        pins[module] = {'blob': blob, 'sha256': sha(raw)}
        if (PLUGIN / file).read_bytes() != raw:
            raise ValueError(f'Working copy differs from the pinned blob for {module}')
        if module not in edits:
            continue
        base = directory / f'{module}.base.py'
        candidate = directory / f'{module}.candidate.py'
        text = raw.decode()
        modified = edits[module](text)
        compile(modified, str(candidate), 'exec', dont_inherit=True)
        base.write_bytes(raw)
        candidate.write_text(modified)
        targets = [[name, base_line(text, name)] for name in ANCHORED[module]]
        rsi = {'base_hash': sha(raw)[:16], 'targets': targets}
        modules[module] = {'base': str(base), 'candidate': str(candidate), 'on': ['worker'],
                           'base_blob': blob, 'candidate_sha256': sha(modified.encode()), 'rsi': rsi}
        plan[module] = {'on': ['worker'], **rsi, 'source': modified}
        patches.extend(difflib.unified_diff(text.splitlines(keepends=True), modified.splitlines(keepends=True),
                                           f'a/{file}', f'b/{file}'))
    patch = directory / 'candidate.patch'
    patch.write_text(''.join(patches))
    git(PLUGIN, 'apply', '--check', str(patch))
    proof = f'{PREPARE}:' + ('_tra82_compare' if mode == 'shadow' else '_tra82_fused')
    spec = dict(ticket='TRA-82-AA', mode=mode, modules=modules, accepted_txns=[TXN], witness=[proof],
                proof_per_workload=True, phase2_deadline_s=20, observe_gpu_faults=True,
                patch={'path': str(patch), 'sha256': sha(patch.read_bytes())},
                source_binding={'vllm': CORE_SHA, 'vllm-hcu': PLUGIN_SHA, 'adapter-das': ADAPTER_SHA,
                                'DeepEP': DEEPEP_SHA, 'plugin_sources': pins,
                                'retained_readback_sha256': sha((retained / 'retained-source-binding.json').read_bytes())})
    if mode == 'formal':
        spec.update(confirm_ab={'a_64k_range': [5.6, 6.6], 'noise': 0.03},
                    min_humaneval_correct=156)
    else:
        spec['shadow_dir'] = str(shadow_dir)
    write_json(directory / 'candidate.json', spec)
    write_json(directory / 'rsi-plan.json', {'modules': plan})
    print(directory / 'candidate.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('shadow', 'formal', 'both'))
    parser.add_argument('--shadow-dir', type=Path, default=HERE / 'receipts')
    parser.add_argument('--output-dir', type=Path, default=HERE / 'generated')
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output != HERE and HERE not in output.parents:
        parser.error('Write generated sources under the TRA-82 AA scope')
    for mode in ('shadow', 'formal') if args.mode == 'both' else (args.mode,):
        generate(mode, args.shadow_dir.resolve(), output)


if __name__ == '__main__':
    main()
