"""Decide the next verification step from a normalized ticket, without side effects."""
import hashlib
import json
import sys
from typing import NamedTuple


class Gate(NamedTuple):
    name: str
    action: str
    owner: str
    criteria: str

    def action_for(self, stage):
        return self.action.format(SIDES[stage]) if '{}' in self.action else self.action


class Policy(NamedTuple):
    version: str
    candidate: str | None  # Required artifact, or None for analysis and design.
    gates: tuple[Gate, ...]

    def decision(self, action, reason, **context):
        return dict(policy=self.version, action=action, reason=reason, **context)


SIDES = {'prefill': 'p', 'decode': 'd'}
REQUIRED = ('id', 'stage', 'module', 'problem_key', 'baseline')
REGRESSION = Gate('regression', 'run_regression', 'verification', '验证关联用例、边界条件和原有行为')
POLICIES = {
    'Performance': Policy('performance/1', '候选', (
        Gate('correctness', 'check_correctness', 'development', '核对参考结果和误差容限'),
        Gate('dev_gain', 'test_prof_{}', 'development', '同负载测量开发收益'),
        Gate('bench', 'bench_{}', 'verification', '独立复测性能指标和回归容限'),
        Gate('acc', 'acc_{}', 'verification', '独立验证精度'),
    )),
    'Bug': Policy('bug/1', '修复版本', (
        Gate('reproduction', 'reproduce_bug', 'development', '在基线上复现故障，记录条件与触发次数'),
        Gate('fix', 'verify_fix', 'development', '在相同条件下验证修复和期望行为，记录前后触发率'),
        REGRESSION,
    )),
    'Feature': Policy('feature/1', '功能版本', (
        Gate('functional', 'check_functionality', 'development', '按使用场景核对正常输入与期望输出'),
        Gate('exceptions', 'check_error_handling', 'development', '验证异常输入、错误诊断和回退'),
        Gate('compatibility', 'check_compatibility', 'verification', '独立验证兼容场景及原有功能'),
    )),
    'Investigation': Policy('investigation/1', None, (
        Gate('observations', 'collect_evidence', 'development', '明确问题和定位方法，保留原始日志或 Trace'),
        Gate('analysis', 'analyze_cause', 'development', '对照实验并区分观察事实、推断与未证实假设'),
        Gate('conclusions', 'verify_conclusions', 'verification', '独立核对证据能否支持结论及适用边界'),
    )),
    'Refactor': Policy('refactor/1', '重构版本', (
        Gate('invariants', 'define_invariants', 'development', '列出必须保持不变的接口和行为'),
        Gate('equivalence', 'check_equivalence', 'development', '在相同输入下对比重构前后的行为'),
        REGRESSION,
    )),
    'Verification': Policy('verification/1', '待验版本', (
        Gate('criteria', 'check_criteria', 'verification', '核实待验版本、判定标准和完成条件'),
        Gate('samples', 'validate_samples', 'verification', '检查有效样本、测试环境及原始记录'),
        Gate('verdict', 'verify_verdict', 'verification', '按判据核对候选结论与验收报告'),
    )),
    'Delivery': Policy('delivery/1', '交付版本', (
        Gate('manifest', 'check_manifest', 'development', '核对交付清单、仓库范围和完整提交 SHA'),
        Gate('integrity', 'verify_artifacts', 'verification', '检查交付包完整性和校验值'),
        Gate('load', 'validate_loading', 'verification', '在接收环境验证安装或加载并记录结果'),
    )),
    'RFC': Policy('rfc/1', None, (
        Gate('alternatives', 'compare_proposals', 'development', '列出待决问题、候选方案及取舍'),
        Gate('decision', 'record_review_decision', 'review', '收集评审人对决策点的实际意见和决定'),
        Gate('follow_up', 'check_open_questions', 'verification', '复核决策记录及遗留问题的处理安排'),
    )),
}


def plan(kind, stage='prefill'):
    """Expose the same ordered gates that route() evaluates."""
    policy = POLICIES[kind]
    return dict(type=kind, policy=policy.version, candidate_required=policy.candidate is not None,
                gates=[dict(gate=g.name, action=g.action_for(stage),
                            owner=g.owner, criteria=g.criteria) for g in policy.gates])


def present(x):
    return isinstance(x, str) and bool(x.strip())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def route(t):
    kind = t.get('type') if isinstance(t, dict) else None
    if not present(kind) or kind not in POLICIES:
        return dict(policy='unclassified', action='manual_review', reason='工单类型缺失或尚无验证规则')
    policy = POLICIES[kind]

    decision = policy.decision
    missing = [k for k in REQUIRED if not present(t.get(k))]
    if missing or (kind == 'Performance' and t['stage'] not in SIDES):
        reason = ('补齐工单和基线，阶段须为 prefill 或 decode' if kind == 'Performance'
                  else '补齐工单标识、阶段或模块、问题键和基线')
        return decision('clarify', reason, missing=missing)
    # Keep the exact performance/1 identity and scope so existing runs can resume.
    identity = [policy.version] + [t[k] for k in REQUIRED]
    completion = None
    if kind == 'Verification':
        completion = t.get('completion', 'require_pass')
        if completion not in ('require_pass', 'report_only'):
            return decision('clarify', '验收完成条件须为 require_pass 或 report_only')
        identity.append(completion)
    parent = t.get('parent')
    history = t.get('history')
    if not isinstance(history, dict) or history.get('complete') is not True or not present(history.get('ref')):
        return decision('recall', '需要完整检索快照，不能把查询失败当作无匹配')
    rows = history.get('items')
    if not isinstance(rows, list) or not all(isinstance(r, dict) and present(r.get('id')) for r in rows):
        return decision('recall', '历史检索结果格式错误')
    if parent is not None and (not present(parent) or parent == t['id'] or not any(r['id'] == parent for r in rows)):
        return decision('recall', '缺少有效父工单记录')
    hits = sorted({r['id'] for r in rows if r['id'] != t['id'] and (
        r['id'] == parent or r.get('problem_key') == t['problem_key'] or
        (r.get('stage'), r.get('module')) == (t['stage'], t['module']))})
    if hits:
        key = digest([identity, parent, history['ref'], hits])
        review = t.get('reuse')
        if (not isinstance(review, dict) or review.get('key') != key
                or review.get('decision') not in ('reuse', 'extend', 'distinct')
                or not present(review.get('ref'))):
            return decision('review_reuse', '复核已有实现、失败边界与本次差异', hits=hits, key=key)
    candidate = t.get('candidate')
    if not present(candidate):
        if policy.candidate is not None:
            return decision('prepare_candidate', f'准备{policy.candidate}，不自动创建工作树')
        if candidate is not None:
            return decision('clarify', '可省略 candidate 或提供非空的报告或提案版本')
    if not present(t.get('gate_version')):
        return decision('clarify', '需要固定验收规则版本')
    scope = digest([identity, candidate, t['gate_version']])
    return _evaluate(t, policy, scope, completion)


def _evaluate(t, policy, scope, completion):
    """Check the ordered evidence chain. A report and its candidate can differ."""
    decision = policy.decision
    evidence = t.get('evidence', {})
    if not isinstance(evidence, dict):
        return decision('check_evidence', '证据格式错误', scope=scope)
    if t['type'] != 'Performance' and set(evidence).difference(g.name for g in policy.gates):
        return decision('check_evidence', '证据包含当前工单类型以外的步骤', scope=scope)
    previous = None
    outcome = {'completion': completion} if completion else {}
    for step in policy.gates:
        gate = step.name
        context = dict(scope=scope, gate=gate, previous=previous, **outcome)
        if gate not in evidence:
            reason = '该步骤尚未提供证据' if t['type'] == 'Performance' else step.criteria
            return decision(step.action_for(t['stage']), reason, owner=step.owner, **context)
        item = evidence[gate]
        if (not isinstance(item, dict) or item.get('scope') != scope or not present(item.get('ref'))
                or item.get('previous') != previous or item.get('result') not in ('pass', 'fail')):
            return decision('check_evidence', '证据不完整、结论不确定或不属于本轮', **context)
        if item['result'] == 'fail':
            break
        if completion and gate == 'verdict':
            verdict = item.get('candidate_result', 'pass' if completion == 'require_pass' else None)
            if verdict not in ('pass', 'fail') or (completion == 'require_pass' and verdict != 'pass'):
                return decision('check_evidence', '候选判定缺失或与验收通过条件不一致', **context)
            context['candidate_result'] = verdict
            outcome['candidate_result'] = verdict
        previous = item['ref']
    key = digest([scope, gate, evidence])
    lesson = t.get('lesson')
    if not isinstance(lesson, dict) or lesson.get('key') != key or not present(lesson.get('ref')):
        return decision('record_lesson', '记录结论、适用边界、失败条件和可复用资产',
                        result=item['result'], key=key, **context)
    if item['result'] == 'fail':
        return decision('return_to_development', '未通过，不推进验收', **context)
    reason = '判定报告齐备，等待独立评审' if completion == 'report_only' else '证据齐备，等待独立评审'
    return decision('ready_for_review', reason, scope=scope, **outcome)


if __name__ == '__main__':
    print(json.dumps(route(json.load(sys.stdin)), ensure_ascii=False, indent=2))
