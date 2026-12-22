import unittest
from rsi_cli.issue.templates import TYPES
from rsi_cli.verification.routing import POLICIES, plan, route


def ticket():
    return dict(id='TRA-177', type='Performance', stage='prefill', module='Indexer',
                problem_key='wide-topk', baseline='base1', candidate='v1', gate_version='test1',
                history=dict(complete=True, ref='search/1', items=[]), evidence={})


def record(t, result='pass'):
    d = route(t)
    t['evidence'][d['gate']] = dict(scope=d['scope'], previous=d['previous'],
                                    result=result, ref='run/' + d['gate'])


class TestRules(unittest.TestCase):
    def test_incomplete_search(self):
        t = ticket()
        t['history']['complete'] = False
        self.assertEqual(route(t)['action'], 'recall')

    def test_parent_and_reuse(self):
        t = ticket()
        t['parent'] = 'TRA-169'
        self.assertEqual(route(t)['action'], 'recall')
        t['history']['items'] = [{'id':'TRA-169'}, {'id':'TRA-177'},
                                 {'id':'B', 'problem_key':'wide-topk'},
                                 {'id':'C', 'module':'Indexer', 'stage':'prefill'}]
        d = route(t)
        self.assertEqual(d['action'], 'review_reuse')
        self.assertEqual(d['hits'], ['B', 'C', 'TRA-169'])
        t['reuse'] = dict(decision='extend', ref='note/1', key=d['key'])
        self.assertEqual(route(t)['gate'], 'correctness')
        t['history']['ref'] = 'search/2'
        self.assertEqual(route(t)['action'], 'review_reuse')

    def test_pass_order(self):
        for stage, side in [('prefill','p'), ('decode','d')]:
            t = ticket()
            t['stage'] = stage
            for action in ['check_correctness','test_prof_'+side,'bench_'+side,'acc_'+side]:
                self.assertEqual(route(t)['action'], action)
                record(t)
            self.assertEqual(route(t)['action'], 'record_lesson')
            t['lesson'] = dict(key=route(t)['key'], ref='asset/1')
            self.assertEqual(route(t)['action'], 'ready_for_review')

    def test_fail_stops_and_records(self):
        for passed in range(4):
            t = ticket()
            for _ in range(passed):
                record(t)
            record(t, 'fail')
            self.assertEqual(route(t)['action'], 'record_lesson')
            t['lesson'] = dict(key=route(t)['key'], ref='failure/1')
            self.assertEqual(route(t)['action'], 'return_to_development')

    def test_stale_or_uncertain(self):
        for k in ['candidate', 'baseline', 'gate_version']:
            t = ticket()
            record(t)
            t[k] = 'changed'
            self.assertEqual(route(t)['action'], 'check_evidence')
        t = ticket()
        record(t)
        record(t, 'unknown')
        self.assertEqual(route(t)['action'], 'check_evidence')
        t['evidence']['dev_gain'].update(result='pass', previous='other')
        self.assertEqual(route(t)['action'], 'check_evidence')

    def test_unclassified(self):
        for value in (None, [], {}, {'type': []}, {'type': 'Other'}):
            self.assertEqual(route(value)['action'], 'manual_review')
        for kind in TYPES:
            self.assertEqual(route({'type': kind})['action'], 'clarify')


class TicketPolicies(unittest.TestCase):
    # Independent expected actions, including the non-P/D labels in the templates.
    cases = {
        'Bug': ('prefill', ['reproduce_bug', 'verify_fix', 'run_regression']),
        'Feature': ('RSI', ['check_functionality', 'check_error_handling', 'check_compatibility']),
        'Investigation': ('decode', ['collect_evidence', 'analyze_cause', 'verify_conclusions']),
        'Refactor': ('Scheduler', ['define_invariants', 'check_equivalence', 'run_regression']),
        'Verification': ('prefill', ['check_criteria', 'validate_samples', 'verify_verdict']),
        'Delivery': ('P/D', ['check_manifest', 'verify_artifacts', 'validate_loading']),
        'RFC': ('KV Cache', ['compare_proposals', 'record_review_decision', 'check_open_questions']),
    }

    def test_plans_match_templates_and_live_routes(self):
        self.assertEqual(set(TYPES), set(POLICIES))
        self.assertEqual(set(TYPES), set(self.cases) | {'Performance'})
        for kind, (stage, actions) in self.cases.items():
            with self.subTest(kind=kind):
                t = dict(ticket(), type=kind, stage=stage)
                if kind in ('Investigation', 'RFC'):
                    del t['candidate']
                policy = plan(kind, stage)
                self.assertEqual(policy['candidate_required'], 'candidate' in t)
                self.assertEqual([g['action'] for g in policy['gates']], actions)
                previous = None
                for step in policy['gates']:
                    d = route(t)
                    self.assertEqual(d['policy'], policy['policy'])
                    self.assertEqual(d['previous'], previous)
                    for field in ('action', 'owner', 'gate'):
                        self.assertEqual(d[field], step[field])
                    if step['gate'] == 'decision':
                        self.assertEqual(d['owner'], 'review')
                    record(t)
                    previous = t['evidence'][d['gate']]['ref']
                d = route(t)
                self.assertEqual(d['action'], 'record_lesson')
                t['lesson'] = dict(key=d['key'], ref='lessons/1')
                self.assertEqual(route(t)['action'], 'ready_for_review')

    def test_each_failure_stops_until_recorded(self):
        for kind, (_, actions) in self.cases.items():
            for n in range(len(actions)):
                with self.subTest(kind=kind, n=n):
                    t = dict(ticket(), type=kind)
                    for _ in range(n):
                        record(t)
                    record(t, 'fail')
                    d = route(t)
                    self.assertEqual((d['action'], d['result']), ('record_lesson', 'fail'))
                    t['lesson'] = dict(key='stale', ref='old')
                    self.assertEqual(route(t)['action'], 'record_lesson')
                    t['lesson'] = dict(key=d['key'], ref='lessons/failed')
                    self.assertEqual(route(t)['action'], 'return_to_development')

    def test_shared_preconditions(self):
        for kind in self.cases:
            with self.subTest(kind=kind):
                t = dict(ticket(), type=kind)
                self.assertEqual(route(dict(t, history=None))['action'], 'recall')
                self.assertEqual(route(dict(t, parent='unknown'))['action'], 'recall')
                self.assertEqual(route(dict(t, gate_version=None))['action'], 'clarify')
                if kind not in ('Investigation', 'RFC'):
                    self.assertEqual(route(dict(t, candidate=None))['action'], 'prepare_candidate')
                t['history']['items'] = [dict(id='TRA-1', problem_key=t['problem_key'])]
                self.assertEqual(route(t)['action'], 'review_reuse')

    def test_evidence_is_bound_to_policy_and_input(self):
        scopes = {route(dict(ticket(), type=k))['scope'] for k in TYPES}
        self.assertEqual(len(scopes), len(TYPES))
        for kind in self.cases:
            with self.subTest(kind=kind):
                t = dict(ticket(), type=kind)
                record(t)
                for field in ('candidate', 'baseline', 'gate_version', 'module', 'id'):
                    self.assertEqual(route(dict(t, **{field: 'changed'}))['action'], 'check_evidence')
                self.assertEqual(route(dict(t, evidence={'unexpected': {}}))['action'], 'check_evidence')
                first = next(iter(t['evidence'].values()))
                for field, value in [('previous', 'wrong'), ('result', 'blocked'), ('ref', ' ')]:
                    original = first[field]
                    first[field] = value
                    self.assertEqual(route(t)['action'], 'check_evidence')
                    first[field] = original

    def test_report_only_does_not_approve_a_failing_candidate(self):
        t = dict(ticket(), type='Verification', completion='report_only')
        for _ in range(3):
            record(t)
        self.assertEqual(route(t)['action'], 'check_evidence')
        t['evidence']['verdict']['candidate_result'] = 'fail'
        d = route(t)
        self.assertEqual((d['action'], d['candidate_result']), ('record_lesson', 'fail'))
        t['lesson'] = dict(key=d['key'], ref='reports/1')
        d = route(t)
        self.assertEqual((d['action'], d['candidate_result']), ('ready_for_review', 'fail'))
        t['completion'] = 'require_pass'
        self.assertEqual(route(t)['action'], 'check_evidence')
        t['completion'] = 'invalid'
        self.assertEqual(route(t)['action'], 'clarify')

    def test_strict_verification_rejects_contradictory_evidence(self):
        t = dict(ticket(), type='Verification')
        for _ in range(3):
            record(t)
        t['evidence']['verdict']['candidate_result'] = 'fail'
        self.assertEqual(route(t)['action'], 'check_evidence')
        t['evidence']['verdict']['result'] = 'fail'
        self.assertEqual(route(t)['result'], 'fail')
