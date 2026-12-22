import io
import subprocess
import json
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rsi_cli import cli


class SystemTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        for stage in ('prefill', 'decode'):
            (self.root / 'feat' / stage / 'lanes').mkdir(parents=True)

    def run_cli(self, *args, failure=False):
        output, err = io.StringIO(), io.StringIO()
        with redirect_stdout(output), redirect_stderr(err):
            code = cli.main([*args, '--json'])
        self.assertEqual(code, 2 if failure else 0, err.getvalue())
        return json.loads(err.getvalue() if failure else output.getvalue())

    def test_aliases(self):
        for args in (['check'], ['recall','Indexer']):
            self.assertEqual(cli.parser().parse_args(args).action,
                             cli.parser().parse_args(['issue', *args]).action)

    def test_policy_is_read_only(self):
        with patch('sys.stdin', io.StringIO('{}')), patch('subprocess.run') as call:
            self.assertEqual(self.run_cli('verify', 'route')['action'], 'manual_review')
            call.assert_not_called()

    def test_verify_plan_and_route_from_file(self):
        path = self.root/'ticket.json'
        with patch('subprocess.run') as call:
            plans = self.run_cli('verify', 'plan', '--stage', 'decode')
            self.assertEqual(len(plans), 8)
            for policy in plans:
                kind = policy['type']
                self.assertEqual(self.run_cli('verify', 'plan', kind, '--stage', 'decode'), policy)
                ticket = dict(id='TRA-1', type=kind, stage='decode', module='M',
                              problem_key='k', baseline='v1', gate_version='g1',
                              history=dict(complete=True, ref='search/1', items=[]))
                if policy['candidate_required']:
                    ticket['candidate'] = 'v2'
                path.write_text(json.dumps(ticket))
                result = self.run_cli('verify', 'route', '--file', str(path))
                self.assertEqual(result['policy'], policy['policy'])
                self.assertEqual(result['action'], policy['gates'][0]['action'])
                if kind == 'Performance':
                    self.assertEqual(policy['gates'][2]['action'], 'bench_d')
            call.assert_not_called()

    def test_ifb_preview_copy_and_conflict(self):
        for stage in ('prefill','decode'):
            side = stage[0]
            src = self.root / 'feat' / stage / 'workspace/ifb'
            (src / side).mkdir(parents=True)
            for f in ('runtime.sh', f'{side}/bench_{side}.sh', f'{side}/serve_{side}.sh', f'{side}/test.py'):
                (src / f).write_text('test')
            if side == 'p':
                assets = src / 'assets/prof_p'
                lib = assets / 'dpsk-v41-dp8ep8-lib'
                lib.mkdir(parents=True)
                (lib / 'x').write_text('fake')
                (assets / 'test.json').write_text('{}')
            opts = ['workspace','init-ifb',stage,'TRA-1','--root',str(self.root)]
            dest = Path(self.run_cli(*opts)['target'])
            self.assertFalse(dest.exists())
            self.run_cli(*opts,'--apply')
            self.assertTrue((dest / 'runtime.sh').is_file())
            links = [f for f in dest.rglob('*') if f.is_symlink()]
            expected = ['dpsk-v41-dp8ep8-lib'] if side == 'p' else []
            self.assertEqual([f.name for f in links], expected)
            self.assertTrue(all(f.resolve().is_dir() for f in links))
            self.run_cli(*opts,'--apply',failure=True)
            self.assertTrue(self.run_cli('workspace','list','--root',str(self.root))[stage][0]['ifb'])

    def test_ifb_reject_escape(self):
        self.run_cli('workspace','init-ifb','decode','../escape','--root',str(self.root),failure=True)

    def test_base_default_cannot_submit(self):
        runner = self.root/'rsi/tools/test_run_docker/test.sh'
        runner.parent.mkdir(parents=True)
        runner.write_text("printf '{\"action\":\"%s\"}' \"$3\"")
        for stage in ('p','d','pd'):
            args = ['verify','base',stage,'--root',str(self.root)]
            self.assertEqual(self.run_cli(*args)['action'],'--dry-run')
            self.assertEqual(self.run_cli(*args,'--check')['action'],'--check')


class CreateTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.repos = {}
        for stage in ('prefill', 'decode'):
            stage_root = self.root / 'feat' / stage
            (stage_root / 'lanes').mkdir(parents=True)
            for name in ('adapter-das', 'vllm-hcu', 'rsibox', 'kernels/lightop'):
                origin = self.root / 'origin' / stage / name
                origin.mkdir(parents=True)
                run = lambda *a, cwd=origin: subprocess.run(
                    a, cwd=cwd, check=True, capture_output=True, text=True)
                run('git', 'init', '-q', '-b', 'rsi/base')
                run('git', 'config', 'user.email', 't@t')
                run('git', 'config', 'user.name', 't')
                (origin / 'f').write_text('x')
                run('git', 'add', 'f')
                run('git', 'commit', '-qm', 'init')
                run('git', 'worktree', 'add', '-q', '-b', f'rsi/{stage[0]}',
                    str(stage_root / name))
            src = stage_root / 'workspace/ifb'
            side = stage[0]
            (src / side).mkdir(parents=True)
            for f in ('runtime.sh', f'{side}/bench_{side}.sh', f'{side}/serve_{side}.sh',
                      f'{side}/x.py'):
                (src / f).write_text('t')
            if side == 'p':
                assets = src / 'assets/prof_p'
                (assets / 'dpsk-v41-dp8ep8-lib').mkdir(parents=True)
                (assets / 'a.json').write_text('{}')
                (assets / 'dpsk-v41-dp8ep8-lib/lib').write_text('x')

    def run_cli(self, *args, failure=False):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = cli.main([*args, '--json'])
        self.assertEqual(code, 2 if failure else 0, err.getvalue())
        return json.loads(err.getvalue() if failure else out.getvalue())

    def test_create_shared_rsibox(self):
        shared = self.root / 'rsi/tools/rsibox'
        shared.parent.mkdir(parents=True)
        subprocess.run(['git', '-C', self.root / 'feat/prefill/rsibox', 'worktree',
                        'add', '--detach', shared, 'HEAD'], check=True, capture_output=True)
        args = ['workspace', 'create', 'prefill', 'TRA-9', '--root', str(self.root)]
        plan = self.run_cli(*args)
        self.assertEqual(sorted(plan['worktrees']), ['adapter-das', 'vllm-hcu'])
        self.assertEqual(plan['rsibox']['mode'], 'shared')
        self.assertEqual(plan['rsibox']['path'], str(shared))
        decode = self.run_cli('workspace', 'create', 'decode', 'TRA-9', '--root', str(self.root))
        self.assertEqual(decode['rsibox'], plan['rsibox'])
        self.run_cli(*args, '--apply')
        lane = self.root / 'feat/prefill/lanes/TRA-9'
        self.assertEqual((lane / 'workspace/rsibox.path').read_text().strip(),
                         str(shared))
        self.assertTrue((lane / 'adapter-das/.git').exists())
        self.assertFalse((lane / 'rsibox').exists())
        self.assertTrue((lane / 'workspace/lane.json').is_file())
        self.run_cli(*args, '--apply', failure=True)

    def test_create_kernels_optional(self):
        args = ['workspace', 'create', 'decode', 'TRA-9', '--root', str(self.root),
                '--kernel', 'lightop']
        plan = self.run_cli(*args)
        self.assertIn('kernels/lightop', plan['worktrees'])
        with self.assertRaises(SystemExit):
            self.run_cli(*args, '--kernel', 'bogus')
