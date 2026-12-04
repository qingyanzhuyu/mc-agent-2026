import io
import json
import os
from contextlib import redirect_stdout
from pathlib import Path
import shlex
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from mcagent.loop.__main__ import build_parser
from mcagent.match_run import MatchRunner, _disconnect_with_cached_token, load_match_env, main
from mcagent.skills.world_memo import WorldResourceMemo


class FakeChild:
    def __init__(self, harness, run_dir, lifetime, code, hung):
        self.harness = harness
        self.run_dir = run_dir
        self.exits = float('inf') if lifetime is None else harness.now + lifetime
        self.code = code
        self.hung = hung

    def poll(self):
        if self.harness.now >= self.exits:
            return self.code
        return None

    def send_signal(self, sig):
        incidents = self.harness.root / 'incidents.jsonl'
        logged = incidents.read_text(encoding='utf-8') if incidents.exists() else ''
        self.harness.events.append((sig, self.harness.now, bool(logged)))
        if not self.hung:
            self.exits = self.harness.now
            self.code = 0

    def wait(self, timeout=None):
        if self.poll() is None:
            if timeout is None:
                raise AssertionError('wait without reaping a still-running fake')
            self.harness.sleep(timeout)
            raise subprocess.TimeoutExpired('fake', timeout)
        return self.code

    def kill(self):
        self.harness.events.append((signal.SIGKILL, self.harness.now, True))
        self.exits = self.harness.now
        self.code = -signal.SIGKILL


class MatchRunTest(unittest.TestCase):
    candidate_version = 'candidate-1'

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.now = 0.0
        self.wall_offset = 0.0
        self.launches = []
        self.launch_cwds = []
        self.children = []
        self.events = []
        self.timed = {}
        self.on_spawn = lambda: None
        self.terminal = io.StringIO()
        self.original_code = Path(__file__).resolve().parents[1]
        self.match_env = {
            'PYTHONPATH': str(self.original_code),
            'MC_API_BASE': 'https://apiin.nmo.net.cn/api/v1',
            'MC_USER': 'match-account',
            'MC_PASS': 'fake-match-password',
            'MC_TOKEN_FILE': str(self.root / 'match-session.json'),
            'LLM_TOKEN_BUDGET': '7500000',
        }
        self.enterContext(redirect_stdout(self.terminal))
        self.disconnect = self.enterContext(patch('mcagent.match_run._disconnect_with_cached_token'))

    def sleep(self, seconds):
        end = self.now + seconds
        for at in sorted(self.timed):
            if self.now < at <= end:
                self.now = at
                self.timed[at]()
        self.now = end

    def wall(self):
        return self.wall_offset + self.now

    def spawn(self, cmd, **kwargs):
        run_dir = Path(cmd[cmd.index('--run-dir') + 1])
        self.launches.append((self.now, cmd, kwargs['env'].copy()))
        self.launch_cwds.append(Path(kwargs['cwd']))
        child = FakeChild(self, run_dir, *next(self.plans))
        self.children.append(child)
        self.child = child
        self.on_spawn()
        return child

    def run_match(self, ends_at, *plans, env=None):
        self.plans = iter(plans)
        env_path = self.root / '.env.match'
        runner = MatchRunner(self.root, self.wall_offset + ends_at, env_path, spawn=self.spawn,
                             wall=self.wall, clock=lambda: self.now, sleep=self.sleep)
        runner.run({} if env is None else env)

    def incidents(self):
        return [json.loads(row) for row in
                (self.root / 'incidents.jsonl').read_text(encoding='utf-8').splitlines()]

    def args(self, flag):
        return [cmd[cmd.index(flag) + 1] for _, cmd, _ in self.launches]

    def stage_candidate(self, *, tests_ok=True):
        staged = self.root / 'staged'
        package = staged / 'code' / 'mcagent'
        (package / 'loop').mkdir(parents=True)
        (package / '__init__.py').touch()
        (package / 'loop' / '__main__.py').write_text('# candidate entry point\n', encoding='utf-8')
        (staged / 'VERSION').write_text(f'{self.candidate_version}\n', encoding='utf-8')
        if tests_ok:
            (staged / 'tests_ok').touch()
        self.staged_inode = staged.stat().st_ino

    def confirm_handoff(self, disconnected_at, *, reason='safe'):
        request = self.child.run_dir / 'handoff.request'
        payload = json.loads(request.read_text(encoding='utf-8'))
        self.assertEqual(payload['version'], self.candidate_version)
        self.assertGreaterEqual(payload['requested_at'], self.wall_offset + 3)
        self.assertLessEqual(payload['requested_at'], self.wall())
        request.with_name('handoff.ready').write_text(json.dumps({
            'version': self.candidate_version,
            'reason': reason,
            'disconnected_at': self.wall_offset + disconnected_at,
        }), encoding='utf-8')

    def schedule_handoff(self):
        self.timed[3] = self.stage_candidate
        self.timed[10] = lambda: self.confirm_handoff(7)

    def assert_code_paths(self, *expected):
        self.assertEqual(self.launch_cwds, list(expected))
        self.assertEqual([env['PYTHONPATH'].split(os.pathsep, 1)[0] for _, _, env in self.launches],
                         list(map(str, expected)))

    def assert_shared_match_state(self, ends_at):
        self.assertEqual(self.args('--checkpoint'), [str(self.root / 'memo.json')] * len(self.launches))
        self.assertEqual(self.args('--env-file'), [str(self.root / '.env.match')] * len(self.launches))
        for (start, _, env), remaining in zip(self.launches, self.args('--max-seconds'), strict=True):
            self.assertEqual(start + float(remaining), ends_at)
            for key, value in self.match_env.items():
                if key != 'PYTHONPATH':
                    self.assertEqual(env[key], value)
            self.assertEqual(env['LLM_TOKEN_USAGE_FILE'], str(self.root / 'llm-tokens'))

    def handoffs(self):
        path = self.root / 'handoffs.jsonl'
        return [json.loads(row) for row in path.read_text(encoding='utf-8').splitlines()]

    def test_complete_stage_switches_from_confirmed_disconnect_and_keeps_shared_match_state(self):
        self.wall_offset = 1_800_000_000
        self.schedule_handoff()
        self.timed[2] = lambda: WorldResourceMemo().save_checkpoint(self.root / 'memo.json')
        updated = json.dumps({'schema_version': 1, 'diamond_pick_seen': True})
        self.timed[15] = lambda: self.write_memo(self.root / 'memo.json', updated)
        self.timed[49] = lambda: self.write_heartbeat(49, online=True)
        archived = self.root / 'versions' / self.candidate_version

        def observe_candidate():
            if len(self.launches) == 2:
                self.assertEqual(self.children[0].poll(), 0)
                self.assertFalse((self.root / 'staged').exists())
                self.assertEqual(archived.stat().st_ino, self.staged_inode)
                self.assertTrue((archived / 'tests_ok').is_file())
                self.assertEqual((archived / 'code/mcagent/loop/__main__.py').read_text(encoding='utf-8'),
                                 '# candidate entry point\n')
                criteria = archived / 'docs' / '99-原始记录' / 'criteria-1.21.11.json'
                self.assertIn('adventure/kill_a_mob', json.loads(criteria.read_text(encoding='utf-8'))['items'])
                self.assertEqual(Path(self.args('--checkpoint')[-1]).read_text(encoding='utf-8'), updated)

        self.on_spawn = observe_candidate
        self.run_match(110, (20, 0, False), (None, 0, False), env=self.match_env)

        # Confirmation was written at 10 for a disconnect at 7; the old child exited at 20.
        self.assertEqual([start for start, _, _ in self.launches], [0, 38])
        self.assert_code_paths(self.original_code, archived / 'code')
        self.assert_shared_match_state(110)
        self.assertEqual(list(map(float, self.args('--match-elapsed'))), [28_690, 28_728])
        entry, = self.handoffs()
        self.assertEqual(entry['version'], self.candidate_version)
        self.assertEqual(entry['reason'], 'safe')
        self.assertGreaterEqual(entry['time'], self.wall_offset + 38)
        self.assertLessEqual(entry['time'], self.wall())
        self.assertEqual(entry['offline_until_launch_seconds'], 31)
        self.assertEqual(entry['offline_seconds'], 42)

    def test_confirmed_handoff_waits_for_old_child_to_exit_after_cooldown(self):
        self.schedule_handoff()
        self.run_match(90, (45, 0, False), (None, 0, False), env=self.match_env)

        self.assertEqual([start for start, _, _ in self.launches], [0, 45])
        self.assertEqual([(sig, at) for sig, at, _ in self.events], [(signal.SIGINT, 90)])

    def test_stage_missing_tests_ok_never_requests_handoff_or_launches_candidate(self):
        self.stage_candidate(tests_ok=False)
        self.timed[40] = self.assert_no_handoff_request
        self.run_match(100, (None, 0, False), env=self.match_env)

        self.assert_code_paths(self.original_code)
        self.assert_no_handoff_request()
        self.assertFalse((self.root / 'versions' / self.candidate_version).exists())
        self.assertFalse((self.root / 'handoffs.jsonl').exists())

    def assert_no_handoff_request(self):
        self.assertFalse((self.child.run_dir / 'handoff.request').exists())

    def assert_rolled_back(self, ends_at):
        archived = self.root / 'versions' / self.candidate_version
        self.assert_code_paths(self.original_code, archived / 'code', self.original_code)
        self.assertTrue((self.original_code / 'mcagent/loop/__main__.py').is_file())
        self.assert_shared_match_state(ends_at)

    def assert_rollback_after_trial_exit(self, code):
        self.schedule_handoff()
        # Keep the candidate healthy past the ordinary fast-exit window, but exit at trial age 179.
        self.timed[98] = lambda: self.write_heartbeat(98)
        self.timed[158] = lambda: self.write_heartbeat(158)
        self.timed[270] = self.stage_candidate  # Publishing the rejected version again must not retry it.
        self.timed[280] = self.assert_no_handoff_request
        self.run_match(330, (12, 0, False), (179, code, False), (None, 0, False), env=self.match_env)

        self.assert_rolled_back(330)
        self.assertEqual(self.children[1].exits - self.launches[1][0], 179)
        self.assertEqual(self.children[1].poll(), code)
        self.assertFalse((self.children[1].run_dir / 'handoff.ready').exists())
        self.assert_no_handoff_request()
        entry, = self.handoffs()
        self.assertIsNone(entry['offline_seconds'])

    def test_trial_crash_just_before_180_seconds_rolls_back_without_retrying(self):
        self.assert_rollback_after_trial_exit(9)

    def test_trial_clean_exit_without_ready_just_before_180_seconds_also_rolls_back(self):
        self.assert_rollback_after_trial_exit(0)

    def assert_rollback_after_trial_heartbeat_timeout(self, stale_at):
        self.schedule_handoff()
        self.run_match(230, (12, 0, False), (None, 0, False), (None, 0, False), env=self.match_env)

        self.assert_rolled_back(230)
        self.assertEqual(self.children[1].exits, stale_at)
        self.assertIn((signal.SIGINT, stale_at), [(sig, at) for sig, at, _ in self.events])

    def test_stale_trial_heartbeat_rolls_back_90_seconds_after_its_timestamp(self):
        self.timed[60] = lambda: self.write_heartbeat(55, online=True)
        self.assert_rollback_after_trial_heartbeat_timeout(145)

    def test_missing_trial_heartbeat_rolls_back_90_seconds_after_launch(self):
        self.assert_rollback_after_trial_heartbeat_timeout(38 + 90)

    def test_crash_restarts_no_earlier_than_31_seconds_and_recomputes_deadline(self):
        (self.root / 'run-0007').mkdir()
        self.run_match(70, (5, 9, False), (None, 0, False))
        self.assertEqual([start for start, _, _ in self.launches], [0, 36])
        self.assertEqual([Path(path).name for path in self.args('--run-dir')], ['run-0008', 'run-0009'])
        self.assertEqual(list(map(float, self.args('--max-seconds'))), [70, 34])
        self.assertEqual(list(map(float, self.args('--match-elapsed'))), [28_730, 28_766])
        self.assertEqual(len(set(self.args('--checkpoint'))), 1)
        self.assertEqual([env['LLM_TOKEN_USAGE_FILE'] for _, _, env in self.launches],
                         [str(self.root / 'llm-tokens')] * 2)
        self.assertEqual(self.incidents()[0]['returncode'], 9)
        self.assertEqual(self.events, [(signal.SIGINT, 70, True)])

    def test_cutoff_disconnects_once_after_clean_child_shutdown(self):
        observed = []
        self.disconnect.side_effect = lambda env: observed.append((self.now, self.child.poll()))
        self.run_match(8, (None, 0, False))
        self.assertEqual(self.events, [(signal.SIGINT, 8, False)])
        self.assertEqual(observed, [(8, 0)])
        self.assertEqual(len(self.launches), 1)
        self.assertFalse((self.root / 'incidents.jsonl').exists())

    def test_cutoff_disconnects_after_reaping_unresponsive_child(self):
        observed = []
        self.disconnect.side_effect = lambda env: observed.append((self.now, self.child.poll()))
        self.run_match(8, (None, 0, True))
        self.assertEqual([(sig, at) for sig, at, _ in self.events],
                         [(signal.SIGINT, 8), (signal.SIGKILL, 18)])
        self.assertEqual(observed, [(18, -signal.SIGKILL)])
        self.assertEqual(len(self.launches), 1)

    def test_stale_heartbeat_interrupts_then_kills_before_cooldown(self):
        self.timed[40] = lambda: self.write_heartbeat(40)
        self.run_match(280, (None, 0, True), (None, 0, False))
        self.assertEqual(self.incidents()[0]['reason'], 'heartbeat_stale')
        self.assertEqual(self.events, [(signal.SIGINT, 220, True), (signal.SIGKILL, 230, True),
                                       (signal.SIGINT, 280, True)])
        self.assertEqual([start for start, _, _ in self.launches], [0, 261])

    def test_delayed_poll_does_not_give_a_stale_heartbeat_another_three_minutes(self):
        self.timed[40] = lambda: self.write_heartbeat(20)
        self.run_match(205, (None, 0, False))
        self.assertEqual(self.incidents()[0]['reason'], 'heartbeat_stale')
        self.assertEqual(self.events, [(signal.SIGINT, 200, True)])

    def write_heartbeat(self, stamp, *, online=False):
        path = self.child.run_dir / 'heartbeat.json'
        stamp += self.wall_offset
        path.write_text(json.dumps({'online_at': stamp} if online else {}), encoding='utf-8')
        os.utime(path, (stamp, stamp))

    def test_fast_clean_exits_back_off_but_long_run_resets_streak(self):
        self.run_match(690, *((1, 0, False),) * 5, (1, 0, False), (121, 0, False),
                       (1, 0, False), (None, 0, False))
        self.assertEqual([start for start, _, _ in self.launches], [0, 32, 64, 96, 128, 249, 370, 522, 554])
        self.assertIn('!!!', self.terminal.getvalue())
        self.assertEqual(len(self.incidents()), 8)

    def test_missing_heartbeat_at_start_and_deadline_during_backoff(self):
        self.run_match(200, (None, 0, False))
        self.assertEqual(self.events, [(signal.SIGINT, 180, True)])
        self.assertEqual(len(self.launches), 1)
        self.assertEqual(self.now, 200)
        self.disconnect.assert_called_once_with({})

    def test_checkpoint_reverts_to_latest_loadable_snapshot_and_keeps_bad_bytes(self):
        memo_path = self.root / 'memo.json'
        updated = json.dumps({'schema_version': 1, 'diamond_pick_seen': True})
        corrupt = '{"schema_version": "wrong"}'
        WorldResourceMemo().save_checkpoint(memo_path)
        self.timed.update({2: lambda: self.write_memo(memo_path, updated),
                           20: lambda: self.write_memo(memo_path, corrupt)})
        seen = []
        self.on_spawn = lambda: seen.append(memo_path.read_text(encoding='utf-8'))
        self.run_match(66, (22, 1, False), (None, 0, False))
        self.assertEqual(seen[-1], updated)
        self.assertTrue(WorldResourceMemo().load_checkpoint(memo_path))
        self.assertEqual([p.read_text(encoding='utf-8') for p in self.root.glob('memo.json.bad-*')], [corrupt])

    def test_unreadable_checkpoint_entry_is_quarantined_before_restore(self):
        memo_path = self.root / 'memo.json'
        WorldResourceMemo().save_checkpoint(self.root / 'memo.json.good')
        memo_path.mkdir()
        self.on_spawn = lambda: self.assertTrue(WorldResourceMemo().load_checkpoint(memo_path))
        self.run_match(5, (None, 0, False))
        self.assertEqual(len(list(self.root.glob('memo.json.bad-*'))), 1)

    @staticmethod
    def write_memo(memo_path, text):
        tmp = memo_path.with_suffix('.tmp')
        tmp.write_text(text, encoding='utf-8')
        tmp.replace(memo_path)

    def test_match_file_overrides_development_credentials_and_enforces_budget(self):
        env_path = self.root / '.env.match'
        env_path.write_text('MC_API_BASE=https://apiin.nmo.net.cn/api/v1\nMC_USER=official-user\n'
                            'MC_PASS=test-pass-unique\nLLM_KEY=test-key-unique\n'
                            'LLM_MAX_CONCURRENCY=9\nLLM_TOKEN_BUDGET=0\n', encoding='utf-8')
        with patch.dict('os.environ', {'MC_PASS': 'wrong', 'MC_PROXY': 'http://127.0.0.1:7897',
                                       'LLM_BASE': 'https://not-official.invalid',
                                       'MCAGENT_TRAIN_ON_OFFICIAL': '1'}):
            env = load_match_env(env_path)
        self.assertEqual(env['MC_PASS'], 'test-pass-unique')
        self.assertEqual(env['LLM_KEY'], 'test-key-unique')
        self.assertEqual(env['MC_PROXY'], '')
        self.assertEqual(env['LLM_BASE'], 'https://api.nju-aia.com/v1')
        self.assertEqual(env['MCAGENT_TRAIN_ON_OFFICIAL'], '0')
        self.assertEqual(env['LLM_MAX_CONCURRENCY'], '2')
        self.assertEqual(env['LLM_TOKEN_BUDGET'], '7500000')

    def test_cutoff_disconnect_with_rejected_cache_never_logs_in(self):
        base = 'https://apiin.nmo.net.cn/api/v1'
        token_file = self.root / 'session.json'
        token_file.write_text(json.dumps({'username': 'official-user', 'base': base, 'token': 'fake-token'}),
                              encoding='utf-8')
        env = {'MC_API_BASE': base, 'MC_USER': 'official-user', 'MC_TOKEN_FILE': str(token_file)}
        with patch('requests.Session.post') as post:
            post.return_value.status_code = 401
            post.return_value.json.return_value = {'error': {'code': 'invalid_token', 'message': 'fake-token'}}
            _disconnect_with_cached_token(env)
        post.assert_called_once()
        self.assertEqual(post.call_args.args, (f'{base}/disconnect',))
        self.assertNotIn('fake-token', self.terminal.getvalue())

    def test_cutoff_reports_missing_disconnect_ack_without_printing_body(self):
        base = 'https://apiin.nmo.net.cn/api/v1'
        token_file = self.root / 'session.json'
        token_file.write_text(json.dumps({'username': 'official-user', 'token': 'fake-token'}),
                              encoding='utf-8')
        env = {'MC_API_BASE': base, 'MC_USER': 'official-user', 'MC_TOKEN_FILE': str(token_file)}
        for payload in ({'ok': True}, ['fake-token']):
            with self.subTest(payload=payload), patch('requests.Session.post') as post:
                before = len(self.terminal.getvalue())
                post.return_value.status_code = 200
                post.return_value.json.return_value = payload
                _disconnect_with_cached_token(env)
                output = self.terminal.getvalue()[before:]
                self.assertIn('未获确认', output)
                self.assertNotIn('fake-token', output)

    def test_live_requires_heartbeat_producer_before_starting(self):
        out = self.root / 'never-created'
        stderr = io.StringIO()
        with patch('mcagent.match_run.find_spec', return_value=None), patch('sys.stderr', stderr):
            with self.assertRaises(SystemExit) as error:
                main(['--live', '--ends-at', '2099-01-01T10:00:00Z', '--run-root', str(out)])
        self.assertEqual(error.exception.code, 2)
        self.assertIn('C-1317', stderr.getvalue())
        self.assertFalse(out.exists())

    def test_dry_prints_only_command_without_making_run_directory(self):
        out = self.root / 'never-created'
        result = subprocess.run(
            [sys.executable, '-m', 'mcagent.match_run', '--dry', '--ends-at', '2099-01-01T10:00:00Z',
             '--run-root', str(out), '--env-file', str(self.root / 'missing')],
            capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('-m mcagent.loop --mode campaign', result.stdout)
        self.assertIn('LLM_TOKEN_BUDGET=7500000', result.stdout)
        argv = shlex.split(result.stdout)
        args = build_parser().parse_args(argv[argv.index('mcagent.loop') + 1:])
        self.assertEqual((args.mode, args.llm, args.live), ('campaign', True, True))
        self.assertEqual(args.run_dir, out / 'run-0001')
        self.assertGreater(args.max_seconds, 0)
        self.assertFalse(out.exists())
