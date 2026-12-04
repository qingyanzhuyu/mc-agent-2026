import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
import unittest
from unittest.mock import patch

from mcagent.loop import heartbeat as heartbeat_module
from mcagent.loop.heartbeat import LoopHeartbeat


class LoopHeartbeatTest(unittest.TestCase):
    def setUp(self):
        self.run_dir = Path(self.enterContext(TemporaryDirectory()))

    def read_heartbeat(self):
        return json.loads((self.run_dir / 'heartbeat.json').read_text(encoding='utf-8'))

    def test_every_tick_publishes_telemetry_and_preserves_first_ready_wall_time(self):
        heartbeat = LoopHeartbeat(self.run_dir)
        heartbeat.tick(5.0, 1000.0, None, ready=False)
        self.assertEqual(self.read_heartbeat(), {
            'time': 1000.0, 'wall': 1000.0, 'skill': None, 'online_at': None,
            'last_action_at': None, 'score': None,
        })
        heartbeat.tick(5.0, 1001.0, 'dig', ready=True, last_action_at=1000.5, score=0)
        self.assertEqual(self.read_heartbeat(), {
            'time': 1001.0, 'wall': 1001.0, 'skill': 'dig', 'online_at': 1001.0,
            'last_action_at': 1000.5, 'score': 0,
        })
        heartbeat.tick(5.0, 900.0, 'craft', ready=True, force=True, last_action_at=899.5, score=12)
        self.assertEqual(self.read_heartbeat(), {
            'time': 900.0, 'wall': 900.0, 'skill': 'craft', 'online_at': 1001.0,
            'last_action_at': 899.5, 'score': 12,
        })

    def test_close_cancels_periodic_dumps_before_releasing_the_file(self):
        heartbeat = LoopHeartbeat(self.run_dir)
        with (patch.object(heartbeat_module.faulthandler, 'dump_traceback_later') as schedule,
              patch.object(heartbeat_module.faulthandler, 'cancel_dump_traceback_later') as cancel,
              patch.object(heartbeat_module.os, '_exit') as exit_process):
            heartbeat.start()
            try:
                heartbeat.start()
                schedule.assert_called_once()
                self.assertEqual(schedule.call_args.args, (300,))
                self.assertTrue(schedule.call_args.kwargs['repeat'])
                dump_file = schedule.call_args.kwargs['file']
                self.assertEqual(Path(dump_file.name).parent, self.run_dir / 'incidents')
                self.assertFalse(dump_file.closed)
                cancel.side_effect = lambda: self.assertFalse(dump_file.closed)
            finally:
                heartbeat.close()
            heartbeat.close()
            self.assertTrue(dump_file.closed)
            cancel.assert_called_once_with()
            exit_process.assert_not_called()

    def test_watchdog_uses_its_monotonic_clock_even_when_heartbeat_write_fails(self):
        heartbeat = LoopHeartbeat(self.run_dir, timeout_s=30, dump_interval_s=600)
        wait_started, resume, exited = Event(), Event(), Event()
        now = 100.0
        delays = []

        def advance_after_wait(delay):
            nonlocal now
            deadline = now + delay
            delays.append(delay)
            if len(delays) == 1:
                wait_started.set()
                resume.wait()
            now = deadline
            return False

        stacks_at_exit = []

        def mock_exit(_code):
            try:
                path = self.run_dir / 'incidents' / 'heartbeat-stale.log'
                stacks_at_exit.append(path.read_text(encoding='utf-8'))
            finally:
                exited.set()

        with (patch.object(heartbeat_module, 'monotonic', side_effect=lambda: now),
              patch.object(heartbeat._stop, 'wait', side_effect=advance_after_wait),
              patch.object(heartbeat_module, 'card_hit') as hit,
              patch.object(heartbeat_module.os, '_exit', side_effect=mock_exit) as exit_process):
            heartbeat.start()
            try:
                self.assertTrue(heartbeat._thread.daemon)
                self.assertTrue(wait_started.wait(timeout=3))
                now = 110.0
                with patch.object(heartbeat_module, 'write_record', side_effect=OSError('no space')):
                    with self.assertRaisesRegex(OSError, 'no space'):
                        heartbeat.tick(9999.0, -500.0, 'dig', ready=True)
                resume.set()
                self.assertTrue(exited.wait(timeout=3))
            finally:
                resume.set()
                heartbeat.close()
            self.assertEqual(delays, [30.0, 10.0])
            exit_process.assert_called_once_with(3)
            hit.assert_called_once()
            self.assertEqual(hit.call_args.args[0], 'C-1342')
            self.assertEqual(len(stacks_at_exit), 1)
            self.assertIn('Current thread', stacks_at_exit[0])
            self.assertIn(self._testMethodName, stacks_at_exit[0])

    def test_close_does_not_cancel_a_committed_watchdog_exit(self):
        heartbeat = LoopHeartbeat(self.run_dir, timeout_s=0)
        dump_started, resume = Event(), Event()

        def block_during_dump(*, file, all_threads):
            dump_started.set()
            resume.wait()

        with (patch.object(heartbeat_module.faulthandler, 'dump_traceback', side_effect=block_during_dump) as dump,
              patch.object(heartbeat_module, 'card_hit'),
              patch.object(heartbeat_module.os, '_exit') as exit_process):
            heartbeat.start()
            closer = Thread(target=heartbeat.close, daemon=True)
            try:
                self.assertTrue(dump_started.wait(timeout=3))
                closer.start()
                self.assertTrue(heartbeat._stop.wait(timeout=3))
                self.assertTrue(closer.is_alive())
                exit_process.assert_not_called()
            finally:
                resume.set()
                if closer.ident is not None:
                    closer.join(timeout=3)
                else:
                    heartbeat.close()
            self.assertFalse(closer.is_alive())
            self.assertTrue(dump.call_args.kwargs['all_threads'])
            exit_process.assert_called_once_with(3)
