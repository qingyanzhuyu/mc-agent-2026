"""Offline regression for stationary escape backoff after a pathfinding failure."""
import unittest
from unittest.mock import patch

from mcagent.loop.flee_retry import flee_retry_scope, flee_stall_active, record_flee_result
from mcagent.skills.testing import GridWorld


class FleeRetryTests(unittest.TestCase):
    def test_two_stationary_path_failures_start_fifteen_second_backoff(self):
        _, state = GridWorld().session()
        start = tuple(state.pos)
        scope = flee_retry_scope(state)

        with patch("mcagent.loop.flee_retry.time.monotonic", return_value=100.0) as clock:
            record_flee_result(state, scope, start, "path_not_found")
            self.assertFalse(flee_stall_active(state))

            clock.return_value = 101.0
            record_flee_result(state, scope, start, "path_not_found")
            self.assertTrue(flee_stall_active(state))

            clock.return_value = 115.99
            self.assertTrue(flee_stall_active(state))
            clock.return_value = 116.0
            self.assertFalse(flee_stall_active(state))
