"""C-381: resource approach failures and checkpoint boundaries."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from mcagent.skills.world_memo import WorldResourceMemo


_WOOD = (15, 65, -4)


class ReachMemoTests(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        self.memo = WorldResourceMemo(clock=lambda: self.now, unreachable_cooldown_s=15)
        self.memo.record_seen("wood", "spruce_log", _WOOD)

    def _stall(self, reason="stalled"):
        return self.memo.mark_unreachable(_WOOD, category="wood", error_code="stalled", reason=reason)

    def test_consecutive_stall_cooldowns_and_session_blacklist(self):
        self._stall()
        self.now += 119
        self.memo.record_seen("wood", "spruce_log", _WOOD)
        self.assertTrue(self.memo.is_blocked(_WOOD, category="wood", error_code="stalled"))
        self.assertEqual(self.memo.query("wood"), [])
        self.assertEqual(self.memo.summary_for_context()["resource_counts"], {})
        self.now += 1
        self.assertEqual([entry.pos for entry in self.memo.query("wood")], [_WOOD])
        self.memo.record_seen("wood", "spruce_log", _WOOD)

        self._stall(reason="stalled_early")
        self.now += 299
        self.memo.record_seen("wood", "spruce_log", _WOOD)
        self.assertEqual(self.memo.query("wood"), [])
        self.now += 1
        self.assertEqual([entry.pos for entry in self.memo.query("wood")], [_WOOD])

        self._stall()
        self.now += 901
        self.memo.record_seen("wood", "spruce_log", _WOOD)
        self.assertTrue(self.memo.is_blocked(_WOOD, category="wood", unreachable_cooldown_s=0))
        self.assertEqual(self.memo.query("wood", include_unreachable=True), [])
        self.memo.record_seen("wood", "spruce_log", _WOOD, dimension="the_nether")
        self.assertEqual([entry.pos for entry in self.memo.query("wood", dimension="the_nether")], [_WOOD])

    def test_recent_is_no_attempt_and_does_not_extend_or_break_streak(self):
        first = self._stall()
        self.now += 119
        skipped = self.memo.mark_unreachable(_WOOD, category="wood", reason="unreachable_recent")
        self.assertEqual(skipped, first)
        self.now += 1
        self.assertFalse(self.memo.is_blocked(_WOOD))
        self._stall()
        self.now += 120
        self.assertTrue(self.memo.is_blocked(_WOOD))

    def test_cached_rejection_cools_a_different_resource_using_the_same_stance(self):
        alias = (12, 65, -4)
        skipped = self.memo.mark_unreachable(alias, category="wood", error_code="unreachable_recent")
        self.assertEqual((skipped.attempts, skipped.stall_streak), (0, 0))
        self.now += 59
        self.memo.record_seen("wood", "spruce_log", alias)
        self.assertTrue(self.memo.is_blocked(alias, category="wood"))
        next_segment = WorldResourceMemo(clock=lambda: self.now)
        with TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "world.json"
            self.memo.save_checkpoint(checkpoint)
            self.assertTrue(next_segment.load_checkpoint(checkpoint))
        self.assertTrue(next_segment.is_blocked(alias, category="wood"))
        self.memo.mark_unreachable(alias, category="wood", reason="unreachable_recent")
        self.now += 1
        self.assertFalse(self.memo.is_blocked(alias, category="wood"))
        self.assertFalse(next_segment.is_blocked(alias, category="wood"))

    def test_non_stall_defaults_and_verified_success_reset_streak(self):
        self._stall()
        self.memo.mark_unreachable(_WOOD, category="wood", error_code="stalled")  # Legacy mark, no explicit reason.
        self.now += 14
        self.assertTrue(self.memo.is_blocked(_WOOD))
        self.now += 1
        self.assertFalse(self.memo.is_blocked(_WOOD))
        self._stall()
        self.now += 120
        self.assertFalse(self.memo.is_blocked(_WOOD))
        self._stall()
        self._stall()
        self.assertEqual(self.memo.query("wood", include_unreachable=True), [])

        self.memo.mark_reachable(_WOOD, category="wood")
        self.assertEqual(self.memo.query("wood")[0].status, "reachable")
        self._stall()
        self.now += 120
        self.assertFalse(self.memo.is_blocked(_WOOD))

    def test_next_segment_preserves_finite_cooldown_but_not_blacklist_or_streak(self):
        for _ in range(3):
            self._stall()
        next_segment = WorldResourceMemo(clock=lambda: self.now)
        with TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "world.json"
            self.memo.save_checkpoint(checkpoint)
            self.assertTrue(next_segment.load_checkpoint(checkpoint))
        self.now += 899
        self.assertEqual(next_segment.query("wood"), [])
        self.now += 1
        self.assertEqual([entry.pos for entry in next_segment.query("wood")], [_WOOD])
        self.assertEqual(self.memo.query("wood"), [])
        next_segment.mark_unreachable(_WOOD, category="wood", reason="stalled_early")
        self.now += 120
        self.assertFalse(next_segment.is_blocked(_WOOD))

    def test_blacklist_survives_resource_bucket_eviction(self):
        memo = WorldResourceMemo(clock=lambda: self.now, max_per_bucket=1)
        for _ in range(3):
            memo.mark_unreachable(_WOOD, category="wood", block="spruce_log", reason="stalled")
        self.now += 1
        memo.record_seen("wood", "spruce_log", (16, 65, -4))
        self.assertTrue(memo.is_blocked(_WOOD))
        memo.record_seen("wood", "spruce_log", _WOOD)
        self.assertEqual(memo.query("wood", include_unreachable=True), [])
        memo.record_seen("wood", "spruce_log", _WOOD, status="reachable")
        self.assertEqual([entry.pos for entry in memo.query("wood")], [_WOOD])

    def test_verified_observation_clears_untyped_stall_at_same_cell(self):
        memo = WorldResourceMemo(clock=lambda: self.now)
        memo.mark_unreachable(_WOOD, reason="stalled")
        memo.mark_unreachable(_WOOD, category="wood", reason="stalled")
        self.now += 120
        self.assertEqual(memo.query("wood"), [])
        memo.record_seen("wood", "spruce_log", _WOOD, status="reachable")
        self.assertFalse(memo.is_blocked(_WOOD))
        memo.mark_unreachable(_WOOD, category="wood", reason="stalled")
        self.now += 120
        self.assertFalse(memo.is_blocked(_WOOD))
