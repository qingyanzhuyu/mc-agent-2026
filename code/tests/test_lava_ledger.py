"""Offline contracts for the dimension-scoped lava pool ledger (C-1232)."""
from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from mcagent.runtime import State
from mcagent.skills.world_memo import WorldResourceMemo, harvest_passive_landmarks, memo_for


def _lava(pos, level=0):
    return {"name": "lava", "pos": list(pos), "properties": {"level": level}}


class LavaLedgerTests(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        self.memo = WorldResourceMemo(clock=lambda: self.now)

    def test_passive_and_ingest_coalesce_the_same_thirty_cells_without_double_counting(self):
        cells = [(x, 64, z) for x in range(6) for z in range(5)]
        sources = [cell for cell in cells if cell[0] < 4]
        rows = [_lava(cell, "0" if cell[0] < 4 else 1 + cell[2]) for cell in cells]

        for passive_first in (True, False):
            with self.subTest(passive_first=passive_first):
                state = State()
                memo = memo_for(state)
                for passive, hits in (
                    (passive_first, rows), (not passive_first, rows[::-1]), (passive_first, rows),
                ):
                    if passive:
                        harvest_passive_landmarks(state, blocks=hits, snapshot={"dimension": "overworld"})
                    else:
                        memo.ingest_find_blocks({"blocks": hits})

                    pool, = memo.lava_pools()
                    self.assertEqual(pool.status, "untested")
                    self.assertEqual(pool.source_count, 20)
                    self.assertCountEqual(pool.sources, sources)
                    self.assertCountEqual(memo.lava_candidates(), sources)

    def test_passive_scan_keeps_low_y_and_isolates_dimensions_at_matching_coordinates(self):
        state = State()
        memo = memo_for(state)
        deep, shared, nether_source = (0, -55, 0), (0, 32, 0), (1, 32, 0)
        harvest_passive_landmarks(state, blocks=[_lava(deep), _lava(shared)],
                                  snapshot={"dimension": "overworld"})
        y_by_source = {pool.pos[1]: set(pool.sources) for pool in memo.lava_pools()}
        self.assertEqual(y_by_source, {-55: {deep}, 32: {shared}})
        self.assertFalse(memo.lava_pools(dimension="the_nether"))

        harvest_passive_landmarks(state, blocks=[_lava(shared, "4"), _lava(nether_source)],
                                  snapshot={"dimension": "minecraft:the_nether"})
        nether, = memo.lava_pools(dimension="the_nether")
        self.assertEqual(nether.source_count, 1)
        self.assertCountEqual(nether.sources, [nether_source])
        self.assertEqual(memo.lava_candidates(dimension="the_nether"), [nether_source])
        self.assertCountEqual(memo.lava_candidates(), [deep, shared])

    def test_one_fresh_source_read_confirms_and_stance_records_ordered_route(self):
        source, stance = (0, -55, 2), (-1, -54, 2)
        route = ((-3, -53, 2), (-2, -54, 2), stance)
        self.memo.observe_lava(source, {"name": "lava"})
        initial, = self.memo.lava_pools()
        self.assertEqual(initial.status, "untested")
        self.assertEqual(initial.source_count, 0)
        self.assertEqual(self.memo.lava_candidates(), [source])

        self.now += 5
        self.memo.observe_lava(source, _lava(source), fresh=True, sky=False)
        confirmed, = self.memo.lava_pools()
        self.assertEqual(confirmed.status, "confirmed")
        self.assertEqual(confirmed.confirmed_at, self.now)
        self.assertEqual(confirmed.source_count, 1)
        self.assertCountEqual(confirmed.sources, [source])

        self.memo.record_lava_stance(source, stance, sky=False, route_kind="stairs", route=route)
        self.memo.ingest_find_blocks({"blocks": [_lava(source)]})
        pool, = self.memo.lava_pools()
        self.assertEqual(pool.status, "confirmed")
        self.assertEqual(pool.confirmed_at, confirmed.confirmed_at)
        self.assertEqual(pool.stance, stance)
        self.assertEqual(pool.route_kind, "stairs")
        self.assertEqual(tuple(pool.route), route)

    def test_good_pool_beats_nearer_pools_and_only_consumes_the_used_source(self):
        lead, confirmed = (0, 64, 0), (20, 64, 0)
        used, sibling = (40, 64, 0), (41, 64, 0)
        self.memo.observe_lava(lead, {"name": "lava"})
        self.memo.observe_lava(confirmed, _lava(confirmed), fresh=True)
        self.memo.observe_lava(used, _lava(used), fresh=True)
        self.memo.ingest_find_blocks({"blocks": [_lava(sibling)]})
        self.memo.record_lava_success(used)

        # A replayed scan must not resurrect the just-consumed cell, even as a legacy candidate.
        self.memo.ingest_find_blocks({"blocks": [_lava(used), _lava(sibling)]})
        origin = (0.5, 64.0, 0.5)
        good, known, untested = self.memo.lava_pools(origin=origin)
        self.assertEqual([pool.status for pool in (good, known, untested)], ["good", "confirmed", "untested"])
        self.assertEqual(good.successes, 1)
        self.assertEqual(good.source_count, 1)
        self.assertCountEqual(good.sources, [sibling])
        self.assertEqual(self.memo.lava_candidates(origin=origin), [sibling, confirmed, lead])

    def test_last_source_consumption_preserves_depleted_pool_but_not_candidate(self):
        source = (5, 64, 0)
        self.memo.ingest_find_blocks({"blocks": [_lava(source)]})
        self.memo.observe_lava(source, _lava(source), fresh=True)
        self.memo.record_lava_success(source)
        self.memo.ingest_find_blocks({"blocks": [_lava(source)]})

        self.assertFalse(self.memo.lava_pools())
        self.assertEqual(self.memo.lava_candidates(), [])
        depleted, = self.memo.lava_pools(include_unavailable=True)
        self.assertEqual(depleted.pos, source)
        self.assertEqual(depleted.status, "depleted")
        self.assertEqual(depleted.successes, 1)
        self.assertEqual(depleted.source_count, 0)
        self.assertFalse(depleted.sources)

    def test_fresh_non_source_removes_stale_source_candidate_without_counting_success(self):
        source, sibling = (5, 64, 0), (6, 64, 0)
        self.memo.observe_lava(source, _lava(source), fresh=True)
        self.memo.ingest_find_blocks({"blocks": [_lava(sibling)]})
        self.memo.observe_lava(source, _lava(source, "3"), fresh=True)

        pool, = self.memo.lava_pools()
        self.assertEqual(pool.successes, 0)
        self.assertEqual(pool.source_count, 1)
        self.assertCountEqual(pool.sources, [sibling])
        self.assertEqual(self.memo.lava_candidates(), [sibling])

    def test_third_failure_cools_pool_without_depleting_it(self):
        source = (0, 64, 0)
        self.memo.observe_lava(source, _lava(source), fresh=True)
        for attempt in range(1, 4):
            self.memo.record_lava_failure(source)
            with self.subTest(attempt=attempt):
                self.assertEqual(self.memo.lava_candidates(), [source] if attempt < 3 else [])

        self.memo.ingest_find_blocks({"blocks": [_lava(source)]})
        self.assertFalse(self.memo.lava_pools())
        self.assertEqual(self.memo.lava_candidates(), [])
        bad, = self.memo.lava_pools(include_unavailable=True)
        self.assertEqual(bad.status, "bad")
        self.assertCountEqual(bad.sources, [source])

        self.now += 86_400  # Well after cooldown, without pinning its exact duration.
        self.assertEqual(self.memo.lava_candidates(), [source])

    def test_checkpoint_route_failures_hide_only_the_blocked_sources_until_cooldown_expires(self):
        route_miss, no_bank, sibling = (0, 33, 2), (10, -48, 2), (11, -48, 2)
        for source in (route_miss, no_bank, sibling):
            self.memo.observe_lava(source, _lava(source))
        self.memo.mark_unreachable(route_miss, category="lava_expedition", error_code="deep_lava_route_miss")
        self.memo.cool_lava_source(no_bank, cooldown_s=300)
        # An explicit resource row must not bypass the route failure either.
        self.memo.record_seen("lava_source", "lava", no_bank, status="reachable")
        self.memo.observe_lava(no_bank, _lava(no_bank), dimension="the_nether")

        with TemporaryDirectory() as tmp, patch("mcagent.skills.world_memo.time.time", return_value=10_000.0):
            checkpoint = Path(tmp) / "memo.json"
            self.memo.save_checkpoint(checkpoint)
            loaded = WorldResourceMemo(clock=lambda: self.now)
            self.assertTrue(loaded.load_checkpoint(checkpoint))

        for category in ("lava", "lava_source"):
            self.assertEqual([e.pos for e in loaded.query(category)], [sibling])
        self.assertEqual([e.pos for e in loaded.query("lava_source", dimension="the_nether")], [no_bank])
        self.now += 120
        self.assertCountEqual([e.pos for e in loaded.query("lava_source")], [route_miss, sibling])
        self.now += 180
        self.assertCountEqual([e.pos for e in loaded.query("lava_source")], [route_miss, no_bank, sibling])

    def test_checkpoint_restores_route_successes_depletion_and_failure_history(self):
        used, sibling, stance = (0, -55, 0), (1, -55, 0), (0, -54, 1)
        route = ((0, -54, 3), (0, -54, 2), stance)
        bad, two_failures = (32, -55, 0), (64, -55, 0)
        for source in (used, sibling, bad, two_failures):
            self.memo.observe_lava(source, _lava(source), fresh=True)
        self.memo.record_lava_stance(used, stance, route_kind="mine", route=route)
        self.memo.record_lava_success(used)
        self.now += 20
        for _ in range(3):
            self.memo.record_lava_failure(bad)
        for _ in range(2):
            self.memo.record_lava_failure(two_failures)
        before = self.memo.lava_pools()[0]
        age = self.now - before.confirmed_at

        with TemporaryDirectory() as tmp, patch("mcagent.skills.world_memo.time.time", return_value=10_000.0):
            checkpoint = Path(tmp) / "memo.json"
            self.memo.save_checkpoint(checkpoint)
            self.now = 800.0  # New monotonic epoch, same wall time.
            loaded = WorldResourceMemo(clock=lambda: self.now)
            self.assertTrue(loaded.load_checkpoint(checkpoint))

        good, pending = loaded.lava_pools()
        self.assertEqual((good.status, good.successes), ("good", 1))
        self.assertEqual(good.source_count, 1)
        self.assertCountEqual(good.sources, [sibling])
        self.assertEqual(good.stance, stance)
        self.assertEqual(good.route_kind, "mine")
        self.assertEqual(tuple(good.route), route)
        self.assertAlmostEqual(self.now - good.confirmed_at, age)
        self.assertEqual(pending.pos, two_failures)
        self.assertEqual(loaded.lava_candidates(), [sibling, two_failures])
        self.assertEqual(
            {pool.pos for pool in loaded.lava_pools(include_unavailable=True) if pool.status == "bad"}, {bad},
        )

        loaded.ingest_find_blocks({"blocks": [_lava(used), _lava(sibling)]})
        loaded.record_lava_failure(two_failures)
        self.assertEqual(loaded.lava_candidates(), [sibling])
        self.assertEqual(
            {pool.pos for pool in loaded.lava_pools(include_unavailable=True) if pool.status == "bad"},
            {bad, two_failures},
        )
