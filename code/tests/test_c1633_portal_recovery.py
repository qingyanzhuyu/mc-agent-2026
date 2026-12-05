"""Regression coverage for resuming a partially built Nether portal."""
import unittest
from unittest.mock import patch

from mcagent.runtime import EnvBlocked
from mcagent.skills import nether_portal_recovery as recovery
from mcagent.skills.nav import NavRouteBlocked
from mcagent.skills.nether_portal import Frame, build_pattern
from mcagent.skills.nether_portal_site import cool_site, site_cooling
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import WorldResourceMemo, memo_for
from test_c1575_portal_pattern_drift import _DriftWorld, _FRAME, _STAND
from test_portal_site import _CampWorld


class PortalRecoveryTests(unittest.TestCase):
    def test_partial_site_expires_after_twenty_seconds_even_on_repeat(self):
        now = 100.0
        memo = WorldResourceMemo(clock=lambda: now)
        frame = Frame((0, 64, 0), "x")
        with patch("mcagent.skills.nether_portal_site.memo_for", return_value=memo):
            for attempt in range(2):
                with self.subTest(attempt=attempt):
                    cool_site(None, "partial", frame, "route blocked")
                    cool_site(None, "camp", frame, "route blocked")
                    now += 19
                    self.assertTrue(site_cooling(None, "partial", frame))
                    now += 1
                    self.assertFalse(site_cooling(None, "partial", frame))
                    self.assertTrue(site_cooling(None, "camp", frame))

    def test_blocked_route_at_eight_cells_resumes_but_nine_cells_defers(self):
        frame = Frame((-1, 64, 1), "x")
        placed = frame.ring[:3]
        for distance in (8, 9):
            with self.subTest(distance=distance):
                world = _CampWorld(self, items={"obsidian": 7}, extra=dict.fromkeys(placed, "obsidian"))
                world.st["pos"] = [10.5, 64, -0.5]
                ex, state = world.session()
                memo = memo_for(state)
                memo.record_partial_portal("overworld", frame.base, frame.axis, placed, stand=_STAND)
                row, = memo.partial_portals(dimension="overworld")
                err = NavRouteBlocked("final stand blocked")

                def block_route(*args, **kwargs):
                    world.st["pos"] = [distance + 0.5, 64, -0.5]
                    raise err

                def finish():
                    _, stand, missing, _ = yield from recovery._reach_partial_portal(ex, state, row)
                    yield from build_pattern(ex, state, frame, stand=stand, limit=missing)

                with patch.object(recovery, "walk_to_landmark_anchor", side_effect=block_route):
                    if distance == 8:
                        drive(finish(), ex)
                        self.assertTrue(all(world.blocks.get(cell) == "obsidian" for cell in frame.ring))
                        self.assertFalse(site_cooling(state, "partial", frame))
                    else:
                        with self.assertRaises(EnvBlocked) as caught:
                            drive(finish(), ex)
                        self.assertIs(caught.exception.__cause__, err)
                        self.assertEqual(caught.exception.retry_after_s, 20)
                        self.assertTrue(site_cooling(state, "partial", frame))

    def test_clear_scaffold_cell_allows_completion_without_pickup(self):
        class NoPickupWorld(_DriftWorld):
            def dig(self, pos, collect=True, *, tool=None, stop_on=None):
                return super().dig(pos, collect=False, tool=tool, stop_on=stop_on)

        world = NoPickupWorld(self)
        world.items.update(dirt=0, cobblestone=4)
        ex, state = world.session()
        steps = drive(build_pattern(ex, state, _FRAME, stand=_STAND), ex)
        removed = [tuple(step["pos"]) for step in steps if step.get("purpose") == "portal_scaffold"]
        self.assertTrue(removed)
        self.assertTrue(all(cell not in world.blocks for cell in removed))
        self.assertEqual(world.items["cobblestone"], 4 - len(removed))
        self.assertTrue(all(world.blocks.get(cell) == "obsidian" for cell in _FRAME.ring))
