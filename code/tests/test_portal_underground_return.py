"""An obsidian-less frame needs the surface pool, and a steep shore needs dry level ground."""
import unittest
from unittest.mock import patch

from mcagent.loop.policy import RulePlanner
from mcagent.runtime import Replan
from mcagent.skills.nether import _recover_portal_start
from mcagent.skills.nether_portal import Frame
from mcagent.skills.nether_portal_recovery import cast_portal, dry_cast_sites
from mcagent.skills.nether_portal_site import plan_worksite
from mcagent.skills.surface_return import remember_underground
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from test_nether import NetherWorld
from test_portal_site import _BucketActions, _CampWorld

_BANK = (0, 64, -15)
_SOURCES = {(x, 62, z) for x in range(-5, 6) for z in range(-26, -18)}


def _run(flow, ex, max_steps=5000):
    """Drive a generator to completion and return its value with the recorded steps."""
    steps = []
    for _ in range(max_steps):
        before = len(ex.acts)
        try:
            steps.append(next(flow))
        except StopIteration as done:
            return done.value, steps
        if len(ex.acts) - before > 1:
            raise AssertionError(f"一步发了 {len(ex.acts) - before} 个阻塞动作")
    raise AssertionError(f"{max_steps} 步还没结束")


class _SteepShoreWorld(NetherWorld):
    """A one-cell bank hollow walled in obsidian beside a sunken pool, open shelf two cells inland."""

    def __init__(self, case, *, observed=()):
        shelf = {(x, 63, z): "stone" for x in range(-14, 15) for z in range(-17, 9)}
        pit = {(x, 61, z): "stone" for x in range(-8, 9) for z in range(-26, -17)}
        lava = dict.fromkeys(_SOURCES, "lava")
        hollow = {(x, y, z): "obsidian"
                  for x, z in ((0, -16), (0, -14), (-1, -15), (1, -15)) for y in (63, 64, 65)}
        hollow[(0, 63, -15)] = "stone"
        # The live scan returns nearest blocks first; keep the fixture in that order.
        default = sorted(((x, 63, z) for x in range(-8, 9) for z in range(-13, 1)),
                         key=lambda cell: abs(cell[0] - _BANK[0]) + abs(cell[1] - _BANK[1]) + abs(cell[2] - _BANK[2]))
        super().__init__(items={"diamond_pickaxe": 1, "dirt": 0, "cobblestone": 32,
                                "water_bucket": 1, "bucket": 1, "flint_and_steel": 1},
                         extra={**shelf, **pit, **lava, **hollow},
                         observed=tuple(observed) or tuple(default))
        self.st.update(pos=[0.5, 64.0, -14.5])
        self.case = case
        self.sources = set(_SOURCES)
        self.properties = dict.fromkeys(_SOURCES, {"level": 0})


class PortalUndergroundReturnTests(unittest.TestCase):
    def _underground_state(self, *, items=None, anchor=(80, 62, 0)):
        world = NetherWorld(items={"water_bucket": 1, "bucket": 1, "flint_and_steel": 1,
                                   "diamond_pickaxe": 1, **(items or {})})
        world.st.update(pos=[0.5, 51.0, 0.5])
        _, state = world.session()
        memo_for(state).record_seen("lava_source", "lava", anchor)
        remember_underground(state)
        return state

    def test_obsidianless_frame_with_no_near_lava_climbs_out_first(self):
        state = self._underground_state()
        self.assertTrue(RulePlanner._requires_surface_skill("build_and_enter_portal", state))

    def test_near_pool_stock_or_active_gate_keeps_the_work_underground(self):
        near = self._underground_state(anchor=(8, 51, 0))
        self.assertFalse(RulePlanner._requires_surface_skill("build_and_enter_portal", near))
        stock = self._underground_state(items={"obsidian": 10})
        self.assertFalse(RulePlanner._requires_surface_skill("build_and_enter_portal", stock))
        active = self._underground_state()
        memo_for(active).record_active_portal((0, 63, 0), dimension="overworld")
        self.assertFalse(RulePlanner._requires_surface_skill("build_and_enter_portal", active))
        world = NetherWorld(items={"water_bucket": 1, "bucket": 1, "flint_and_steel": 1,
                                   "diamond_pickaxe": 1})
        _, surface = world.session()
        memo_for(surface).record_seen("lava_source", "lava", (80, 62, 0))
        self.assertFalse(RulePlanner._requires_surface_skill("build_and_enter_portal", surface))

    def _session(self, *, observed=()):
        world = _SteepShoreWorld(self, observed=observed)
        ex, state = world.session()
        memo = memo_for(state)
        for cell in world.sources:
            memo.record_seen("lava_source", "lava", cell)
        return world, ex, state

    def test_steep_shore_moves_to_dry_ground_and_casts_with_bucket_lava(self):
        world, ex, state = self._session()
        actions = _BucketActions(self, world.sources)
        world.queue("interact", *([actions] * 80))

        result, _ = _run(cast_portal(ex, state, _BANK, recover_standing=_recover_portal_start), ex)

        self.assertIsNotNone(result)
        _, stand = result
        self.assertGreaterEqual(abs(stand[2] - _BANK[2]), 3, "the dry shelf stance was not adopted")
        self.assertEqual(len(actions.recovered), 10, f"incomplete frame: {sorted(actions.recovered)}")
        self.assertTrue(all(world.blocks.get(cell) == "obsidian" for cell in actions.recovered))
        self.assertNotEqual(state.st["pos"], [0.5, 64.0, -14.5], "the enclosed bank was never left")
        self.assertGreaterEqual(len(actions.fetched), 9)

    def test_dry_cast_sites_reach_level_ground_past_the_sill_window(self):
        # Only the far shelf is observed: it sits 14 m from the bank and 18 m from the pool.
        observed = tuple((x, 63, z) for x in range(-4, 5) for z in (-1, 0))
        world, ex, state = self._session(observed=observed)
        sites = dry_cast_sites(ex, state, _SOURCES)
        self.assertIn((0, 64, -1), sites)
        for stand in sites:
            for source in _SOURCES:
                self.assertGreater(sum((a - b) ** 2 for a, b in zip(stand, source)), 64,
                                   f"{stand} is inside the eight-block sill window")

    def test_cast_face_cuts_surface_cover_and_cheap_ore(self):
        frame = Frame((-1, 64, 1), "x")
        ore, cover = frame.at(0, 2), frame.at(1, 2)
        world = _CampWorld(self, items={"lava_bucket": 1, "water_bucket": 1},
                           extra={ore: "coal_ore", cover: "short_grass"})
        ex, state = world.session()
        site = plan_worksite(ex, state, (0, 64, 0), frame, (0, -1), ((0, 64, 0),), cast=True)
        self.assertIsNotNone(site)
        self.assertIn(ore, site.cut)
        self.assertIn(cover, site.cut)

    def test_blocked_dry_site_reports_the_same_shore_failure(self):
        world, ex, state = self._session()
        world.observed = ()
        with patch("mcagent.skills.nether_portal_recovery.build_shaped_portal",
                   side_effect=lambda *args, **kwargs: iter(())):
            with self.assertRaisesRegex(Replan, "没找到平地"):
                drive(cast_portal(ex, state, _BANK, recover_standing=_recover_portal_start), ex, state)
        self.assertEqual(state.count("obsidian"), 0)


if __name__ == "__main__":
    unittest.main()
