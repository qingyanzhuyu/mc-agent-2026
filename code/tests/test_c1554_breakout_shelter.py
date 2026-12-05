"""C-1554: breakout and night-shelter prechecks stop only real hazards, not uncertainty."""
import unittest
from unittest.mock import patch

from mcagent.runtime import EnvBlocked
from mcagent.skills import breakout
from mcagent.skills import night_shelter as shelter
from mcagent.skills.surface_return import remember_underground
from mcagent.skills.testing import GridWorld, drive


class StuckWorld(GridWorld):
    """Script only the leg-control landing; every terrain read stays real."""

    def __init__(self, blocks, *, pos=(0.5, 64.0, 0.5), hostile=5.0, items=None):
        super().__init__(pos=pos, blocks=blocks, items=items)
        self.st.update(dimension="overworld", is_day=True, time_of_day=1000)
        if hostile is not None:
            self.st["nearest_hostile"] = {
                "name": "zombie", "id": 8, "type": "hostile", "dist": hostile,
                "pos": [pos[0] + hostile, pos[1], pos[2]],
            }


def _step_world(names, *, floor="stone", base="stone"):
    """Four walled-in columns plus the floor/base under each: the bot cannot unstick strictly."""
    blocks = {(0, 63, 0): floor, (0, 62, 0): base}
    for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        blocks[(dx, 63, dz)] = "stone"
        blocks[(dx, 64, dz)] = names
        blocks[(dx, 65, dz)] = names
    return blocks


class PlainStanceTests(unittest.TestCase):
    def test_plain_stance_accepts_a_solid_floor_outside_the_dry_whitelist(self):
        blocks = {(0, 63, 0): {"name": "snow_block"}, (0, 64, 0): {"name": "air"},
                  (0, 65, 0): {"name": "air"}}
        self.assertTrue(breakout._plain_stance(blocks, (0, 64, 0)))

    def test_plain_stance_rejects_liquid_and_a_solid_head(self):
        blocks = {(0, 63, 0): {"name": "water"}, (0, 64, 0): {"name": "air"},
                  (0, 65, 0): {"name": "air"}}
        self.assertFalse(breakout._plain_stance(blocks, (0, 64, 0)))
        blocks = {(0, 63, 0): {"name": "stone"}, (0, 64, 0): {"name": "air"},
                  (0, 65, 0): {"name": "stone"}}
        self.assertFalse(breakout._plain_stance(blocks, (0, 64, 0)))
        blocks = {(0, 63, 0): {"name": "stone"}, (0, 64, 0): {"name": "air"},
                  (0, 65, 0): {"name": "tall_grass"}}
        self.assertTrue(breakout._plain_stance(blocks, (0, 64, 0)))
        # A decorative non-collision block is not a standing surface, only an unread cell is.
        blocks = {(0, 63, 0): {"name": "torch"}, (0, 64, 0): {"name": "air"},
                  (0, 65, 0): {"name": "air"}}
        self.assertFalse(breakout._plain_stance(blocks, (0, 64, 0)))
        blocks = {(0, 63, 0): {"name": "oak_log"}, (0, 64, 0): {"name": "air"},
                  (0, 65, 0): {"name": "air"}}
        self.assertTrue(breakout._plain_stance(blocks, (0, 64, 0)))

    def test_escape_hazard_vetoes_only_observed_liquid_fire_and_void(self):
        self.assertTrue(breakout._escape_hazard({"name": "lava"}))
        self.assertTrue(breakout._escape_hazard({"name": "water"}))
        self.assertTrue(breakout._escape_hazard({"name": "magma_block"}))
        self.assertTrue(breakout._escape_hazard({"name": "void_air"}))
        self.assertFalse(breakout._escape_hazard({"name": "stone"}))
        self.assertFalse(breakout._escape_hazard(None))  # unread is not evidence of lava

    def test_relaxed_pick_stance_uses_a_snow_block_floor_and_strict_does_not(self):
        world = GridWorld(blocks={(0, 63, 0): "snow_block"})
        ex, state = world.session()
        cell = (0, 64, 0)
        with patch.object(breakout, "card_hit") as hit:
            self.assertEqual(breakout._pick_stance(ex, state, [cell], relaxed=False), (None, False))
            self.assertFalse(hit.called)
            self.assertEqual(breakout._pick_stance(ex, state, [cell], relaxed=True), (cell, True))
            hit.assert_called_once()

    def test_relaxed_pick_stance_still_rejects_a_water_floor(self):
        world = GridWorld(blocks={(0, 63, 0): "water"})
        ex, state = world.session()
        self.assertEqual(breakout._pick_stance(ex, state, [(0, 64, 0)], relaxed=True), (None, False))


class ForcedEscapeTests(unittest.TestCase):
    def test_strict_terrain_paths_veto_but_a_plain_stone_step_is_taken(self):
        world = StuckWorld(_step_world("stone"))
        ex, state = world.session()
        remember_underground(state)

        def step(_ex, _state, target, **kwargs):
            self.assertEqual(kwargs["max_steps"], 1)
            world.st["pos"] = list(target)
            yield {"op": "control"}
            return True

        with (patch.object(breakout.nav_control, "available", return_value=True),
              patch.object(breakout.nav_control, "control_unstick", side_effect=lambda *a, **k: iter(())),
              patch.object(breakout.nav_control, "control_step_to", side_effect=step),
              patch.object(breakout, "card_hit") as hit):
            skill = breakout.BreakoutTerrain()
            steps = drive(skill, ex, state)
        self.assertTrue(skill.unstuck)
        self.assertEqual([row["op"] for row in steps], ["dig", "dig", "control"])
        self.assertGreaterEqual(hit.call_count, 1)

    def test_forced_step_pads_an_observed_gap_before_walking_out(self):
        blocks = {(0, 63, 0): "stone", (0, 62, 0): "stone", (1, 62, 0): "stone"}
        world = StuckWorld(blocks, items={"dirt": 1})
        ex, state = world.session()
        remember_underground(state)

        def step(_ex, _state, target, **kwargs):
            world.st["pos"] = list(target)
            yield {"op": "control"}
            return True

        with (patch.object(breakout.nav_control, "available", return_value=True),
              patch.object(breakout.nav_control, "control_unstick", side_effect=lambda *a, **k: iter(())),
              patch.object(breakout.nav_control, "control_step_to", side_effect=step)):
            skill = breakout.BreakoutTerrain()
            steps = drive(skill, ex, state)
        self.assertTrue(skill.unstuck)
        self.assertEqual([row["op"] for row in steps], ["place", "control"])
        self.assertEqual(world.blocks[(1, 63, 0)], "dirt")

    def test_observed_liquid_on_every_side_still_raises_env_blocked(self):
        world = StuckWorld(_step_world("water", floor="water", base="lava"))
        ex, state = world.session()
        remember_underground(state)
        with (patch.object(breakout.nav_control, "available", return_value=True),
              patch.object(breakout.nav_control, "control_unstick", side_effect=lambda *a, **k: iter(())),
              self.assertRaises(EnvBlocked)):
            drive(breakout.BreakoutTerrain(), ex, state)
        self.assertFalse(ex.acts)

    def test_liquid_behind_one_cut_skips_only_that_direction(self):
        blocks = _step_world("stone")
        # The east wall opens onto lava: no precheck relaxation may cut into it, but the
        # bot still escapes through a different observed dry wall.
        blocks[(2, 64, 0)] = "lava"
        world = StuckWorld(blocks)
        ex, state = world.session()
        remember_underground(state)

        def step(_ex, _state, target, **kwargs):
            world.st["pos"] = list(target)
            yield {"op": "control"}
            return True

        with (patch.object(breakout.nav_control, "available", return_value=True),
              patch.object(breakout.nav_control, "control_unstick", side_effect=lambda *a, **k: iter(())),
              patch.object(breakout.nav_control, "control_step_to", side_effect=step)):
            skill = breakout.BreakoutTerrain()
            drive(skill, ex, state)
        self.assertTrue(skill.unstuck)
        self.assertEqual(world.blocks[(1, 64, 0)], "stone")
        self.assertEqual(world.blocks[(1, 65, 0)], "stone")
        self.assertNotEqual(world.st["pos"], [0.5, 64.0, 0.5])
        self.assertTrue(ex.acts)


class BuryBearingTests(unittest.TestCase):
    def test_snow_and_covered_sand_bear_load_but_exposed_sand_does_not(self):
        self.assertTrue(shelter._bury_bearing({(0, 63, 0): {"name": "snow_block"}}, (0, 63, 0)))
        snap = {(0, 63, 0): {"name": "sand"}, (0, 64, 0): {"name": "stone"}}
        self.assertTrue(shelter._bury_bearing(snap, (0, 63, 0)))
        snap = {(0, 63, 0): {"name": "sand"}, (0, 64, 0): {"name": "air"}}
        self.assertFalse(shelter._bury_bearing(snap, (0, 63, 0)))

    def test_sand_may_be_dug_only_when_nothing_above_can_fall(self):
        snap = {(0, 63, 0): {"name": "sand"}, (0, 64, 0): {"name": "stone"}}
        self.assertTrue(shelter._bury_cuttable(snap, (0, 63, 0), ((0, 63, 0),)))
        snap = {(0, 63, 0): {"name": "sand"}, (0, 64, 0): {"name": "lava"}}
        self.assertFalse(shelter._bury_cuttable(snap, (0, 63, 0), ((0, 63, 0),)))
        snap = {(0, 62, 0): {"name": "sand"}, (0, 63, 0): {"name": "sand"},
                (0, 64, 0): {"name": "stone"}}
        self.assertTrue(shelter._bury_cuttable(snap, (0, 62, 0), ((0, 62, 0), (0, 63, 0))))

    def test_a_carried_log_is_the_last_resort_cap(self):
        self.assertEqual(shelter._bury_materials({"oak_log": 2}), ("oak_log", None))
        self.assertIsNone(shelter._bury_materials({"oak_log": 1}))
        self.assertIsNone(shelter._bury_materials({"sand": 2}))  # gravity blocks stay non-caps

    def test_bury_stock_puts_a_log_behind_every_preferred_cap(self):
        world = GridWorld(items={"oak_log": 1, "dirt": 1})
        _, state = world.session()
        stock = shelter._bury_stock(state)
        self.assertEqual(stock.get("oak_log"), 1)
        self.assertLess(list(stock).index("dirt"), list(stock).index("oak_log"))


if __name__ == "__main__":
    unittest.main()
