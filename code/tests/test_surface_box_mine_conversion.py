"""C-1522: a rich ground box becomes a sealed mine stair instead of a night-long wait."""
import unittest
from unittest.mock import patch

from mcagent.skills.base import _COOLDOWN
from mcagent.skills.night_mine_entry import NightShelterDescent, surface_pit_mine_ready
from mcagent.skills.sightline import block_cell
from mcagent.skills.testing import drive
import test_night_sealed_mining as sealed_mining


class SurfaceBoxMineConversionTests(unittest.TestCase):
    def setUp(self):
        cooldowns = patch.dict(_COOLDOWN, clear=True)
        cooldowns.start()
        self.addCleanup(cooldowns.stop)

    def box(self, items, **kwargs):
        return sealed_mining.NightCheckMiningPolicyTests._sealed_room(
            self, items=items, kind="surface_box", **kwargs,
        )

    def test_full_health_iron_pick_rich_box_opens_a_sealed_stair(self):
        world, ex, state = self.box({
            "stone_pickaxe": 1, "iron_pickaxe": 1, "stone_sword": 1, "cobblestone": 100,
        })
        info = state.get_sealed_shelter()
        self.assertTrue(surface_pit_mine_ready(state, state.st, info))
        self.assertEqual(NightShelterDescent.blocked(state), "")
        skill = self._choose(state)
        self.assertEqual(skill.name, "night_shelter_descent")
        drive(skill, ex, state)
        seal = state.get_sealed_shelter()
        self.assertEqual(seal["kind"], "mine")
        here = block_cell(state.pos)
        self.assertLess(here[1], 64)
        self.assertIn(here, seal["mine_cells"])
        self.assertTrue(state.is_in_sealed_shelter())
        self.assertTrue(any(cell[1] == 64 for cell in world.dug))
        self.assertTrue(any(cell[1] == 63 for cell in world.dug))
        self.assertTrue(all(world.get_block(cell)["name"] == "cobblestone" for cell in seal["exit_plan"]["seal_cells"]))
        self.assertLess(world.items.get("cobblestone", 0), 100)

    def test_low_health_or_few_cobbles_keeps_the_box_waiting(self):
        for health, cobble in ((10.0, 100), (20.0, 20)):
            with self.subTest(health=health, cobble=cobble):
                _, _, state = self.box(
                    {"stone_pickaxe": 1, "stone_sword": 1, "cobblestone": cobble}, health=health,
                )
                state.set_sealed_shelter({**state.get_sealed_shelter(), "entered_at": float("inf")})
                self.assertFalse(surface_pit_mine_ready(state, state.st, state.get_sealed_shelter()))
                self.assertEqual(self._choose(state).name, "night_shelter")

    def test_four_blocked_stair_directions_try_a_sealed_side_pocket(self):
        world, ex, state = sealed_mining.NightCheckMiningPolicyTests._sealed_room(
            self, items={"stone_pickaxe": 1, "stone_sword": 1, "cobblestone": 8},
        )
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            world.overrides[dx, 62, dz] = "water"
        info = {**state.get_sealed_shelter(), "entered_at": float("inf")}
        state.set_sealed_shelter(info)
        skill = self._choose(state)
        self.assertEqual(skill.name, "night_shelter_descent")
        drive(skill, ex, state)
        seal = state.get_sealed_shelter()
        self.assertEqual(seal["kind"], "mine")
        self.assertTrue(any(cell[1] in (64, 65) for cell in world.dug))
        self.assertGreater(len(seal["mine_cells"]), 1)
        self.assertTrue(all(world.get_block(cell)["name"] == "cobblestone"
                            for cell in info["exit_plan"]["seal_cells"]))

    @staticmethod
    def _choose(state):
        from mcagent.loop.policy import RulePlanner

        return RulePlanner().choose(state).skill


if __name__ == "__main__":
    unittest.main()
