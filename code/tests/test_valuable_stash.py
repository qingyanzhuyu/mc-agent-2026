"""C-1516: excess valuables take a deliberate short trip into the camp chest before night/mine work."""
import unittest

from mcagent.loop.policy import RulePlanner
from mcagent.skills.camp_base import ManageCampChest
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from test_sprint1_camp_base import CampGridWorld


class _OpenSkyView:
    """Cache-only ceiling names the dispatch gate reads before a stash trip."""

    def prefetch_names(self, cells, **_kwargs):
        return {tuple(cell): "air" for cell in cells}


def dusk_chest_world(*, distance=20, items=None):
    chest = (distance, 64, 0)
    blocks = {(x, 63, 0): "stone" for x in range(distance + 2)}
    blocks[chest] = "chest"
    world = CampGridWorld(pos=(0.5, 64, 0.5),
                          items=items if items is not None else {"obsidian": 7, "stone_pickaxe": 1},
                          blocks=blocks)
    world.st.update(is_day=True, time_of_day=11500, nearest_hostile=None)
    ex, state = world.session()
    state.terrain_view = _OpenSkyView()
    memo_for(state).set_camp(chest, chest=chest, shelter_tier=1)
    return world, ex, state, chest


class ValuableStashTests(unittest.TestCase):
    def test_dusk_obsidian_walks_to_camp_chest_twenty_blocks_away(self):
        world, ex, state, chest = dusk_chest_world()

        decision = RulePlanner(min_verified="offline").choose_proactive_survival(state)

        self.assertIsNotNone(decision)
        self.assertEqual(decision.skill.name, "manage_camp_chest")
        self.assertEqual(decision.skill.args, {"mode": "deposit"})
        drive(decision.skill, ex, state)
        self.assertEqual(world.containers[chest], {"obsidian": 7})
        self.assertGreater(world.st["pos"][0], 15)
        self.assertTrue(any(op == "move_to" for op, _ in world.calls))

    def test_camp_chest_beyond_the_stash_radius_does_not_pull_a_detour(self):
        _, _, state, _ = dusk_chest_world(distance=33)

        decision = RulePlanner(min_verified="offline").choose_proactive_survival(state)

        self.assertFalse(decision is not None and decision.skill is not None
                         and decision.skill.name == "manage_camp_chest"
                         and decision.skill.args["mode"] == "deposit")
        self.assertFalse(ManageCampChest(mode="deposit").can_start(state))

    def test_valuables_inside_the_stash_radius_but_below_surplus_wait(self):
        _, _, state, _ = dusk_chest_world(items={"obsidian": 3, "stone_pickaxe": 1})

        decision = RulePlanner(min_verified="offline").choose_proactive_survival(state)

        self.assertFalse(decision is not None and decision.skill is not None
                         and decision.skill.name == "manage_camp_chest"
                         and decision.skill.args["mode"] == "deposit")


if __name__ == "__main__":
    unittest.main()
