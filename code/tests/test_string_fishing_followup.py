import unittest
from unittest.mock import patch

from mcagent.loop import GOAL_MAP, RulePlanner
from mcagent.skills.survival_fish import CatchFish
from mcagent.skills.testing import drive
from test_survival import FISH, WATER, SurvivalWorld, blocks, catch, progress


class StringFishingFollowupTests(unittest.TestCase):
    def test_planner_dispatches_rod_craft_at_reachable_shore_then_verifies_fish(self):
        goal = GOAL_MAP["fishy_business"]
        table = (-1, 64, 0)
        world = SurvivalWorld(
            {"stone_pickaxe": 1, "string": 2, "stick": 3},
            extra={WATER: "water", table: "crafting_table"}, is_day=True,
        )

        def craft_rod(w, *, item, count, **_):
            self.assertEqual((item, count), ("fishing_rod", 1))
            w.items["string"] -= 2
            w.items["stick"] -= 3
            w.items[item] = 1
            return {"crafted": item, "gained": 1}

        def cast(w, *, item, target, timeout_ms, stop_on, **_):
            self.assertEqual(item, "fishing_rod")
            self.assertEqual(w.items[item], 1)
            self.assertEqual((target, timeout_ms, stop_on), ({"pos": list(WATER)}, 45_000, ("hurt", "death")))
            return catch(w)

        def fish_progress(w, **_):
            return progress(FISH if w.items.get("salmon") else None)

        water_scan = blocks((WATER, "water"))
        world.queue("find_blocks", water_scan, blocks((list(table), "crafting_table")), water_scan)
        world.queue("craft", craft_rod)
        world.queue("use_item", cast)
        world.queue("advancements", fish_progress, fish_progress)
        ex, state = world.session()
        planner = RulePlanner(target_goal=goal.id, min_verified="offline")
        skill, reason = planner.expand_objective_skill(state)
        self.assertIsInstance(skill, CatchFish, reason)

        with patch("mcagent.skills.survival_fish.card_hit") as hit:
            steps = drive(skill, ex, state)
        hit.assert_called_once_with("C-791", "拿到线后合弓射箭或合竿钓鱼")
        world.assert_exhausted()
        self.assertEqual(ex.acts, ["craft", "use_item"])
        self.assertEqual([req["types"] for op, req in world.calls if op == "find_blocks"],
                         [["water"], ["crafting_table"], ["water"]])
        self.assertEqual({item: state.count(item) for item in ("string", "stick", "fishing_rod", "salmon")},
                         {"string": 0, "stick": 0, "fishing_rod": 1, "salmon": 1})
        self.assertEqual(steps[-1]["op"], "verify_fish")
        self.assertEqual(steps[-1]["result"], {"caught": "salmon", "gained": 1, "advancement_confirmed": True})
