"""Camp setup regression for gateways that reject mixed-wood chest recipes."""
import unittest

from mcagent.client import ApiError
from mcagent.loop.policy import RulePlanner
from mcagent.runtime import EnvBlocked
from mcagent.skills.camp_base import _ensure_chest_item
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from tests.test_sprint1_camp_base import CampGridWorld


class SingleWoodChestWorld(CampGridWorld):
    def craft(self, item, count=1, *, stop_on=None):
        if item != "chest":
            return super().craft(item, count, stop_on=stop_on)
        self.calls.append(("craft", {"item": item, "count": count}))
        if not self._has_nearby_table():
            raise ApiError("need_crafting_table", "No nearby crafting table")
        for name, amount in self.items.items():
            if name.endswith("_planks") and amount >= 8 * count:
                self.items[name] -= 8 * count
                self.items[item] = self.items.get(item, 0) + count
                return {"crafted": item, "gained": count, "used_table": True}
        raise ApiError("missing_ingredients", "Missing ingredients to craft chest",
                       {"example_recipe_needs": {"oak_planks": 8}})


def crafted_items(world):
    return [args["item"] for op, args in world.calls if op == "craft"]


def camp_setup_fixture(*, birch_logs=0):
    table_pos = (1, 64, 1)
    world = SingleWoodChestWorld(
        blocks={table_pos: "crafting_table", (0, 63, 0): "grass_block", (1, 63, 0): "grass_block"},
        items={"stone_pickaxe": 1, "furnace": 1, "cooked_beef": 4,
               "oak_planks": 4, "birch_planks": 4, "birch_log": birch_logs},
    )
    world.st["time_of_day"] = 1000
    ex, state = world.session()
    memo_for(state).record_station("crafting_table", table_pos, dimension="overworld")
    return world, ex, state


class CampChestMixedPlanksTests(unittest.TestCase):
    def test_rule_dispatch_builds_camp_on_first_attempt_with_matching_log(self):
        world, ex, state = camp_setup_fixture(birch_logs=1)
        planner = RulePlanner(min_verified="offline")
        setup = planner.choose(state).skill
        self.assertEqual(setup.goal, "camp:setup")

        drive(setup, ex, state)

        self.assertEqual(crafted_items(world), ["birch_planks", "chest"])
        self.assertEqual(world.items["oak_planks"], 4)
        chest_pos = memo_for(state).get_camp()["chest"]
        self.assertEqual(world.blocks[tuple(chest_pos)], "chest")

    def test_rule_dispatch_suspends_on_mixed_rejection_until_a_matching_log_arrives(self):
        world, ex, state = camp_setup_fixture()
        planner = RulePlanner(min_verified="offline")
        setup = planner.choose(state).skill
        self.assertEqual(setup.goal, "camp:setup")

        with self.assertRaises(EnvBlocked) as blocked:
            drive(setup, ex, state, max_steps=4)

        self.assertEqual(crafted_items(world), ["chest"])
        self.assertEqual(blocked.exception.missing_predicate, "camp_chest_materials")
        self.assertEqual(blocked.exception.wake_on, "inventory_changed")
        planner.record_environment_block(setup, blocked.exception, state)
        self.assertNotEqual(getattr(planner.choose(state).skill, "goal", None), "camp:setup")

        world.items["birch_log"] = 1
        state.set_inventory(world.inventory())
        resumed = planner.choose(state).skill
        self.assertEqual(resumed.goal, "camp:setup")
        drive(resumed, ex, state)

        self.assertEqual(crafted_items(world), ["chest", "birch_planks", "chest"])
        chest_pos = memo_for(state).get_camp()["chest"]
        self.assertEqual(world.blocks[tuple(chest_pos)], "chest")

    def test_prepares_twelve_of_one_wood_when_table_must_be_crafted(self):
        world = SingleWoodChestWorld(
            blocks={(1, 63, 0): "grass_block"},
            items={"oak_planks": 8, "birch_planks": 4, "oak_log": 1},
        )
        ex, state = world.session()

        drive(_ensure_chest_item(ex, state, "overworld"), ex)

        self.assertEqual(crafted_items(world), ["oak_planks", "crafting_table", "chest"])
        self.assertEqual(state.count("chest"), 1)

    def test_rechecks_which_wood_can_supply_chest_after_table_consumes_planks(self):
        world = SingleWoodChestWorld(
            blocks={(1, 63, 0): "grass_block"},
            items={"oak_planks": 8, "birch_planks": 4, "birch_log": 1},
        )
        ex, state = world.session()

        drive(_ensure_chest_item(ex, state, "overworld"), ex)

        self.assertEqual(crafted_items(world), ["crafting_table", "birch_planks", "chest"])
        self.assertEqual(state.count("chest"), 1)

    def test_falls_back_to_combined_plank_total_on_mixed_capable_gateway(self):
        world = CampGridWorld(
            blocks={(1, 64, 1): "crafting_table"},
            items={"oak_planks": 2, "birch_planks": 2, "spruce_log": 1},
        )
        ex, state = world.session()

        drive(_ensure_chest_item(ex, state, "overworld"), ex)

        self.assertEqual(crafted_items(world), ["spruce_planks", "chest"])
        self.assertEqual(state.count("chest"), 1)
