"""Covered-shore food fishing regressions for C-1586."""
import unittest
from time import monotonic
from unittest.mock import patch

from mcagent.runtime import EnvBlocked, Replan
from mcagent.loop.policy import CampaignPlanner
from mcagent.skills.observations import observe_block
from mcagent.skills.survival_fish import (
    CatchFish, FishFoodUnavailable, covered_cast_water_seen, fish_for_food,
)
from mcagent.skills.testing import drive
from test_food_fallback_sources import ProvisionWorld


class CoveredFishingTests(unittest.TestCase):
    def night_world(self, blocks, **kwargs):
        return ProvisionWorld(blocks=blocks, items={"fishing_rod": 1}, is_day=False,
                              time_of_day=16000, **kwargs)

    def fish(self, ex, state):
        return drive(fish_for_food(ex, state, deadline=monotonic() + 10), ex)

    def test_hungry_night_planner_dispatches_only_with_observed_covered_shore(self):
        water, roof = (1, 63, 0), (0, 66, 0)
        for covered in (False, True):
            with self.subTest(covered=covered):
                blocks = {water: "water"} | ({roof: "stone"} if covered else {})
                world = self.night_world(blocks, food=10)
                ex, state = world.session()
                for pos in (water, (1, 64, 0), (0, 63, 0), (0, 64, 0), (0, 65, 0), roof):
                    observe_block(ex, pos, force=True)
                decision = CampaignPlanner().select(state, [])
                if covered:
                    self.assertEqual(decision.skill.name, "gather_food")
                    drive(decision.skill, ex, state)
                    self.assertEqual(state.count("cod"), 1)
                else:
                    self.assertFalse(decision.skill is not None and decision.skill.name == "gather_food")

    def test_nearest_covered_bank_beats_nearest_water_and_exposed_bank(self):
        exposed_water = (0, 63, 1)
        nearer_water = (2, 63, 0)
        chosen_water = (-2, 63, 2)
        world = self.night_world({
            exposed_water: "water", nearer_water: "water", chosen_water: "water",
            (3, 66, 0): "stone", (-1, 66, 2): "oak_planks",
        })
        ex, state = world.session()
        with patch("mcagent.skills.survival_fish.card_hit") as hit:
            steps = self.fish(ex, state)

        self.assertEqual(ex.acts, ["move_to", "use_item"])
        self.assertEqual(world.st["pos"], [-0.5, 64, 2.5])
        self.assertEqual(world.calls[-1][1]["target"], {"pos": list(chosen_water)})
        self.assertEqual(world.calls[-1][1]["stop_on"], ("hurt", "death"))
        self.assertLessEqual(world.calls[-1][1]["timeout_ms"], 10_000)
        self.assertEqual(steps[-1]["result"], {"caught": "cod", "gained": 1})
        self.assertEqual(state.count("cod"), 1)
        self.assertEqual(sum(call.args[0] == "C-1586" for call in hit.call_args_list), 2)

    def test_night_rejects_exposed_or_flooded_bank_and_closed_water(self):
        water, cover = (1, 63, 0), (0, 66, 0)
        for blocks in ({}, {cover: "oak_leaves"}, {cover: "stone", (0, 64, 0): "water"},
                       {cover: "stone", (1, 65, 0): "stone"}):
            with self.subTest(blocks=blocks):
                world = self.night_world({water: "water", **blocks})
                ex, state = world.session()
                with self.assertRaises(EnvBlocked):
                    self.fish(ex, state)
                self.assertEqual(ex.acts, [])

    def test_cached_evidence_needs_known_cover_and_does_not_observe(self):
        water, cover = (1, 63, 0), (0, 66, 0)
        world = self.night_world({water: "water", cover: "stone"})
        ex, state = world.session()
        for y in range(63, 72):
            observe_block(ex, (1, y, 0))
        for y in range(63, 66):
            observe_block(ex, (0, y, 0))
        with patch.object(world, "get_block", side_effect=AssertionError("uncached observation")):
            self.assertFalse(covered_cast_water_seen(state, state.snapshot()))
        observe_block(ex, cover)
        with (patch.object(world, "get_block", side_effect=AssertionError("uncached observation")),
              patch.object(world, "status", side_effect=AssertionError("status observation"))):
            self.assertTrue(covered_cast_water_seen(state, state.snapshot()))
            self.assertFalse(covered_cast_water_seen(state, {**state.snapshot(), "in_water": True}))
            self.assertFalse(covered_cast_water_seen(state, {**state.snapshot(), "dimension": "the_nether"}))

    def test_lost_roof_or_new_hostile_after_approach_aborts_cast(self):
        roof = (2, 66, 0)
        for lost_roof in (True, False):
            with self.subTest(lost_roof=lost_roof):
                world = self.night_world({(3, 63, 0): "water", roof: "stone"})
                ex, state = world.session()
                move_to = world.move_to

                def move_and_change(*args, **kwargs):
                    result = move_to(*args, **kwargs)
                    if lost_roof:
                        # Another player can remove the roof without invalidating our observation cache.
                        del world.blocks[roof]
                    else:
                        world.st["nearest_hostile"] = {"id": 17, "name": "zombie", "dist": 4}
                    return result

                with patch.object(world, "move_to", side_effect=move_and_change):
                    with self.assertRaises(FishFoodUnavailable if lost_roof else Replan):
                        self.fish(ex, state)
                self.assertEqual(ex.acts, ["move_to"])

    def test_does_not_leave_sealed_shelter_to_fish(self):
        world = self.night_world({(3, 63, 0): "water", (2, 66, 0): "stone"})
        ex, state = world.session()
        state.set_sealed_shelter({"pos": state.snapshot()["pos"], "dim": "overworld"})
        with self.assertRaises(FishFoodUnavailable):
            self.fish(ex, state)
        self.assertEqual(ex.acts, [])

    def test_advancement_does_not_require_night_cover(self):
        world = self.night_world({(1, 63, 0): "water"})
        ex, state = world.session()
        drive(CatchFish(), ex, state)
        self.assertEqual(ex.acts, ["use_item"])
        self.assertEqual(state.count("cod"), 1)

    def test_catch_without_inventory_gain_does_not_log_food_acquisition(self):
        world = self.night_world({(1, 63, 0): "water", (0, 66, 0): "stone"})
        ex, state = world.session()
        with (patch.object(world, "use_item", return_value={"caught": "cod"}),
              patch("mcagent.skills.survival_fish.card_hit") as hit):
            with self.assertRaises(FishFoodUnavailable):
                self.fish(ex, state)
        self.assertEqual(ex.acts, ["use_item"])
        self.assertEqual(sum(call.args[0] == "C-1586" for call in hit.call_args_list), 1)
