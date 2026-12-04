"""Known-village dispatch, observed trade, supplies, and daytime respawn binding."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.goals import GOAL_MAP, goal_opportunity_available, is_goal_achieved, rank_actionable_goals
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.t2_workstations import BrewPotion, TradeVillager
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from test_village_trade import VillageWorld, offer


VILLAGE = (145, 64, 0)
BED = (147, 64, -2)
CAMP_CHEST = (146, 64, 2)
LOOT_CHEST = (149, 64, 1)


class ChecklistWorld(VillageWorld):
    def __init__(self):
        terrain = {(x, 63, z): "stone" for x in range(0, 199) for z in range(-6, 7)}
        terrain.update({VILLAGE: "bell", (147, 64, 2): "lectern", BED: "red_bed",
                        (148, 64, -2): "red_bed", CAMP_CHEST: "chest", LOOT_CHEST: "chest"})
        terrain.update({(x, 64, 3): "hay_block" for x in range(140, 149)})
        terrain.update({(x, 63, 0): "dirt_path" for x in range(149, 162)})
        super().__init__(items={"coal": 20, "emerald": 2}, blocks=terrain,
                         offers=[offer(0, "emerald", 1, "bread"), offer(1, "coal", 15)])
        self.villagers[0]["pos"] = [164.5, 64, 0.5]
        self.chests = {CAMP_CHEST: {"obsidian": 32}, LOOT_CHEST: {"bread": 2, "obsidian": 4}}
        self.fail_chest = False

    def get_entities(self, radius=32, types=None):
        # Script a village whose merchant is only observed after the path stop.
        if self.st["pos"][0] < 151:
            return {"entities": []}
        return super().get_entities(radius, types)

    def window_view(self, target, *, stop_on=None):
        if "entity_id" in target:
            return super().window_view(target, stop_on=stop_on)
        pos = tuple(target["pos"])
        self.calls.append(("chest_view", {"pos": pos}))
        if self.fail_chest:
            raise ApiError("no_window", "chest obstructed")
        return {"window": "chest", "sections": {"container": [
            {"name": item, "count": count} for item, count in self.chests[pos].items()
        ]}}

    def window_act(self, target, ops, *, stop_on=None):
        if "entity_id" in target:
            return super().window_act(target, ops, stop_on=stop_on)
        self.calls.append(("chest_take", {"ops": deepcopy(ops)}))
        for op in ops:
            assert op["op"] == "take" and op["from"] == "container"
            item = op["item"]
            self.items[item] = self.items.get(item, 0) + self.chests[tuple(target["pos"])].pop(item)
        return {"done": ops}

    def interact(self, pos=None, entity_id=None, item=None, *, stop_on=None):
        self.calls.append(("interact", {"pos": tuple(pos)}))
        return {"slept": False, "interacted": True, "daytime": True}

    def start(self):
        ex, state = self.session()
        memo = memo_for(state)
        memo.record_landmark("village", VILLAGE)
        memo.set_camp((145, 64, 2), chest=CAMP_CHEST)
        return ex, state, memo


class VillageRunTests(unittest.TestCase):
    def test_visit_trades_existing_stock_loots_noncamp_chest_and_binds_day_bed(self):
        world = ChecklistWorld()
        ex, state, memo = world.start()
        self.assertTrue(goal_opportunity_available(GOAL_MAP["trade"], state))
        self.assertEqual([step.step_goal.id for step in rank_actionable_goals(state, (GOAL_MAP["trade"],))], ["trade"])
        trade = TradeVillager()
        drive(trade, ex, state)
        self.assertEqual(trade.verify_done(state), "")
        self.assertEqual((state.count("coal"), state.count("emerald"), state.count("obsidian")), (5, 3, 4))
        self.assertEqual([c["ops"][0]["option"] for op, c in world.calls if op == "window_act"], [1])
        self.assertEqual([c["pos"] for op, c in world.calls if op == "chest_view"], [LOOT_CHEST])
        self.assertEqual([c["ops"][0]["item"] for op, c in world.calls if op == "chest_take"], ["obsidian"])
        self.assertGreaterEqual(state.count("hay_block"), 1)
        self.assertLessEqual(state.count("hay_block"), 6)
        self.assertEqual(len([c for op, c in world.calls if op == "interact"]), 1)
        self.assertIsNotNone(memo.get_respawn_bed())
        self.assertTrue(memo.stations("bed"))
        self.assertTrue(is_goal_achieved(GOAL_MAP["form_obsidian"], state, set()))
        self.assertFalse(is_goal_achieved(GOAL_MAP["sleep_in_bed"], state, set()))
        self.assertFalse(state.st["is_sleeping"])

    def test_optional_chest_miss_keeps_hay_and_never_clicks_over_an_existing_bed(self):
        world = ChecklistWorld()
        world.fail_chest = True
        ex, state, memo = world.start()
        memo.set_respawn_bed((4, 64, 0), (3, 64, 0), "white_bed")
        old = memo.get_respawn_bed()
        drive(TradeVillager(), ex, state)
        self.assertEqual(memo.get_respawn_bed(), old)
        self.assertNotIn("interact", ex.acts)
        self.assertGreater(state.count("hay_block"), 0)

    def test_expired_chest_phase_leaves_time_for_hay_and_bed(self):
        world = ChecklistWorld()
        ex, state, memo = world.start()
        clock = 100
        view = world.window_view

        def slow_chest(target, **kwargs):
            nonlocal clock
            result = view(target, **kwargs)
            if "pos" in target:
                clock += 61
            return result

        world.window_view = slow_chest
        with patch("mcagent.skills.village_supplies.monotonic", side_effect=lambda: clock):
            drive(TradeVillager(), ex, state)
        self.assertIn(("chest_view", {"pos": LOOT_CHEST}), world.calls)
        self.assertEqual(state.count("obsidian"), 0)
        self.assertGreater(state.count("hay_block"), 0)
        self.assertIsNotNone(memo.get_respawn_bed())

    def test_merchant_miss_does_not_discard_supplies(self):
        world = ChecklistWorld()
        world.villagers.clear()
        ex, state, _ = world.start()
        with self.assertRaises(EnvBlocked):
            drive(TradeVillager(), ex, state)
        self.assertEqual(state.count("obsidian"), 4)
        self.assertGreater(state.count("hay_block"), 0)

    def test_night_and_low_health_do_not_depart(self):
        for fields in ({"is_day": False, "time_of_day": 14000}, {"health": 13}):
            with self.subTest(fields=fields):
                world = ChecklistWorld()
                world.st.update(fields)
                ex, state, _ = world.start()
                self.assertFalse(goal_opportunity_available(GOAL_MAP["trade"], state))
                with self.assertRaises(Replan):
                    drive(TradeVillager().run(ex, state), ex)
                self.assertEqual(ex.acts, [])

    def test_cached_village_beyond_160_blocks_is_not_a_trade_destination(self):
        world = ChecklistWorld()
        world.st["pos"] = [-16.5, 64, 0.5]
        _, state, _ = world.start()
        self.assertFalse(goal_opportunity_available(GOAL_MAP["trade"], state))

    def test_daylight_loss_during_outbound_route_stops_before_second_leg(self):
        world = ChecklistWorld()
        move = world.move_to

        def after_dusk(*args, **kwargs):
            receipt = move(*args, **kwargs)
            world.night()
            return receipt

        world.move_to = after_dusk
        ex, state, _ = world.start()
        with self.assertRaises(Replan):
            drive(TradeVillager(), ex, state)
        self.assertEqual(ex.acts, ["move_to"])

    def test_village_brewing_stand_with_water_bottle_is_not_a_brewing_route(self):
        world = ChecklistWorld()
        world.items = {"potion": 1}
        ex, state, memo = world.start()
        memo.record_station("brewing_stand", (146, 64, 1))
        spec = GOAL_MAP["brew_potion"]
        self.assertIn("obtain_blaze_rod", spec.prereq_goals)
        self.assertIn("nether_fortress", spec.requires_landmarks)
        skill = BrewPotion(**spec.args_dict)
        self.assertFalse(skill.can_start(state))
        with self.assertRaises(Replan):
            drive(skill.run(ex, state), ex)
        self.assertEqual(ex.acts, [])
