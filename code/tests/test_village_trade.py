"""C-258 village visit using observed offers, terrain, and independent outcomes."""
from __future__ import annotations

from copy import deepcopy
from math import dist
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.goals import GOAL_MAP
from mcagent.loop.policy import RulePlanner
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.landmark_nav import LandmarkRouteBlocked
from mcagent.skills.survival_camp import SleepInBed, nearby_village_bed
from mcagent.skills.t2_workstations import TradeVillager
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for


def offer(index, pay, count, reward="emerald", *, available=True):
    return {"index": index, "give": [{"name": pay, "count": count}],
            "get": {"name": reward, "count": 1}, "available": available}


class VillageWorld(GridWorld):
    def __init__(self, *, items=None, blocks=None, offers=(), entity="villager", local_window=False):
        ground = {(x, 63, z): "stone" for x in range(-16, 17) for z in range(-16, 17)}
        ground.update(blocks or {})
        super().__init__(blocks=ground, items=items)
        self.st.update(dimension="overworld", is_day=True, time_of_day=6100, is_sleeping=False)
        self.villagers = [] if entity is None else [{"id": 1, "name": entity, "pos": [2.5, 64, 0.5]}]
        self.offers = list(offers)
        self.local_window = local_window
        self.completed = False
        self.sleep_result = True
        self.interrupt_craft = False
        self.interrupt_walk = False
        self.occupied = set()
        self.confirm_sale = True
        self.viewed_merchants = []
        self.no_window_ids = set()
        self.price_after_craft = None

    def find_blocks(self, types=None, radius=16, limit=20, **kwargs):
        hits = [
            {"pos": pos, "name": name} for pos, name in self.blocks.items()
            if (not types or name in types) and dist(pos, self.st["pos"]) <= radius
        ]
        return {"blocks": sorted(hits, key=lambda entry: dist(entry["pos"], self.st["pos"]))[:limit]}

    def get_entities(self, radius=32, types=None):
        return {"entities": [deepcopy(ent) for ent in self.villagers
                             if (not types or ent["name"] in types) and dist(ent["pos"], self.st["pos"]) <= radius]}

    def get_block(self, pos):
        block = super().get_block(pos)
        if tuple(pos) in self.occupied:
            block["properties"] = {"occupied": "true"}
        return block

    def _take(self, item, count):
        if self.items.get(item, 0) < count:
            raise ApiError("missing_ingredients", item)
        self.items[item] -= count

    def craft(self, item, count=1, *, stop_on=None):
        self.calls.append(("craft", {"item": item, "count": count, "stop_on": stop_on}))
        if self.interrupt_craft:
            return {"interrupted_by": "hurt"}
        if item in ("bread", "paper") and not any(name == "crafting_table" and dist(pos, self.st["pos"]) < 4
                                                  for pos, name in self.blocks.items()):
            raise ApiError("need_crafting_table", item)
        material, cost, made = {"stick": ("oak_planks", 2, 4), "oak_planks": ("oak_log", 1, 4),
                                "wheat": ("hay_block", 1, 9), "bread": ("wheat", 3, 1),
                                "paper": ("sugar_cane", 3, 3),
                                "crafting_table": ("oak_planks", 4, 1)}[item]
        self._take(material, cost * count)
        self.items[item] = self.items.get(item, 0) + made * count
        return {"crafted": item, "gained": made * count}

    def _window(self):
        options = deepcopy(self.offers)
        if self.price_after_craft is not None and any(op == "craft" for op, _ in self.calls):
            options[0]["give"][0]["count"] = self.price_after_craft
        if self.local_window:
            return {"window": "villager", "trades": [
                {"index": opt["index"], "input1": opt["give"][0], "output": opt["get"],
                 "disabled": not opt["available"]} for opt in options
            ]}
        return {"window": "merchant", "options": options, "sections": {}}

    def window_view(self, target, *, stop_on=None):
        eid = target["entity_id"]
        self.viewed_merchants.append(eid)
        if eid in self.no_window_ids:
            raise ApiError("no_window", "villager did not open a GUI")
        return self._window()

    def window_act(self, target, ops, *, stop_on=None):
        self.calls.append(("window_act", {"ops": deepcopy(ops), "stop_on": stop_on}))
        opt = next(row for row in self.offers if row["index"] == ops[0]["option"])
        if self.confirm_sale:
            for payment in opt["give"]:
                self._take(payment["name"], payment["count"])
            reward = opt["get"]
            self.items[reward["name"]] = self.items.get(reward["name"], 0) + reward["count"]
        return {"done": [{"op": "select", "option": opt["index"]}], "window": self._window()}

    def move_to(self, *args, **kwargs):
        if self.interrupt_walk:
            self.calls.append(("move_to", kwargs))
            return {"interrupted_by": "hurt"}
        return super().move_to(*args, **kwargs)

    def advancements(self, **kwargs):
        return {"ready": True, "advancements": [
            {"id": "minecraft:adventure/sleep_in_bed", "status": "completed"}
        ] if self.completed else []}

    def interact(self, pos=None, entity_id=None, item=None, *, stop_on=None):
        self.calls.append(("interact", {"pos": tuple(pos), "stop_on": stop_on}))
        self.st["is_sleeping"] = self.sleep_result
        return {"slept": True}

    def night(self):
        self.st.update(is_day=False, time_of_day=14000, is_sleeping=False)

    def crafts(self):
        return [call["item"] for op, call in self.calls if op == "craft"]


class VillageTradeTests(unittest.TestCase):
    @patch("mcagent.skills.t2_workstations.time")
    def test_no_window_blocks_same_merchant_before_approach_until_expiry(self, clock):
        world = VillageWorld(items={"stick": 4}, offers=[offer(0, "stick", 4)])
        world.villagers[0]["pos"] = [6.5, 64, 0.5]
        world.no_window_ids.add(1)
        ex, state = world.session()
        clock.monotonic.return_value = 100

        with self.assertRaises(EnvBlocked) as caught:
            drive(TradeVillager(), ex, state)
        blocked = caught.exception
        self.assertEqual((blocked.missing_predicate, blocked.wake_on, blocked.retry_after_s),
                         ("tradable_villager", "cooldown", 45.0))
        self.assertEqual(ex.acts, ["move_to", "window/view"])

        # Back at the starting position: retrying the same entity would require another walk.
        world.st["pos"] = [0.5, 64, 0.5]
        state.set_status(world.status())
        ex.acts.clear()
        clock.monotonic.return_value = 219
        with self.assertRaises(EnvBlocked):
            drive(TradeVillager(), ex, state)
        self.assertEqual(ex.acts, [])
        self.assertEqual(world.viewed_merchants, [1])

        clock.monotonic.return_value = 220
        world.no_window_ids.clear()
        drive(TradeVillager(), ex, state)
        self.assertEqual(world.viewed_merchants, [1, 1])
        self.assertEqual(state.count("emerald"), 1)

    def test_no_window_falls_through_to_another_merchant(self):
        world = VillageWorld(items={"stick": 4}, offers=[offer(0, "stick", 4)])
        world.no_window_ids.add(1)
        world.villagers.append({"id": 2, "name": "villager", "pos": [3.5, 64, 0.5]})
        ex, state = world.session()

        records = drive(TradeVillager(), ex, state)

        self.assertEqual(world.viewed_merchants, [1, 2])
        self.assertEqual([r["entity_id"] for r in records if r["op"] == "trade_evidence"], [2])
        self.assertEqual(state.count("emerald"), 1)

    @patch("mcagent.skills.t2_workstations.time")
    def test_unaffordable_merchant_is_rechecked_after_45_seconds(self, clock):
        world = VillageWorld(items={"apple": 1}, offers=[offer(0, "apple", 2)])
        ex, state = world.session()
        clock.monotonic.return_value = 100
        with self.assertRaises(EnvBlocked):
            drive(TradeVillager(), ex, state)

        world.items["apple"] = 2
        clock.monotonic.return_value = 144
        with self.assertRaises(EnvBlocked):
            drive(TradeVillager(), ex, state)
        self.assertEqual(world.viewed_merchants, [1])

        clock.monotonic.return_value = 145
        drive(TradeVillager(), ex, state)
        self.assertEqual(world.viewed_merchants, [1, 1])
        self.assertEqual(state.count("emerald"), 1)

    def test_active_emerald_quote_gets_only_missing_sticks_before_sale(self):
        world = VillageWorld(items={"oak_log": 5, "stick": 28, "apple": 1}, local_window=True,
                             offers=[offer(0, "stick", 1, available=False), offer(1, "apple", 1, "bread"),
                                     offer(2, "stick", 32)])
        ex, state = world.session()
        trade = TradeVillager()
        drive(trade, ex, state)
        self.assertEqual(world.crafts(), ["oak_planks", "stick"])
        self.assertEqual((state.count("emerald"), state.count("stick"), state.count("oak_log")), (1, 0, 4))
        self.assertEqual(state.count("apple"), 1)
        self.assertEqual(trade.verify_done(state), "")
        self.assertEqual([call["ops"][0]["option"] for op, call in world.calls if op == "window_act"], [2])

    def test_paper_quote_harvests_cane_and_crafts_only_missing_paper(self):
        class CaneWorld(VillageWorld):
            drop = None

            def dig(self, pos, collect=True, **kwargs):
                if self.blocks.get(tuple(pos)) == "sugar_cane":
                    if collect:
                        raise AssertionError("gateway must not chase shore drops")
                    self.drop = {"id": 100, "name": "item", "item": "sugar_cane",
                                 "pos": [pos[0] + 0.5, pos[1], pos[2] + 0.5]}
                return super().dig(pos, collect=collect, **kwargs)

            def get_entities(self, radius=32, types=None):
                obs = super().get_entities(radius, types)
                if self.drop and (not types or "item" in types) and dist(self.drop["pos"], self.st["pos"]) <= radius:
                    obs["entities"].append(deepcopy(self.drop))
                return obs

            def move_to(self, *args, **kwargs):
                receipt = super().move_to(*args, **kwargs)
                if self.drop and dist(self.drop["pos"], self.st["pos"]) <= 0.5:
                    self.items["sugar_cane"] = self.items.get("sugar_cane", 0) + 1
                    self.drop = None
                return receipt

        cane = {(x, 64, 2) for x in (2, 3, 4)}
        water = {(x, 63, 3): "water" for x, _, _ in cane}
        world = CaneWorld(
            items={"paper": 18, "sugar_cane": 3}, offers=[offer(0, "paper", 24)],
            blocks={**dict.fromkeys(cane, "sugar_cane"), **water, (0, 64, -2): "crafting_table"},
        )
        ex, state = world.session()
        records = drive(TradeVillager(), ex, state)
        self.assertEqual([r["result"]["gave"] for r in records if r["op"] == "trade_evidence"], [{"paper": 24}])
        self.assertEqual({tuple(c["pos"]) for op, c in world.calls if op == "dig"}, cane)
        self.assertEqual(world.crafts(), ["paper", "paper"])
        self.assertEqual((state.count("emerald"), state.count("paper"), state.count("sugar_cane")), (1, 0, 0))

    def test_stocked_recipe_beats_smaller_quote_that_needs_forage(self):
        world = VillageWorld(
            items={"stick": 3, "wheat": 9, "hay_block": 2, "paper": 23},
            blocks={(0, 64, -2): "crafting_table", (2, 64, 2): "sugar_cane",
                    (3, 64, 2): "sugar_cane", (4, 64, 2): "sugar_cane"},
            offers=[offer(0, "stick", 4), offer(1, "paper", 24), offer(2, "wheat", 20)],
        )
        ex, state = world.session()
        records = drive(TradeVillager(), ex, state)
        self.assertEqual([r["result"]["gave"] for r in records if r["op"] == "trade_evidence"], [{"wheat": 20}])
        sale = next(i for i, (op, _) in enumerate(world.calls) if op == "window_act")
        self.assertEqual([c["item"] for op, c in world.calls[:sale] if op == "craft"], ["wheat", "wheat"])
        self.assertNotIn("dig", ex.acts)

    def test_prepared_offer_is_rechecked_and_unconfirmed_sale_fails(self):
        for price, confirm in ((8, True), (None, False)):
            with self.subTest(price=price, confirm=confirm):
                world = VillageWorld(items={"oak_planks": 2}, offers=[offer(0, "stick", 4)])
                world.price_after_craft, world.confirm_sale = price, confirm
                ex, state = world.session()
                trade = TradeVillager()
                with self.assertRaises(Replan):
                    drive(trade, ex, state)
                self.assertEqual("window/act" in ex.acts, not confirm)
                self.assertNotEqual(trade.verify_done(state), "")

    def test_failed_landmark_leg_cools_route_without_losing_failure_evidence(self):
        class BlockedRoute(VillageWorld):
            def move_to(self, *args, **kwargs):
                raise ApiError("path_not_found", "village approach blocked")

        world = BlockedRoute(entity=None)
        ex, state = world.session()
        memo = memo_for(state)
        anchor = (18, 64, 0)
        memo.record_landmark("village", anchor)
        with self.assertRaises(LandmarkRouteBlocked) as blocked:
            drive(TradeVillager().run(ex, state), ex)
        self.assertRegex(str(blocked.exception.__cause__), "village approach blocked")
        self.assertTrue(memo.is_blocked(anchor, category="landmark"))
        self.assertEqual(ex.acts, ["move_to"])

    def test_hay_payment_bounded_and_sale_precedes_bread(self):
        hay = {(x, 64, 3): "hay_block" for x in range(-4, 7)}
        world = VillageWorld(blocks={**hay, (0, 64, -2): "crafting_table"}, offers=[offer(0, "wheat", 45)])
        ex, state = world.session()
        drive(TradeVillager(), ex, state)
        digs = [tuple(call["pos"]) for op, call in world.calls if op == "dig"]
        self.assertEqual(len(digs), 6)  # five for sale, one for bread; never clear the hay pile
        self.assertTrue(set(digs) <= hay.keys())
        self.assertEqual(state.count("emerald"), 1)
        self.assertGreater(state.count("bread"), 0)
        bread = next(i for i, (op, call) in enumerate(world.calls) if op == "craft" and call["item"] == "bread")
        sale = next(i for i, (op, _) in enumerate(world.calls) if op == "window_act")
        self.assertLess(sale, bread)

    def test_no_workstation_never_blocks_sale_or_clears_hay_for_food(self):
        world = VillageWorld(items={"stick": 4}, blocks={(2, 64, 2): "hay_block"}, offers=[offer(0, "stick", 4)])
        ex, state = world.session()
        drive(TradeVillager(), ex, state)
        self.assertEqual(state.count("emerald"), 1)
        self.assertNotIn("dig", ex.acts)

    def test_no_active_sale_and_wandering_trader_do_not_prepare_sticks(self):
        for entity, active in (("villager", False), ("wandering_trader", True)):
            with self.subTest(entity=entity):
                world = VillageWorld(items={"oak_log": 5, "emerald": 1}, entity=entity,
                                     offers=[offer(0, "stick", 32, available=active), offer(1, "emerald", 1, "bread")])
                ex, state = world.session()
                drive(TradeVillager(), ex, state)
                self.assertEqual(state.count("bread"), 1)
                self.assertEqual(world.crafts(), [])

    def test_craft_or_bed_approach_interruption_never_falls_through_to_next_action(self):
        world = VillageWorld(items={"oak_planks": 2}, offers=[offer(0, "stick", 4)])
        world.villagers.append({"id": 2, "name": "villager", "pos": [3.5, 64, 0.5]})
        world.interrupt_craft = True
        ex, state = world.session()
        with self.assertRaises(Replan):
            drive(TradeVillager(), ex, state)
        self.assertEqual(ex.acts, ["window/view", "craft"])

        world = VillageWorld(blocks={(9, 64, 0): "red_bed", (10, 64, 0): "red_bed"},
                             items={"stick": 4}, offers=[offer(0, "stick", 4)])
        ex, state = world.session()
        drive(TradeVillager(), ex, state)
        world.night()
        world.interrupt_walk = True
        with self.assertRaises(Replan):
            drive(SleepInBed().run(ex, state), ex)
        self.assertNotIn("interact", ex.acts)

    def test_visit_records_safe_bed_without_changing_camp_then_sleeps_again(self):
        bed = {(9, 64, 0): "red_bed", (10, 64, 0): "red_bed"}
        world = VillageWorld(blocks={**bed, (0, 64, 3): "white_bed", (1, 64, 3): "white_bed"},
                             items={"stick": 4}, offers=[offer(0, "stick", 4)])
        world.occupied.update(((0, 64, 3), (1, 64, 3)))
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_camp((3, 64, -2), dimension="overworld", furnace=(4, 64, -2))
        camp_before = memo.get_camp()
        drive(TradeVillager(), ex, state)
        self.assertTrue(nearby_village_bed(state))
        self.assertEqual(memo.stations("bed"), [(9, 64, 0)])
        self.assertEqual(memo.get_camp(), camp_before)
        self.assertEqual(memo.query("station")[0].tag, "village_bed")
        planner = RulePlanner(ledger=(GOAL_MAP["sleep_in_bed"],), registry={"sleep_in_bed": SleepInBed})
        for completed in (False, True):
            world.completed = completed
            world.night()
            world.st["pos"] = [0.5, 64.0, 0.5]
            state.set_status(world.status())
            state.refresh_inventory(ex.client)  # Match the main loop's pre-dispatch refresh after interaction.
            if completed:
                planner.completed_advancements.add("minecraft:adventure/sleep_in_bed")
            skill = planner.choose(state).skill
            self.assertIsInstance(skill, SleepInBed)
            self.assertIs(skill.args["repeat"], completed)
            steps = drive(skill, ex, state)
            self.assertLess([step["op"] for step in steps].index("move_to"),
                            [step["op"] for step in steps].index("interact"))
            self.assertTrue(world.st["is_sleeping"])
        self.assertNotIn("dig", ex.acts)
        self.assertEqual(memo.get_camp(), camp_before)
        world.st.update(pos=[30.5, 64, 0.5], is_sleeping=False)
        state.set_status(world.status())
        self.assertFalse(nearby_village_bed(state))
        self.assertIsNone(planner.choose(state).skill)
        world.st.update(pos=[9.5, 64, 0.5], dimension="the_nether")
        state.set_status(world.status())
        self.assertFalse(nearby_village_bed(state))

    def test_landmark_only_requires_fresh_village_evidence_and_old_advancement_is_not_sleep(self):
        bed = {(4, 64, 0): "red_bed", (5, 64, 0): "red_bed"}
        world = VillageWorld(blocks=bed, entity=None)
        ex, state = world.session()
        memo_for(state).record_landmark("village", (2, 64, 2))
        self.assertEqual(TradeVillager.blocked(state), "")
        with self.assertRaises(EnvBlocked):
            drive(TradeVillager().run(ex, state), ex)
        self.assertFalse(nearby_village_bed(state))
        world.blocks[(2, 64, 2)] = "bell"
        with self.assertRaises(EnvBlocked):
            drive(TradeVillager().run(ex, state), ex)
        self.assertTrue(nearby_village_bed(state))
        world.night()
        world.completed = True
        world.sleep_result = False  # ACK without the new sleeping state or event.
        with self.assertRaises(Replan):
            drive(SleepInBed().run(ex, state), ex)
        self.assertIn("interact", ex.acts)
        self.assertNotIn("dig", ex.acts)
