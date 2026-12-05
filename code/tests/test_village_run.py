"""Known-village dispatch, observed trade, supplies and daytime respawn binding."""
from copy import deepcopy
from math import ceil
from time import monotonic, time
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop import CampaignPlanner
from mcagent.loop.goals import (
    GOAL_MAP, eval_item_expr, goal_opportunity_available, is_goal_achieved, rank_actionable_goals,
)
from mcagent.loop.policy import RulePlanner
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.t2_workstations import BrewPotion, TradeVillager
from mcagent.skills.testing import drive
from mcagent.skills.village_run import VillageRun, village_run_anchor
from mcagent.skills.world_memo import memo_for
from test_village_trade import VillageWorld, offer


VILLAGE = (145, 64, 0)
FOOT, HEAD = (147, 64, -2), (148, 64, -2)
CAMP_CHEST, CAMP_HALF, LOOT_CHEST = (145, 64, 2), (146, 64, 2), (149, 64, 1)
BREWING_STAND = (149, 64, -3)


class ChecklistWorld(VillageWorld):
    def __init__(self):
        terrain = {(x, 63, z): "stone" for x in range(199) for z in range(-6, 7)}
        terrain.update({VILLAGE: "bell", (147, 64, 2): "lectern", FOOT: "red_bed", HEAD: "red_bed",
                        CAMP_CHEST: "chest", CAMP_HALF: "chest", LOOT_CHEST: "chest", BREWING_STAND: "brewing_stand"})
        terrain.update({(x, 64, 3): "hay_block" for x in range(140, 149)})
        terrain.update({(x, 63, 0): "dirt_path" for x in range(149, 162)})
        super().__init__(items={"coal": 20, "emerald": 2, "potion": 1}, blocks=terrain,
                         offers=[offer(0, "emerald", 1, "bread"), offer(1, "coal", 15)])
        self.villagers[0]["pos"] = [164.5, 64, 0.5]
        self.chests = {CAMP_CHEST: {"obsidian": 32}, CAMP_HALF: {"obsidian": 32},
                       LOOT_CHEST: {"bread": 2, "obsidian": 4}}
        self.fail_chest = False
        self.capacity = None
        self.held = None

    def inventory(self):
        inventory = super().inventory()
        if self.capacity is not None:
            inventory["empty_slots"] = self.capacity - sum(ceil(n / 64) for n in self.items.values())
        inventory["held"] = self.held
        return inventory

    def drop(self, item, count, *, stop_on=None):
        self.calls.append(("drop", {"item": item, "count": count}))
        self._take(item, count)
        return {"dropped": count}

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        if self.blocks.get(tuple(pos)) != "bookshelf":
            return super().dig(pos, collect, tool=tool, stop_on=stop_on)
        self.invalidate_block_cache(pos)
        self.calls.append(("dig", {"pos": list(pos)}))
        del self.blocks[tuple(pos)]
        silk = bool(self.held and self.held.get("enchantments"))
        loot = {"bookshelf": 1} if silk or tool != "hand" else {"book": 3}
        if collect:
            for item, count in loot.items():
                self.items[item] = self.items.get(item, 0) + count
        return {"dug": "bookshelf", "gained": loot if collect else {}}

    def get_block(self, pos):
        block = super().get_block(pos)
        cell = tuple(pos)
        if cell in (HEAD, FOOT):
            block["properties"] = {"part": "head" if cell == HEAD else "foot", "facing": "east"}
        return block

    def get_entities(self, radius=32, types=None):
        # The observed snapshot doesn't expose the villager until the bot scouts the east path.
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
        return self._chest_window(pos)

    def _chest_window(self, pos):
        return {"window": "generic_9x3", "sections": {"container": [
            {"name": item, "count": count} for item, count in self.chests[pos].items()
        ]}}

    def window_act(self, target, ops, *, stop_on=None):
        if "entity_id" in target:
            return super().window_act(target, ops, stop_on=stop_on)
        pos = tuple(target["pos"])
        chest = self.chests[pos]
        self.calls.append(("chest_take", {"pos": pos, "ops": deepcopy(ops)}))
        done = []
        for op in ops:
            assert op["op"] == "take" and op["from"] == "container"
            item, count = op["item"], op["count"]
            assert count <= chest.get(item, 0), "take must use the current chest counts"
            in_bag = self.items.get(item, 0)
            slots = self.inventory().get("empty_slots")
            take = count if slots is None else min(count, (-in_bag % 64) + slots * 64)
            if not take:
                raise ApiError("inventory_full", "no room", {"done": done, "window": self._chest_window(pos)})
            self.items[item] = in_bag + take
            if chest[item] == take:
                del chest[item]
            else:
                chest[item] -= take
            done.append({"op": "take", "from": "container", "took": {item: take}, "inventory_full": take < count})
        return {"done": done, "window": self._chest_window(pos)}

    def interact(self, pos=None, entity_id=None, item=None, *, stop_on=None):
        self.calls.append(("interact", {"pos": tuple(pos)}))
        if self.st["is_day"]:
            return {"slept": False, "interacted": True, "daytime": True}
        self.st["is_sleeping"] = True
        return {"slept": True}

    def start(self):
        ex, state = self.session()
        memo = memo_for(state)
        memo.record_landmark("village", VILLAGE)
        memo.set_camp((145, 64, 4), chest=CAMP_CHEST)
        return ex, state, memo


class RelayWorld(ChecklistWorld):
    chest = (193, 64, 0)
    hay = (194, 64, 2)
    bell = (195, 64, 1)

    def __init__(self):
        super().__init__()
        self.st["pos"] = [145.5, 64, 0.5]
        self.blocks.pop(VILLAGE)
        self.blocks.pop(LOOT_CHEST)
        for x in range(140, 149):
            self.blocks.pop((x, 64, 3))
        self.blocks.update({self.chest: "chest", self.hay: "hay_block", self.bell: "bell"})
        self.chests[self.chest] = self.chests.pop(LOOT_CHEST)

    def start_checklist(self, *, witnessed=True):
        ex, state, memo = self.start()
        run = VillageRun(ex, state, tuple(self.st["pos"]))
        run.witnessed = witnessed
        return ex, state, memo, run


class VillageRunTests(unittest.TestCase):
    def test_wide_scan_trades_then_loots_arrival_village(self):
        world = ChecklistWorld()
        world.st["pos"] = [35.5, 64, 0.5]
        world.villagers[0]["pos"] = [92.5, 64, 0.5]
        chest = (91, 64, 2)
        world.blocks[chest] = "chest"
        world.chests[chest] = {"emerald": 2, "iron_pickaxe": 1, "wooden_pickaxe": 1}
        ex, state = world.session()
        memo_for(state).record_landmark("village", (40, 64, 0))

        trade = TradeVillager()
        with patch.object(ChecklistWorld, "get_entities", VillageWorld.get_entities):
            drive(trade, ex, state)

        self.assertEqual(trade.verify_done(state), "")
        self.assertEqual((state.count("emerald"), state.count("iron_pickaxe")), (5, 1))
        self.assertEqual(world.chests[chest], {"wooden_pickaxe": 1})

    def test_full_bag_reopens_chest_and_takes_only_remaining_obsidian(self):
        for initial in (0, 63):
            with self.subTest(initial=initial):
                world = ChecklistWorld()
                world.st["pos"] = [150.5, 64, 0.5]
                world.items = {"poppy": 1, "diamond": 64}
                if initial:
                    world.items["obsidian"] = initial
                world.capacity = len(world.items)
                world.chests[LOOT_CHEST] = {"obsidian": 4}
                ex, state, _ = world.start()
                run = VillageRun(ex, state, VILLAGE)
                run.witnessed = True

                drive(run.finish_checklist(), ex)

                self.assertEqual(state.count("obsidian"), initial + 4)
                self.assertEqual(state.count("diamond"), 64)
                self.assertEqual(world.chests[LOOT_CHEST], {})
                chest_actions = [op for op, _ in world.calls if op.startswith("chest_") or op == "drop"]
                self.assertEqual(chest_actions, ["chest_view", "chest_take", "drop", "chest_view", "chest_take"])

    def test_chest_with_no_path_tries_another_stand_or_moves_on(self):
        for all_stands_blocked in (False, True):
            with self.subTest(all_stands_blocked=all_stands_blocked):
                world = ChecklistWorld()
                world.st["pos"] = [86.5, 64, 0.5]
                world.items.clear()
                first, second = (92, 64, 0), (78, 64, 0)
                world.blocks.update({first: "chest", second: "chest"})
                world.chests.update({first: {"obsidian": 2}, second: {"emerald": 1}})
                ex, state = world.session()
                run = VillageRun(ex, state, (86.5, 64, 0.5))
                run.witnessed = True
                move, refused = world.move_to, []

                def move_with_blocked_stands(*args, **kwargs):
                    x = kwargs["pos"][0]
                    if x > 90 and (all_stands_blocked or not refused):
                        refused.append(tuple(kwargs["pos"]))
                        raise ApiError("path_not_found", "blocked chest stand")
                    return move(*args, **kwargs)

                with patch.object(world, "move_to", move_with_blocked_stands):
                    drive(run.finish_checklist(), ex)

                self.assertEqual(state.count("obsidian"), 0 if all_stands_blocked else 2)
                self.assertEqual(state.count("emerald"), 1)
                if all_stands_blocked:
                    self.assertGreater(len(set(refused)), 1)

    def test_library_harvest_picks_up_books_but_does_not_use_silk_touch(self):
        for initial, silk, expected in ((0, False, 3), (0, True, 0), (4, False, 4)):
            with self.subTest(initial=initial, silk=silk):
                world = ChecklistWorld()
                shelf = (151, 64, 2)
                world.blocks[shelf] = "bookshelf"
                world.items["book"] = initial
                if silk:
                    world.held = {"name": "iron_pickaxe", "enchantments": [{"name": "silk_touch", "level": 1}]}
                ex, state, _ = world.start()

                drive(TradeVillager(), ex, state)

                self.assertEqual(state.count("book"), expected)
                self.assertEqual(world.get_block(shelf)["name"], "air" if expected == 3 else "bookshelf")

    def test_wheat_quote_uses_near_hay_then_walks_out_to_finish_and_returns_to_merchant(self):
        for far_x, known_village in ((22, True), (29, False)):
            with self.subTest(distance=far_x, known_village=known_village):
                near = (3, 64, 3)
                far = {(far_x, 64, z) for z in (0, 2)}
                ground = {(x, 63, z): "stone" for x in range(17, far_x + 3) for z in range(-2, 5)}
                world = VillageWorld(
                    blocks={**ground, **dict.fromkeys({near, *far}, "hay_block")},
                    offers=[offer(0, "wheat", 20)],
                )
                ex, state = world.session()
                if known_village:
                    memo_for(state).record_landmark("village", (2, 64, 0))
                records = drive(TradeVillager(), ex, state)
                self.assertEqual([r["result"]["gave"] for r in records if r["op"] == "trade_evidence"], [{"wheat": 20}])
                digs = [tuple(c["pos"]) for op, c in world.calls if op == "dig"]
                self.assertEqual(digs[0], near)
                self.assertEqual(set(digs[1:]), far)
                self.assertEqual((state.count("emerald"), state.count("wheat")), (1, 7))
                self.assertLess(abs(world.st["pos"][0] - world.villagers[0]["pos"][0]), 3.5)

    def test_checklist_relays_from_camp_chests_to_memo_chest_48_blocks_away(self):
        world = RelayWorld()
        ex, state, memo, run = world.start_checklist()
        memo.record_station("chest", CAMP_CHEST)
        memo.record_station("chest", world.chest)
        drive(run.finish_checklist(), ex)

        self.assertEqual([c["pos"] for op, c in world.calls if op == "chest_view"], [world.chest])
        self.assertEqual([tuple(c["pos"]) for op, c in world.calls if op == "dig"], [world.hay])
        self.assertEqual((state.count("obsidian"), state.count("hay_block")), (4, 1))
        self.assertNotIn("place", ex.acts)

    def test_missing_hay_uses_static_landmark_not_nearer_entity_pin(self):
        world = RelayWorld()
        world.blocks[LOOT_CHEST] = "chest"
        world.chests[LOOT_CHEST] = {"bread": 1}
        ex, state, memo, run = world.start_checklist()
        memo.record_landmark("village", (168, 64, 0))
        memo.record_landmark("village", world.hay, meta={"block": "hay_block"})
        drive(run.finish_checklist(), ex)

        self.assertEqual([c["pos"] for op, c in world.calls if op == "chest_view"], [LOOT_CHEST, world.chest])
        self.assertEqual((state.count("bread"), state.count("obsidian"), state.count("hay_block")), (3, 4, 1))

    def test_unwitnessed_visit_uses_bell_pin_but_requires_live_village_evidence(self):
        for live in (True, False):
            with self.subTest(live=live):
                world = RelayWorld()
                world.blocks.pop(world.hay)
                if not live:
                    world.blocks.pop(world.bell)
                ex, state, memo, run = world.start_checklist(witnessed=False)
                memo.record_landmark("village", world.bell, meta={"block": "bell"})
                drive(run.finish_checklist(), ex)

                self.assertIn("move_to", ex.acts)
                self.assertEqual(state.count("obsidian"), 4 if live else 0)

    def test_camp_and_out_of_range_pins_do_not_start_relay(self):
        world = RelayWorld()
        ex, state, memo, run = world.start_checklist()
        distant_camp_chest = (192, 64, -2)
        memo.set_camp((192, 64, -4), chest=distant_camp_chest)
        memo.set_respawn_bed((4, 64, 0), (3, 64, 0), "white_bed")
        world.blocks.pop(CAMP_CHEST)
        world.blocks.pop(CAMP_HALF)
        memo.record_station("chest", distant_camp_chest)
        memo.record_landmark("village", (210, 64, 0), meta={"block": "lectern"})
        drive(run.finish_checklist(), ex)
        self.assertEqual(ex.acts, [])

    def test_relay_shares_deadline_with_rescan(self):
        world = RelayWorld()
        ex, state, memo, run = world.start_checklist()
        memo.record_station("chest", world.chest)
        memo.set_respawn_bed((4, 64, 0), (3, 64, 0), "white_bed")
        clock = monotonic()
        move = world.move_to

        def slow_hop(*args, **kwargs):
            nonlocal clock
            result = move(*args, **kwargs)
            if world.st["pos"][0] > 181:
                clock += 61
            return result

        world.move_to = slow_hop
        with patch("mcagent.skills.village_supplies.monotonic", side_effect=lambda: clock):
            drive(run.finish_checklist(), ex)
        self.assertGreater(world.st["pos"][0], 181)
        self.assertEqual(set(ex.acts), {"move_to"})
        self.assertEqual((state.count("obsidian"), state.count("hay_block")), (0, 0))

    def test_relay_stops_at_first_hop_when_daylight_ends(self):
        world = RelayWorld()
        ex, state, memo, run = world.start_checklist()
        memo.record_station("chest", world.chest)
        move = world.move_to

        def night_after_hop(*args, **kwargs):
            receipt = move(*args, **kwargs)
            world.night()
            return receipt

        world.move_to = night_after_hop
        with self.assertRaises(Replan):
            drive(run.finish_checklist(), ex)
        self.assertEqual(ex.acts, ["move_to"])
        self.assertEqual((state.count("obsidian"), state.count("hay_block")), (0, 0))

    def test_visit_trades_existing_stock_loots_noncamp_chest_and_binds_day_bed(self):
        world = ChecklistWorld()
        world.st["health"] = 14
        ex, state, memo = world.start()
        spec = GOAL_MAP["trade"]
        steps = rank_actionable_goals(state, (spec,))
        self.assertEqual([step.step_goal.id for step in steps], ["trade"])
        planner = RulePlanner(ledger=(spec,), target_goal="trade", recon_interval_s=0)
        trade, why = planner.expand_objective_skill(state)
        self.assertIsInstance(trade, TradeVillager, why)
        with patch("mcagent.skills.t2_workstations.card_hit") as hits:
            drive(trade, ex, state)
        self.assertNotIn("C-1184", [hit.args[0] for hit in hits.call_args_list])
        self.assertEqual(trade.verify_done(state), "")
        self.assertEqual((state.count("coal"), state.count("emerald"), state.count("obsidian")), (5, 3, 4))
        self.assertEqual([c["ops"][0]["option"] for op, c in world.calls if op == "window_act"], [1])
        self.assertEqual([c["pos"] for op, c in world.calls if op == "chest_view"], [LOOT_CHEST])
        self.assertEqual([[op["item"] for op in c["ops"]] for act, c in world.calls if act == "chest_take"],
                         [["obsidian", "bread"]])
        self.assertIn(state.count("hay_block"), range(1, 7))
        self.assertEqual(len([c for op, c in world.calls if op == "interact"]), 1)
        self.assertEqual((memo.get_respawn_bed()["pos"], memo.get_respawn_bed()["foot"]), (HEAD, FOOT))
        self.assertIn(FOOT, memo.stations("bed"))
        self.assertTrue(is_goal_achieved(GOAL_MAP["form_obsidian"], state, set()))
        self.assertFalse(is_goal_achieved(GOAL_MAP["sleep_in_bed"], state, set()))
        self.assertFalse(state.st["is_sleeping"])
        self.assertEqual(state.count("potion"), 1)

    def test_visit_follows_distant_paths_and_trades_after_rescanning(self):
        for nearest_blocked in (False, True):
            with self.subTest(nearest_blocked=nearest_blocked):
                terrain = {(x, 63, z): "stone" for x in range(17, 33) for z in (-1, 0, 1)}
                terrain.update({(21, 63, 0): "dirt_path", (26, 63, 0): "dirt_path"})
                world = VillageWorld(items={"coal": 15}, blocks=terrain, offers=[offer(0, "coal", 15)])
                world.villagers[0]["pos"] = [28.5, 64, 0.5]
                scan, move = world.get_entities, world.move_to
                attempts = []

                def scan_after_approach(radius=32, types=None):
                    if world.st["pos"][0] < 20:
                        return {"entities": []}
                    return scan(radius, types)

                def move_past_obstruction(*args, **kwargs):
                    x = kwargs["pos"][0]
                    attempts.append(x)
                    if nearest_blocked and x < 23:
                        raise ApiError("path_not_found", "near path has no route")
                    return move(*args, **kwargs)

                ex, state = world.session()
                memo_for(state).record_landmark("village", (0, 64, 0))
                trade = TradeVillager()
                with (
                    patch.object(world, "get_entities", scan_after_approach),
                    patch.object(world, "move_to", move_past_obstruction),
                ):
                    drive(trade, ex, state)

                self.assertIn(int(attempts[0]), range(20, 23), attempts)
                if nearest_blocked:
                    self.assertIn(int(attempts[1]), range(25, 28), attempts)
                self.assertEqual(trade.verify_done(state), "")
                self.assertEqual((state.count("coal"), state.count("emerald")), (0, 1))

    def test_moving_villager_is_chased_four_times_then_try_the_other_side_of_village(self):
        # C-1567：村民挪开后逐次重读位置，最多追 4 次；仍然追不到才换村里的另一个村民。
        for departures, trader, landings_expected in (
            (1, 1, 2), (2, 1, 3), (5, 2, None),
        ):
            with self.subTest(departures=departures):
                world = VillageWorld(
                    items={"stick": 4}, offers=[offer(0, "stick", 4)],
                    blocks={(x, 63, z): "stone" for x in range(-36, 24) for z in range(-2, 3)},
                )
                first = world.villagers[0]
                first["pos"] = [-19.5, 64, 0.5]  # 20 blocks from the initial scan.
                world.villagers.append({"id": 2, "name": "villager", "pos": [20.5, 64, 0.5]})
                move = world.move_to
                landings = []

                def walk(*args, **kwargs):
                    receipt = move(*args, **kwargs)
                    x = world.st["pos"][0]
                    landings.append(x)
                    if len(landings) <= departures:
                        first["pos"] = [x - 4.4, 64, 0.5]
                    return receipt

                world.move_to = walk
                ex, state = world.session()
                memo_for(state).record_landmark("village", (0, 64, 0))

                records = drive(TradeVillager(), ex, state)

                self.assertEqual(landings[:2], [-18.5, -21.5])
                if landings_expected is not None:
                    self.assertEqual(len(landings), landings_expected)
                    self.assertEqual(landings[landings_expected - 1], -18.5 - 3 * (landings_expected - 1))
                else:
                    # 4 次追近仍追不到：换村里另一侧的第二位村民。
                    self.assertEqual(landings[:5], [-18.5, -21.5, -24.5, -27.5, -30.5])
                    self.assertGreater(landings[-1], 0)
                self.assertEqual(world.viewed_merchants, [trader])
                self.assertEqual([r["entity_id"] for r in records if r["op"] == "trade_evidence"], [trader])
                self.assertEqual(state.count("emerald"), 1)

    def test_chest_miss_keeps_hay_and_never_clicks_over_existing_respawn_bed(self):
        world = ChecklistWorld()
        world.fail_chest = True
        ex, state, memo = world.start()
        memo.set_respawn_bed((4, 64, 0), (3, 64, 0), "white_bed")
        old = memo.get_respawn_bed()
        drive(TradeVillager(), ex, state)
        self.assertEqual(memo.get_respawn_bed(), old)
        self.assertNotIn("interact", ex.acts)
        self.assertIn(FOOT, memo.stations("bed"))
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

    def test_phase_expiry_does_not_swallow_a_chest_interruption(self):
        world = ChecklistWorld()
        ex, state, memo = world.start()
        clock = 100
        view = world.window_view

        def interrupted_chest(target, **kwargs):
            nonlocal clock
            if "pos" in target:
                clock += 61
                return {"interrupted_by": "hurt"}
            return view(target, **kwargs)

        world.window_view = interrupted_chest
        with patch("mcagent.skills.village_supplies.monotonic", side_effect=lambda: clock):
            with self.assertRaises(Replan):
                drive(TradeVillager(), ex, state)
        self.assertEqual(state.count("hay_block"), 0)
        self.assertIsNone(memo.get_respawn_bed())

    def test_dusk_still_registers_the_bed_without_clicking_it(self):
        world = ChecklistWorld()
        world.st.update(time_of_day=12400)
        ex, state, memo = world.start()
        drive(TradeVillager(), ex, state)
        self.assertIn(FOOT, memo.stations("bed"))
        self.assertIsNone(memo.get_respawn_bed())
        self.assertNotIn("interact", ex.acts)

    def test_merchant_miss_does_not_discard_supplies(self):
        world = ChecklistWorld()
        world.villagers.clear()
        ex, state, _ = world.start()
        with self.assertRaises(EnvBlocked):
            drive(TradeVillager(), ex, state)
        self.assertEqual(state.count("obsidian"), 4)
        self.assertGreater(state.count("hay_block"), 0)

    def test_daytime_departure_at_eleven_hp_uses_village_landmark_route(self):
        world = ChecklistWorld()
        world.st["health"] = 11
        ex, state, _ = world.start()
        self.assertTrue(goal_opportunity_available(GOAL_MAP["trade"], state))
        self.assertEqual(TradeVillager.blocked(state), "")
        trade = TradeVillager()

        with patch("mcagent.skills.t2_workstations.card_hit") as hits:
            records = drive(trade.run(ex, state), ex)

        self.assertEqual((records[0]["op"], records[0]["landmark"]), ("move_to", "village"))
        village_legs = [step for step in records if step and step.get("landmark") == "village"]
        self.assertGreater(len(village_legs), 1)
        self.assertEqual(trade.verify_done(state), "")
        self.assertEqual([hit.args[0] for hit in hits.call_args_list].count("C-1184"), 1)

    def test_focused_trade_waits_at_predawn_then_trades_at_remembered_village(self):
        world = ChecklistWorld()
        world.st.update(is_day=False, time_of_day=23618, health=16)
        ex, state, _ = world.start()
        planner = CampaignPlanner(ledger=(GOAL_MAP["trade"],), target_goal="trade", strategy="rule")

        self.assertFalse(planner.rules.targets_exhausted(state))
        waiting = planner.select(state, [])
        self.assertFalse(waiting.stop_episode)
        self.assertIsNone(waiting.skill)
        self.assertEqual(waiting.idle_wake_on, "day")

        world.st.update(is_day=True, time_of_day=0)
        state.set_status(world.status())
        trade = planner.select(state, []).skill
        self.assertIsInstance(trade, TradeVillager)
        records = drive(trade, ex, state)
        self.assertEqual(records[0]["landmark"], "village")
        self.assertEqual(state.count("emerald"), 3)
        self.assertEqual(trade.verify_done(state), "")

    def test_trade_ignores_closer_zombie_villager_landmark(self):
        world = ChecklistWorld()
        ex, state, memo = world.start()
        memo.record_landmark("zombie_villager", (39, 64, 0),
                             meta={"entity": "zombie_villager", "entity_seen_at": time()})

        trade = TradeVillager()
        records = drive(trade, ex, state)

        self.assertEqual(records[0]["landmark"], "village")
        self.assertEqual(trade.verify_done(state), "")
        self.assertEqual(state.count("emerald"), 3)

    def test_zombie_villager_pin_alone_is_a_search_miss_not_a_travel_target(self):
        world = VillageWorld(items={"coal": 20}, entity=None)
        ex, state = world.session()
        memo_for(state).record_landmark("zombie_villager", (12, 64, 0),
                                        meta={"entity": "zombie_villager", "entity_seen_at": time()})

        with self.assertRaises(EnvBlocked) as caught:
            drive(TradeVillager(), ex, state)

        self.assertEqual(caught.exception.missing_predicate, "villager")
        self.assertEqual(ex.acts, [])

    def test_low_health_and_unsafe_eleven_hp_do_not_depart(self):
        for reason, fields in (
            ("health floor", {"health": 10}),
            ("night", {"is_day": False, "time_of_day": 14000}),
            ("hostile", {"nearest_hostile": {"name": "zombie", "dist": 7}}),
            ("wet", {"in_water": True}),
            ("recent hurt", {}),
            ("Safety intent", {}),
        ):
            with self.subTest(reason=reason):
                world = ChecklistWorld()
                world.st.update({"health": 11, **fields})
                ex, state, _ = world.start()
                if reason == "recent hurt":
                    state.last_hurt_at = monotonic()
                    state.last_hurt_info = {"source": "fall"}
                if reason == "Safety intent":
                    state.set_safety_intent({"kind": "flee"})
                self.assertTrue(TradeVillager.blocked(state))
                self.assertFalse(goal_opportunity_available(GOAL_MAP["trade"], state))
                with self.assertRaises(Replan if reason == "Safety intent" else EnvBlocked) as caught:
                    drive(TradeVillager().run(ex, state), ex)
                if reason == "Safety intent":
                    self.assertNotIsInstance(caught.exception, EnvBlocked)
                else:
                    self.assertEqual(caught.exception.wake_on, "day" if reason == "night" else "cooldown")
                self.assertEqual(ex.acts, [])

    def test_cached_village_beyond_short_run_stays_a_trade_destination(self):
        world = ChecklistWorld()
        world.st["pos"] = [-16.5, 64, 0.5]
        _, state, _ = world.start()
        # 161m is outside the direct trade-run radius but inside the directed trip.
        self.assertIsNone(village_run_anchor(state, state.st))
        self.assertTrue(goal_opportunity_available(GOAL_MAP["trade"], state))
        self.assertTrue(eval_item_expr(state, "@trade_village_nearby")[0])

    def test_far_remembered_village_241m_walks_out_and_trades(self):
        world = VillageWorld(items={"coal": 20}, offers=[offer(0, "coal", 15)])
        for x in range(-16, 241):
            for z in range(-16, 17):
                world.blocks[(x, 63, z)] = "stone"
        world.blocks[(240, 64, 0)] = "bell"
        world.st["pos"] = [0.5, 64, 0.5]
        world.villagers[0]["pos"] = [236.5, 64, 0.5]
        ex, state = world.session()
        memo_for(state).record_landmark("village", (240, 64, 0), meta={"block": "bell"})

        trade = TradeVillager()
        drive(trade, ex, state)

        self.assertEqual(trade.verify_done(state), "")
        self.assertEqual(state.count("emerald"), 1)

    def test_daylight_loss_during_outbound_route_stops_before_second_leg(self):
        world = ChecklistWorld()
        move = world.move_to

        def after_dusk(*args, **kwargs):
            receipt = move(*args, **kwargs)
            world.night()
            return receipt

        world.move_to = after_dusk
        ex, state, _ = world.start()
        with self.assertRaises(EnvBlocked) as caught:
            drive(TradeVillager(), ex, state)
        self.assertEqual(caught.exception.wake_on, "day")
        self.assertEqual(ex.acts, ["move_to"])

    def test_village_brewing_stand_with_water_bottle_is_not_a_brewing_route(self):
        world = ChecklistWorld()
        world.items = {"potion": 1}
        ex, state, memo = world.start()
        memo.record_station("brewing_stand", BREWING_STAND)
        spec = GOAL_MAP["brew_potion"]
        self.assertIn("obtain_blaze_rod", spec.prereq_goals)
        self.assertIn("nether_fortress", spec.requires_landmarks)
        skill = BrewPotion(**spec.args_dict)
        self.assertFalse(skill.can_start(state))
        with self.assertRaises(Replan):
            drive(skill.run(ex, state), ex)
        self.assertEqual(ex.acts, [])
