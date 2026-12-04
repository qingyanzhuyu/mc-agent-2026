"""Scripted API receipts exercise decisions, not server combat or jump physics."""
import math
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.goals import GoalSpec
from mcagent.loop.policy import CampaignPlanner
from mcagent.runtime import Replan
from mcagent.skills.sightline import block_center
from mcagent.skills.structure_loot import LootStructure, _available_site
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for


class LootScene(GridWorld):
    def __init__(self, items=None):
        super().__init__(items=items)
        self.st.update(dimension="overworld", is_day=True)
        self.chests, self.chest_types = {}, {}
        self.open_failures, self.unknown = set(), set()
        self.golem = None
        self.hostiles, self.drops = [], []
        self.held = None
        self.fault = None
        self.fail_move_at = math.inf
        self.hits = 0
        self.blocked_stances = set()
        self.slot_limit = None

    def payloads(self, action):
        return [row for op, row in self.calls if op == action]

    def status(self, timeout=10):
        st = super().status(timeout)
        if st.get("jumping"):
            st["pos"][1] += 1.1  # Script the observed safe placement window.
            st["on_ground"] = False
        elif self.fault == "no_landing" and st["pos"][1] == 67:
            st["on_ground"] = False
        return st

    def get_block(self, pos):
        cell = tuple(pos)
        if cell in self.unknown:
            return {}
        return {"name": self.blocks.get(cell, "grass_block" if cell[1] == 63 else "air"),
                "properties": {"type": self.chest_types[cell]} if cell in self.chest_types else {}}

    def find_blocks(self, types, radius, limit, **kwargs):
        rows = sorted((math.dist(self.st["pos"], block_center(pos)), pos, name)
                      for pos, name in self.blocks.items() if name in types)
        return {"blocks": [{"name": name, "pos": list(pos)} for d, pos, name in rows[:limit] if d <= radius]}

    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        if self.slot_limit is not None:
            inv["items"] = [
                {"name": name, "count": min(64, count - offset), "slot": i}
                for i, (name, count, offset) in enumerate(
                    (name, count, offset) for name, count in self.items.items() for offset in range(0, count, 64)
                )
            ]
            inv["empty_slots"] = self.slot_limit - len(inv["items"])
        inv["held"] = next((row for row in inv["items"] if row["name"] == self.held), None)
        return inv

    def drop(self, item, count, *, stop_on=None):
        self.calls.append(("drop", (item, count)))
        assert 0 < count <= self.items[item]
        self.items[item] -= count
        return {"dropped": item, "count": count}

    def room_for(self, item):
        inv = self.inventory()
        return inv["empty_slots"] * 64 + sum(
            64 - row["count"] for row in inv["items"] if row["name"] == item
        )

    def equip(self, item, slot="hand", *, stop_on=None):
        receipt = super().equip(item, slot, stop_on=stop_on)
        if slot == "hand":
            self.held = item
        return receipt

    def chest(self, pos, *, chest_type="single", **items):
        self.blocks[pos], self.chests[pos], self.chest_types[pos] = "chest", items, chest_type

    def window_view(self, target, *, stop_on=None):
        pos = tuple(target["pos"])
        self.calls.append(("window_view", pos))
        if pos in self.open_failures:
            raise ApiError("cannot_interact")
        return {"window": "generic_9x3", "target": "chest", "sections": {"container": [
            {"name": name, "count": n} for name, n in self.chests[pos].items() if n
        ]}}

    def window_act(self, target, ops, *, stop_on=None):
        pos = tuple(target["pos"])
        self.calls.append(("window_act", (pos, ops)))
        done = []
        for op in ops:
            if self.fault == "full" and done:
                raise ApiError("inventory_full", extra={"done": done, "failed_op": len(done)})
            assert (op["op"], op["from"]) == ("take", "container")
            item, n = op["item"], op["count"]
            assert 0 < n <= self.chests[pos][item]
            requested = n
            if self.slot_limit is not None:
                n = min(n, self.room_for(item))
                if n == 0:
                    raise ApiError("inventory_full", extra={"done": done, "failed_op": len(done)})
            self.chests[pos][item] -= n
            self.items[item] = self.items.get(item, 0) + n
            done.append({"op": "take", "from": "container", "took": {item: n}})
            if n < requested:
                done[-1]["inventory_full"] = True
        return {"done": done}

    def dig(self, pos, collect=True, *, stop_on=None):
        cell = tuple(pos)
        name = self.blocks.pop(cell)
        item, count = ("book", 3) if name == "bookshelf" else (name, 1)
        self.invalidate_block_cache(pos)
        self.calls.append(("dig", (cell, self.held, collect)))
        self.add_drop(item, count, [cell[0] + 0.5, cell[1], cell[2] + 0.5])
        return {"dug": name}

    def add_drop(self, item, count, pos):
        self.drops.append({"id": 80 + len(self.drops), "name": "item", "type": "item",
                           "item": f"{item}x{count}", "pos": list(pos)})

    def get_entities(self, radius=32, types=None):
        rows = ([self.golem] if self.golem else []) + self.hostiles + self.drops
        return {"entities": [row.copy() for row in rows if (not types or row["name"] in types or row["type"] in types)
                             and math.dist(row["pos"], self.st["pos"]) <= radius]}

    def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None):
        if pos[0] >= self.fail_move_at or tuple(pos) in self.blocked_stances:
            self.calls.append(("move_failed", tuple(pos)))
            raise ApiError("path_not_found")
        receipt = super().move_to(pos=pos, rng=rng, stop_on=stop_on)
        for drop in self.drops[:]:
            if math.dist(self.st["pos"], drop["pos"]) <= 0.5:
                item, _, count = drop["item"].rpartition("x")
                self.items[item] = self.items.get(item, 0) + int(count)
                self.drops.remove(drop)
        return receipt

    def place(self, item, pos=None, *, stop_on=None):
        self.calls.append(("pillar", tuple(pos)))
        if self.fault == "build":
            raise ApiError("blocked_by_self")
        self.st["pos"][1] = pos[1] + 1  # Next observed height after the acknowledged placement.
        receipt = super().place(item, pos, stop_on=stop_on)
        if self.fault == "close":
            self.golem["pos"] = [1.5, 64, 0.5]
        return receipt

    def control(self, *, hit=0, **keys):
        if not hit:
            assert keys["forward"]
            yaw = keys["yaw"]
            x, _, z = self.st["pos"]
            self.st["pos"] = [x - 3 * math.sin(yaw), 64, z - 3 * math.cos(yaw)]
            self.calls.append(("retreat", tuple(self.st["pos"])))
            return {"pos": self.st["pos"], "on_ground": True}
        st = self.status()
        self.calls.append(("hit", (st["pos"][1], self.held, st["on_ground"], bool(st.get("jumping")))))
        target = self.golem
        self.hits += 1
        if self.fault == "hurt":
            self.st["health"] -= 1
        if self.hits == 2:
            self.add_drop("iron_ingot", 4, target["pos"])
            self.golem = None
        return {"hits": [{"entity": {"id": target["id"]}}]}


class StructureLootTest(unittest.TestCase):
    def start(self, w, kind="village", anchor=(0, 64, 0)):
        ex, state = w.session()
        self.assertTrue(memo_for(state).record_landmark(kind, anchor))
        return ex, state

    def golem_scene(self):
        w = LootScene({"stone_sword": 1, "dirt": 2, "cobblestone": 1})
        w.golem = {"id": 47, "type": "other", "name": "iron_golem", "pos": [2.9, 64, 0.5], "health": 100}
        return w

    def test_village_only_takes_valuables_and_protects_all_camp_chest_halves(self):
        w = LootScene({"stone_pickaxe": 1})
        primary, other_half, bulk, village = (-2, 64, 0), (-2, 64, 1), (0, 64, -2), (2, 64, 0)
        w.chest(primary, chest_type="left", diamond=5)
        w.chest(other_half, chest_type="right", emerald=5)
        w.chest(bulk, iron_ingot=8)
        w.chest(village, iron_ingot=4, diamond=1, bread=2, rotten_flesh=9)
        w.blocks.update({(1, 64, 1): "red_bed", (2, 64, 2): "bookshelf", (3, 64, 1): "blast_furnace"})
        ex, state = self.start(w)
        memo_for(state).set_camp((-3, 64, 0), chest=primary, chests={"bulk": bulk})

        drive(LootStructure(), ex, state)

        self.assertEqual(w.payloads("window_view"), [village])
        self.assertEqual([pos for pos, _ in w.payloads("window_act")], [village])
        self.assertEqual(w.chests[primary], {"diamond": 5})
        self.assertEqual(w.chests[other_half], {"emerald": 5})
        self.assertEqual(w.chests[bulk], {"iron_ingot": 8})
        self.assertEqual(w.chests[village]["rotten_flesh"], 9)
        self.assertEqual(w.items, {"stone_pickaxe": 1, "diamond": 1, "iron_ingot": 4, "bread": 2,
                                   "red_bed": 1, "book": 3, "blast_furnace": 1})

    def test_chest_tries_next_dry_stance_after_path_not_found(self):
        w = LootScene()
        chest = (7, 64, 0)
        first, second = (5.5, 64, 0.5), (5.5, 64, -0.5)
        w.chest(chest, obsidian=2)
        w.blocked_stances.add(first)
        ex, state = self.start(w)

        skill = LootStructure()
        drive(skill, ex, state)

        self.assertEqual(w.payloads("move_failed"), [first])
        self.assertEqual([tuple(move["pos"]) for move in w.payloads("move_to")], [second])
        self.assertEqual(w.payloads("window_view"), [chest])
        self.assertEqual(w.items, {"obsidian": 2})

    def test_full_bag_drops_surplus_cobble_for_chest_treasure(self):
        w = LootScene({"stone": 34 * 64, "cobblestone": 128})
        w.slot_limit = 36
        chest = (2, 64, 0)
        w.chest(chest, iron_ingot=4, obsidian=2)
        ex, state = self.start(w)
        self.assertTrue(LootStructure().can_start(state))

        drive(LootStructure(), ex, state)

        self.assertEqual([op for op, _ in w.calls], ["window_view", "drop", "window_view", "window_act"])
        self.assertEqual(w.payloads("drop"), [("cobblestone", 64)])
        self.assertEqual(w.items["obsidian"], 2)
        self.assertEqual(w.chests[chest]["iron_ingot"], 4)

    def test_partial_take_refreshes_chest_and_only_takes_remaining_treasure(self):
        w = LootScene({"stone": 33 * 64, "cobblestone": 128, "obsidian": 63})
        w.slot_limit = 36
        chest = (2, 64, 0)
        w.chest(chest, obsidian=3)
        # A concurrent pickup fills the last slot during the initial take.
        w.items["stone"] -= 64
        ex, state = self.start(w)
        window_act = w.window_act

        def fill_during_first_take(target, ops, **kwargs):
            if not w.payloads("window_act"):
                w.items["stone"] += 64
            return window_act(target, ops, **kwargs)

        with patch.object(w, "window_act", side_effect=fill_during_first_take):
            drive(LootStructure(), ex, state)

        self.assertEqual(w.payloads("window_view"), [chest, chest])
        self.assertEqual(w.payloads("drop"), [("cobblestone", 64)])
        self.assertEqual([(op["item"], op["count"]) for _, ops in w.payloads("window_act") for op in ops],
                         [("obsidian", 3), ("obsidian", 2)])
        self.assertEqual(w.items["obsidian"], 66)
        self.assertEqual(w.chests[chest]["obsidian"], 0)

    def test_skips_each_failed_chest_once_then_opens_next(self):
        w = LootScene()
        w.chest((2, 64, 0), diamond=1)
        w.chest((12, 64, 0), diamond=2)
        w.chest((-14, 64, 0), bread=2)
        w.open_failures.add((2, 64, 0))
        w.fail_move_at = 8
        ex, state = self.start(w)

        drive(LootStructure(), ex, state)

        self.assertEqual(w.items, {"bread": 2})
        self.assertEqual(w.payloads("window_view"), [(2, 64, 0), (-14, 64, 0)])
        misses = w.payloads("move_failed")
        self.assertGreater(len(misses), 1)
        self.assertEqual(len(misses), len(set(misses)))

    def test_unreachable_village_chests_cool_both_landmarks_for_300_seconds(self):
        w = LootScene()
        w.chest((0, 64, 8), diamond=1)
        w.chest((0, 64, -8), bread=1)
        w.fail_move_at = -math.inf
        first, second = (-22, 64, 0), (23, 64, 0)
        ex, state = self.start(w, anchor=first)
        self.assertTrue(memo_for(state).record_landmark("village", second))

        with patch("mcagent.skills.structure_loot.monotonic", return_value=40) as clock:
            self.assertEqual(_available_site(state, state.snapshot()).cell, first)
            with self.assertRaisesRegex(Replan, "结构搜刮未取得物资"):
                drive(LootStructure(), ex, state)
            misses = w.payloads("move_failed")
            self.assertEqual({z > 0 for _, _, z in misses}, {True, False})
            self.assertEqual(w.payloads("window_view"), [])
            self.assertIsNone(_available_site(state, state.snapshot()))

            w.st["pos"] = [2.5, 64, 0.5]
            state.set_status(w.status())
            clock.return_value = 339
            self.assertIsNone(_available_site(state, state.snapshot()))
            clock.return_value = 340
            self.assertEqual(_available_site(state, state.snapshot()).cell, second)

    def test_rule_does_not_dispatch_full_bag_without_loot_room(self):
        w = LootScene({"stone_pickaxe": 1, "diamond": 64, "bucket": 16, "dirt": 1})
        w.slot_limit = 4
        w.chest((2, 64, 0), bread=1)
        ex, state = self.start(w)
        planner = CampaignPlanner(strategy="rule")
        planner.rules.completed_advancements.add("minecraft:adventure/trade")

        self.assertNotIsInstance(planner.select(state, []).skill, LootStructure)
        w.slot_limit = 5
        state.set_inventory(w.inventory())
        skill = planner.select(state, []).skill
        self.assertIsInstance(skill, LootStructure)
        drive(skill, ex, state)
        self.assertEqual(w.items.get("bread"), 1)

    def test_full_bag_can_stack_compatible_chest_loot(self):
        for item, count in (("diamond", 63), ("bucket", 15)):
            with self.subTest(item=item):
                w = LootScene({item: count})
                w.slot_limit = 1
                w.chest((2, 64, 0), **{item: 1})
                ex, state = self.start(w)

                skill = LootStructure()
                self.assertTrue(skill.can_start(state))
                drive(skill, ex, state)
                self.assertEqual(w.items[item], count + 1)

    def test_bag_filling_after_dispatch_backs_off_without_scanning(self):
        w = LootScene({"stone": 64})
        w.slot_limit = 2
        w.chest((2, 64, 0), bread=1)
        ex, state = self.start(w)
        skill = LootStructure()
        self.assertTrue(skill.can_start(state))
        w.items["stone"] += 64

        with patch.object(w, "find_blocks", wraps=w.find_blocks) as scan:
            with self.assertRaisesRegex(Replan, "背包装不下结构物资"):
                drive(skill, ex, state)
        scan.assert_not_called()
        self.assertIsNone(_available_site(state, state.snapshot()))

    def test_partial_window_commit_counts_as_loot_without_replay_or_breaking_blocks(self):
        w = LootScene()
        w.fault = "full"
        chest, bed = (2, 64, 0), (1, 64, 1)
        w.chest(chest, diamond=1, bread=2)
        w.blocks[bed] = "red_bed"
        ex, state = self.start(w)

        drive(LootStructure(), ex, state)

        self.assertEqual(w.items, {"diamond": 1})
        self.assertEqual(w.chests[chest]["bread"], 2)
        self.assertEqual(len(w.payloads("window_act")), 1)
        self.assertEqual(w.blocks[bed], "red_bed")

    def test_village_digs_unbound_bed_but_never_calls_executor_for_bound_halves(self):
        w = LootScene()
        head, foot, unbound = (1, 64, 0), (1, 64, 1), (-2, 64, 0)
        w.blocks.update({head: "yellow_bed", foot: "yellow_bed", unbound: "white_bed"})
        ex, state = self.start(w)
        memo_for(state).set_respawn_bed(head, foot, "yellow_bed")

        drive(LootStructure(), ex, state)

        self.assertEqual(ex.acts.count("dig"), 1)
        self.assertEqual(w.payloads("dig"), [(unbound, None, False)])
        self.assertEqual(w.items, {"white_bed": 1})

    def test_unreachable_bed_drop_does_not_break_a_second_bed(self):
        w = LootScene()
        w.fail_move_at = 1
        first, second = (1, 64, 0), (2, 64, 1)
        w.blocks.update({first: "red_bed", second: "white_bed"})
        ex, state = self.start(w)

        with self.assertRaises(Replan):
            drive(LootStructure(), ex, state)

        self.assertEqual(w.payloads("dig"), [(first, None, False)])
        self.assertEqual(w.blocks[second], "white_bed")

    def test_portal_limits_chest_by_landmark_and_mines_only_with_correct_tier(self):
        for pick, drops in (("stone_pickaxe", {}), ("iron_pickaxe", {"gold_block": 1}),
                            ("diamond_pickaxe", {"gold_block": 1, "crying_obsidian": 1})):
            with self.subTest(pick=pick):
                w = LootScene({pick: 1})
                w.chest((16, 64, 0), golden_boots=1, flint_and_steel=1, obsidian=2)
                w.chest((-5, 64, 0), diamond=1)
                ores = {"gold_block": (8, 64, 2), "crying_obsidian": (8, 64, -2)}
                w.blocks.update({pos: name for name, pos in ores.items()})
                ex, state = self.start(w, "ruined_portal", (8, 64, 0))

                drive(LootStructure(), ex, state)

                self.assertEqual(w.payloads("window_view"), [(16, 64, 0)])
                self.assertEqual(w.items, {pick: 1, "golden_boots": 1, "flint_and_steel": 1, "obsidian": 2, **drops})
                self.assertCountEqual(w.payloads("dig"), [(ores[name], pick, False) for name in drops])

    def test_portal_ore_skips_lava_and_unknown_neighbors_in_every_direction(self):
        for hazard in ("lava", "unknown"):
            for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                with self.subTest(hazard=hazard, face=(dx, dy, dz)):
                    w = LootScene({"diamond_pickaxe": 1})
                    w.chest((-2, 64, 0), obsidian=1)
                    ores = {(2, 64, 1): "gold_block", (-1, 64, -2): "crying_obsidian"}
                    w.blocks.update(ores)
                    for x, y, z in ores:
                        neighbor = x + dx, y + dy, z + dz
                        if hazard == "unknown":
                            w.unknown.add(neighbor)
                        else:
                            w.blocks[neighbor] = "lava"
                    ex, state = self.start(w, "ruined_portal")

                    drive(LootStructure(), ex, state)

                    self.assertEqual(w.items, {"diamond_pickaxe": 1, "obsidian": 1})
                    self.assertEqual(w.payloads("dig"), [])

    def test_golem_only_swings_from_stationary_three_block_perch_and_collects_iron(self):
        w = self.golem_scene()
        w.st["health"] = 16
        ex, state = self.start(w)

        drive(LootStructure(), ex, state)

        self.assertEqual(w.payloads("pillar"), [(0, 64, 0), (0, 65, 0), (0, 66, 0)])
        self.assertEqual(w.payloads("hit"), [(67, "stone_sword", True, False)] * 2)
        self.assertEqual(w.items.get("iron_ingot"), 4)

    def test_golem_requires_fresh_clear_hostiles_clearance_health_gear_and_iron_need(self):
        for reason in ("hostile", "ceiling", "material", "iron", "hp", "geared", "weapon"):
            with self.subTest(reason=reason):
                w = self.golem_scene()
                if reason == "hostile":
                    w.hostiles.append({"id": 49, "type": "hostile", "name": "zombie", "pos": [15.5, 64, 0.5]})
                elif reason == "ceiling":
                    w.blocks.update({(x, 68, z): "stone" for x in range(-3, 7) for z in range(-4, 5)})
                elif reason == "material":
                    del w.items["cobblestone"]
                elif reason == "hp":
                    w.st["health"] = 15
                elif reason == "geared":
                    w.items.update(iron_pickaxe=1, shield=1)
                elif reason == "weapon":
                    del w.items["stone_sword"]
                else:
                    w.items["iron_ingot"] = 8
                ex, state = self.start(w)

                with self.assertRaises(Replan):
                    drive(LootStructure(), ex, state)

                self.assertEqual(w.payloads("pillar"), [])
                self.assertEqual(w.hits, 0)

    def test_golem_stops_after_damage_close_contact_failed_place_or_unconfirmed_landing(self):
        for fault, places, hits in (("hurt", 3, 1), ("close", 1, 0), ("build", 1, 0), ("no_landing", 3, 0)):
            with self.subTest(fault=fault):
                w = self.golem_scene()
                w.fault = fault
                ex, state = self.start(w)

                with self.assertRaises(Replan):
                    drive(LootStructure(), ex, state)

                self.assertEqual(len(w.payloads("pillar")), places)
                self.assertEqual(w.hits, hits)
                self.assertFalse(w.st.get("jumping"))
                if fault != "no_landing":
                    self.assertGreater(math.dist(w.st["pos"], w.golem["pos"]), 3)

    def test_abort_releases_jump_and_backs_off_same_village(self):
        w = self.golem_scene()
        ex, state = self.start(w)
        planner = CampaignPlanner(strategy="rule")
        planner.rules.completed_advancements.add("minecraft:adventure/trade")
        skill = planner.select(state, []).skill
        self.assertIsInstance(skill, LootStructure)
        self.assertFalse(skill.step(ex, state))
        self.assertTrue(w.st.get("jumping"))
        skill.abort()
        self.assertFalse(w.st["jumping"])
        self.assertNotIsInstance(planner.select(state, []).skill, LootStructure)

    def test_success_dedup_across_chunk_boundary_and_live_verification_gate(self):
        # A held pick avoids C-688 recovery; 19 HP and no food reserve keep diamond work gated.
        w = LootScene({"iron_pickaxe": 1})
        w.st["health"] = 19
        w.chest((1, 64, 0), torch=2)
        ex, state = self.start(w, anchor=(-1, 64, 0))
        rule = CampaignPlanner(strategy="rule")
        legacy = CampaignPlanner(strategy="legacy")
        live = CampaignPlanner(strategy="rule", min_verified="live")
        self.assertEqual(legacy.select(state, []).skill.name, "trade_villager")
        # C-258 gets the first village visit; exercise loot after that handoff.
        for planner in (rule, legacy, live):
            planner.rules.completed_advancements.add("minecraft:adventure/trade")
        self.assertNotIsInstance(live.select(state, []).skill, LootStructure)
        skill = legacy.select(state, []).skill
        self.assertIsInstance(skill, LootStructure)
        drive(skill, ex, state)
        self.assertTrue(memo_for(state).record_landmark("village", (10, 64, 0)))
        w.st["pos"] = [9.5, 64, 0.5]
        state.set_status(w.status())
        self.assertNotIsInstance(rule.select(state, []).skill, LootStructure)

    def test_failed_village_cools_landmarks_50_blocks_apart(self):
        w = LootScene()
        w.st["pos"] = [24.5, 64, 0.5]  # Both landmarks are within dispatch range.
        ex, state = self.start(w)
        self.assertTrue(memo_for(state).record_landmark("village", (50, 64, 0)))
        with patch("mcagent.skills.structure_loot.monotonic", return_value=40) as clock:
            with self.assertRaisesRegex(Replan, "暂避本结构"):
                drive(LootStructure(), ex, state)
            for now in (40.1, 339.9):
                with self.subTest(now=now):
                    clock.return_value = now
                    self.assertTrue(LootStructure.blocked(state))
            clock.return_value = 340
            self.assertEqual(LootStructure.blocked(state), "")

    def test_failed_site_cooled_for_300_seconds_but_other_site_not_blocked(self):
        w = LootScene()
        w.chest((18, 64, 0), golden_boots=1)
        ex, state = self.start(w, "ruined_portal")
        memo_for(state).record_landmark("ruined_portal", (18, 64, 0))
        planner = CampaignPlanner(strategy="rule")
        with patch("mcagent.skills.structure_loot.monotonic", return_value=40) as clock:
            failed = planner.select(state, []).skill
            with self.assertRaises(Replan):
                drive(failed, ex, state)
            failed.mark_failed()
            planner.record_skill_outcome(failed.name, ok=False)
            drive(planner.select(state, []).skill, ex, state)
            self.assertEqual(w.items, {"golden_boots": 1})
            w.st["pos"] = [0.5, 64, 0.5]
            state.set_status(w.status())
            w.chest((1, 64, 0), obsidian=1)
            clock.return_value = 339
            self.assertNotIsInstance(planner.select(state, []).skill, LootStructure)
            clock.return_value = 340
            retry = planner.select(state, []).skill
            self.assertIsInstance(retry, LootStructure)
            drive(retry, ex, state)
            self.assertEqual(w.items["obsidian"], 1)

    def test_detour_outcome_does_not_change_mainline_budget_or_objective(self):
        mainline = GoalSpec(id="stone_mainline", title="Mainline", tier="T1", score=5, skill="mine_stone",
                            done_items=("cobblestone>=8",), budget_s=90, max_fails_per_ep=2,
                            stop_loss=True, stage="graduated")
        for success in (True, False):
            with self.subTest(success=success):
                w = LootScene({"stone_pickaxe": 1, "oak_log": 12})
                ex, state = w.session()
                planner = CampaignPlanner(strategy="rule", ledger=(mainline,), require_iron=False)
                first = planner.select(state, [])
                planner.record_skill_outcome(first.skill.name, ok=False, elapsed_s=17)
                self.assertEqual(first.objective.goal_id, mainline.id)
                memo_for(state).record_landmark("village", (0, 64, 0))
                if success:
                    w.chest((2, 64, 0), bread=1)
                detour = planner.select(state, [])
                self.assertIsInstance(detour.skill, LootStructure)
                if success:
                    drive(detour.skill, ex, state)
                else:
                    with self.assertRaises(Replan):
                        drive(detour.skill, ex, state)
                planner.record_skill_outcome(detour.skill.name, ok=success, elapsed_s=100)
                resumed = planner.select(state, [])
                self.assertIs(resumed.objective, first.objective)
                self.assertEqual(resumed.skill.name, mainline.skill)
                self.assertEqual(planner.build_context(state).current_objective_elapsed_s, 17)
                self.assertEqual(planner.rules.ep_goal_fails.get(mainline.id), 1)

    def test_policy_declines_night_low_health_near_hostiles_and_unsafe_stance(self):
        for change in ({"health": 13}, {"is_day": False}, {"pos": [0.5, 54, 0.5]},
                       {"nearest_hostile": {"name": "zombie", "dist": 3}}, {"in_water": True}, {"on_ground": False}):
            with self.subTest(change=change):
                w = LootScene()
                w.st.update(change)
                _, state = self.start(w)
                self.assertNotIsInstance(CampaignPlanner(strategy="legacy").select(state, []).skill, LootStructure)
