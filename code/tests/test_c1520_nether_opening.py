"""C-1520：下界开局顺序/岛上边界/回程路标 + 避险回门、补火、过门离框与下界尸体门槛。"""
from __future__ import annotations

import math
import unittest
from unittest.mock import patch

import mcagent.skills  # noqa: F401
from mcagent.loop.policy import RulePlanner
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import nether_open, nether_return
from mcagent.skills.corpse_recovery import plan_corpse_recovery
from mcagent.skills.nether import BuildAndEnterPortal
from mcagent.skills.nether_open import NetherOpening
from mcagent.skills.nether_portal import _entry_options
from mcagent.skills.survey import _is_nether_safe_waypoint, _pick_sector_waypoint
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for
from tests.test_nether_return import PortalWorld


class NetherWorld(GridWorld):
    """下界小地块：默认在 y=63 铺一层下界岩，状态里带维度/血量/饱食。"""

    def __init__(self, pos=(0.5, 64.0, 0.5), *, blocks=None, items=None, dimension="the_nether",
                 hp=20.0, food=20.0, empty_slots=None):
        floor = {(x, 63, z): "netherrack" for x in range(-2, 8) for z in range(-2, 3)}
        floor.update({tuple(k): v for k, v in (blocks or {}).items()})
        super().__init__(pos=pos, blocks=floor, items=items)
        self.st.update(dimension=dimension, health=hp, food=food)
        if empty_slots is not None:
            self.empty_slots = empty_slots
        self.found: dict = {"blocks": []}
        self.durability: dict = {}

    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        if getattr(self, "empty_slots", None) is not None:
            inv["empty_slots"] = self.empty_slots
        for row in inv["items"]:
            if row["name"] in self.durability:
                row["durability"] = list(self.durability[row["name"]])
        return inv

    def find_blocks(self, types=None, radius=16, limit=20, **kwargs):
        self.calls.append(("find_blocks", {"types": sorted(types or ()), "radius": radius, "limit": limit}))
        return self.found


class NetherOpeningTests(unittest.TestCase):
    def _scanned_world(self):
        world = NetherWorld(items={"stone_pickaxe": 1, "cooked_beef": 4})
        _, state = world.session()
        memo_for(state).set_camp((0, 64, 0), dimension="the_nether", shelter_tier=1)
        return world, state

    def test_scan_needs_bunker_then_records_fortress_bastion_and_resources_once(self):
        world, state = self._scanned_world()
        memo = memo_for(state)
        self.assertTrue(nether_open.scan_due(state))
        self.assertEqual(NetherOpening.blocked(state), "")
        world.found = {"blocks": [
            {"name": "nether_bricks", "pos": [40, 60, 10]},
            {"name": "nether_brick_fence", "pos": [41, 60, 10]},
            {"name": "gilded_blackstone", "pos": [-30, 58, 12]},
            {"name": "nether_gold_ore", "pos": [3, 60, 3]},
            {"name": "crying_obsidian", "pos": [-28, 58, 12]},
        ]}
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_camp((0, 64, 0), dimension="the_nether", shelter_tier=1)
        steps = drive(NetherOpening(), ex, state)
        self.assertEqual([step["op"] for step in steps], ["scan"])
        scan_call = next(args for op, args in world.calls if op == "find_blocks")
        self.assertGreaterEqual(scan_call["radius"], nether_open.NETHER_SCAN_MIN)
        self.assertIn("nether_bricks", scan_call["types"])
        self.assertIn("polished_blackstone_bricks", scan_call["types"])
        self.assertIn("crying_obsidian", scan_call["types"])
        self.assertTrue(memo.has_landmark("nether_fortress", dimension="the_nether"))
        self.assertTrue(memo.has_landmark("bastion_remnant", dimension="the_nether"))
        self.assertTrue(nether_open.scan_recorded(memo))
        self.assertFalse(nether_open.scan_due(state))
        self.assertIn("已完成", NetherOpening.blocked(state))

        # 第二次不再重扫：blocked() 与 can_start() 都拦住。
        self.assertFalse(NetherOpening().can_start(state))

    def test_scan_accepts_gateway_summary_shape(self):
        world, state = self._scanned_world()
        world.found = {"blocks": {"nether_bricks": {"nearest": [40, 60, 10], "dist": 20.0}}}
        ex, state = world.session()
        memo_for(state).set_camp((0, 64, 0), dimension="the_nether", shelter_tier=1)
        drive(NetherOpening(), ex, state)
        self.assertTrue(memo_for(state).has_landmark("nether_fortress", dimension="the_nether"))

    def test_scan_is_blocked_without_bunker_and_outside_nether(self):
        world = NetherWorld(items={"stone_pickaxe": 1})
        _, state = world.session()
        self.assertFalse(nether_open.scan_due(state))
        self.assertIn("碉堡", NetherOpening.blocked(state))
        state.set_status({**state.st, "dimension": "overworld"})
        self.assertIn("只在下界", NetherOpening.blocked(state))

    def test_policy_dispatches_bunker_before_scan_then_scan_before_goals(self):
        world, state = self._scanned_world()
        planner = RulePlanner()
        self.assertIsInstance(planner.choose_urgent_survival_or_safe_mode(state).skill, NetherOpening)
        # 有目标时先推目标，不做开局扫描。
        focused = RulePlanner(target_goal="find_fortress")
        chosen = focused.choose_urgent_survival_or_safe_mode(state)
        self.assertNotIsInstance(chosen.skill if chosen else None, NetherOpening)

    def test_order_weight_prefers_fortress_suppresses_bastion_without_gold_and_biomes(self):
        world, state = self._scanned_world()
        memo = memo_for(state)
        memo.record_landmark(nether_open.SCAN_KIND, (0, 64, 0), dimension="the_nether", meta={"radius": 112})
        base_bastion = nether_open.nether_order_weight("find_bastion", state, memo)
        self.assertLess(base_bastion, 0.2)  # 无金甲不去猪灵堡垒
        state.set_inventory({**state.inventory, "armor": {"head": {"name": "golden_helmet", "count": 1}}})
        self.assertGreater(nether_open.nether_order_weight("find_bastion", state, memo), base_bastion)
        self.assertLess(nether_open.nether_order_weight("distract_piglin", state, memo), 0.2)

        no_fortress = nether_open.nether_order_weight("find_fortress", state, memo)
        memo.record_landmark("nether_fortress", (40, 60, 10), dimension="the_nether")
        self.assertGreater(nether_open.nether_order_weight("find_fortress", state, memo), no_fortress)
        self.assertGreater(nether_open.nether_order_weight("find_fortress", state, memo),
                           nether_open.nether_order_weight("explore_nether", state, memo))
        for biome in ("nether_wastes", "soul_sand_valley", "crimson_forest", "warped_forest"):
            memo.record_biome(biome, dimension="the_nether")
        self.assertGreater(nether_open.nether_order_weight("explore_nether", state, memo), 1.0)
        self.assertEqual(nether_open.nether_order_weight("mine_diamond", state, memo), 1.0)

    def test_travel_floor_blocks_departures_when_weak(self):
        world, state = self._scanned_world()
        memo = memo_for(state)
        memo.record_landmark(nether_open.SCAN_KIND, (0, 64, 0), dimension="the_nether", meta={})
        baseline = nether_open.nether_order_weight("find_fortress", state, memo)
        state.set_status({**state.st, "health": 8})
        self.assertLess(nether_open.nether_order_weight("find_fortress", state, memo), baseline * 0.2)

    def test_ranked_goals_follow_the_nether_order(self):
        world, state = self._scanned_world()
        state.st["dimension"] = "the_nether"
        memo = memo_for(state)
        memo.record_landmark(nether_open.SCAN_KIND, (0, 64, 0), dimension="the_nether", meta={})
        memo.record_landmark("nether_fortress", (40, 60, 10), dimension="the_nether")
        memo.record_landmark("bastion_remnant", (-30, 58, 12), dimension="the_nether")
        planner = RulePlanner()
        planner.completed_advancements.add("minecraft:story/enter_the_nether")
        order = [step.root_goal.id for step in planner._rank(state)]
        self.assertIn("obtain_blaze_rod", order)
        self.assertIn("loot_bastion", order)
        # 台账有要塞 → 要塞线优先；无金甲时堡垒线排到后面。
        self.assertLess(order.index("obtain_blaze_rod"), order.index("loot_bastion"))
        self.assertLessEqual(order.index("obtain_blaze_rod"), 1)
        state.set_inventory({**state.inventory, "armor": {"head": {"name": "golden_helmet", "count": 1}}})
        with_gold = [step.root_goal.id for step in planner._rank(state)]
        self.assertLessEqual(with_gold.index("loot_bastion"), order.index("loot_bastion"))

    def test_nether_destination_bounds_reject_void_edge_ceiling_and_far_door(self):
        world, state = self._scanned_world()
        memo = memo_for(state)
        memo.record_active_portal((0, 64, 0), dimension="the_nether")
        self.assertTrue(nether_open.destination_allowed((100.5, 64.0, 0.5), memo, door=(0, 64, 0)))
        self.assertFalse(nether_open.destination_allowed((161.5, 64.0, 0.5), memo, door=(0, 64, 0)))
        self.assertFalse(nether_open.destination_allowed((40.5, 130.0, 0.5), memo, door=(0, 64, 0)))
        memo.record_void_edge((100, 0), dimension="the_nether")
        self.assertFalse(nether_open.destination_allowed((110.5, 64.0, 0.5), memo, door=(0, 64, 0)))
        self.assertFalse(nether_open.destination_allowed((100.5, 64.0, 20.5), memo, door=(0, 64, 0)))
        self.assertTrue(nether_open.destination_allowed((100.5, 64.0, 60.5), memo, door=(0, 64, 0)))

    def test_survey_waypoint_rejects_nether_ceiling(self):
        def reader(base):
            def read(cell, strict):
                x, y, z = cell
                return "air" if y in (base, base + 1, base + 2) else "netherrack"
            return read

        self.assertTrue(_is_nether_safe_waypoint(reader(60), 0, 60, 0, "the_nether"))
        self.assertFalse(_is_nether_safe_waypoint(reader(nether_open.CEIL_Y), 0, nether_open.CEIL_Y, 0, "the_nether"))

    def test_survey_records_air_void_columns_but_not_lava_sea(self):
        class AirVoidWorld(NetherWorld):
            def get_block(self, pos):
                x, y, z = (math.floor(v) for v in pos)
                if (x, y, z) == (0, 63, 0):
                    return {"name": "netherrack"}
                return {"name": "air"}

        world = AirVoidWorld(items={"stone_pickaxe": 1})
        ex, state = world.session()
        memo = memo_for(state)
        self.assertIsNone(_pick_sector_waypoint(ex, state, (0.5, 64.0, 0.5), "the_nether", 0, 4, 8))
        self.assertTrue(memo.void_edges(dimension="the_nether"))

        class LavaSeaWorld(NetherWorld):
            def get_block(self, pos):
                x, y, z = (math.floor(v) for v in pos)
                if (x, y, z) == (0, 63, 0):
                    return {"name": "netherrack"}
                return {"name": "lava" if y == 63 else "air"}

        lava = LavaSeaWorld(items={"stone_pickaxe": 1})
        ex2, state2 = lava.session()
        memo2 = memo_for(state2)
        _pick_sector_waypoint(ex2, state2, (0.5, 64.0, 0.5), "the_nether", 0, 4, 8)
        self.assertEqual(memo2.void_edges(dimension="the_nether"), [])  # 岩浆海不是虚空边，按邻格 1 格规则排除

    def test_trail_records_about_eight_blocks_and_reverses_toward_door(self):
        world, state = self._scanned_world()
        memo = memo_for(state)
        memo.record_active_portal((0, 64, 0), dimension="the_nether")
        for x in (0, 20, 28, 36):
            state.st["pos"] = [x + 0.5, 64.0, 0.5]
            nether_open.note_nether_stance(state)
        cells = nether_open.trail_cells(memo)
        self.assertEqual(sorted(cell[0] for cell in cells), [20, 28, 36])
        state.st["pos"] = [36.5, 64.0, 0.5]
        nether_open.note_nether_stance(state)
        self.assertEqual(len(nether_open.trail_cells(memo)), 3)  # 5 格内不重复记
        self.assertEqual(nether_open.trail_step(memo, (40.5, 64.0, 0.5), (0, 64, 0)), (36, 64, 0))
        self.assertIsNone(nether_open.trail_step(memo, (20.5, 64.0, 0.5), (0, 64, 0)))


class NetherBailTests(unittest.TestCase):
    def _state(self, **kwargs):
        world = NetherWorld(items=kwargs.pop("items", {"stone_pickaxe": 1, "cooked_beef": 4}), **kwargs)
        _, state = world.session()
        return world, state

    def test_low_hp_without_healing_food_bails(self):
        _, state = self._state(items={"stone_pickaxe": 1}, hp=9.0)
        bail = nether_return.NetherBail()
        self.assertIn("残血", bail.reason(state))
        state.set_status({**state.st, "health": 15})
        self.assertEqual(bail.reason(state), "")

    def test_low_food_without_food_bails(self):
        _, state = self._state(items={"stone_pickaxe": 1}, hp=20.0, food=6.0)
        self.assertIn("饱食", nether_return.NetherBail().reason(state))

    def test_two_lava_contacts_within_a_minute_bail(self):
        _, state = self._state(items={"stone_pickaxe": 1, "cooked_beef": 4})
        now = [0.0]
        bail = nether_return.NetherBail(clock=lambda: now[0])
        self.assertEqual(bail.reason(state), "")
        now[0] = 10.0
        state.set_status({**state.st, "in_lava": True})
        self.assertEqual(bail.reason(state), "")
        now[0] = 20.0
        self.assertIn("岩浆", bail.reason(state))

    def test_ghast_without_bunker_cover_bails_but_bunker_does_not(self):
        _, state = self._state(items={"stone_pickaxe": 1, "cooked_beef": 4})
        state.set_status({**state.st, "nearest_hostile": {"name": "ghast", "dist": 30.0}})
        self.assertIn("恶魂", nether_return.NetherBail().reason(state))
        memo_for(state).set_camp((0, 64, 0), dimension="the_nether", shelter_tier=1)
        self.assertEqual(nether_return.NetherBail().reason(state), "")

    def test_worn_pick_and_loot_and_full_bag_and_long_trip_bail(self):
        world = NetherWorld(items={"stone_pickaxe": 1, "cooked_beef": 4}, empty_slots=2)
        world.durability["stone_pickaxe"] = (10, 131)
        _, state = world.session()
        now = [0.0]
        bail = nether_return.NetherBail(clock=lambda: now[0])
        self.assertIn("镐耐久", bail.reason(state))
        world.durability.clear()
        state.set_inventory(world.inventory())
        self.assertIn("背包空格", bail.reason(state))
        state.set_inventory({"items": [{"name": "blaze_rod", "count": 2, "slot": 0}], "empty_slots": 10})
        self.assertIn("烈焰棒", bail.reason(state))
        state.set_inventory({"items": [{"name": "stone_pickaxe", "count": 1, "slot": 0},
                                       {"name": "cooked_beef", "count": 4, "slot": 1}], "empty_slots": 10})
        now[0] = nether_open.TRIP_MAX_S + 1
        self.assertIn("20 分钟", bail.reason(state))

    def test_bail_reason_ignores_overworld(self):
        world = NetherWorld(items={"stone_pickaxe": 1}, hp=4.0, dimension="overworld")
        _, state = world.session()
        self.assertEqual(nether_return.NetherBail().reason(state), "")

    def test_policy_returns_through_the_door_on_bail(self):
        world = PortalWorld(items={"iron_pickaxe": 1})
        world.st["health"] = 9
        world.st["food"] = 12
        _, state = world.session()
        memo_for(state).record_active_portal(world.door, dimension="the_nether")
        planner = RulePlanner()
        choice = planner.choose_proactive_survival(state)
        self.assertIsInstance(choice.skill, nether_return.ReturnToOverworld, choice.reason)
        self.assertIn("残血", choice.reason)


class RelightAndStepOutTests(unittest.TestCase):
    def test_relight_uses_flint_and_records_door_verification(self):
        class RelightWorld(NetherWorld):
            def interact(self, pos=None, entity_id=None, item=None, *, stop_on=None):
                self.calls.append(("interact", {"pos": list(pos or ()), "item": item}))
                if item == "flint_and_steel" and tuple(pos) == (0, 63, 0):
                    self.blocks[(0, 64, 0)] = "nether_portal"
                return {"ok": True}

        world = RelightWorld(blocks={(0, 63, 0): "obsidian", (0, 62, 0): "netherrack"},
                             items={"stone_pickaxe": 1, "flint_and_steel": 1})
        ex, state = world.session()
        steps = drive(nether_return._relight_portal(ex, state, (0, 64, 0)), ex, state)
        self.assertTrue(steps)
        self.assertTrue(nether_open.door_verified(memo_for(state), (0, 64, 0))["lit"])

    def test_relight_without_igniter_stops_with_clear_replan(self):
        world = NetherWorld(blocks={(0, 63, 0): "obsidian"}, items={"stone_pickaxe": 1})
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "打火石"):
            drive(nether_return._relight_portal(ex, state, (0, 64, 0)), ex, state)
        self.assertFalse(nether_open.door_verified(memo_for(state), (0, 64, 0))["lit"])

    def test_step_out_walks_two_cells_away_from_the_frame(self):
        world = NetherWorld(pos=(0.5, 64.0, 0.5), dimension="overworld",
                            blocks={(0, 64, 0): "nether_portal", (1, 63, 0): "netherrack",
                                    (2, 63, 0): "netherrack", (0, 63, 0): "obsidian"})
        ex, state = world.session()
        steps = drive(nether_return._step_out_of_frame(ex, state, (0, 64, 0)), ex, state)
        moves = [args for op, args in world.calls if op == "move_to"]
        self.assertEqual(len(moves), 2)
        self.assertGreaterEqual(abs(state.st["pos"][0] - 0.5), 2)
        self.assertEqual([step["op"] for step in steps], ["move_to", "move_to"])

    def test_step_out_skips_when_no_dry_neighbour(self):
        world = NetherWorld(pos=(0.5, 64.0, 0.5), dimension="overworld",
                            blocks={(0, 64, 0): "nether_portal"})
        world.blocks.clear()  # 四周没有承重面：不得硬走
        ex, state = world.session()
        drive(nether_return._step_out_of_frame(ex, state, (0, 64, 0)), ex, state)
        self.assertFalse([op for op, _ in world.calls if op == "move_to"])


class NetherCorpseTests(unittest.TestCase):
    def _state(self):
        world = NetherWorld(items={"stone_pickaxe": 1, "cooked_beef": 4}, dimension="overworld")
        _, state = world.session()
        return world, state

    def test_far_door_or_missing_trail_abandons_nether_corpse(self):
        _, state = self._state()
        memo = memo_for(state)
        memo.record_death((200, 64, 200), cause="mob", lost_items={"diamond_pickaxe": 1},
                          dimension="the_nether")
        memo.record_active_portal((100, 64, 100), dimension="overworld")
        decision = nether_open.nether_corpse_decision(state)
        self.assertEqual(decision["action"], "abandon")
        self.assertIn("48", decision["reason"])
        nether_open.review_nether_corpses(state, memo)
        self.assertEqual(memo.death_ledger(dimension="the_nether")[0]["status"], "abandoned")

    def test_diamond_pick_lost_with_near_door_and_trail_allows_a_trip(self):
        _, state = self._state()
        memo = memo_for(state)
        memo.record_death((200, 64, 200), cause="mob", lost_items={"diamond_pickaxe": 1},
                          dimension="the_nether")
        memo.record_active_portal((10, 64, 10), dimension="overworld")
        state.st["pos"] = [12.5, 64.0, 10.5]
        decision = nether_open.nether_corpse_decision(state)
        self.assertEqual(decision["action"], "abandon")  # 门近但门的另一侧还没有路标
        self.assertIn("路标", decision["reason"])

        memo.record_landmark(nether_open.TRAIL_KIND, (60, 64, 60), dimension="the_nether", meta={"seq": 1})
        decision = nether_open.nether_corpse_decision(state)
        self.assertEqual(decision["action"], "recover")
        nether_open.review_nether_corpses(state, memo)
        self.assertEqual(nether_open.nether_corpse_decision(state)["action"], "defer")

    def test_cheap_lost_items_abandon_even_next_to_the_door(self):
        _, state = self._state()
        memo = memo_for(state)
        memo.record_death((20, 64, 20), cause="mob", lost_items={"iron_pickaxe": 1},
                          dimension="the_nether")
        memo.record_active_portal((10, 64, 10), dimension="overworld")
        memo.record_landmark(nether_open.TRAIL_KIND, (60, 64, 60), dimension="the_nether", meta={"seq": 1})
        state.st["pos"] = [12.5, 64.0, 10.5]
        decision = nether_open.nether_corpse_decision(state)
        self.assertEqual(decision["action"], "abandon")
        self.assertIn("钻石镐", decision["reason"])

    def test_policy_returns_to_nether_only_for_a_worthwhile_corpse(self):
        _, state = self._state()
        memo = memo_for(state)
        memo.record_death((200, 64, 200), cause="mob", lost_items={"diamond_pickaxe": 1},
                          dimension="the_nether")
        memo.record_active_portal((10, 64, 10), dimension="overworld")
        memo.record_landmark(nether_open.TRAIL_KIND, (60, 64, 60), dimension="the_nether", meta={"seq": 1})
        state.st["pos"] = [12.5, 64.0, 10.5]
        state.st["is_day"] = True
        plan_corpse_recovery(state, state.st)
        self.assertEqual(nether_open.nether_corpse_decision(state)["action"], "recover")
        _, empty = NetherWorld(dimension="overworld").session()
        with patch.object(state, "inventory", empty.inventory):
            unarmed = RulePlanner().choose_proactive_survival(state)
        self.assertNotEqual(getattr(getattr(unarmed, "skill", None), "name", None), "build_and_enter_portal")
        self.assertEqual(nether_open.nether_corpse_decision(state)["action"], "recover")
        planner = RulePlanner(target_goal="mine_diamond")
        choice = planner.choose_proactive_survival(state)
        self.assertIsNotNone(choice)
        self.assertEqual(choice.skill.name if choice.skill else None, "build_and_enter_portal")
        # The same ledger is read immediately after crossing, so dispatch must not
        # put the actual pickup on cooldown either.
        death, = memo.death_ledger(dimension="the_nether")
        self.assertNotIn("recovery_retry_at", death)


class NetherPortalHotfixTests(unittest.TestCase):
    def test_activity_memo_prevents_rebuilding_an_unreachable_portal(self):
        world = NetherWorld(dimension="overworld")
        ex, state = world.session()
        memo_for(state).record_active_portal((5, 64, 0), dimension="overworld")
        with self.assertRaises(EnvBlocked) as err:
            drive(BuildAndEnterPortal(), ex, state)
        self.assertEqual(err.exception.missing_predicate, "reachable_active_portal")
        self.assertEqual([data["radius"] for op, data in world.calls if op == "find_blocks"], [48, 48])
        self.assertEqual([data["pos"] for op, data in world.calls if op == "move_to"], [[5.5, 64, 0.5]])

    def test_portal_entry_reaches_neighbor_from_three_blocks_below(self):
        world = NetherWorld(dimension="overworld", blocks={
            (1, 64, 0): "stone", (2, 65, 0): "stone", (3, 66, 0): "obsidian",
            (3, 67, 0): "nether_portal", (3, 68, 0): "nether_portal",
        })
        ex, _ = world.session()
        entry = next(_entry_options(ex, (0, 64, 0), (3, 67, 0), axis="z"))
        self.assertEqual(entry.route, ((1, 65, 0), (2, 66, 0)))

    def test_portal_entry_can_use_a_higher_stand_even_when_start_matches_door_height(self):
        world = NetherWorld(dimension="overworld", blocks={
            (1, 64, 0): "stone", (2, 64, 0): "stone", (3, 63, 0): "obsidian",
            (3, 64, 0): "nether_portal", (3, 65, 0): "nether_portal",
            (4, 64, 0): "bedrock", (4, 65, 0): "bedrock", (4, 66, 0): "bedrock",
        })
        ex, _ = world.session()
        entry = next(_entry_options(ex, (0, 64, 0), (3, 64, 0), axis="z"))
        self.assertEqual(entry.route[-1], (2, 65, 0))


class NetherTrailReturnTests(unittest.TestCase):
    @patch("mcagent.skills.nether_return.sleep", return_value=None)
    def test_return_walks_recorded_trail_before_any_portal_scan_path(self, _sleep):
        world = PortalWorld(door_x=36)
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_active_portal(world.door, dimension="the_nether")
        memo.record_landmark(nether_open.TRAIL_KIND, (20, 64, 0), dimension="the_nether", meta={"seq": 1})
        drive(nether_return.ReturnToOverworld(), ex, state)
        moves = [tuple(map(math.floor, args["pos"])) for op, args in world.calls if op == "move_to"]
        self.assertEqual(moves[0], (1, 64, 0))
        self.assertIn((20, 64, 0), moves)  # 先沿返程路标反走
        self.assertEqual(tuple(map(math.floor, moves[-1])), world.door)
        self.assertEqual(memo.active_portals(dimension="overworld"), (world.landing,))

    @patch("mcagent.skills.nether_return.sleep", return_value=None)
    def test_return_cuts_a_fortress_wall_but_preserves_the_diamond_pick(self, _sleep):
        world = PortalWorld(door_x=36, items={"copper_pickaxe": 1, "diamond_pickaxe": 1})
        wall = {(1, 64, 0), (1, 65, 0)}
        world.blocks.update(dict.fromkeys(wall, "nether_bricks"))
        ex, state = world.session()
        memo_for(state).record_active_portal(world.door, dimension="the_nether")
        with patch.object(world, "dig", wraps=world.dig) as dig:
            drive(nether_return.ReturnToOverworld(), ex, state)
        self.assertEqual({tuple(call.args[0]) for call in dig.call_args_list}, wall)
        self.assertEqual({call.kwargs["tool"] for call in dig.call_args_list}, {"copper_pickaxe"})
        self.assertEqual(state.world_scope()[0], "overworld")


class DoorMemoryTests(unittest.TestCase):
    def test_door_verification_time_survives_and_is_read_by_coordinate(self):
        world = NetherWorld(items={"stone_pickaxe": 1})
        _, state = world.session()
        memo = memo_for(state)
        nether_open.note_door_verified(memo, (3, 64, 0), lit=False, now=1234.5)
        nether_open.note_door_verified(memo, (80, 70, -30), lit=True, dimension="overworld", now=99.0)
        self.assertEqual(nether_open.door_verified(memo, (3, 64, 0))["at"], 1234.5)
        self.assertFalse(nether_open.door_verified(memo, (3, 64, 0))["lit"])
        self.assertTrue(nether_open.door_verified(memo, dimension="overworld")["lit"])


if __name__ == "__main__":
    unittest.main()
