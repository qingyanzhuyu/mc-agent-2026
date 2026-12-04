"""Offline return route, dimension readiness and objective handoff contracts."""
from __future__ import annotations

import math
import unittest
from unittest.mock import patch

from mcagent.loop.policy import RulePlanner
from mcagent.planner.objective import collect_objective_candidates
from mcagent.runtime import Replan
from mcagent.skills.nether_return import ReturnToOverworld
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.world_memo import memo_for


class PortalWorld(GridWorld):
    def __init__(self, dimension="the_nether", *, door_x=3, items=None):
        self.door = (door_x, 64, 0)
        super().__init__(blocks={
            **{(x, 63, 0): "netherrack" for x in range(door_x)},
            (door_x, 63, 0): "obsidian",
            self.door: "nether_portal",
            (door_x, 65, 0): "nether_portal",
        }, items=items)
        self.st["dimension"] = dimension
        self.landing = (80, 70, -30)
        self.landing_floor = "obsidian"
        self.landing_health = 20
        self.loading_reads = 0

    def find_blocks(self, types=None, radius=16, limit=20, **kwargs):
        self.calls.append(("find_blocks", {"radius": radius}))
        return {"blocks": [{"name": name, "pos": pos} for pos, name in self.blocks.items()
                           if name in types and math.dist(pos, self.st["pos"]) <= radius][:limit]}

    def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None):
        before = tuple(map(math.floor, self.st["pos"]))
        dest = tuple(map(math.floor, pos))
        if abs(before[0] - dest[0]) + abs(before[2] - dest[2]) != 1 or abs(before[1] - dest[1]) > 1:
            raise AssertionError(f"返门不得让服务器跨过未经核验的中间格：{before} → {dest}")
        self.assert_safe_move(pos, rng, stop_on)
        result = super().move_to(pos=pos, rng=rng, stop_on=stop_on)
        if tuple(map(math.floor, pos)) == self.door:
            lx, ly, lz = self.landing
            source = self.st["dimension"]
            self.st.update(dimension="minecraft:overworld", ready=False, health=self.landing_health,
                           pos=[lx + 0.5, ly, lz + 0.5])
            self.blocks = {self.landing: "nether_portal", (lx, ly + 1, lz): "nether_portal",
                           (lx, ly - 1, lz): self.landing_floor}
            self.loading_reads = 2
            result = {"pos": self.st["pos"], "dimension_changed": {"from": source, "to": "overworld"}}
        return result

    def assert_safe_move(self, pos, rng, stop_on):
        x, y, z = map(math.floor, pos)
        if (rng != 0 or not {"hurt", "death"}.issubset(stop_on or ())
                or self.blocks.get((x, y - 1, z)) not in {"netherrack", "obsidian"}):
            raise AssertionError(f"移动未锁定到有承重的格子或未开启伤害打断：{pos}")

    def status(self, timeout=10):
        if self.loading_reads:
            self.calls.append(("loading", {}))
            self.loading_reads -= 1
        elif self.st["dimension"] == "minecraft:overworld":
            self.st["ready"] = True
        return super().status(timeout)

    def stop(self):
        if not self.st["ready"]:
            raise AssertionError("世界尚未就绪就发出 /stop")
        return super().stop()

    def get_block(self, pos):
        if self.st["dimension"] == "minecraft:overworld" and (not self.calls or self.calls[-1][0] != "stop"):
            raise AssertionError("未停步即观测主世界地形")
        return super().get_block(pos)


class NetherReturnTests(unittest.TestCase):
    @patch("mcagent.skills.nether_return.sleep", return_value=None)
    @patch("mcagent.skills.nether_return.card_hit")
    def test_remembered_portal_beyond_scan_and_delayed_ready(self, hit, _sleep):
        world = PortalWorld(door_x=36)
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_active_portal(world.door, dimension="the_nether")
        self.assertTrue(ReturnToOverworld().can_start(state))

        steps = drive(ReturnToOverworld(), ex, state)

        moves = [r["pos"] for name, r in world.calls if name == "move_to"]
        self.assertLessEqual(math.dist((0.5, 64, 0.5), moves[0]), 10)
        self.assertEqual(tuple(map(math.floor, moves[-1])), world.door)
        self.assertTrue(all(r["radius"] == 32 for name, r in world.calls if name == "find_blocks"))
        self.assertLess(max(i for i, (name, _) in enumerate(world.calls) if name == "loading"),
                        next(i for i, (name, _) in enumerate(world.calls) if name == "stop"))
        self.assertEqual(state.st["dimension"], "minecraft:overworld")
        self.assertEqual(memo.active_portals(dimension="overworld"), (world.landing,))
        self.assertEqual(steps[-1]["op"], "stop")
        self.assertTrue(any(args[0] == "C-609" for args, _ in hit.call_args_list))

    @patch("mcagent.skills.nether_return.sleep", return_value=None)
    def test_cached_near_portal_unblocks_without_memo_but_unsafe_landing_is_not_recorded(self, _sleep):
        world = PortalWorld("nether")
        world.landing_floor = "lava"
        ex, state = world.session()
        self.assertFalse(ReturnToOverworld().can_start(state))
        voxel_cache_for(state).ingest_find_blocks({"blocks": [{"pos": world.door, "name": "nether_portal"}]},
                                                dimension="nether")
        self.assertTrue(ReturnToOverworld().can_start(state))
        with self.assertRaisesRegex(Replan, "落点"):
            drive(ReturnToOverworld(), ex, state)
        self.assertEqual(world.calls[-1][0], "stop")
        self.assertFalse(memo_for(state).has_active_portal(dimension="overworld"))

    def test_refuses_portal_without_safe_footing(self):
        for obstruction, location in (("lava", (3, 63, 0)), ("obsidian", (3, 65, 0))):
            with self.subTest(obstruction=obstruction):
                world = PortalWorld()
                world.blocks[location] = obstruction
                ex, state = world.session()
                memo_for(state).record_active_portal(world.door, dimension="the_nether")
                with self.assertRaises(Replan):
                    drive(ReturnToOverworld(), ex, state)
                self.assertFalse(ex.acts)

    def test_refuses_remote_portal_across_lava_without_a_dry_route(self):
        world = PortalWorld(door_x=36)
        # Both shores and the portal are solid; only the gap makes the route unsafe.
        world.blocks[(3, 63, 0)] = "lava"
        world.blocks[(4, 63, 0)] = "lava"
        ex, state = world.session()
        memo_for(state).record_active_portal(world.door, dimension="the_nether")
        with self.assertRaises(Replan):
            drive(ReturnToOverworld(), ex, state)
        self.assertLess(state.pos[0], 3)
        self.assertFalse(memo_for(state).has_active_portal(dimension="overworld"))

    @patch("mcagent.skills.nether_return.sleep", return_value=None)
    def test_remote_route_can_detour_around_lava_on_a_dry_step(self, _sleep):
        world = PortalWorld(door_x=36)
        world.blocks[(3, 63, 0)] = "lava"
        for x in (2, 3, 4):
            world.blocks[(x, 64, 1)] = "netherrack"
        ex, state = world.session()
        memo_for(state).record_active_portal(world.door, dimension="the_nether")
        drive(ReturnToOverworld(), ex, state)
        moves = [tuple(map(math.floor, r["pos"])) for name, r in world.calls if name == "move_to"]
        self.assertIn((3, 65, 1), moves)
        self.assertEqual(memo_for(state).active_portals(dimension="overworld"), (world.landing,))

    @patch("mcagent.skills.nether_return.sleep", return_value=None)
    def test_stops_after_ready_but_does_not_record_a_damaged_landing(self, _sleep):
        world = PortalWorld()
        world.landing_health = 18
        ex, state = world.session()
        memo_for(state).record_active_portal(world.door, dimension="the_nether")
        with self.assertRaisesRegex(Replan, "落点"):
            drive(ReturnToOverworld(), ex, state)
        self.assertEqual(world.calls[-1][0], "stop")
        self.assertFalse(memo_for(state).has_active_portal(dimension="overworld"))

    @patch("mcagent.skills.nether_return.sleep", return_value=None)
    def test_rescans_known_gate_by_coordinate_when_exposed_scan_misses(self, _sleep):
        world = PortalWorld("nether")
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_active_portal((2, 64, 0), dimension="nether")  # Recorded arrival was beside the gate.
        with patch.object(world, "find_blocks", return_value={"blocks": []}):
            drive(ReturnToOverworld(), ex, state)
        self.assertEqual(memo.active_portals(dimension="overworld"), (world.landing,))

    @patch("mcagent.skills.nether_return.sleep", return_value=None)
    def test_rule_returns_for_selected_stronghold_but_keeps_nether_fortress_local(self, _sleep):
        for dimension in ("the_nether", "nether"):
            with self.subTest(dimension=dimension):
                world = PortalWorld(dimension, items={"iron_pickaxe": 1, "ender_eye": 2})
                ex, state = world.session()
                memo = memo_for(state)
                memo.record_active_portal(world.door, dimension="the_nether")
                memo.record_active_portal(world.landing, dimension="overworld")
                eligible, _ = collect_objective_candidates(state, focus_goals="follow_ender_eye")
                self.assertNotIn("follow_ender_eye", {goal.goal_id for goal in eligible})
                memo.record_landmark("stronghold", (84, 70, -30), dimension="overworld")
                planner = RulePlanner(target_goal="follow_ender_eye")
                choice = planner.choose_for_objective(state)
                self.assertIsInstance(choice.skill, ReturnToOverworld)
                self.assertIsInstance(planner.choose(state).skill, ReturnToOverworld)
                eligible, _ = collect_objective_candidates(state, focus_goals="follow_ender_eye")
                self.assertIn("follow_ender_eye", {goal.goal_id for goal in eligible})
                memo.set_camp((0, 64, 0), dimension="the_nether", shelter_tier=1)
                state.set_inventory({**state.inventory, "armor": {"feet": {"name": "golden_boots", "count": 1}}})
                fortress = RulePlanner(target_goal="find_fortress")
                fortress.completed_advancements.add("minecraft:story/enter_the_nether")
                self.assertEqual(fortress.choose_for_objective(state).skill.args["structure"], "nether_fortress")
                drive(choice.skill, ex, state)
                self.assertEqual(planner.choose_for_objective(state).skill.args["structure"], "stronghold")

    def test_enchanting_goal_returns_before_checking_nether_worksite(self):
        world = PortalWorld(items={"iron_pickaxe": 1, "oak_log": 7, "diamond": 1, "obsidian": 1, "lapis_lazuli": 1})
        world.st["xp_level"] = 2
        _, state = world.session()
        memo_for(state).record_active_portal(world.door, dimension="the_nether")
        planner = RulePlanner(target_goal="enchant_item")
        choice = planner.choose_for_objective(state)
        self.assertIsInstance(choice.skill, ReturnToOverworld)
        self.assertIn("enchant_item", choice.reason)

    def test_bunker_dispatch_uses_real_skill_gate_for_both_dimension_names(self):
        for dimension in ("the_nether", "nether"):
            with self.subTest(dimension=dimension):
                _, state = PortalWorld(dimension, items={"cobblestone": 20}).session()
                choice = RulePlanner().choose_urgent_survival_or_safe_mode(state)
                self.assertEqual(choice.skill.name, "build_spawn_shelter")
                self.assertEqual(choice.skill.args["mode"], "nether_bunker")
                self.assertTrue(choice.skill.can_start(state))

    def test_no_food_in_nether_goes_back_only_for_known_overworld_resupply(self):
        world = PortalWorld(items={"iron_pickaxe": 1})
        world.st["food"] = 12
        _, state = world.session()
        memo = memo_for(state)
        memo.record_active_portal(world.door, dimension="the_nether")
        planner = RulePlanner()
        choice = planner.choose_proactive_survival(state)
        self.assertFalse(choice and isinstance(choice.skill, ReturnToOverworld))
        memo.set_camp((80, 70, -30), dimension="overworld", chest=[81, 70, -30],
                      stored_items={"cooked_beef": 16}, shelter_tier=1)
        self.assertIsInstance(planner.choose_proactive_survival(state).skill, ReturnToOverworld)
