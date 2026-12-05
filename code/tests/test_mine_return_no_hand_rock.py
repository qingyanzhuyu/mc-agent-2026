"""Offline regressions for mine-return tools, cutting stance, and surface detection."""
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.engine import LoopConfig, MainLoop
from mcagent.loop.policy import CampaignPlanner, RulePlanner
from mcagent.loop.starter_skills import CraftGear, GatherWood, reset_world_memo
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import mine_return, surface_return
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from test_loop_soak import RichGridWorld


class _ReturnWorld(RichGridWorld):
    def __init__(self, blocks, items, *, pos=(0.5, 59, 0.5), held=None, break_pick=False):
        super().__init__(pos=pos, blocks=blocks, items=items)
        self.held = held
        self.break_pick = break_pick
        self.dug_with = []
        self.hand_rock = []
        self.remaining = None
        self.moves = []
        self.blocked_destinations = set()

    def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None):
        dest = tuple(pos) if pos is not None else (x, self.st["pos"][1] if y is None else y, z)
        self.moves.append((dest, rng, timeout))
        if dest in self.blocked_destinations:
            raise ApiError("path_not_found", "blocked mine route")
        if self.blocks.get(dest) == "crafting_table":
            pos = [dest[0] - 1.5, dest[1], dest[2] + 0.5]
        return super().move_to(x, z, y=y, entity_id=entity_id, rng=rng, pos=pos, timeout=timeout, stop_on=stop_on)

    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        inv["held"] = {"name": self.held} if self.held else None
        if self.remaining is not None:
            for stack in inv["items"]:
                if stack["name"] == "wooden_pickaxe":
                    stack["durability"] = [self.remaining, 59]
                    if self.held == "wooden_pickaxe":
                        inv["held"] = stack
        return inv

    def equip(self, item, slot="hand", *, stop_on=None):
        result = super().equip(item, slot, stop_on=stop_on)
        self.held = item
        return result

    def dig(self, pos, collect=True, *, stop_on=None):
        if self.blocks.get(tuple(pos)) == "stone" and self.held not in ("wooden_pickaxe", "stone_pickaxe"):
            self.hand_rock.append(tuple(pos))
        self.dug_with.append((self.blocks.get(tuple(pos)), self.held))
        if self.held == "wooden_pickaxe" and self.remaining is not None:
            self.remaining -= 1
            self.break_pick = self.remaining == 0
        result = super().dig(pos, collect, stop_on=stop_on)
        if self.break_pick:
            del self.items[self.held]
            self.held = None
            self.break_pick = False
        return result


class _ConservationWorld(_ReturnWorld):
    def __init__(self, blocks, spare, *, items=None, ignore_tool=False):
        super().__init__(blocks, {"iron_pickaxe": 1, spare: 1, **(items or {})}, held=spare)
        self.pick_uses = {"iron_pickaxe": 10, spare: 100}
        self.requested_tools = []
        self.ignore_tool = ignore_tool

    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        for row in inv["items"]:
            if row["name"] in self.pick_uses:
                row["durability"] = [self.pick_uses[row["name"]], {"iron_pickaxe": 250, "stone_pickaxe": 131,
                                                                  "copper_pickaxe": 190}[row["name"]]]
                if row["name"] == self.held:
                    inv["held"] = row
        return inv

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        self.requested_tools.append(tool)
        # On these rocks the gateway's auto choice is iron even with the spare in hand.
        self.held = "iron_pickaxe" if self.ignore_tool or tool is None else tool
        self._need(self.held)
        self.pick_uses[self.held] -= 1
        return {**super().dig(pos, collect, stop_on=stop_on), "tool": f"minecraft:{self.held}"}


def _step_blocks(material):
    return {
        (0, 58, 0): "stone", (1, 59, 0): "stone",
        (0, 61, 0): material, (1, 60, 0): material, (1, 61, 0): material,
        (-1, 58, 0): "stone",  # table support clear of the stairs
        # Cover the starting tunnel without roofing either stair exit.
        **{(x, 61, z): "stone" for x, z in ((2, 0), (-2, 0), (0, 2), (0, -2))},
    }


def _after_first_action(flow, change):
    yield next(flow)
    change()
    return (yield from flow)


def _run(flow, ex, state):
    result = None

    def capture():
        nonlocal result
        result = yield from flow

    drive(capture(), ex, state)
    return result


class MineExitRecoveryTests(unittest.TestCase):
    def test_trail_failure_still_walks_to_the_same_shaft_entry(self):
        world = _ReturnWorld({(0, 61, 0): "stone"}, {})
        ex, state = world.session()
        entry, hop = (6.5, 64, 0.5), (2.5, 61, 3.5)
        memo_for(state).set_mine_shaft([6, 64, 0], lowest_y=59, lowest_pos=[0, 59, 0])
        mine_return.record_mine_trail(state, [entry, hop], scope=state.world_scope())
        world.blocked_destinations.add(hop)
        self.assertTrue(_run(mine_return.return_to_surface_from_mine(ex, state), ex, state))
        self.assertEqual([p for p, _, _ in world.moves], [hop, entry])
        self.assertNotIn("dig", ex.acts)

    def test_local_recovery_walks_to_a_distant_table_before_crafting(self):
        table = (8, 59, 0)
        world = _ReturnWorld({table: "crafting_table"}, {"stick": 2, "cobblestone": 3})
        ex, state = world.session()
        self.assertIsNone(_run(mine_return._recover_climb_pick(ex, state), ex, state))
        self.assertEqual(world.moves, [(table, 2, 12.0)])
        self.assertEqual(world.items["stone_pickaxe"], 1)
        self.assertEqual(ex.acts, ["move_to", "craft"])

    def test_failed_table_approach_cools_for_120_seconds(self):
        table = (8, 59, 0)
        world = _ReturnWorld({table: "crafting_table"}, {"stick": 2, "cobblestone": 3})
        world.blocked_destinations.add(table)
        ex, state = world.session()
        with patch.object(mine_return.voxel_cache_for(state), "_clock", return_value=100.0) as clock:
            reason = _run(mine_return._recover_climb_pick(ex, state), ex, state)
            self.assertIn("候选工作台不可达", reason.reason)
            world.blocked_destinations.clear()
            clock.return_value = 219
            self.assertIn("候选工作台不可达", _run(mine_return._recover_climb_pick(ex, state), ex, state).reason)
            self.assertEqual(len(world.moves), 1)
            clock.return_value = 220
            self.assertIsNone(_run(mine_return._recover_climb_pick(ex, state), ex, state))
        self.assertEqual(world.items["stone_pickaxe"], 1)

    def test_narrow_tunnel_uses_air_or_clears_one_soft_block_without_hand_mining_stone(self):
        for material in ("air", "dirt", "stone"):
            with self.subTest(material=material):
                blocks = {(x, y, z): "stone" for x in range(-3, 4) for y in range(56, 63) for z in range(-3, 4)}
                del blocks[0, 59, 0], blocks[0, 60, 0]
                blocks[-1, 59, 0] = material
                if material == "air":
                    del blocks[-1, 58, 0]
                world = _ReturnWorld(blocks, {"crafting_table": 1, "stick": 2, "cobblestone": 3})
                ex, state = world.session()
                reason = _run(mine_return._recover_climb_pick(ex, state), ex, state)
                if material == "stone":
                    self.assertIn("放台空间不足", reason.reason)
                    self.assertEqual(world.items["crafting_table"], 1)
                    self.assertNotIn("place", ex.acts)
                else:
                    self.assertIsNone(reason)
                    placed, = [tuple(call["pos"]) for op, call in world.calls if op == "place"]
                    self.assertIn(placed, {(-1, 58, 0), (-1, 59, 0)} if material == "air" else {(-1, 59, 0)})
                    self.assertNotIn(placed, world.blocks)
                    self.assertEqual(state.count("crafting_table"), 1)
                    self.assertEqual(world.items["stone_pickaxe"], 1)
                expected_cuts = [("dirt", None)] if material == "dirt" else []
                if material != "stone":
                    expected_cuts.append(("crafting_table", None))
                self.assertEqual(world.dug_with, expected_cuts)
                self.assertEqual(state.pos, [0.5, 59, 0.5])

    def test_local_recovery_converts_a_log_when_mixed_planks_cannot_make_a_table(self):
        world = _ReturnWorld(
            _step_blocks("stone"), {"oak_planks": 3, "spruce_planks": 2, "oak_log": 1, "stick": 2, "cobblestone": 3},
        )
        ex, state = world.session()

        self.assertIsNone(_run(mine_return._recover_climb_pick(ex, state), ex, state))

        self.assertEqual([call["item"] for op, call in world.calls if op == "craft"],
                         ["oak_planks", "crafting_table", "stone_pickaxe"])
        self.assertEqual(state.count("stone_pickaxe"), 1)
        self.assertEqual(state.count("crafting_table"), 1)
        self.assertEqual(state.count("spruce_planks"), 2)

    def test_last_durability_is_not_spent_before_local_replacement(self):
        world = _ReturnWorld({**_step_blocks("stone"), (-1, 59, 0): "crafting_table"},
                             {"wooden_pickaxe": 1, "stick": 2, "cobblestone": 3}, held="wooden_pickaxe")
        world.remaining = 1
        ex, state = world.session()
        self.assertTrue(_run(mine_return.return_to_surface_from_mine(ex, state), ex, state))
        self.assertEqual(world.dug_with, [("stone", "stone_pickaxe")] * 3)
        self.assertEqual(world.remaining, 1)

    def test_low_pick_without_table_takes_soft_exit(self):
        blocks = {**_step_blocks("stone"), (0, 61, 0): "dirt",
                  (-1, 59, 0): "stone", (-1, 60, 0): "dirt", (-1, 61, 0): "dirt"}
        world = _ReturnWorld(blocks, {"wooden_pickaxe": 1, "stick": 2, "cobblestone": 3}, held="wooden_pickaxe")
        world.remaining = 1
        ex, state = world.session()
        self.assertTrue(_run(mine_return.return_to_surface_from_mine(ex, state), ex, state))
        self.assertEqual(state.pos, [-0.5, 60.0, 0.5])
        self.assertEqual(world.dug_with, [("dirt", "stick")] * 3)
        self.assertEqual(world.remaining, 1)

    def test_retreat_walks_a_verified_step_even_without_recipe(self):
        world = _ReturnWorld({(0, 58, 0): "stone", (0, 62, 0): "stone", (1, 59, 0): "stone"}, {})
        ex, state = world.session()
        planner = CampaignPlanner(strategy="rule")
        planner.record_environment_block(GatherWood(count=1), mine_return._blocked_without_pick("无木料"), state)
        decision = planner.select(state, [])
        drive(decision.skill, ex, state)
        self.assertEqual(state.pos, [1.5, 60, 0.5])
        self.assertEqual(len(world.moves), 1)
        self.assertLessEqual(world.moves[0][2], 12)
        self.assertEqual(ex.acts, ["move_to"])

    def test_no_route_keeps_last_pick_and_new_table_wakes_short_wait_early(self):
        blocks = _step_blocks("stone")
        del blocks[-1, 58, 0]
        world = _ReturnWorld(blocks, {"wooden_pickaxe": 1, "stick": 2, "cobblestone": 3}, held="wooden_pickaxe")
        world.remaining = 1
        ex, state = world.session()
        planner = CampaignPlanner(strategy="rule")
        with patch("mcagent.skills.mine_return.monotonic", return_value=100.0) as clock:
            with self.assertRaises(EnvBlocked) as blocked:
                drive(mine_return.return_to_surface_from_mine(ex, state), ex, state)
            planner.record_environment_block(GatherWood(count=1), blocked.exception, state)
            decision = planner.select(state, [])
            with self.assertRaises(EnvBlocked):
                drive(decision.skill, ex, state)
            mine_return.observe_mine_exit_recovery(ex, state)
            self.assertIsNone(planner.select(state, []).skill)
            self.assertIsNone(planner.make_relocate_skill(state))
            self.assertEqual(world.remaining, 1)
            self.assertFalse(world.moves)
            self.assertFalse(world.dug_with)

            ticks = 0

            def sleep(_):
                nonlocal ticks
                ticks += 1
                self.assertLessEqual(ticks, 3, "changed terrain did not wake pick recovery")
                world.blocks[-1, 59, 0] = "crafting_table"
                clock.return_value += 10

            cfg = LoopConfig(enable_monitor=False, enable_roadside_scan=False, max_steps=1)
            MainLoop(world, state, ex, planner, config=cfg, log=lambda _: None, sleep=sleep).run()
        self.assertEqual(world.items["stone_pickaxe"], 1)

    def test_real_lava_hazard_preempts_recovery(self):
        world = _ReturnWorld(_step_blocks("stone"), {})
        _, state = world.session()
        planner = RulePlanner()
        planner.record_environment_block(GatherWood(count=1), mine_return._blocked_without_pick("无木料"), state)
        state.set_status({**world.status(), "in_lava": True})
        self.assertTrue(planner.choose(state).safety_escape)

    def test_retreat_follows_two_verified_landings_inside_one_budget(self):
        world = _ReturnWorld({(0, 58, 0): "stone", (0, 62, 0): "stone",
                              (1, 58, 0): "stone", (2, 59, 0): "stone"}, {})
        ex, state = world.session()
        planner = RulePlanner()
        planner.record_environment_block(GatherWood(count=1), mine_return._blocked_without_pick("无木料"), state)
        drive(planner.choose(state).skill, ex, state)
        self.assertEqual([p for p, _, _ in world.moves], [(1.5, 59, 0.5), (2.5, 60, 0.5)])
        self.assertLessEqual(sum(s for _, _, s in world.moves), 12)
        self.assertNotIn("dig", ex.acts)
        self.assertFalse(mine_return.mine_exit_recovery_active(state))


class CraftGearMineReturnTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)

    def test_mine_return_stops_at_the_temporary_table_when_the_requested_pick_is_crafted(self):
        old_table = (8, 90, 0)
        blocks = {
            **_step_blocks("dirt"),
            (-1, 58, 0): "air",  # No worksite before opening the first riser.
            (1, 59, 2): "stone",  # Supports a side table in reach after the rise.
            (1, 62, 0): "stone", (2, 60, 0): "stone",
            (2, 61, 0): "stone", (2, 62, 0): "stone",
            old_table: "crafting_table",
        }
        for target, materials in (
            ("stone_pickaxe", {"cobblestone": 3}),
            ("wooden_pickaxe", {"oak_planks": 3}),
        ):
            with self.subTest(target=target):
                world = _ReturnWorld(blocks, {"crafting_table": 1, "stick": 2, **materials})
                world.blocked_destinations.add(old_table)
                ex, state = world.session()
                memo_for(state).record_station("crafting_table", old_table, dimension="overworld")
                steps = drive(mine_return.return_to_surface_from_mine(
                    ex, state, stop_after_pick=lambda: state.count(target) > 0,
                ), ex, state)

                self.assertEqual(state.count(target), 1)
                self.assertEqual(state.pos, [1.5, 60.0, 0.5])
                self.assertIn("temp_station", [step.get("reason") for step in steps])
                self.assertEqual(
                    [(dest, rng) for dest, rng, _ in world.moves], [((1.5, 60.0, 0.5), 0.4)],
                )
                self.assertEqual(world.dug_with, [("dirt", None)] * 3 + [("crafting_table", None)])
                self.assertEqual(state.count("crafting_table"), 1)
                self.assertEqual([args["item"] for act, args in world.calls if act == "craft"], [target])

    def test_reclaims_own_mine_table_even_if_four_matching_planks_are_available(self):
        for planks in ({"spruce_planks": 1, "oak_planks": 3}, {"oak_planks": 4}):
            with self.subTest(planks=planks):
                blocks = {**_step_blocks("stone"), (0, 58, 1): "stone"}
                world = _ReturnWorld(blocks, {"crafting_table": 1, "stick": 2, "cobblestone": 3, **planks})
                ex, state = world.session()
                memo_for(state).set_mine_shaft([8, 90, 0], lowest_y=59, lowest_pos=state.pos)

                records = drive(CraftGear(item="stone_sword"), ex, state)

                table = next(tuple(record["pos"]) for record in records
                             if record["op"] == "place" and record["item"] == "crafting_table")
                self.assertEqual(state.count("stone_sword"), 1)
                self.assertEqual(state.count("crafting_table"), 1)
                self.assertNotIn(table, world.blocks)
                self.assertEqual({item: state.count(item) for item in planks}, planks)


class PickaxePrepTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)

    def test_smelting_prerequisite_restores_mining_in_place_without_wood(self):
        for choose in (RulePlanner.choose_for_objective, RulePlanner.choose):
            for placed in (False, True):
                with self.subTest(choose=choose.__name__, placed=placed):
                    blocks = {**_step_blocks("stone"), (8, 90, 0): "crafting_table"}
                    items = {"stick": 2, "cobblestone": 3, "furnace": 1, "stone_sword": 1}
                    if placed:
                        items["crafting_table"] = 1
                    else:
                        blocks[-1, 59, 0] = "crafting_table"
                    world = _ReturnWorld(blocks, items)
                    ex, state = world.session()
                    memo = memo_for(state)
                    memo.set_mine_shaft([8, 90, 0], lowest_y=59, lowest_pos=[0, 59, 0])
                    memo.record_station("crafting_table", (8, 90, 0))
                    planner = RulePlanner(target_goal="smelt_iron")
                    planner.completed_advancements.add("minecraft:story/mine_stone")

                    prep = choose(planner, state).skill
                    drive(prep, ex, state)

                    self.assertEqual(prep.verify_done(state, {}), "")
                    self.assertEqual(state.count("stone_pickaxe"), 1)
                    self.assertEqual(ex.acts, ["place", "craft", "dig"] if placed else ["craft"])
                    self.assertEqual(state.count("crafting_table"), int(placed))
                    self.assertEqual([req["item"] for op, req in world.calls if op == "craft"], ["stone_pickaxe"])
                    self.assertEqual(state.pos, [0.5, 59.0, 0.5])
                    self.assertEqual(choose(planner, state).skill.name, "smelt_iron")

    def test_prep_without_stone_and_explicit_wooden_request_craft_wood(self):
        for explicit in (False, True):
            with self.subTest(explicit=explicit):
                world = _ReturnWorld(
                    {**_step_blocks("stone"), (-1, 59, 0): "crafting_table"},
                    {"oak_planks": 3, "stick": 2, "cobblestone": 3 if explicit else 0},
                )
                ex, state = world.session()
                if explicit:
                    memo_for(state).set_mine_shaft([8, 90, 0], lowest_y=59, lowest_pos=[0, 59, 0])
                    skill = CraftGear(item="wooden_pickaxe")
                else:
                    memo_for(state).record_station("crafting_table", (-1, 59, 0))
                    skill = RulePlanner(target_goal="prep_wooden_pickaxe").choose_for_objective(state).skill

                drive(skill, ex, state)

                self.assertEqual(skill.verify_done(state, {}), "")
                self.assertEqual(state.count("wooden_pickaxe"), 1)
                self.assertEqual(state.count("stone_pickaxe"), 0)
                self.assertEqual(ex.acts, ["craft"])

    def test_prep_stops_after_crafting_the_first_pick_without_starting_the_return(self):
        old_table = (8, 74, 0)
        blocks = {
            **_step_blocks("dirt"), (-1, 58, 0): "air", (1, 59, 2): "stone",
            (1, 62, 0): "stone", (2, 60, 0): "stone",
            (2, 61, 0): "stone", (2, 62, 0): "stone", old_table: "crafting_table",
        }
        world = _ReturnWorld(blocks, {"crafting_table": 1, "stick": 2, "cobblestone": 3, "oak_planks": 3})
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_mine_shaft(old_table, lowest_y=59, lowest_pos=[0, 59, 0])
        memo.record_station("crafting_table", old_table)
        world.blocked_destinations.update((old_table, (8.5, 74.0, 0.5)))
        skill = RulePlanner(target_goal="prep_wooden_pickaxe").choose_for_objective(state).skill

        drive(skill, ex, state)

        self.assertEqual(skill.verify_done(state, {}), "")
        self.assertEqual(state.count("stone_pickaxe"), 1)
        self.assertEqual(state.pos, [0.5, 59.0, 0.5])
        self.assertEqual(world.moves, [])
        self.assertEqual(world.dug_with, [("crafting_table", None)])
        self.assertEqual([req["item"] for op, req in world.calls if op == "craft"], ["stone_pickaxe"])

    def test_walk_to_local_table_rechecks_the_landing_before_crafting(self):
        table = (8, 60, 0)
        for landing, safe in (
            ({"on_ground": True}, True),
            ({"on_ground": True, "health": 15}, False),
            ({"on_ground": True, "in_water": True}, False),
            ({"on_ground": False}, False),
        ):
            with self.subTest(landing=landing):
                world = _ReturnWorld(
                    {**_step_blocks("stone"), (6, 59, 0): "stone", table: "crafting_table"},
                    {"birch_planks": 1, "stick": 4, "cobblestone": 3},
                )
                world.st["is_day"] = True
                ex, state = world.session()
                status = world.status

                def airborne():
                    world.st["on_ground"] = False

                def status_after_walk():
                    frame = status()
                    if frame["on_ground"] is False:
                        world.st.update(landing)
                    return frame

                recovery = _after_first_action(
                    mine_return.recover_mine_prep_pick(ex, state, stone_plus=True), airborne,
                )
                with (patch.object(world, "status", side_effect=status_after_walk),
                      patch("mcagent.skills.field.time.sleep")):
                    if safe:
                        self.assertTrue(_run(recovery, ex, state))
                    else:
                        with self.assertRaisesRegex(Replan, "井下补镐时站位或安全状态变化"):
                            drive(recovery, ex, state)

                self.assertEqual(ex.acts, ["move_to", "craft"] if safe else ["move_to"])
                self.assertEqual(state.count("stone_pickaxe"), int(safe))

    def test_local_prep_does_not_issue_pick_craft_after_hurt(self):
        world = _ReturnWorld(
            {**_step_blocks("stone"), (-1, 59, 0): "crafting_table"},
            {"oak_planks": 5, "cobblestone": 3},
        )
        ex, state = world.session()
        memo_for(state).set_mine_shaft([8, 90, 0], lowest_y=59, lowest_pos=[0, 59, 0])
        skill = RulePlanner(target_goal="prep_wooden_pickaxe").expand_objective_skill(state)[0]
        craft = world.craft

        def craft_and_hurt(item, count=1, *, stop_on=None):
            result = craft(item, count, stop_on=stop_on)
            world.st["health"] = 15
            return result

        with patch.object(world, "craft", side_effect=craft_and_hurt), self.assertRaises(Replan):
            drive(skill, ex, state)
        self.assertEqual([req["item"] for op, req in world.calls if op == "craft"], ["stick"])
        self.assertEqual(state.count("stone_pickaxe"), 0)

    def test_pickaxe_prep_requires_inventory_even_with_a_success_receipt(self):
        world = _ReturnWorld(
            {**_step_blocks("stone"), (-1, 59, 0): "crafting_table"},
            {"cobblestone": 3, "stick": 2},
        )
        ex, state = world.session()
        memo_for(state).set_mine_shaft([8, 90, 0], lowest_y=59, lowest_pos=[0, 59, 0])
        planner = RulePlanner(target_goal="prep_wooden_pickaxe")
        skill, _ = planner.expand_objective_skill(state)
        with (patch.object(world, "craft", return_value={"crafted": "stone_pickaxe", "gained": 1, "used_table": True}),
              patch("mcagent.skills.recipes.time.sleep"), self.assertRaises(Replan)):
            drive(skill, ex, state)
        self.assertNotIn("dig", ex.acts)
        self.assertEqual(state.count("stone_pickaxe"), 0)

    def test_failed_site_hands_off_to_surface_return_without_cutting_rock(self):
        blocks = {(x, y, z): "stone" for x in range(-3, 4) for y in range(56, 65) for z in range(-3, 4)}
        del blocks[0, 59, 0], blocks[0, 60, 0]
        world = _ReturnWorld(blocks, {"cobblestone": 3, "stick": 2})
        world.blocked_destinations.add((8.5, 74.0, 0.5))
        ex, state = world.session()
        memo_for(state).set_mine_shaft([8, 74, 0], lowest_y=59, lowest_pos=[0, 59, 0])
        planner = RulePlanner(target_goal="prep_wooden_pickaxe")
        skill = planner.choose_for_objective(state).skill

        with self.assertRaises(EnvBlocked) as blocked:
            drive(skill, ex, state)
        planner.record_environment_block(skill, blocked.exception, state)

        self.assertNotIn("dig", ex.acts)
        self.assertIsInstance(planner.choose_for_objective(state).skill, surface_return.ReturnToSurface)


class StonePickPrepTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)

    def mine(self, materials, *, local_table=False, slots=3, pick="wooden_pickaxe"):
        old_table = (8, 75, 0)
        blocks = {(x, y - 35, z): kind for (x, y, z), kind in _step_blocks("stone").items()}
        blocks[old_table] = "crafting_table"
        items = {pick: 1, "furnace": 1, **materials}
        if local_table:
            blocks[-1, 24, 0] = "crafting_table"
        else:
            items["crafting_table"] = 1
        world = _ReturnWorld(blocks, items, pos=(0.5, 24, 0.5), held=pick)
        read_inventory = world.inventory

        def inventory(timeout=10):
            empty = slots - world.items.get("stone_pickaxe", 0)
            if not local_table:
                empty += 1 - world.items.get("crafting_table", 0)
            return {**read_inventory(timeout), "empty_slots": max(0, empty)}

        world.inventory = inventory
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_mine_shaft(old_table, lowest_y=24, lowest_pos=state.pos)
        memo.record_station("crafting_table", old_table)
        mine_return.record_mine_trail(state, [(8.5, 75, 0.5), state.pos], scope=state.world_scope())
        return world, ex, state

    def test_restores_stone_pick_and_spare_in_the_same_deep_mine(self):
        for target, choose, night in (
            ("smelt_iron", RulePlanner.choose_for_objective, False),
            ("deflect_arrow", RulePlanner.choose, False),
            ("smelt_iron", RulePlanner.choose_for_objective, True),
        ):
            with self.subTest(target=target, choose=choose.__name__, night=night):
                world, ex, state = self.mine({"cobblestone": 12, "stick": 4})
                if night:
                    world.st.update(is_day=False, time_of_day=14000)
                    state.set_status(world.status())
                planner = RulePlanner(target_goal=target)
                planner.completed_advancements.add("minecraft:story/upgrade_tools")
                with patch(
                    "mcagent.loop.starter_skills.return_to_surface_from_mine",
                    side_effect=AssertionError("井下补镐不应返表"),
                ):
                    skill = choose(planner, state).skill
                    self.assertIsInstance(skill, CraftGear)
                    self.assertTrue(skill.verify_done(state, {}))  # The wooden pick alone is insufficient.
                    drive(skill, ex, state)

                self.assertEqual(ex.acts, ["place", "craft", "craft", "dig"])
                self.assertEqual(state.count("stone_pickaxe"), 2)
                self.assertEqual(state.count("crafting_table"), 1)
                self.assertEqual(state.pos, [0.5, 24.0, 0.5])
                self.assertEqual(skill.verify_done(state, {}), "")
                self.assertEqual(choose(planner, state).skill.name, "smelt_iron")

    def test_spare_requires_enough_stone_sticks_and_an_empty_slot(self):
        for material, slots, crafts in (
            ({"cobblestone": 3, "stick": 4}, 3, ["stone_pickaxe"]),
            ({"cobblestone": 12, "stick": 4}, 1, ["stone_pickaxe"]),
            ({"cobblestone": 12, "stick": 2, "oak_planks": 1, "birch_planks": 1}, 3, ["stone_pickaxe"]),
            ({"cobblestone": 12, "stick": 2, "oak_planks": 2}, 3, ["stone_pickaxe", "stick", "stone_pickaxe"]),
        ):
            with self.subTest(material=material, slots=slots):
                world, ex, state = self.mine(material, local_table=True, slots=slots)
                skill = RulePlanner(target_goal="smelt_iron").choose_for_objective(state).skill

                drive(skill, ex, state)

                self.assertEqual([req["item"] for op, req in world.calls if op == "craft"], crafts)
                self.assertEqual(ex.acts, ["craft"] * len(crafts))
                self.assertEqual(skill.verify_done(state, {}), "")

    def test_spare_stops_after_taking_damage(self):
        world, ex, state = self.mine({"cobblestone": 12, "stick": 4}, local_table=True)
        skill = RulePlanner(target_goal="smelt_iron").choose_for_objective(state).skill
        craft = world.craft

        def craft_and_hurt(item, count=1, *, stop_on=None):
            receipt = craft(item, count, stop_on=stop_on)
            world.st["health"] = 15
            return receipt

        with patch.object(world, "craft", side_effect=craft_and_hurt), self.assertRaises(Replan):
            drive(skill, ex, state)

        self.assertEqual(ex.acts, ["craft"])
        self.assertEqual(world.items["stone_pickaxe"], 1)

    def test_copper_pick_satisfies_upgrade_but_not_an_explicit_stone_recipe(self):
        world, ex, state = self.mine({"cobblestone": 12, "stick": 4}, local_table=True, pick="copper_pickaxe")
        self.assertEqual(RulePlanner(target_goal="smelt_iron").choose_for_objective(state).skill.name, "smelt_iron")

        explicit = CraftGear(item="stone_pickaxe")
        self.assertTrue(explicit.verify_done(state, {}))
        drive(explicit, ex, state)
        self.assertEqual([req["item"] for op, req in world.calls if op == "craft"], ["stone_pickaxe"])
        self.assertEqual(explicit.verify_done(state, {}), "")


class MineReturnNoHandRockTests(unittest.TestCase):
    def test_crafts_and_equips_a_pick_before_excavating_stone(self):
        for pick, items in (
            ("stone_pickaxe", {"oak_log": 2, "cobblestone": 3}),
            ("wooden_pickaxe", {"oak_log": 3}),
            ("stone_pickaxe", {"crafting_table": 1, "stick": 2, "cobblestone": 3}),
        ):
            with self.subTest(pick=pick):
                world = _ReturnWorld(_step_blocks("stone"), items)
                ex, state = world.session()
                self.assertTrue(_run(mine_return.return_to_surface_from_mine(ex, state), ex, state))
                self.assertEqual(world.dug_with, [("crafting_table", None), *([("stone", pick)] * 3)])
                self.assertEqual(state.count("crafting_table"), 1)
                self.assertEqual(state.pos, [1.5, 60.0, 0.5])

    def test_reuses_a_reachable_table_when_only_sticks_and_cobblestone_remain(self):
        blocks = {**_step_blocks("stone"), (-1, 59, 0): "crafting_table"}
        world = _ReturnWorld(blocks, {"stick": 2, "cobblestone": 3}, held="cobblestone")
        ex, state = world.session()
        self.assertTrue(_run(mine_return.return_to_surface_from_mine(ex, state), ex, state))
        self.assertEqual(world.dug_with, [("stone", "stone_pickaxe")] * 3)
        self.assertNotIn("place", ex.acts)

    def test_new_table_retries_one_empty_pick_receipt_before_cutting(self):
        class EmptyCraftOnce(_ReturnWorld):
            def craft(self, item, count=1, *, stop_on=None):
                if not any(action == "craft" for action, _ in self.calls):
                    self.calls.append(("craft", {"item": item}))
                    return {"crafted": item, "gained": 0, "used_table": True}
                return super().craft(item, count, stop_on=stop_on)

        world = EmptyCraftOnce(_step_blocks("stone"), {"crafting_table": 1, "stick": 2, "cobblestone": 3})
        ex, state = world.session()
        with patch("mcagent.skills.recipes.time.sleep"):
            self.assertTrue(_run(mine_return.return_to_surface_from_mine(ex, state), ex, state))
        self.assertEqual(world.dug_with, [("crafting_table", None), *([("stone", "stone_pickaxe")] * 3)])
        self.assertEqual(state.count("crafting_table"), 1)
        self.assertEqual(ex.acts.count("craft"), 2)
        self.assertEqual(state.count("stone_pickaxe"), 1)

    def test_no_pick_blocks_at_the_rock_riser_without_changing_stance(self):
        blocks = {
            **_step_blocks("stone"),
            (2, 60, 0): "stone",
            (1, 62, 0): "stone", (2, 61, 0): "stone", (2, 62, 0): "stone",
            **{(x, 62, z): "stone" for x, z in ((3, 0), (-1, 0), (1, 2), (1, -2))},
        }
        world = _ReturnWorld(blocks, {})
        ex, state = world.session()
        with self.assertRaises(EnvBlocked) as caught:
            drive(mine_return.return_to_surface_from_mine(ex, state), ex, state)
        self.assertEqual(caught.exception.missing_predicate, "mine_exit_pickaxe")
        self.assertFalse(world.hand_rock)
        self.assertEqual(ex.acts, [])
        self.assertEqual(state.pos, [0.5, 59.0, 0.5])
        self.assertEqual(world.blocks, blocks)

    def test_dispatch_return_without_pick_hand_cuts_a_three_rock_riser(self):
        """C-1636/C-1637：身上没有镐、也没有可用工位时，允许徒手开一级最多 3 块硬岩的台阶脱困（原先一律不徒手挖硬岩）。"""
        landing = (1.5, 60, 0.5)
        blocks = _step_blocks("stone")
        del blocks[-1, 58, 0]
        world = _ReturnWorld(blocks, {})
        world.blocked_destinations.add(landing)
        ex, state = world.session()
        mine_return.record_mine_trail(state, (landing, tuple(state.pos)), scope=state.world_scope())
        surface_return.remember_underground(state)

        drive(surface_return.ReturnToSurface(), ex, state)

        self.assertEqual(world.hand_rock, [(0, 61, 0), (1, 60, 0), (1, 61, 0)])
        self.assertEqual(ex.acts.count("dig"), 3)

    def test_failed_open_step_does_not_fall_back_to_hand_cutting_rock(self):
        blocks = {
            **_step_blocks("stone"), (0, 61, 0): "air", (0, 62, 0): "stone",
            (-1, 59, 0): "stone", (-1, 60, 0): "stone", (-1, 61, 0): "stone",
            (1, 60, 0): "air", (1, 61, 0): "air",
        }
        world = _ReturnWorld(blocks, {})
        landing = (1.5, 60.0, 0.5)
        world.blocked_destinations.add(landing)
        ex, state = world.session()
        with self.assertRaises(EnvBlocked) as caught:
            drive(mine_return.return_to_surface_from_mine(ex, state), ex, state)
        self.assertEqual(caught.exception.missing_predicate, "mine_exit_pickaxe")
        self.assertEqual([p for p, _, _ in world.moves], [landing])
        self.assertEqual(ex.acts, ["move_to"])
        self.assertEqual(state.pos, [0.5, 59.0, 0.5])
        self.assertEqual(world.blocks, blocks)

    def test_places_supported_step_to_avoid_cutting_rock(self):
        blocks = {**_step_blocks("stone"), (0, 61, 0): "air", (0, 62, 0): "stone"}
        world = _ReturnWorld(blocks, {"cobblestone": 3})
        ex, state = world.session()
        self.assertTrue(_run(mine_return.return_to_surface_from_mine(ex, state), ex, state))
        self.assertEqual(state.pos, [-0.5, 60.0, 0.5])
        self.assertEqual(world.blocks[(-1, 59, 0)], "cobblestone")
        self.assertEqual(world.dug_with, [])

    def test_ore_is_not_a_hand_escape_block(self):
        world = _ReturnWorld(_step_blocks("copper_ore"), {})
        ex, state = world.session()
        with self.assertRaises(EnvBlocked):
            drive(mine_return.return_to_surface_from_mine(ex, state), ex, state)
        self.assertNotIn("dig", ex.acts)

    def test_replaces_the_last_pick_when_it_breaks_mid_step(self):
        items = {"wooden_pickaxe": 1, "oak_log": 2, "cobblestone": 3}
        world = _ReturnWorld(_step_blocks("stone"), items, held="wooden_pickaxe", break_pick=True)
        ex, state = world.session()
        self.assertTrue(_run(mine_return.return_to_surface_from_mine(ex, state, max_climb_steps=1), ex, state))
        self.assertEqual(world.dug_with, [
            ("stone", "wooden_pickaxe"), ("crafting_table", None),
            ("stone", "stone_pickaxe"), ("stone", "stone_pickaxe"),
        ])
        self.assertEqual(state.count("crafting_table"), 1)

    def test_switches_to_dirt_if_the_last_pick_breaks_and_cannot_be_replaced(self):
        blocks = {**_step_blocks("stone"), (-1, 59, 0): "stone", (-1, 60, 0): "dirt", (-1, 61, 0): "dirt"}
        world = _ReturnWorld(blocks, {"wooden_pickaxe": 1}, held="wooden_pickaxe", break_pick=True)
        ex, state = world.session()
        self.assertTrue(_run(mine_return.return_to_surface_from_mine(ex, state, max_climb_steps=2), ex, state))
        self.assertEqual(world.dug_with, [("stone", "wooden_pickaxe"), ("dirt", None), ("dirt", None)])
        self.assertEqual(state.pos, [-0.5, 60.0, 0.5])

    def test_prefers_the_ore_free_rock_step(self):
        ores = {(1, 60, 0): "iron_ore", (1, 61, 0): "deepslate_iron_ore"}
        blocks = {**_step_blocks("stone"), **ores,
                  (-1, 59, 0): "stone", (-1, 60, 0): "stone", (-1, 61, 0): "stone"}
        for pick in ("wooden_pickaxe", "stone_pickaxe"):
            with self.subTest(pick=pick):
                world = _ReturnWorld(blocks, {pick: 1}, held=pick)
                ex, state = world.session()
                self.assertTrue(_run(mine_return.return_to_surface_from_mine(ex, state), ex, state))
                self.assertEqual(state.pos, [-0.5, 60.0, 0.5])
                self.assertEqual(world.dug_with, [("stone", pick)] * 3)
                self.assertEqual({pos: world.blocks[pos] for pos in ores}, ores)
                if pick == "wooden_pickaxe":
                    self.assertEqual(
                        {e.pos: e.block for e in memo_for(state).query("iron_ore")}, ores,
                    )

    def test_equips_a_harvesting_pick_when_the_ore_step_is_the_only_way_out(self):
        blocks = {**_step_blocks("stone"), (1, 60, 0): "iron_ore"}
        world = _ReturnWorld(blocks, {"stone_pickaxe": 1, "wooden_pickaxe": 1}, held="wooden_pickaxe")
        ex, state = world.session()
        self.assertTrue(_run(mine_return.return_to_surface_from_mine(ex, state), ex, state))
        self.assertIn(("iron_ore", "stone_pickaxe"), world.dug_with)
        self.assertNotIn((1, 60, 0), world.blocks)

    def test_keeps_ore_when_the_stone_pick_breaks_after_the_first_cut(self):
        ore_pos = (1, 60, 0)
        blocks = {**_step_blocks("stone"), ore_pos: "iron_ore"}
        world = _ReturnWorld(blocks, {"stone_pickaxe": 1, "wooden_pickaxe": 1},
                             held="stone_pickaxe", break_pick=True)
        ex, state = world.session()
        with self.assertRaises(EnvBlocked) as caught:
            drive(mine_return.return_to_surface_from_mine(ex, state), ex, state)
        self.assertEqual(caught.exception.missing_predicate, "mine_exit_pickaxe")
        self.assertEqual(world.dug_with, [("stone", "stone_pickaxe")])
        self.assertEqual(world.blocks[ore_pos], "iron_ore")
        self.assertEqual([e.pos for e in memo_for(state).query("iron_ore")], [ore_pos])

    def test_rechecks_the_cut_after_equip_and_switches_to_the_side_step(self):
        ore_pos = (1, 60, 0)
        blocks = {**_step_blocks("stone"), (0, 61, 0): "dirt",
                  (-1, 59, 0): "stone", (-1, 60, 0): "stone", (-1, 61, 0): "stone"}

        class ReplacedBlockWorld(_ReturnWorld):
            def equip(self, item, slot="hand", *, stop_on=None):
                result = super().equip(item, slot, stop_on=stop_on)
                self.blocks[ore_pos] = "iron_ore"
                return result

        world = ReplacedBlockWorld(blocks, {"wooden_pickaxe": 1})
        ex, state = world.session()
        self.assertTrue(_run(mine_return.return_to_surface_from_mine(ex, state), ex, state))
        self.assertEqual(state.pos, [-0.5, 60.0, 0.5])
        self.assertEqual(world.dug_with, [("dirt", None), ("stone", "wooden_pickaxe"), ("stone", "wooden_pickaxe")])
        self.assertEqual(world.blocks[ore_pos], "iron_ore")
        self.assertEqual([e.pos for e in memo_for(state).query("iron_ore")], [ore_pos])

    def test_no_supported_table_site_blocks_without_cutting_rock_or_reentering_return(self):
        blocks = {(x, y, z): "stone" for x in range(-4, 5) for y in range(55, 65) for z in range(-4, 5)}
        del blocks[0, 59, 0], blocks[0, 60, 0]
        world = _ReturnWorld(blocks, {"oak_log": 2, "cobblestone": 3})
        ex, state = world.session()
        with self.assertRaises(EnvBlocked) as caught:
            drive(mine_return.return_to_surface_from_mine(ex, state), ex, state)
        self.assertEqual(caught.exception.missing_predicate, "mine_exit_pickaxe")
        self.assertEqual(ex.acts, [])
        self.assertEqual(world.blocks, blocks)

    def test_takes_the_dirt_step_instead_of_digging_the_first_rock_step(self):
        blocks = {**_step_blocks("dirt"), (1, 61, 0): "deepslate",
                  (-1, 59, 0): "stone", (-1, 60, 0): "dirt", (-1, 61, 0): "dirt"}
        world = _ReturnWorld(blocks, {})
        ex, state = world.session()
        self.assertTrue(_run(mine_return.return_to_surface_from_mine(ex, state), ex, state))
        self.assertEqual(world.dug_with, [("dirt", None)] * 3)
        self.assertEqual(state.pos, [-0.5, 60.0, 0.5])

    def test_wooden_pick_avoids_copper_column_and_climbs_the_stone_step(self):
        blocks = {
            **_step_blocks("stone"),
            (1, 60, 0): "copper_ore", (1, 61, 0): "deepslate_copper_ore",
            (1, 62, 0): "stone",  # going east would still leave a roof overhead
            (-1, 59, 0): "stone", (-1, 60, 0): "stone", (-1, 61, 0): "stone",
        }
        items = {"wooden_pickaxe": 1, "stick": 2, "cobblestone": 3}
        world = _ReturnWorld(blocks, items, held="wooden_pickaxe")
        ex, state = world.session()
        self.assertTrue(_run(mine_return.return_to_surface_from_mine(ex, state, max_climb_steps=1), ex, state))
        self.assertEqual(world.dug_with, [("stone", "wooden_pickaxe")] * 3)
        self.assertNotIn("craft", ex.acts)
        self.assertEqual(state.pos, [-0.5, 60.0, 0.5])

    def test_open_step_beats_excavation_even_with_a_suitable_pick(self):
        blocks = {**_step_blocks("copper_ore"), (-1, 59, 0): "stone"}
        del blocks[0, 61, 0]
        blocks[0, 62, 0] = "stone"  # underground, but takeoff already has clearance
        world = _ReturnWorld(blocks, {"stone_pickaxe": 1}, held="stone_pickaxe")
        ex, state = world.session()
        self.assertTrue(_run(mine_return.return_to_surface_from_mine(ex, state, max_climb_steps=1), ex, state))
        self.assertNotIn("dig", ex.acts)
        self.assertEqual(state.pos, [-0.5, 60.0, 0.5])

    def test_copper_column_can_be_opened_with_a_stone_pick(self):
        world = _ReturnWorld(_step_blocks("copper_ore"), {"stone_pickaxe": 1})
        ex, state = world.session()
        self.assertTrue(_run(mine_return.return_to_surface_from_mine(ex, state, max_climb_steps=1), ex, state))
        self.assertEqual(world.dug_with, [("copper_ore", "stone_pickaxe")] * 3)
        self.assertEqual(state.pos, [1.5, 60.0, 0.5])

    def test_wooden_pick_upgrades_locally_when_only_copper_is_in_the_way(self):
        blocks = {**_step_blocks("copper_ore"), (-1, 59, 0): "crafting_table"}
        world = _ReturnWorld(blocks, {"wooden_pickaxe": 1, "stick": 2, "cobblestone": 3}, held="wooden_pickaxe")
        ex, state = world.session()
        self.assertTrue(_run(mine_return.return_to_surface_from_mine(ex, state, max_climb_steps=1), ex, state))
        self.assertEqual(world.dug_with, [("copper_ore", "stone_pickaxe")] * 3)
        self.assertEqual(state.pos, [1.5, 60.0, 0.5])

    def test_no_upgrade_blocks_copper_without_crafting_another_wooden_pick(self):
        blocks = {**_step_blocks("copper_ore"), (-1, 59, 0): "crafting_table"}
        world = _ReturnWorld(blocks, {"wooden_pickaxe": 1, "stick": 2, "oak_planks": 3}, held="wooden_pickaxe")
        ex, state = world.session()
        with self.assertRaises(EnvBlocked) as caught:
            drive(mine_return.return_to_surface_from_mine(ex, state), ex, state)
        self.assertEqual(caught.exception.wake_on, "cell_or_inventory_changed")
        self.assertNotIn("craft", ex.acts)
        self.assertNotIn("dig", ex.acts)

    def test_broken_stone_pick_does_not_downgrade_to_wood_in_a_copper_column(self):
        blocks = {**_step_blocks("copper_ore"), (0, 61, 0): "stone"}
        world = _ReturnWorld(blocks, {"stone_pickaxe": 1, "wooden_pickaxe": 1}, held="stone_pickaxe", break_pick=True)
        ex, state = world.session()
        with self.assertRaises(EnvBlocked):
            drive(mine_return.return_to_surface_from_mine(ex, state), ex, state)
        self.assertEqual(world.dug_with, [("stone", "stone_pickaxe")])


    def test_follows_the_existing_shaft_route_without_tools(self):
        world = _ReturnWorld({(0, 61, 0): "stone", (3, 63, 0): "dirt"}, {})
        ex, state = world.session()
        memo_for(state).set_mine_shaft([3, 64, 0], lowest_y=59, lowest_pos=[0, 59, 0])
        self.assertTrue(_run(mine_return.return_to_surface_from_mine(ex, state), ex, state))
        self.assertEqual(state.pos, [3.5, 64.0, 0.5])
        self.assertNotIn("dig", ex.acts)

    def test_surface_reference_prefers_entry_then_the_local_median(self):
        _, state = _ReturnWorld({}, {}).session()
        memo = memo_for(state)
        memo.set_spawn([0, 62, 0])
        memo.set_camp([1, 63, 0], crafting_table=[2, 63, 0])
        mine_return.record_mine_trail(state, [(5, 105, 0), (0, 59, 0)], scope=state.world_scope())
        trail = mine_return._return_trail(state, state.pos)
        self.assertEqual(mine_return._reference_surface_y(state, "overworld", trail), 63)
        memo.set_spawn([150, 85, 0], overwrite=True)
        self.assertEqual(mine_return._reference_surface_y(state, "overworld", trail), 63)
        memo.set_mine_shaft([0, 58, 0])
        self.assertEqual(mine_return._reference_surface_y(state, "overworld", trail), 58)

    def test_open_sky_at_y60_stops_climbing_even_with_high_reference(self):
        world = _ReturnWorld(_step_blocks("dirt"), {})
        ex, state = world.session()
        memo_for(state).set_spawn([0, 90, 0])
        # No path to the historical anchor, but there is a one-step exit from the local tunnel.
        climb = mine_return._climb_out_stairs(
            ex, state, reference_y=mine_return._reference_surface_y(state, "overworld"), max_steps=1,
        )
        self.assertTrue(_run(climb, ex, state))
        self.assertEqual(state.pos, [1.5, 60.0, 0.5])

    def test_artificial_roof_only_counts_as_surface_at_or_above_the_reference(self):
        world = _ReturnWorld({(0, 64, 0): "oak_planks"}, {}, pos=(0.5, 60, 0.5))
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_mine_shaft([0, 90, 0])
        self.assertFalse(_run(mine_return._climb_out_stairs(ex, state, reference_y=90, max_steps=1), ex, state))
        memo.set_mine_shaft([0, 60, 0])
        self.assertTrue(_run(mine_return.return_to_surface_from_mine(ex, state), ex, state))
        self.assertFalse(ex.acts)


class MineReturnConservationTests(unittest.TestCase):
    def test_return_stairs_conserve_iron_across_common_rocks_and_copper_ore(self):
        blocks = {**_step_blocks("stone"), (1, 60, 0): "deepslate", (1, 61, 0): "deepslate_copper_ore"}
        for spare in ("stone_pickaxe", "copper_pickaxe"):
            with self.subTest(spare=spare):
                world = _ConservationWorld(blocks, spare)
                ex, state = world.session()
                self.assertTrue(_run(mine_return.return_to_surface_from_mine(ex, state), ex, state))
                self.assertEqual(world.requested_tools, [spare] * 3)
                self.assertEqual(world.pick_uses, {"iron_pickaxe": 10, spare: 97})
                self.assertNotIn("equip", ex.acts)

    def test_return_stairs_do_not_use_stone_to_cut_diamond_ore(self):
        ore = (1, 60, 0)
        world = _ConservationWorld({**_step_blocks("stone"), ore: "diamond_ore"}, "stone_pickaxe")
        ex, state = world.session()
        self.assertTrue(_run(mine_return.return_to_surface_from_mine(ex, state), ex, state))
        self.assertEqual(world.dug_with, [("stone", "stone_pickaxe"), ("diamond_ore", "iron_pickaxe"),
                                          ("stone", "stone_pickaxe")])
        self.assertEqual(world.pick_uses["iron_pickaxe"], 9)

    def test_return_stops_cutting_if_gateway_used_iron_despite_the_request(self):
        world = _ConservationWorld(_step_blocks("stone"), "stone_pickaxe", ignore_tool=True)
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "预期 stone_pickaxe.*iron_pickaxe"):
            drive(mine_return.return_to_surface_from_mine(ex, state), ex, state)
        self.assertEqual(world.requested_tools, ["stone_pickaxe"])
        self.assertEqual(world.blocks[(1, 60, 0)], "stone")

    def test_persistent_table_niche_conserves_iron(self):
        blocks = {
            (x, y, z): "stone"
            for x, z in ((1, 0), (-1, 0), (0, 1), (0, -1))
            for y in range(58, 62)
        }
        blocks.update({(2, 59, 0): "stone", (1, 59, 1): "stone", (1, 59, -1): "stone"})
        world = _ConservationWorld(blocks, "stone_pickaxe", items={"crafting_table": 1})
        ex, state = world.session()
        self.assertEqual(_run(mine_return._place_local_crafting_table(ex, state), ex, state), [1, 59, 0])
        self.assertEqual(world.requested_tools, ["stone_pickaxe"] * 2)
        self.assertEqual(world.pick_uses["iron_pickaxe"], 10)
        self.assertNotIn("equip", ex.acts)


class MineReturnStanceTests(unittest.TestCase):
    def test_reselects_from_the_landing_cell_after_the_first_cut(self):
        old_head = (0, 86, 0)
        old_cuts = ((1, 85, 0), (1, 86, 0))
        new_head = (-5, 82, 0)
        new_cut = (-4, 81, 0)
        blocks = {
            (0, 83, 0): "stone", (1, 84, 0): "stone", old_head: "stone",
            **dict.fromkeys(old_cuts, "stone"),
            (-5, 79, 0): "stone", (-4, 80, 0): "stone", new_head: "stone", new_cut: "stone",
        }

        class SlipWorld(_ReturnWorld):
            slip_on_inventory = False

            def slip(self):
                self.st["pos"] = [-4.5, 80.0, 0.5]

            def inventory(self, timeout=10):
                if self.slip_on_inventory:
                    self.slip_on_inventory = False
                    self.slip()
                return super().inventory(timeout)

        for timing in (None, "after_yield", "during_inventory"):
            with self.subTest(timing=timing):
                world = SlipWorld(blocks, {"stone_pickaxe": 1}, pos=(0.5, 84, 0.5),
                                  held="stone_pickaxe")
                ex, state = world.session()
                climb = mine_return._climb_out_stairs(ex, state, reference_y=90, max_steps=2)
                if timing == "after_yield":
                    climb = _after_first_action(climb, world.slip)
                elif timing == "during_inventory":
                    climb = _after_first_action(climb, lambda: setattr(world, "slip_on_inventory", True))
                self.assertTrue(_run(climb, ex, state))
                cuts = [tuple(args["pos"]) for op, args in world.calls if op == "dig"]
                if timing is not None:
                    self.assertEqual(cuts, [old_head, new_head, new_cut])
                    self.assertEqual(world.st["pos"], [-3.5, 81.0, 0.5])
                    self.assertTrue(all(world.blocks[pos] == "stone" for pos in old_cuts))
                else:
                    self.assertEqual(cuts, [old_head, *old_cuts])
                    self.assertEqual(world.st["pos"], [1.5, 85.0, 0.5])

    def test_same_cell_with_new_eye_position_switches_to_visible_edge(self):
        east_cut = (1, 60, 0)
        west_cut = (-1, 60, 0)
        blocks = {**_step_blocks("stone"), (0, 64, 0): "stone", (-1, 59, 0): "stone", west_cut: "stone"}
        world = _ReturnWorld(blocks, {"stone_pickaxe": 1}, held="stone_pickaxe")
        ex, state = world.session()
        # Prefer the east trail before its lower cut is occluded by the upper block.
        climb = mine_return._climb_out_stairs(
            ex, state, max_steps=2, trail=[(1.5, 60, 0.5), (0.5, 59, 0.5)],
        )
        self.assertTrue(_run(_after_first_action(
            climb, lambda: world.st.update(pos=[0.99, 59.5, 0.5]),
        ), ex, state))
        self.assertEqual([tuple(a["pos"]) for op, a in world.calls if op == "dig"], [(0, 61, 0), west_cut])
        self.assertEqual(world.blocks[east_cut], "stone")
        self.assertEqual(world.st["pos"], [-0.5, 60.0, 0.5])

    def test_does_not_cut_after_equip_while_airborne_or_after_a_world_scope_change(self):
        for change in (
            {"on_ground": False},
            {"dimension": "the_nether"},
            {"last_death": {"t": 1791881333488}},
        ):
            with self.subTest(change=change):
                world = _ReturnWorld(_step_blocks("stone"), {"stone_pickaxe": 1})
                world.st["dimension"] = "overworld"
                ex, state = world.session()
                climb = mine_return._climb_out_stairs(ex, state, max_steps=2)
                self.assertFalse(_run(_after_first_action(climb, lambda: world.st.update(change)), ex, state))
                self.assertEqual(ex.acts, ["equip"])
