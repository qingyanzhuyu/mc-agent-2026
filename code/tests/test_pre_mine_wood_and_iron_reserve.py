"""Dispatch regressions for the first shaft and iron pickaxe."""
from dataclasses import replace
from functools import partial
import unittest
from unittest.mock import Mock, patch

from mcagent.client import ApiError
from mcagent.loop import starter_skills
from mcagent.loop.goals import GOAL_MAP
from mcagent.loop.policy import CampaignPlanner, RulePlanner
from mcagent.loop.reserve import ReservationBook, bind_reservation_book, check_craft_pick_reserve
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import base, make
from mcagent.skills.base import rec
from mcagent.skills.furnace_lease import lease_book_for
from mcagent.skills.mine_return import mine_exit_recovery_active, observe_pre_mine_surface, remember_mine_exit_block
from mcagent.skills.reach import settle_dry_landing
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for
from tests.test_gather_wood_scan_cache import StairWoodWorld
from tests.test_loop_soak import RichGridWorld
from tests.test_starter_sightline import SightlineSkillWorld


_IRON_TOOLS = "minecraft:story/iron_tools"


def ledger(goal):
    return (replace(GOAL_MAP[goal], prereq_goals=()),)


class PreMineWoodTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(base._COOLDOWN, clear=True))

    def state(self, *, items=None, blocks=None, **status):
        world = GridWorld(blocks=blocks, items={"stone_pickaxe": 1, "cooked_beef": 6, **(items or {})})
        world.st.update({"is_day": True, "dimension": "overworld", "pos": [0.5, 58, 0.5], **status})
        return world.session()

    def planner(self, ex, goal="smelt_iron", *, strategy="legacy", **kwargs):
        return CampaignPlanner(
            strategy=strategy, ledger=ledger(goal), mine_surface_observer=partial(observe_pre_mine_surface, ex), **kwargs,
        )

    def test_provisions_before_wooden_pick_opens_first_shaft(self):
        ex, state = self.state(pos=[0.5, 105, 0.5], items={
            "stone_pickaxe": 0, "wooden_pickaxe": 1, "oak_planks": 3, "stick": 2,
        })
        world = ex.client
        planner = self.planner(ex, "mine_stone", strategy="rule")
        for count in (4, 4, 2):
            wood = planner.select(state, []).skill
            self.assertEqual((wood.name, wood.args["count"]), ("gather_wood", count))
            world.items["oak_log"] = world.items.get("oak_log", 0) + count
            state.set_inventory(world.inventory())
            planner.record_skill_outcome(wood.name, ok=True, elapsed_s=45)
        self.assertEqual(planner.select(state, []).skill.name, "mine_stone")

    def test_deep_iron_mining_waits_for_ten_equivalent_logs(self):
        ex, state = self.state(items={"iron_pickaxe": 1, "oak_log": 4, "birch_planks": 19, "stick": 15})
        inv = ex.client.inventory()
        next(row for row in inv["items"] if row["name"] == "iron_pickaxe")["durability"] = [230, 250]
        state.set_inventory(inv)
        planner = self.planner(ex)
        wood = planner.select(state, []).skill
        self.assertEqual((wood.name, wood.args["count"]), ("gather_wood", 1))
        next(row for row in inv["items"] if row["name"] == "oak_log")["count"] = 5
        state.set_inventory(inv)
        planner.record_skill_outcome(wood.name, ok=True)
        self.assertEqual(planner.select(state, []).skill.name, "smelt_iron")

    def test_diamond_departure_provisions_portable_table_without_spending_wood_reserve(self):
        class ProvisionWorld(RichGridWorld):
            def inventory(self, timeout=10):
                inv = super().inventory(timeout)
                next(row for row in inv["items"] if row["name"] == "iron_pickaxe")["durability"] = [230, 250]
                return inv

        for supply in ({"oak_log": 4}, {"oak_planks": 16}):
            with self.subTest(supply=supply):
                world = ProvisionWorld(pos=(0.5, 68, 0.5), items={"iron_pickaxe": 1, **supply},
                                       blocks={(0, 67, 0): "stone", (1, 68, 0): "crafting_table"})
                world.st.update(is_day=True, dimension="overworld")
                ex, state = world.session()
                planner = self.planner(ex, "mine_diamond", target_goal="mine_diamond")

                wood = planner.select(state, []).skill
                missing = 1 if "oak_log" in supply else 4
                self.assertEqual((wood.name, wood.args["count"]), ("gather_wood", missing))
                world.items["oak_log"] = world.items.get("oak_log", 0) + missing
                state.set_inventory(world.inventory())
                planner.record_skill_outcome(wood.name, ok=True)
                table = planner.select(state, []).skill
                self.assertEqual((table.name, table.args["item"]), ("craft_gear", "crafting_table"))
                drive(table, ex, state)
                self.assertEqual(state.count("crafting_table"), 1)
                self.assertEqual(4 * state.count("oak_log") + state.count("oak_planks"), 16 + 4 * missing - 4)
                self.assertNotIn("place", ex.acts)
                self.assertEqual(planner.select(state, []).skill.name, "mine_diamond")

    def test_collect_only_retains_ready_furnace_pickup(self):
        ex, state = self.state()
        lease_book_for(state).register_lease(
            (2, 58, 0), input_item="raw_iron", count=3, ready_at=0.0, consumer="smelt_iron",
        )
        skill = self.planner(ex).select(state, []).skill
        self.assertEqual(skill.name, "smelt_iron")
        self.assertTrue(skill.args["collect_only"])

    def test_environment_block_keeps_mining_dispatch(self):
        ex, state = self.state()
        planner = self.planner(ex)
        wood = planner.select(state, []).skill
        self.assertEqual(wood.name, "gather_wood")
        planner.record_environment_block(wood, EnvBlocked(
            "无附近原木", missing_predicate="wood_source", searched_volume="nearby", wake_on="chunk_moved",
        ), state)
        self.assertEqual(planner.select(state, []).skill.name, "smelt_iron")

    def test_high_shaft_is_not_surface_but_its_entrance_is(self):
        ex, state = self.state(pos=[5.7, 100, 0.5])
        world = ex.client
        memo = memo_for(state)
        memo.set_mine_shaft((0, 105, 0), lowest_y=100, lowest_pos=(5, 100, 0))
        planner = self.planner(ex)
        with patch.object(world, "get_block", wraps=world.get_block) as observe:
            self.assertEqual(planner.select(state, []).skill.name, "smelt_iron")
            observe.assert_not_called()
        world.st["pos"] = [0.5, 105, 0.5]
        state.set_status(world.status())
        self.assertEqual(planner.select(state, []).skill.name, "gather_wood")

    def test_unrecorded_high_mine_keeps_iron_plan_but_overhang_still_provisions(self):
        for y, logs in ((69, 4), (68, 8)):
            for broad_roof in (False, True):
                with self.subTest(y=y, logs=logs, broad_roof=broad_roof):
                    roof = {(0, y + 3, 0): "stone", (2, y + 3, 0): "stone"}
                    if broad_roof:
                        roof.update({(-2, y + 3, 0): "andesite", (0, y + 3, 2): "stone", (0, y + 3, -2): "stone"})
                    ex, state = self.state(pos=[0.5, y, 0.5], items={"oak_log": logs}, blocks=roof)
                    choice = self.planner(ex).select(state, [])
                    if broad_roof:
                        self.assertEqual(choice.skill.name, "smelt_iron", choice.reason)
                    else:
                        self.assertEqual((choice.skill.name, choice.skill.args["count"]),
                                         ("gather_wood", min(4, 10 - logs)))

    def test_unloaded_roof_is_not_surface_confirmation(self):
        ex, state = self.state(pos=[0.5, 69, 0.5], items={"oak_log": 8})
        planner = self.planner(ex)
        with patch.object(ex.client, "get_block", side_effect=ApiError("not_loaded", "区块未加载")):
            self.assertEqual(planner.select(state, []).skill.name, "smelt_iron")
        self.assertEqual(planner.select(state, []).skill.name, "gather_wood")

    def test_incomplete_scout_ascent_applies_only_at_its_landing_and_world_scope(self):
        for leave in ("stance", "dimension"):
            with self.subTest(leave=leave):
                roof = {(dx, 70, dz): "stone" for dx, dz in ((0, 0), (2, 0), (-2, 0), (0, 2), (0, -2))}
                ex, state = self.state(pos=[0.5, 68, 0.5], items={"oak_log": 8}, blocks=roof)
                landing = [0.5, 69, 0.5]

                def partial_ascent(ex, state, **kwargs):
                    yield rec("move_to", ex.move_to(pos=landing), pos=landing)
                    return False

                def no_further_ascent(ex, state, cur):
                    yield from ()
                    return False, cur

                with (
                    patch.object(starter_skills, "return_to_surface_from_mine", partial_ascent),
                    patch.object(starter_skills, "_run_nav_recovery", no_further_ascent),
                    self.assertRaisesRegex(Replan, "地下矿道已抬升但尚未返表"),
                ):
                    drive(make("scout_island", {}), ex, state)

                planner = self.planner(ex)
                with patch.object(ex.client, "get_block", wraps=ex.client.get_block) as observe:
                    self.assertEqual(planner.select(state, []).skill.name, "smelt_iron")
                    observe.assert_not_called()
                if leave == "stance":
                    ex.client.st["pos"] = [1.5, 69, 0.5]
                else:
                    state.set_status({**ex.client.status(), "dimension": "the_nether"})
                state.set_status(ex.client.status())
                self.assertEqual(planner.select(state, []).skill.name, "gather_wood")

    def test_transient_path_failure_retries_wood_without_releasing_mining(self):
        ex, state = self.state(pos=[0.5, 105, 0.5])
        planner = self.planner(ex, strategy="rule")
        failures = ["gather_wood: path_not_found"]
        with patch.object(base.time, "time", return_value=1000.0) as clock:
            for seconds in (20, 20, 60):  # Engine's ordinary cooldown, then its path streak escalation.
                wood = planner.select(state, failures).skill
                self.assertEqual(wood.name, "gather_wood")
                wood.mark_failed(cooldown_s=seconds)
                planner.record_skill_outcome(wood.name, ok=False, elapsed_s=5)
                waiting = planner.select(state, failures)
                self.assertIsNone(waiting.skill)
                self.assertFalse(waiting.cooldown_blocked, "waiting for wood must not abandon the mining goal")
                clock.return_value += 30.0
            self.assertEqual(planner.select(state, failures).skill.name, "gather_wood")

    def test_exhausted_wood_routes_allow_mining_until_regional_move(self):
        trees = [(8, 109, 0), (12, 110, 0)]
        world = StairWoodWorld(trees)
        world.blocks[(1, 107, 0)] = "lava"  # The sole supported upper exit isn't safe.
        world.items.update(stone_pickaxe=1, cooked_beef=6, oak_log=9)
        world.st["is_day"] = True
        ex, state = world.session()
        planner = self.planner(ex, "mine_stone", strategy="rule")

        wood = planner.select(state, []).skill
        self.assertEqual((wood.name, wood.args["count"]), ("gather_wood", 1))
        with self.assertRaises(EnvBlocked) as caught:
            drive(wood, ex, state)
        planner.record_environment_block(wood, caught.exception, state)
        self.assertEqual(planner.select(state, []).skill.name, "mine_stone")
        self.assertEqual(state.count("oak_log"), 9)
        self.assertNotIn("control", ex.acts)

        # An unchanged stance stays blocked past all ordinary failure cooldowns.
        with patch.object(base.time, "time", return_value=base.time.time() + 180.0):
            self.assertEqual(planner.select(state, []).skill.name, "mine_stone")
        for z, expected in ((1.5, "mine_stone"), (24.5, "gather_wood")):
            world.st["pos"] = [0.5, 107.0, z]
            state.set_status(world.status())
            self.assertEqual(planner.select(state, []).skill.name, expected)

    def test_wood_approaches_log_outside_bridge_dig_reach(self):
        origin, log = (0.1, 104.0, 0.7), (-1, 106, 5)  # Outside the 4.2-block eye reach.
        world = SightlineSkillWorld(
            pos=origin, blocks={log: "oak_log", (0, 103, 1): "dirt"},
            stuck_moves={log: (0.1, 104.0, 2.7)},
        )
        ex, state = world.session()

        steps = drive(make("gather_wood", {"count": 1}), ex, state)

        self.assertEqual([s["op"] for s in steps], ["move_to", "dig"])
        self.assertEqual(state.count("oak_log"), 1)

    def test_wood_dig_stall_does_not_prevent_trying_another_trunk(self):
        stalled, reachable = (2, 104, 0), (0, 104, 3)
        world = SightlineSkillWorld(
            pos=(0.1, 104.0, 0.7), blocks={stalled: "oak_log", reachable: "oak_log"},
        )
        dig = world.dig

        def dig_at_wood(pos, **kwargs):
            if tuple(pos) == stalled:
                raise ApiError("stalled", "Stuck for 8s without movement progress", {"pos": world.st["pos"]})
            return dig(pos, **kwargs)

        ex, state = world.session()
        with patch.object(world, "dig", side_effect=dig_at_wood):
            steps = drive(make("gather_wood", {"count": 1}), ex, state)

        self.assertEqual([(tuple(s["pos"]), s.get("error_code")) for s in steps],
                         [(stalled, "stalled"), (reachable, None)])
        self.assertEqual(state.count("oak_log"), 1)

    def test_stationary_wood_stall_or_short_approach_releases_mining(self):
        origin = (0.1, 104.0, 0.7)
        cases = (
            ((-1, 106, 5), {}, "move_to", True),
            ((2, 104, 0), {(1, 104, 0): "stone", (1, 105, 0): "stone"}, "move_to", False),
            ((2, 104, 0), {}, "dig", False),
        )
        for log, wall, expected_action, regional in cases:
            with self.subTest(log=log, wall=bool(wall), action=expected_action, regional=regional):
                world = SightlineSkillWorld(
                    pos=origin, blocks={log: "oak_log", **wall}, stuck_moves={log: origin},
                    items={"stone_pickaxe": 1, "cooked_beef": 6, "oak_log": 1},
                )
                world.st.update(is_day=True, dimension="overworld")
                ex, state = world.session()
                planner = self.planner(ex, "mine_stone", strategy="rule")
                wood = planner.select(state, []).skill
                self.assertEqual(wood.name, "gather_wood")

                with patch.object(world, "dig", side_effect=ApiError("stalled", "no progress")):
                    with self.assertRaises(EnvBlocked) as caught:
                        drive(wood, ex, state)
                self.assertEqual(ex.acts, [expected_action])
                self.assertEqual(caught.exception.missing_predicate, "reachable_log_route")
                planner.record_environment_block(wood, caught.exception, state)

                with patch.object(base.time, "time", return_value=base.time.time() + 180.0):
                    self.assertEqual(planner.select(state, []).skill.name, "mine_stone")
                world.st["pos"] = [0.1, 104.0, 1.7]  # Same chunk, different stance.
                state.set_status(world.status())
                expected = "mine_stone" if regional else "gather_wood"
                self.assertEqual(planner.select(state, []).skill.name, expected)
                if regional:
                    world.st["pos"] = [0.1, 104.0, 25.7]
                    state.set_status(world.status())
                    self.assertEqual(planner.select(state, []).skill.name, "gather_wood")

    def test_wood_watchdog_stop_uses_landed_stance_to_release_mining(self):
        origin = (0.3, 100.0, 0.8)
        trees = ((7, 102, 0), (13, 102, 0))
        blocks = {(0, 99, 0): "grass_block", (0, 99, 1): "grass_block"}
        for x, y, z in trees:
            blocks[x, y, z] = "oak_log"
            blocks[x, y - 1, z] = "dirt"
        for landing in (origin, (0.3, 100.0, 1.8), None):
            with self.subTest(landing=landing):
                world = SightlineSkillWorld(
                    pos=origin, blocks=blocks, items={"oak_log": 8, "stone_pickaxe": 1, "cooked_beef": 6},
                )
                world.st.update(is_day=True, dimension="overworld")
                ex, state = world.session()
                planner = self.planner(ex, "mine_stone", strategy="rule")
                wood = planner.select(state, []).skill
                self.assertEqual((wood.name, wood.args["count"]), ("gather_wood", 2))

                def watchdog_stop(*args, **kwargs):
                    # The stop response and immediate status still show the last hop.
                    world.st.update(pos=[origin[0], origin[1] + 0.4, origin[2]], on_ground=False)
                    raise ApiError("stalled", "stalled_early", {"pos": world.st["pos"]})

                def tick(_):
                    if landing is not None:
                        world.st.update(pos=list(landing), on_ground=True)

                with (
                    patch.object(world, "move_to", side_effect=watchdog_stop),
                    patch.object(starter_skills, "settle_dry_landing", partial(settle_dry_landing, sleep_fn=tick)),
                ):
                    if landing is None:
                        with self.assertRaisesRegex(Replan, "stalled_early"):
                            drive(wood, ex, state)
                    elif landing != origin:
                        with self.assertRaises(EnvBlocked) as caught:
                            drive(wood, ex, state)
                        self.assertEqual(caught.exception.missing_predicate, "reachable_log_route")
                    else:
                        with self.assertRaises(EnvBlocked) as caught:
                            drive(wood, ex, state)
                        self.assertEqual(caught.exception.missing_predicate, "reachable_log_route")
                        planner.record_environment_block(wood, caught.exception, state)
                        self.assertEqual(planner.select(state, []).skill.name, "mine_stone")
                        world.st.update(pos=[0.3, 100.0, 1.8])
                        state.set_status(world.status())
                        self.assertEqual(planner.select(state, []).skill.name, "gather_wood")
                self.assertEqual(ex.acts, ["move_to", "move_to"])

    def test_exempts_non_surface_non_day_unsafe_and_targeted_mining(self):
        for status, target in (
            ({"pos": [0.5, 57.9, 0.5]}, None),
            ({"is_day": False}, None),
            ({"nearest_hostile": {"name": "zombie", "dist": 11.9}}, None),
            ({"dimension": "the_nether"}, None),
            ({}, "smelt_iron"),
        ):
            with self.subTest(status=status, target=target):
                ex, state = self.state(items={"furnace": 1} if status.get("is_day") is False else None, **status)
                planner = self.planner(ex, target_goal=target)
                if status.get("is_day") is False:
                    memo_for(state).set_mine_shaft((-6, 64, 0), lowest_y=58, lowest_pos=(0, 58, 0), heading=(1, 0))
                self.assertEqual(planner.select(state, []).skill.name, "smelt_iron")


class IronReserveTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(base._COOLDOWN, clear=True))

    def state(self, iron, *, hp=20, night=False, y=64, had_iron_pick=False, pick_uses=None, **items):
        if pick_uses is not None:
            items["iron_pickaxe"] = 1
        world = GridWorld(pos=(0.5, y, 0.5), items={"iron_ingot": iron, "cooked_beef": 6, **items})
        world.st.update(health=hp, is_day=not night, dimension="overworld")
        state = world.session()[1]
        if had_iron_pick:
            state.completed_advancements.add(_IRON_TOOLS)
        if pick_uses is not None:
            inv = state.inventory
            state.set_inventory({**inv, "items": [
                {**row, "durability": [pick_uses, 250]} if row["name"] == "iron_pickaxe" else row
                for row in inv["items"]
            ]})
        return state

    def assert_stick_craft_allowed(self, state, item, allowed):
        book = ReservationBook()
        bind_reservation_book(state, book)
        self.assertIs(book.can_reserve_plan(
            state, "craft", (("stick", 2, "consume"),), craft_item=item,
        ), allowed)
        if allowed:
            check_craft_pick_reserve(state, item, 1, None)
        else:
            with self.assertRaisesRegex(Replan, f"合成 {item} 不能动用首把铁镐预留的 stick"):
                check_craft_pick_reserve(state, item, 1, None)

    def test_cheap_pick_can_spend_sticks_when_wood_replaces_them(self):
        for item, wood, allowed in (
            ("stone_pickaxe", {"oak_planks": 4}, True),
            ("stone_pickaxe", {"oak_log": 1}, True),
            ("stone_pickaxe", {"oak_planks": 1, "birch_planks": 1}, False),
            ("copper_pickaxe", {"warped_stem": 1}, True),
            ("wooden_pickaxe", {"oak_planks": 5}, True),
            ("wooden_pickaxe", {"oak_planks": 4}, False),
        ):
            with self.subTest(item=item, wood=wood):
                state = self.state(3, stick=2, cobblestone=3, copper_ingot=3, **wood)
                self.assertFalse(mine_exit_recovery_active(state))
                self.assert_stick_craft_allowed(state, item, allowed)

    def test_surface_recipes_cannot_spend_the_first_pick_sticks_without_surplus(self):
        for item, wood in (("stone_pickaxe", {}), ("wooden_pickaxe", {"oak_planks": 3}), ("stone_axe", {})):
            for sticks in (2, 4):
                with self.subTest(item=item, sticks=sticks):
                    state = self.state(3, stick=sticks, cobblestone=3, **wood)
                    self.assert_stick_craft_allowed(state, item, sticks == 4)

    def test_first_iron_tier_pick_releases_sticks_even_for_non_pick_recipes(self):
        for pick, uses, maximum, item in (
            ("iron_pickaxe", 100, 250, "stone_pickaxe"),
            ("diamond_pickaxe", 100, 1561, "copper_pickaxe"),
            ("iron_pickaxe", 99, 250, "stone_pickaxe"),
            ("iron_pickaxe", 99, 250, "stone_axe"),
        ):
            with self.subTest(pick=pick, uses=uses, item=item):
                state = self.state(3, stick=2, cobblestone=3, copper_ingot=3, **{pick: 1})
                inv = state.inventory
                state.set_inventory({**inv, "items": [
                    {**row, "durability": [uses, maximum]} if row["name"] == pick else row
                    for row in inv["items"]
                ]})
                self.assert_stick_craft_allowed(state, item, True)

    def test_mine_exit_recovery_can_spend_last_sticks_on_a_pick(self):
        for item in ("stone_pickaxe", "copper_pickaxe"):
            with self.subTest(item=item):
                state = self.state(3, y=40, stick=2, cobblestone=3, copper_ingot=3)
                remember_mine_exit_block(state)
                self.assertTrue(mine_exit_recovery_active(state))
                self.assert_stick_craft_allowed(state, item, True)

    def test_sticks_reserved_by_another_consumer_cannot_refill_pick_floor(self):
        state = self.state(3, stick=4, cobblestone=3)
        book = ReservationBook()
        sticks = (("stick", 2, "consume"),)
        self.assertTrue(book.reserve_plan(state, "other", sticks))
        self.assertFalse(book.can_reserve_plan(state, "craft", sticks, craft_item="stone_pickaxe"))

    def test_missing_sticks_use_surface_wood_or_shelter_but_allow_boots_at_the_mine(self):
        planner = RulePlanner()
        surface = self.state(4, stone_pickaxe=1)
        wood = planner.choose_proactive_survival(surface).skill
        self.assertEqual((wood.name, wood.args["night_start"]), ("gather_wood", False))
        night_surface = self.state(4, night=True, stone_pickaxe=1)
        self.assertEqual(planner.choose_proactive_survival(night_surface).skill.name, "night_shelter")
        for iron in (4, 7):
            with self.subTest(iron=iron):
                underground = self.state(iron, night=True, y=40, stone_pickaxe=1, furnace=1, crafting_table=1)
                memo_for(underground).set_mine_shaft(
                    (-24, 64, 0), lowest_y=40, lowest_pos=(0, 40, 0), heading=(1, 0),
                )
                boots = planner.choose_proactive_survival(underground).skill
                self.assertEqual((boots.name, boots.args["item"]), ("craft_iron_gear", "iron_boots"))

        with_wood = self.state(7, night=True, y=40, stone_pickaxe=1, oak_log=1, crafting_table=1)
        memo_for(with_wood).set_mine_shaft((-24, 64, 0), lowest_y=40, lowest_pos=(0, 40, 0), heading=(1, 0))
        pick = planner.choose_proactive_survival(with_wood).skill
        self.assertEqual((pick.name, pick.args["item"]), ("craft_iron_gear", "iron_pickaxe"))

    def test_armor_waits_for_a_lost_pick_or_preserves_worn_pick_reserve_and_kit(self):
        for item, cost in (("iron_boots", 4), ("iron_helmet", 5), ("iron_leggings", 7),
                           ("iron_chestplate", 8)):
            with self.subTest(item=item):
                planner = CampaignPlanner(strategy="legacy", mode="focus", focus_skill="craft_iron_gear",
                                          focus_args={"item": item})
                for uses, buckets, shield, surplus, allowed in (
                    (None, 0, 0, 0, False), (None, 0, 0, 2, False), (None, 0, 0, 3, False),
                    (62, 0, 0, 0, False), (62, 0, 0, 2, False), (62, 0, 0, 3, True),
                    (63, 0, 1, 3, False), (63, 1, 1, 3, False),
                    (63, 2, 0, 3, False), (63, 2, 1, 0, True),
                ):
                    with self.subTest(uses=uses, buckets=buckets, shield=shield, surplus=surplus):
                        state = self.state(cost + surplus, bucket=buckets, shield=shield, crafting_table=1,
                                           had_iron_pick=True, pick_uses=uses)
                        skill = planner.select(state, []).skill
                        first_helmet = item == "iron_helmet" and uses is not None and uses >= 63
                        self.assertEqual(skill.args["item"] if skill else None, item if allowed or first_helmet else None)

    def test_shield_spends_only_surplus_even_at_low_health(self):
        for iron, hp, expected in ((1, 20, None), (3, 12, None), (3, 11, None), (4, 20, "shield")):
            with self.subTest(iron=iron, hp=hp):
                state = self.state(iron, hp=hp, oak_planks=6, crafting_table=1, had_iron_pick=True)
                planner = RulePlanner()
                shield, _, _ = planner._diagnose_skill("craft_iron_gear", {"item": "shield"}, state)
                self.assertEqual(shield.args["item"] if shield else None, expected)
                self.assertIsNone(planner._diagnose_skill("craft_iron_gear", {"item": "bucket"}, state)[0])

    def test_sync_skill_llm_falls_back_to_sticks_instead_of_spending_reserved_iron(self):
        planner = CampaignPlanner(strategy="rule", use_llm=True, llm=Mock(stats={}),
                                  ledger=ledger("iron_tools"), target_goal="iron_tools")
        boots = make("craft_iron_gear", {"item": "iron_boots"})
        with patch("mcagent.planner.skill_choice.choose", return_value=(boots, [], 1)) as choose:
            choice = planner.select(self.state(4, oak_planks=2, had_iron_pick=True), [])
        choose.assert_called_once()
        self.assertEqual((choice.skill.name, choice.skill.args["item"]), ("craft_gear", "stick"))

    def test_async_skill_fallback_rechecks_iron_surplus_at_dispatch(self):
        boots = make("craft_iron_gear", {"item": "iron_boots"})
        planner = CampaignPlanner(strategy="llm", llm=Mock(stats={}), ledger=(),
                                  registry={boots.name: type(boots)})
        result = {
            "status": "ready", "meta": {"kind": "skill_fallback", "recovery_context": None},
            "value": {"choice": {"skill": boots.name, "args": {"item": "iron_boots"}}, "rejected_cooldowns": []},
        }
        with (patch.object(planner.scheduler, "poll_detailed", return_value=result),
              patch("mcagent.loop.strategy.dispatch_async_skill_fallback")):
            self.assertIsNone(planner.select(self.state(6, had_iron_pick=True), []).skill)
            self.assertIsNone(planner.select(self.state(7, had_iron_pick=True), []).skill)
            self.assertIsNone(planner.select(self.state(6, had_iron_pick=True, pick_uses=62), []).skill)
            choice = planner.select(self.state(7, had_iron_pick=True, pick_uses=62), [])
        self.assertEqual((choice.skill.name, choice.skill.args["item"]), ("craft_iron_gear", "iron_boots"))
