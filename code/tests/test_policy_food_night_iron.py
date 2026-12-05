"""Offline regressions for first-iron food gating and night gear priorities."""
import time
import unittest
from unittest.mock import patch

from mcagent.loop.bed_dispatch import SleepWait, _MAX_SLEEP_WAIT_S
from mcagent.loop.engine import LoopConfig, MainLoop
from mcagent.loop.goals import FIRST_IRON_GOALS, GOALS, GOAL_MAP, GOAL_STAGES
from mcagent.loop.policy import CampaignPlanner, PlanDecision, RulePlanner
from mcagent.loop.routine_explore import ROUTINE_EXPLORE_WAKE
from mcagent.planner.objective import Objective
from mcagent.planner.skill_choice import validate_choice
from mcagent.runtime import EnvBlocked
from mcagent.skills import REGISTRY, base, make
from mcagent.skills.furnace_lease import lease_book_for
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.survival_farm import PlantSeed
from mcagent.skills.survival_food import GatherFood
from mcagent.skills.surface_return import remember_underground
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.world_memo import memo_for
from test_day1_wool_bed import WoolWorld
from test_sprint1_survival_food import FoodWorld


class FoodAndNightIronTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(base._COOLDOWN, clear=True))
        self.now = 0.0
        self.planner = CampaignPlanner(strategy="legacy", clock=lambda: self.now)

    def ready_stone_world(self, **stock):
        world = GridWorld(items={
            "stone_pickaxe": 1, "stone_axe": 1, "stone_sword": 1, "furnace": 1,
            "crafting_table": 1, "oak_log": 10, "stick": 5, "cobblestone": 3, **stock,
        })
        world.st.update(is_day=True, dimension="overworld")
        return world

    def assert_dispatch(self, decision, name, **args):
        self.assertIsNotNone(decision.skill, decision.reason)
        self.assertEqual(decision.skill.name, name, decision.reason)
        for key, value in args.items():
            self.assertEqual(decision.skill.args[key], value, decision.reason)

    @staticmethod
    def update_durable_iron_pick_inventory(world, state):
        inv = world.inventory()
        next(item for item in inv["items"] if item["name"] == "iron_pickaxe")["durability"] = [250, 250]
        state.set_inventory(inv)

    def test_sleep_wait_expires_without_rearming_until_status_clears(self):
        world = FoodWorld(blocks={(1, 64, 0): "white_bed"}, items={"bread": 1},
                          is_day=False, time_of_day=14000, is_sleeping=True, food=8)
        _, state = world.session()
        rules = RulePlanner(clock=lambda: self.now, station_client=world)
        self.assertEqual(rules.choose(state).reason, "已入睡，等服务端唤醒")
        self.now = 19.9
        self.assertEqual(rules.choose(state).reason, "已入睡，等服务端唤醒")
        self.now = 20
        self.assert_dispatch(rules.choose(state), "eat_food")
        self.now = 150
        self.assert_dispatch(rules.choose(state), "eat_food")
        state.set_status({**world.status(), "is_sleeping": False})
        self.assert_dispatch(rules.choose(state), "eat_food")
        state.set_status(world.status())
        self.assertEqual(rules.choose(state).reason, "已入睡，等服务端唤醒")

    def test_sleep_wait_rejects_true_flag_without_nearby_bed_or_after_dawn(self):
        for tick, beds in (
            (14000, {}),
            (14000, {(5, 64, 0): "white_bed"}),
            (1000, {(1, 64, 0): "white_bed"}),
        ):
            with self.subTest(tick=tick, beds=beds):
                world = FoodWorld(blocks=beds, items={"bread": 1, "white_bed": 1}, food=8,
                                  is_day=tick == 1000, time_of_day=tick, is_sleeping=True)
                _, state = world.session()
                self.assert_dispatch(RulePlanner(station_client=world).choose(state), "eat_food")

    def test_sleep_wait_rejects_cumulative_two_block_displacement_even_near_bed(self):
        world = FoodWorld(blocks={(1, 64, 0): "white_bed"}, items={"bread": 1},
                          is_day=False, time_of_day=14000, is_sleeping=True, food=8)
        _, state = world.session()
        rules = RulePlanner(clock=lambda: self.now, station_client=world)
        self.assertEqual(rules.choose(state).reason, "已入睡，等服务端唤醒")
        for x in (1.0, 2.0):
            world.st["pos"][0] = x
            state.set_status(world.status())
            self.assertEqual(rules.choose(state).reason, "已入睡，等服务端唤醒")
        for x in (2.5, 0.5):
            world.st["pos"][0] = x
            state.set_status(world.status())
            self.assert_dispatch(rules.choose(state), "eat_food")

    def test_live_sleep_event_prevents_shelter_dispatch_until_wake(self):
        world = FoodWorld(is_day=False, time_of_day=16000, is_sleeping=False, health=13)
        _, state = world.session()
        rules = RulePlanner(registry={"night_shelter": REGISTRY["night_shelter"]}, station_client=world,
                            clock=lambda: self.now)
        self.assert_dispatch(rules.choose(state), "night_shelter")
        state.drain(world)
        world.st["is_sleeping"] = True  # No nearby bed: the reported position may have drifted.
        state.set_status(world.status())
        with patch.object(world, "events", return_value={"events": [{"type": "sleep", "seq": 1}], "last_seq": 1}):
            state.drain(world)
        for self.now in (0, _MAX_SLEEP_WAIT_S - 0.1):
            decision = rules.choose(state)
            self.assertIsNone(decision.skill, decision.reason)
            self.assertEqual(decision.reason, "已入睡，等服务端唤醒")

        # The newer wake event invalidates the sleep evidence even if status still lags.
        with patch.object(world, "events", return_value={"events": [{"type": "wake", "seq": 2}], "last_seq": 2}):
            state.drain(world)
        self.assert_dispatch(rules.choose(state), "night_shelter")

    def test_live_sleep_event_cannot_extend_wait_past_deadline(self):
        world = FoodWorld(is_day=False, time_of_day=16000, is_sleeping=True, health=13)
        _, state = world.session()
        state.drain(world)
        with patch.object(world, "events", return_value={"events": [{"type": "sleep", "seq": 1}], "last_seq": 1}):
            state.drain(world)
        wait = SleepWait(lambda: self.now)
        wait.observe(state, state.st)
        self.assertTrue(wait.waiting(state.st, world))
        for self.now in (_MAX_SLEEP_WAIT_S, 310.0):
            wait.observe(state, state.st)
            self.assertTrue(state.has_live_sleep_event())
            self.assertFalse(wait.waiting(state.st, world))

    def test_prior_session_sleep_event_does_not_suspend_new_session(self):
        world = FoodWorld(is_day=False, time_of_day=16000, is_sleeping=True, health=13)
        _, state = world.session()
        rules = RulePlanner(registry={"night_shelter": REGISTRY["night_shelter"]}, station_client=world,
                            clock=lambda: self.now)
        state.drain(world)
        for seq, kind, expected in ((1, "sleep", None), (2, "disconnected", "night_shelter")):
            with patch.object(world, "events", return_value={"events": [{"type": kind, "seq": seq}], "last_seq": seq}):
                state.drain(world)
            selected = rules.choose(state).skill
            self.assertEqual(selected.name if selected else None, expected)

    def test_loop_uses_bed_receipt_to_distinguish_confirmation_from_stale_flag(self):
        class ReceiptWorld(WoolWorld):
            def wait_ready(self, timeout):
                return self.status()

            def interact(self, pos=None, entity_id=None, item=None, **kwargs):
                self.st["is_sleeping"] = True
                if slept:
                    self.slept = True
                return {"slept": slept}

            def find_blocks(self, types=None, radius=16, limit=20, **kwargs):
                if slept and self.slept and types and "white_bed" in types:
                    # A fresh success receipt is sufficient even without a confirming scan.
                    return {"blocks": []}
                return super().find_blocks(types=types, radius=radius, limit=limit, **kwargs)

        for slept in (False, True):
            with self.subTest(slept=slept), patch.dict(base._COOLDOWN, clear=True):
                world = ReceiptWorld(blocks={(2, 64, 0): "white_bed", (3, 64, 0): "white_bed"},
                                     is_day=False, time_of_day=14000)
                ex, state = world.session()
                memo_for(state).record_station("white_bed", (2, 64, 0), dimension="overworld")
                goal = "sleep_in_bed"
                planner = CampaignPlanner(strategy="rule", target_goal=goal, clock=lambda: self.now)
                config = LoopConfig(target_goal=goal, idle_sleep_s=0, max_seconds=5,
                                    enable_monitor=False, enable_mob_relog=False)
                result = MainLoop(world, state, ex, planner, config=config, log=lambda *_: None,
                                  sleep=lambda _: None, clock=lambda: self.now).run()
                self.assertEqual(ex.acts.count("interact"), 1)
                self.assertEqual(result.skills_replan, int(not slept))
                self.assertEqual(result.stop_reason == "idle:已入睡，等服务端唤醒", slept, result.stop_reason)

    def test_proactive_side_work_resumes_as_soon_as_the_first_pick_is_held(self):
        for name, stock, status in (
            ("gather_food", {"stone_sword": 1, "beef": 2, "coal": 1, "furnace": 1},
             {"food": 18, "health": 14}),
            ("build_spawn_shelter", {"cobblestone": 48, "shield": 1}, {}),
            ("survey_island", {"stone_sword": 1, "shield": 1, "cooked_beef": 10}, {}),
            ("gather_wood", {"white_wool": 3}, {}),
        ):
            with self.subTest(name=name):
                rules = RulePlanner(
                    registry={name: REGISTRY[name]}, gate_first_iron=True,
                    include_stages=GOAL_STAGES, recon_initial_delay_s=0,
                )
                rules.completed_advancements.add("minecraft:story/smelt_iron")
                world = GridWorld(items={"stone_pickaxe": 1, **stock})
                world.st.update(is_day=True, dimension="overworld", **status)
                _, state = world.session()
                self.assertIsNone(rules.choose_proactive_survival(state))
                world.items["iron_pickaxe"] = 1
                state.set_inventory(world.inventory())
                self.assert_dispatch(rules.choose(state), name)

    def test_first_pick_keeps_urgent_survival_and_ready_sleep(self):
        for items, status, expected in (
            ({"white_bed": 1}, {"is_day": False, "time_of_day": 12600}, "sleep_in_bed"),
            ({"white_wool": 3, "oak_log": 2}, {"is_day": False, "time_of_day": 12600, "armor_points": 3}, "sleep_in_bed"),
            ({"bread": 1}, {"is_day": True, "food": 8}, "eat_food"),
            ({}, {"is_day": False, "time_of_day": 16000,
                  "nearest_hostile": {"name": "zombie", "dist": 10}}, "night_shelter"),
            ({}, {"is_day": True, "in_lava": True}, "emergency_escape"),
        ):
            with self.subTest(expected=expected, items=items):
                world = GridWorld(items=items)
                world.st.update(dimension="overworld", **status)
                _, state = world.session()
                self.assert_dispatch(RulePlanner(gate_first_iron=True).choose(state), expected)

    def test_first_pick_defers_bed_ingredient_work_even_during_the_sleep_window(self):
        for stock in (
            {"white_wool": 3, "oak_log": 0},
            {"white_wool": 2, "red_wool": 1, "white_dye": 1},
        ):
            with self.subTest(stock=stock):
                world = self.ready_stone_world(shield=1, **stock)
                world.st.update(is_day=False, time_of_day=12600)
                _, state = world.session()
                self.assert_dispatch(RulePlanner(gate_first_iron=True).choose(state), "night_mine_entry")

    def test_food_recovery_threshold_takes_priority_over_first_pick(self):
        for food, hp, name in (
            (18, 14, None),
            (17, 14, "eat_food"),
            (18, 13, "gather_food"),
        ):
            with self.subTest(food=food, hp=hp):
                world = self.ready_stone_world(beef=2, coal=1)
                world.st.update(food=food, health=hp)
                _, state = world.session()
                decision = RulePlanner(gate_first_iron=True).choose_proactive_survival(state)
                if name is None:
                    self.assertIsNone(decision)
                else:
                    self.assert_dispatch(decision, name)

    def test_at_low_water_reserve_does_not_leave_the_main_line_to_forage(self):
        planner = RulePlanner(min_verified="offline")
        world = FoodWorld(items={"cooked_beef": 2, "stone_sword": 1}, food=18, health=13)
        _, state = world.session()

        decision = planner.choose_proactive_survival(state)
        self.assertTrue(decision is None or decision.skill.name != "gather_food")

        world.items.update(cooked_beef=1, cooked_mutton=1, potato=1)  # 15, one point below a day's reserve.
        state.set_inventory(world.inventory())
        self.assertEqual(planner.choose_proactive_survival(state).skill.name, "gather_food")

    def test_known_hay_allows_harvest_without_an_active_food_trip(self):
        class HayWorld(FoodWorld):
            def inventory(self, timeout=10):
                return {**super().inventory(timeout), "empty_slots": 32}

        for threat in (None, {"name": "zombie", "dist": 10}):
            with self.subTest(threat=threat):
                world = HayWorld(items={"bread": 8}, blocks={(2, 64, 0): "hay_block"},
                                 nearest_hostile=threat)
                ex, state = world.session()
                memo_for(state).ingest_find_blocks(world.find_blocks(types=["hay_block"]))
                decision = RulePlanner(min_verified="offline").choose_proactive_survival(state)
                if threat is not None:
                    self.assertTrue(decision is None or decision.skill.name != "gather_food")
                    continue
                drive(decision.skill, ex, state)
                self.assertEqual(state.count("hay_block"), 1)
                self.assertNotIn("attack", ex.acts)
                self.assertNotIn("move_to", ex.acts)

    def test_iron_chunk_block_gets_wide_scout_then_survey_with_same_chunk_backoff(self):
        world = self.ready_stone_world(cooked_beef=2)
        world.st["pos"] = [-9.5, 64, -9.5]
        _, state = world.session()
        planner = CampaignPlanner(clock=lambda: self.now)
        iron = planner.select(state, [])
        self.assert_dispatch(iron, "smelt_iron")
        planner.record_environment_block(
            iron.skill,
            EnvBlocked("矿井入口不可达，需换区块", missing_predicate="reachable_iron_route",
                       searched_volume="nearby", wake_on="chunk_moved"),
            state,
        )
        for x, radius in ((-9.5, 32), (-5.5, 36)):
            world.st["pos"] = [x, 64, -9.5]
            state.set_status(world.status())
            decision = planner.select(state, [])
            self.assert_dispatch(decision, "scout_island", radius=radius)
            self.assertTrue(decision.environment_recovery)
            planner.record_skill_outcome(decision.skill.name, ok=True)
        decision = planner.select(state, [])
        self.assert_dispatch(decision, "survey_island", sectors=2, radius=48)
        self.assertTrue(decision.environment_recovery)
        planner.record_skill_outcome(decision.skill.name, ok=True)

        waiting = planner.select(state, [])
        self.assertIsNone(waiting.skill, waiting.reason)
        self.assertFalse(waiting.cooldown_blocked)  # Relocation backoff is not a goal cooldown.
        self.assertEqual(waiting.cooldown_remaining_s, 30)
        self.now += 29
        waiting = planner.select(state, [])
        self.assertIsNone(waiting.skill, waiting.reason)
        self.assertEqual(waiting.cooldown_remaining_s, 1)
        self.assertFalse(waiting.env_stalled)
        self.now += 1
        self.assertTrue(planner.select(state, []).env_stalled)

        # The failure also requires 24 blocks of displacement from the original position.
        world.st["pos"] = [15.5, 64, -9.5]
        state.set_status(world.status())
        self.assert_dispatch(planner.select(state, []), "smelt_iron")

    def test_first_iron_combined_wake_uses_relocation_scope(self):
        for predicate, regional in (
            ("reachable_iron_route", True),
            ("exposed_iron", True),
            ("station_ready:furnace", False),
        ):
            with self.subTest(predicate=predicate):
                _, state = self.ready_stone_world().session()
                rules = RulePlanner(gate_first_iron=True, clock=lambda: self.now)
                iron = rules.choose(state)
                self.assert_dispatch(iron, "smelt_iron")
                rules.record_environment_block(
                    iron.skill,
                    EnvBlocked("当前无可用铁路或工位", missing_predicate=predicate,
                               searched_volume="nearby", wake_on="cell_or_inventory_changed"),
                    state,
                )
                self.assertTrue(rules.first_iron_rush(state))
                if not regional:
                    self.assert_dispatch(rules.choose(state), "scout_island", radius=12)
                    continue
                for radius in (32, 36):
                    self.assert_dispatch(rules.choose(state), "scout_island", radius=radius)
                self.assert_dispatch(rules.choose(state), "survey_island", sectors=2, radius=48)
                waiting = rules.choose(state)
                self.assertIsNone(waiting.skill, waiting.reason)
                self.assertEqual(waiting.cooldown_remaining_s, 30)

    def test_first_iron_low_health_caps_short_scouts_across_chunks(self):
        world = self.ready_stone_world()
        world.st.update(health=6, food=18, time_of_day=1000,
                        nearest_hostile={"name": "zombie", "dist": 14})
        _, state = world.session()
        registry = {name: REGISTRY[name] for name in ("smelt_iron", "scout_island")}
        rules = RulePlanner(registry=registry, gate_first_iron=True, clock=lambda: self.now)
        self.assertTrue(rules.first_iron_rush(state))
        self.assertIn("暂缓下矿寻铁", REGISTRY["smelt_iron"].blocked(state))

        for _ in range(5):
            scout = rules.choose(state)
            self.assert_dispatch(scout, "scout_island", radius=12)
            self.assertIn("目标 smelt_iron 未找到可启动技能", scout.reason)
            world.st["pos"][0] += 6
            state.set_status(world.status())
            self.now += 3

        for remaining in (60.0, 1.0):
            waiting = rules.choose(state)
            self.assertIsNone(waiting.skill, waiting.reason)
            self.assertEqual(waiting.blocked_goal_id, "smelt_iron")
            self.assertEqual(waiting.idle_wake_on, ROUTINE_EXPLORE_WAKE)
            self.assertEqual(waiting.cooldown_remaining_s, remaining)
            self.now += 59 if remaining == 60.0 else 1

        self.assert_dispatch(rules.choose(state), "scout_island", radius=12)
        waiting = rules.choose(state)
        self.assertIsNone(waiting.skill, waiting.reason)
        self.assertEqual(waiting.cooldown_remaining_s, 60.0)

        # This is an exploration cooldown, not a lock on smelting once recovery makes it safe.
        world.st["health"] = 16
        state.set_status(world.status())
        self.assert_dispatch(rules.choose(state), "smelt_iron")

    def test_iron_cooldown_dispatches_ready_side_work_or_reports_remaining_time(self):
        names = ("smelt_iron", "craft_iron_gear", "gather_wood", "mine_stone")
        for side_skill in (None, PlantSeed.name, "survey_island"):
            with self.subTest(side_skill=side_skill):
                stock = {"wheat_seeds": 2, "stone_hoe": 1} if side_skill == PlantSeed.name else {}
                world = self.ready_stone_world(cobblestone=64, oak_log=20, **stock)
                _, state = world.session()
                registry = {name: REGISTRY[name] for name in names}
                if side_skill is not None:
                    registry[side_skill] = REGISTRY[side_skill]
                self.now = 0.0
                planner = CampaignPlanner(clock=lambda: self.now, registry=registry)
                iron = planner.select(state, [])
                self.assert_dispatch(iron, "smelt_iron")
                planner.record_environment_block(
                    iron.skill,
                    EnvBlocked("矿路暂不可用", missing_predicate="reachable_iron_route",
                               searched_volume="nearby", wake_on="cooldown", retry_after_s=30),
                    state,
                )
                for now in (0, 29):
                    self.now = now
                    decision = planner.select(state, [])
                    self.assertFalse(decision.environment_recovery)
                    if side_skill is not None:
                        self.assert_dispatch(decision, side_skill)
                        self.assertFalse(decision.cooldown_blocked)
                    else:
                        self.assertIsNone(decision.skill, decision.reason)
                        self.assertTrue(decision.cooldown_blocked, decision.reason)
                        self.assertEqual(decision.blocked_goal_id, "smelt_iron")
                        self.assertEqual(decision.cooldown_remaining_s, 30 - now)
                self.now = 30
                self.assert_dispatch(planner.select(state, []), "smelt_iron")

    def test_iron_cooldown_keeps_side_work_deferred_when_kit_supply_is_runnable(self):
        world = self.ready_stone_world(coal=1, cooked_beef=2)
        _, state = world.session()
        planner = CampaignPlanner(clock=lambda: self.now)
        planner.rules.completed_advancements.add("minecraft:story/mine_stone")
        iron = planner.select(state, [])
        self.assert_dispatch(iron, "smelt_iron")
        planner.record_environment_block(
            iron.skill,
            EnvBlocked("矿路暂不可用", missing_predicate="reachable_iron_route",
                       searched_volume="nearby", wake_on="cooldown", retry_after_s=30),
            state,
        )

        # Losing the sword leaves a runnable supply step. The food can be cooked,
        # but it is non-urgent and must not preempt the stone for the replacement.
        del world.items["stone_sword"]
        del world.items["cobblestone"]
        del world.items["cooked_beef"]
        world.items["beef"] = 2
        state.set_inventory(world.inventory())
        self.assertTrue(planner.rules.first_iron_rush(state))
        self.assert_dispatch(planner.select(state, []), "mine_stone", count=2)

    def test_first_pick_abandonment_resumes_real_side_work_without_a_pick(self):
        for stopped in ("smelt_iron", "iron_tools"):
            with self.subTest(stopped=stopped):
                world = self.ready_stone_world(raw_copper=9, coal=3, furnace=2, bread=6)
                _, state = world.session()
                planner = CampaignPlanner(strategy="legacy", clock=lambda: self.now)
                self.assert_dispatch(planner.select(state, []), "smelt_iron")
                self.assertTrue(planner.abandon_goal(stopped, state=state))
                self.assertEqual(state.count("iron_pickaxe"), 0)
                self.assert_dispatch(planner.select(state, []), "smelt_copper")

    def test_campaign_dispatches_stone_pick_then_kit_then_wood_for_iron(self):
        for strategy in ("legacy", "rule"):
            with self.subTest(strategy=strategy):
                world = GridWorld()
                world.st.update(is_day=True, dimension="overworld")
                _, state = world.session()
                planner = CampaignPlanner(strategy=strategy, mine_surface_observer=lambda _: True)
                self.assert_dispatch(planner.select(state, []), "gather_wood")
                world.items["oak_log"] = 3
                state.set_inventory(world.inventory())
                self.assert_dispatch(planner.select(state, []), "craft_gear", item="wooden_pickaxe")
                world.items.update(wooden_pickaxe=1, crafting_table=1, stick=8)
                state.set_inventory(world.inventory())
                self.assert_dispatch(planner.select(state, []), "mine_stone", count=16)
                world.items["cobblestone"] = 3
                state.set_inventory(world.inventory())
                self.assert_dispatch(planner.select(state, []), "craft_gear", item="stone_pickaxe")
                world.items.update(stone_pickaxe=1, cobblestone=0, stick=6)
                state.set_inventory(world.inventory())
                planner.record_skill_outcome("craft_gear", ok=True, completed_advs=(
                    "minecraft:story/mine_stone", "minecraft:story/upgrade_tools",
                ))
                self.assert_dispatch(planner.select(state, []), "mine_stone", count=13)
                world.items["cobblestone"] = 13
                state.set_inventory(world.inventory())
                remaining_kit = {"stone_axe": 3, "stone_sword": 2, "furnace": 8}
                while remaining_kit:
                    decision = planner.select(state, [])
                    self.assert_dispatch(decision, "craft_gear")
                    item = decision.skill.args["item"]
                    self.assertIn(item, remaining_kit)
                    world.items[item] = 1
                    world.items["cobblestone"] -= remaining_kit.pop(item)
                    world.items["stick"] -= {"stone_axe": 2, "stone_sword": 1}.get(item, 0)
                    state.set_inventory(world.inventory())
                self.assert_dispatch(planner.select(state, []), "gather_food", cook=True, hunt=True)
                world.items["bread"] = 4
                state.set_inventory(world.inventory())
                self.assert_dispatch(planner.select(state, []), "gather_wood", count=7)
                world.items["oak_log"] = 10
                state.set_inventory(world.inventory())
                self.assert_dispatch(planner.select(state, []), "smelt_iron")
                world.items["iron_ingot"] = 3
                state.set_inventory(world.inventory())
                self.assert_dispatch(planner.select(state, []), "craft_iron_gear", item="iron_pickaxe")

    def food_gate(self, *, food=20, hp=20, items=None, skill="smelt_iron", food_blocked=True):
        world = GridWorld(items={"stone_sword": 1, "stone_pickaxe": 1, **(items or {})})
        world.st.update(is_day=True, food=food, health=hp)
        _, state = world.session()
        if food_blocked:
            for gather in (make("gather_food", {}), GatherFood.for_wide_search()):
                self.planner.record_environment_block(
                    gather, EnvBlocked("无动物", missing_predicate="food_source", searched_volume="nearby",
                                       wake_on="chunk_moved"), state,
                )
        choice = PlanDecision(make(skill, {"count": 4}), "rule", "test")
        return world, state, choice

    def test_full_food_and_health_go_straight_to_first_iron(self):
        _, state, choice = self.food_gate()
        for now in (0, 30, 60, 300, 600):
            self.now = now
            self.assertIs(self.planner._apply_pre_mine_food_gate(state, choice), choice)

    def test_first_iron_fast_path_remains_after_food_search_is_exhausted(self):
        for smelted, items in ((False, {"iron_pickaxe": 1}), (True, {})):
            with self.subTest(smelted=smelted):
                if smelted:
                    self.planner.rules.completed_advancements.add("minecraft:story/smelt_iron")
                _, state, choice = self.food_gate(food=18, hp=16, items=items, food_blocked=True)
                self.assertIs(self.planner._apply_pre_mine_food_gate(state, choice), choice)

    def test_well_fed_but_hurt_gets_at_most_one_short_scout_per_ten_minutes(self):
        _, state, choice = self.food_gate(food=18, hp=13)
        scout = self.planner._apply_pre_mine_food_gate(state, choice).skill
        self.assertEqual((scout.name, scout.args["radius"]), ("scout_island", 12))
        for now in (0, 300, 599):
            self.now = now
            self.assertIs(self.planner._apply_pre_mine_food_gate(state, choice), choice)
        self.now = 600
        self.assertEqual(self.planner._apply_pre_mine_food_gate(state, choice).skill.name, "scout_island")

    def test_nearby_food_options_avoid_blind_scout_on_first_iron(self):
        for items in ({"bread": 1}, {"wheat": 3}, {"fishing_rod": 1}):
            with self.subTest(items=items):
                _, state, choice = self.food_gate(food=18, hp=13, items=items)
                if "fishing_rod" in items:
                    memo_for(state).record_seen("water", "water", (4, 64, 0))
                self.assertIs(self.planner._apply_pre_mine_food_gate(state, choice), choice)

    def test_food_gathering_precedes_scout_for_hurt_post_iron_hungry_and_deep_mining(self):
        for food, hp, skill, smelted in (
            (14, 13, "smelt_iron", False),
            (14, 15, "smelt_iron", True),
            (11, 20, "smelt_iron", True),
            (11, 20, "smelt_iron", False),
            (19, 20, "mine_diamond", True),
        ):
            with self.subTest(food=food, hp=hp, skill=skill, smelted=smelted):
                completed = self.planner.rules.completed_advancements
                completed.clear()
                if smelted:
                    completed.add("minecraft:story/smelt_iron")
                items = {"iron_pickaxe": 1} if smelted else {}
                _, state, choice = self.food_gate(food=food, hp=hp, skill=skill, items=items, food_blocked=False)
                decision = self.planner._apply_pre_mine_food_gate(state, choice)
                self.assertEqual(decision.skill.name, "gather_food")

    def test_diamond_food_gate_fails_open_when_healthy_and_no_food_source_remains(self):
        for food, hp, items in ((20, 20, {}), (18, 14, {"bread": 1})):
            with self.subTest(food=food, hp=hp):
                _, state, choice = self.food_gate(
                    food=food, hp=hp, items=items, skill="mine_diamond", food_blocked=True,
                )
                self.assertIs(self.planner._apply_pre_mine_food_gate(state, choice), choice)

    def test_low_food_and_deep_mining_fail_open_after_food_relocation_attempts(self):
        for food, skill in ((11, "smelt_iron"), (19, "mine_diamond")):
            with self.subTest(food=food, skill=skill):
                self.now += 600
                world, state, choice = self.food_gate(food=food, skill=skill, items={
                    "iron_pickaxe": 1, "cooked_beef": 1,
                })
                if food < 18:
                    self.assertEqual(self.planner._apply_pre_mine_food_gate(state, choice).skill.name, "eat_food")
                else:
                    self.assertIs(self.planner._apply_pre_mine_food_gate(state, choice), choice)
                del world.items["cooked_beef"]
                state.set_inventory(world.inventory())
                self.assert_dispatch(self.planner._apply_pre_mine_food_gate(state, choice), "scout_island", radius=12)
                if food < 18:
                    survey = self.planner._apply_pre_mine_food_gate(state, choice).skill
                    self.assertEqual((survey.name, survey.minimum_distance), ("survey_island", 32))
                self.assertIs(self.planner._apply_pre_mine_food_gate(state, choice), choice)

    def test_c615_dusk_food_window_is_inclusive_even_before_the_first_pick(self):
        for tick, expected in ((10499, False), (10500, True), (12400, True), (12401, False)):
            with self.subTest(tick=tick):
                world = self.ready_stone_world(stone_pickaxe=0, beef=2, coal=1)
                world.st["time_of_day"] = tick
                _, state = world.session()
                decision = CampaignPlanner(strategy="legacy").select(state, [])
                if expected:
                    self.assert_dispatch(decision, "gather_food", cook=True, hunt=False, target_restore=16)
                else:
                    self.assertTrue(decision.skill is None or decision.skill.name != "gather_food", decision.reason)

    def test_c615_actual_first_iron_prioritizes_cooking_and_does_not_charge_the_objective(self):
        world = self.ready_stone_world()
        world.st["time_of_day"] = 6000
        _, state = world.session()
        planner = CampaignPlanner(strategy="rule", clock=lambda: self.now)
        old = Objective("smelt_iron", 120, started_at=self.now)
        planner.set_objective(old, now=self.now)
        self.assert_dispatch(planner.select(state, []), "gather_food", cook=True, hunt=True)

        # Neither a full raw-food stack nor pending furnace output is ready-to-eat stock.
        world.items.update(beef=6, coal=1)
        state.set_inventory(world.inventory())
        lease_book_for(state).register_lease(
            (4, 64, 0), input_item="beef", count=4, consumer="gather_food",
            ready_at=time.monotonic() + 80,
        )
        prep = planner.select(state, [])
        self.assert_dispatch(prep, "gather_food", cook=True, hunt=False, target_restore=16)
        self.assertIs(prep.objective, old)
        self.assertIsNone(planner.rules._last_selected_goal_id)
        planner.record_skill_outcome(prep.skill.name, ok=False, elapsed_s=30)
        self.assertIs(planner.current_objective, old)
        self.assertEqual(planner.rules.ep_goal_fails.get("smelt_iron", 0), 0)
        self.assertEqual(planner.rules.ep_goal_elapsed.get("smelt_iron", 0), 0)
        self.assertEqual(planner._strategy._consecutive_goal_fails.get("smelt_iron", 0), 0)
        self.assertEqual(planner._strategy.current_objective_elapsed(self.now), 0)

    def test_c615_actual_diamond_prep_at_twelve_hp_with_raw_fish(self):
        world = self.ready_stone_world(iron_pickaxe=1, cod=9, coal=1)
        world.st.update(health=12, time_of_day=6000)
        _, state = world.session()
        self.update_durable_iron_pick_inventory(world, state)
        planner = CampaignPlanner(strategy="legacy", target_goal="mine_diamond")
        self.assert_dispatch(planner.select(state, []), "gather_food", cook=True, hunt=False, target_restore=16)
        world.items.update(cod=0, cooked_beef=2)
        self.update_durable_iron_pick_inventory(world, state)
        world.st["food"] = 17
        state.set_status(world.status())
        self.assert_dispatch(planner.select(state, []), "eat_food")
        world.st["food"] = 20
        state.set_status(world.status())
        self.assert_dispatch(planner.select(state, []), "mine_diamond")

    def test_first_iron_probes_for_food_and_retries_when_a_nearby_source_appears(self):
        world = FoodWorld(items=self.ready_stone_world().items, time_of_day=6000, entities=[
            {"id": 2, "type": "item", "name": "item", "item": "dirtx1", "pos": [1.5, 64.0, 0.5]},
        ])
        ex, state = world.session()
        provision = self.planner.select(state, [])
        self.assert_dispatch(provision, "gather_food", cook=True, hunt=True)
        with self.assertRaises(EnvBlocked) as spent:
            drive(provision.skill, ex, state)
        self.planner.record_environment_block(provision.skill, spent.exception, state)
        self.now = 5.0
        cow = {"id": 1, "name": "cow", "type": "animal", "pos": [80.5, 64.0, 0.5]}
        state.record_entity_observation(state.world_scope(), time.monotonic(), state.pos, 96, ("animal",), [cow])
        self.assert_dispatch(self.planner.select(state, []), "smelt_iron")
        cow["pos"] = [8.5, 64.0, 0.5]
        state.record_entity_observation(state.world_scope(), time.monotonic(), state.pos, 48, ("animal",), [cow])
        self.assert_dispatch(self.planner.select(state, []), "gather_food", cook=True, hunt=True)
        world.items["cooked_beef"] = 2
        state.set_inventory(world.inventory())
        self.assert_dispatch(self.planner.select(state, []), "smelt_iron")

    def test_c615_preserves_non_mining_furnace_dispatch_and_cooking_backoff(self):
        for stock, collect_only in (({"raw_iron": 3}, False), ({}, True), ({}, False)):
            with self.subTest(stock=stock, collect_only=collect_only):
                world = self.ready_stone_world(beef=2, coal=1, **stock)
                world.st["time_of_day"] = 6000
                _, state = world.session()
                with patch.dict(base._COOLDOWN, clear=True):
                    if collect_only:
                        lease_book_for(state).register_lease(
                            (2, 64, 0), input_item="raw_iron", count=3, consumer="smelt_iron",
                            ready_at=time.monotonic() - 1,
                        )
                    elif not stock:
                        make("gather_food", {"hunt": False}).mark_failed(cooldown_s=60)
                    planner = CampaignPlanner(strategy="legacy")
                    self.assert_dispatch(planner.select(state, []), "smelt_iron", collect_only=collect_only)

    def test_c615_never_overrides_night_mining_or_physical_escape_with_hunting(self):
        world = self.ready_stone_world(iron_pickaxe=1)
        world.st.update(is_day=False, time_of_day=16000, pos=[0.5, 60.0, 0.5])
        _, state = world.session()
        self.update_durable_iron_pick_inventory(world, state)
        memo_for(state).set_mine_shaft((0, 64, 0), lowest_y=60, lowest_pos=(0, 60, 0))
        cow = {"id": 1, "name": "cow", "type": "animal", "pos": [8.5, 64.0, 0.5]}
        state.record_entity_observation(state.world_scope(), time.monotonic(), state.pos, 48, ("animal",), [cow])
        planner = CampaignPlanner(strategy="legacy", target_goal="mine_diamond")
        self.assert_dispatch(planner.select(state, []), "mine_diamond")
        world.items.update(beef=2, coal=1)
        world.st.update(is_day=True, time_of_day=11000, in_lava=True)
        state.set_inventory(world.inventory())
        state.set_status(world.status())
        self.assert_dispatch(planner.select(state, []), "emergency_escape")

    def test_c615_dusk_food_does_not_replace_close_hostile_escape(self):
        world = self.ready_stone_world(beef=2, cooked_beef=1, coal=1)
        world.st.update(
            time_of_day=11000, health=12, food=14,
            nearest_hostile={"name": "zombie", "dist": 3.5},
        )
        _, state = world.session()
        decision = self.planner.select(state, [])
        self.assertTrue(decision.safety_escape, decision.reason)
        self.assert_dispatch(decision, "emergency_escape")

    def test_hunt_dispatch_requires_dry_ground(self):
        world, state, mining = self.food_gate(food=11, food_blocked=False)
        hunt = make("gather_food", {"hunt": True})
        self.assertEqual(self.planner.rules.choose_proactive_survival(state).skill.name, hunt.name)

        for unsafe in (
            {"in_water": True, "on_ground": False},
            {"in_water": True},
            {"submerged": True},
            {"in_lava": True},
            {"on_fire": True},
            {"on_ground": False},
        ):
            with self.subTest(unsafe=unsafe):
                state.set_status({**world.status(), **unsafe})
                proactive = self.planner.rules.choose_proactive_survival(state)
                pre_mine = self.planner._apply_pre_mine_food_gate(state, mining)
                if unsafe.get("in_water") or unsafe.get("submerged"):
                    self.assert_dispatch(proactive, "emergency_escape", intent="surface")
                    self.assert_dispatch(pre_mine, "emergency_escape", intent="surface")
                else:
                    self.assertIsNone(proactive)
                    self.assertIs(pre_mine, mining)
                self.assertFalse(hunt.can_start(state))

    def test_model_can_select_only_known_reachable_cooking_while_wet(self):
        world, state, _ = self.food_gate(
            food=11, items={"beef": 1, "coal": 1, "furnace": 1, "iron_pickaxe": 1}, food_blocked=False,
        )
        state.set_status({**state.snapshot(), "in_water": True, "on_ground": False})
        self.assert_dispatch(self.planner.rules.choose_proactive_survival(state),
                             "emergency_escape", intent="surface")
        ok, errors = validate_choice({"skill": "gather_food", "args": {"hunt": False}}, state)
        self.assertFalse(ok, errors)

        furnace = (1, 65, 0)
        world.blocks[furnace] = "furnace"
        memo_for(state).record_station("furnace", furnace, dimension="overworld")
        cache = voxel_cache_for(state)
        cache.get_block(world, furnace, dimension="overworld")
        cache.get_block(world, (0, 65, 0), dimension="overworld")
        self.assert_dispatch(self.planner.rules.choose_proactive_survival(state),
                             "emergency_escape", intent="surface")
        for hunt in (False, True):
            with self.subTest(hunt=hunt):
                ok, errors = validate_choice({"skill": "gather_food", "args": {"hunt": hunt}}, state)
                self.assertIs(ok, not hunt, errors)

    def test_planting_requires_dry_ground(self):
        world = GridWorld(items={"wheat_seeds": 1, "stone_hoe": 1})
        _, state = world.session()
        self.assertFalse(PlantSeed.blocked(state))
        for unsafe in ({"in_water": True}, {"submerged": True}, {"on_ground": False}):
            with self.subTest(unsafe=unsafe):
                state.set_status({**world.status(), **unsafe})
                self.assertTrue(PlantSeed.blocked(state))

    def test_planting_suspends_if_water_entered_after_dispatch_and_wakes_on_same_cell_landing(self):
        world = ScriptedWorld(blocks={(0, 63, 0): "stone"}, items={"stone_hoe": 1})
        world.queue("advancements", {"ready": True, "advancements": []})
        ex, state = world.session()
        planner = CampaignPlanner(mode="focus", focus_skill=PlantSeed.name)
        skill = planner.select(state, []).skill
        self.assertIsInstance(skill, PlantSeed)

        world.st.update(in_water=True, on_ground=False)
        with self.assertRaises(EnvBlocked) as raised:
            drive(skill, ex, state)
        planner.record_environment_block(skill, raised.exception, state)
        self.assertIsNone(planner.select(state, []).skill)
        self.assertEqual(ex.acts, [])

        world.st.update(in_water=False, on_ground=True)
        state.set_status(world.status())
        self.assertIsInstance(planner.select(state, []).skill, PlantSeed)

    def test_night_crafts_first_pick_then_ordered_iron_loadout_before_mining(self):
        class GearWorld(ScriptedWorld):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.worn = {}

            def equip(self, item, slot="hand", **kwargs):
                result = super().equip(item, slot, **kwargs)
                if slot in ("head", "torso"):
                    self.items[item] -= 1
                    self.worn["chest" if slot == "torso" else slot] = {"name": item, "count": 1}
                return result

            def inventory(self, timeout=10):
                inv = super().inventory(timeout)
                for row in inv["items"]:
                    if row["name"] == "iron_pickaxe":
                        row["durability"] = [250, 250]
                return {**inv, "armor": self.worn.copy()}

        world = GearWorld(pos=(0.5, 40.0, 0.5), blocks={(1, 40, 0): "crafting_table"}, items={
            "stone_pickaxe": 1, "stone_sword": 1, "oak_log": 2, "iron_ingot": 3,
            "furnace": 1, "coal": 4, "cooked_beef": 1,
        })
        world.st.update(dimension="overworld", is_day=False, time_of_day=16000)
        ex, state = world.session()
        remember_underground(state)
        table = {"blocks": [{"name": "crafting_table", "pos": [1, 40, 0]}]}
        world.queue("find_blocks", *[table] * 6)

        def craft(item, consumes, output=1):
            def apply(fixture, **request):
                self.assertEqual((request["item"], request["count"]), (item, 1))
                for name, amount in consumes.items():
                    self.assertGreaterEqual(fixture.items.get(name, 0), amount)
                    fixture.items[name] -= amount
                fixture.items[item] = fixture.items.get(item, 0) + output
                return {"crafted": item}
            return apply

        planks = craft("oak_planks", {"oak_log": 1}, 4)
        world.queue("craft", planks, craft("stick", {"oak_planks": 2}, 4),
                    craft("iron_pickaxe", {"iron_ingot": 3, "stick": 2}),
                    craft("iron_helmet", {"iron_ingot": 5}),
                    craft("bucket", {"iron_ingot": 3}),
                    craft("bucket", {"iron_ingot": 3}),
                    planks, craft("shield", {"iron_ingot": 1, "oak_planks": 6}),
                    craft("iron_chestplate", {"iron_ingot": 8}))
        loadout = ("iron_pickaxe", "iron_helmet", "bucket", "bucket", "shield", "iron_chestplate")
        for index, item in enumerate(loadout):
            if index == 1:
                world.items["iron_ingot"] += 23  # next furnace output
                state.set_inventory(world.inventory())
            decision = self.planner.select(state, [])
            self.assertIsNotNone(decision.skill, decision.reason)
            selected = decision.skill
            self.assertEqual((selected.name, selected.args["item"]), ("craft_iron_gear", item), decision.reason)
            drive(selected, ex, state)
            self.assertEqual(state.count(item), loadout[:index + 1].count(item))
        world.assert_exhausted()
        equips = [(args["item"], args["slot"]) for op, args in world.calls if op == "equip"]
        self.assertEqual(equips, [("iron_helmet", "head"), ("shield", "off-hand"), ("iron_chestplate", "torso")])
        memo_for(state).set_mine_shaft((0, 64, 0), lowest_y=40, lowest_pos=(0, 40, 0))
        self.assertEqual(self.planner.select(state, []).skill.name, "mine_diamond")
        self.assertEqual(state.count("iron_ingot"), 3)
        self.assertEqual(state.count("bucket"), 2)

    def night_iron_state(self, *, equipped=True, **stock):
        world = GridWorld(pos=(0.5, 40.0, 0.5), items={
            "iron_pickaxe": 1, "iron_sword": 1, "furnace": 1, "coal": 4,
            "crafting_table": 1, "cobblestone": 64, **stock,
        })
        world.st.update(dimension="overworld", is_day=False, time_of_day=16000)
        _, state = world.session()
        if equipped:
            state.set_inventory({**world.inventory(), "armor": {
                "feet": {"name": "copper_boots", "count": 1, "slot": 8},
            }})
        memo_for(state).set_mine_shaft((0, 64, 0), lowest_y=40, lowest_pos=(0, 40, 0))
        return state

    def test_night_mine_chunk_block_releases_wait_to_surface_fallback(self):
        for stock in ({}, {"raw_iron": 3, "shield": 1}):
            with self.subTest(stock=stock):
                state = self.night_iron_state(**stock)
                rules = RulePlanner(ledger=(GOAL_MAP["smelt_iron"],))
                rules.completed_advancements.add("minecraft:story/smelt_iron")
                self.assertEqual(rules._choose_night_mine_wait(state).idle_wake_on, "day")
                rules.record_environment_block(
                    make("mine_diamond", {"count": 3}),
                    EnvBlocked("请换区块找安全暴露矿", missing_predicate="reachable_diamond",
                               searched_volume="nearby", wake_on="chunk_moved"),
                    state,
                )
                self.assertIsNone(rules._choose_night_mine_wait(state))
                # C-1621：首把钻石镐还缺钻时，井下的「换区块」挂起在原区解除、原井续挖，不再返表兜底
                self.assert_dispatch(rules.choose(state), "mine_diamond")

    def test_night_mine_chunk_block_keeps_core_iron_work_or_weak_gear_wait(self):
        for case, stock, equipped in (
            ("raw_input", {"raw_iron": 3}, True),
            ("furnace_lease", {}, True),
            ("unarmed", {"iron_sword": 0}, False),
        ):
            with self.subTest(case=case):
                state = self.night_iron_state(equipped=equipped, **stock)
                rules = RulePlanner(ledger=(GOAL_MAP["smelt_iron"],))
                if case != "raw_input":
                    rules.completed_advancements.add("minecraft:story/smelt_iron")
                if case == "furnace_lease":
                    lease_book_for(state).register_lease(
                        (2, 40, 0), input_item="raw_iron", count=3, consumer="smelt_iron",
                        ready_at=time.monotonic() + 20,
                    )
                rules.record_environment_block(
                    make("mine_diamond", {"count": 3}),
                    EnvBlocked("请换区块找安全暴露矿", missing_predicate="reachable_diamond",
                               searched_volume="nearby", wake_on="chunk_moved"),
                    state,
                )
                self.assertEqual(rules._choose_night_mine_wait(state).idle_wake_on, "day")

    def test_night_mine_wait_releases_blocked_iron_prospecting_only_after_local_work(self):
        for case, pick, helmet, stock, wake_on, leaves in (
            ("copper_and_armor", "copper_pickaxe", True, {}, "chunk_moved", True),
            ("stone_and_shield", "stone_pickaxe", False, {"shield": 1}, "chunk_moved", True),
            ("unprotected", "copper_pickaxe", False, {"copper_helmet": 1}, "chunk_moved", False),
            ("iron_input", "copper_pickaxe", True, {"raw_iron_block": 1}, "chunk_moved", False),
            ("iron_lease", "copper_pickaxe", True, {}, "chunk_moved", False),
            ("raw_copper", "copper_pickaxe", True, {"raw_copper": 3}, "chunk_moved", False),
            ("copper_ingots", "copper_pickaxe", True, {"copper_ingot": 8}, "chunk_moved", False),
            ("other_wake", "copper_pickaxe", True, {}, "inventory_changed", False),
        ):
            with self.subTest(case=case):
                world = GridWorld(pos=(0.5, 16.0, 0.5), items={
                    pick: 1, "cobblestone": 284, "oak_log": 2, "cooked_mutton": 3, **stock,
                })
                world.st.update(dimension="overworld", is_day=False, time_of_day=16000)
                _, state = world.session()
                if helmet:
                    state.set_inventory({**world.inventory(), "armor": {
                        "head": {"name": "copper_helmet", "count": 1, "slot": 5},
                    }})
                memo_for(state).set_mine_shaft((0, 64, 0), lowest_y=16, lowest_pos=(0, 16, 0))
                rules = RulePlanner(ledger=(GOAL_MAP["smelt_iron"],))
                self.assertEqual(rules._choose_night_mine_wait(state).idle_wake_on, "day")
                rules.record_environment_block(
                    make("smelt_iron", {"count": 3}),
                    EnvBlocked("当前区块没有暴露铁矿", missing_predicate="exposed_iron",
                               searched_volume="nearby", wake_on=wake_on),
                    state,
                )
                if case == "iron_lease":
                    lease_book_for(state).register_lease(
                        (2, 16, 0), input_item="raw_iron", count=3, consumer="smelt_iron",
                        ready_at=time.monotonic() + 20,
                    )
                wait = rules._choose_night_mine_wait(state)
                if leaves:
                    self.assertIsNone(wait)
                    self.assert_dispatch(rules.choose(state), "return_to_surface")
                else:
                    self.assertIsNotNone(wait)
                    self.assertEqual(wait.idle_wake_on, "day")

    def test_night_fallback_does_not_stockpile_iron_after_pick_and_armor(self):
        make("craft_iron_gear", {"item": "shield"}).mark_failed(cooldown_s=60)
        for stock in ({"shield": 1}, {"iron_ingot": 1, "oak_planks": 6}, {"oak_planks": 5}):
            with self.subTest(stock=stock):
                state = self.night_iron_state(bucket=2, **stock)
                self.assertIsNone(self.planner.rules._choose_night_mining_skill(state))

    def test_night_fallback_still_supplies_missing_pick_armor_or_one_iron_for_shield(self):
        for equipped, stock, count in (
            (True, {"iron_pickaxe": 0, "stone_pickaxe": 1, "shield": 1}, 12),
            (False, {"iron_boots": 1, "shield": 1, "bucket": 2}, 12),
            (True, {"oak_log": 1, "oak_planks": 2, "bucket": 2}, 1),
        ):
            with self.subTest(equipped=equipped, stock=stock):
                state = self.night_iron_state(equipped=equipped, **stock)
                self.assert_dispatch(self.planner.rules._choose_night_mining_skill(state), "smelt_iron", count=count)

    def test_night_lava_bucket_goal_smelts_only_the_bucket_shortfall(self):
        rules = RulePlanner(target_goal="lava_bucket")
        rules.completed_advancements.add("minecraft:story/smelt_iron")
        for ingots in (0, 2, 3):
            with self.subTest(ingots=ingots):
                state = self.night_iron_state(shield=1, iron_ingot=ingots)
                memo_for(state).record_seen("lava_source", "lava", (3, 40, 0))
                choice = rules.choose_for_objective(state)
                if ingots < 3:
                    self.assert_dispatch(choice, "smelt_iron", count=3 - ingots)
                    self.assertEqual(choice.goal_work_for, "lava_bucket")
                else:
                    self.assert_dispatch(choice, "craft_iron_gear", item="bucket")

    def test_blocked_lava_focus_takes_shelter_or_waits_until_dawn(self):
        for has_shelter in (True, False):
            with self.subTest(has_shelter=has_shelter):
                world = GridWorld(pos=(20.5, 70, 20.5), items={
                    "iron_pickaxe": 1, "iron_sword": 1, "bucket": 2, "cobblestone": 32, "bread": 4,
                })
                world.st.update(dimension="overworld", is_day=False, time_of_day=16000)
                _, state = world.session()
                state.set_inventory({**world.inventory(), "armor": {
                    slot: {"name": "iron_" + piece, "count": 1}
                    for slot, piece in (("head", "helmet"), ("torso", "chestplate"),
                                        ("legs", "leggings"), ("feet", "boots"))
                }})
                names = ["fill_lava_bucket", "scout_island"]
                if has_shelter:
                    names.append("night_shelter")
                rules = RulePlanner(target_goal="lava_bucket", ledger=(GOAL_MAP["lava_bucket"],),
                                    registry={name: REGISTRY[name] for name in names}, clock=lambda: self.now)
                for name, predicate, wake in (
                    ("fill_lava_bucket", "lava_source", "chunk_moved"),
                    ("scout_island", "safe_scout_route", "day"),
                ):
                    rules.record_environment_block(
                        make(name), EnvBlocked(predicate, missing_predicate=predicate,
                                               searched_volume="本区块", wake_on=wake), state,
                    )
                night = rules.choose(state)
                if has_shelter:
                    self.assert_dispatch(night, "night_shelter")
                else:
                    self.assertIsNone(night.skill, night.reason)
                    self.assertEqual(night.idle_wake_on, "day", night.reason)
                world.st.update(is_day=True, time_of_day=1000)
                state.set_status(world.status())
                self.assert_dispatch(rules.choose(state), "scout_island", radius=36)

    def night_surface_goal_state(self, **status):
        # 已有钻石镐：C-1619/C-1621 的「夜里留井续挖三钻」不介入，这里只测地表任务的夜间闸门
        world = GridWorld(pos=(0.5, 70.0, 0.5), items={
            "iron_pickaxe": 1, "iron_sword": 1, "shield": 1, "cobblestone": 64, "oak_log": 4, "wheat": 2, "diamond_pickaxe": 1,
        })
        world.st.update(dimension="overworld", is_day=False, time_of_day=16000, armor_points=15,
                        offhand={"name": "shield", "count": 1, "slot": 45})
        world.st.update(status)
        _, state = world.session()
        state.set_inventory({**world.inventory(), "armor": {
            "head": {"name": "iron_helmet", "count": 1, "slot": 5},
            "torso": {"name": "iron_chestplate", "count": 1, "slot": 6},
            "legs": {"name": "iron_leggings", "count": 1, "slot": 7},
            "feet": {"name": "iron_boots", "count": 1, "slot": 8},
        }})
        memo = memo_for(state)
        memo.set_mine_shaft((-5, 75, 0), lowest_y=70, lowest_pos=(0, 70, 0))
        memo.set_camp((-5, 75, 0), shelter_tier=1)
        memo.record_objective_entities(state.world_scope(), [
            {"id": i, "name": "cow", "type": "animal", "pos": [i, 75, 1], "health": 10} for i in (1, 2)
        ])
        return state

    def test_surface_dispatch_waits_only_in_a_safe_night_mine(self):
        rules = RulePlanner()
        breed = make("breed_animal", {})
        choice = PlanDecision(breed, "rule", "breed_an_animal")
        wait = rules._gate_surface_dispatch(self.night_surface_goal_state(), choice)
        self.assertIsNone(wait.skill, wait.reason)
        self.assertEqual((wait.source, wait.idle_wake_on, wait.objective_deferred), ("idle", "day", True))
        for status in ({"is_day": True, "time_of_day": 1000}, {"nearest_hostile": {"name": "zombie", "dist": 11.0}}):
            with self.subTest(status=status):
                self.assert_dispatch(rules._gate_surface_dispatch(self.night_surface_goal_state(**status), choice),
                                     "return_to_surface")
        critical = rules._gate_surface_dispatch(
            self.night_surface_goal_state(health=10, food=10),
            PlanDecision(make("scout_island", {"radius": 32}), "rule", "surface scout"),
        )
        self.assert_dispatch(critical, "return_to_surface")
        self.assertTrue(critical.brake_safety_return)

    def test_night_fishing_yields_to_diamonds_in_rules_and_campaign(self):
        for strategy in ("legacy", "rule", "llm"):
            with self.subTest(strategy=strategy):
                planner, state = self.night_fishing_planner(strategy, "mine_diamond")
                ranked = planner.rules._rank(state)
                self.assertEqual([step.step_goal.id for step in ranked], ["tactical_fishing", "mine_diamond"])
                if strategy != "legacy":
                    planner.set_objective(Objective("tactical_fishing", 240, source=strategy, started_at=self.now))
                # Exercise the goal order rather than the already higher-priority proactive mining path.
                with patch.object(RulePlanner, "_choose_night_mining_skill", return_value=None):
                    choice = planner.rules.choose(state) if strategy == "legacy" else planner.select(state, [])
                self.assert_dispatch(choice, "mine_diamond")
                if strategy != "legacy":
                    # C-1619：夜里留井续挖三钻作为首把钻石镐的备料派发，战略目标不改写
                    self.assertEqual(choice.goal_work_for, "prep_diamond_pickaxe")

    def test_night_fishing_uses_local_supply_without_another_objective(self):
        for strategy in ("legacy", "llm"):
            with self.subTest(strategy=strategy):
                planner, state = self.night_fishing_planner(strategy)
                if strategy == "llm":
                    planner.set_objective(Objective("tactical_fishing", 240, source=strategy, started_at=self.now))
                # Represent a branch already cleared by the local work planner, not a strategic goal.
                branch = PlanDecision(make("night_mine_branch"), "rule", "安全同层支道")
                with patch.object(planner.rules, "_choose_mine_supply", return_value=branch):
                    choice = planner.rules.choose(state) if strategy == "legacy" else planner.select(state, [])
                self.assert_dispatch(choice, "night_mine_branch")

    def test_night_fishing_waits_for_dawn_without_local_work(self):
        for strategy in ("legacy", "rule", "llm"):
            with self.subTest(strategy=strategy):
                planner, state = self.night_fishing_planner(strategy)
                if strategy != "legacy":
                    objective = Objective("tactical_fishing", 240, source=strategy, started_at=self.now)
                    planner.set_objective(objective)
                choice = planner.rules.choose(state) if strategy == "legacy" else planner.select(state, [])
                self.assertIsNone(choice.skill, choice.reason)
                self.assertEqual(choice.idle_wake_on, "day")
                self.assertIn("catch_aquatic_mob", choice.reason)
                if strategy != "legacy":
                    self.assertIs(choice.objective, objective)

    def night_fishing_planner(self, strategy, *underground_goals):
        world = GridWorld(pos=(0.5, 26, 0.5), items={
            "iron_pickaxe": 1, "bucket": 1, "bread": 8, "oak_log": 25, "cobblestone": 16,
        })
        world.st.update(dimension="overworld", is_day=False, time_of_day=15485)
        _, state = world.session()
        self.update_durable_iron_pick_inventory(world, state)
        memo = memo_for(state)
        memo.set_mine_shaft((-5, 31, 0), lowest_y=26, lowest_pos=(0, 26, 0))
        memo.record_objective_entities(state.world_scope(), [
            {"id": 7, "name": "cod", "pos": [8.5, 26, 0.5], "health": 3},
        ])
        goals = tuple(GOAL_MAP[gid] for gid in ("tactical_fishing", *underground_goals))
        # No seal skill in this registry: exercise an established but not formally sealed mine.
        skills = ("return_to_surface", *(goal.skill for goal in goals))
        planner = CampaignPlanner(strategy=strategy, ledger=goals, clock=lambda: self.now,
                                  registry={name: REGISTRY[name] for name in skills})
        planner.rules.completed_advancements.update(("minecraft:story/smelt_iron", "minecraft:story/iron_tools"))
        return planner, state

    def test_strategic_surface_goal_waits_without_spending_budget_but_focus_returns(self):
        goal = "breed_an_animal"
        ledger = (GOAL_MAP["prep_wood"], GOAL_MAP[goal])
        state = self.night_surface_goal_state()
        for options in ({}, {"target_goal": goal}, {"mode": "focus", "focus_skill": "breed_animal"}):
            with self.subTest(options=options):
                planner = CampaignPlanner(ledger=ledger, clock=lambda: self.now, **options)
                objective = Objective(goal, 20, started_at=self.now)
                planner.set_objective(objective, now=self.now)
                if options:
                    self.assert_dispatch(planner.select(state, []), "return_to_surface")
                    continue
                for _ in range(4):
                    self.now += 7
                    wait = planner.select(state, [])
                    self.assertIsNone(wait.skill, wait.reason)
                    self.assertEqual((wait.source, wait.idle_wake_on, wait.objective_deferred), ("idle", "day", True))
                    self.assertIn("breed_animal", wait.reason)
                    self.assertIs(wait.objective, objective)
                self.assertIs(planner.current_objective, objective)
                self.assertEqual(planner._strategy.current_objective_elapsed(self.now), 0)

    def test_night_stone_fallback_uses_remaining_stock_after_ore_cooldown(self):
        for pick in ("stone_pickaxe", "iron_pickaxe"):
            with self.subTest(pick=pick):
                make("smelt_iron", {}).mark_failed(cooldown_s=60)
                make("mine_diamond", {}).mark_failed(cooldown_s=60)
                world = GridWorld(items={pick: 1, "furnace": 1, "coal": 4, "cobblestone": 57})
                world.st.update(dimension="overworld", is_day=False, time_of_day=16000)
                _, state = world.session()
                memo_for(state).set_mine_shaft((-2, 66, 0), lowest_y=64, lowest_pos=(0, 64, 0), heading=(1, 0))
                for deepslate, want in ((23, None), (7, None), (6, 1), (0, 7)):
                    with self.subTest(deepslate=deepslate):
                        world.items["cobbled_deepslate"] = deepslate
                        state.set_inventory(world.inventory())
                        selected = self.planner.rules._choose_night_mining_skill(state)
                        if want is None or pick == "stone_pickaxe":
                            self.assertIsNone(selected)
                        else:
                            self.assertEqual((selected.skill.name, selected.skill.args["count"]), ("mine_stone", want))
                world.items["cobblestone"] = 20
                state.set_inventory(world.inventory())
                selected = self.planner.rules._choose_night_mining_skill(state)
                self.assertEqual((selected.skill.name, selected.skill.args["count"]), ("mine_stone", 12))

    def test_first_iron_cooldown_excludes_lodestone_and_bounds_cross_chunk_exploration(self):
        ledger = tuple(g for g in GOALS if g.id in FIRST_IRON_GOALS or g.id == "use_lodestone")
        names = ("smelt_iron", "craft_iron_gear", "attune_lodestone", "survey_island", "scout_island")
        planner = CampaignPlanner(ledger=ledger, registry={name: REGISTRY[name] for name in names},
                                  clock=lambda: self.now)
        world = self.ready_stone_world(cobblestone=64, oak_log=20)
        _, state = world.session()
        iron = planner.select(state, [])
        self.assert_dispatch(iron, "smelt_iron")
        planner.record_environment_block(
            iron.skill,
            EnvBlocked("矿路暂不可用", missing_predicate="reachable_iron_route",
                       searched_volume="nearby", wake_on="cooldown", retry_after_s=30),
            state,
        )

        def exhaust_without_discoveries(start_x):
            for offset, name in enumerate(("survey_island", "scout_island") * 2):
                world.st["pos"][0] = start_x + 32 * offset
                state.set_status(world.status())
                decision = planner.select(state, [])
                self.assert_dispatch(decision, name)
                self.assertTrue(decision.routine_fallback)
                self.assertNotIn("use_lodestone", decision.reason)
                planner.record_skill_outcome(decision.skill.name, ok=True)
            world.st["pos"][0] += 32
            state.set_status(world.status())
            waiting = planner.select(state, [])
            self.assertIsNone(waiting.skill, waiting.reason)
            self.assertGreater(waiting.cooldown_remaining_s, 0)
            self.assertFalse(waiting.env_stalled)
            self.assertFalse(waiting.cooldown_blocked)  # No failure escalation for deliberate backoff.
            return waiting

        waiting = exhaust_without_discoveries(0.5)
        self.now = 1
        next_wait = planner.select(state, [])
        self.assertIsNone(next_wait.skill, next_wait.reason)
        self.assertEqual(next_wait.cooldown_remaining_s, waiting.cooldown_remaining_s - 1)

        memo_for(state).record_landmark("village", (129, 64, 8))
        exhaust_without_discoveries(128.5)  # Discovery reopens the budget without waiting for the timer.

        self.now = 30
        self.assert_dispatch(planner.select(state, []), "smelt_iron")

    def test_dry_routine_exploration_retries_only_once_per_backoff(self):
        planner = RulePlanner(ledger=(), registry={name: REGISTRY[name] for name in ("survey_island", "scout_island")},
                              clock=lambda: self.now)
        _, state = self.ready_stone_world(cobblestone=64).session()
        for name in ("survey_island", "scout_island") * 2:
            self.assert_dispatch(planner.choose(state), name)
            planner.record_skill_outcome(name, ok=True)

        waiting = planner.choose(state)
        self.assertIsNone(waiting.skill)
        self.assertGreater(waiting.cooldown_remaining_s, 0)
        self.now += waiting.cooldown_remaining_s
        self.assert_dispatch(planner.choose(state), "survey_island")
        self.assertIsNone(planner.choose(state).skill)  # A dry retry does not reopen a four-dispatch burst.

    def test_no_startable_ranked_goal_caps_routine_scout_in_same_chunk(self):
        goal = next(g for g in GOALS if g.id == "use_lodestone")
        registry = {name: REGISTRY[name] for name in (goal.skill, "scout_island")}
        planner = RulePlanner(registry, ledger=(goal,), clock=lambda: self.now)
        # Pass the basic mineral-stock gate, but leave lodestone stone materials short.
        world = GridWorld(items={"iron_pickaxe": 1, "crafting_table": 1, "iron_ingot": 5, "redstone": 1})
        world.st.update(is_day=True, time_of_day=1000)
        _, state = world.session()

        def choose_at(x):
            world.st["pos"][0] = x
            state.set_status(world.status())
            return planner.choose(state)

        for x in (0.5, 1.5):
            decision = choose_at(x)
            self.assertTrue(decision.routine_fallback, decision.reason)
            self.assertEqual((decision.skill.name, decision.skill.args["radius"]), ("scout_island", 36))

        for x in (2.5, 15.5):
            decision = choose_at(x)
            self.assertIsNone(decision.skill)
            self.assertTrue(decision.env_stalled)
            self.assertEqual(decision.blocked_goal_id, goal.id)

        self.assertTrue(choose_at(16.5).routine_fallback)
        self.assertIsNone(choose_at(15.5).skill)

        world.items.update(compass=1, lodestone=1)
        state.set_inventory(world.inventory())
        decision = planner.choose(state)
        self.assertIsNotNone(decision.skill, decision.reason)
        self.assertEqual(decision.skill.name, goal.skill)

    def test_explicit_nether_supply_requests_only_the_missing_blast_blocks_at_night(self):
        world = GridWorld(items={"diamond_pickaxe": 1, "cobblestone": 10, "cobbled_deepslate": 5,
                                 "obsidian": 10, "flint_and_steel": 1, "shield": 1, "cooked_beef": 8})
        world.st.update(dimension="overworld", is_day=False, time_of_day=16000)
        _, state = world.session()
        state.completed_advancements = {"minecraft:story/enter_the_nether"}
        state.set_inventory({**world.inventory(), "armor": {
            slot: {"name": item, "count": 1} for slot, item in (
                ("head", "iron_helmet"), ("chest", "iron_chestplate"),
                ("legs", "iron_leggings"), ("feet", "golden_boots"),
            )
        }})
        exposed_skill, _, _ = self.planner.rules._apply_nether_preflight(state, "build_and_enter_portal", {})
        self.assertIsNone(exposed_skill)
        memo_for(state).set_mine_shaft((-2, 66, 0), lowest_y=64, lowest_pos=(0, 64, 0), heading=(1, 0))
        skill, reason, _ = self.planner.rules._apply_nether_preflight(state, "build_and_enter_portal", {})
        self.assertEqual(skill.name, "mine_stone", reason)
        self.assertEqual(skill.args["count"], 1)

    def test_blocked_obsidian_releases_fishing_before_unfunded_diamond_armor(self):
        ids = {"prep_wood", "smelt_iron", "iron_tools", "mine_diamond", "shiny_gear",
               "prep_diamond_pickaxe", "form_obsidian", "enter_the_nether",
               "full_diamond_armor", "fishy_business"}
        planner = CampaignPlanner(strategy="rule", ledger=tuple(g for g in GOALS if g.id in ids),
                                  clock=lambda: self.now)
        planner.rules.completed_advancements.update(
            f"minecraft:story/{goal}" for goal in ("smelt_iron", "iron_tools", "mine_diamond", "shiny_gear")
        )
        world = self.ready_stone_world(diamond_pickaxe=1, fishing_rod=1, water_bucket=1, cooked_beef=4)
        _, state = world.session()
        inv = world.inventory()
        next(item for item in inv["items"] if item["name"] == "diamond_pickaxe")["durability"] = [250, 1561]
        state.set_inventory({**inv, "armor": {"feet": {"name": "diamond_boots"}}})
        memo_for(state).ingest_find_blocks({"blocks": [
            {"name": "lava", "pos": [3, 64, 1], "properties": {"level": 0}},
        ]}, dimension="overworld")

        self.assertEqual(planner.rule_objective(state).goal_id, "form_obsidian")
        planner.record_environment_block(
            make("mine_obsidian", {"count": 1}),
            EnvBlocked("安全来源耗尽，黑曜石实持 0/1", missing_predicate="safe_obsidian_source",
                       searched_volume="nearby", wake_on="chunk_moved"),
            state,
        )
        self.assertEqual(planner.rule_objective(state).goal_id, "fishy_business")

        planner.rules.completed_advancements.add("minecraft:husbandry/fishy_business")
        self.assertIsNone(planner.rule_objective(state))

    def test_shelter_window_defers_surface_iron_pick_even_at_safe_distance(self):
        world = GridWorld(items={"stone_pickaxe": 1, "iron_ingot": 3, "stick": 2})
        world.st.update(is_day=True, time_of_day=12600, nearest_hostile={"name": "zombie", "dist": 11.5})
        _, state = world.session()
        decision = self.planner.select(state, [])
        self.assertEqual(decision.skill.name, "night_shelter")
        world.st["nearest_hostile"]["dist"] = 12.0
        state.set_status(world.status())
        self.assert_dispatch(self.planner.select(state, []), "night_shelter")
        world.st["time_of_day"] = 12599
        state.set_status(world.status())
        selected = self.planner.select(state, []).skill
        self.assertEqual(selected.name, "craft_iron_gear")
        self.assertEqual(selected.args["item"], "iron_pickaxe")
