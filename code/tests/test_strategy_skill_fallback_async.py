"""异步技能兜底：用真实调度器和提示词构造，模型响应走离线传输。"""
from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from mcagent.loop import CampaignPlanner, reset_world_memo
from mcagent.loop.goals import GoalSpec
from mcagent.loop.policy import PlanDecision
from mcagent.loop.starter_skills import CraftGear, GatherWood, MineStone, ScoutIsland
from mcagent.planner import llm as llm_mod
from mcagent.planner import skill_choice
from mcagent.planner.llm import LLMClient, LLMError
from mcagent.runtime import EnvBlocked
from mcagent.skills import Skill, base as skill_base, make
from mcagent.skills.combat import HuntMob
from mcagent.skills.copper_smelt import SmeltCopper
from mcagent.skills.end_rush import FindEndCity
from mcagent.skills.iron import SmeltIron
from mcagent.skills.night_shelter import NightShelter
from mcagent.skills.survival_food import GatherFood
from mcagent.skills.t2_trials_oriented import UnlockTrialVault
from mcagent.skills.t3_biomes import CatchTadpole, ManageWolfArmor, SpyglassObserve
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from tests.test_soak_table_recovery import TableFailureWorld
from tests.test_strategy_convergence import FakeClock, _fresh_state, _ok_json, _wait_worker


class SideRoute(Skill):
    name = "side_route"
    goal = "test:side_route"
    description = "尝试台账外的路线"


class OtherRoute(SideRoute):
    name = "other_route"
    goal = "test:other_route"


class AsyncSkillFallbackTests(unittest.TestCase):
    def setUp(self) -> None:
        for reset in (llm_mod._reset_semaphores, reset_world_memo, skill_base._COOLDOWN.clear):
            reset()
            self.addCleanup(reset)
        self.clock = FakeClock()
        self.enterContext(patch("mcagent.skills.base.time.time", self.clock))
        self.state = _fresh_state()
        self.prompts: list[str] = []
        self.calls: list[dict] = []
        self.reply = {}

    def _inventory(self, **items: int) -> None:
        self.state.set_inventory({"items": [
            {"name": name, "count": count, "slot": slot}
            for slot, (name, count) in enumerate(items.items())
        ]})

    def _planner(self, *classes, ledger=(), target_goal=None, reply="side_route") -> CampaignPlanner:
        self.reply = {"skill": reply, "args": {}}

        def poster(_url, _headers, data, _timeout, _proxy):
            self.prompts.append(json.loads(data)["messages"][-1]["content"])
            if isinstance(self.reply, LLMError):
                raise self.reply
            return _ok_json(self.reply)

        planner = CampaignPlanner(
            strategy="llm", require_iron=False, clock=self.clock,
            registry={cls.name: cls for cls in (*classes, SideRoute)},
            ledger=ledger, target_goal=target_goal,
            llm=LLMClient(key="k", fast_proxy="", poster=poster, clock=self.clock, log=None),
            on_llm_telemetry=self.calls.append,
        )
        self.addCleanup(_wait_worker, planner)
        return planner

    def _select(self, planner, advance=0):
        self.clock.advance(advance)
        decision = planner.select(self.state, [])
        _wait_worker(planner)
        return decision

    def _two_rejections(self, planner):
        self.assertIsNone(self._select(planner).skill)
        self.assertIsNone(self._select(planner, 40).skill)
        self.assertIsNone(self._select(planner).skill)
        self.assertEqual([row["ok"] for row in self.calls[-2:]], [False, False])

    def _expect_immediate_choice(self, planner):
        self.reply = {"skill": "side_route", "args": {}}
        prior = len(self.prompts)
        self.assertIsNone(self._select(planner).skill)
        self.assertEqual(len(self.prompts), prior + 1)
        self.assertEqual(self._select(planner).skill.name, "side_route")

    def test_ready_choice_beats_routine_roaming_after_cooldown(self) -> None:
        self._inventory(oak_log=2, cobblestone=16)
        ScoutIsland().mark_failed(cooldown_s=20)
        planner = self._planner(ScoutIsland)
        self.assertTrue(planner.select(self.state, []).cooldown_blocked)
        _wait_worker(planner)

        self.clock.advance(20)
        decision = planner.select(self.state, [])
        self.assertEqual((decision.source, decision.skill.name), ("llm", "side_route"))
        self.assertEqual(len(self.prompts), 1)

    def test_smelt_iron_choice_survives_async_revalidation(self) -> None:
        self._inventory(stone_pickaxe=1, furnace=1, coal=1)
        self.state.completed_advancements.add("minecraft:story/smelt_iron")
        planner = self._planner(SmeltIron, reply="smelt_iron")
        self.reply["args"] = {"count": 2, "async_lease": False}
        self.assertIsNone(self._select(planner).skill)

        decision = self._select(planner)
        self.assertEqual(decision.source, "llm", self.calls)
        self.assertIsInstance(decision.skill, SmeltIron)
        self.assertEqual(decision.skill.args, {"count": 2, "async_lease": False, "collect_only": False, "stock_only": False})

    def test_rule_only_switches_are_hidden_and_rejected_by_tactical_choice(self) -> None:
        for cls, param in (
            (SmeltCopper, "local_pickup_only"),
            (GatherFood, "shelter_only"),
            (GatherFood, "hay_only"),
            (NightShelter, "mine_refuge_only"),
            (NightShelter, "emergency_bury"),
            (HuntMob, "solo_only"),
        ):
            with self.subTest(skill=cls.name, param=param):
                night = cls is NightShelter
                self.state = _fresh_state(on_ground=True, is_day=not night, time_of_day=16000 if night else 1000)
                self._inventory(stone_sword=1, raw_copper=16, coal=4, furnace=2)
                registry = {cls.name: cls}
                menu = skill_choice.menu(self.state, registry, "offline")
                self.assertIn(f"- {cls.name}(", menu)
                self.assertNotIn(param, menu)
                self.assertNotIn(param, skill_choice.SKILL_SYSTEM_PROMPT)

                choice = {"skill": cls.name, "args": {}}
                skill, errors, _ = skill_choice.resolve_choice(choice, self.state, registry, "offline")
                self.assertIsInstance(skill, cls, errors)
                self.assertIs(skill.args[param], False)
                for value in (True, False):
                    choice["args"] = {param: value}
                    skill, errors, _ = skill_choice.resolve_choice(choice, None, registry, "offline")
                    self.assertIsNone(skill, choice)
                    self.assertTrue(errors, choice)
                self.assertIs(make(cls.name, {param: True}).args[param], True)

    def test_gather_food_menu_and_choice_require_cooking_or_foraging(self) -> None:
        self.state = _fresh_state(on_ground=True, time_of_day=1000)
        self._inventory(stone_sword=1, beef=2, coal=1, furnace=1)
        registry = {GatherFood.name: GatherFood}
        menu = skill_choice.menu(self.state, registry)
        self.assertIn("- gather_food(", menu)
        self.assertIn("cook 与 hunt 不能同时为 false", menu)

        args = {"target_restore": 32, "target_cooked": 0, "cook": False, "hunt": False, "for_wool": False}
        choice = {"skill": GatherFood.name, "args": args}
        for state in (self.state, None):
            with self.subTest(has_state=state is not None):
                skill, errors, cooldown = skill_choice.resolve_choice(choice, state, registry, "live")
                self.assertIsNone(skill)
                self.assertIsNone(cooldown)
                self.assertIn("cook 与 hunt 不能同时为 false", " ".join(errors))
                self.assertIn("cook=true", " ".join(errors))
                self.assertIn("hunt=true", " ".join(errors))

        for enabled in ("cook", "hunt"):
            with self.subTest(enabled=enabled):
                corrected = {**choice, "args": {**args, enabled: True}}
                skill, errors, _ = skill_choice.resolve_choice(corrected, self.state, registry, "live")
                self.assertIsInstance(skill, GatherFood, errors)

        self.assertEqual(make(GatherFood.name, {**args, "hay_only": True}).goal, "survival:gather_hay")

    def test_completed_trial_vault_is_unavailable_and_not_a_cooldown(self) -> None:
        self._inventory(trial_key=1)
        name = UnlockTrialVault.name
        registry = {name: UnlockTrialVault}
        choice = {"skill": name}
        self.assertIsInstance(skill_choice.resolve_choice(choice, self.state, registry, "live")[0], UnlockTrialVault)

        self.state.completed_advancements.add("minecraft:adventure/under_lock_and_key")
        ready, _, held = skill_choice.menu(self.state, registry, include_held=True).partition("\n暂不可启动")
        self.assertNotIn(f"- {name}(", ready)
        self.assertIn(f"- {name}：", held)
        self.assertFalse(skill_choice.has_ready_skill(self.state, registry))

        UnlockTrialVault().mark_failed(cooldown_s=20)
        skill, errors, cooldown = skill_choice.resolve_choice(choice, self.state, registry, "live")
        self.assertIsNone(skill)
        self.assertIn("成就已达成", errors[0])
        self.assertIsNone(cooldown)
        self.assertFalse(skill_choice.cooling_menu_goals(self.state, registry, "live"))

    def test_advancement_earned_after_async_choice_prevents_adoption(self) -> None:
        self._inventory(trial_key=1)
        planner = self._planner(UnlockTrialVault, reply=UnlockTrialVault.name)
        self.assertIsNone(self._select(planner).skill)
        self.assertIn(f"- {UnlockTrialVault.name}(", self.prompts[0])

        self.state.completed_advancements.add("minecraft:adventure/under_lock_and_key")
        self.assertIsNone(self._select(planner).skill)
        self.assertIn("成就已达成", self.calls[-1]["errors"][0])

    def test_advancement_pairs_remain_selectable_until_both_are_done(self) -> None:
        cases = (
            (SpyglassObserve, {"spyglass": 1}, "overworld",
             "minecraft:adventure/spyglass_at_parrot", "minecraft:adventure/spyglass_at_ghast"),
            (CatchTadpole, {"water_bucket": 1}, "overworld",
             "minecraft:husbandry/tadpole_in_a_bucket", "minecraft:husbandry/froglights"),
            (ManageWolfArmor, {"shears": 1, "armadillo_scute": 1}, "overworld",
             "minecraft:husbandry/remove_wolf_armor", "minecraft:husbandry/repair_wolf_armor"),
            (FindEndCity, {"ender_pearl": 1}, "the_end",
             "minecraft:end/find_end_city", "minecraft:end/elytra"),
        )
        for cls, inventory, dimension, first, second in cases:
            self.state = _fresh_state(dimension=dimension)
            self._inventory(**inventory)
            registry = {cls.name: cls}
            for completed, blocked in (({first}, False), ({second}, False), ({first, second}, True)):
                with self.subTest(skill=cls.name, completed=completed):
                    self.state.completed_advancements = completed
                    ready = skill_choice.menu(self.state, registry).partition("\n暂不可启动")[0]
                    self.assertEqual(f"- {cls.name}(" in ready, not blocked)
                    skill, errors, _ = skill_choice.resolve_choice({"skill": cls.name}, self.state, registry, "live")
                    if blocked:
                        self.assertIsNone(skill)
                        self.assertIn("成就已达成", errors[0])
                    else:
                        self.assertIsInstance(skill, cls, errors)

    def test_ready_choice_does_not_override_episode_stop(self) -> None:
        goal = GoalSpec("need_wood", "补木", "T1", 5, "gather_wood", stage="graduated", max_fails_per_ep=1)
        GatherWood().mark_failed(cooldown_s=20)
        planner = self._planner(GatherWood, ledger=(goal,), target_goal=goal.id)
        self.assertTrue(planner.select(self.state, []).cooldown_blocked)
        _wait_worker(planner)

        self.assertEqual(len(self.prompts), 1)
        planner.record_skill_outcome("gather_wood", ok=False)
        decision = planner.select(self.state, [])
        self.assertTrue(decision.stop_episode)
        self.assertIsNone(decision.skill)

    def test_active_rule_progress_does_not_dispatch_skill_fallback(self) -> None:
        goal = GoalSpec("need_wood", "补木", "T1", 5, "gather_wood", stage="graduated")
        planner = self._planner(GatherWood, ledger=(goal,))
        decision = planner.select(self.state, [])
        self.assertEqual((decision.source, decision.skill.name), ("rule", "gather_wood"))
        _wait_worker(planner)
        self.assertEqual(self.prompts, [])

    def _stocked_night_mine(self) -> None:
        self.state = _fresh_state(pos=[0.5, 23.0, 0.5], on_ground=True, is_day=False, time_of_day=16000)
        memo_for(self.state).set_mine_shaft((0, 64, 0), lowest_y=23, lowest_pos=(0, 23, 0))
        self.state.set_inventory({"items": [
            {"name": "stone_pickaxe", "count": 1, "slot": 0},
            *({"name": "cobblestone", "count": 64, "slot": slot} for slot in range(1, 5)),
        ]})

    def test_day_wake_idle_does_not_dispatch_skill_fallback(self) -> None:
        self._stocked_night_mine()
        planner = self._planner()
        for advance in (0, 40):
            decision = self._select(planner, advance)
            self.assertIsNone(decision.skill)
            self.assertEqual(decision.idle_wake_on, "day")
            self.assertEqual(self.prompts, [])

    def test_day_wake_idle_does_not_adopt_ready_skill_fallback(self) -> None:
        self._stocked_night_mine()
        planner = self._planner()
        with patch.object(planner.rules, "choose", return_value=PlanDecision(None, "idle", "无战术技能")):
            first = self._select(planner)
            self.assertTrue(first.filler)
            self.assertEqual(first.skill.name, "idle_ore")
        self.assertEqual(len(self.prompts), 1)

        decision = self._select(planner)
        self.assertIsNone(decision.skill)
        self.assertEqual(decision.idle_wake_on, "day")

    def test_shortest_cooldown_of_eligible_gather_fallback_defers_dispatch(self) -> None:
        self._inventory(wooden_pickaxe=1)
        long = GoalSpec("need_stone", "补石", "T1", 30, "mine_stone", stage="graduated")
        short = GoalSpec(
            "need_material", "补前置", "T1", 5, "missing_skill", stage="graduated",
            prereq_items=("oak_log>=1",), gather_fallbacks=(("oak_log>=1", "gather_wood", ()),),
        )
        MineStone().mark_failed(cooldown_s=30)
        GatherWood().mark_failed(cooldown_s=10)
        planner = self._planner(GatherWood, MineStone, ledger=(long, short))
        self.assertTrue(planner.select(self.state, []).cooldown_blocked)
        _wait_worker(planner)
        self.assertEqual(self.prompts, [])

        self.clock.advance(10)
        self.assertEqual(planner.select(self.state, []).skill.name, "gather_wood")

    def test_short_roaming_cooldown_defers_dispatch(self) -> None:
        self._inventory(oak_log=2, cobblestone=16)
        ScoutIsland().mark_failed(cooldown_s=10)
        planner = self._planner(ScoutIsland)
        self.assertTrue(planner.select(self.state, []).cooldown_blocked)
        _wait_worker(planner)
        self.assertEqual(self.prompts, [])

    def test_saturated_menu_has_goal_hint_and_rejected_choice_retries_once_with_reason(self) -> None:
        self._inventory(oak_log=10, birch_planks=24, cobblestone=30, cobbled_deepslate=18, wooden_pickaxe=1)
        goal = GoalSpec("reach_target", "目标", "T1", 5, "missing_skill", stage="graduated")
        planner = self._planner(GatherWood, MineStone, ledger=(goal,), reply="gather_wood")
        self.assertIsNone(planner.select(self.state, ["上次路线不可达"]).skill)
        _wait_worker(planner)
        self.assertIsNone(planner.select(self.state, []).skill)

        # 同一次决策内被拒后带原因重选一次；第二次仍被拒才退回规则，不再周期重试。
        self.assertEqual(len(self.prompts), 2)
        self.assertIn("上次输出被校验拒绝", self.prompts[1])
        prompt = self.prompts[0]
        self.assertIn("当前目标指引：优先推进 reach_target", prompt)
        self.assertIn("- side_route(", prompt)
        self.assertNotIn("- gather_wood(", prompt)
        self.assertNotIn("- mine_stone(", prompt)
        self.assertEqual([(row["ok"], row["attempts"]) for row in self.calls], [(False, 2)])

    def test_two_capability_rejections_pause_without_periodic_retry_and_pickup_wakes(self):
        self._inventory(stick=2, cobblestone=16, crafting_table=1)
        planner = self._planner(CraftGear, reply="crafting_table")
        self.assertIsNone(self._select(planner).skill)
        self.reply = {"skill": "craft_gear", "args": {"item": "stick"}}
        self.assertIsNone(self._select(planner, 40).skill)
        self.assertIsNone(self._select(planner).skill)
        self.assertIn("收到 'crafting_table'", self.calls[0]["errors"][0])
        self.assertIn("在参数", self.calls[1]["errors"][0])

        # Same recovery cell and contents: neither sub-block motion nor missing data is a wakeup.
        self.state.set_status({**self.state.snapshot(), "pos": [123.75, 64, -456.25]})
        self._inventory(crafting_table=1, cobblestone=16, stick=2)
        self.assertIsNone(self._select(planner, 240).skill)
        self.state.invalidate_inventory()
        self.assertIsNone(self._select(planner, 240).skill)
        self._inventory(stick=2, cobblestone=16, crafting_table=1)
        self.assertIsNone(self._select(planner, 240).skill)
        # 两次派发各自被拒后带原因重选一次（每次 2 次调用），派发之间仍不周期重试。
        self.assertEqual(len(self.prompts), 4)

        self._inventory(stick=2, cobblestone=16, crafting_table=1, oak_log=1)
        self._expect_immediate_choice(planner)

    def test_confirmed_recovery_context_changes_wake_immediately(self):
        for update in (
            {"pos": [123.5, 40.0, -457.25]},  # Same chunk, adjacent cell (negative z).
            {"dimension": "the_nether"},
            {"last_death": {"t": 10_000}},
            {"is_day": False},
            {"time_of_day": 12600},  # Shelter window opens before is_day flips.
        ):
            with self.subTest(update=update):
                self.state = _fresh_state(time_of_day=12599, pos=[123.5, 40.0, -456.5])
                planner = self._planner(reply="crafting_table")
                self._two_rejections(planner)
                self.state.set_status({**self.state.snapshot(), **update})
                self._expect_immediate_choice(planner)

    def test_environment_unblock_wakes_without_movement_or_inventory_change(self):
        planner = self._planner(reply="crafting_table")
        memo = memo_for(self.state)
        memo.record_survey_spiral_block(tuple(self.state.pos), dimension="overworld")
        planner.record_environment_block(GatherWood(), EnvBlocked(
            "外扩受阻", missing_predicate="survey_spiral_ready",
            searched_volume="最近扇区", wake_on="survey_spiral_ready",
        ), self.state)
        self._two_rejections(planner)

        memo.clear_survey_spiral_block(dimension="overworld")
        self._expect_immediate_choice(planner)

    def test_in_flight_choice_cannot_switch_to_another_recipe_at_the_same_blocked_table(self):
        world = TableFailureWorld(items={"oak_planks": 3, "stick": 2, "cobblestone": 16})
        world.st.update(dimension="overworld", is_day=True, time_of_day=1000)
        ex, self.state = world.session()
        planner = self._planner(CraftGear)
        self.reply = {"skill": "craft_gear", "args": {"item": "stone_pickaxe"}}
        self.assertIsNone(self._select(planner).skill)
        self.assertIn("stone_pickaxe", self.prompts[0].split("暂不可启动", 1)[0])

        wooden = CraftGear(item="wooden_pickaxe")
        with self.assertRaises(EnvBlocked) as raised:
            drive(wooden, ex, self.state)
        planner.record_environment_block(wooden, raised.exception, self.state)
        self.assertIsNone(self._select(planner).skill)
        self.assertFalse(self.calls[-1]["ok"])
        self.assertEqual(ex.acts, ["move_to"])

        self.assertIsNone(self._select(planner, 40).skill)
        self.assertNotIn("- craft_gear(", self.prompts[-1].split("暂不可启动", 1)[0])
        self.assertIsNone(self._select(planner).skill)

        world.items["crafting_table"] = 1
        self.state.set_inventory(world.inventory())
        self.assertIsNone(self._select(planner).skill)
        recovered = self._select(planner)
        self.assertEqual((recovered.source, recovered.skill.goal), ("llm", "craft:stone_pickaxe"))

    def test_existing_menu_candidate_cooldown_wakes_without_other_change(self):
        OtherRoute().mark_failed(cooldown_s=45)
        planner = self._planner(OtherRoute, reply="crafting_table")
        self._two_rejections(planner)
        self.assertIsNone(self._select(planner, 4).skill)
        self.reply = {"skill": "other_route", "args": {}}
        self.assertIsNone(self._select(planner, 1).skill)
        self.assertEqual(len(self.prompts), 5)
        self.assertEqual(self._select(planner).skill.name, "other_route")

    def test_rejected_parameterized_candidate_can_wake_when_its_cooldown_ends(self):
        self._inventory(oak_planks=2)
        CraftGear(item="stick").mark_failed(cooldown_s=45)
        planner = self._planner(CraftGear)
        self.reply = {"skill": "craft_gear", "args": {"item": "stick"}}
        self._two_rejections(planner)
        self.assertIsNone(self._select(planner, 4).skill)
        self.assertIsNone(self._select(planner, 1).skill)
        self.assertEqual(len(self.prompts), 5)
        self.assertEqual(self._select(planner).skill.args, {"item": "stick"})

    def test_incomplete_observation_does_not_contribute_to_pause(self):
        planner = self._planner(reply="crafting_table")
        self.assertIsNone(self._select(planner).skill)
        self.state.invalidate_inventory()
        self.assertIsNone(self._select(planner, 40).skill)
        self._inventory()
        self.assertIsNone(self._select(planner, 80).skill)
        self.assertIsNone(self._select(planner, 160).skill)
        self.assertIsNone(self._select(planner, 240).skill)
        self.assertEqual(len(self.prompts), 8)

    def test_in_flight_rejection_does_not_delay_recovery_in_new_cell(self):
        planner = self._planner(reply="crafting_table")
        self.assertIsNone(self._select(planner).skill)
        self.state.set_status({**self.state.snapshot(), "pos": [123.5, 65.0, -456.5]})
        self._expect_immediate_choice(planner)

    def test_model_timeout_breaks_rejection_streak_but_keeps_time_backoff(self):
        planner = self._planner(reply="crafting_table")
        self.assertIsNone(self._select(planner).skill)
        self.reply = LLMError("simulated timeout", kind="timeout")
        self.assertIsNone(self._select(planner, 40).skill)
        self.assertIsNone(self._select(planner, 79).skill)
        # 校验拒绝会补问一次（2 次调用）；超时只记一次传输失败，不额外补问。
        self.assertEqual(len(self.prompts), 3)
        self.assertIn("simulated timeout", self.calls[1]["errors"][0])

        self.reply = {"skill": "workbench", "args": {}}
        self.assertIsNone(self._select(planner, 1).skill)
        self.assertIsNone(self._select(planner, 160).skill)
        self.assertIsNone(self._select(planner, 240).skill)
        self.assertEqual(len(self.prompts), 7)
