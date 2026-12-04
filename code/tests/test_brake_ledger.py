"""Offline regression: the loop records failures and planning reacts locally."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mcagent.loop import CampaignPlanner, GoalSpec, LoopConfig, MainLoop, SoakObserver
from mcagent.loop import brake_ledger
from mcagent.loop.policy import PlanDecision, RulePlanner
from mcagent.loop.starter_skills import CraftGear, EatFood, ScoutIsland, reset_world_memo
from mcagent.runtime import EnvBlocked, Replan, State
from mcagent.skills import Skill
from mcagent.skills import base as skill_base
from mcagent.skills.base import rec
from mcagent.skills.iron import _exhausted_shafts_for
from mcagent.skills.iron_gear import CraftIronGear
from mcagent.skills.mine_return import record_mine_trail
from mcagent.skills.nether import BuildAndEnterPortal, MineObsidian
from mcagent.skills.recipes import CraftWindowFault
from mcagent.skills.shelter_site import ShelterTerrainBlocked
from mcagent.skills.survival_food import GatherFood
from mcagent.skills.testing import drive
from mcagent.skills.workstations import MineTableUnavailable, TempStationUnavailable
from test_cooldown_state_machine import _FakeClock, _patch_clock, _StubClient, _StubExecutor
from tests.test_loop_soak import RichGridWorld
from tests.test_phase1_mine_return_shelter_death import _MineWorld


class _DiamondWork(Skill):
    name = "mine_diamond"
    goal = "acq:diamond"


class _Work(Skill):
    name = "brake_work"
    goal = "brake:work"
    cooldown_s = 0

    def run(self, ex, state):
        yield rec("work")
        ex.client.clock.advance(2)
        if ex.client.preemptions:
            ex.client.preemptions -= 1
            ex._preempt_epoch = getattr(ex, "_preempt_epoch", 0) + 1
        raise Replan(f"站位受阻 (12, 64, -3.5)，共 {int(state.status_at)} 次")


class _Fix(Skill):
    name = "brake_fix"
    goal = "brake:fix"


class _Client(_StubClient):
    def status(self):
        return {**super().status(), "on_ground": True}


class _Scout(ScoutIsland):
    def run(self, ex, state):
        ex.client.pos[0] += ex.client.relocate_distance
        yield rec("move_to")


class BrakeLedgerTests(unittest.TestCase):
    def setUp(self):
        self.clock = _FakeClock()
        self.state = State()
        self.move(0)
        self.inventory()
        self.goal = GoalSpec("brake_goal", "brake", "T1", 5, _Work.name,
                             done_items=("iron_ingot>=1",), stage="graduated")
        self.registry = {cls.name: cls for cls in (_Work, _Fix, _Scout)}
        self.rules = RulePlanner(self.registry, (self.goal,), target_goal=self.goal.id, clock=self.clock)

    def move(self, x, z=0, **overrides):
        self.state.set_status(dict({"pos": [x, 64, z], "dimension": "overworld", "username": "first",
                                    "alive": True, "ready": True, "on_ground": True, "is_day": True}, **overrides))

    def inventory(self, **counts):
        self.state.set_inventory({"items": [{"name": k, "count": v} for k, v in counts.items()]})

    def record(self, name=_Work.name, message="站位受阻 (12, 64, -3.5)，共 2 次", *, code="stalled",
               outcome="replan", error=None, safety_return=False, main_path=False, **kwargs):
        return brake_ledger.record_failure(self.state, name, outcome, code, message, error,
                                           now=self.clock(), safety_return=safety_return, main_path=main_path, **kwargs)

    def banned(self, name=_Work.name):
        return brake_ledger.area_banned(name, self.state, now=self.clock())

    def shaft(self):
        self.move(0.5, 0.5, pos=[0.5, 40, 0.5])
        record_mine_trail(self.state, [(2.5, 42, 0.5), (1.5, 41, 0.5), (0.5, 40, 0.5)],
                          scope=self.state.world_scope(), dry_descent=True, surface_entry=True)

    def test_mining_bands_are_separate_but_food_still_uses_horizontal_region(self):
        for y in (40, 30, 20):
            self.move(0, pos=[0, y, 0])
            self.record("mine_diamond", main_path=True)
            self.record("gather_food")
        self.assertFalse(self.banned("mine_diamond"))
        self.assertTrue(self.banned("gather_food"))
        self.assertIsNone(brake_ledger.take_response(self.state, now=self.clock()))

    def test_mining_ban_height_boundary_is_inclusive(self):
        for y in (40, 32, 40):
            self.move(0, pos=[0, y, 0])
            self.record("smelt_iron")
        self.move(12, pos=[12, 32, 0])
        self.assertTrue(self.banned("smelt_iron"))
        self.move(12, pos=[12, 31, 0])
        self.assertFalse(self.banned("smelt_iron"))

    def test_dispatch_redirects_blocked_miner_without_banning_it(self):
        self.shaft()
        self.registry[_DiamondWork.name] = _DiamondWork
        error = EnvBlocked("站位受阻", missing_predicate="reachable_diamond", wake_on="chunk_moved",
                           searched_volume="原井底")
        skill = _DiamondWork()
        for n in range(1, 5):
            self.rules.record_environment_block(skill, error, self.state)
            response = self.record(skill.name, str(error), error=error, outcome="env_blocked", main_path=True)
            if n < 3:
                self.assertIsNone(response)
                continue
            self.assertEqual(response.payload()["action"], "shaft_redirect")
            self.assertFalse(self.banned(skill.name))
            decision = self.rules._choose_brake_response(self.state)
            self.assertEqual(decision.skill.name, skill.name)
            self.assertEqual(decision.skill.shaft_redirect, n)

        self.assertEqual(self.record(skill.name, str(error), error=error, main_path=True).action, "area_ban")
        self.assertEqual(brake_ledger.take_response(self.state, now=self.clock()).action, "relocate")
        self.assertTrue(self.banned(skill.name))

    def test_started_shaft_redirect_escalates_only_without_progress(self):
        self.registry[_DiamondWork.name] = _DiamondWork
        for displacement, gained in ((0, 0), (1, 0), (2, 0), (0, 1)):
            with self.subTest(displacement=displacement, gained=gained):
                self.state = State()
                self.inventory(diamond=2)
                self.move(0, pos=[0.5, -13, 0.5])
                record_mine_trail(self.state, [(3.5, -10, 0.5), (2.5, -11, 0.5),
                                               (1.5, -12, 0.5), (0.5, -13, 0.5)],
                                  scope=self.state.world_scope(), dry_descent=True, surface_entry=True)

                def blocked(**kwargs):
                    error = EnvBlocked(f"钻石现持 {self.state.count('diamond')}/4，已停在可观察范围内",
                                       missing_predicate="reachable_diamond", wake_on="chunk_moved",
                                       searched_volume="原井底")
                    return self.record(_DiamondWork.name, str(error), code="env_blocked", outcome="env_blocked",
                                       error=error, main_path=True, **kwargs)

                for _ in range(3):
                    response = blocked()
                self.assertEqual(response.action, "shaft_redirect")
                decision = self.rules._choose_brake_response(self.state)
                brake_ledger.start_redirect(self.state, decision.skill)
                self.move(displacement, pos=[displacement + 0.5, -13 + displacement, 0.5])
                self.inventory(diamond=2 + gained)
                response = blocked(shaft_redirect=decision.skill.shaft_redirect)
                self.assertEqual(response.n, 4)
                if displacement <= 1 and not gained:
                    self.assertEqual(response.action, "area_ban")
                    self.assertTrue(self.banned(_DiamondWork.name))
                    self.assertEqual(brake_ledger.take_response(self.state, now=self.clock()).action, "relocate")
                else:
                    self.assertEqual(response.action, "shaft_redirect")
                    self.assertFalse(self.banned(_DiamondWork.name))

    def test_exhausted_current_shaft_skips_redirect_and_relocation_survives_ascent(self):
        self.shaft()
        client = _Client()
        _exhausted_shafts_for(client, "overworld").add((0, 0))
        for _ in range(3):
            response = self.record("smelt_iron", client=client, main_path=True)
        self.assertEqual(response.action, "area_ban")
        request = brake_ledger.take_response(self.state, now=self.clock())
        self.assertEqual(request.action, "relocate")
        brake_ledger.defer_relocation(self.state, request, returning=True)
        self.move(20)
        self.assertEqual(brake_ledger.take_response(self.state, now=self.clock()).action, "relocate")

    def test_only_current_recorded_workings_can_redirect(self):
        self.shaft()
        self.move(4, pos=[4, 38, 0])
        for _ in range(3):
            self.record("mine_diamond", main_path=True)
        self.assertEqual(brake_ledger.take_response(self.state, now=self.clock()).action, "relocate")

    def test_inventory_full_never_redirects_or_bans_a_mine_worksite(self):
        cases = (
            ("replan", "背包已满，先腾格再挖钻"),
            ("replan", "物品栏已满"),
            ("replan", "无处拾取"),
            ("replan", "先腾格"),
            ("inventory_full", "cannot take output"),
        )
        for code, message in cases:
            for stock in ({}, {"andesite": 64}):
                with self.subTest(code=code, message=message, stock=stock):
                    self.state = State()
                    self.shaft()
                    self.inventory(**stock)
                    for n in range(1, 6):
                        response = self.record("mine_diamond", message, code=code, main_path=True)
                        pending = brake_ledger.take_response(self.state, now=self.clock())
                        if stock and n <= 2:
                            self.assertEqual(pending.remedy, ("drop_junk", {}))
                            self.assertEqual(response.action, "remedy")
                        else:
                            self.assertIsNone(response)
                            self.assertIsNone(pending)
                        self.assertFalse(self.banned("mine_diamond"))

    def test_missing_pick_without_materials_counts_toward_shaft_redirect(self):
        cases = (
            ("mine_diamond", {"iron_ingot": 0, "stick": 2}),
            ("mine_stone", {"cobblestone": 2, "stick": 2}),
            ("mine_stone", {"cobblestone": 3, "stick": 1}),
        )
        for name, stock in cases:
            with self.subTest(name=name, stock=stock):
                self.state = State()
                self.shaft()
                self.inventory(**stock)
                for _ in range(2):
                    self.assertIsNone(self.record(name, "开凿须保留原出口的镐耐久", main_path=True))
                response = self.record(name, "开凿须保留原出口的镐耐久", main_path=True)
                self.assertEqual((response.action, response.n), ("shaft_redirect", 3))

    def test_pick_failures_only_queue_replacement_and_do_not_seed_area_bans(self):
        self.shaft()
        self.inventory(iron_ingot=3, stick=2)
        for code, message in (("miningtoolunavailable", "tool lost"), ("replan", "耐久不足"),
                              ("replan", "请补镐"), ("replan", "无所需镐")):
            for _ in range(3):
                response = self.record("mine_diamond", message, code=code, main_path=True)
                self.assertEqual(response.action, "remedy")
                self.assertEqual(response.remedy, ("craft_gear", {"item": "iron_pickaxe"}))
            self.assertFalse(self.banned("mine_diamond"))
            self.assertEqual(brake_ledger.take_response(self.state, now=self.clock()).action, "remedy")
            self.assertIsNone(brake_ledger.take_response(self.state, now=self.clock()))

    def test_missing_iron_pick_crafts_at_the_shaft_before_surface_return(self):
        world = _MineWorld(pos=(0.5, 40, 0.5), blocks={(0, 39, 0): "stone", (1, 40, 0): "crafting_table"},
                           items={"iron_ingot": 3, "stick": 2})
        ex, state = world.session()
        record_mine_trail(state, [(2.5, 42, 0.5), (1.5, 41, 0.5), (0.5, 40, 0.5)],
                          scope=state.world_scope(), dry_descent=True, surface_entry=True)
        rules = RulePlanner({CraftGear.name: CraftGear, ScoutIsland.name: ScoutIsland}, ledger=(), clock=self.clock)
        brake_ledger.record_failure(state, "mine_diamond", "replan", "miningtoolunavailable", "无所需镐", None,
                                   now=self.clock(), main_path=True)
        decision = rules.choose_survival_or_safe_mode(state)
        drive(decision.skill, ex, state)
        self.assertEqual(state.count("iron_pickaxe"), 1)
        self.assertEqual(ex.acts, ["craft"])

    def test_second_failure_resolves_and_dispatches_one_remedy(self):
        error = EnvBlocked("站位受阻", missing_predicate="table", wake_on="cell_or_inventory_changed",
                           searched_volume="近场")
        with patch.object(brake_ledger, "remedy_for", return_value=(_Fix.name, {})):
            self.assertIsNone(self.record())
            self.clock.advance(899)
            self.move(3, 4)
            self.record(message="站位受阻 [-20, 70, 81]，共 4 次", error=error, outcome="env_blocked")
        self.assertIsInstance(self.rules.choose(self.state).skill, _Fix)
        self.assertIsInstance(self.rules.choose(self.state).skill, _Work)

    def test_shelter_flat_site_failure_has_no_remedy(self):
        reason = "选址预算内未找到平坦或可轻量整平的干燥 5×5 避难所地基"
        self.assertIsNone(brake_ledger.remedy_for("build_spawn_shelter", reason, None))

    def test_repeated_shelter_flat_site_failure_skips_remedy_but_keeps_area_ban(self):
        name = "build_spawn_shelter"
        error = ShelterTerrainBlocked((0, 64, 0))
        reason = str(error)
        for is_day in (True, False):
            with self.subTest(is_day=is_day):
                self.state = State()
                self.move(0, is_day=is_day)
                for _ in range(2):
                    self.assertIsNone(self.record(name, reason, error=error, outcome="env_blocked"))
                self.assertIsNone(brake_ledger.take_response(self.state, now=self.clock()))
                self.assertEqual(self.record(name, reason, error=error, outcome="env_blocked").action, "area_ban")

    def test_failed_local_site_search_skips_remedy_even_with_supplies(self):
        cases = (
            ("idle_gear", "无可达工作台或安全工位", ""),
            ("smelt_copper", "附近没有可达空炉或安全放炉位", "station_ready:furnace"),
            ("craft_gear", "当前站位没有可达工作台或可安全放台的空位", ""),
            ("craft_gear", "井下有就地放台材料，但当前站位没有安全工位", "station_ready:crafting_table"),
            ("craft_gear", "当前站位无法安全就地补造 iron_pickaxe", "station_ready:crafting_table"),
            ("build_spawn_shelter", "多个避难所地基不可达或无法试放", "shelter_site_access"),
            ("build_spawn_shelter", "避难所地基不可达，落点不稳", "shelter_site_access"),
        )
        self.inventory(crafting_table=1, furnace=1)
        for name, reason, predicate in cases:
            with self.subTest(name=name, reason=reason):
                error = {"missing_predicate": predicate} if predicate else None
                self.assertIsNone(brake_ledger.remedy_for(name, reason, error, state=self.state, is_night=True))

    def test_repeated_station_failure_does_not_queue_remedy_from_truncated_reason(self):
        self.inventory(crafting_table=1)
        reason = "工作台不可用：" + "近处同高度没有可达站位，" * 6 + "当前站位没有可安全放台的空位"
        for _ in range(2):
            self.assertIsNone(self.record("craft_gear", reason))
        self.assertIsNone(brake_ledger.take_response(self.state, now=self.clock()))

    def test_sealed_shelter_blocks_local_remedies_even_with_supplies(self):
        self.inventory(crafting_table=1, furnace=1, dirt=1)
        cases = (
            ("craft_gear", "附近缺少可用工作台", "crafting_table"),
            ("smelt_copper", "附近没有可达空炉", "furnace"),
            ("return_to_surface", "返表落点不稳", "footing"),
            ("descend_canopy", "没有可确认的树冠脱困短阶或安全落点", "leaves"),
        )
        for name, reason, condition in cases:
            with self.subTest(condition=condition):
                self.state.set_sealed_shelter({"pos": self.state.pos, "dim": "overworld"})
                for _ in range(2):
                    self.assertIsNone(self.record(name, reason))
                self.assertIsNone(brake_ledger.take_response(self.state, now=self.clock()))
                self.state.set_sealed_shelter(None)
                self.assertEqual(brake_ledger.remedy_for(name, reason, None, state=self.state),
                                 ("remedy_condition", {"condition": condition}))

    def test_station_remedy_requires_the_station_or_enough_recipe_materials(self):
        for condition, reason, stocks in (
            ("crafting_table", "附近缺少可用工作台",
             ({"oak_planks": 3}, {"birch_planks": 4}, {"crafting_table": 1})),
            ("furnace", "附近没有可达空炉",
             ({"cobblestone": 7}, {"cobbled_deepslate": 8}, {"furnace": 1})),
        ):
            for stock, expected in zip(stocks, (None, condition, condition)):
                with self.subTest(condition=condition, stock=stock):
                    self.state = State()
                    self.move(0)
                    self.inventory(**stock)
                    self.assertIsNone(self.record("smelt_copper", reason))
                    self.record("smelt_copper", reason)
                    response = brake_ledger.take_response(self.state, now=self.clock())
                    if expected is None:
                        self.assertIsNone(response)
                    else:
                        self.assertEqual(response.remedy, ("remedy_condition", {"condition": expected}))

    def test_canopy_failure_without_pads_does_not_queue_leaf_descent(self):
        self.inventory(oak_planks=64)
        reason = "没有可确认的树冠脱困短阶或安全落点"
        for _ in range(2):
            self.assertIsNone(self.record("descend_canopy", reason))
        self.assertIsNone(brake_ledger.take_response(self.state, now=self.clock()))

    def test_third_failure_bans_from_first_site_not_last_and_expires(self):
        self.record()
        self.move(6)
        self.record()
        self.move(12)
        self.record()
        self.assertTrue(self.banned())
        self.assertIsNone(self.rules._try_make(_Work.name, {}, self.state, ignore_cooldown=True))
        self.assertNotIsInstance(self.rules.choose(self.state).skill, _Work)
        self.move(13)
        self.assertFalse(self.banned())
        self.move(0)
        self.clock.advance(599)
        self.assertTrue(self.banned())
        self.clock.advance(1)
        self.assertFalse(self.banned())
        self.assertIsInstance(self.rules._try_make(_Work.name, {}, self.state), _Work)

    def test_ban_extensions_cap_even_when_a_trial_finishes_during_the_ban(self):
        for _ in range(3):
            self.record()
        self.clock.advance(1)
        self.assertEqual(self.record().until, self.clock() + 1200)
        self.assertEqual(self.record().until, self.clock() + 1800)
        self.assertEqual(self.record().until, self.clock() + 1800)

    def test_rolling_window_reason_error_code_skill_and_distance_are_independent(self):
        self.record()
        self.clock.advance(901)
        self.record()
        self.record(message="缺炉位")
        self.record(code="path_not_found")
        self.record(name=_Fix.name)
        self.move(12, 1)
        self.record()
        self.assertFalse(self.banned())
        self.move(0)
        self.record()
        self.assertFalse(self.banned())
        self.record()
        self.assertTrue(self.banned())

    def test_scope_changes_do_not_inherit_bans_or_pending_responses(self):
        for change in ({"username": "second"}, {"dimension": "the_nether"}, {"alive": False}):
            with self.subTest(change=change):
                self.state = State()
                self.move(0)
                for _ in range(3):
                    self.record()
                self.assertTrue(self.banned())
                self.move(0, **change)
                self.assertFalse(self.banned())
                self.assertIsNone(self.record())

    def test_lifesaving_exemptions_and_canopy_retry(self):
        for name in ("emergency_escape", "night_shelter", "eat_food", "return_to_surface", "descend_canopy"):
            with self.subTest(name=name):
                for _ in range(2):
                    self.record(name, safety_return=True)
                self.assertFalse(self.banned(name))
                self.record(name, safety_return=True)
                self.assertEqual(self.banned(name), name == "descend_canopy")
        self.record("return_to_surface")
        self.assertTrue(self.banned("return_to_surface"))
        self.assertFalse(brake_ledger.area_banned("return_to_surface", self.state, now=self.clock(), safety_return=True))

    def test_surface_return_safety_interruptions_do_not_ban_or_relocate(self):
        name = "return_to_surface"
        for code, message in (
            ("interrupted", "返表遇险，交还安全调度"),
            ("interrupted", "action stopped"),
            ("replan", "返表遇险"),
            ("replan", "交还安全调度"),
        ):
            with self.subTest(code=code, message=message):
                self.state = State()
                self.shaft()
                self.inventory(stone_pickaxe=1)
                for _ in range(3):
                    response = self.record(name, message, code=code, safety_return=False, main_path=True)
                self.assertFalse(self.rules.brake_blocks(name, self.state))
                self.assertIsNone(response)
                self.assertIsNone(brake_ledger.take_response(self.state, now=self.clock()))

    def test_outcomes_that_do_not_count(self):
        for outcome in ("completed", "safety_preempted", "session_interrupted"):
            for _ in range(3):
                self.record(outcome=outcome)
        self.record()
        self.record()
        self.assertFalse(self.banned())
        self.record()
        self.assertTrue(self.banned())

    def test_portal_pair_yields_to_scoring_work_despite_chunk_and_short_wakes(self):
        build = GoalSpec("portal_work", "portal", "T1", 10, BuildAndEnterPortal.name,
                         skill_args=(("build_only", True),), done_advancements=("minecraft:story/enter_the_nether",),
                         stage="graduated")
        mine = GoalSpec("obsidian_work", "obsidian", "T1", 9, MineObsidian.name,
                        done_advancements=("minecraft:story/form_obsidian",), stage="graduated")
        registry = {cls.name: cls for cls in (BuildAndEnterPortal, MineObsidian, _Work)}
        for goal, predicate in ((build, "safe_portal_site"), (mine, "safe_obsidian_source")):
            with self.subTest(skill=goal.skill), patch.dict(skill_base._COOLDOWN, clear=True):
                self.state = State()
                self.move(0)
                self.inventory(obsidian=10, flint_and_steel=1, diamond_pickaxe=1)
                rules = RulePlanner(registry, (build, mine, self.goal), clock=self.clock)
                self.assertIn(rules.choose(self.state).skill.name, (build.skill, mine.skill))
                short_wake = goal is mine
                skill = registry[goal.skill](**goal.args_dict)
                for n, x in enumerate((0, 32, 64), 1):
                    self.move(x)
                    error = EnvBlocked(f"未找到安全工作点 ({x}, 64, 0)，已检查 {n} 处",
                                       missing_predicate=predicate, searched_volume="近场",
                                       wake_on="cooldown" if short_wake else "chunk_moved",
                                       retry_after_s=15 if short_wake else 0)
                    rules.record_environment_block(skill, error, self.state)
                    self.record(skill.name, str(error), error=error, outcome="env_blocked", code="envblocked")
                    if n < 3:
                        self.assertFalse(rules.brake_blocks(build.skill, self.state))
                        self.assertFalse(rules.brake_blocks(mine.skill, self.state))
                if not short_wake:
                    self.move(96)
                self.clock.advance(15)
                decision = rules.choose(self.state)
                self.assertIsNone(rules.environment_block(skill.attempted_scope))
                self.assertIsInstance(decision.skill, _Work)
                self.assertEqual(decision.goal_work_for, self.goal.id)
                for candidate in (build, mine):
                    self.assertIsNone(rules._try_make(candidate.skill, candidate.args_dict, self.state,
                                                      ignore_cooldown=True, ignore_environment=True))
                self.clock.advance(584)
                self.assertIsInstance(rules.choose(self.state).skill, _Work)
                self.clock.advance(1)
                for candidate in (build, mine):
                    self.assertIsNotNone(rules._diagnose_skill(candidate.skill, candidate.args_dict, self.state)[0])
                self.assertIn(rules.choose(self.state).skill.name, (build.skill, mine.skill))

    def test_portal_streak_resets_on_a_different_reason_or_success_not_preemption(self):
        client = _Client()
        planner = CampaignPlanner(strategy="legacy", ledger=(), registry=self.registry, clock=self.clock)
        loop = MainLoop(client, self.state, _StubExecutor(client), planner, clock=self.clock)
        skill = MineObsidian()

        def attempt(message, *, outcome="env_blocked", brake_outcome=None):
            error = EnvBlocked(message, missing_predicate="safe_obsidian_source", searched_volume="近场",
                               wake_on="chunk_moved") if outcome == "env_blocked" else None
            loop._finish_skill_attempt(skill, outcome, "envblocked" if error else "", 2,
                                       error_msg=message, error=error, brake_outcome=brake_outcome,
                                       ordinary_cooldown=False)

        reason = "安全来源耗尽"
        self.move(0)
        for message, outcome in (
            (reason, "env_blocked"), (reason, "env_blocked"),
            ("地下路线暂在冷却", "env_blocked"), (reason, "env_blocked"),
            (reason, "env_blocked"), ("", "completed"),
            (reason, "env_blocked"), (reason, "env_blocked"),
        ):
            attempt(message, outcome=outcome)
            self.assertFalse(self.rules.brake_blocks(BuildAndEnterPortal.name, self.state))
            self.assertFalse(self.rules.brake_blocks(MineObsidian.name, self.state))
        attempt(reason, brake_outcome="safety_preempted")
        self.assertFalse(self.rules.brake_blocks(BuildAndEnterPortal.name, self.state))
        attempt(reason)
        self.assertTrue(self.rules.brake_blocks(BuildAndEnterPortal.name, self.state))
        self.clock.advance(600)
        attempt(reason)
        self.assertFalse(self.rules.brake_blocks(BuildAndEnterPortal.name, self.state))
        self.assertFalse(self.rules.brake_blocks(MineObsidian.name, self.state))

    def test_gather_food_only_backs_off_for_repeated_unverified_home_footing(self):
        reason = "返家前未确认井口落脚"
        rules = RulePlanner({cls.name: cls for cls in (GatherFood, EatFood, _Work)}, (self.goal,), clock=self.clock)
        self.inventory(stone_sword=1, bread=1)
        with patch.dict(skill_base._COOLDOWN, clear=True):
            for i, message in enumerate(("缺少食源",) * 3 + (reason, reason, "缺少食源", reason, reason)):
                self.move(32 * i)
                self.record(GatherFood.name, message, code="replan", error=Replan(message))
                self.assertIsInstance(rules._try_make(GatherFood.name, {}, self.state), GatherFood)
            self.move(256)
            self.record(GatherFood.name, reason, code="replan", error=Replan(reason))
            self.move(288, food=12)
            self.clock.advance(15)
            self.assertIsNone(rules._try_make(GatherFood.name, {}, self.state, ignore_cooldown=True))
            self.assertIsInstance(rules.choose(self.state).skill, EatFood)
            self.assertFalse(rules.brake_blocks("emergency_escape", self.state))
            self.assertFalse(rules.brake_blocks(BuildAndEnterPortal.name, self.state))
            self.clock.advance(585)
            self.assertIsInstance(rules._try_make(GatherFood.name, {}, self.state), GatherFood)

    def test_two_mine_table_failures_yield_to_other_work_across_iron_gear_items(self):
        bucket = GoalSpec("bucket_work", "bucket", "T1", 15, CraftIronGear.name,
                          skill_args=(("item", "bucket"),), done_items=("bucket>=1",), stage="graduated")
        compass = GoalSpec("compass_work", "compass", "T1", 10, CraftIronGear.name,
                           skill_args=(("item", "compass"),), done_items=("compass>=1",), stage="graduated")
        other = GoalSpec("other_work", "other", "T1", 5, _Work.name,
                         done_items=("diamond>=1",), stage="graduated")
        registry = {cls.name: cls for cls in (CraftIronGear, _Work)}
        planner = CampaignPlanner(strategy="legacy", ledger=(bucket, compass, other),
                                  registry=registry, clock=self.clock)
        client = _Client()
        loop = MainLoop(client, self.state, _StubExecutor(client), planner, clock=self.clock)
        rules = planner.rules
        self.inventory(iron_ingot=4, iron_pickaxe=1, redstone=1)

        def fail_without_wood(skill):
            error = MineTableUnavailable("封口矿道无可用工作台，缺木料", missing_supplies=True)
            loop._finish_skill_attempt(skill, "replan", skill_base.failure(error)[0], 2,
                                       error_msg=str(error), error=error, main_path=True)

        with patch.dict(skill_base._COOLDOWN, clear=True):
            decision = rules.choose(self.state)
            self.assertEqual(decision.goal_work_for, bucket.id)
            self.assertIsInstance(decision.skill, CraftIronGear)
            fail_without_wood(decision.skill)
            self.assertFalse(rules.brake_blocks(CraftIronGear.name, self.state))
            self.assertEqual(rules.choose(self.state).goal_work_for, bucket.id)

            skill, reason, _ = rules._diagnose_goal_skill(compass, compass.args_dict, self.state)
            self.assertIsInstance(skill, CraftIronGear, reason)
            fail_without_wood(skill)
            self.move(32)
            self.assertTrue(rules.brake_blocks(CraftIronGear.name, self.state))
            for goal in (bucket, compass):
                self.assertIsNone(rules._try_make(goal.skill, goal.args_dict, self.state,
                                                  ignore_cooldown=True, ignore_environment=True))
            self.assertFalse(self.banned(CraftIronGear.name))
            self.assertIsNone(brake_ledger.take_response(self.state, now=self.clock()))
            decision = rules.choose(self.state)
            self.assertIsInstance(decision.skill, _Work)
            self.assertEqual(decision.goal_work_for, other.id)

            self.clock.advance(29)
            self.assertEqual(rules.choose(self.state).goal_work_for, other.id)
            self.clock.advance(1)
            self.assertEqual(rules.choose(self.state).goal_work_for, bucket.id)
            fail_without_wood(rules.choose(self.state).skill)
            self.assertFalse(rules.brake_blocks(CraftIronGear.name, self.state))

    def test_mine_table_streak_resets_on_success_or_other_counted_outcome(self):
        name = CraftIronGear.name
        message = "封口矿道无可用工作台，缺木料"
        no_wood = MineTableUnavailable(message, missing_supplies=True)

        def record(error, outcome="replan", *, skill=name):
            return self.record(skill, str(error) if error else "", outcome=outcome,
                               error=error, main_path=True)

        for error, outcome in (
            (None, "completed"),
            (MineTableUnavailable("封口矿道无法安全放台"), "replan"),
            (TempStationUnavailable(message, missing_supplies=True), "replan"),
            (CraftWindowFault(message), "replan"),
            (Replan(message), "replan"),
        ):
            with self.subTest(error=type(error).__name__, outcome=outcome):
                self.state = State()
                self.move(0)
                self.assertIsNone(record(no_wood))
                self.assertIsNone(record(error, outcome))
                self.assertIsNone(record(no_wood))
                self.assertFalse(self.rules.brake_blocks(name, self.state))
                response = record(no_wood)
                self.assertEqual((response.action, response.n), ("skill_cooldown", 2))
                self.assertFalse(self.banned(name))
                self.assertIsNone(brake_ledger.take_response(self.state, now=self.clock()))

        self.state = State()
        self.move(0)
        for _ in range(3):
            self.assertIsNone(record(no_wood, "safety_preempted"))
            self.assertIsNone(record(no_wood, "session_interrupted"))
            self.assertIsNone(record(no_wood, skill="craft_gear"))
        self.assertIsNone(record(no_wood))
        self.assertFalse(self.rules.brake_blocks(name, self.state))
        self.assertIsNone(record(no_wood, "safety_preempted"))
        self.assertEqual(record(no_wood).action, "skill_cooldown")

    def test_mine_table_streak_and_cooldown_do_not_follow_world_scope(self):
        name = CraftIronGear.name
        error = MineTableUnavailable("封口矿道无可用工作台，缺木料", missing_supplies=True)
        self.assertIsNone(self.record(name, str(error), error=error))
        self.move(0, username="second")
        self.assertIsNone(self.record(name, str(error), error=error))
        self.assertFalse(self.rules.brake_blocks(name, self.state))
        self.assertEqual(self.record(name, str(error), error=error).action, "skill_cooldown")
        self.move(0, dimension="the_nether", username="second")
        self.assertFalse(self.rules.brake_blocks(name, self.state))
        self.move(0, username="second")
        self.assertFalse(self.rules.brake_blocks(name, self.state))

    def test_combined_wake_uses_horizontal_distance_or_relevant_counts(self):
        for predicate in ("mine_exit_route", "station_ready:crafting_table"):
            for change in ("distance", "inventory"):
                with self.subTest(predicate=predicate, change=change):
                    self.move(15.5)
                    self.inventory(crafting_table=1, stone_pickaxe=1)
                    error = EnvBlocked("工作点受阻", missing_predicate=predicate,
                                       wake_on="cell_or_inventory_changed", searched_volume="近场")
                    self.rules.record_environment_block(_Work(), error, self.state)
                    self.move(16.5)
                    self.inventory(crafting_table=1, stone_pickaxe=1, feather=1)
                    self.rules.refresh_environment_blocks(self.state)
                    self.assertIs(self.rules.environment_block(_Work.goal), error)
                    if change == "inventory":
                        self.inventory(feather=1)
                    else:
                        self.move(23.5)
                    self.rules.refresh_environment_blocks(self.state)
                    self.assertIsNone(self.rules.environment_block(_Work.goal))

    def test_engine_bans_and_prioritizes_relocation_and_audits_actual_distance(self):
        for distance, preemptions in ((23, 0), (24, 0), (24, 2)):
            with self.subTest(distance=distance, preemptions=preemptions):
                client = _Client()
                client.relocate_distance = distance
                client.preemptions = preemptions
                client.clock = self.clock
                self.state = State()
                planner = CampaignPlanner(strategy="legacy", target_goal=self.goal.id, ledger=(self.goal,),
                                          registry=self.registry, clock=self.clock)
                with (tempfile.TemporaryDirectory() as path, _patch_clock(self.clock),
                      patch.dict(skill_base._COOLDOWN, clear=True)):
                    observer = SoakObserver(path)
                    loop = MainLoop(client, self.state, _StubExecutor(client), planner, observer=observer,
                                    config=LoopConfig(max_steps=5 + preemptions, enable_monitor=False,
                                                      enable_roadside_scan=False),
                                    clock=self.clock, sleep=self.clock.sleep, log=lambda *_: None)
                    loop.run()
                    rows = [json.loads(line) for line in Path(observer.timeline_path).read_text(encoding="utf-8").splitlines()]
                    blocked = planner.rules.environment_block(_Scout.goal)
                attempts = preemptions + 3
                self.assertEqual([r["skill"] for r in rows if r["event"] == "skill_start"][:attempts + 1],
                                 [_Work.name] * attempts + [_Scout.name])
                self.assertEqual([(r["action"], r["n"]) for r in rows if r["event"] == "brake_response"][:2],
                                 [("area_ban", 3), ("relocate", 3)])
                scout_ends = [r for r in rows if r["event"] == "skill_end" and r["skill"] == _Scout.name]
                self.assertEqual(scout_ends[0]["outcome"], "completed" if distance == 24 else "env_blocked")
                if distance < 24:
                    self.assertEqual(scout_ends[0]["error_code"], "env_blocked")
                    self.assertEqual(scout_ends[0]["postcondition_error"], "")
                    self.assertEqual(observer.skill_stats[_Scout.name]["bug"], 0)
                    self.assertEqual(blocked.wake_on, "cooldown")
                    self.assertGreater(blocked.retry_after_s, 0)
                else:
                    self.assertIsNone(blocked)

    def test_scout_prefers_a_verified_far_landing_to_a_near_chunk_exit(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)
        blocks = {(x, 63, z): "grass_block" for x in range(-21, 36) for z in range(5, 8)}
        blocks.update({(-20, 63, 6): "grass_block", (-20, 65, 6): "oak_log", (33, 63, 6): "grass_block"})
        world = RichGridWorld(pos=(6.5, 64, 6.5), blocks=blocks)
        ex, state = world.session()
        planner = RulePlanner({ScoutIsland.name: ScoutIsland}, ledger=(), clock=self.clock)
        for _ in range(3):
            brake_ledger.record_failure(state, _Work.name, "replan", "stalled", "站位受阻", None,
                                       now=self.clock(), main_path=True)
        decision = planner.choose(state)
        self.assertIsInstance(decision.skill, ScoutIsland)
        drive(decision.skill, ex, state)
        self.assertGreaterEqual(state.pos[0] - 6.5, 24)

    def test_urgent_safety_keeps_precedence_over_queued_remedy(self):
        urgent = PlanDecision(None, "idle", "safety", safety_escape=True)
        with patch.object(brake_ledger, "remedy_for", return_value=(_Fix.name, {})):
            self.record()
            self.record()
        with patch.object(self.rules, "choose_urgent_survival_or_safe_mode", return_value=urgent):
            self.assertIs(self.rules.choose(self.state), urgent)
        self.assertIsInstance(self.rules.choose(self.state).skill, _Fix)
