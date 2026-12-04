"""Offline regressions for main-loop startup and stall recovery."""
import math
import tempfile
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop import CampaignPlanner, GoalSpec, LoopConfig, MainLoop, SoakObserver
from mcagent.loop.policy import PlanDecision
from mcagent.loop.starter_skills import ScoutIsland
from mcagent.planner.skill_choice import has_ready_skill
from mcagent.runtime import EnvBlocked, State
from mcagent.skills import Param, Skill, rec
from mcagent.skills import base as skill_base
from mcagent.skills.combat import DeflectSkeletonArrow
from mcagent.skills.combat_scene import DEFLECT
from mcagent.skills.safety_escape import EmergencyEscape
from mcagent.skills.survey import SurveyIsland
from mcagent.skills.testing import CountingExecutor
from tests.test_cooldown_state_machine import _FakeClock
from tests.test_loop_soak import RichGridWorld


class TestCampaignStartupAdvancements(unittest.TestCase):
    def test_first_selection_uses_server_progress_without_iron_tools(self):
        for with_observer in (True, False):
            with self.subTest(with_observer=with_observer), tempfile.TemporaryDirectory() as tmp:
                observer = SoakObserver(tmp) if with_observer else None
                self._run_first_selection(observer=observer)

    def test_first_selection_still_runs_when_startup_progress_request_fails(self):
        self._run_first_selection(error=ApiError("network", "advancements unavailable"))

    def _run_first_selection(self, *, observer=None, error=None):
        self.enterContext(patch.dict(skill_base._COOLDOWN, clear=True))
        advancement = "minecraft:story/iron_tools"
        world = RichGridWorld(items={"shield": 1})
        world.st.update(dimension="overworld", nearest_hostile={"name": "skeleton", "dist": 10})
        world.completed_advancements = [advancement, DEFLECT]
        state = State()
        planner = CampaignPlanner(mode="campaign", min_verified="offline")
        cfg = LoopConfig(target_goal=None, enable_monitor=False, enable_roadside_scan=False, idle_sleep_s=0)
        loop = MainLoop(world, state, CountingExecutor(world, state), planner,
                        config=cfg, observer=observer, log=lambda *_: None)
        expected = {advancement, DEFLECT} if error is None else set()

        def select(current, _recent_failures):
            self.assertEqual(has_ready_skill(current, {DeflectSkeletonArrow.name: DeflectSkeletonArrow}),
                             error is not None)
            self.assertEqual(planner.rules.completed_advancements, expected)
            if observer is not None:
                self.assertEqual(set(observer.server_advancements), expected)
            fetch.assert_called_once_with(status="completed", include_recipes=False)
            return PlanDecision(None, "idle", "end after first selection")

        with patch.object(world, "advancements", wraps=world.advancements, side_effect=error) as fetch:
            with patch.object(planner, "select", side_effect=select) as first_select:
                loop.run()
        first_select.assert_called_once()


class TestTier3EnvironmentRecovery(unittest.TestCase):
    def setUp(self):
        self.clock = _FakeClock(initial=0.0)
        self.world = RichGridWorld(blocks={(0, 63, 0): "grass_block", (1, 64, 0): "oak_log"})
        self.world.st.update(dimension="overworld", time_of_day=1000, is_day=True)
        self.ex, self.state = self.world.session()

    def run_loop(self, planner, *, max_seconds, sleep=None):
        cfg = LoopConfig(max_seconds=max_seconds, idle_sleep_s=1.0, enable_monitor=False,
                         enable_roadside_scan=False)
        loop = MainLoop(self.world, self.state, self.ex, planner, config=cfg,
                        clock=self.clock, sleep=sleep or self.clock.sleep, log=lambda *_: None)
        with (patch("mcagent.loop.engine.time.monotonic", self.clock),
              patch("mcagent.skills.base.time.time", self.clock),
              patch.dict(skill_base._COOLDOWN, clear=True)):
            return loop.run()

    def test_abandons_two_blocked_goals_then_dispatches_available_wood(self):
        armor_goals = ("obtain_armor", "deflect_arrow")

        class _Acquire(Skill):
            name = "get_iron_gear"
            goal = "test:iron_gear:{item}"
            params = {"item": Param(str, "装备")}

        class _CollectWood(Skill):
            name = "gather_wood"
            goal = "test:wood"
            params = {"count": Param(int, "数量", default=1)}

            def can_start(self, state):
                # The alternative becomes available once both blocked goals are dropped.
                return not state.count("oak_log") and set(armor_goals) <= planner.rules._abandoned_goals

            def run(self, ex, _state):
                yield rec("dig", ex.dig((1, 64, 0)))

        gear = tuple(zip(armor_goals, ("iron_chestplate", "shield")))
        ledger = tuple(
            GoalSpec(gid, gid, "T1", 5, _Acquire.name, skill_args=(("item", item),),
                     done_items=(f"{item}>=1",), stage="graduated")
            for gid, item in gear
        ) + (GoalSpec("collect_wood", "收集木料", "T1", 5, _CollectWood.name,
                      done_items=("oak_log>=1",), stage="graduated"),)
        planner = CampaignPlanner(
            strategy="legacy", ledger=ledger, clock=self.clock,
            registry={cls.name: cls for cls in (_Acquire, _CollectWood, ScoutIsland, SurveyIsland)},
        )
        for skill, predicate in (
            *((_Acquire(item=item), "reachable_iron_route") for _, item in gear),
            (ScoutIsland(radius=36), "scout_route"),
            (SurveyIsland(radius=48, sectors=1), "survey_route"),
        ):
            planner.record_environment_block(
                skill, EnvBlocked("当前区块无路线", missing_predicate=predicate,
                                  searched_volume="当前区块", wake_on="chunk_moved"), self.state,
            )

        result = self.run_loop(planner, max_seconds=10.0)

        self.assertEqual(planner.rules._abandoned_goals, set(armor_goals))
        self.assertEqual(result.skills_completed, 1)
        self.assertEqual(self.world.items.get("oak_log"), 1)

    def test_third_goal_sharing_the_same_block_is_preserved_for_relocation(self):
        gear = (("obtain_armor", "iron_chestplate"), ("deflect_arrow", "shield"), ("lava_bucket", "bucket"))

        class _Acquire(Skill):
            name = "get_iron_gear"
            goal = "test:iron_gear:{item}"
            params = {"item": Param(str, "装备")}

        class _Scout(Skill):
            name = "scout_island"
            goal = "test:relocate_c471"

            def run(self, ex, _state):
                yield rec("move_to", ex.move_to(x=16, z=0))

        planner = CampaignPlanner(
            strategy="legacy", clock=self.clock, registry={_Acquire.name: _Acquire},
            ledger=tuple(GoalSpec(gid, gid, "T1", 5, _Acquire.name, skill_args=(("item", item),),
                                  done_items=(f"{item}>=1",), stage="graduated") for gid, item in gear),
        )
        for _, item in gear:
            planner.record_environment_block(
                _Acquire(item=item), EnvBlocked("当前区块无铁矿路线", missing_predicate="reachable_iron_route",
                                               searched_volume="当前区块", wake_on="chunk_moved"), self.state,
            )

        def relocate(_state):
            return _Scout() if self.clock() >= 20.0 else None

        with patch.object(planner, "make_relocate_skill", side_effect=relocate):
            result = self.run_loop(planner, max_seconds=21.0)

        self.assertEqual(planner.rules._abandoned_goals, {"obtain_armor", "deflect_arrow"})
        self.assertEqual(result.skills_completed, 1)
        self.assertEqual(self.world.st["pos"][0], 16)

    def test_tier2_reopens_relocation_cooldown_at_20_seconds(self):
        planner = CampaignPlanner(clock=self.clock, registry={ScoutIsland.name: ScoutIsland}, ledger=())
        loop = MainLoop(self.world, self.state, self.ex, planner, clock=self.clock)
        loop._failure_tier = 2
        loop._relocated_cells.add(loop._cell_key(self.state))
        idle = PlanDecision(None, "idle", "因环境挂起，无可用外迁", env_stalled=True)
        scout = ScoutIsland(radius=32)

        with (patch("mcagent.skills.base.time.time", self.clock),
              patch.dict(skill_base._COOLDOWN, clear=True)):
            scout.mark_failed(cooldown_s=300.0)
            self.assertIs(loop._retry_tier3_relocation(idle), idle)
            self.clock.advance(19.0)
            self.assertIs(loop._retry_tier3_relocation(idle), idle)
            self.assertTrue(scout.is_cooling(self.state))

            self.clock.advance(1.0)
            self.assertIsInstance(loop._retry_tier3_relocation(idle).skill, ScoutIsland)
            self.assertFalse(scout.is_cooling(self.state))

            scout.mark_failed(cooldown_s=300.0)
            self.assertIs(loop._retry_tier3_relocation(idle), idle)
            self.assertTrue(scout.is_cooling(self.state))

    def test_locked_tier3_retries_relocation_at_20s_then_waits_35s_if_unavailable(self):
        self.check_relocation_backoff(overnight=False)

    def test_night_breaks_continuous_daytime_environment_idle(self):
        self.check_relocation_backoff(overnight=True)

    def test_critical_food_wait_dispatches_scout_when_route_reopens(self):
        self.world.st.update(health=10, food=12)
        self.state.set_status(self.world.status())
        planner = CampaignPlanner(clock=self.clock, ledger=())
        for skill, reason, wake in (
            ("gather_food", "food_source", "food_source_moved"),
            ("scout_island", "scout_route", "cooldown"),
        ):
            planner.record_environment_block(
                planner.rules.registry[skill](),
                EnvBlocked("暂不可达", missing_predicate=reason, searched_volume="当前站位",
                           wake_on=wake, retry_after_s=18 if wake == "cooldown" else 0), self.state,
            )
        dispatched = []
        choice = PlanDecision(planner.rules.registry["mine_diamond"](), "llm", "旧的采矿选择")

        def select(_state, _failures):
            planner.rules.refresh_environment_blocks(self.state)
            return choice if not dispatched else PlanDecision(None, "idle", "结束", stop_episode=True)

        def scout(inst, ex, _state):
            dispatched.append((self.clock(), inst.args["radius"]))
            yield rec("move_to", ex.move_to(x=2, z=0))

        with (patch.object(planner, "_select_skill", side_effect=select),
              patch.object(ScoutIsland, "run", scout)):
            self.run_loop(planner, max_seconds=30)
        (at, radius), = dispatched
        self.assertGreaterEqual(at, 18)
        self.assertLessEqual(at, 30)
        self.assertEqual(radius, 12)

    def check_relocation_backoff(self, overnight):
        first_retry = 60.0 if overnight else 20.0
        second_retry = first_retry + 35.0
        moved = []
        clock = self.clock

        class _Scout(Skill):
            name = "scout_island"
            goal = "test:relocate_c443"
            params = {"radius": Param(int, "半径", default=36)}

            def can_start(self, _state):
                return clock() > first_retry

            def run(self, ex, _state):
                moved.append(clock())
                yield rec("move_to", ex.move_to(x=8, z=0))

        goals = tuple(f"blocked_{i}" for i in range(7))
        planner = CampaignPlanner(
            clock=self.clock, registry={_Scout.name: _Scout},
            ledger=tuple(GoalSpec(gid, gid, "T1", 5, _Scout.name,
                                  done_items=("iron_ingot>=1",), stage="graduated") for gid in goals),
        )

        def select(_state, _failures):
            if moved:
                return PlanDecision(None, "idle", "已外迁", stop_episode=True)
            gid = next((g for g in goals if g not in planner.rules._abandoned_goals), goals[-1])
            return PlanDecision(None, "idle", "因环境挂起，无可用外迁", env_stalled=True, blocked_goal_id=gid)

        def sleep(seconds):
            self.clock.sleep(seconds)
            if overnight:
                night = 10.0 <= self.clock() < 40.0
                self.world.st.update(time_of_day=15000 if night else 1000, is_day=not night)
            if self.clock() == first_retry + 1:
                _Scout().mark_failed(cooldown_s=300.0)

        attempts = []
        make_relocate = planner.make_relocate_skill

        def relocate(state):
            attempts.append(self.clock())
            return make_relocate(state)

        with patch.object(planner, "select", side_effect=select), \
             patch.object(planner, "make_relocate_skill", side_effect=relocate):
            result = self.run_loop(planner, max_seconds=second_retry + 10, sleep=sleep)

        self.assertEqual(planner.rules._abandoned_goals, set(goals[:6]))
        self.assertEqual(attempts, [1.0, first_retry, second_retry])
        self.assertEqual(moved, [second_retry])
        self.assertEqual(result.skills_completed, 1)


class _ShallowPit(RichGridWorld):
    def __init__(self):
        blocks = {(0, 63, 0): "stone"}
        for x, z in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            for y in (64, 65):
                blocks[x, y, z] = "stone" if (x, z) == (1, 0) else "bedrock"
        blocks.update({(2, 65, 0): "stone", (3, 65, 0): "stone"})
        super().__init__(blocks=blocks, items={"cobblestone": 8, "iron_pickaxe": 1})
        # Visible, but not within the normal safety dispatch radius.
        self.st.update(dimension="overworld", time_of_day=1000, is_day=True,
                       nearest_hostile={"name": "zombie", "dist": 11.0})

    def get_block(self, pos):
        block = super().get_block(pos)
        if block["name"] == "stone":
            block.update(hardness=1.5, diggable=True)
        return block

    def move_to(self, *args, pos, **kwargs):
        x, y, z = dest = tuple(map(math.floor, pos))
        start = tuple(map(math.floor, self.st["pos"]))
        if (abs(x - start[0]) + abs(z - start[2]) != 1 or y - start[1] not in (0, 1)
                or (x, y - 1, z) not in self.blocks or dest in self.blocks or (x, y + 1, z) in self.blocks):
            raise ApiError("path_not_found", "no supported one-step route")
        return super().move_to(*args, pos=pos, **kwargs)


class TestTierRelocationPit(unittest.TestCase):
    class _Resume(Skill):
        def run(self, ex, state):
            for dest in ([2.5, 66.0, 0.5], [3.5, 66.0, 0.5]):
                yield rec("move_to", ex.move_to(pos=dest))

    def run_pit(self, *, max_seconds, protected=False):
        clock = _FakeClock(initial=100.0)
        world = _ShallowPit()
        if protected:
            world.protected_blocks.add((1, 65, 0))
        ex, state = world.session()
        planner = CampaignPlanner(clock=clock, ledger=(), strategy="legacy",
                                  registry={cls.name: cls for cls in (ScoutIsland, EmergencyEscape)})
        planner.record_environment_block(
            ScoutIsland(radius=36),
            EnvBlocked("探索反复落在同一凹坑", missing_predicate="safe_scout_route",
                       searched_volume="近场落脚点", wake_on="pit_exit_or_inventory_changed"),
            state,
        )
        cfg = LoopConfig(max_steps=30, max_seconds=max_seconds, idle_sleep_s=1.0,
                         enable_monitor=False, enable_roadside_scan=False, enable_mob_relog=False)
        loop = MainLoop(world, state, ex, planner, config=cfg, clock=clock, sleep=clock.sleep, log=lambda *_: None)

        def select(state, _failures):
            if state.pos[0] >= 3.5:
                return PlanDecision(None, "idle", "正常推进恢复", stop_episode=True)
            if state.pos[0] >= 1.5:
                self.assertIsNone(planner.rules.environment_block(ScoutIsland.goal))
                return PlanDecision(self._Resume(), "rule", "离坑后恢复正常推进")
            return PlanDecision(None, "idle", "地表站位挂起", env_stalled=True)

        with (patch("mcagent.loop.engine.time.monotonic", clock),
              patch("mcagent.skills.base.time.time", clock),
              patch.dict(skill_base._COOLDOWN, clear=True),
              patch.object(planner, "select", side_effect=select),
              patch.object(EmergencyEscape, "run", autospec=True, side_effect=EmergencyEscape.run) as flee):
            result = loop.run()
        self.assertEqual(flee.call_count, 0)
        return world, ex, result

    def test_short_breach_escapes_two_block_pit_and_resumes_work(self):
        world, _, result = self.run_pit(max_seconds=30)
        self.assertEqual(world.st["pos"], [3.5, 66.0, 0.5])
        self.assertNotIn((1, 65, 0), world.blocks)
        self.assertEqual(world.blocks[1, 64, 0], "stone")  # Preserve bearing ground.
        self.assertEqual(result.skills_completed, 2)

    def test_no_safe_exit_does_not_recycle_flee_across_tier3_backoffs(self):
        world, ex, result = self.run_pit(max_seconds=130, protected=True)
        self.assertEqual(world.st["pos"], [0.5, 64.0, 0.5])
        self.assertEqual(ex.acts, ["dig"])
        self.assertEqual(world.blocks[1, 65, 0], "stone")
        self.assertEqual(result.stop_reason, "max_seconds_reached")
