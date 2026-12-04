"""Night survival dispatch, construction, mineshaft refuge and food preparation."""
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from mcagent.loop.engine import LoopConfig, MainLoop
from mcagent.loop.policy import CampaignPlanner, PlanDecision, RulePlanner
from mcagent.loop.starter_skills import ScoutIsland
from mcagent.runtime import Replan
from mcagent.skills import base as skill_base
from mcagent.skills.night_shelter import NightShelter, NightShelterSiteBlocked
from mcagent.skills.spawn_shelter import BuildSpawnShelter
from mcagent.skills.surface_return import is_underground
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for, reset_all_world_memos
from tests.test_night_shelter_and_speed import _ShelterGridWorld, _flat_terrain


class NightSurvivalTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(skill_base._COOLDOWN, clear=True))
        reset_all_world_memos()
        self.addCleanup(reset_all_world_memos)

    def test_pickless_sand_site_closes_box_with_cobble_and_reuses_wall(self):
        floor = {(x, y, z): block for x in range(-2, 3) for z in range(-2, 3)
                 for y, block in ((63, "sand"), (62, "sand"), (61, "stone"))}
        natural = {(-1, 64, 0), (-1, 65, 0)}
        floor.update({cell: "stone" for cell in natural})
        world = _ShelterGridWorld(blocks=floor, items={"cobblestone": 16}, tod_seq=[18000])
        ex, state = world.session()
        waited = []

        def sleep(_):
            info = state.get_sealed_shelter()
            self.assertTrue(state.is_in_sealed_shelter())
            self.assertEqual(info["kind"], "surface_box")
            self.assertEqual(set(info["exit_plan"]["seal_cells"]) - natural,
                             {cell for cell in info["exit_plan"]["seal_cells"]
                              if world.blocks[cell] == "cobblestone"})
            self.assertNotIn("dig", ex.acts)
            waited.append(True)
            world.set_dawn(23600)

        clock = SimpleNamespace(monotonic=lambda: 0, sleep=sleep)
        skill = NightShelter(poll_interval_s=1)
        refresh = state.refresh_status
        with (patch("mcagent.skills.night_shelter.time", clock),
              patch.object(state, "refresh_status", side_effect=lambda client, **_: refresh(client, max_age_s=0)),
              patch("mcagent.skills.night_shelter.card_hit") as hit):
            drive(skill, ex, state)
        self.assertTrue(waited)
        self.assertTrue(any(call.args[0] == "C-615" for call in hit.call_args_list))
        self.assertEqual(skill.verify_done(state), "")
        self.assertFalse(state.is_in_sealed_shelter())
        self.assertNotEqual(tuple(state.pos), (0.5, 64.0, 0.5))
        self.assertTrue(all(world.blocks[cell] == "stone" for cell in natural))

    def _mine_world(self, *, wet=False, has_pick=True):
        route = [(5 + i, 64 - i, 0) for i in range(4)]
        blocks = {(0, 63, 0): "bedrock", (8, 64, 0): "stone"}
        blocks.update({(x, y - 1, z): "stone" for x, y, z in route})
        if wet:
            blocks[(6, 63, 0)] = "water"
        world = _ShelterGridWorld(blocks=blocks, items={"stone_pickaxe": 1} if has_pick else {}, tod_seq=[18000])
        ex, state = world.session()
        memo_for(state).set_mine_shaft(route[0], lowest_y=61, lowest_pos=route[-1], route=route)
        return world, ex, state

    def test_failed_box_uses_observed_dry_mine_route_without_digging(self):
        world, ex, state = self._mine_world()
        skill = NightShelter()
        drive(skill, ex, state)
        self.assertEqual(skill.verify_done(state), "")
        self.assertEqual(state.pos, [8.5, 61.0, 0.5])
        self.assertEqual([c[1]["pos"] for c in world.calls if c[0] == "move_to"],
                         [[5.5, 64.0, 0.5], [6.5, 63.0, 0.5], [7.5, 62.0, 0.5], [8.5, 61.0, 0.5]])
        self.assertNotIn("dig", ex.acts)
        self.assertFalse(state.is_in_sealed_shelter())

    def test_mine_only_refuses_stale_flooded_route_before_moving(self):
        _, ex, state = self._mine_world(wet=True)
        with self.assertRaises(Replan):
            drive(NightShelter(mine_refuge_only=True), ex, state)
        self.assertEqual(ex.acts, [])

    def test_no_pick_waits_in_mine_refuge_instead_of_returning_to_surface(self):
        world, ex, state = self._mine_world(has_pick=False)

        def dawn(_):
            world.set_dawn(23600)

        skill = NightShelter(mine_refuge_only=True, poll_interval_s=1)
        with patch("mcagent.skills.night_shelter.time", SimpleNamespace(monotonic=lambda: 0, sleep=dawn)):
            steps = drive(skill, ex, state)
        self.assertEqual((steps[-1]["op"], steps[-1]["result"]["mode"]), ("shelter_wait", "mine_refuge"))
        self.assertEqual(state.pos, [8.5, 61.0, 0.5])
        self.assertFalse(state.is_in_sealed_shelter())

    def test_low_health_near_spider_never_starts_dig_and_hands_off(self):
        world = _ShelterGridWorld(blocks=_flat_terrain(), items={"stone_sword": 1}, tod_seq=[18000])
        world.st.update(health=11, food=5, nearest_hostile={"id": 1, "name": "spider", "dist": 4})
        ex, state = world.session()
        with self.assertRaises(Replan):
            drive(NightShelter(), ex, state)
        self.assertEqual(ex.acts, [])
        decision = RulePlanner().choose_urgent_survival_or_safe_mode(state)
        self.assertEqual((decision.skill.name, decision.skill.args["intent"]), ("emergency_escape", "flee"))

    def test_near_spider_beside_shallow_shelter_rechecks_when_no_safe_work(self):
        world = _ShelterGridWorld(blocks={(0, 80, 0): "stone"}, pos=(0.1, 81, 0.5), tod_seq=[18000])
        world.set_dawn(18000, ("spider", 9.6))
        _, state = world.session()
        # The seal is still latched, but the bot is not on the recorded shelter cell.
        state.set_sealed_shelter({"dim": "overworld", "kind": "alcove", "pos": (-0.1, 81, 0.5)})
        self.assertTrue(state.is_in_sealed_shelter())
        self.assertFalse(is_underground(state))
        rules = RulePlanner(registry={}, ledger=())
        for choose in (rules.choose_urgent_survival_or_safe_mode, rules.choose_proactive_survival):
            with self.subTest(choose=choose.__name__):
                decision = choose(state)
                self.assertIsNone(decision.skill)
                self.assertEqual(decision.idle_wake_on, "day")
                self.assertEqual(decision.cooldown_remaining_s, 4.0)

    def test_spider_approach_between_cuts_cancels_next_dig(self):
        class ApproachingSpider(_ShelterGridWorld):
            def dig(self, *args, **kwargs):
                result = super().dig(*args, **kwargs)
                self.st.update(health=11, nearest_hostile={"id": 1, "name": "spider", "dist": 7.5})
                return result

        world = ApproachingSpider(blocks=_flat_terrain(), items={"dirt": 4}, tod_seq=[18000])
        ex, state = world.session()
        with self.assertRaises(Replan):
            drive(NightShelter(), ex, state)
        self.assertEqual(ex.acts.count("dig"), 1)
        self.assertFalse(state.is_in_sealed_shelter())
        self.assertEqual(state.safety_intent["kind"], "flee")

    def test_recent_damage_stops_dig_at_high_health_on_eight_block_boundary(self):
        world = _ShelterGridWorld(blocks=_flat_terrain(), items={"dirt": 4}, tod_seq=[18000])
        world.st.update(health=17, nearest_hostile={"id": 1, "name": "zombie", "dist": 8})
        ex, state = world.session()
        state.last_hurt_at = time.monotonic()
        state.last_hurt_info = {"source": "mob_attack"}
        with self.assertRaises(Replan):
            drive(NightShelter(), ex, state)
        self.assertEqual(ex.acts, [])
        self.assertEqual(state.safety_intent["kind"], "flee")

    def test_dusk_at_twelve_hp_prefers_cooking_then_eats(self):
        world = GridWorld(items={
            "stone_axe": 1, "stone_sword": 1, "furnace": 1, "crafting_table": 1,
            "oak_log": 10, "stick": 5, "cobblestone": 3, "beef": 6, "coal": 1,
        })
        world.st.update(is_day=True, dimension="overworld", time_of_day=11000, health=12)
        _, state = world.session()
        planner = CampaignPlanner(strategy="legacy")
        cook = planner.select(state, []).skill
        self.assertEqual((cook.name, cook.args["cook"], cook.args["hunt"], cook.args["target_restore"]),
                         ("gather_food", True, False, 16))

        world.items.update(beef=0, cooked_beef=2)
        world.st["food"] = 17
        state.set_inventory(world.inventory())
        state.set_status(world.status())
        self.assertEqual(planner.select(state, []).skill.name, "eat_food")
        world.st["health"] = 20
        state.set_status(world.status())
        self.assertEqual(planner.select(state, []).skill.name, "eat_food")

    def test_engine_tries_ordinary_shelter_then_isolated_refuge_on_exposed_hold(self) -> None:
        for planner_day_hold in (False, True):
            with self.subTest(planner_day_hold=planner_day_hold):
                self._check_exposed_hold_recovery(planner_day_hold)

    def _check_exposed_hold_recovery(self, planner_day_hold: bool) -> None:
        world = _ShelterGridWorld(blocks={(0, 63, 0): "stone"}, tod_seq=[18000])
        ex, state = world.session()
        memo_for(state).set_mine_shaft((4, 64, 0), heading=(1, 0), lowest_pos=(8, 60, 0))
        planner = CampaignPlanner(ledger=(), registry={NightShelter.name: NightShelter})
        observer = Mock(server_advancements=(), target_goals=())
        attempts = []
        now = 1000.0
        mine_retry_at = now + 5.0

        def clock():
            return now

        def sleep(seconds):
            nonlocal now
            now += seconds

        def shelter_attempt(skill, _ex, _state):
            mine_only = skill.args["mine_refuge_only"]
            attempts.append((mine_only, clock()))
            if mine_only:
                raise Replan("测试：该矿道的安全落点未确认")
            raise NightShelterSiteBlocked("测试：普通封洞路线挂起", floor="stone",
                                          searched_volume="站位", route_blocked=True)

        loop = MainLoop(world, state, ex, planner, observer=observer, log=lambda *_: None,
                        sleep=sleep, clock=clock,
                        config=LoopConfig(idle_sleep_s=1, max_seconds=45, enable_monitor=False,
                                          enable_mob_relog=False, enable_roadside_scan=False))
        idle = PlanDecision(
            None, "idle", "封洞与外迁挂起",
            idle_wake_on="day" if planner_day_hold else None,
            blocked_goal_id=None if planner_day_hold else NightShelter.goal,
            env_stalled=not planner_day_hold,
        )
        with (
            patch.object(world, "wait_ready", world.status, create=True),
            patch.object(planner, "select", return_value=idle),
            patch.object(NightShelter, "run", shelter_attempt),
            patch("mcagent.loop.engine.time.monotonic", side_effect=clock),
            patch("mcagent.skills.base.time.time", side_effect=clock),
            patch.dict(skill_base._COOLDOWN, clear=True),
        ):
            NightShelter(mine_refuge_only=True).mark_failed(cooldown_s=mine_retry_at - clock())
            loop.run()

        self.assertEqual([mine_only for mine_only, _ in attempts], [False, True])
        self.assertGreaterEqual(attempts[1][1], mine_retry_at)
        self.assertIsNotNone(planner.rules.environment_block(NightShelter.goal))
        waits = [call.kwargs for call in observer.on_dispatch_idle.call_args_list]
        self.assertTrue(waits)
        self.assertTrue(all(wait["wake_on"] != "day" and wait["deadline_tod"] is None for wait in waits), waits)

    def test_engine_rechecks_exposed_night_hold_before_dispatching_recovery(self):
        for scenario in ("build", "unsafe", "scout", "equipped_camp"):
            with self.subTest(scenario=scenario), patch.dict(skill_base._COOLDOWN, clear=True):
                self._check_timed_night_recovery(scenario)

    def _check_timed_night_recovery(self, scenario):
        world = _ShelterGridWorld(blocks=_flat_terrain(), items={
            "cobblestone": 48 if scenario != "scout" else 0,
        }, tod_seq=[18000])
        if scenario == "build":
            world.set_dawn(18000, ("zombie", 7))
        ex, state = world.session()
        if scenario == "equipped_camp":
            world.items.update(white_bed=1, iron_chestplate=1)
            state.set_inventory(world.inventory())
            memo_for(state).set_camp((4, 64, 0), chest=(4, 64, 0), shelter_tier=0)
        planner = CampaignPlanner(ledger=(), registry={
            cls.name: cls for cls in (NightShelter, BuildSpawnShelter, ScoutIsland)
        })
        idle = PlanDecision(None, "idle", "夜间露天开矿前先避险", idle_wake_on="day")
        now = 1000.0
        dispatched = []
        refresh_status = state.refresh_status

        def clock():
            return now

        def sleep(seconds):
            nonlocal now
            now += seconds

        def refresh(client, *args, **kwargs):
            if kwargs.get("force_network") and scenario != "scout":
                # Only the forced observation sees the mob leave or enter the work radius.
                world.set_dawn(18000, *((("zombie", 4),) if scenario == "unsafe" else ()))
            return refresh_status(client, *args, **kwargs)

        def attempt(skill, _ex, _state):
            dispatched.append((clock() - 1000.0, skill.name, skill.args))
            raise Replan("测试：当前恢复路线未能完成")

        observer = Mock(server_advancements=(), target_goals=())
        loop = MainLoop(world, state, ex, planner, observer=observer, log=lambda *_: None,
                        sleep=sleep, clock=clock,
                        config=LoopConfig(idle_sleep_s=3, max_seconds=26, enable_monitor=False,
                                          enable_mob_relog=False, enable_roadside_scan=False))
        with (
            patch.object(world, "wait_ready", world.status, create=True),
            patch.object(state, "refresh_status", side_effect=refresh),
            patch.object(planner, "select", return_value=idle),
            patch.object(BuildSpawnShelter, "run", attempt),
            patch.object(ScoutIsland, "run", attempt),
            patch("mcagent.loop.engine.time.monotonic", side_effect=clock),
            patch("mcagent.skills.base.time.time", side_effect=clock),
        ):
            NightShelter().mark_failed(cooldown_s=120)
            ScoutIsland(radius=12).mark_failed(cooldown_s=120)
            loop.run()

        expected = {
            "build": [
                (10.0, "build_spawn_shelter", {"mode": "tier1_shelter"}),
                (20.0, "scout_island", {"radius": 12}),
            ],
            "unsafe": [],
            "scout": [(10.0, "scout_island", {"radius": 12})],
            "equipped_camp": [(10.0, "scout_island", {"radius": 12})],
        }
        self.assertEqual(dispatched, expected[scenario])
        if scenario == "unsafe":
            self.assertEqual((state.st.get("nearest_hostile") or {}).get("dist"), 4)
