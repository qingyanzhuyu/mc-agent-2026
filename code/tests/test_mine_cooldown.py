"""A retryable mining step keeps the bot in the shaft, not on a surface detour."""
import unittest
from unittest.mock import patch

from mcagent.loop.engine import LoopConfig, MainLoop
from mcagent.loop.goals import GOAL_MAP
from mcagent.loop.mine_cooldown import MINE_RETRY_WAKE, earlier_mine_retry, in_mine_retry_location
from mcagent.loop.policy import CampaignPlanner, RulePlanner
from mcagent.planner.objective import Objective
from mcagent.runtime import EnvBlocked, State
from mcagent.skills import REGISTRY, rec
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.diamond import MineDiamond
from mcagent.skills.iron import SmeltIron
from mcagent.skills.night_mine_branch import NightMineBranch
from mcagent.skills.surface_return import ReturnToSurface, remember_underground
from mcagent.skills.testing import CountingExecutor, drive
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.world_memo import memo_for
from tests.test_loop_soak import RichGridWorld
from tests.test_underground_night import MineWorld


class MineCooldownTests(unittest.TestCase):
    def setUp(self):
        self.now = 1000.0
        self.clock = lambda: self.now
        self.enterContext(patch("time.time", self.clock))
        self.enterContext(patch("time.monotonic", self.clock))
        self.enterContext(patch.dict(_COOLDOWN, clear=True))
        self.state = State()
        self.move(56)
        self.items = {"stone_pickaxe": 1, "furnace": 1, "bucket": 1}
        self.inventory(self.items)
        self.registry = {name: REGISTRY[name] for name in (
            "smelt_iron", "fill_lava_bucket", "scout_island", "return_to_surface",
        )}
        self.ledger = tuple(GOAL_MAP[gid] for gid in ("smelt_iron", "lava_bucket"))
        memo_for(self.state).set_mine_shaft([0, 70, 0], lowest_y=56, heading=(1, 0))
        memo_for(self.state).record_seen("lava_source", "lava", [15, 70, 0])
        _COOLDOWN[SmeltIron.goal] = self.now + 15

    def enter_deep_branch(self):
        memo_for(self.state).set_mine_shaft([0, 69, 0], lowest_pos=[53, 16, 0])
        self.move(16, x=56.5)  # Three blocks off the stair and beyond the entry's 48-block radius.

    def move(self, y, *, x=14.5):
        self.state.set_status({"pos": [x, y, 0.5], "dimension": "overworld", "ready": True,
                               "alive": True, "health": 20, "food": 20, "is_day": True, "on_ground": True})

    def inventory(self, items):
        self.state.set_inventory({"items": [{"name": name, "count": count} for name, count in items.items()]})

    def block_lava(self, rules):
        rules.record_environment_block(
            self.registry["fill_lava_bucket"](),
            EnvBlocked("未确认岩浆源格", missing_predicate="lava_source",
                       searched_volume="半径 16 格", wake_on="chunk_moved"),
            self.state,
        )

    def test_campaign_waits_for_diamond_when_iron_needs_environment_recovery(self):
        self.inventory(self.items | {"iron_pickaxe": 1, "cobblestone": 16})
        ledger = tuple(GOAL_MAP[gid] for gid in ("smelt_iron", "iron_tools", "mine_diamond"))
        planner = CampaignPlanner(registry=dict(self.registry, mine_diamond=MineDiamond),
                                  ledger=ledger, strategy="legacy", clock=self.clock)
        planner.rules.record_environment_block(
            SmeltIron(),
            EnvBlocked("未确认井下铁矿", missing_predicate="exposed_iron",
                       searched_volume="矿道", wake_on="chunk_moved"),
            self.state,
        )
        _COOLDOWN[MineDiamond.goal] = self.now + 15

        decision = planner.select(self.state, [])
        self.assertIsNone(decision.skill, decision.reason)
        self.assertEqual(decision.idle_wake_on, MINE_RETRY_WAKE)
        self.assertEqual((decision.blocked_goal_id, decision.cooldown_remaining_s), ("mine_diamond", 15))

        self.now += 15
        self.assertEqual(planner.select(self.state, []).skill.name, "mine_diamond")

    def test_campaign_without_ranked_goals_waits_only_for_a_retryable_mine_skill(self):
        self.move(26, x=65.5)
        remember_underground(self.state)
        self.inventory(self.items | {"iron_pickaxe": 1, "cobblestone": 16})
        planner = CampaignPlanner(registry=dict(self.registry, mine_diamond=MineDiamond),
                                  ledger=(GOAL_MAP["mine_diamond"],), clock=self.clock)
        planner.rules.completed_advancements.add("minecraft:story/mine_diamond")
        _COOLDOWN[MineDiamond.goal] = self.now + 30

        decision = planner.select(self.state, [])
        self.assertIsNone(decision.skill, decision.reason)
        self.assertEqual(decision.idle_wake_on, MINE_RETRY_WAKE)
        self.assertEqual((decision.blocked_goal_id, decision.cooldown_remaining_s), ("smelt_iron", 15))

        planner.rules.record_environment_block(
            SmeltIron(),
            EnvBlocked("未确认井下铁矿", missing_predicate="exposed_iron",
                       searched_volume="矿道", wake_on="chunk_moved"),
            self.state,
        )
        decision = planner.select(self.state, [])
        self.assertIsNone(decision.skill, decision.reason)
        self.assertEqual((decision.blocked_goal_id, decision.cooldown_remaining_s), ("mine_diamond", 30))

        self.now += 30
        # C-1621：首把钻石镐还缺钻时冷却结束后回原井续挖，不再返表兜底
        self.assertEqual(planner.select(self.state, []).skill.name, "mine_diamond")

    def test_campaign_waits_again_after_craft_while_diamond_stock_is_cooling(self):
        items = self.items | {"diamond_pickaxe": 1, "cobblestone": 18, "crafting_table": 1}
        self.inventory(items)
        registry = dict(self.registry, mine_diamond=MineDiamond, craft_gear=REGISTRY["craft_gear"])
        planner = CampaignPlanner(registry=registry, ledger=(GOAL_MAP["prep_stone_sword"],), clock=self.clock)
        planner.rules.completed_advancements.add("minecraft:story/shiny_gear")
        _COOLDOWN[SmeltIron.goal] = self.now + 4
        _COOLDOWN[MineDiamond.goal] = self.now + 15

        first = planner.select(self.state, [])
        self.assertEqual(first.idle_wake_on, MINE_RETRY_WAKE, first.reason)
        self.assertEqual((first.blocked_goal_id, first.cooldown_remaining_s), ("smelt_iron", 4))

        self.now += 2
        items["stick"] = 1
        self.inventory(items)
        memo_for(self.state).record_seen("crafting_table", "crafting_table", [15, 56, 0])
        world = RichGridWorld(pos=self.state.pos,
                              blocks={(14, 55, 0): "stone", (15, 56, 0): "crafting_table"}, items=items)
        world.st.update(dimension="overworld", is_day=True, on_ground=True)
        _COOLDOWN[registry["craft_gear"](item="stone_sword").goal] = self.now + 1
        before_craft = planner.select(self.state, [])
        self.assertIsNone(before_craft.skill, before_craft.reason)
        self.assertEqual((before_craft.idle_wake_on, before_craft.blocked_goal_id,
                          before_craft.cooldown_remaining_s), (MINE_RETRY_WAKE, "smelt_iron", 2))

        self.now += 1
        craft = planner.select(self.state, [])
        self.assertIsNotNone(craft.skill, craft.reason)
        self.assertEqual((craft.skill.name, craft.skill.args["item"]), ("craft_gear", "stone_sword"))
        drive(craft.skill, CountingExecutor(world, self.state), self.state)
        self.assertEqual(self.state.count("stone_sword"), 1)
        planner.record_skill_outcome("craft_gear", ok=True, elapsed_s=1)

        for now in (1004, 1009, 1014):
            with self.subTest(now=now):
                self.now = now
                decision = planner.select(self.state, [])
                self.assertIsNone(decision.skill, decision.reason)
                self.assertEqual(decision.idle_wake_on, MINE_RETRY_WAKE)
                self.assertEqual((decision.blocked_goal_id, decision.cooldown_remaining_s),
                                 ("mine_diamond", 1015 - now))

        self.now = 1015
        self.assertEqual(planner.select(self.state, []).skill.name, "mine_diamond")

    def test_campaign_waits_for_unblocked_branch_retry_but_not_environment_block(self):
        self.move(56)
        memo_for(self.state).set_mine_shaft([0, 70, 0], lowest_pos=[14, 56, 0])
        self.inventory(self.items | {"cobblestone": 16})
        voxel_cache_for(self.state).ingest_find_blocks(
            {"blocks": [{"name": "iron_ore", "pos": [15, 56, 0]}]}, dimension="overworld",
        )
        branch = NightMineBranch()
        branch._attempted_scope = branch.cooldown_key(self.state)
        _COOLDOWN[branch.cooldown_key(self.state)] = self.now + 15
        planner = CampaignPlanner(
            registry={branch.name: NightMineBranch, ReturnToSurface.name: ReturnToSurface},
            ledger=(GOAL_MAP["mine_diamond"],), clock=self.clock,
        )
        planner.rules.completed_advancements.add("minecraft:story/mine_diamond")

        decision = planner.select(self.state, [])
        self.assertIsNone(decision.skill, decision.reason)
        self.assertEqual(decision.idle_wake_on, MINE_RETRY_WAKE)
        self.assertEqual((decision.blocked_goal_id, decision.cooldown_remaining_s), (branch.name, 15))

        planner.rules.record_environment_block(
            branch, EnvBlocked("未确认井下作业面", missing_predicate="branch_worksite",
                               searched_volume="矿道", wake_on="chunk_moved"), self.state,
        )
        self.assertEqual(planner.select(self.state, []).skill.name, ReturnToSurface.name)

    def day_branch_fixture(self):
        world = MineWorld(y=42)
        y = world.y
        world.st.update(is_day=True, time_of_day=6000)
        del world.blocks[0, y + 2, 0]
        world.blocks[1, y, -1] = "iron_ore"
        ex, state = world.underground_session()
        cache = voxel_cache_for(state)
        self.enterContext(patch.object(cache, "_clock", self.clock))
        cache.ingest_find_blocks(world.find_blocks(types=["iron_ore"]))
        return world, ex, state

    def test_open_mine_stance_moves_one_verified_step_under_cover_before_cutting(self):
        world, ex, state = self.day_branch_fixture()
        y = world.y
        world.blocks[-1, y - 1, 0] = "water"  # The other recorded neighbor is unsafe.

        def step_under_roof(world, **_):
            world.st['pos'] = [1.5, y, 0.5]
            return {}

        world.queue("control", step_under_roof, {})
        drive(NightMineBranch(item="raw_iron"), ex, state)

        self.assertEqual(state.pos, [1.5, y, 0.5])
        self.assertEqual(state.count("raw_iron"), 1)
        self.assertEqual([kind for kind, _ in world.calls if kind in ("move_to", "control", "dig", "place")],
                         ["control", "control", "dig"])

    def test_uncovered_day_branch_does_not_retry_from_failed_cell(self):
        world, ex, state = self.day_branch_fixture()
        y = world.y
        for x in (-1, 1):
            del world.blocks[x, y + 2, 0]
        branch = NightMineBranch(item="raw_iron")
        rules = RulePlanner(registry={branch.name: NightMineBranch}, ledger=(), clock=self.clock)
        self.assertIsNotNone(rules._try_make(branch.name, branch.args, state))
        with self.assertRaises(EnvBlocked) as blocked:
            drive(branch, ex, state)
        self.assertEqual(blocked.exception.missing_predicate, "covered_mine_stair")
        self.assertEqual(blocked.exception.wake_on, "cell_or_inventory_changed")
        self.assertFalse(any(kind in ("control", "move_to", "dig", "place") for kind, _ in world.calls))
        rules.record_environment_block(branch, blocked.exception, state)

        def check(x, *, dispatchable):
            world.st['pos'] = [x, y, 0.5]
            state.set_status(world.status())
            voxel_cache_for(state).ingest_find_blocks(world.find_blocks(types=["iron_ore"]))
            rules.refresh_environment_blocks(state)
            self.assertEqual(rules._try_make(branch.name, branch.args, state) is not None, dispatchable)
            retry = earlier_mine_retry(None, "smelt_iron", "smelt_iron", 15, state=state)
            self.assertEqual(retry, ("smelt_iron", 15) if dispatchable else None)

        world.items['bread'] += 1
        state.set_inventory(world.inventory())
        rules.clear_tactical_cooldowns(state)
        self.now += 29.9
        check(0.8, dispatchable=False)
        check(1.5, dispatchable=True)
        check(0.5, dispatchable=False)
        self.now = 1030.0
        check(0.5, dispatchable=True)

    def test_side_environment_block_waits_for_iron_retry(self):
        rules = RulePlanner(self.registry, self.ledger, clock=self.clock)
        self.block_lava(rules)
        decision = rules.choose(self.state)
        self.assertIsNone(decision.skill)
        self.assertTrue(decision.cooldown_blocked)
        self.assertEqual(decision.idle_wake_on, MINE_RETRY_WAKE)
        self.assertEqual((decision.blocked_goal_id, decision.cooldown_remaining_s), ("smelt_iron", 15))
        self.now += 15
        self.assertEqual(rules.choose(self.state).skill.name, "smelt_iron")

    def test_blocked_axolotl_goal_does_not_send_deep_miner_to_surface(self):
        self.enter_deep_branch()
        memo_for(self.state).record_landmark("lush_caves", (58, 16, 0))
        ledger = tuple(GOAL_MAP[gid] for gid in ("smelt_iron", "kill_a_mob", "kill_axolotl_target"))
        registry = dict(self.registry, assist_axolotl_hunt=REGISTRY["assist_axolotl_hunt"])
        rules = RulePlanner(registry, ledger, clock=self.clock)
        rules.completed_advancements.add("minecraft:adventure/kill_a_mob")
        rules.record_environment_block(
            registry["assist_axolotl_hunt"](),
            EnvBlocked("繁茂洞穴地表不可达", missing_predicate="landmark:reachable:lush_caves",
                       searched_volume="地标锚点", wake_on="chunk_moved"),
            self.state,
        )
        self.assertIn("kill_axolotl_target", rules.blocked_targets(self.state, "kill_axolotl_target"))

        decision = rules.choose(self.state)
        self.assertIsNone(decision.skill)
        self.assertEqual(decision.idle_wake_on, MINE_RETRY_WAKE)
        self.assertEqual((decision.blocked_goal_id, decision.cooldown_remaining_s), ("smelt_iron", 15))
        self.now += 15
        self.assertEqual(rules.choose(self.state).skill.name, "smelt_iron")

    def test_iron_tools_keeps_objective_while_its_smelt_iron_supply_step_cools(self):
        ledger = self.ledger + (GOAL_MAP["iron_tools"],)
        planner = CampaignPlanner(registry=self.registry, ledger=ledger, clock=self.clock)
        planner.rules.completed_advancements.add("minecraft:story/smelt_iron")
        objective = Objective("iron_tools", 120, "补齐采钻镐", "rule", self.now)
        planner.set_objective(objective)

        # No environment failure yet: the lava bucket would be a viable strategic replacement.
        decision = planner.select(self.state, [])
        self.assertIsNone(decision.skill)
        self.assertIs(decision.objective, objective)
        self.assertEqual((decision.blocked_goal_id, decision.cooldown_remaining_s), ("iron_tools", 15))
        self.now += 15
        resumed = planner.select(self.state, [])
        self.assertEqual(resumed.skill.name, "smelt_iron")
        self.assertIs(resumed.objective, objective)

    def test_shiny_gear_keeps_objective_while_diamond_step_cools(self):
        self.state.set_inventory({"items": [
            *self.state.inventory["items"],
            {"name": "iron_pickaxe", "count": 1, "durability": [250, 250]},
        ]})
        ledger = self.ledger + tuple(GOAL_MAP[gid] for gid in ("iron_tools", "mine_diamond", "shiny_gear"))
        planner = CampaignPlanner(registry=dict(self.registry, mine_diamond=MineDiamond), ledger=ledger, clock=self.clock)
        planner.rules.completed_advancements.add("minecraft:story/smelt_iron")
        objective = Objective("shiny_gear", 120, "推进钻石线", "rule", self.now)
        planner.set_objective(objective)
        _COOLDOWN[MineDiamond.goal] = self.now + 30

        decision = planner.select(self.state, [])
        self.assertIsNone(decision.skill)
        self.assertIs(decision.objective, objective)
        self.assertEqual((decision.blocked_goal_id, decision.cooldown_remaining_s), ("mine_diamond", 30))
        self.now += 30
        resumed = planner.select(self.state, [])
        self.assertEqual(resumed.skill.name, "mine_diamond")
        self.assertIs(resumed.objective, objective)

    def test_defers_lush_caves_landmark_until_leaving_deep_branch(self):
        self.enter_deep_branch()
        self.inventory(self.items | {"iron_pickaxe": 1, "stone_sword": 1})
        ledger = tuple(GOAL_MAP[gid] for gid in (
            "smelt_iron", "iron_tools", "mine_diamond", "shiny_gear", "kill_a_mob", "kill_axolotl_target",
        ))
        registry = dict(self.registry, mine_diamond=MineDiamond, assist_axolotl_hunt=REGISTRY["assist_axolotl_hunt"])
        planner = CampaignPlanner(registry=registry, ledger=ledger, clock=self.clock)
        planner.rules.completed_advancements.update({"minecraft:story/smelt_iron", "minecraft:adventure/kill_a_mob"})
        objective = Objective("shiny_gear", 120, "推进钻石线", "rule", self.now)
        planner.set_objective(objective)
        _COOLDOWN[MineDiamond.goal] = self.now + 15
        self.assertEqual(planner.select(self.state, []).idle_wake_on, MINE_RETRY_WAKE)

        # Keep the cave within the hunt's 48-block gate both down here and at the exit.
        memo_for(self.state).record_landmark("lush_caves", (26, 40, 0))
        # Hold the scoring result fixed; the scenario tests when the opportunity is considered.
        side = Objective("kill_axolotl_target", 120, "调查繁茂洞穴", "rule", self.now)
        with patch.object(planner._strategy, "rule_objective", return_value=side):
            waiting = planner.select(self.state, [])
            self.assertIsNone(waiting.objective_trigger)
            self.assertIs(waiting.objective, objective)
            self.assertEqual(waiting.idle_wake_on, MINE_RETRY_WAKE)
            self.now += 15
            resumed = planner.select(self.state, [])
            self.assertIs(resumed.objective, objective)
            self.assertEqual(resumed.skill.name, "mine_diamond")
            self.move(69, x=0.5)
            surfaced = planner.select(self.state, [])
            self.assertEqual(surfaced.objective_trigger, "landmark_opportunity")
            self.assertIs(surfaced.objective, side)

    def test_depth_below_shaft_counts_even_off_the_recorded_staircase(self):
        # Y=63 is not on the recorded staircase and above the absolute Y<=56 known-mine heuristic.
        self.move(63, x=9.5)
        rules = RulePlanner(self.registry, self.ledger, clock=self.clock)
        self.block_lava(rules)
        self.assertEqual(rules.choose(self.state).cooldown_remaining_s, 15)

    def test_shallow_recorded_steps_do_not_count_as_a_deep_mine(self):
        route = [[depth, 69 - depth, 0] for depth in range(7)]
        # This test fixes the recorded staircase as the primary; it is about tread depth.
        memo_for(self.state).set_mine_shaft(route[0], lowest_pos=route[-1], route=route, promote=True)
        for depth in (2, 3, 5, 6):
            with self.subTest(depth=depth):
                self.move(69 - depth, x=depth + 0.5)
                self.assertEqual(in_mine_retry_location(self.state), depth == 6)

    def test_confirmed_surface_near_shaft_exempts_low_terrain(self):
        self.move(62, x=9.5)
        world = RichGridWorld(pos=self.state.pos, blocks={(9, 61, 0): "stone"}, items=self.items)
        world.st.update(dimension="overworld", is_day=True)
        records = drive(ReturnToSurface(), CountingExecutor(world, self.state), self.state)
        self.assertEqual(records[-1]["op"], "surface_confirmed")

        for x, y in ((9, 62), (10, 61)):
            with self.subTest(surface=(x, y)):
                self.move(y, x=x + 0.5)
                self.assertFalse(in_mine_retry_location(self.state))
                rules = RulePlanner(self.registry, self.ledger, clock=self.clock)
                self.block_lava(rules)
                self.assertEqual(rules.choose(self.state).skill.name, "scout_island")

    def test_distant_low_ground_does_not_take_the_mine_retry(self):
        for y in (62, 56):
            with self.subTest(y=y):
                self.move(y, x=65.5)
                self.assertFalse(in_mine_retry_location(self.state))
                rules = RulePlanner(self.registry, self.ledger, clock=self.clock)
                self.block_lava(rules)
                self.assertNotEqual(rules.choose(self.state).idle_wake_on, MINE_RETRY_WAKE)

    def test_surface_long_cooldown_and_missing_pick_do_not_prevent_relocation(self):
        for y, timeout, items, expected in (
            (70, 15, self.items, "scout_island"),
            (56, 31, self.items, "return_to_surface"),
            (56, 15, {"furnace": 1, "bucket": 1}, "return_to_surface"),
        ):
            with self.subTest(y=y, timeout=timeout, items=items):
                self.move(y)
                self.inventory(items)
                _COOLDOWN[SmeltIron.goal] = self.now + timeout
                rules = RulePlanner(self.registry, self.ledger, clock=self.clock)
                self.block_lava(rules)
                decision = rules.choose(self.state)
                self.assertEqual(decision.skill.name, expected)
                self.assertEqual(decision.environment_recovery, y == 70)

    def test_engine_does_not_clear_retry_early_or_escalate_to_relocation(self):
        planner = CampaignPlanner(registry=self.registry, ledger=self.ledger, strategy="legacy", clock=self.clock)
        self.block_lava(planner.rules)
        world = RichGridWorld(pos=self.state.pos, items=self.items)
        starts = []

        def record_mining_start(skill, ex, state):
            starts.append(self.now)
            yield rec("resume_mine", {})

        def sleep(seconds):
            self.now += seconds

        with patch.object(SmeltIron, "run", record_mining_start):
            MainLoop(
                world, self.state, CountingExecutor(world, self.state), planner,
                config=LoopConfig(max_seconds=20, max_steps=1, idle_sleep_s=1, enable_monitor=False,
                                  enable_roadside_scan=False, enable_mob_relog=False),
                clock=self.clock, sleep=sleep, log=lambda *_: None,
            ).run()
        self.assertEqual(starts, [1015.0])
