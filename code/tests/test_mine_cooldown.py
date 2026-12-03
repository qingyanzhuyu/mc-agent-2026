"""A retryable mining step keeps the bot in the shaft, not on a surface detour."""
import unittest
from unittest.mock import patch

from mcagent.loop.engine import LoopConfig, MainLoop
from mcagent.loop.goals import GOAL_MAP
from mcagent.loop.policy import CampaignPlanner, RulePlanner
from mcagent.planner.objective import Objective
from mcagent.runtime import EnvBlocked, State
from mcagent.skills import REGISTRY, rec
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.diamond import MineDiamond
from mcagent.skills.iron import SmeltIron
from mcagent.skills.testing import CountingExecutor
from mcagent.skills.world_memo import memo_for
from tests.test_loop_soak import RichGridWorld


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

    def test_side_environment_block_waits_for_iron_retry(self):
        rules = RulePlanner(self.registry, self.ledger, clock=self.clock)
        self.block_lava(rules)
        decision = rules.choose(self.state)
        self.assertIsNone(decision.skill)
        self.assertTrue(decision.cooldown_blocked)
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

    def test_depth_below_shaft_counts_even_off_the_recorded_staircase(self):
        # Y=63 is not on the recorded staircase and above the absolute Y<=56 known-mine heuristic.
        self.move(63, x=9.5)
        rules = RulePlanner(self.registry, self.ledger, clock=self.clock)
        self.block_lava(rules)
        self.assertEqual(rules.choose(self.state).cooldown_remaining_s, 15)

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
