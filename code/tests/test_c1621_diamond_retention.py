import unittest
from types import SimpleNamespace
from unittest.mock import patch

from mcagent.loop.policy import PlanDecision, RulePlanner
from mcagent.planner.objective import _defer_until_core_stage
from mcagent.loop.diamond_push import QUICK_OPPORTUNITY_PRIORITY
from mcagent.runtime import EnvBlocked, State
from mcagent.skills.diamond import MineDiamond
from mcagent.skills.diamond_site import _in_reach, _safe_excavation, approach_below_tread
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.surface_return import remember_underground
from mcagent.skills.testing import GridWorld, drive


class DiamondWorld(ScriptedWorld):
    def __init__(self, *, pos, blocks):
        super().__init__(pos=pos, blocks=blocks, items={"iron_pickaxe": 1, "diamond": 2})
        self.st.update(dimension="overworld", is_day=True)

    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        for item in inv["items"]:
            if item["name"] == "iron_pickaxe":
                item["durability"] = [200, 250]
                inv["held"] = item.copy()
        return inv

    def find_blocks(self, types=None, radius=16, limit=20, properties=None, mature=None):
        return {"blocks": [{"pos": list(cell), "name": name} for cell, name in self.blocks.items()
                           if name == "deepslate_diamond_ore" and name in types][:limit]}

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        result = super().dig(pos, collect, tool=tool, stop_on=stop_on)
        if result["dug"] == "deepslate_diamond_ore":
            self.items["diamond"] += 1
        return {**result, "tool": "iron_pickaxe"}


class DiamondRetentionTests(unittest.TestCase):
    def setUp(self):
        self.state = State()
        self.state.set_status({"dimension": "overworld", "pos": [0.5, -5, 0.5], "health": 12,
                               "food": 6, "ready": True, "alive": True, "on_ground": True, "is_day": True})
        remember_underground(self.state)
        self.inventory()

    def inventory(self, diamonds=2, wear=15):
        self.state.set_inventory({"items": [{"name": "diamond", "count": diamonds},
                                            {"name": "iron_pickaxe", "count": 1, "durability": [wear, 250]}]})

    def fallback(self, rules):
        return rules._choose_explore_fallback(self.state, scout_radius=12, scout_reason="scout")

    def test_same_chunk_diamond_hold_resumes_mining(self):
        self.inventory(wear=200)
        rules = RulePlanner({MineDiamond.name: MineDiamond}, (), min_verified="offline")
        rules.record_environment_block(MineDiamond(count=3), EnvBlocked(
            "tread blocked", missing_predicate="reachable_diamond", searched_volume="shaft", wake_on="chunk_moved",
        ), self.state)
        mine = self.fallback(rules).skill
        self.assertIsInstance(mine, MineDiamond)
        self.assertEqual(mine.args["count"], 3)
        self.assertIsNone(rules.environment_block(MineDiamond.goal))

    def test_no_mine_work_is_bounded_wait_but_low_wear_allows_return(self):
        rules = RulePlanner({}, ())
        surface = PlanDecision(None, "idle", "surface")
        with (patch.object(rules, "choose_urgent_survival_or_safe_mode", return_value=None),
              patch.object(rules, "_wait_for_iron_before_surface", return_value=None),
              patch.object(rules, "_mine_food_return_needed", return_value=False),
              patch.object(rules, "_choose_surface_return", return_value=surface)):
            self.assertEqual(self.fallback(rules).cooldown_remaining_s, 15)
            self.inventory(wear=14)
            self.assertIs(self.fallback(rules), surface)

    def test_live_fish_does_not_overtake_missing_diamonds(self):
        fish = SimpleNamespace(goal_id="tactical_fishing", progression_priority=QUICK_OPPORTUNITY_PRIORITY,
                               side_trip=False, sleep_now=False)

        def evaluate():
            return _defer_until_core_stage(fish, self.state, self.state.st, None, 1, 1, False,
                                           core_roi=0, diamond_before_lava=True)

        with patch("mcagent.loop.diamond_push.tactical_fishing_live_fish_seen", return_value=True):
            self.assertEqual(evaluate()[0], "diamond_stage_blocked_or_done")
            self.inventory(diamonds=3)
            self.assertIsNone(evaluate())

    def test_blocked_deep_descent_retries_without_changing_chunks(self):
        world = DiamondWorld(pos=(0.5, -53, 0.5), blocks={
            (0, -54, 0): "stone", (1, -52, 0): "deepslate", (1, -53, 0): "deepslate",
            (1, -54, 0): "deepslate", (2, -53, 0): "lava",
        })
        ex, state = world.session()
        with self.assertRaises(EnvBlocked) as blocked:
            drive(MineDiamond(count=3), ex, state)
        self.assertEqual(blocked.exception.missing_predicate, "reachable_diamond")
        self.assertEqual((blocked.exception.wake_on, blocked.exception.retry_after_s), ("cooldown", 15.0))
        self.assertEqual(ex.acts, [])

    def test_dry_lower_neighbor_exposes_ore_without_cutting_tread(self):
        origin, ore, lower = (0, -5, 0), (0, -7, 0), (0, -8, 1)
        air = {(0, -5, 0), (0, -4, 0), (1, -6, 0), (1, -5, 0), (1, -4, 0),
               (1, -7, 1), (1, -6, 1), (1, -5, 1), (0, -8, 1), (0, -7, 1), (0, -6, 1)}
        blocks = {(x, y, z): "air" if (x, y, z) in air else "stone"
                  for x in range(-3, 5) for y in range(-10, -1) for z in range(-3, 4)}
        blocks[ore] = "diamond_ore"
        world = GridWorld(pos=(0.5, -5, 0.5), blocks=blocks)
        world.st["dimension"] = "overworld"
        ex, state = world.session()
        self.assertFalse(_in_reach(ex, state.st, ore, reach=4))
        route = [origin]

        def check(status, cell):
            self.assertEqual(tuple(int(v // 1) for v in status["pos"]), cell)

        drive(approach_below_tread(ex, state, ore, origin, protected=route, known_air=air, check=check,
                                   landed=lambda pos: route.append(tuple(int(v // 1) for v in pos))), ex)
        self.assertEqual(route, [origin, (1, -6, 0), (1, -7, 1), lower])
        self.assertTrue(_in_reach(ex, state.st, ore, reach=4))
        self.assertTrue(_safe_excavation(ex, lower, (ore,), route))
        self.assertEqual(world.blocks[(0, -6, 0)], "stone")
        self.assertEqual([name for name, _ in world.calls], ["move_to"] * 3)

    def test_mine_uses_dry_steps_to_collect_the_third_diamond_below_its_tread(self):
        origin, ore = (0, -5, 0), (0, -7, 0)
        air = {origin, (0, -4, 0), (1, -6, 0), (1, -5, 0), (1, -4, 0),
               (1, -7, 1), (1, -6, 1), (1, -5, 1), (0, -8, 1), (0, -7, 1), (0, -6, 1)}
        blocks = {(x, y, z): "air" if (x, y, z) in air else "stone"
                  for x in range(-3, 5) for y in range(-10, -1) for z in range(-3, 4)}
        blocks[ore] = "deepslate_diamond_ore"
        world = DiamondWorld(pos=(0.5, -5, 0.5), blocks=blocks)
        ex, state = world.session()
        drive(MineDiamond(count=3), ex, state)
        self.assertEqual([tuple(args["pos"]) for op, args in world.calls if op == "move_to"][:3],
                         [(1.5, -6, 0.5), (1.5, -7, 1.5), (0.5, -8, 1.5)])
        self.assertEqual(state.count("diamond"), 3)
        self.assertEqual(world.blocks[(0, -6, 0)], "stone")
        self.assertEqual([tuple(args["pos"]) for op, args in world.calls if op == "dig"], [ore])
