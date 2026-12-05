import time
import unittest
from unittest.mock import patch
from mcagent.loop.policy import RulePlanner
from mcagent.runtime import EnvBlocked
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.nether import MineObsidian
from mcagent.skills.nether_mining import _after_lava_approach
from mcagent.skills.surface_return import remember_underground
from mcagent.skills.world_memo import memo_for
from test_diamond_push import state_with
from test_nether import NetherWorld, _dig, _equip
class LocalObsidianHoldTests(unittest.TestCase):
    def test_elective_return_waits_then_dispatches_local_ore_but_safety_returns(self):
        state = state_with(("diamond_pickaxe", 250))
        state.st["pos"] = [0.5, -23, 0.5]
        remember_underground(state)
        memo_for(state).record_seen("obsidian", "obsidian", (43, -24, 0))
        planner = RulePlanner()
        key = MineObsidian().cooldown_key(state)
        with patch.dict(_COOLDOWN, {key: time.time() + 2}, clear=True):
            waiting = planner._choose_surface_return(state, "catch_aquatic_mob 需要地表站位")
            self.assertIsNone(waiting.skill)
            self.assertEqual(waiting.blocked_goal_id, "form_obsidian")
            self.assertTrue(0 < waiting.cooldown_remaining_s <= 2)
            self.assertEqual(planner._choose_surface_return(state, "紧急返表", safety_return=True).skill.name,
                             "return_to_surface")
            _COOLDOWN.pop(key)
            self.assertEqual(planner._choose_surface_return(state, "catch_aquatic_mob 需要地表站位").skill.name,
                             "mine_obsidian")

    def test_last_landing_recovers_ore_before_reporting_deep_route_miss(self):
        ore = (43, -24, 0)
        world = NetherWorld(items={"diamond_pickaxe": 1})
        world.st.update(pos=[0.5, -23, 0.5], on_ground=True)
        world.blocks.update({ore: "obsidian", (42, -24, 0): "stone", (43, -25, 0): "stone"})
        ex, state = world.session()
        remember_underground(state)
        memo_for(state).record_seen("obsidian", "obsidian", ore)
        world.queue("equip", _equip)
        world.queue("dig", _dig)
        def approach():
            world.st["pos"] = [42.5, -23, 0.5]
            state.refresh_status(ex.client, max_age_s=0)
            yield {"op": "test_landing"}
            raise EnvBlocked("源格已变化", missing_predicate="deep_lava_route", searched_volume="矿岸",
                             wake_on="cooldown", retry_after_s=2)
        list(_after_lava_approach(ex, state, 1, approach()))
        self.assertEqual(state.count("obsidian"), 1)
