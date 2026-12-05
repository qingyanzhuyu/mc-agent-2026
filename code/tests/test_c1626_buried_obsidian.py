import unittest
from unittest.mock import patch

from mcagent.loop import GOAL_MAP
from mcagent.loop.policy import RulePlanner
from mcagent.loop.post_diamond import _preparation
from mcagent.skills import nether_mining
from mcagent.skills.nether import MineObsidian
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from test_nether import NetherWorld, _equip


class BuriedObsidianTests(unittest.TestCase):
    def test_y34_deposit_dispatches_mining_and_is_harvested_without_water(self):
        ore = (36, 34, 0)
        world = NetherWorld(items={"diamond_pickaxe": 1, "bucket": 1}, extra={
            (0, 71, 0): "stone",
            ore: "obsidian", (35, 34, 0): "stone", (36, 33, 0): "stone",
        })
        world.st.update(pos=[0.5, 72, 0.5], on_ground=True, is_day=True, time_of_day=6000)
        world.queue("equip", _equip)
        ex, state = world.session()
        memo_for(state).record_seen("obsidian", "obsidian", ore)
        rules = RulePlanner(ledger=(GOAL_MAP["form_obsidian"],))

        self.assertFalse(nether_mining.obsidian_water_prep_needed(state))
        options = list(_preparation(rules, state, lava_survey_ready=True))
        self.assertIn(("mine_obsidian", {"count": 1}), [(name, args) for name, args, *_ in options])
        self.assertNotIn(("mine_obsidian", {"fill_bucket": True}), [(name, args) for name, args, *_ in options])

        def recorded_route(ex, state, pos, **_):
            self.assertEqual(pos, ore)
            yield {"op": "move_to", "result": ex.move_to(pos=[35.5, 35, 0.5], rng=0)}
            state.refresh_status(ex.client, max_age_s=0)
            return True

        with patch.object(nether_mining, "walk_recorded_lava_route", recorded_route):
            drive(MineObsidian(), ex, state)
        self.assertEqual(state.count("obsidian"), 1)
        self.assertEqual(state.count("bucket"), 1)
        self.assertFalse(any(op == "interact" or op == "find_blocks" and "water" in args["types"]
                             for op, args in world.calls))

    def test_fallback_excavates_a_dry_staircase_when_recorded_route_is_absent(self):
        ore = (36, 34, 0)
        ground = {(x, y, z): "stone" for x in range(-3, 43) for y in range(32, 72) for z in range(-8, 9)}
        world = NetherWorld(items={"diamond_pickaxe": 1, "bucket": 1}, extra={**ground, ore: "obsidian"})
        world.st.update(pos=[0.5, 72, 0.5], on_ground=True, is_day=True, time_of_day=6000)
        world.queue("equip", _equip)
        ex, state = world.session()
        memo_for(state).record_seen("obsidian", "obsidian", ore)

        steps = drive(MineObsidian(), ex, state)

        self.assertTrue(any(step["op"] == "lava_tunnel" and step["landing"][1] < 72 for step in steps))
        self.assertEqual(state.count("obsidian"), 1)
