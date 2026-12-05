import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

from mcagent.loop import policy
from mcagent.runtime import Replan, State
from mcagent.skills import nether_mining as mining
from mcagent.skills.world_memo import memo_for


def status(**updates):
    return dict(pos=[0.5, 40, 0.5], dimension="overworld", ready=True, alive=True, health=20,
                on_ground=True, in_water=True, submerged=False, oxygen=12, is_day=False,
                time_of_day=15000) | updates


class CastShallowWaterTests(unittest.TestCase):
    def test_post_pour_accepts_25_tenths_of_drift_but_not_unsafe_status(self):
        state = State()
        ex = SimpleNamespace(client=None)
        with patch.object(state, "refresh_status") as refresh:
            refresh.return_value = status(pos=[3.0, 40, 0.5])
            self.assertIs(mining._cast_status(ex, state, (0, 40, 0), 20, allow_shallow_water=True),
                          refresh.return_value)
            for updates in ({"pos": [3.01, 40, 0.5]}, {"health": 19}, {"submerged": True},
                            {"in_lava": True}, {"on_fire": True}, {"dimension": "the_nether"}):
                with self.subTest(updates=updates), self.assertRaises(Replan):
                    refresh.return_value = status(pos=[1.5, 40, 0.5]) | updates
                    mining._cast_status(ex, state, (0, 40, 0), 20, allow_shallow_water=True)

    def test_night_water_escape_keeps_danger_and_surface_guards(self):
        for updates, enemy, hurt, expected in (
            ({}, None, None, None),
            ({}, 13, None, None),
            ({}, 12, None, ("surface", "in_water_night")),
            ({}, None, object(), ("surface", "in_water_recent_hurt")),
            ({"oxygen": 11}, None, None, ("surface", "in_water_night")),
            ({"on_ground": False}, None, None, ("surface", "in_water_night")),
            ({"submerged": True}, None, None, ("surface", "submerged")),
            ({"pos": [0.5, 64, 0.5]}, None, None, ("surface", "in_water_night")),
        ):
            with self.subTest(updates=updates, enemy=enemy, expected=expected):
                state = State()
                state.set_status(status(**updates))
                hostile = {} if enemy is None else {"name": "zombie", "dist": enemy}
                with (patch.object(policy, "safety_proximity_hostile", return_value=hostile),
                      patch.object(state, "get_recent_hurt", return_value=hurt),
                      patch.object(state, "note_night_water_escape", wraps=state.note_night_water_escape) as note):
                    self.assertEqual(policy._extract_escape_intent(state), expected)
                    if expected is None:
                        note.assert_not_called()

    def test_cast_mines_memo_ore_before_pour_at_start_or_new_bank(self):
        for ore in ((2, 40, 0), (40, 40, 0)):
            with self.subTest(ore=ore), ExitStack() as stack:
                state = State()
                start = status(in_water=False)
                bank = status(in_water=False, pos=[38.5, 40, 0.5])
                state.set_status(start)
                memo_for(state).record_seen("obsidian", "obsidian", ore, dimension="overworld")
                source, water = (39, 40, 0), (38, 40, 1)
                stock = {"water_bucket": 1}
                stack.enter_context(patch.object(state, "count", side_effect=lambda name: stock.get(name, 0)))
                stack.enter_context(patch.object(state, "refresh_status", side_effect=lambda *a, **kw: state.st))

                def reach_bank(*args, **kwargs):
                    yield "approach"
                    state.set_status(bank)
                    return state.st, water

                def mine(ex, current, goal):
                    self.assertLessEqual(abs(current.pos[0] - ore[0]), 2)
                    stock["obsidian"] = goal
                    yield "dry_dig"

                for name, value in {"underground_lava_sources": [source], "expedition_cooling": False,
                                    "_stable_block": True, "mining_block": {}, "_durable_pick": "diamond_pickaxe",
                                    "observe_lava_source": True, "stationary_lava_footing": False,
                                    "build_lava_bank": iter(()), "safe_for_night_work": True}.items():
                    stack.enter_context(patch.object(mining, name, return_value=value))
                stack.enter_context(patch.object(mining, "_ensure_cast_kit", return_value=iter(())))
                stack.enter_context(patch.object(mining.LavaTunnel, "approach", side_effect=reach_bank))
                stack.enter_context(patch.object(mining, "_rescan_underground_obsidian", side_effect=mine))
                pour = stack.enter_context(patch.object(mining, "_cast_mine_source", return_value=iter(())))
                ex = SimpleNamespace(client=None, _preempt_epoch=0)
                sweep = SimpleNamespace(collect=lambda *a, **kw: iter(()))
                steps = list(mining._cast_underground_obsidian(ex, state, 1, sweep, source=source,
                                                             ledger_only=True, local_only=ore[0] < 24))
                self.assertEqual(steps, ["dry_dig"] if ore[0] < 24 else ["approach", "dry_dig"])
                pour.assert_not_called()
