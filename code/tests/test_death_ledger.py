import time
import unittest
from unittest.mock import patch

from mcagent.loop.engine import LoopConfig, MainLoop
from mcagent.loop.policy import CampaignPlanner
from mcagent.skills import base
from mcagent.skills.testing import GridWorld
from mcagent.skills.world_memo import memo_for


class DeathWorld(GridWorld):
    def __init__(self, items):
        super().__init__(items=items, blocks={(0, 63, 0): "dirt", (0, 62, 0): "dirt", (0, 61, 0): "stone"})
        self.st.update(dimension="overworld", is_day=False, time_of_day=18000)
        self.death_events = []

    def events(self, since=0, limit=100):
        events = [event for event in self.death_events if event["seq"] > since]
        return {"events": events, "last_seq": events[-1]["seq"] if events else since}

    def respawn(self, *, distance=37, items=None, **status):
        pos = [distance + 0.5, 64, 0.5]
        self.death_events.append({"type": "death", "seq": len(self.death_events) + 1, "pos": pos})
        self.st.update(last_death={"pos": pos, "cause": "zombie"}, **status)
        self.items = dict(items or {})


class DeathLedgerTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(base._COOLDOWN, clear=True))

    def session(self, items):
        world = DeathWorld(items)
        executor, state = world.session()
        state.drain(world)  # Catch up to the start of the live event stream.
        planner = CampaignPlanner(mode="campaign", min_verified="offline")
        loop = MainLoop(world, state, executor, planner, config=LoopConfig(enable_monitor=False), log=lambda *_: None)
        return world, state, loop

    def test_empty_read_before_death_event_does_not_erase_kit(self):
        world, state, loop = self.session({"diamond_pickaxe": 1, "bucket": 1})
        world.items["bucket"] = 2  # The latest alive read, not the inventory at skill dispatch.
        state.invalidate_inventory()
        state.refresh_inventory(world)
        world.items.clear()
        state.invalidate_inventory()
        state.refresh_inventory(world)  # Clear arrives while the cached status still says alive.
        world.respawn()
        state.drain(world)
        self.assertTrue(loop._recover_guarded({}))
        death = memo_for(state).get_last_death()
        self.assertEqual(death["lost_items"], {"diamond_pickaxe": 1, "bucket": 2})
        self.assertTrue(death["lost_pickaxe"])

    def test_subtract_only_retained_counts_and_start_next_life_with_new_kit(self):
        world, state, loop = self.session({"wooden_pickaxe": 1, "diamond_pickaxe": 1, "bucket": 2})
        world.respawn(items={"wooden_pickaxe": 1, "bucket": 1})
        state.drain(world)
        state.refresh_inventory(world)  # A nonempty read after death also cannot change the old snapshot.
        self.assertTrue(loop._recover_guarded({}))
        first = memo_for(state).get_last_death()
        self.assertEqual(first["lost_items"], {"diamond_pickaxe": 1, "bucket": 1})

        world.respawn()
        state.drain(world)
        self.assertTrue(loop._recover_guarded({}))
        self.assertEqual(memo_for(state).get_last_death()["lost_items"], {"bucket": 1})

    def test_stop_on_death_uses_alive_kit_even_if_alive_flag_lags_zero_hp(self):
        world, state, loop = self.session({"flint_and_steel": 1})
        world.items = {"wooden_pickaxe": 1}
        world.st.update(health=0, last_death={"pos": world.st["pos"], "cause": "zombie"})
        state.set_status(world.status())
        state.invalidate_inventory()
        state.refresh_inventory(world)

        loop._record_death_and_stop({"wooden_pickaxe": 1})
        self.assertEqual(memo_for(state).get_last_death()["lost_items"], {"flint_and_steel": 1})

    def test_nearby_night_respawn_prioritizes_recovery_without_bypassing_safety(self):
        for distance, health, hostile, safe_mode, expected in (
            (64, 20, None, False, "recover_corpse"),
            # C-1538: valuable loot at night is judged by the remaining walk budget, not 48 blocks.
            (65, 20, None, False, "recover_corpse"),
            (37, 13, None, False, "night_shelter"),
            (37, 20, {"name": "zombie", "dist": 9}, False, "night_shelter"),
            (37, 20, None, True, "night_shelter"),
        ):
            with self.subTest(distance=distance, health=health, hostile=hostile, safe_mode=safe_mode):
                world, state, loop = self.session({"diamond_pickaxe": 1, "flint_and_steel": 1})
                world.respawn(distance=distance, health=health, nearest_hostile=hostile)
                state.drain(world)
                if safe_mode:
                    state.safe_mode_until = time.monotonic() + 60
                self.assertTrue(loop._recover_guarded({"diamond_pickaxe": 1, "flint_and_steel": 1}))
                decision = loop.planner.select(state, [])
                skill = decision.skill
                actual = skill.args["mode"] if skill and skill.name == "manage_camp_chest" else getattr(skill, "name", None)
                self.assertEqual(actual, expected, decision.reason)
