"""Dispatch and action boundaries for last-resort close defense."""
import math
import unittest
from unittest.mock import patch

from mcagent.loop.engine import LoopConfig, MainLoop
from mcagent.loop.flee_retry import flee_retry_scope, record_flee_result
from mcagent.loop.policy import CampaignPlanner
from mcagent.runtime import Replan
from mcagent.skills.base import _COOLDOWN, rec
from mcagent.skills.combat_eval import HostileRelog
from mcagent.skills.safety_escape import EmergencyEscape
from mcagent.skills.testing import GridWorld, drive


STALLED = "脱离未完成：敌对生物仍处于近战威胁距离，水平位移不足 0.35m"


class CloseThreatWorld(GridWorld):
    def __init__(self, mob="zombie", *, items=None, health=6):
        super().__init__(blocks={(x, 63, z): "stone" for x in range(-4, 4) for z in range(-2, 3)}, items=items)
        self.st.update(health=health, is_day=False)
        self.mob = {"id": 7, "type": "hostile", "name": mob, "pos": [2.5, 64.0, 0.5]}

    def get_entities(self, **_):
        return {"entities": [self.mob] if self.mob else []}

    def status(self, **kw):
        st = super().status(**kw)
        if self.mob:
            st["nearest_hostile"] = {**self.mob, "dist": math.dist(st["pos"], self.mob["pos"])}
        return st

    def wait_ready(self, timeout=120):
        return self.status()

    def equip(self, item, slot="hand", *, stop_on=None):
        result = super().equip(item, slot, stop_on=stop_on)
        self.st["held"] = {"name": item}
        return result

    def attack(self, entity_id, timeout_ms, **kw):
        self.calls.append(("attack", {"entity_id": entity_id, **kw}))
        self.mob = None  # Script one final hit; no combat physics in GridWorld.
        return {"hits": 1, "killed": True}

    def place(self, item, pos=None, *, stop_on=None):
        if self.st.get("jumping"):
            # Successful jump-place receipt leaves us standing on the new block.
            self.st["pos"][1] = pos[1] + 1.0
        return super().place(item, pos, stop_on=stop_on)


class FleeStuckFightBackTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(_COOLDOWN, clear=True))

    def setup_session(self, **kwargs):
        world = CloseThreatWorld(**kwargs)
        ex, state = world.session()
        planner = CampaignPlanner(mode="focus", focus_skill="emergency_escape", focus_args={"intent": "flee"},
                                  registry={"emergency_escape": EmergencyEscape})
        return world, ex, state, planner

    @staticmethod
    def record_retreat(world, state, moved):
        start = tuple(state.pos)
        world.st["pos"][0] -= moved
        state.set_status(world.status())
        record_flee_result(state, flee_retry_scope(state), start, STALLED)

    def test_two_fast_retreat_failures_equip_and_strike_without_chasing(self):
        world, ex, state, planner = self.setup_session(items={"wooden_sword": 1, "iron_sword": 1})

        def stuck(ex, state, intent):
            pos = list(state.pos)
            pos[0] -= 0.1
            yield rec("move_to", ex.move_to(pos=pos, rng=0))
            state.refresh_status(ex.client, max_age_s=0)
            return False

        loop = MainLoop(world, state, ex, planner, log=lambda *_: None, clock=lambda: 0.0,
                        config=LoopConfig(enable_monitor=False, enable_mob_relog=False, enable_roadside_scan=False,
                                          max_steps=5, idle_sleep_s=0.0, failure_cooldown_cap_s=0.0))
        with patch("mcagent.skills.safety_escape._resolve_escape_hazard_step", return_value=stuck):
            loop.run()
        self.assertEqual(ex.acts, ["move_to", "move_to", "equip", "attack", "move_to"])
        self.assertIn(("equip", {"item": "iron_sword", "slot": "hand"}), world.calls)
        hit, = [args for action, args in world.calls if action == "attack"]
        self.assertEqual((hit["entity_id"], hit["max_hits"], hit["chase"]), (7, 1, False))
        self.assertAlmostEqual(state.pos[0], -0.2)  # 0.5 - 2 * 0.1 - 0.5, away from the zombie.

    def test_ready_counterattack_runs_before_relog(self):
        world, ex, state, planner = self.setup_session(items={"iron_sword": 1})
        for _ in range(2):
            self.record_retreat(world, state, 0.1)
        loop = MainLoop(world, state, ex, planner, log=lambda *_: None,
                        config=LoopConfig(enable_monitor=False, enable_mob_relog=True, enable_roadside_scan=False,
                                          max_steps=4, idle_sleep_s=0.0))
        with patch("mcagent.loop.engine.should_relog_clear_hostiles",
                   return_value=HostileRelog("escape_failed", [world.mob])):
            result = loop.run()
        self.assertEqual(ex.acts, ["equip", "attack", "move_to"])
        self.assertEqual(result.skills_completed, 1)

    def test_close_creeper_builds_a_pillar_instead_of_attacking(self):
        world, ex, state, planner = self.setup_session(mob="creeper", items={"iron_sword": 1, "cobblestone": 4})
        for _ in range(2):
            self.record_retreat(world, state, 0.1)
        skill = planner.select(state, []).skill
        with self.assertRaisesRegex(Replan, "脱离未完成"):
            drive(skill, ex, state)
        self.assertEqual(ex.acts, ["place", "place"])
        self.assertEqual(state.pos[1], 66.0)
        self.assertFalse(world.st["jumping"])

    def test_moving_retreat_resets_consecutive_short_failures(self):
        world, ex, state, planner = self.setup_session(items={"iron_sword": 1})
        # Still within 3 blocks at dispatch; only the real movement breaks the streak.
        world.mob["pos"][0] = 1.5
        for moved in (0.1, 1.1, 0.1):
            self.record_retreat(world, state, moved)

        def retreat(ex, state, intent):
            yield rec("move_to", ex.move_to(pos=[-5.0, 64.0, 0.5], rng=0))
            state.refresh_status(world, max_age_s=0)
            return True

        with patch("mcagent.skills.safety_escape._resolve_escape_hazard_step", return_value=retreat):
            drive(planner.select(state, []).skill, ex, state)
        self.assertEqual(ex.acts, ["move_to"])
        self.assertEqual(state.pos, [-5.0, 64.0, 0.5])

    def test_becoming_critical_while_equipping_prefers_cover(self):
        world, ex, state, planner = self.setup_session(items={"iron_sword": 1, "cobblestone": 1})
        for _ in range(2):
            self.record_retreat(world, state, 0.1)
        equip = world.equip

        def injured(*args, **kwargs):
            result = equip(*args, **kwargs)
            world.st["health"] = 3
            return result

        skill = planner.select(state, []).skill
        with patch.object(world, "equip", side_effect=injured), self.assertRaisesRegex(Replan, "脱离未完成"):
            drive(skill, ex, state)
        self.assertEqual(ex.acts, ["equip", "place"])
        self.assertEqual(state.pos[1], 65.0)

    def test_critical_hp_under_a_roof_cuts_and_seals_a_wall_pocket(self):
        world, ex, state, planner = self.setup_session(
            health=3, items={"iron_sword": 1, "stone_pickaxe": 1, "cobblestone": 2},
        )
        for x in (-1, 0):
            world.blocks[x, 66, 0] = "stone"
            for y in (64, 65):
                for z in (-1, 1):
                    world.blocks[x, y, z] = "stone"
        for y in (64, 65):
            world.blocks[-1, y, 0] = world.blocks[-2, y, 0] = "stone"
        for _ in range(2):
            self.record_retreat(world, state, 0.1)
        drive(planner.select(state, []).skill, ex, state)
        self.assertEqual(ex.acts, ["equip", "dig", "dig", "move_to", "place", "place"])
        self.assertEqual(state.pos, [-0.5, 64.0, 0.5])
        self.assertEqual([world.blocks[0, y, 0] for y in (64, 65)], ["cobblestone", "cobblestone"])
