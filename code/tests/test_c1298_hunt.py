"""First kill from a sealed aperture or an already occupied mine passage."""
from time import monotonic
import unittest
from unittest.mock import patch

from mcagent.loop.goals import GOAL_MAP
from mcagent.loop.policy import RulePlanner
from mcagent.runtime import Replan
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.combat import HuntMob
from mcagent.skills.night_shelter import NightShelter
from mcagent.skills.surface_return import remember_underground
from mcagent.skills.testing import drive
from test_combat import CombatWorld, KILL_MOB, mob, progress_records


class FirstKillTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(_COOLDOWN, clear=True))

    def world(self, *targets):
        world = CombatWorld({"stone_axe": 1, "dirt": 4}, held="stone_axe", entities=targets)
        nearest = targets[0]
        world.st.update(health=12, time_of_day=15000,
                        nearest_hostile={"id": nearest["id"], "name": nearest["name"], "dist": 2.4})
        return world

    def planner(self, world):
        return RulePlanner(ledger=(GOAL_MAP["kill_a_mob"],), station_client=world)

    def window(self, world, state, *, kind="alcove"):
        world.blocks.update({(1, 64, 0): "dirt", (1, 65, 0): "dirt", (1, 66, 0): "stone",
                             (1, 65, -1): "stone", (1, 65, 1): "stone", (0, 65, 1): "stone",
                             (0, 64, 1): "stone"})
        state.set_sealed_shelter({"kind": kind, "dim": "overworld", "pos": [0, 64, 0],
                                  "cap": (1, 65, 0), "exit_plan": {"seal_cells": ((1, 64, 0), (1, 65, 0))},
                                  "scope": state.world_scope(), "mine_cells": {(0, 64, 0): None}})

    def check_attack(self, world, target, *, window=None):
        def attack(w, entity_id, chase, weapon, **_):
            self.assertEqual(entity_id, target["id"])
            self.assertFalse(chase)
            self.assertEqual(weapon, "stone_axe")
            if window:
                self.assertNotIn(window, w.blocks)
                self.assertEqual(w.blocks[(1, 64, 0)], "dirt")
            w.entities.remove(target)
            w.seen.add(KILL_MOB)
            return {"killed": True}
        world.queue("attack", attack)

    def test_two_nearby_mobs_one_behind_a_different_wall(self):
        target = mob("zombie", pos=(2.9, 64, 0.5))
        other = mob("skeleton", identifier=92, pos=(0.5, 64, 3.0))
        world = self.world(target, other)
        ex, state = world.session()
        self.window(world, state)
        self.check_attack(world, target, window=(1, 65, 0))
        skill = self.planner(world).choose(state).skill
        self.assertIsInstance(skill, HuntMob)
        self.assertEqual(progress_records(drive(skill, ex, state)), [{KILL_MOB: True}])
        self.assertEqual(ex.acts, ["dig", "attack", "place"])
        self.assertEqual(world.blocks[(1, 65, 0)], "dirt")

    def test_never_digs_if_second_monster_can_use_same_opening(self):
        target = mob("zombie", pos=(2.9, 64, 0.5))
        second = mob("zombie", identifier=92, pos=(3.7, 64, 0.5))
        world = self.world(target, second)
        ex, state = world.session()
        self.window(world, state)
        with self.assertRaisesRegex(Replan, "未确认可安全原地"):
            drive(HuntMob(guarded_only=True), ex, state)
        self.assertEqual(ex.acts, [])
        self.assertEqual(world.blocks[(1, 65, 0)], "dirt")

    def test_next_shelter_dispatch_recloses_an_interrupted_window(self):
        target = mob("zombie", pos=(2.9, 64, 0.5))
        world = self.world(target)
        ex, state = world.session()
        self.window(world, state, kind="mine")
        planner = self.planner(world)
        skill = planner.choose_urgent_survival_or_safe_mode(state, defer_mine_work=True).skill
        self.assertIsInstance(skill, HuntMob)
        skill.step(ex, state)
        self.assertNotIn((1, 65, 0), world.blocks)
        skill.abort()
        next_skill = planner.choose_urgent_survival_or_safe_mode(state, defer_mine_work=True).skill
        self.assertIsInstance(next_skill, NightShelter)
        drive(next_skill, ex, state)
        self.assertEqual(ex.acts, ["dig", "place"])
        self.assertEqual(world.blocks[(1, 65, 0)], "dirt")

    def test_lone_tunnel_mob_can_be_fought_without_chasing(self):
        target = mob("zombie", pos=(2.9, 64, 0.5))
        world = self.world(target)
        ex, state = world.session()
        remember_underground(state)
        state.record_entity_observation(state.world_scope(), monotonic(), state.pos, 14, ("hostile",), [target])
        state.set_safety_intent({"kind": "flee", "severity": "soft", "hostile": "zombie"})
        self.check_attack(world, target)
        skill = self.planner(world).choose(state).skill
        self.assertIsInstance(skill, HuntMob)
        self.assertEqual(progress_records(drive(skill, ex, state)), [{KILL_MOB: True}])
        self.assertEqual(ex.acts, ["attack"])
