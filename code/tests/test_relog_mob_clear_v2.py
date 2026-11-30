"""Offline policy and loop scenarios for deliberate mob-clearing reconnects."""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

from mcagent.loop.auditor import SoakObserver
from mcagent.loop.engine import LoopConfig, MainLoop
from mcagent.loop.policy import CampaignPlanner
from mcagent.skills.base import Param, Skill, rec
from mcagent.skills.combat_eval import should_relog_clear_hostiles
from mcagent.skills.testing import GridWorld

ORIGIN = (-8.5, 64.0, -8.5)


def mob(name, eid, dx, dz=0):
    x, y, z = ORIGIN
    return {"type": "hostile", "name": name, "id": eid, "pos": [x + dx, y, z + dz],
            "dist": math.hypot(dx, dz), "health": 20}


class RelogWorld(GridWorld):
    def __init__(self):
        super().__init__(pos=ORIGIN)
        self.st.update(dimension="overworld", is_day=True)
        self.now = 100.0
        self.stop_released = True
        self.mobs = []
        self.after_relog = []
        self.hurt_by = None
        self.moves_on_ready = None

    def set_mobs(self, mobs):
        self.mobs = mobs
        self.st["nearest_hostile"] = min(mobs, key=lambda m: m["dist"], default=None)

    def get_entities(self, radius=32, types=None):
        self.calls.append(("get_entities", {"radius": radius}))
        observed = [{**m, "dist": math.dist(self.st["pos"], m["pos"])} for m in self.mobs]
        return {"entities": [m for m in observed if m["dist"] <= radius]}

    def events(self, since=0, limit=100):
        if self.hurt_by and since == 0:
            return {"last_seq": 1, "events": [{"seq": 1, "type": "hurt", **self.hurt_by}]}
        return super().events(since, limit)

    def advancements(self, **kwargs):
        return {"advancements": []}

    def stop(self):
        return {**super().stop(), "released": self.stop_released}

    def disconnect(self):
        self.calls.append(("disconnect", {}))

    def ensure_connected(self, *, min_interval_s):
        self.calls.append(("ensure_connected", {"min_interval_s": min_interval_s}))
        self.now += min_interval_s
        self.set_mobs(self.after_relog)
        if self.moves_on_ready is not None:
            self.st["pos"] = self.moves_on_ready

    def wait_ready(self, timeout=120):
        self.calls.append(("wait_ready", {}))
        return self.status()


class RelogTriggerTests(unittest.TestCase):
    def setUp(self):
        self.world = RelogWorld()
        self.ex, self.state = self.world.session()

    def decide(self, mobs, goal=None):
        self.world.set_mobs(mobs)
        self.state.set_status(self.world.status())
        return should_relog_clear_hostiles(self.ex, self.state, goal)

    def test_surrounded_and_same_quadrant_pack_are_distinct_reasons(self):
        one = mob("zombie", 1, 9, 8)
        for expected, pack in (
            ("surrounded", [one, mob("skeleton", 2, -9, 3), mob("zombie", 3, -3, -9)]),
            ("hostile_count", [one, mob("skeleton", 2, 10, 3), mob("zombie", 3, 6, 9)]),
        ):
            with self.subTest(expected=expected):
                self.assertEqual(self.decide(pack).reason, expected)
        self.assertIsNone(self.decide([one, mob("skeleton", 2, 11, 3), mob("zombie", 3, 15, 5)]))

    def test_neutral_species_do_not_turn_two_enemies_into_a_pack(self):
        hostiles = [mob("zombie", 1, 11, 5), mob("skeleton", 2, -10, 6)]
        # likely_attacker is nearest, not a confirmed source (v1.3.21 §3.6).
        stander = mob("enderman", 3, -9, -8)
        self.state.drain(self.world)
        self.world.hurt_by = {"source": "mob_attack", "source_entity": hostiles[0], "likely_attacker": stander}
        self.state.drain(self.world)
        for neutral in (stander, mob("spider", 3, -9, -8), mob("zombified_piglin", 3, -9, -8)):
            with self.subTest(neutral=neutral["name"]):
                self.assertIsNone(self.decide([neutral]))
                self.assertIsNone(self.decide([*hostiles, neutral]))

    def test_confirmed_neutral_attacker_and_night_spider_count(self):
        hostiles = [mob("zombie", 1, 11, 5), mob("skeleton", 2, -10, 6)]
        spider = mob("spider", 3, -9, -8)
        self.world.st["is_day"] = False
        self.assertEqual(self.decide([*hostiles, spider]).reason, "surrounded")
        self.world.st["is_day"] = True
        self.state.drain(self.world)
        enderman = mob("enderman", 3, -9, -8)
        self.world.hurt_by = {"source": "mob_attack", "source_entity": enderman}
        self.state.drain(self.world)
        self.assertEqual(self.decide([*hostiles, enderman]).reason, "surrounded")

    def test_high_risk_threshold_and_target_exemption(self):
        # A dry exit exists; only immediate/high-risk mobs bypass the evasion check.
        self.world.blocks[-8, 63, -9] = "stone"
        self.assertEqual(self.decide([mob("creeper", 1, 7)]).threat, "creeper")
        self.assertIsNone(self.decide([mob("creeper", 1, 7.1)]))
        for name in ("witch", "ravager", "piglin_brute", "ghast", "warden", "blaze"):
            with self.subTest(name=name):
                self.assertEqual(self.decide([mob(name, 1, 12)]).threat, name)
        blaze = mob("blaze", 1, 4)
        self.assertIsNone(self.decide([blaze], "obtain_blaze_rod"))
        self.assertIsNone(self.decide([mob("ghast", 1, 5)], "spyglass_at_ghast"))
        self.assertIsNotNone(self.decide([blaze, mob("blaze", 2, 5), mob("blaze", 3, 6)], "obtain_blaze_rod"))

    def test_ordinary_mob_requires_closeness_weakness_and_blocked_escape(self):
        self.world.st["health"] = 10
        for name in ("zombie", "skeleton", "drowned"):
            with self.subTest(name=name):
                self.assertIsNone(self.decide([mob(name, 1, 12)]))
                self.assertIsNone(self.decide([mob(name, 1, 8.01)]))
        zombie = mob("zombie", 1, -8)
        self.assertEqual(self.decide([zombie]).threat, "zombie")
        self.assertIsNone(self.decide([zombie], "kill_a_mob"))
        self.world.blocks[-8, 63, -9] = "stone"
        self.world.invalidate_block_cache()
        self.assertIsNone(self.decide([zombie]))
        self.world.blocks.clear()
        self.world.invalidate_block_cache()
        self.state.set_inventory({"items": [{"name": "diamond_sword", "count": 1}]})
        self.assertIsNone(self.decide([zombie]))

    def test_sealed_shelter_never_scans_or_relogs(self):
        self.state.set_sealed_shelter({"dim": "overworld", "pos": ORIGIN})
        self.assertIsNone(self.decide([mob("creeper", 1, 3), mob("zombie", 2, 4), mob("zombie", 3, 5)]))
        self.assertFalse(self.world.calls)


class DigUntilInterrupted(Skill):
    name = "dig_until_interrupted"
    goal = "relog_test:dig"

    def run(self, ex, state):
        try:
            ex.posture(sneak=True)
            yield rec("dig", ex.dig([0, 63, 0]))
            ex.client.set_mobs([mob("witch", 1, 6)])
            state.refresh_status(ex.client, max_age_s=0)
            yield rec("dig", ex.dig([0, 63, 1]))
            yield rec("dig", ex.dig([0, 63, 2]))
        finally:
            ex.posture(sneak=False)


class TestEscapeSkill(Skill):
    name = "emergency_escape"
    goal = "relog_test:flee"
    params = {"intent": Param(str, "intent", default="flee", choices=("flee",))}

    @classmethod
    def blocked(cls, state):
        return "no close threat" if state.st["nearest_hostile"]["dist"] > 12 else ""

    def run(self, ex, state):
        yield rec("move_to", ex.move_to(pos=[ORIGIN[0] - 25, ORIGIN[1], ORIGIN[2]]))


class RelogLoopTests(unittest.TestCase):
    def setUp(self):
        self.world = RelogWorld()
        self.ex, self.state = self.world.session()
        self.planner = CampaignPlanner(mode="focus", focus_skill=DigUntilInterrupted.name, registry={
            DigUntilInterrupted.name: DigUntilInterrupted, TestEscapeSkill.name: TestEscapeSkill,
        })
        self.logs = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(self.logs.cleanup)
        self.observer = SoakObserver(self.logs.name)
        self.loop = MainLoop(self.world, self.state, self.ex, self.planner, observer=self.observer,
                             config=LoopConfig(enable_monitor=False, max_steps=3, enable_roadside_scan=False),
                             clock=lambda: self.world.now, log=lambda *_: None)

    def event_rows(self, event):
        rows = (json.loads(line) for line in self.observer.timeline_path.read_text(encoding="utf-8").splitlines())
        return [row for row in rows if row["event"] == event]

    def threat(self):
        target = mob("creeper", 1, 6)
        target["pos"] = [self.world.st["pos"][0] + 6, *self.world.st["pos"][1:]]
        self.world.set_mobs([target])
        self.state.set_status(self.world.status())

    def test_order_and_cooldown_include_the_31_second_reconnect(self):
        self.threat()
        self.assertTrue(self.loop._maybe_relog_clear_hostiles())
        self.assertEqual(self.world.calls, [
            ("get_entities", {"radius": 14}), ("stop", {}), ("disconnect", {}),
            ("ensure_connected", {"min_interval_s": 31.0}), ("wait_ready", {}),
            ("get_entities", {"radius": 14}),
        ])
        self.assertEqual(self.event_rows("relog_mob_clear")[0]["remaining_hostiles"], 0)
        self.threat()
        self.world.now += 28.99
        before = len(self.world.calls)
        self.assertFalse(self.loop._maybe_relog_clear_hostiles())
        self.assertEqual(len(self.world.calls), before)
        self.world.now = 160.0
        self.assertTrue(self.loop._maybe_relog_clear_hostiles())

    def test_unreleased_action_lock_keeps_the_session_connected(self):
        self.threat()
        self.world.stop_released = False
        self.assertFalse(self.loop._maybe_relog_clear_hostiles())
        self.assertNotIn("disconnect", [name for name, _ in self.world.calls])

    def test_disabled_policy_leaves_existing_safety_in_charge(self):
        self.threat()
        self.loop.config.enable_mob_relog = False
        self.assertFalse(self.loop._maybe_relog_clear_hostiles())
        self.assertFalse(self.world.calls)

    def test_mid_skill_relog_aborts_and_dispatches_escape_on_residual(self):
        # A residual beyond the ordinary 12-block skill start gate still needs the handoff.
        self.world.after_relog = [mob("witch", 2, -13)]
        self.loop.run()
        calls = self.world.calls
        disconnect = calls.index(("disconnect", {}))
        self.assertIn(("posture", {"sneak": False, "shield": None}), calls[:disconnect])
        self.assertEqual([name for name, _ in calls].count("dig"), 2)
        self.assertIn("move_to", [name for name, _ in calls[disconnect + 1:]])
        self.assertEqual(self.event_rows("skill_end")[0]["outcome"], "safety_preempted")
        event, = self.event_rows("relog_mob_clear")
        self.assertEqual(event["chunk"], ["overworld", -1, -1])
        self.assertEqual(event["remaining_hostiles"], 1)
        self.assertEqual(event["chunk_backoff_s"], 180.0)
        self.world.st["pos"] = ORIGIN
        self.threat()
        self.world.now = 310.99  # 131 (ready) + 180 seconds.
        self.assertFalse(self.loop._maybe_relog_clear_hostiles())
        # The backoff applies to this chunk, not all of the dimension.
        self.world.st["pos"] = [ORIGIN[0] + 16, *ORIGIN[1:]]
        self.threat()
        self.assertTrue(self.loop._maybe_relog_clear_hostiles())
        self.world.now = 370.99
        self.world.st["pos"] = ORIGIN
        self.threat()
        self.assertTrue(self.loop._maybe_relog_clear_hostiles())

    def test_residual_in_a_new_chunk_does_not_back_off_origin(self):
        self.threat()
        self.world.after_relog = [mob("zombie", 2, 4)]
        self.world.moves_on_ready = [ORIGIN[0] + 9, *ORIGIN[1:]]
        self.assertTrue(self.loop._maybe_relog_clear_hostiles())
        event, = self.event_rows("relog_mob_clear")
        self.assertEqual(event["remaining_hostiles"], 1)
        self.assertEqual(event["chunk_backoff_s"], 0)
