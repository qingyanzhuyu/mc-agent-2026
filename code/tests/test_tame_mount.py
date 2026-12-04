"""Live roadside taming dispatch and bounded riding with observed outcomes."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from mcagent.loop.diamond_push import side_target_confirmed_reachable
from mcagent.loop.engine import LoopConfig, MainLoop
from mcagent.loop.goals import FIRST_IRON_GOALS, GOAL_MAP, rank_actionable_goals
from mcagent.loop.objective_opportunities import OBJECTIVE_ENTITY_TYPES, immediate_opportunity_ready
from mcagent.loop.policy import CampaignPlanner, RulePlanner
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import t2_overworld
from mcagent.skills.t2_overworld import TameAnimal
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for

from test_stage2_overworld import OverworldTestWorld, _flat_floor


_GOAL = GOAL_MAP["tame_an_animal"]
_MOUNTS = ("horse", "donkey", "llama", "trader_llama")
_FIRST_IRON_LEDGER = tuple(g for g in GOAL_MAP.values() if g.id in FIRST_IRON_GOALS or g.id == _GOAL.id)


def _animal(name, *, eid=42, distance=2, **fields):
    return {"id": eid, "name": name, "type": "animal", "pos": [0.5 + distance, 64, 0.5], **fields}


class MountWorld(OverworldTestWorld):
    def __init__(self, name="horse", *, outcome="entity", items=None):
        self.mount = _animal(name)
        super().__init__(blocks=_flat_floor(x1=20), entities=[self.mount], items=items)
        self.outcome = outcome
        self.now = 0.0
        self.attempts = 0
        self.st["in_vehicle"] = None
        self.clock = SimpleNamespace(monotonic=lambda: self.now, sleep=self.advance)

    def interact(self, pos=None, entity_id=None, item=None, *, stop_on=None):
        if entity_id != self.mount["id"]:
            return super().interact(pos, entity_id, item, stop_on=stop_on)
        if self.st["in_vehicle"] or item is not None or self.held:
            raise AssertionError("必须在未骑乘状态下用空手试乘")
        self.calls.append(("interact", {"entity_id": entity_id}))
        self.attempts += 1
        self.mounted_at = self.now
        self.st.update(in_vehicle={"id": entity_id, "name": self.mount["name"]}, on_ground=False)
        return {"in_vehicle": self.st["in_vehicle"]}

    def dismount(self, *, stop_on=None):
        if not self.st["in_vehicle"]:
            raise AssertionError("已被甩下时不应再发下马动作")
        self.st.update(in_vehicle=None, on_ground=True)
        return {"dismounted": True, "pos": self.st["pos"]}

    def advance(self, seconds):
        self.now += seconds
        if not self.st["in_vehicle"]:
            return
        if self.outcome == "hurt":
            self.st["health"] = 17
        elif self.outcome == "hostile":
            self.st["nearest_hostile"] = {"name": "zombie", "dist": 4}
        elif self.now - self.mounted_at >= 1.0:
            if self.attempts <= 2 or self.outcome in ("always_bucks", "already_achieved"):
                self.st.update(in_vehicle=None, on_ground=True)
                if self.attempts == 1:
                    self.mount["pos"][0] += 5
            elif self.outcome == "entity":
                self.mount["tamed"] = True
            elif self.outcome == "advancement":
                self.adv_completed.add("minecraft:husbandry/tame_an_animal")


class TameMountTests(unittest.TestCase):
    def test_existing_roadside_read_opens_live_wolf_and_mount_opportunities(self):
        self.assertTrue({"wolf", *_MOUNTS} <= set(OBJECTIVE_ENTITY_TYPES))
        for name, items in (("wolf", {"bone": 1}), ("cat", {"salmon": 1}), *((m, {}) for m in _MOUNTS)):
            with self.subTest(name=name):
                animal = _animal(name, distance=18)
                world = OverworldTestWorld(entities=[animal], items=items)
                ex, state = world.session()
                memo = memo_for(state)
                memo.record_landmark(name, animal["pos"], meta={"entity": name})
                self.assertFalse(immediate_opportunity_ready(_GOAL.id, state, state.st, memo))
                self.assertTrue(side_target_confirmed_reachable(_GOAL, state, state.st, memo))
                planner = RulePlanner(ledger=(_GOAL,), target_goal=_GOAL.id)
                loop = MainLoop(world, state, ex, planner, config=LoopConfig(enable_monitor=False), log=lambda _: None)
                loop._maybe_roadside_scan(force=True)
                self.assertTrue(immediate_opportunity_ready(_GOAL.id, state, state.st, memo))
                self.assertEqual(side_target_confirmed_reachable(_GOAL, state, state.st, memo), "")
                skill, reason = planner.expand_objective_skill(state)
                self.assertIsInstance(skill, TameAnimal, reason)
                self.assertEqual(sum(name == "get_entities" for name, _ in world.calls), 1)

    def test_immediate_gate_rejects_unsafe_or_ineligible_candidates(self):
        for entity, items, status in (
            (_animal("wolf"), {"cod": 1}, {}),
            (_animal("horse", distance=24.1), {}, {}),
            (_animal("horse", tamed=True), {}, {}),
            (_animal("donkey", baby=True), {}, {}),
            (_animal("llama", health=0), {}, {}),
            (_animal("wolf"), {"bone": 1}, {"on_ground": False}),
            (_animal("wolf"), {"bone": 1}, {"nearest_hostile": {"name": "zombie", "dist": 4}}),
            (_animal("llama"), {}, {"dimension": "the_nether"}),
        ):
            with self.subTest(entity=entity, status=status):
                world = OverworldTestWorld(items=items)
                world.st.update(status)
                _, state = world.session()
                memo = memo_for(state)
                memo.record_objective_entities(state.world_scope(), [entity])
                self.assertFalse(immediate_opportunity_ready(_GOAL.id, state, state.st, memo))

    def test_taming_stays_out_of_ranked_jobs_without_live_surface_evidence(self):
        _, state = OverworldTestWorld().session()
        memo = memo_for(state)
        ledger = (_GOAL, GOAL_MAP["prep_wood"])
        horse = _animal("horse")
        memo.record_landmark("horse", horse["pos"], meta={"entity": "horse"})
        self.assertEqual(rank_actionable_goals(state, ledger)[0].step_goal.id, "prep_wood")
        memo.record_objective_entities(state.world_scope(), [horse])
        self.assertEqual(rank_actionable_goals(state, ledger)[0].step_goal.id, _GOAL.id)
        state.set_sealed_shelter({"pos": state.pos})
        self.assertFalse(immediate_opportunity_ready(_GOAL.id, state, state.st, memo))
        self.assertEqual(rank_actionable_goals(state, ledger)[0].step_goal.id, "prep_wood")
        state.set_sealed_shelter(None)
        memo.set_mine_shaft((-1, 65, 0), lowest_pos=(0, 64, 0))
        self.assertFalse(immediate_opportunity_ready(_GOAL.id, state, state.st, memo))

    def test_campaign_takes_new_roadside_opportunity_during_first_iron(self):
        for species, supplies in (("wolf", {"bone": 1}), ("horse", {})):
            with self.subTest(species=species):
                world = OverworldTestWorld(blocks=_flat_floor(), items={
                    "oak_planks": 8, "stone_pickaxe": 1, "stone_axe": 1, "stone_sword": 1, "furnace": 1,
                    **supplies,
                })
                _, state = world.session()
                telemetry = []
                now = 0.0
                planner = CampaignPlanner(strategy="rule", ledger=_FIRST_IRON_LEDGER, clock=lambda: now,
                                          review_interval_s=600, on_objective_telemetry=telemetry.append)
                memo = memo_for(state)
                animal = _animal(species, distance=18)
                memo.record_landmark(species, animal["pos"], meta={"entity": species})
                mining = planner.select(state, [])
                self.assertEqual(mining.skill.name, "mine_stone")
                self.assertEqual(planner.select(state, []).objective.goal_id, mining.objective.goal_id)

                now = 2.0
                memo.record_objective_entities(state.world_scope(), [animal])
                state.invalidate_inventory()
                self.assertEqual(planner.select(state, []).objective.goal_id, mining.objective.goal_id)
                state.set_inventory(world.inventory())
                decision = planner.select(state, [])
                self.assertIsInstance(decision.skill, TameAnimal, decision.reason)
                self.assertEqual(decision.objective_trigger, "t2_roadside_opportunity")
                self.assertEqual(telemetry[-1]["replaced_goal_id"], mining.objective.goal_id)
                self.assertIsNone(planner.select(state, []).objective_trigger)
                self.assertEqual(sum(e["trigger"] == "t2_roadside_opportunity" for e in telemetry), 1)

    def test_campaign_keeps_urgent_escape_above_roadside_mount(self):
        world = MountWorld()
        _, state = world.session()
        memo_for(state).record_objective_entities(state.world_scope(), [world.mount])
        world.st["nearest_hostile"] = {"id": 99, "name": "creeper", "dist": 2, "pos": [0.5, 64, 2.5]}
        state.set_status(world.status())
        decision = CampaignPlanner(strategy="rule", ledger=_FIRST_IRON_LEDGER).select(state, [])
        self.assertEqual(decision.skill.name, "emergency_escape")

    def test_remounts_after_two_bucks_and_dismounts_after_confirmation(self):
        for name, outcome in (("horse", "entity"), ("donkey", "advancement"), ("llama", "entity"),
                              ("trader_llama", "advancement")):
            with self.subTest(name=name):
                world = MountWorld(name, outcome=outcome, items={"hay_block": 1, "stone_pickaxe": 1})
                ex, state = world.session()
                skill = TameAnimal()
                with patch.object(t2_overworld, "time", world.clock):
                    drive(skill, ex, state)
                self.assertEqual(ex.acts, ["interact", "move_to", "interact", "interact", "dismount"])
                self.assertEqual(world.items, {"hay_block": 1, "stone_pickaxe": 1})
                self.assertFalse(state.st["in_vehicle"])
                self.assertTrue(state.st["on_ground"])
                self.assertEqual(skill.verify_done(state), "")

    def test_mount_follows_fresh_position_but_bounds_the_chase(self):
        class MovingMountWorld(MountWorld):
            def __init__(self, drifts):
                super().__init__()
                self.mount["pos"] = [6.5, 64, 0.5]
                self.drifts = drifts

            def move_to(self, *args, **kwargs):
                receipt = super().move_to(*args, **kwargs)
                if self.drifts:
                    x, y, z = self.mount["pos"]
                    self.mount["pos"] = [x + 6, y, z]
                    self.drifts -= 1
                return receipt

        world = MovingMountWorld(drifts=1)
        ex, state = world.session()
        skill = TameAnimal()
        with patch.object(t2_overworld, "time", world.clock):
            drive(skill, ex, state)
        self.assertEqual(ex.acts[:3], ["move_to", "move_to", "interact"])
        moves = [args["pos"] for name, args in world.calls if name == "move_to"]
        self.assertLessEqual(abs(moves[0][0] - 6.5), 4)
        self.assertLessEqual(abs(moves[1][0] - 12.5), 4)
        self.assertTrue(world.mount["tamed"])
        self.assertFalse(state.st["in_vehicle"])
        self.assertEqual(skill.verify_done(state), "")

        world = MovingMountWorld(drifts=3)
        ex, state = world.session()
        with patch.object(t2_overworld, "time", world.clock), self.assertRaises(Replan):
            drive(TameAnimal(), ex, state)
        self.assertEqual(ex.acts, ["move_to"] * 3)

    def test_held_tool_does_not_qualify_as_empty_hand(self):
        world = MountWorld(items={"stone_pickaxe": 1})
        world.held = {"name": "stone_pickaxe", "count": 1}
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_objective_entities(state.world_scope(), [world.mount])
        self.assertFalse(immediate_opportunity_ready(_GOAL.id, state, state.st, memo))
        with self.assertRaisesRegex(Replan, "空手"):
            drive(TameAnimal(), ex, state)
        self.assertEqual(ex.acts, [])

    def test_damage_or_near_hostile_dismounts_without_remounting(self):
        for outcome in ("hurt", "hostile"):
            with self.subTest(outcome=outcome):
                world = MountWorld(outcome=outcome)
                ex, state = world.session()
                skill = TameAnimal()
                with patch.object(t2_overworld, "time", world.clock), self.assertRaises(Replan):
                    drive(skill, ex, state)
                self.assertEqual(ex.acts, ["interact", "dismount"])
                self.assertFalse(world.st["in_vehicle"])
                self.assertTrue(skill.verify_done(state))

    def test_bucking_stops_after_ten_attempts_even_with_old_advancement(self):
        world = MountWorld(outcome="already_achieved")
        world.adv_completed.add("minecraft:husbandry/tame_an_animal")
        ex, state = world.session()
        skill = TameAnimal()
        with patch.object(t2_overworld, "time", world.clock), self.assertRaisesRegex(Replan, "预算耗尽"):
            drive(skill, ex, state)
        self.assertEqual(world.attempts, 10)
        self.assertFalse(world.st["in_vehicle"])
        self.assertTrue(skill.verify_done(state))

    def test_abort_releases_the_mount(self):
        world = MountWorld()
        ex, state = world.session()
        skill = TameAnimal()
        self.assertFalse(skill.step(ex, state))
        self.assertTrue(world.st["in_vehicle"])
        skill.abort()
        self.assertFalse(world.st["in_vehicle"])

    def test_feeding_takes_precedence_and_consumption_alone_is_not_success(self):
        world = MountWorld(items={"bone": 1})
        world.entities.append(_animal("wolf", eid=43, distance=3))
        world.tame_after_feeds = 2
        ex, state = world.session()
        skill = TameAnimal()
        with self.assertRaisesRegex(Replan, "投喂后未确认驯服"):
            drive(skill, ex, state)
        self.assertEqual(world.attempts, 0)
        self.assertEqual(state.count("bone"), 0)
        self.assertTrue(skill.verify_done(state, {"bone": 1}))

    def test_wolf_drift_between_feeds_and_fifth_bone_tame(self):
        wolf = _animal("wolf", distance=3)

        class MovingWolfWorld(OverworldTestWorld):
            def interact(self, *args, **kwargs):
                receipt = super().interact(*args, **kwargs)
                if self._feeds.get(wolf["id"]) == 1:
                    x, y, z = wolf["pos"]
                    wolf["pos"] = [x + 6, y, z]
                return receipt

        world = MovingWolfWorld(blocks=_flat_floor(x1=20), entities=[wolf], items={"bone": 6})
        world.tame_after_feeds = 5
        ex, state = world.session()
        skill = TameAnimal()
        drive(skill, ex, state)
        self.assertEqual(ex.acts, ["interact", "move_to", *(["interact"] * 4)])
        self.assertTrue(wolf["tamed"])
        self.assertEqual(state.count("bone"), 1)
        self.assertEqual(skill.verify_done(state), "")

    def test_feeding_stops_after_eight_tries_with_bones_remaining(self):
        wolf = _animal("wolf")
        world = OverworldTestWorld(blocks=_flat_floor(), entities=[wolf], items={"bone": 10})
        world.tame_after_feeds = 9
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "投喂后未确认驯服"):
            drive(TameAnimal(), ex, state)
        self.assertEqual(state.count("bone"), 2)
        self.assertFalse(wolf.get("tamed"))

    def test_cached_wolf_missing_from_live_scan_does_not_move(self):
        world = OverworldTestWorld(blocks=_flat_floor(), items={"bone": 1})
        ex, state = world.session()
        memo_for(state).record_objective_entities(state.world_scope(), [_animal("wolf")])
        with self.assertRaises(EnvBlocked):
            drive(TameAnimal(), ex, state)
        self.assertEqual(ex.acts, [])
