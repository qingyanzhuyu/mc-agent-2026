"""C-1566: survey the Nether landing before returning; use it for the next trip."""
from __future__ import annotations

import unittest

from mcagent.loop.policy import RulePlanner
from mcagent.runtime import State
from mcagent.skills import nether_landing_scout as scout, nether_open
from mcagent.skills.nether_portal import (
    nether_block_requirement, nether_preflight_item, nether_preflight_missing, nether_preflight_plan,
)
from mcagent.skills.world_memo import memo_for

_GATE = (100, 63, 100)


def _status(*, health=20.0, dimension="the_nether"):
    return {
        "ready": True, "alive": True, "dimension": dimension, "pos": [100.5, 64.0, 100.5],
        "health": health, "food": 20, "on_ground": True, "biome": "nether_wastes",
    }


class _Client:
    def __init__(self, *, statuses=None, blocks=(), entities=(), support=None):
        self.client = self
        self.statuses = list(statuses) if statuses else [_status()]
        self.blocks = blocks
        self.entities = entities
        self.support = {(100, 63, 100): {"name": "netherrack"}} if support is None else support
        self.calls = []

    def status(self, timeout=None):
        self.calls.append("status")
        return dict(self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0])

    def find_blocks(self, *, types, radius, limit):
        self.calls.append("find_blocks")
        return {"blocks": list(self.blocks)}

    def get_entities(self, *, radius, types):
        self.calls.append("get_entities")
        return {"entities": list(self.entities)}

    def get_blocks_batch(self, positions, **kwargs):
        self.calls.append("get_blocks_batch")
        return {tuple(pos): self.support[tuple(pos)] for pos in positions if tuple(pos) in self.support}


def _state(*, dimension="overworld", health=20.0, items=None, **extra):
    state = State()
    state.st = _status(health=health, dimension=dimension)
    if items is None:
        items = {"bread": 4, "cobblestone": 20, "flint_and_steel": 1}
    state.set_inventory({"items": [{"slot": slot, "name": name, "count": count}
                                   for slot, (name, count) in enumerate({**items, **extra}.items()) if count]})
    return state


def _preflight_state(**kwargs):
    state = _state(**kwargs)
    state.completed_advancements = {"minecraft:story/enter_the_nether"}
    memo_for(state).record_active_portal(_GATE, dimension="overworld")
    return state


def _with_survey(state, **over):
    row = {
        "dimension": "the_nether", "read_at": 1.0, "read_s": 0.4,
        "portal": [106, 64, 100], "source_portal": list(_GATE),
        "biome": "nether_wastes", "blocks": {}, "counts": {}, "entities": {},
        "entity_nearest": {}, "hazards": {}, "open": False, "safe": True, "complete": True,
        "support": {"foot_solid": True, "solid_around": 8, "drop": 0, "bottom": None},
    }
    memo_for(state).record_nether_landing({**row, **over})
    return state


class ScoutReadingTests(unittest.TestCase):
    def test_reads_lava_support_entities_and_biome(self):
        ex = _Client(blocks=[
            {"name": "lava", "pos": [106, 63, 100], "dist": 6.0},
            {"name": "nether_bricks", "pos": [112, 64, 100], "dist": 12.0},
            {"name": "nether_portal", "pos": [106, 64, 100], "dist": 6.0},
        ], entities=[{"name": "ghast", "dist": 20.3}])

        survey = scout.scout_nether_landing(ex, _state(dimension="the_nether"))

        self.assertEqual(survey["hazards"]["lava"], 6.0)
        self.assertEqual(survey["portal"], [106, 64, 100])
        self.assertEqual(survey["entities"], {"ghast": 1})
        self.assertEqual(survey["entity_nearest"]["ghast"], 20.3)
        self.assertEqual(survey["biome"], "nether_wastes")
        self.assertTrue(survey["support"]["foot_solid"])
        self.assertFalse(survey["safe"])
        self.assertEqual(survey["fortress"]["dir"], "east")
        self.assertTrue(survey["complete"])

    def test_open_drop_and_no_terrain_marks_open_landing(self):
        ex = _Client(support={(100, 63, 100): {"name": "air"}, (100, 60, 100): {"name": "netherrack"}})

        survey = scout.scout_nether_landing(ex, _state(dimension="the_nether"))

        self.assertFalse(survey["support"]["foot_solid"])
        self.assertEqual(survey["support"]["drop"], 3)
        self.assertTrue(survey["open"])
        self.assertFalse(survey["safe"])

    def test_damage_interrupts_before_support_and_entities(self):
        ex = _Client(statuses=[_status(), _status(health=15.0)])

        survey = scout.scout_nether_landing(ex, _state(dimension="the_nether"))

        self.assertEqual(survey["interrupted"], "hurt")
        self.assertFalse(survey["complete"])
        self.assertFalse(survey["safe"])
        self.assertNotIn("get_blocks_batch", ex.calls)
        self.assertNotIn("get_entities", ex.calls)

    def test_close_hostile_interrupts(self):
        ex = _Client(entities=[{"name": "blaze", "dist": 2.4}])

        survey = scout.scout_nether_landing(ex, _state(dimension="the_nether"))

        self.assertTrue(survey["interrupted"].startswith("hostile_close:blaze"))
        self.assertFalse(survey["complete"])

    def test_record_stores_survey_and_landmarks(self):
        ex = _Client(blocks=[
            {"name": "nether_bricks", "pos": [112, 64, 100], "dist": 12.0},
            {"name": "gilded_blackstone", "pos": [88, 64, 100], "dist": 12.0},
        ])
        state = _state(dimension="the_nether")
        memo = memo_for(state)

        scout.record_nether_landing(ex, state, source_portal=_GATE)

        self.assertEqual(memo.nether_landings()[0]["source_portal"], list(_GATE))
        self.assertEqual(memo.landmarks("nether_fortress", dimension="the_nether")[0], (112, 64, 100))
        bastion = memo.landmark_entries("bastion_remnant", dimension="the_nether")[0][1]
        self.assertEqual(bastion["danger"], "piglin")
        self.assertEqual(bastion["direction"], "west")

    def test_fresh_record_is_not_read_twice(self):
        ex = _Client()
        state = _state(dimension="the_nether")

        scout.record_nether_landing(ex, state, source_portal=_GATE)
        scout.record_nether_landing(ex, state, source_portal=_GATE)

        self.assertEqual(ex.calls.count("find_blocks"), 1)


class PreflightChecklistTests(unittest.TestCase):
    def test_without_survey_matches_original_list(self):
        state = _preflight_state(items={"cobblestone": 10, "flint_and_steel": 1})

        self.assertEqual(nether_preflight_missing(state), ["nether_food>=4", "cobblestone>=16"])
        self.assertEqual([item.code for item in nether_preflight_plan(state)],
                         ["nether_food>=4", "cobblestone>=16", "flint_and_steel"])

    def test_safe_landing_keeps_sixteen_blocks(self):
        state = _with_survey(_preflight_state())

        self.assertEqual(nether_preflight_missing(state), [])
        self.assertEqual(nether_block_requirement(state), 16)
        self.assertIn("落点安全", nether_preflight_item(state, "cobblestone>=").reason)

    def test_near_lava_demands_forty_eight(self):
        state = _with_survey(_preflight_state(), hazards={"lava": 6.0}, safe=False)

        self.assertEqual(nether_preflight_missing(state), ["cobblestone>=48"])
        self.assertIn("落点 6 格有岩浆", nether_preflight_item(state, "cobblestone>=").reason)
        self.assertFalse(nether_preflight_item(state, "water_bucket").required)

    def test_deep_drop_demands_forty_eight(self):
        state = _with_survey(_preflight_state(), support={"foot_solid": False, "drop": 5}, safe=False)

        self.assertEqual(nether_preflight_missing(state), ["cobblestone>=48"])
        self.assertIn("5 格", nether_preflight_item(state, "cobblestone>=").reason)

    def test_ghast_demands_cover_blocks(self):
        state = _with_survey(_preflight_state(), entities={"ghast": 1}, entity_nearest={"ghast": 20.0}, safe=False)

        self.assertEqual(nether_preflight_missing(state), ["cobblestone>=32"])
        self.assertIn("恶魂", nether_preflight_item(state, "cobblestone>=").reason)

    def test_open_landing_demands_cover_blocks(self):
        self.assertEqual(nether_preflight_missing(_with_survey(_preflight_state(), open=True)), ["cobblestone>=32"])

    def test_piglin_is_advisory_not_a_block(self):
        state = _with_survey(_preflight_state(), entities={"piglin": 2}, entity_nearest={"piglin": 12.0})

        self.assertEqual(nether_preflight_missing(state), [])
        self.assertFalse(nether_preflight_item(state, "gold_armor_for_piglin").required)
        self.assertIn("猪灵", nether_preflight_item(state, "gold_armor_for_piglin").reason)

    def test_close_hoglin_demands_weapon_and_health(self):
        state = _with_survey(_preflight_state(health=12.0), entities={"hoglin": 1}, entity_nearest={"hoglin": 10.0})

        self.assertEqual(nether_preflight_missing(state), ["weapon>=stone_sword", "health>=16"])
        self.assertIn("霍格林", nether_preflight_item(state, "weapon>=").reason)

    def test_far_threat_is_advisory(self):
        state = _with_survey(_preflight_state(), entities={"blaze": 1}, entity_nearest={"blaze": 28.0})

        self.assertEqual(nether_preflight_missing(state), [])
        self.assertFalse(nether_preflight_item(state, "weapon>=").required)

    def test_survey_of_another_gate_is_ignored(self):
        state = _with_survey(_preflight_state(cobblestone=10), source_portal=[500, 64, 500], hazards={"lava": 6.0})

        self.assertEqual(nether_preflight_missing(state), ["cobblestone>=16"])


class PolicyChecklistTests(unittest.TestCase):
    def test_policy_mines_extra_blocks_with_survey_reason(self):
        state = _with_survey(_preflight_state(stone_pickaxe=1), hazards={"lava": 5.0}, safe=False)

        skill, reason, _ = RulePlanner()._apply_nether_preflight(state, "build_and_enter_portal", {})

        self.assertEqual((skill.name, skill.args["count"]), ("mine_stone", 28))
        self.assertIn("岩浆", reason)

    def test_policy_crafts_stone_sword_for_hoglin(self):
        state = _with_survey(_preflight_state(cobblestone=64, cobbled_deepslate=8, stick=4, crafting_table=1,
                                             stone_pickaxe=1), entities={"hoglin": 1}, entity_nearest={"hoglin": 9.0})

        skill, reason, _ = RulePlanner()._apply_nether_preflight(state, "build_and_enter_portal", {})

        self.assertEqual((skill.name, skill.args["item"]), ("craft_gear", "stone_sword"))
        self.assertIn("霍格林", reason)

    def test_piglin_without_gold_keeps_deep_goals_near_the_gate(self):
        state = _with_survey(_state(dimension="the_nether", items={}), entities={"piglin": 1},
                             entity_nearest={"piglin": 10.0})

        self.assertTrue(scout.landing_gate_only(state))
        self.assertLess(nether_open.nether_order_weight("find_fortress", state), 0.1)

    def test_piglin_with_gold_armor_does_not_restrict(self):
        state = _with_survey(_state(dimension="the_nether", golden_boots=1, stone_pickaxe=1),
                             entities={"piglin": 1}, entity_nearest={"piglin": 10.0})

        self.assertFalse(scout.landing_gate_only(state))
        self.assertAlmostEqual(nether_open.nether_order_weight("find_fortress", state), 0.6)
