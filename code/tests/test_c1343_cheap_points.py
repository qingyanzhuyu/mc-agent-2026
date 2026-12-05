"""Offline regression coverage for the cheap-score combat, bed, iron and fishing paths."""
import math
import unittest
from unittest.mock import patch

from mcagent.loop.bed_dispatch import choose_bed_priority
from mcagent.loop.goals import GOAL_MAP
from mcagent.loop.opportunity import choose_guarded_hunt
from mcagent.loop.policy import RulePlanner
from mcagent.runtime import Replan
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.combat import HuntMob
from mcagent.skills.iron_gear import CraftIronGear, iron_pick_lost, opening_iron_armor
from mcagent.skills.night_shelter import NightShelter
from mcagent.skills.survival_camp import SleepInBed, bed_preparation
from mcagent.skills.survival_food import GatherFood
from mcagent.skills.surface_return import remember_underground
from mcagent.skills.t2_overworld import CatchAquaticMob, fishing_stance_safe, fishing_water_anchor_seen
from mcagent.skills.testing import drive
from mcagent.skills.wool_surface import nearest_wool_landmark
from mcagent.skills.world_memo import memo_for
from test_combat import CombatWorld, KILL_MOB, mob, progress_records
from test_day1_wool_bed import WoolWorld, sheep
from test_stage2_overworld import OverworldTestWorld


class GuardedHuntTests(unittest.TestCase):
    window = (1, 65, 0)

    def setUp(self):
        self.enterContext(patch.dict(_COOLDOWN, clear=True))

    def room(self, *targets):
        world = CombatWorld({"stone_axe": 1, "dirt": 2}, entities=targets, held="stone_axe")
        nearest = targets[0]
        world.st.update(health=12, time_of_day=15000,
                        nearest_hostile={"id": nearest["id"], "name": nearest["name"], "dist": 2.4})
        return world

    def seal(self, world, state):
        world.blocks.update({(1, 64, 0): "dirt", self.window: "dirt", (1, 66, 0): "stone",
                             (1, 65, -1): "stone", (1, 65, 1): "stone", (0, 65, 1): "stone",
                             (0, 64, 1): "stone"})
        state.set_sealed_shelter({"kind": "mine", "dim": "overworld", "pos": [0, 64, 0],
                                  "cap": self.window, "exit_plan": {"seal_cells": ((1, 64, 0), self.window)},
                                  "scope": state.world_scope(), "mine_cells": {(0, 64, 0): None}})

    def expect_kill(self, world, target, *, window=False):
        def attack(w, entity_id, chase, weapon, **_):
            self.assertEqual(entity_id, target["id"])
            self.assertFalse(chase)
            self.assertEqual(weapon, "stone_axe")
            if window:
                self.assertNotIn(self.window, w.blocks)
                self.assertEqual(w.blocks[(1, 64, 0)], "dirt")
            w.entities.remove(target)
            w.seen.add(KILL_MOB)
            return {"killed": True}
        world.queue("attack", attack)

    def test_window_exposes_one_mob_despite_other_sighting(self):
        target = mob("zombie", pos=(2.9, 64, 0.5))
        world = self.room(target, mob("skeleton", identifier=92, pos=(0.5, 64, 3)))
        ex, state = world.session()
        self.seal(world, state)
        self.expect_kill(world, target, window=True)
        rules = RulePlanner(ledger=(GOAL_MAP["kill_a_mob"],), station_client=world)
        decision = choose_guarded_hunt(rules, state, state.st)
        self.assertIsInstance(decision.skill, HuntMob)
        records = drive(decision.skill, ex, state)
        self.assertEqual(progress_records(records), [{KILL_MOB: True}])
        self.assertEqual(ex.acts, ["dig", "attack", "place"])
        self.assertEqual(world.blocks[self.window], "dirt")

    def test_shelter_does_not_dispatch_a_coarse_enemy_without_an_id(self):
        world = self.room(mob("zombie", pos=(2.9, 64, 0.5)))
        world.st["nearest_hostile"].pop("id")
        ex, state = world.session()
        self.seal(world, state)
        rules = RulePlanner(ledger=(GOAL_MAP["kill_a_mob"],), station_client=world)
        self.assertIsNone(choose_guarded_hunt(rules, state, state.st))
        with self.assertRaises(Replan):
            drive(HuntMob(guarded_only=True), ex, state)
        self.assertEqual(ex.acts, [])

    def test_opening_never_exposes_second_mob_through_same_lane(self):
        target = mob("zombie", pos=(2.9, 64, 0.5))
        world = self.room(target, mob("zombie", identifier=92, pos=(3.7, 64, 0.5)))
        ex, state = world.session()
        self.seal(world, state)
        with self.assertRaises(Replan):
            drive(HuntMob(guarded_only=True), ex, state)
        self.assertEqual(ex.acts, [])

    def test_next_shelter_dispatch_recloses_aborted_window(self):
        world = self.room(mob("zombie", pos=(2.9, 64, 0.5)))
        ex, state = world.session()
        self.seal(world, state)
        skill = HuntMob(guarded_only=True)
        skill.step(ex, state)
        skill.abort()
        drive(NightShelter(), ex, state)
        self.assertEqual(ex.acts, ["dig", "place"])
        self.assertEqual(world.blocks[self.window], "dirt")

    def test_single_mine_mob_and_daytime_burning_zombie(self):
        for underground in (False, True):
            with self.subTest(underground=underground):
                target = mob("zombie", pos=(2.9, 64, 0.5))
                world = self.room(target)
                if not underground:
                    target["on_fire"] = True
                    world.st.update(is_day=True, time_of_day=6000)
                ex, state = world.session()
                if underground:
                    remember_underground(state)
                self.expect_kill(world, target)
                self.assertEqual(progress_records(drive(HuntMob(guarded_only=True), ex, state)), [{KILL_MOB: True}])
                self.assertEqual(ex.acts, ["attack"])

    def test_injured_player_or_unconfirmed_fire_does_not_engage(self):
        for burning, health in ((None, 12), (True, 11)):
            with self.subTest(burning=burning, health=health):
                target = mob("zombie", pos=(2.9, 64, 0.5))
                target["on_fire"] = burning
                world = self.room(target)
                world.st.update(is_day=True, time_of_day=6000, health=health)
                ex, state = world.session()
                with self.assertRaises(Replan):
                    drive(HuntMob(guarded_only=True), ex, state)
                self.assertEqual(ex.acts, [])


class CheapMaterialTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(_COOLDOWN, clear=True))

    def test_four_string_make_one_wool_without_a_sheep_or_table(self):
        world = CombatWorld({"string": 5})
        world.st.update(is_day=True, time_of_day=6000)
        world.craft_batch("white_wool", {"string": 4})
        ex, state = world.session()
        requirement, name, args = bed_preparation(state, state.st)
        self.assertEqual((requirement, name), ("@bed_wool_source", "gather_food"))
        self.assertEqual(args["bed_source"], "string")
        drive(GatherFood(**args), ex, state)
        self.assertEqual((state.count("white_wool"), state.count("string")), (1, 1))
        self.assertEqual(ex.acts, ["craft"])

    def test_boots_before_a_first_pick_with_four_ingots_or_four_ore(self):
        for item in ("iron_ingot", "raw_iron", "iron_ore"):
            with self.subTest(item=item):
                world = CombatWorld({item: 4})
                _, state = world.session()
                self.assertEqual(opening_iron_armor(state), ("iron_boots", 4))

    def test_funded_first_pick_takes_priority_and_healthy_pick_keeps_boots_kit_gate(self):
        for gear, expected in (
            ({"stick": 2}, None),
            ({}, ("iron_boots", 4)),
            ({"iron_pickaxe": 1}, ("iron_helmet", 5)),
        ):
            with self.subTest(gear=gear):
                world = CombatWorld({"iron_ingot": 7, "crafting_table": 1, **gear})
                _, state = world.session()
                self.assertEqual(opening_iron_armor(state), expected)
                self.assertEqual(CraftIronGear(item="iron_boots").can_start(state), expected == ("iron_boots", 4))

    def test_runtime_crafts_boots_without_a_pick_shield_or_bucket(self):
        world = CombatWorld({"iron_ingot": 4})
        world.st.update(is_day=True, time_of_day=6000)
        world.workbench()
        world.craft_batch("iron_boots", {"iron_ingot": 4})
        world.equip_expected()
        ex, state = world.session()
        drive(CraftIronGear(item="iron_boots"), ex, state)
        self.assertEqual(ex.acts, ["craft", "equip"])

    def test_worn_pick_reserves_three_before_first_helmet(self):
        world = CombatWorld({"iron_ingot": 8, "iron_pickaxe": 1})
        _, state = world.session()
        inv = world.inventory()
        next(row for row in inv["items"] if row["name"] == "iron_pickaxe")["durability"] = [10, 250]
        state.set_inventory(inv)
        self.assertEqual(opening_iron_armor(state), ("iron_helmet", 8))

    def test_remembered_outline_can_select_sheep_beyond_sixty_four(self):
        world = CombatWorld({"shears": 1})
        _, state = world.session()
        memo_for(state).record_landmark("sheep_flock", (71, 64, 0))
        self.assertEqual(nearest_wool_landmark(state, state.pos), (71, 64, 0))

    def test_missing_milestone_pick_blocks_boots_and_helmet_before_rebuild(self):
        world = CombatWorld({"iron_ingot": 8})
        ex, state = world.session()
        state.completed_advancements.add("minecraft:story/iron_tools")
        self.assertTrue(iron_pick_lost(state))
        self.assertIsNone(opening_iron_armor(state))
        for item in ("iron_boots", "iron_helmet"):
            self.assertFalse(CraftIronGear(item=item).can_start(state))
            with self.assertRaises(Replan):
                drive(CraftIronGear(item=item), ex, state)
        self.assertEqual(ex.acts, [])

    def test_known_village_bed_can_be_slept_in_or_collected_without_wool(self):
        foot, head = (8, 64, 0), (9, 64, 0)

        class VillageBedWorld(WoolWorld):
            def dig(self, pos, collect=True, *, tool=None, stop_on=None):
                receipt = super().dig(pos, collect, stop_on=stop_on)
                if tuple(pos) in (foot, head):
                    self.blocks.pop(head if tuple(pos) == foot else foot, None)
                return receipt

        for daytime in (False, True):
            with self.subTest(day=daytime):
                world = VillageBedWorld(blocks={foot: "white_bed", head: "white_bed"},
                                        is_day=daytime, time_of_day=6000 if daytime else 15000)
                ex, state = world.session()
                memo = memo_for(state)
                memo.record_station("white_bed", foot, scope="field")
                memo.record_seen("station", "white_bed", foot, tag="village_bed", status="reachable")
                if daytime:
                    _, _, args = bed_preparation(state, state.st)
                    self.assertEqual(args["bed_source"], "village")
                    drive(GatherFood(**args), ex, state)
                    self.assertEqual(ex.acts, ["move_to", "dig"])
                    self.assertEqual(state.count("white_bed"), 1)
                    self.assertFalse(world.slept)
                else:
                    drive(SleepInBed(), ex, state)
                    self.assertEqual(ex.acts, ["move_to", "interact"])
                    self.assertTrue(world.slept)

    def test_far_sheep_dispatched_before_first_pick_and_rescanned_after_travel(self):
        flock = (76, 64, 0)
        floor = {(x, 63, z): "stone" for x in range(81) for z in range(-4, 5)}
        world = WoolWorld(blocks=floor, time_of_day=800,
                          entities=[sheep(eid, x) for eid, x in ((5, 74.5), (6, 76.5), (7, 77.5))])
        ex, state = world.session()
        memo_for(state).record_landmark("sheep_flock", flock)
        rules = RulePlanner(target_goal="sleep_in_bed", min_verified="live")
        skill = choose_bed_priority(rules, state, state.st, collect_food_first=False, first_iron=True).skill
        self.assertTrue(skill.args["for_wool"])
        drive(skill, ex, state)
        self.assertEqual(state.count("white_wool"), 3)
        here = (0.5, 64, 0.5)
        moves = [tuple(args["pos"]) for op, args in world.calls if op == "move_to"]
        self.assertGreaterEqual(len(moves), 3)
        for dest in moves:
            self.assertLessEqual(math.dist(here, dest), 28)
            here = dest
        arrival = next(i for i, (op, args) in enumerate(world.calls) if op == "move_to" and args["pos"][0] >= 64)
        self.assertTrue(any(op == "get_entities" and "sheep" in (args["types"] or ())
                            for op, args in world.calls[arrival + 1:]))


class FishingTests(unittest.TestCase):
    def test_safe_at_dusk_and_eight_hp_with_hostile_outside_six(self):
        # C-1561：白天只挡真危险（贴身敌怪、岩浆/火、浸没）；八点生命与十格敌情不再拦。
        world = CombatWorld()
        world.st.update(is_day=True, time_of_day=11900, health=8,
                        nearest_hostile={"name": "drowned", "dist": 10})
        _, state = world.session()
        self.assertTrue(fishing_stance_safe(state, state.st))
        self.assertTrue(fishing_stance_safe(state, {**state.st, "health": 7.9}))
        self.assertTrue(fishing_stance_safe(state, {**state.st, "nearest_hostile": {"dist": 5.9}}))
        self.assertFalse(fishing_stance_safe(state, {**state.st, "health": 5.9}))
        self.assertFalse(fishing_stance_safe(state, {**state.st, "nearest_hostile": {"dist": 2.0}}))
        self.assertFalse(fishing_stance_safe(state, {**state.st, "is_day": False}))

    def test_fishing_water_route_keeps_the_relaxed_dry_stance(self):
        bank, water = (17, 64, 0), (18, 64, 0)
        floor = {(x, 63, 0): "stone" for x in range(20)}
        world = OverworldTestWorld(blocks=floor | {water: "water"}, items={"water_bucket": 1})
        world.st.update(is_day=True, time_of_day=11900, health=8,
                        nearest_hostile={"name": "drowned", "dist": 7})
        ex, state = world.session()
        memo_for(state).record_landmark("river", bank)
        move = world.move_to

        def arrive(*args, **kwargs):
            receipt = move(*args, **kwargs)
            world.entities = [mob("cod", pos=(18.5, 64, 0.5), category="animal")]
            return receipt

        with patch.object(world, "move_to", side_effect=arrive):
            drive(CatchAquaticMob(target="fish", radius=20), ex, state)
        self.assertEqual(ex.acts, ["move_to", "interact"])
        self.assertEqual(state.count("cod_bucket"), 1)

    def test_only_at_least_y55_and_not_known_mine_water(self):
        world = CombatWorld()
        world.st.update(is_day=True, time_of_day=6000)
        _, state = world.session()
        memo = memo_for(state)
        memo.record_seen("water", "water", (4, 54, 0))
        memo.confirm_water_source((5, 56, 0), access="mine")
        self.assertFalse(fishing_water_anchor_seen(state, state.st, memo))
        memo.record_seen("water", "water", (6, 55, 0))
        self.assertTrue(fishing_water_anchor_seen(state, state.st, memo))
