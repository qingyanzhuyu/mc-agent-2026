import unittest
from unittest.mock import patch

from mcagent.loop.goals import GOAL_MAP
from mcagent.loop.policy import RulePlanner
from mcagent.planner.objective import collect_objective_candidates
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.mine_shaft import cool_shaft_entry
from mcagent.skills.night_mine_entry import NightMineEntry, pending_night_diamond
from mcagent.skills.sightline import block_cell
from mcagent.skills.spawn_shelter import EnterSpawnShelter, shelter_blueprint
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from tests.test_diamond_push import IRON_TOOLS, SMELTED, see_lava, state_with
from tests.test_night_mine_entry import _SurfaceWorld


class FirstDiamondTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(_COOLDOWN, clear=True))

    def _rank(self, state, *goals, completed=()):
        ledger = tuple(GOAL_MAP[gid] for gid in ("smelt_iron", "iron_tools", "mine_diamond", *goals))
        rules = RulePlanner(ledger=ledger)
        rules.completed_advancements.update({SMELTED, IRON_TOOLS, *completed})
        ranked = [step.step_goal.id for step in rules._rank(state)]
        candidates, _ = collect_objective_candidates(state, ledger=ledger, completed_advs=rules.completed_advancements)
        return ranked, [c.goal_id for c in candidates]

    def test_first_diamond_before_empty_bucket_portal(self):
        for lava_lead in (False, True):
            with self.subTest(lava_lead=lava_lead):
                state = state_with(("iron_pickaxe", 230), bucket=1, flint_and_steel=1,
                                   cobblestone=48, shield=1, iron_helmet=1)
                if lava_lead:
                    see_lava(state)  # Exercise the C-908 shortcut with no water bucket.
                tactical, strategic = self._rank(state, "form_obsidian", "enter_the_nether")
                self.assertEqual(tactical[0], "mine_diamond")
                self.assertEqual(strategic[0], "mine_diamond")

    def test_first_diamond_before_ready_lava_scoring(self):
        for goal, items in (
            ("lava_bucket", {"bucket": 1}),
            ("form_obsidian", {"diamond_pickaxe": 1, "water_bucket": 1, "lava_bucket": 1}),
            ("enter_the_nether", {"water_bucket": 1, "lava_bucket": 1, "flint_and_steel": 1}),
        ):
            with self.subTest(goal=goal):
                state = state_with(("iron_pickaxe", 230), cobblestone=48, shield=1, iron_helmet=1, **items)
                see_lava(state)
                goals = ("form_obsidian", goal) if goal == "enter_the_nether" else (goal,)
                tactical, strategic = self._rank(state, *goals)
                self.assertEqual(tactical[0], "mine_diamond")
                self.assertEqual(strategic[0], "mine_diamond")

    def test_lava_shortcut_still_applies_with_diamond_gear_or_ready_frame(self):
        for pick, obsidian, portal, completed in (
            ("iron_pickaxe", 10, False, ()), ("iron_pickaxe", 0, True, ()),
            ("diamond_pickaxe", 0, False, (
                "minecraft:story/mine_diamond", "minecraft:story/shiny_gear", "minecraft:story/form_obsidian",
            )),
        ):
            with self.subTest(pick=pick, obsidian=obsidian, portal=portal):
                state = state_with((pick, 230), obsidian=obsidian,
                                   water_bucket=1, lava_bucket=1, flint_and_steel=1,
                                   cobblestone=48, shield=1, iron_helmet=1)
                if portal:
                    memo_for(state).record_active_portal((4, 64, 1), dimension="overworld")
                tactical, strategic = self._rank(state, "form_obsidian", "enter_the_nether", completed=completed)
                self.assertEqual(tactical[0], "enter_the_nether")
                self.assertEqual(strategic[0], "enter_the_nether")

    def _shelter(self, kind, *, remembered=True):
        class ShelterWorld(_SurfaceWorld):
            def get_block(self, pos, *, use_cache=True):
                return super().get_block(pos)

        world = ShelterWorld(tick=18000)
        world.items.update(iron_pickaxe=1, cobblestone=32, dirt=2)
        world.pick_uses["iron_pickaxe"] = 230
        route = world.staircase(4)
        if kind == "spawn_shelter":
            center = (0, 64, 0)
            plan = shelter_blueprint(*center, direction=(0, 1))
            world.blocks.update(dict.fromkeys((*plan["wall_cells"], *plan["roof_cells"]), "cobblestone"))
            world.st["pos"] = [0.5, 64, 3.5]
            ex, state = world.session()
            memo_for(state).set_camp(center, shelter_tier=1)
            drive(EnterSpawnShelter(), ex, state)
        else:
            walls = {(dx, 64 + dy, dz): "dirt" for dx, dz in ((0, 1), (1, 0), (0, -1), (-1, 0))
                     for dy in (0, 1)}
            world.blocks.update(walls | {(0, 66, 0): "dirt"})
            ex, state = world.session()
            state.set_sealed_shelter({
                "kind": kind, "dim": "overworld", "pos": [0.5, 64, 0.5], "cap": (0, 66, 0),
                "entrance": (0, 64, 0), "exit_cells": ((1, 64, 0),),
                "exit_plan": {"mode": kind, "placed": walls},
            })
        if remembered:
            memo_for(state).set_mine_shaft(route[0], lowest_pos=route[-1], route=route)
        return world, ex, state, route

    def test_safe_shelter_dispatch_exits_and_seals_remembered_shaft(self):
        for kind in ("spawn_shelter", "surface_box"):
            with self.subTest(kind=kind):
                _, ex, state, route = self._shelter(kind)
                rules = RulePlanner()
                choice = rules._choose_shelter_work(state, state.st, state.get_sealed_shelter())
                self.assertIsInstance(choice.skill, NightMineEntry, choice.reason)
                self.assertIsNone(pending_night_diamond(state))
                drive(choice.skill, ex, state)
                self.assertEqual(state.get_sealed_shelter()["kind"], "mine")
                self.assertIn(block_cell(state.pos), route[1:])
                self.assertEqual(pending_night_diamond(state), 4)

    def test_dispatch_rechecks_enemy_and_shaft_before_unsealing(self):
        for blocker, error in (("hostile", Replan), ("flooded_shaft", EnvBlocked)):
            with self.subTest(blocker=blocker):
                world, ex, state, route = self._shelter("spawn_shelter")
                info = state.get_sealed_shelter()
                entry = RulePlanner()._choose_shelter_work(state, state.st, info).skill
                self.assertIsInstance(entry, NightMineEntry)
                if blocker == "hostile":
                    world.st["nearest_hostile"] = {"name": "zombie", "dist": 11.5}
                else:
                    x, y, z = route[-1]
                    world.blocks[(x, y, z + 1)] = "water"
                before = len(ex.acts)
                with self.assertRaises(error):
                    drive(entry, ex, state)
                self.assertEqual(len(ex.acts), before)
                self.assertTrue(state.is_in_sealed_shelter())
                self.assertIsNone(pending_night_diamond(state))

    def test_shelter_keeps_cover_when_first_diamond_entry_is_not_safe_or_available(self):
        for blocker in ("hostile", "hurt", "diamond", "cooldown", "no_route"):
            with self.subTest(blocker=blocker):
                world, _, state, route = self._shelter("spawn_shelter", remembered=blocker != "no_route")
                rules = RulePlanner()
                if blocker == "hostile":
                    state.set_status({**state.st, "nearest_hostile": {"name": "zombie", "dist": 11.5}})
                elif blocker == "hurt":
                    state.set_status({**state.st, "health": 8})
                elif blocker == "diamond":
                    world.items["diamond"] = 1
                    state.set_inventory(world.inventory())
                elif blocker == "cooldown":
                    cool_shaft_entry(state, route[0], dimension="overworld")
                choice = rules._choose_shelter_work(state, state.st, state.get_sealed_shelter())
                self.assertNotIsInstance(choice.skill, NightMineEntry)
