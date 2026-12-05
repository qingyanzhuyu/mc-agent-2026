"""Buried structural fingerprints are clues, not a walkable destination."""
from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.goals import GOAL_MAP
from mcagent.loop.policy import RulePlanner
from mcagent.planner.objective import collect_objective_candidates
from mcagent.runtime import EnvBlocked
from mcagent.skills.buried_landmark import BuriedRouteBlocked, BuriedTravel
from mcagent.skills.landmark_nav import goto_known_landmark_or_biome
from mcagent.skills.mine_return import record_mine_trail
from mcagent.skills.observations import completed_advancements
from mcagent.skills.sightline import block_cell
from mcagent.skills.survey import DiscoverStructure
from mcagent.skills.t2_trials_oriented import UnlockTrialVault
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for


class TrialWorld(GridWorld):
    start = (-9.5, 70.0, 0.5)
    bulb = (14, 10, 0)
    vault = (15, 10, 1)
    advancement = "adventure/minecraft_trials_edition"

    def __init__(self, *, fluid=None, health=20, pick="iron_pickaxe"):
        blocks = {(x, y, z): "grass_block" if y == 69 else "stone"
                  for x in range(-10, 26) for z in range(-12, 13) for y in range(8, 70)}
        # Intact roof above a two-block-high room; there is no open shaft from above.
        self.room = {(x, y, z) for x in range(12, 17) for z in range(-2, 3) for y in (10, 11)}
        for cell in self.room:
            del blocks[cell]
        for x, y, z in self.room:
            blocks[(x, 9, z)] = blocks[(x, 12, z)] = "tuff_bricks"
        blocks[self.bulb] = "waxed_oxidized_copper_bulb"
        if fluid:
            # Span the full roof-bypass radius, including the western edge.
            for x in range(6, 23):
                for z in range(-8, 9):
                    blocks[x, 68, z] = fluid
        super().__init__(pos=self.start, blocks=blocks, items={pick: 1})
        self.st.update(dimension="overworld", health=health)
        self.pick = pick
        self.moves = []
        self.unlocked = False

    def inventory(self, timeout=10):
        return {**super().inventory(timeout), "held": {"name": self.pick}}

    def find_blocks(self, types=None, radius=16, limit=20, **kwargs):
        hits = []
        for cell in (self.bulb, self.vault, (13, 9, 0), (13, 12, 0)):
            name = self.blocks.get(cell)
            dist = math.dist(self.st["pos"], tuple(v + 0.5 for v in cell))
            if name in (types or ()) and dist <= radius:
                hits.append({"name": name, "pos": cell, "dist": dist})
        return {"blocks": hits[:limit]}

    def move_to(self, *args, pos=None, **kwargs):
        current, dest = block_cell(self.st["pos"]), block_cell(pos)
        x, y, z = dest
        support, cover = {"stone", "grass_block", "tuff_bricks"}, {None}
        if y == self.start[1]:
            support.update(("sand", "gravel", "oak_planks"))
            cover.add("short_grass")
        assert self.blocks.get((x, y - 1, z)) in support
        assert self.blocks.get(dest) in cover and not self.blocks.get((x, y + 1, z))
        if current[1] != dest[1]:
            assert abs(current[1] - dest[1]) == 1
            assert abs(current[0] - dest[0]) + abs(current[2] - dest[2]) == 1
        self.moves.append(dest)
        if dest in self.room:
            self.unlocked = True
        return super().move_to(*args, pos=pos, **kwargs)

    def interact(self, pos=None, entity_id=None, item=None, *, stop_on=None):
        assert block_cell(self.st["pos"]) in self.room
        assert block_cell(pos) == self.vault and item == "trial_key"
        self.items[item] -= 1
        return {"changed": True}

    def dig(self, pos, collect=True, *, stop_on=None, tool=None):  # C-1627 names the pick
        x, y, z = block_cell(self.st["pos"])
        tx, ty, tz = pos
        assert abs(tx - x) + abs(tz - z) == 1 and y - 1 <= ty <= y + 1
        assert self.blocks[tx, ty, tz] not in {"lava", "water", "waxed_oxidized_copper_bulb"}
        return super().dig(pos, collect=collect, stop_on=stop_on)

    def advancements(self, status="completed", include_recipes=False):
        return {"ready": True, "advancements": [
            {"id": "minecraft:" + self.advancement, "status": "completed"},
        ] if self.unlocked else []}


class BuriedStructureTests(unittest.TestCase):
    def session(self, world):
        ex, state = world.session()
        memo_for(state).record_landmark("trial_chambers", world.bulb, meta={"radar": True})
        return ex, state

    def test_unarmored_post_diamond_bot_enters_a_chamber_found_by_tuff(self):
        world = TrialWorld()
        world.blocks[world.bulb] = "chiseled_tuff_bricks"
        world.st.update(armor_points=0, food=20, time_of_day=5000)
        ex, state = world.session()
        memo_for(state).ingest_find_blocks(
            world.find_blocks(types=["chiseled_tuff_bricks"], radius=128),
            dimension="overworld",
        )
        goal = GOAL_MAP["minecraft_trials_edition"]
        combat = GOAL_MAP["who_needs_rockets"]
        completed = {"minecraft:story/mine_diamond", "minecraft:story/iron_tools"}
        menu, _ = collect_objective_candidates(state, ledger=(goal, combat), completed_advs=completed)
        self.assertEqual([candidate.goal_id for candidate in menu], [goal.id])

        planner = RulePlanner(target_goal=goal.id)
        planner.completed_advancements.update(completed)
        skill, reason = planner.expand_objective_skill(state)
        self.assertIsInstance(skill, DiscoverStructure, reason)
        drive(skill, ex, state, max_steps=400)
        self.assertIn(world.moves[-1], world.room)
        self.assertIn(world.advancement, completed_advancements(ex))

    def test_descends_into_room_and_reuses_persisted_entry_without_digging(self):
        world = TrialWorld()
        ex, state = self.session(world)
        skill = DiscoverStructure(structure="trial_chambers")
        drive(skill, ex, state, max_steps=400)

        entry, *stairs = world.moves
        self.assertEqual(entry[1], 70)
        self.assertLessEqual(math.hypot(entry[0] - world.bulb[0], entry[2] - world.bulb[2]), 8)
        self.assertEqual(stairs[-1][1], 10)
        self.assertIn(stairs[-1], world.room)
        self.assertIn(world.advancement, completed_advancements(ex))
        self.assertEqual(skill.verify_done(state), "")
        self.assertIn((13, 12, 0), world.blocks)  # no unverified drop through the roof center

        # A later trial skill starts at the surface without a pick or a session-local trail.
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "memo.json"
            memo_for(state).save_checkpoint(checkpoint)
            world.st["pos"] = list(world.start)
            world.items.clear()
            world.moves.clear()
            ex, state = world.session()
            self.assertTrue(memo_for(state).load_checkpoint(checkpoint))
            drive(goto_known_landmark_or_biome(ex, state, "trial_chambers"), ex, max_steps=120)
            self.assertEqual(world.moves, [entry, *stairs])
            self.assertTrue(ex.acts and all(action == "move_to" for action in ex.acts))

            # The vault is already in scan radius halfway down, but not walkable directly.
            world.blocks[world.vault] = "vault"
            world.items["trial_key"] = 1
            x, y, z = stairs[28]
            world.st["pos"] = [x + 0.5, y, z + 0.5]
            world.moves.clear()
            ex, state = world.session()
            self.assertTrue(memo_for(state).load_checkpoint(checkpoint))
            drive(UnlockTrialVault(radius=48, clear_wave=False), ex, state, max_steps=120)
            self.assertEqual(world.moves, stairs[29:])
            self.assertEqual(state.count("trial_key"), 0)

            world.blocks[stairs[0]] = "water"
            world.st["pos"] = list(world.start)
            world.moves.clear()
            ex, state = world.session()
            self.assertTrue(memo_for(state).load_checkpoint(checkpoint))
            with self.assertRaises(EnvBlocked):
                drive(goto_known_landmark_or_biome(ex, state, "trial_chambers"), ex)
            self.assertEqual(world.moves, [entry])

    def test_surface_approach_skips_ground_unsuitable_for_excavation(self):
        world = TrialWorld()
        world.blocks.update({
            (14, 69, 0): "sand", (13, 69, 0): "gravel",
            (14, 69, -1): "oak_planks", (14, 69, 1): "stone",
        })
        ex, state = self.session(world)

        drive(DiscoverStructure(structure="trial_chambers"), ex, state, max_steps=400)

        self.assertEqual(world.moves[0], (14, 70, 1))
        self.assertIn(world.moves[-1], world.room)
        self.assertIn(world.advancement, completed_advancements(ex))

    def test_rechecks_and_switches_to_a_dry_covered_neighbor_on_arrival(self):
        world = TrialWorld()
        # The covered stance leads to an existing first step; no cut through the cover is needed.
        del world.blocks[(15, 69, -1)]
        ex, state = self.session(world)
        move = world.move_to

        def change_entry(*args, **kwargs):
            result = move(*args, **kwargs)
            if len(world.moves) == 1:
                world.blocks[(14, 71, 0)] = "stone"
                world.blocks[(13, 69, 0)] = "water"
                world.blocks[(14, 70, -1)] = "short_grass"
            return result

        with patch.object(world, "move_to", side_effect=change_entry):
            drive(DiscoverStructure(structure="trial_chambers"), ex, state, max_steps=400)

        self.assertEqual(world.moves[:3], [(14, 70, 0), (14, 70, -1), (15, 69, -1)])
        self.assertIn(world.moves[-1], world.room)
        self.assertIn(world.advancement, completed_advancements(ex))

    def test_does_not_walk_past_local_search_radius_when_entry_becomes_unsafe(self):
        world = TrialWorld()
        ex, state = self.session(world)
        move = world.move_to

        def change_entry(*args, **kwargs):
            result = move(*args, **kwargs)
            if len(world.moves) == 1:
                for dx in range(-3, 4):
                    for dz in range(-3, 4):
                        if dx * dx + dz * dz <= 9:
                            world.blocks[(14 + dx, 69, dz)] = "oak_planks"
            return result

        with patch.object(world, "move_to", side_effect=change_entry):
            with self.assertRaisesRegex(BuriedRouteBlocked, "结构入口净空或承重不安全"):
                drive(DiscoverStructure(structure="trial_chambers"), ex, state)

        self.assertEqual(world.moves, [(14, 70, 0)])
        self.assertEqual(ex.acts, ["move_to"])

    def test_enters_horizontally_from_connected_main_mine(self):
        world = TrialWorld()
        ex, state = self.session(world)
        entry, low = (8, 70, 0), (8, 10, 0)
        spiral = ((8, 0), (9, 0), (9, 1), (8, 1))
        shaft = [entry]
        for depth in range(1, 61):
            x, z = spiral[depth % len(spiral)]
            y = entry[1] - depth
            for dy in range(3):
                world.blocks.pop((x, y + dy, z), None)
            shaft.append((x, y, z))
        memo_for(state).set_mine_shaft(entry, lowest_pos=low, lowest_y=low[1])
        record_mine_trail(state, shaft, scope=state.world_scope(), surface_entry=True, dry_descent=True)

        drive(DiscoverStructure(structure="trial_chambers"), ex, state, max_steps=120)
        self.assertEqual(world.moves[:len(shaft)], shaft)
        cuts = [args["pos"] for name, args in world.calls if name == "dig"]
        self.assertTrue(cuts)
        self.assertTrue(all(y in (10, 11) for _, y, _ in cuts))
        self.assertIn(world.advancement, completed_advancements(ex))

    def test_descends_around_water_or_missing_support_in_preferred_column(self):
        support = (9, 68, 0)
        for obstacle in ("water", "air"):
            with self.subTest(obstacle=obstacle):
                world = TrialWorld()
                world.st["pos"] = [8.5, 70.0, 0.5]
                if obstacle == "air":
                    del world.blocks[support]
                else:
                    world.blocks[support] = obstacle
                ex, state = self.session(world)
                travel = BuriedTravel(ex, state, "trial_chambers", state.st)

                drive(travel.excavate([(8, 70, 0)], world.bulb), ex, max_steps=400)

                self.assertEqual(world.moves[0], (8, 69, 1))
                self.assertEqual(world.blocks[(9, 69, 0)], "grass_block")
                self.assertIn(world.advancement, completed_advancements(ex))

    def test_turns_after_a_rejected_cut_from_the_original_footing(self):
        world = TrialWorld()
        world.st["pos"] = [8.5, 70.0, 0.5]
        ex, state = self.session(world)
        travel = BuriedTravel(ex, state, "trial_chambers", state.st)
        dig = world.dig

        def reject_preferred_cut(pos, **kwargs):
            if tuple(pos) == (9, 69, 0):
                raise ApiError("protected_region", "server restored the block")
            return dig(pos, **kwargs)

        with patch.object(world, "dig", side_effect=reject_preferred_cut):
            drive(travel.excavate([(8, 70, 0)], world.bulb), ex, max_steps=400)

        self.assertEqual(world.moves[0], (8, 69, 1))
        self.assertEqual(world.blocks[(9, 69, 0)], "grass_block")
        self.assertIn(world.advancement, completed_advancements(ex))

    def test_bypasses_a_roof_when_all_four_direct_drops_lack_support(self):
        world = TrialWorld()
        world.st["pos"] = [8.5, 70.0, 0.5]
        for x, z in ((9, 0), (8, 1), (7, 0), (8, -1)):
            del world.blocks[x, 68, z]
        ex, state = self.session(world)
        travel = BuriedTravel(ex, state, "trial_chambers", state.st)

        drive(travel.excavate([(8, 70, 0)], world.bulb), ex, max_steps=400)

        self.assertEqual(world.moves[:2], [(9, 70, 0), (10, 69, 0)])
        self.assertIn(world.advancement, completed_advancements(ex))

    def test_water_or_lava_stops_before_opening_the_column(self):
        for fluid in ("water", "lava"):
            with self.subTest(fluid=fluid):
                world = TrialWorld(fluid=fluid)
                ex, state = self.session(world)
                with self.assertRaises(EnvBlocked):
                    drive(DiscoverStructure(structure="trial_chambers"), ex, state)
                self.assertEqual(ex.acts, ["move_to"])
                self.assertEqual(state.pos[1], 70)
                self.assertNotIn(world.advancement, completed_advancements(ex))

    def test_unconfirmed_cut_does_not_retry_after_damage(self):
        world = TrialWorld()
        ex, state = self.session(world)

        def unconfirmed(*args, **kwargs):
            world.st["health"] = 19
            raise ApiError("dig_unconfirmed", "target remained")

        with patch.object(world, "dig", side_effect=unconfirmed) as dig:
            with self.assertRaises(EnvBlocked) as caught:
                drive(DiscoverStructure(structure="trial_chambers"), ex, state)
        self.assertEqual(caught.exception.missing_predicate, "buried_access:trial_chambers")
        dig.assert_called_once()
        self.assertEqual(state.pos[1], 70)

    def test_does_not_send_a_deep_move_without_health_or_pick(self):
        for kwargs in ({"health": 8}, {"pick": "wooden_pickaxe"}):
            with self.subTest(**kwargs):
                world = TrialWorld(**kwargs)
                ex, state = self.session(world)
                with self.assertRaises(EnvBlocked):
                    drive(DiscoverStructure(structure="trial_chambers"), ex, state)
                self.assertEqual(ex.acts, [])
