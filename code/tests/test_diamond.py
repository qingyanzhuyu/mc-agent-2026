import unittest
from contextlib import closing
from copy import deepcopy
from math import dist, floor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch

from mcagent.client import ApiError, Client, Config
from mcagent.loop.goals import GOAL_MAP, check_item_expr
from mcagent.loop.policy import RulePlanner
from mcagent.planner.skill_choice import validate_choice
from mcagent.runtime import EnvBlocked, Replan, State
from mcagent.skills import diamond, make
from mcagent.skills.base import rec
from mcagent.skills.canopy_escape import CanopyRouteUnavailable, DescendCanopy
from mcagent.skills.diamond import (
    CraftDiamondGear, MineDiamond, collect_bonus_ores, diamond_armor_equipped, diamond_night_site, _ensure_ore_space,
)
from mcagent.skills.diamond_camp import (
    camp_kit_missing, camp_pick_repair_ready, camp_tunnel_round, ensure_diamond_camp, night_work_ready,
    only_stone_picks, restore_camp_shaft, rock_column_ok, route_ready, tunnel_heading,
)
from mcagent.skills.diamond_site import DIAMOND_ORES, DiamondStanceBlocked, _approach, _safe_status, _standing
from mcagent.skills.field import DropNotCollected, SOLID_SURFACE_STANCE
from mcagent.skills.mine_return import record_mine_trail, recorded_mine_waypoints, return_to_surface_from_mine
from mcagent.skills.mine_shaft import (
    cool_shaft_entry, saved_shaft_route, shaft_entry_cooling, shaft_entry_recently_blocked,
    sweep_descent_side_ores,
)
from mcagent.skills.mining import MiningToolUnavailable, select_conservation_pick, try_craft_spare_stone_pick
from mcagent.skills.nav import NavRouteBlocked
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.shelter_work import shelter_mining_safety_pause
from mcagent.skills.testing import CountingExecutor, drive
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.workstations import TempStationUnavailable
from mcagent.skills.world_memo import memo_for
from test_declutter import BagWorld
from test_terrain_view import _Clock
from test_terrain_view_area2 import _MiningGateway
from tests.test_client_get_section import bind_sections


START = (0.5, -53.0, 0.5)
ORE = (-2, -52, 0)
STAIR = (1, -54, 0)
CUTS = ((1, -52, 0), (1, -53, 0), STAIR)
TABLE = (1, -53, 0)
CHEST = (0, -53, -1)
IRON = "iron_pickaxe"
STONE = "stone_pickaxe"
LAPIS = (0, -52, 2)
REDSTONE = (2, -52, 0)


class DiamondWorld(ScriptedWorld):
    """Actions affecting inventories are explicitly scripted per case."""

    def __init__(self, *, items=None, blocks=None, exposed=(), picks=None, held=None, armor=None):
        super().__init__(pos=START, items=items, blocks={(0, -54, 0): "stone", **(blocks or {})})
        self.st["dimension"] = "overworld"
        self.exposed = list(exposed)
        self.picks = dict(picks or {})
        self.held = held
        self.armor = armor or {}

    def inventory(self, timeout=10):
        result = super().inventory(timeout)
        for entry in result["items"]:
            if (durability := self.picks.get(entry["name"])) is not None:
                entry["durability"] = [durability, 250]
        result["held"] = next((deepcopy(entry) for entry in result["items"] if entry["name"] == self.held), None)
        result["armor"] = deepcopy(self.armor)
        return result

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        if tool is not None:
            self._need(tool)
        result = super().dig(pos, collect, stop_on=stop_on)
        return result if tool is None or "tool" in result else {**result, "tool": tool}

    def equip(self, item, slot="hand", *, stop_on=None):
        result = super().equip(item, slot, stop_on=stop_on)
        if slot in ("head", "torso", "legs", "feet"):
            slot = "chest" if slot == "torso" else slot
            previous = self.armor.get(slot)
            if previous:
                name = previous["name"]
                self.items[name] = self.items.get(name, 0) + 1
            self.items[item] -= 1
            self.armor[slot] = {"name": item, "count": 1}
        return result

    def find_blocks(self, types=None, radius=16, limit=20, properties=None, mature=None):
        self.calls.append(("find_blocks", {"types": types, "radius": radius, "y": floor(self.st["pos"][1])}))
        known = ({"name": self.blocks[pos], "pos": list(pos)} for pos in self.exposed if pos in self.blocks)
        return {"blocks": [block for block in known if block["name"] in types][:limit]}


class PackedDiamondWorld(DiamondWorld):
    def __init__(self, *, free_slots, items, **kwargs):
        filler = {f"kept_stack_{i}": 64 for i in range(36 - free_slots - len(items))}
        super().__init__(items={**items, **filler}, **kwargs)

    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        return {**inv, "empty_slots": 36 - len(inv["items"])}

    def drop(self, item, count=1, *, stop_on=None):
        self.calls.append(("drop", {"item": item, "count": count}))
        self.items[item] -= count
        return {"inventory": self.inventory()}


class ProspectWorld(DiamondWorld):
    """Reveal exposed targets at their access stances and spend real tool durability."""

    def __init__(self, *, start, blocks, exposures, openings=None, side_drops=None):
        super().__init__(items={IRON: 1}, blocks=blocks, picks={IRON: 250}, held=IRON)
        self.spare_iron = []
        self.st["pos"] = list(start)
        self.exposures = dict(exposures)
        self.openings = dict(openings or {})
        self.side_drops = dict(side_drops or {})
        self.pending_drops = {}

    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        if self.spare_iron:
            next(entry for entry in inv["items"] if entry["name"] == IRON)["count"] = 1
            inv["items"].extend({"name": IRON, "count": 1, "slot": 20 + i, "durability": [left, 250]}
                                for i, left in enumerate(self.spare_iron))
        return inv

    def get_block(self, pos, *, use_cache=True):
        block = super().get_block(pos)
        if block["name"] == "lava":
            block["properties"] = {"level": 0 if pos[2] > 0 else 1}
        return block

    def equip(self, item, slot="hand", *, stop_on=None):
        result = super().equip(item, slot, stop_on=stop_on)
        if slot == "hand":
            self.held = item
        return result

    def move_to(self, *args, **kwargs):
        result = super().move_to(*args, **kwargs)
        cell = tuple(map(floor, self.st["pos"]))
        for opening in self.openings.pop(cell, ()):
            self.blocks.pop(opening)
            self.invalidate_block_cache(opening)
        self.exposed.extend(self.exposures.pop(cell, ()))
        if drop := self.pending_drops.pop(cell, None):
            self.items[drop] = self.items.get(drop, 0) + 1
        return result

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        cell = tuple(pos)
        name = self.blocks[cell]
        if name == "crafting_table":
            return super().dig(pos, collect, stop_on=stop_on)
        used = tool or IRON
        assert self.picks[used] > 0
        self.picks[used] -= 1
        self.held = used
        if used == IRON and self.picks[IRON] == 0 and self.spare_iron:
            self.items[IRON] -= 1
            self.picks[IRON] = self.spare_iron.pop(0)
        self.invalidate_block_cache(cell)
        stance = tuple(map(floor, self.st["pos"]))
        self.calls.append(("dig", dict(pos=list(pos), collect=collect, tool=tool, stance=stance)))
        drop = "diamond" if name == "deepslate_diamond_ore" else self.side_drops.get(cell)
        if not collect and cell in self.side_drops:
            # These fixtures put the drop on the same-level tread below its ore.
            self.pending_drops[cell[0], stance[1], cell[2]] = drop
        elif not collect and drop == "diamond":
            # C-1619: the descent sweep may cut a diamond with collect=False and then pick the drop up on foot
            # from observed item entities. This world does not model item entities, so credit the diamond as
            # picked up; the on-foot pickup itself is covered by test_c1619_diamond_vein_pickup (OreWorld).
            collect = True
        return {**_dig(drop if collect else None)(self, pos=pos), "tool": used}


def _equip(world, *, item, **kwargs):
    world.held = item
    return {"equipped": item}


def _dig(drop=None, *, break_pick=False, expose=None, irrigate=None):
    def action(world, *, pos, **kwargs):
        name = world.blocks.pop(tuple(pos))
        if drop:
            world.items[drop] = world.items.get(drop, 0) + 1
        if break_pick:
            del world.items[world.held]
            world.held = None
        if expose:
            world.exposed.append(expose)
        if irrigate:
            world.blocks[irrigate] = "water"
        return {"dug": name, "gained": {drop: 1} if drop else {}}
    return action


_DIAMOND_COST = {
    "diamond_pickaxe": 3, "diamond_boots": 4, "diamond_chestplate": 8,
    "diamond_leggings": 7, "diamond_helmet": 5,
}


def _craft(world, *, item, count, **kwargs):
    assert count == 1
    assert world.items["diamond"] >= _DIAMOND_COST[item]
    world.items["diamond"] -= _DIAMOND_COST[item]
    if item == "diamond_pickaxe":
        world.items["stick"] -= 2
        world.picks[item] = 250
    world.items[item] = world.items.get(item, 0) + 1
    return {"crafted": item, "gained": 1}


def _container(name, count):
    return {"window": "chest", "sections": {"container": [{"name": name, "count": count}]}}


def _take(world, *, target, ops, **kwargs):
    assert target == {"pos": list(CHEST)}
    assert len(ops) == 1
    op = ops[0]
    assert op["op"] == "take" and op["from"] == "container"
    world.items[op["item"]] = world.items.get(op["item"], 0) + op["count"]
    return _container(op["item"], 0)


def _place_table(world, *, item, pos, **kwargs):
    world.blocks[tuple(pos)] = item
    world.items[item] -= 1
    world.exposed.append(tuple(pos))
    return {"placed": item, "pos": pos}


class DiamondApproachTests(unittest.TestCase):
    def _approach_result(self, world, ore):
        ex, state = world.session()
        origin = tuple(map(floor, state.pos))
        result = None

        def approach():
            nonlocal result
            result = yield from _approach(ex, state, ore, state.st, dimension="overworld", protected=[origin])

        drive(approach(), ex, state)
        return result

    def test_adjacent_center_within_old_radius_requires_exact_cell_move(self):
        ore = (5070, -58, -25548)
        stand = (5070, -58, -25550)
        world = ScriptedWorld(pos=(5070.5, -58, -25548.6), blocks={
            (5070, -59, -25549): "deepslate", (5070, -59, -25550): "deepslate",
            ore: "deepslate_diamond_ore", (5070, -57, -25548): "deepslate",
        })
        world.st["dimension"] = "overworld"

        def move(world, *, pos, rng, **kwargs):
            # Model the server's radius shortcut: successful receipt, but no movement.
            if dist(world.st["pos"], pos) > rng:
                world.st["pos"] = list(pos)
            return {"pos": list(world.st["pos"])}

        world.queue("move_to", move)
        landed = self._approach_result(world, ore)

        self.assertEqual(tuple(map(floor, landed["pos"])), stand)
        self.assertEqual(tuple(map(floor, world.st["pos"])), stand)
        self.assertEqual([args["rng"] for op, args in world.calls if op == "move_to"], [0])

    def test_uses_current_stance_at_normal_dig_reach(self):
        ore = (4, -58, 0)
        world = ScriptedWorld(pos=(0.5, -58, 0.5), blocks={
            (0, -59, 0): "deepslate", (1, -59, 0): "deepslate", ore: "deepslate_diamond_ore",
        })
        world.st["dimension"] = "overworld"

        self.assertEqual(self._approach_result(world, ore)["pos"], [0.5, -58, 0.5])
        self.assertFalse(any(op == "move_to" for op, _ in world.calls))

    def _two_stances(self, *moves):
        ore = (0, -58, 4)
        world = ScriptedWorld(pos=(0.5, -58, 0.5), blocks={
            (x, -59, 0): "deepslate" for x in (-1, 0, 1)
        })
        world.blocks.update({ore: "deepslate_diamond_ore", (0, -57, 1): "deepslate"})
        world.st["dimension"] = "overworld"
        world.queue("move_to", *moves)
        return world, ore

    @staticmethod
    def _stop_in_wrong_cell(world, **kwargs):
        # Inside move_local's rounding tolerance, but not in the requested east cell.
        world.st["pos"] = [0.9, -58, 0.5]
        return {"pos": list(world.st["pos"])}

    @staticmethod
    def _land(world, *, pos, **kwargs):
        world.st["pos"] = list(pos)
        return {"pos": list(pos)}

    def test_uses_fresh_status_when_first_landing_observation_missed_cell(self):
        def move(world, *, pos, **kwargs):
            receipt = self._stop_in_wrong_cell(world)

            def observe_arrival(world, **kwargs):
                self._land(world, pos=pos)
                return world.st

            world.queue("status", world.st.copy(), observe_arrival)
            return receipt

        world, ore = self._two_stances(move)
        self.assertEqual(self._approach_result(world, ore)["pos"], [1.5, -58, 0.5])
        world.assert_exhausted()

    def test_uses_off_target_landing_only_if_safe_to_excavate(self):
        landed = [1.5, -58, 1.05]
        for flooded in (False, True):
            with self.subTest(flooded=flooded):
                def move(world, **kwargs):
                    if flooded:
                        beside_ore = (-1, -58, 4)
                        world.blocks[beside_ore] = "water"
                        world.invalidate_block_cache(beside_ore)
                    return self._land(world, pos=landed)

                world, ore = self._two_stances(move)
                world.blocks[(1, -59, 1)] = "deepslate"
                result = self._approach_result(world, ore)
                if flooded:
                    self.assertIsNone(result)
                else:
                    self.assertEqual(result["pos"], landed)
                world.assert_exhausted()

    def test_switches_stance_after_wrong_cell_or_local_path_failure(self):
        for miss in (self._stop_in_wrong_cell, ApiError("stalled", "stalled_early")):
            with self.subTest(miss=miss):
                world, ore = self._two_stances(miss, self._land)

                self.assertEqual(self._approach_result(world, ore)["pos"], [-0.5, -58, 0.5])
                self.assertEqual([args["pos"] for op, args in world.calls if op == "move_to"],
                                 [[1.5, -58, 0.5], [-0.5, -58, 0.5]])

    def test_returns_none_after_both_observed_stances_fail(self):
        world, ore = self._two_stances(ApiError("stalled", "stalled_early"), {"pos": [0.1, -58, 0.5]})
        world.st["pos"][0] = 0.1  # Within 0.65 of the west center, still in the origin cell.

        self.assertIsNone(self._approach_result(world, ore))

        world.assert_exhausted()

    def test_does_not_switch_stance_after_interruption(self):
        world, ore = self._two_stances(ApiError("interrupted", extra={"cause": "stop"}))

        with self.assertRaisesRegex(Replan, "interrupted"):
            self._approach_result(world, ore)


class MemoDescentBearingTests(unittest.TestCase):
    def setUp(self):
        self.memo = memo_for(DiamondWorld(items={}).session()[1])

    def test_nearest_remembered_ore_column_sets_the_axis_of_a_fresh_shaft(self):
        for ore, heading in (((0, -40, -12), (0, -1)), ((0, -40, 12), (0, 1)),
                             ((12, -40, 3), (1, 0)), ((-12, -40, 3), (-1, 0))):
            with self.subTest(ore=ore):
                self.memo = memo_for(DiamondWorld(items={}).session()[1])
                self.memo.record_seen("diamond_ore", "deepslate_diamond_ore", ore)
                found, remembered = diamond._memo_descent_heading(self.memo, (0, 64, 0))
                self.assertEqual(found, heading)
                self.assertEqual(remembered[1], ore)
                self.assertAlmostEqual(remembered[0], dist((0, 0), (ore[0], ore[2])))

    def test_closer_lateral_column_wins_over_a_far_deep_ore(self):
        self.memo.record_seen("diamond_ore", "deepslate_diamond_ore", (20, -58, 0))
        self.memo.record_seen("diamond_ore", "diamond_ore", (0, -20, 4))
        found, remembered = diamond._memo_descent_heading(self.memo, (0, 64, 0))
        self.assertEqual((found, remembered[1], remembered[0]), ((0, 1), (0, -20, 4), 4.0))

    def test_ignores_ores_that_cannot_be_a_descent_target(self):
        cases = {
            "too_high": (0, 54, -6),          # Only 10 格 below the stance: not a descent target.
            "above": (0, 70, -6),
            "too_far": (0, -58, -120),
            "blocked": (0, -58, -6),
        }
        for name, ore in cases.items():
            with self.subTest(case=name):
                self.memo = memo_for(DiamondWorld(items={}).session()[1])
                self.memo.record_seen("diamond_ore", "deepslate_diamond_ore", ore)
                if name == "blocked":
                    self.memo.mark_unreachable(ore, category="diamond_ore", reason="test")
                self.assertEqual(diamond._memo_descent_heading(self.memo, (0, 64, 0)), (None, None))

    def test_only_aims_a_fresh_shaft_from_above_the_diamond_band(self):
        self.memo.record_seen("diamond_ore", "deepslate_diamond_ore", (0, -58, -6))
        self.assertEqual(diamond._memo_descent_heading(self.memo, (0, 16, 0)), (None, None))
        found, remembered = diamond._memo_descent_heading(self.memo, (0, 17, 0))
        self.assertEqual((found, remembered[1], remembered[0]), ((0, -1), (0, -58, -6), 6.0))


class DiamondTests(unittest.TestCase):
    def test_registered_compatible_arguments_and_offline(self):
        self.assertEqual(make("mine_diamond", {"count": 4}).args["count"], 4)
        self.assertEqual(make("craft_diamond_gear", {"item": "diamond_pickaxe"}).verified, "live")

    def test_missing_world_context_hides_loot_and_workstation_choices(self):
        world = DiamondWorld()
        world.st.pop("dimension")
        ex, state = world.session()
        for skill in (MineDiamond(count=1), CraftDiamondGear(item="diamond_boots")):
            self.assertIn("维度", skill.blocked(state))
            with self.assertRaisesRegex(Replan, "维度"):
                drive(skill, ex, state)
        self.assertEqual(ex.acts, [])

    def test_mine_gate_accepts_iron_or_better_with_durability(self):
        for pick in (IRON, "diamond_pickaxe", "netherite_pickaxe"):
            with self.subTest(pick=pick):
                _, state = DiamondWorld(items={pick: 1}, picks={pick: 16}).session()
                self.assertEqual(MineDiamond.blocked(state), "")
                _, state = DiamondWorld(items={pick: 1}, picks={pick: 0}).session()
                self.assertIn("铁镐", MineDiamond.blocked(state))

    def test_mine_gate_totals_pick_wear_without_counting_held_twice(self):
        world = DiamondWorld(items={IRON: 1, "diamond_pickaxe": 1}, held=IRON,
                             picks={IRON: 8, "diamond_pickaxe": 7})
        world.st["pos"] = [0.5, 64.0, 0.5]
        _, state = world.session()
        self.assertFalse(MineDiamond().can_start(state))
        world.picks["diamond_pickaxe"] = 8
        state.set_inventory(world.inventory())
        self.assertTrue(MineDiamond().can_start(state))

        del world.picks["diamond_pickaxe"]  # Legacy inventory fixture without wear metadata.
        state.set_inventory(world.inventory())
        self.assertTrue(MineDiamond().can_start(state))

    def test_worn_pick_allows_direct_deep_ore_but_not_blind_prospecting(self):
        start = (0.5, -55.0, 0.5)
        ore = (-2, -54, 0)
        for wear in (1, 5):
            with self.subTest(wear=wear):
                world = ProspectWorld(start=start, blocks={
                    (0, -56, 0): "deepslate", (0, -54, 0): "air", ore: "deepslate_diamond_ore",
                }, exposures={})
                world.picks[IRON] = wear
                world.items["diamond"] = 3
                world.exposed.append(ore)
                ex, state = world.session()
                skill = MineDiamond(count=4)
                memo = memo_for(state)
                memo.record_seen("diamond_ore", "deepslate_diamond_ore", ore, dimension="the_nether")
                memo.record_seen("diamond_ore", "deepslate_diamond_ore", (20, -54, 0))
                self.assertFalse(skill.can_start(state))
                memo.record_seen("diamond_ore", "deepslate_diamond_ore", ore)
                self.assertTrue(skill.can_start(state))
                self.assertTrue(check_item_expr(state, "@diamond_pick_ready:4>=1"))
                self.assertEqual(skill.material_plan(skill.args, state), ((IRON, 1, "borrow"),))
                self.assertEqual([row["op"] for row in drive(skill, ex, state)], ["dig"])
                self.assertEqual(state.count("diamond"), 4)
                self.assertFalse(MineDiamond(count=5).can_start(state))

    def test_worn_pick_stops_after_local_ore_without_starting_a_cut(self):
        ore = (-2, -54, 0)
        world = ProspectWorld(start=(0.5, -55.0, 0.5), blocks={
            (0, -56, 0): "deepslate", (0, -54, 0): "air", ore: "deepslate_diamond_ore",
        }, exposures={})
        world.picks[IRON] = 5
        world.exposed.append(ore)
        ex, state = world.session()
        memo_for(state).record_seen("diamond_ore", "deepslate_diamond_ore", ore)

        with self.assertRaises(MiningToolUnavailable):
            drive(MineDiamond(count=4), ex, state)

        self.assertEqual(state.count("diamond"), 1)
        self.assertEqual(ex.acts, ["dig"])

    def test_mine_gate_requires_landed_dry_status_even_with_partial_stock(self):
        for status in (
            {"on_ground": False}, {"on_ground": None},
            {"in_water": True}, {"submerged": True}, {"in_lava": True},
            {"on_fire": True}, {"in_vehicle": {"id": 1, "name": "boat"}},
        ):
            for diamonds in (0, 1):
                with self.subTest(status=status, diamonds=diamonds):
                    world = DiamondWorld(items={IRON: 1, "diamond": diamonds}, picks={IRON: 20})
                    world.st.update(status)
                    _, state = world.session()
                    self.assertTrue(MineDiamond.blocked(state))

    def test_passable_cover_requires_stable_floor_and_air_at_head(self):
        feet = tuple(map(floor, START))
        for floor_name, feet_name, head_name, allowed in (
            ("grass_block", "leaf_litter", "air", True),
            ("stone", "leaf_litter", "cave_air", True),
            ("grass_block", "short_grass", "air", True),
            ("air", "leaf_litter", "air", False),
            ("water", "leaf_litter", "air", False),
            ("stone", "leaf_litter", "short_grass", False),
            ("stone", "water", "air", False),
        ):
            with self.subTest(floor=floor_name, feet=feet_name, head=head_name):
                world = DiamondWorld(blocks={
                    (feet[0], feet[1] - 1, feet[2]): floor_name,
                    feet: feet_name,
                    (feet[0], feet[1] + 1, feet[2]): head_name,
                })
                ex, _ = world.session()
                self.assertEqual(_standing(ex, feet), allowed)

    def test_standing_accepts_only_observed_thin_dry_snow(self):
        feet = tuple(map(floor, START))
        for props, allowed in (
            ({"layers": 1}, True), ({"layers": "2"}, True), ({"layers": 3}, False),
            ({}, False), ({"layers": 1, "waterlogged": "true"}, False),
        ):
            with self.subTest(props=props):
                world = DiamondWorld(blocks={(0, -54, 0): "grass_block"})
                read = world.get_block
                ex, _ = world.session()
                with patch.object(world, "get_block", side_effect=lambda pos: (
                    {"name": "snow", "properties": props} if tuple(pos) == feet else read(pos)
                )):
                    self.assertEqual(_standing(ex, feet), allowed)

    def test_mine_centers_over_verified_support_at_a_negative_grid_edge(self):
        stand, ore = (0, 16, 0), (1, 16, 0)
        world = ProspectWorld(start=(-0.2, 16, 0.5), blocks={
            (0, 15, 0): "grass_block", ore: "deepslate_diamond_ore",
        }, exposures={stand: (ore,)})
        ex, state = world.session()
        self.assertEqual(_safe_status(ex, state, "overworld")["pos"], [-0.2, 16, 0.5])

        steps = drive(MineDiamond(count=1), ex, state)

        self.assertEqual([(row["op"], tuple(row["pos"])) for row in steps],
                         [("move_to", (0.5, 16.0, 0.5)), ("dig", ore)])
        self.assertEqual(state.count("diamond"), 1)

    def test_mine_descends_to_solid_ground_before_harvesting(self):
        stand, ore = (1, 15, 0), (2, 15, 0)
        for floor_name in ("spruce_leaves", "dirt_path"):
            with self.subTest(floor=floor_name):
                world = ProspectWorld(start=(0.5, 19, 0.5), blocks={
                    (0, 18, 0): floor_name, (1, 14, 0): "dirt", ore: "deepslate_diamond_ore",
                }, exposures={stand: (ore,)})
                ex, state = world.session()

                steps = drive(MineDiamond(count=1), ex, state)

                self.assertEqual([(row["op"], tuple(row["pos"])) for row in steps],
                                 [("move_to", (1.5, 15.0, 0.5)), ("dig", ore)])
                self.assertEqual(state.count("diamond"), 1)

    def test_mine_moves_to_solid_ground_after_canopy_descent_misses(self):
        stand, ore = (2, 16, 0), (3, 16, 0)
        for support in ("spruce_leaves", "snow"):
            with self.subTest(support=support):
                world = ProspectWorld(start=(0.5, 16, 0.5), blocks={
                    (0, 15, 0): support, (1, 15, 0): "dirt_path",
                    (2, 15, 0): "grass_block", ore: "deepslate_diamond_ore",
                }, exposures={stand: (ore,)})
                ex, state = world.session()
                with patch.object(DescendCanopy, "run", side_effect=CanopyRouteUnavailable("短降无落点")):
                    steps = drive(MineDiamond(count=1), ex, state)

                self.assertEqual([(row["op"], tuple(row["pos"])) for row in steps],
                                 [("move_to", (2.5, 16.0, 0.5)), ("dig", ore)])
                self.assertEqual(state.count("diamond"), 1)

    def test_mine_rebases_footing_search_after_partial_canopy_descent(self):
        lower, stand, ore = (1.5, 15.0, 0.5), (3, 15, 0), (4, 15, 0)
        world = ProspectWorld(start=(0.5, 16, 0.5), blocks={
            (0, 15, 0): "spruce_leaves", (1, 14, 0): "spruce_leaves",
            (2, 14, 0): "grass_block", (3, 14, 0): "grass_block", ore: "deepslate_diamond_ore",
        }, exposures={stand: (ore,)})

        def descend(ex, state, *, landing_floors):
            yield rec("move_to", ex.move_to(pos=lower, rng=0), pos=lower)
            raise CanopyRouteUnavailable("短降未到达实底")

        def move(world, *, pos, **kwargs):
            world.st["pos"] = list(pos)
            return {"pos": list(pos)}

        world.queue("move_to", move, ApiError("path_not_found"), move)
        ex, state = world.session()
        with patch.object(DescendCanopy, "run", side_effect=descend):
            steps = drive(MineDiamond(count=1), ex, state)

        self.assertEqual([(row["op"], tuple(row["pos"])) for row in steps], [
            ("move_to", lower), ("move_to", (2.5, 15.0, 0.5)),
            ("move_to", (3.5, 15.0, 0.5)), ("dig", ore),
        ])
        self.assertEqual(state.count("diamond"), 1)

    def test_two_same_cell_stance_failures_cool_only_that_cell_for_120_seconds(self):
        world = ProspectWorld(start=(0.5, 80, 0.5), blocks={(0, 79, 0): "spruce_leaves"}, exposures={})
        ex, state = world.session()
        planner = RulePlanner(registry={MineDiamond.name: MineDiamond}, ledger=())
        with patch("mcagent.skills.diamond.monotonic", return_value=100.0) as clock:
            for cooling in (False, True):
                skill = MineDiamond(count=1)
                with self.assertRaisesRegex(DiamondStanceBlocked, "树冠.*落点"):
                    drive(skill, ex, state)
                skill.mark_failed()
                self.assertEqual(MineDiamond(count=1).is_cooling(state), cooling)
            self.assertEqual(ex.acts, [])
            self.assertIsNone(planner._try_make("mine_diamond", {"count": 1}, state, ignore_cooldown=True))
            self.assertFalse(validate_choice({"skill": "mine_diamond", "args": {"count": 1}}, state)[0])
            world.st["pos"] = [1.5, 80, 0.5]
            state.set_status(world.status())
            self.assertIsNotNone(planner._try_make("mine_diamond", {"count": 1}, state))
            world.st["pos"] = [0.7, 80, 0.1]
            state.set_status(world.status())
            clock.return_value = 219.99
            self.assertTrue(MineDiamond(count=1).is_cooling(state))
            clock.return_value = 220.0
            self.assertIsNotNone(planner._try_make("mine_diamond", {"count": 1}, state))

    def test_mine_moves_to_stable_footing_before_harvesting(self):
        start = (0.5, 16, 0.5)
        stand = (2, 16, 0)
        ore = (3, 16, 0)
        world = ProspectWorld(start=start, blocks={
            (0, 15, 0): "dirt_path", (1, 15, 0): "dirt_path",
            (2, 15, 0): "stone", ore: "deepslate_diamond_ore",
        }, exposures={stand: (ore,)})
        ex, state = world.session()

        steps = drive(MineDiamond(count=1), ex, state)

        self.assertEqual([step["op"] for step in steps], ["move_to", "dig"])
        self.assertEqual(tuple(map(floor, steps[0]["pos"])), stand)
        self.assertEqual(state.count("diamond"), 1)

    def test_mine_blocks_redispatch_after_failed_descent_without_stable_footing(self):
        world = ProspectWorld(start=(0.5, 19, 0.5), blocks={
            (0, 18, 0): "snow", (1, 18, 0): "water", (5, 18, 0): "stone",
        }, exposures={})
        ex, state = world.session()
        clock = _Clock()
        planner = RulePlanner(registry={MineDiamond.name: MineDiamond}, ledger=(), clock=clock)
        args = {"count": 1}
        skill = planner._try_make("mine_diamond", args, state)
        self.assertIsNotNone(skill)

        with patch.object(DescendCanopy, "run", side_effect=CanopyRouteUnavailable("短降无落点")):
            with self.assertRaises(DiamondStanceBlocked) as blocked:
                drive(skill, ex, state)

        self.assertEqual(blocked.exception.missing_predicate, SOLID_SURFACE_STANCE)
        self.assertEqual(ex.acts, [])
        planner.record_environment_block(skill, blocked.exception, state)
        clock.advance(29.99)
        planner.refresh_environment_blocks(state)
        self.assertIsNone(planner._try_make("mine_diamond", args, state, ignore_cooldown=True))
        clock.now = 130.0
        planner.refresh_environment_blocks(state)
        self.assertIsNotNone(planner._try_make("mine_diamond", args, state))

    def test_mine_does_not_relocate_from_hazard_or_unconfirmed_landing(self):
        for status in ({"in_water": True}, {"on_fire": True}, {"on_ground": False}, {"ready": False}):
            with self.subTest(status=status), patch("mcagent.skills.diamond_site.time.sleep"):
                world = ProspectWorld(start=(0.5, 19, 0.5), blocks={(1, 18, 0): "stone"}, exposures={})
                world.st.update(status)
                ex, state = world.session()

                with self.assertRaisesRegex(Replan, "安全站位") as rejected:
                    drive(MineDiamond(count=1), ex, state)

                self.assertNotIsInstance(rejected.exception, EnvBlocked)
                self.assertEqual(ex.acts, [])

    def test_mine_already_owned_without_tool_or_scan(self):
        world = DiamondWorld(items={"diamond": 4})
        ex, state = world.session()
        self.assertEqual(MineDiamond.blocked(state), "")
        self.assertEqual(drive(MineDiamond(), ex, state), [])
        self.assertEqual(world.calls, [])

    def test_mine_gate_checks_batch_count_health_and_world(self):
        world = DiamondWorld(items={"diamond": 1, IRON: 1}, picks={IRON: 0})
        _, state = world.session()
        request = {"skill": "mine_diamond", "args": {"count": 3}}
        self.assertTrue(MineDiamond(count=1).can_start(state))
        self.assertFalse(MineDiamond(count=3).can_start(state))
        self.assertFalse(validate_choice(request, state)[0])

        world.picks[IRON] = 16
        state.set_inventory(world.inventory())
        self.assertTrue(validate_choice(request, state)[0])
        state.set_status({**state.snapshot(), "health": 8})
        self.assertFalse(MineDiamond(count=3).can_start(state))
        self.assertTrue(MineDiamond(count=1).can_start(state))
        self.assertIn("低血量", MineDiamond.blocked(state))
        state.set_status({**world.st, "ready": False})
        self.assertFalse(MineDiamond(count=3).can_start(state))

    def test_mine_without_pick_uses_enough_known_diamonds_in_current_dimension(self):
        world = DiamondWorld(items={"diamond": 1}, blocks={CHEST: "chest"}, exposed=(CHEST,))
        ex, state = world.session()
        skill = MineDiamond(count=3)
        memo = memo_for(state)
        memo.set_camp(START, chest=CHEST, stored_items={"diamond": 2}, dimension="the_nether")
        memo.set_camp(START, chest=CHEST, stored_items={"diamond": 1})
        self.assertFalse(skill.can_start(state))
        memo.set_camp(START, chest=CHEST, stored_items={"diamond": 2})
        self.assertTrue(skill.can_start(state))
        self.assertTrue(check_item_expr(state, "@diamond_pick_ready:3>=1"))

        world.queue("window_view", _container("diamond", 2), _container("diamond", 0))
        world.queue("window_act", _take)
        self.assertEqual([row["op"] for row in drive(skill, ex, state)],
                         ["window_view", "window_act", "window_view"])
        self.assertEqual(state.count("diamond"), 3)
        world.assert_exhausted()

    def test_mine_exact_count_credits_existing_diamond(self):
        world = DiamondWorld(items={"diamond": 3, IRON: 1},
                             blocks={ORE: "diamond_ore"}, exposed=(ORE,), picks={IRON: 20})
        world.queue("equip", _equip)
        world.queue("dig", _dig("diamond"))
        ex, state = world.session()
        self.assertEqual(MineDiamond.material_plan({"count": 4}, state), ((IRON, 1, "borrow"),))
        self.assertEqual([row["op"] for row in drive(MineDiamond(count=4), ex, state)], ["equip", "dig"])
        self.assertEqual(state.count("diamond"), 4)
        world.assert_exhausted()

    def test_main_diamond_pickup_accepts_server_dig_approach_step(self):
        # §4.2: /dig may first walk within reach, so status.pos can differ from the
        # pre-dig stance by the time the drop is confirmed (ep-000858 t=1441.2s).
        ore = (-2, -53, 0)
        stepped = (-1.5, -53.0, 0.5)
        blocks = {ore: "diamond_ore", **{(x, -54, 0): "deepslate" for x in (-2, -1, 0)}}
        world = PackedDiamondWorld(free_slots=3, items={IRON: 1}, held=IRON, picks={IRON: 30},
                                   blocks=blocks, exposed=(ore,))

        def approach_and_break(world, *, pos, **kwargs):
            world.st["pos"] = list(stepped)  # the gateway walked toward the ore, then cut it
            return _dig()(world, pos=pos)

        world.queue("dig", approach_and_break)

        def settle(delay):
            if delay == 0.5:
                world.items["diamond"] = 1

        ex, state = world.session()
        with patch("mcagent.skills.diamond.sleep", side_effect=settle):
            drive(MineDiamond(count=1), ex, state)
        self.assertEqual(state.count("diamond"), 1)

    def test_drop_recovery_survives_a_cleared_out_tread(self):
        # A clear_los cut can remove the floor under the previous tread. The current
        # stance is verified, and every pickup/return step re-checks safe_cell, so the
        # mined diamond must not be abandoned over the stale trail cell.
        world = DiamondWorld(items={IRON: 1}, blocks={}, picks={IRON: 30}, held=IRON)
        ex, state = world.session()
        scope, epoch, hp, last_hurt = state.world_scope(), ex._preempt_epoch, state.hp, state.last_hurt_at

        def settle(delay):
            if delay == 0.5:
                world.items["diamond"] = 1

        with patch("mcagent.skills.diamond.sleep", side_effect=settle):
            drive(diamond._recover_ore_drop(
                ex, state, (-2, -53, 0), "diamond", 0, (0, -53, 0),
                [(0, -53, 0), (-1, -53, 0)],
                scope=scope, epoch=epoch, hp=hp, last_hurt=last_hurt,
            ), ex)
        self.assertEqual(state.count("diamond"), 1)

    def test_main_diamond_recovers_drop_before_continuing_the_vein(self):
        ore, extra = (-1, -53, 0), (-2, -53, 0)
        low = (-0.5, -54.0, 0.5)
        for outcome in ("late", "step", "missed", "no_footing"):
            with self.subTest(outcome=outcome):
                blocks = dict.fromkeys((ore, extra), "diamond_ore")
                if outcome != "no_footing":
                    blocks[(-1, -55, 0)] = "deepslate"
                world = PackedDiamondWorld(
                    free_slots=0, items={IRON: 1, "diamond": 3}, held=IRON, picks={IRON: 30},
                    blocks=blocks, exposed=(ore,),
                )
                world.queue("dig", _dig(expose=extra))
                if outcome in ("late", "step"):
                    world.queue("dig", _dig("diamond"))
                if outcome != "late":
                    world.queue("get_entities", {"entities": [
                        {"id": 7, "name": "item", "item": "diamondx1", "pos": [-0.5, -53.8, 0.5]},
                    ]})

                def settle(delay):
                    if outcome == "late" and delay == 0.5:
                        world.items["diamond"] += 1

                def walk(world, *, pos, **kwargs):
                    world.st["pos"] = list(pos)
                    if outcome == "step" and tuple(pos) == low:
                        world.items["diamond"] += 1
                    return {"pos": pos}

                walked = outcome in ("step", "missed")
                if walked:
                    world.queue("move_to", walk, walk)
                ex, state = world.session()
                memo = memo_for(state)
                with patch("mcagent.skills.diamond.sleep", side_effect=settle):
                    if outcome in ("late", "step"):
                        drive(MineDiamond(count=4), ex, state)
                        self.assertEqual(state.count("diamond"), 5)
                        self.assertTrue(memo.is_blocked(ore, category="diamond_ore"))
                        self.assertNotIn(extra, world.blocks)
                    else:
                        with self.assertRaises(DropNotCollected):
                            drive(MineDiamond(count=4), ex, state)
                        self.assertEqual(state.count("diamond"), 3)
                        self.assertIn(extra, world.blocks)
                moves = [tuple(call["pos"]) for op, call in world.calls if op == "move_to"]
                self.assertEqual(moves, [low, START] if walked else [])
                self.assertEqual(tuple(world.st["pos"]), START)
                world.assert_exhausted()

    def test_main_diamond_retraces_three_dry_steps_to_pick_up_diagonal_drop(self):
        start = (23055.6, -18, -25602.5)
        stand_center = (23055.5, -18, -25602.5)
        ore = (23053, -18, -25600)
        drop = (23053.9, -18, -25600.1)
        route = ((23055.5, -18, -25601.5), (23054.5, -18, -25601.5), (23054.5, -18, -25600.5))
        blocks = {(x, y, z): "deepslate" for x in range(23052, 23057)
                  for y in range(-19, -14) for z in range(-25604, -25598)}
        for x, _, z in (start, *route, drop):
            blocks[(floor(x), -18, floor(z))] = blocks[(floor(x), -17, floor(z))] = "air"
        blocks[ore] = "deepslate_diamond_ore"
        world = PackedDiamondWorld(free_slots=3, items={IRON: 1}, held=IRON, picks={IRON: 30},
                                   blocks=blocks, exposed=(ore,))
        world.st["pos"] = list(start)
        world.queue("dig", _dig())
        world.queue("get_entities", {"entities": [{"id": 7, "name": "item", "item": "diamondx1", "pos": drop}]})

        def walk(world, *, pos, **kwargs):
            world.st["pos"] = list(pos)
            if tuple(pos) == route[-1]:
                world.items["diamond"] = 1
            return {"pos": pos}

        world.queue("move_to", *[walk] * 6)
        ex, state = world.session()
        with patch("mcagent.skills.diamond.sleep"):
            drive(MineDiamond(count=1), ex, state)

        moves = [tuple(call["pos"]) for op, call in world.calls if op == "move_to"]
        self.assertEqual(moves, [*route, *reversed(route[:-1]), stand_center])
        self.assertEqual(state.count("diamond"), 1)
        self.assertEqual(tuple(state.pos), stand_center)
        world.assert_exhausted()

    def test_night_diamond_pickup_stays_in_roofed_mine_and_retraces(self):
        ore = (1, -53, 0)
        route = ((0.5, -53, 1.5), (0.5, -53, 2.5), (0.5, -53, 3.5))
        for outcome in ("collected", "open_roof", "hostile"):
            with self.subTest(outcome=outcome):
                blocks = {(x, y, z): "deepslate" for x in range(-2, 4)
                          for y in range(-54, -49) for z in range(-2, 6)}
                for x, _, z in (START, *route, ore):
                    blocks[(floor(x), -53, floor(z))] = blocks[(floor(x), -52, floor(z))] = "air"
                blocks[ore] = "deepslate_diamond_ore"
                if outcome == "open_roof":
                    blocks[(0, -51, 2)] = blocks[(0, -50, 2)] = "air"
                world = PackedDiamondWorld(free_slots=3, items={IRON: 1}, held=IRON, picks={IRON: 30},
                                           blocks=blocks, exposed=(ore,))
                world.st.update(is_day=False, time_of_day=15000)
                world.queue("dig", _dig())
                world.queue("get_entities", {"entities": [
                    {"id": 7, "name": "item", "item": "diamondx1", "pos": list(route[-1])},
                ]})

                def walk(world, *, pos, **kwargs):
                    world.st["pos"] = list(pos)
                    if outcome == "hostile":
                        world.st["nearest_hostile"] = {"name": "zombie", "dist": 5}
                    if tuple(pos) == route[1]:
                        world.items["diamond"] = 1
                    return {"pos": pos}

                expected_moves = {
                    "collected": [route[0], route[1], route[0], START],
                    "open_roof": [route[0], START],
                    "hostile": [route[0]],
                }[outcome]
                world.queue("move_to", *[walk] * len(expected_moves))
                ex, state = world.session()
                memo_for(state).set_mine_shaft((0, -50, -1), lowest_pos=START, heading=(0, 1))
                with patch("mcagent.skills.diamond.sleep"):
                    if outcome == "collected":
                        drive(MineDiamond(count=1), ex, state)
                    elif outcome == "open_roof":
                        with self.assertRaises(DropNotCollected):
                            drive(MineDiamond(count=1), ex, state)
                    else:
                        with self.assertRaisesRegex(Replan, "夜间矿道作业有同层近敌或未确认隔层"):
                            drive(MineDiamond(count=1), ex, state)

                moves = [tuple(call["pos"]) for op, call in world.calls if op == "move_to"]
                self.assertEqual(moves, expected_moves)
                self.assertEqual(state.count("diamond"), int(outcome == "collected"))
                self.assertEqual(tuple(state.pos), route[0] if outcome == "hostile" else START)
                world.assert_exhausted()

    def test_mine_collects_diamond_when_clearing_junk_leaves_only_one_slot(self):
        world = PackedDiamondWorld(
            free_slots=0, items={IRON: 1, "granite": 64}, held=IRON, picks={IRON: 20},
            blocks={ORE: "diamond_ore"}, exposed=(ORE,),
        )

        def dig_into_last_slot(world, *, pos, **kwargs):
            self.assertEqual(world.inventory()["empty_slots"], 1)
            return _dig("diamond")(world, pos=pos)

        world.queue("dig", dig_into_last_slot)
        ex, state = world.session()

        drive(MineDiamond(count=1), ex, state)

        self.assertEqual(state.count("diamond"), 1)
        self.assertEqual(state.inventory["empty_slots"], 0)
        world.assert_exhausted()

    def test_spare_stone_pick_clears_full_bag_before_each_new_product(self):
        class SplitCobbleWorld(PackedDiamondWorld):
            def inventory(self, timeout=10):
                inv = super().inventory(timeout)
                rows = [dict(row, count=min(64, row["count"] - offset))
                        for row in inv["items"] for offset in range(0, row["count"], 64)]
                return {**inv, "items": [dict(row, slot=i) for i, row in enumerate(rows)],
                        "empty_slots": 36 - len(rows)}

        def craft(changes):
            def action(world, *, item, **kwargs):
                if world.inventory()["empty_slots"] == 0:
                    raise ApiError("inventory_full")
                for name, count in changes.items():
                    world.items[name] = world.items.get(name, 0) + count
                return {"crafted": item}
            return action

        world = SplitCobbleWorld(
            free_slots=5, items={"oak_log": 2, "cobblestone": 321, "tuff": 1, "calcite": 2},
            blocks={TABLE: "crafting_table"}, exposed=(TABLE,),
        )
        world.queue("craft", craft({"oak_log": -1, "oak_planks": 4}),
                    craft({"oak_planks": -2, "stick": 4}),
                    craft({"cobblestone": -3, "stick": -2, "stone_pickaxe": 1}))
        ex, state = world.session()
        drive(try_craft_spare_stone_pick(ex, state), ex)
        self.assertEqual(ex.acts, ["drop", "craft"] * 3)
        self.assertEqual((state.count("stone_pickaxe"), state.count("cobblestone")), (1, 125))
        self.assertEqual(tuple(world.st["pos"]), START)
        world.assert_exhausted()

    def test_mine_makes_room_before_entering_the_descent(self):
        ore = (1, -53, -2)
        world = PackedDiamondWorld(
            free_slots=1, items={IRON: 1, "tuff": 3, "raw_iron": 5},
            held=IRON, picks={IRON: 20},
            blocks={**dict.fromkeys(CUTS, "deepslate"), (1, -55, 0): "deepslate", ore: "diamond_ore"},
        )

        def descend(world, *, pos, **kwargs):
            world.st["pos"] = list(pos)
            world.items["diorite"] = 1  # Passive pickup filled the slot reserved at the entrance.
            world.exposed.append(ore)
            return {"pos": pos}

        world.queue("move_to", descend)
        world.queue("dig", *[_dig() for _ in CUTS], _dig("diamond"))
        ex, state = world.session()
        drive(MineDiamond(count=1), ex, state)
        self.assertEqual(ex.acts, ["drop", "dig", "dig", "dig", "move_to", "drop", "dig"])
        self.assertEqual((state.count("tuff"), state.count("diorite"), state.count("raw_iron"),
                          state.count("diamond")), (0, 0, 5, 1))
        world.assert_exhausted()

    def test_ore_space_uses_emergency_clearance_when_normal_quotas_cannot_free_slots(self):
        world = BagWorld([
            *(("cobblestone", 64),) * 2, ("dirt", 32), ("raw_copper", 64),
            ("poppy", 4), ("rotten_flesh", 8), *(("stone", 64),) * 30,
        ], pos=START)
        ex, state = world.session()

        drive(_ensure_ore_space(ex, state, "diamond"), ex, state)

        self.assertGreaterEqual(state.inventory["empty_slots"], 2)
        self.assertEqual([(row["item"], row["count"]) for op, row in world.calls if op == "drop"],
                         [("poppy", 4), ("rotten_flesh", 8)])
        self.assertEqual(state.count("cobblestone"), 128)

    def test_emergency_clearance_reduces_stone_after_normal_drop_but_respects_repickup(self):
        world = BagWorld([*(("cobblestone", 64),) * 3, *(("stone", 64),) * 33], pos=START)
        full_bag = deepcopy(world.stacks)
        ex, state = world.session()
        clock = _Clock()
        clock_patch = patch("mcagent.skills.declutter.monotonic", new=clock)
        clock_patch.start()
        self.addCleanup(clock_patch.stop)
        planner = RulePlanner(ledger=(), clock=clock)
        skill = MineDiamond(count=1)

        drive(_ensure_ore_space(ex, state, "diamond"), ex, state)

        self.assertEqual([(row["item"], row["count"]) for op, row in world.calls if op == "drop"],
                         [("cobblestone", 64), ("cobblestone", 64)])
        self.assertEqual(state.count("cobblestone"), 64)
        self.assertGreaterEqual(state.inventory["empty_slots"], 2)

        world.stacks = full_bag
        state.set_inventory(world.inventory())
        clock.advance(2)
        pickup_at = clock.now
        with self.assertRaises(EnvBlocked) as blocked:
            drive(_ensure_ore_space(ex, state, "diamond"), ex, state)
        error = blocked.exception
        self.assertEqual((error.missing_predicate, error.wake_on, error.retry_after_s),
                         ("inventory:space", "cooldown", 25))
        planner.record_environment_block(skill, error, state)

        for elapsed in (8, 16, 24):
            with self.subTest(elapsed=elapsed):
                clock.now = pickup_at + elapsed
                planner.refresh_environment_blocks(state)
                self.assertIsNotNone(planner.environment_block(skill.attempted_scope))
                with self.assertRaises(EnvBlocked) as blocked:
                    drive(_ensure_ore_space(ex, state, "diamond"), ex, state)
                self.assertEqual(blocked.exception.retry_after_s, 25 - elapsed)
                self.assertEqual(ex.acts, ["drop", "drop"])

        clock.now = pickup_at + 25
        planner.refresh_environment_blocks(state)
        self.assertIsNone(planner.environment_block(skill.attempted_scope))
        drive(_ensure_ore_space(ex, state, "diamond"), ex, state)
        self.assertEqual(ex.acts, ["drop"] * 4)
        self.assertGreaterEqual(state.inventory["empty_slots"], 2)

    def test_full_bag_without_safe_junk_waits_for_inventory_but_skips_optional_ore(self):
        world = BagWorld([("stone", 64)] * 36, pos=START)
        ex, state = world.session()
        clock = _Clock()
        planner = RulePlanner(ledger=(), clock=clock)
        skill = MineDiamond(count=1)

        with self.assertRaises(StopIteration) as skipped:
            next(_ensure_ore_space(ex, state, "lapis_lazuli", optional=True))
        self.assertIs(skipped.exception.value, False)

        with self.assertRaises(EnvBlocked) as blocked:
            drive(_ensure_ore_space(ex, state, "diamond"), ex, state)
        error = blocked.exception
        self.assertEqual((error.missing_predicate, error.wake_on, error.retry_after_s),
                         ("inventory:space", "inventory_changed", 0))
        self.assertEqual(ex.acts, [])
        planner.record_environment_block(skill, error, state)
        clock.advance(25)
        planner.refresh_environment_blocks(state)
        self.assertIsNotNone(planner.environment_block(skill.attempted_scope))
        world.stacks.pop()
        state.set_inventory(world.inventory())
        planner.refresh_environment_blocks(state)
        self.assertIsNone(planner.environment_block(skill.attempted_scope))

    def test_mine_accepts_a_real_merge_stack_but_not_a_named_diamond(self):
        for named in (False, True):
            with self.subTest(named=named):
                world = PackedDiamondWorld(
                    free_slots=0, items={IRON: 1, "diamond": 1}, picks={IRON: 20}, held=IRON,
                    blocks={ORE: "diamond_ore"}, exposed=(ORE,),
                )
                if named:
                    ex, state = world.session()
                    real_inventory = world.inventory

                    def inventory():
                        inv = real_inventory()
                        next(row for row in inv["items"] if row["name"] == "diamond")["custom_name"] = "keepsake"
                        return inv

                    with patch.object(world, "inventory", side_effect=inventory):
                        with self.assertRaises(EnvBlocked) as blocked:
                            drive(MineDiamond(count=2), ex, state)
                    self.assertEqual(blocked.exception.wake_on, "inventory_changed")
                    self.assertIn(ORE, world.blocks)
                    self.assertEqual(ex.acts, [])
                else:
                    world.queue("dig", _dig("diamond"))
                    ex, state = world.session()
                    drive(MineDiamond(count=2), ex, state)
                    self.assertEqual(ex.acts, ["dig"])
                    self.assertEqual(state.count("diamond"), 2)

    def test_main_diamond_frees_a_slot_to_recover_the_drop(self):
        ore, landing = (-1, -53, 0), (-0.5, -54.0, 0.5)
        world = PackedDiamondWorld(
            free_slots=2, items={IRON: 1}, held=IRON, picks={IRON: 30},
            blocks={ore: "diamond_ore", (-1, -55, 0): "deepslate"}, exposed=(ore,),
        )

        def dig_after_passive_pickup(world, *, pos, **kwargs):
            world.items.update(leaf_litter=3, raw_iron=5)
            return _dig()(world, pos=pos)

        def walk(world, *, pos, **kwargs):
            world.st["pos"] = list(pos)
            if tuple(pos) == landing and world.inventory()["empty_slots"] > 0:
                world.items["diamond"] = 1
            return {"pos": pos}

        world.queue("dig", dig_after_passive_pickup)
        world.queue("get_entities", {"entities": [
            {"id": 7, "name": "item", "item": "diamondx1", "pos": [-0.5, -53.8, 0.5]},
        ]})
        world.queue("move_to", walk, walk)
        ex, state = world.session()
        with patch("mcagent.skills.diamond.sleep"):
            drive(MineDiamond(count=1), ex, state)
        self.assertEqual(ex.acts, ["dig", "drop", "move_to", "move_to"])
        self.assertEqual((state.count("diamond"), state.count("leaf_litter"), state.count("raw_iron")), (1, 0, 5))
        self.assertEqual(tuple(world.st["pos"]), START)
        world.assert_exhausted()

    def test_main_diamond_rechecks_slots_after_pre_dig_declutter(self):
        class RefilledWorld(PackedDiamondWorld):
            refilled = False

            def status(self, timeout=10):
                # Passive pickup while confirming the stance after both drops.
                if not self.refilled and self.items.get("leaf_litter") == self.items.get("diorite") == 0:
                    self.items.update(pickup)
                    self.refilled = True
                return super().status(timeout)

        def equip_and_pick_up(world, **kwargs):
            world.items.update(leaf_litter=3, diorite=10)
            return _equip(world, **kwargs)

        def dig(world, *, pos, **kwargs):
            drop = "diamond" if world.inventory()["empty_slots"] > 0 else None
            return _dig(drop)(world, pos=pos)

        for clearable, pickup in ((True, {"tuff": 1, "calcite": 2}),
                                  (False, {"leaf_litter": 3, "diorite": 10})):
            with self.subTest(clearable=clearable):
                world = RefilledWorld(
                    free_slots=2, items={IRON: 1}, picks={IRON: 30},
                    blocks={ORE: "deepslate_diamond_ore"}, exposed=(ORE,),
                )
                world.queue("equip", equip_and_pick_up)
                ex, state = world.session()
                if clearable:
                    world.queue("dig", dig)
                    with patch("mcagent.skills.diamond.sleep"):
                        drive(MineDiamond(count=1), ex, state)
                    self.assertEqual(ex.acts, ["equip", "drop", "drop", "drop", "drop", "dig"])
                    self.assertEqual(state.count("diamond"), 1)
                else:
                    with self.assertRaises(EnvBlocked) as blocked:
                        drive(MineDiamond(count=1), ex, state)
                    self.assertEqual(blocked.exception.wake_on, "cooldown")
                    self.assertIn(ORE, world.blocks)
                    self.assertEqual(ex.acts, ["equip", "drop", "drop"])
                world.assert_exhausted()

    def test_mine_sweeps_only_goal_vein_through_already_mined_diamond(self):
        first, left, right, goal = (1, -52, 0), (1, -52, -1), (1, -52, 1), (2, -52, 0)
        # One extra extends the goal block; the other joins the vein only at `left`.
        beyond_goal, beyond_left, unrelated = (3, -52, 0), (1, -52, -2), (0, -52, 3)
        blocks = dict.fromkeys((first, left, right, goal, beyond_goal, beyond_left, unrelated), "diamond_ore")
        world = DiamondWorld(items={IRON: 1}, held=IRON, picks={IRON: 30}, blocks=blocks,
                             exposed=(first, left, right, goal, beyond_left, unrelated))
        world.queue("dig", _dig("diamond"), _dig("diamond"), _dig("diamond"),
                    _dig("diamond", expose=beyond_goal), _dig("diamond"), _dig("diamond"))
        ex, state = world.session()
        memo = memo_for(state)
        with patch("mcagent.skills.diamond.card_hit") as hit:
            rows = drive(MineDiamond(count=4), ex, state)
        self.assertEqual(ex.acts, ["dig"] * 6)
        dug = [tuple(row["pos"]) for row in rows]
        self.assertEqual(dug[:4], [first, left, right, goal])
        self.assertCountEqual(dug[4:], [beyond_goal, beyond_left])
        self.assertEqual(state.count("diamond"), 6)
        self.assertEqual(sum(call.args[0] == "C-509" for call in hit.call_args_list), 2)
        self.assertEqual({entry.pos for entry in memo.query("diamond_ore")}, {unrelated})
        world.assert_exhausted()

    def test_mine_recovers_lower_vein_drop_only_while_safe(self):
        goal, extra = (-1, -53, 0), (-1, -54, 0)
        for outcome in ("picked_up", "no_gain", "no_footing", "wet_landing", "hurt"):
            with self.subTest(outcome=outcome):
                blocks = {goal: "diamond_ore", extra: "deepslate_diamond_ore", LAPIS: "lapis_ore"}
                if outcome != "no_footing":
                    blocks[(-1, -55, 0)] = "deepslate"
                world = DiamondWorld(items={"diamond": 3, IRON: 1}, held=IRON, picks={IRON: 30},
                                     blocks=blocks, exposed=(goal, LAPIS))
                world.queue("dig", _dig("diamond", expose=extra), _dig())
                world.queue("get_entities", {"entities": [
                    {"id": 7, "name": "item", "item": "diamondx1", "pos": [-0.5, -53.8, 0.5]},
                ]})

                def approach_drop(world, *, pos, **kwargs):
                    world.st["pos"] = list(pos)
                    if tuple(map(floor, pos)) == extra and outcome == "picked_up":
                        world.items["diamond"] += 1
                    if outcome == "wet_landing":
                        world.st["in_water"] = True
                    if outcome == "hurt":
                        world.st["health"] = 18
                    return {"pos": list(pos)}

                if outcome != "no_footing":
                    world.queue("move_to", approach_drop)
                if outcome == "picked_up":
                    world.queue("dig", _dig("lapis_lazuli"))
                ex, state = world.session()
                skill = MineDiamond(count=4)
                if outcome == "hurt":
                    with self.assertRaisesRegex(Replan, "受击"):
                        drive(skill, ex, state)
                else:
                    drive(skill, ex, state)
                self.assertNotIn(extra, world.blocks)
                self.assertEqual(state.count("diamond"), 5 if outcome == "picked_up" else 4)
                self.assertEqual(state.count("lapis_lazuli"), int(outcome == "picked_up"))
                self.assertEqual(ex.acts.count("move_to"), int(outcome != "no_footing"))
                world.assert_exhausted()

    def test_mine_sweeps_at_most_eight_extras(self):
        vein = [(x, -52, z) for x in range(1, 4) for z in (-1, 0, 1)] + [(4, -52, 0)]
        world = DiamondWorld(items={IRON: 1}, held=IRON, picks={IRON: 30},
                             blocks=dict.fromkeys(vein, "diamond_ore"), exposed=vein)
        world.queue("dig", *[_dig("diamond") for _ in range(9)])
        ex, state = world.session()
        drive(MineDiamond(count=1), ex, state)
        self.assertEqual(ex.acts, ["dig"] * 9)
        self.assertEqual(state.count("diamond"), 9)
        self.assertEqual(sum(pos in world.blocks for pos in vein), 1)
        world.assert_exhausted()

    def test_mine_stops_at_goal_if_extra_faces_fluid_or_risks_last_pick_use(self):
        extra = (-3, -52, 0)
        for unsafe in ("water", "lava", "wear"):
            with self.subTest(unsafe=unsafe):
                world = DiamondWorld(items={"diamond": 3, IRON: 1}, held=IRON, picks={IRON: 20},
                                     blocks={ORE: "diamond_ore", extra: "deepslate_diamond_ore"},
                                     exposed=(ORE,))

                def reach_goal(world, *, pos, **kwargs):
                    if unsafe == "wear":
                        world.picks[IRON] = 1
                    else:
                        world.blocks[(-3, -51, 0)] = unsafe
                    return _dig("diamond", expose=extra)(world, pos=pos)

                world.queue("dig", reach_goal)
                ex, state = world.session()
                with patch("mcagent.skills.diamond.card_hit") as hit:
                    self.assertEqual([row["op"] for row in drive(MineDiamond(count=4), ex, state)], ["dig"])
                self.assertEqual(ex.acts, ["dig"])
                self.assertEqual(state.count("diamond"), 4)
                self.assertIn(extra, world.blocks)
                self.assertFalse(any(call.args[0] == "C-509" for call in hit.call_args_list))
                world.assert_exhausted()

    def test_mine_does_not_risk_extra_with_unknown_capacity_and_unmatched_diamond_stack(self):
        extra = (-3, -52, 0)
        world = DiamondWorld(items={"diamond": 3, IRON: 1}, held=IRON, picks={IRON: 20},
                             blocks={ORE: "diamond_ore", extra: "diamond_ore"}, exposed=(ORE,))
        base_inventory = world.inventory

        def inventory(timeout=10):
            result = base_inventory(timeout)
            for item in result["items"]:
                if item["name"] == "diamond":
                    item["custom_name"] = "Keepsake"
            return result

        world.inventory = inventory
        world.queue("dig", _dig("diamond", expose=extra))
        ex, state = world.session()
        drive(MineDiamond(count=4), ex, state)
        self.assertEqual(ex.acts, ["dig"])
        self.assertEqual(state.count("diamond"), 4)
        world.assert_exhausted()

    def test_mine_stops_extra_sweep_at_budget_without_losing_goal_success(self):
        extra = (-3, -52, 0)
        world = DiamondWorld(items={"diamond": 3, IRON: 1}, held=IRON, picks={IRON: 20},
                             blocks={ORE: "diamond_ore", extra: "diamond_ore"}, exposed=(ORE,))
        now = 0.0

        def expire_after_goal(world, *, pos, **kwargs):
            nonlocal now
            now = 421.0
            return _dig("diamond", expose=extra)(world, pos=pos)

        world.queue("dig", expire_after_goal)
        ex, state = world.session()
        with patch("mcagent.skills.diamond.monotonic", side_effect=lambda: now):
            drive(MineDiamond(count=4), ex, state)
        self.assertEqual(ex.acts, ["dig"])
        self.assertEqual(state.count("diamond"), 4)
        world.assert_exhausted()

    def test_mine_propagates_interruption_or_death_during_extra_dig(self):
        extra = (-3, -52, 0)
        for code in ("interrupted", "dead"):
            with self.subTest(code=code):
                world = DiamondWorld(items={"diamond": 3, IRON: 1}, held=IRON, picks={IRON: 20},
                                     blocks={ORE: "diamond_ore", extra: "diamond_ore"}, exposed=(ORE,))
                world.queue("dig", _dig("diamond", expose=extra), ApiError(code, code))
                ex, state = world.session()
                with self.assertRaisesRegex(Replan, code):
                    drive(MineDiamond(count=4), ex, state)
                self.assertEqual(ex.acts, ["dig", "dig"])
                self.assertEqual(state.count("diamond"), 4)
                world.assert_exhausted()

    def test_mine_does_not_sweep_vein_when_loot_already_met_goal(self):
        world = DiamondWorld(items={IRON: 1}, held=IRON, picks={IRON: 20},
                             blocks={CHEST: "chest", ORE: "diamond_ore"}, exposed=(CHEST, ORE))
        world.queue("window_view", _container("diamond", 1), _container("diamond", 0))
        world.queue("window_act", _take)
        ex, state = world.session()
        drive(MineDiamond(count=1), ex, state)
        self.assertNotIn("dig", ex.acts)
        self.assertEqual(state.count("diamond"), 1)
        self.assertIn(ORE, world.blocks)
        world.assert_exhausted()

    def test_loot_diamond_before_tool_requirement_one_window_op(self):
        world = DiamondWorld(blocks={CHEST: "chest"}, exposed=(CHEST,))
        world.queue("window_view", _container("diamond", 1), _container("diamond", 0))
        world.queue("window_act", _take)
        ex, state = world.session()
        self.assertEqual([row["op"] for row in drive(MineDiamond(count=1), ex, state)],
                         ["window_view", "window_act", "window_view"])
        self.assertEqual(state.count("diamond"), 1)
        world.assert_exhausted()

    def test_generic_9x3_container_and_partial_inventory_full_stops_before_mining(self):
        world = DiamondWorld(items={IRON: 1}, picks={IRON: 20},
                             blocks={CHEST: "chest", ORE: "diamond_ore"}, exposed=(CHEST, ORE))
        before = {"window": "generic_9x3", "target": "chest",
                  "sections": {"container": [{"name": "diamond", "count": 4}]}}
        after = {"window": "generic_9x3", "target": "chest",
                 "sections": {"container": [{"name": "diamond", "count": 2}]}}

        def partial_take(world, *, target, ops, **kwargs):
            world.items["diamond"] = 2
            return {"done": [{"op": "take", "took": {"diamond": 2}, "from": "container", "inventory_full": True}]}

        world.queue("window_view", before, after)
        world.queue("window_act", partial_take)
        ex, state = world.session()
        skill = MineDiamond(count=4)
        seen = []
        with self.assertRaisesRegex(Replan, "inventory_full"):
            while not skill.step(ex, state):
                seen.append(skill.last)
        self.assertEqual([row["op"] for row in seen],
                         ["window_view", "window_act", "window_view", "diamond_partial"])
        self.assertNotIn("dig", ex.acts)
        world.assert_exhausted()

    def test_copper_or_exhausted_iron_pick_is_insufficient(self):
        for item, picks in (("copper_pickaxe", {"copper_pickaxe": 10}), (IRON, {IRON: 0})):
            with self.subTest(item=item):
                world = DiamondWorld(items={item: 1}, blocks={ORE: "diamond_ore"}, exposed=(ORE,), picks=picks)
                ex, state = world.session()
                with self.assertRaisesRegex(Replan, "耐久"):
                    drive(MineDiamond(count=1), ex, state)
                self.assertEqual(ex.acts, [])

    def test_mine_diamond_skips_dig_unconfirmed_and_prefers_non_silk_touch_pick(self):
        second_ore = (0, -52, 2)
        world = DiamondWorld(
            items={"diamond_pickaxe": 1, IRON: 1},
            picks={"diamond_pickaxe": 100, IRON: 40},
            blocks={ORE: "diamond_ore", second_ore: "diamond_ore"},
            exposed=(ORE, second_ore),
        )
        orig_inv = world.inventory

        def inv_with_enchants(timeout=10):
            res = orig_inv(timeout)
            for entry in res["items"]:
                if entry["name"] == "diamond_pickaxe":
                    entry["enchantments"] = [{"name": "silk_touch", "level": 1}]
                elif entry["name"] == IRON:
                    entry["enchantments"] = [{"name": "efficiency", "level": 2}]
            if res.get("held"):
                res["held"] = next(e for e in res["items"] if e["name"] == res["held"]["name"])
            return res

        world.inventory = inv_with_enchants
        world.queue("equip", _equip)
        world.queue(
            "dig",
            ApiError("dig_unconfirmed", "unconfirmed", {"pos": list(ORE), "eye_dist": 4.6}),
            _dig("diamond"),
        )
        ex, state = world.session()
        steps = drive(MineDiamond(count=1), ex, state)
        self.assertEqual(world.held, IRON)
        self.assertIn("ore_skip", [s["op"] for s in steps])
        self.assertEqual(state.count("diamond"), 1)
        world.assert_exhausted()

    def test_supported_descent_then_rescan_for_exposed_ore(self):
        deep_ore = (2, -54, 0)
        world = DiamondWorld(items={IRON: 1}, held=IRON, picks={IRON: 20},
                             blocks={**dict.fromkeys(CUTS, "deepslate"), (1, -55, 0): "deepslate",
                                     deep_ore: "deepslate_diamond_ore"})

        def move(world, *, pos, **kwargs):
            world.st["pos"] = pos
            world.exposed.append(deep_ore)
            return {"pos": pos}

        world.queue("dig", _dig(), _dig(), _dig(), _dig("diamond"))
        world.queue("move_to", move)
        ex, state = world.session()
        steps = drive(MineDiamond(count=1), ex, state)
        self.assertEqual([row["op"] for row in steps], ["dig", "dig", "dig", "move_to", "dig"])
        self.assertEqual([tuple(row["pos"]) for row in steps if row["op"] == "dig"], [*CUTS, deep_ore])
        self.assertEqual(world.blocks[(1, -55, 0)], "deepslate")
        self.assertEqual(world.blocks[(0, -54, 0)], "stone")
        world.assert_exhausted()

    def test_deep_budget_renews_once_with_enough_wear_and_stops_at_570_seconds(self):
        ores = ((2, -54, 0), (1, -53, 2), (1, -53, -2))
        for elapsed, wear, expected_dug, budget in (
            (420.0, 12, 3, 570),
            (421.0, 20, 3, 570),  # A late check does not shift the cap or permit another renewal.
            (420.0, 11, 1, 420),
        ):
            with self.subTest(elapsed=elapsed, wear=wear):
                world = DiamondWorld(items={IRON: 1}, held=IRON, picks={IRON: 20},
                                     blocks={**dict.fromkeys(CUTS, "deepslate"), (1, -55, 0): "deepslate",
                                             **dict.fromkeys(ores, "deepslate_diamond_ore")})
                now = 0.0
                times = (elapsed, 569.0, 570.0)

                def move(world, *, pos, **kwargs):
                    self.assertEqual(tuple(map(floor, pos)), STAIR)
                    world.st["pos"] = pos
                    world.exposed.extend(ores)
                    return {"pos": pos}

                def mine(world, *, pos, **kwargs):
                    nonlocal now
                    self.assertEqual(floor(world.st["pos"][1]), -54)
                    dug = world.items.get("diamond", 0)
                    now = times[dug]
                    world.picks[IRON] = wear - dug
                    return _dig("diamond")(world, pos=pos)

                world.queue("move_to", move)
                world.queue("dig", *(_dig() for _ in CUTS), *(mine for _ in range(expected_dug)))
                ex, state = world.session()
                with patch("mcagent.skills.diamond.monotonic", side_effect=lambda: now):
                    with self.assertRaisesRegex(Replan, rf"采钻已用完本轮 {budget} 秒预算"):
                        drive(MineDiamond(count=4), ex, state)
                self.assertEqual(state.count("diamond"), expected_dug)
                world.assert_exhausted()

    def test_budget_at_y40_requires_40_confirmed_stairs(self):
        for stairs in (0, 39, 40):
            with self.subTest(stairs=stairs):
                route = [(x, 40 + stairs - x, 0) for x in range(stairs + 2)]
                blocks = {}
                for x, y, z in route:
                    blocks[x, y - 1, z] = "stone"
                    blocks.update({(x, y + dy, z): "air" for dy in (0, 1, 2)})
                world = ProspectWorld(start=(0.5, route[0][1], 0.5), blocks=blocks, exposures={})
                ex, state = world.session()
                now = 0.0
                find = world.find_blocks

                def scan(*, radius, **kwargs):
                    nonlocal now
                    if radius == 32 and world.st["pos"][1] in (40, 39):
                        now = 420.0 if world.st["pos"][1] == 40 else 570.0
                    return find(radius=radius, **kwargs)

                budget = 570 if stairs == 40 else 420
                with patch.object(world, "find_blocks", side_effect=scan), \
                        patch("mcagent.skills.diamond.monotonic", side_effect=lambda: now):
                    with self.assertRaisesRegex(Replan, rf"采钻已用完本轮 {budget} 秒预算"):
                        drive(MineDiamond(count=4), ex, state)
                landings = [tuple(map(floor, row["pos"])) for op, row in world.calls if op == "move_to"]
                self.assertEqual(landings, route[1:] if stairs == 40 else route[1:-1])

    def _blocked_stair_world(self, *, y=60, fill=0, hazard="cave_air"):
        blocks = {(x, by, z): "stone" for x in range(-3, 4)
                  for by in range(y - 3, y + 4) for z in range(-3, 4)}
        blocks[0, y, 0] = blocks[0, y + 1, 0] = "air"
        for dx, dz in ((1, 0), (0, 1), (-1, 0), (0, -1)):
            blocks[dx, y + 1, dz] = "air"  # The side is visible from the old tread.
            blocks[2 * dx, y + 1, 2 * dz] = hazard
        world = ProspectWorld(start=(0.5, y, 0.5), blocks=blocks, exposures={})
        world.st["is_day"] = True
        world.items["cobblestone"] = fill
        return world

    def test_open_descent_probes_only_through_first_dry_direction(self):
        y = -54
        origin, east, south = (0, y, 0), (1, y - 1, 0), (0, y - 1, 1)
        for east_face, expected in (("stone", [east]), ("cave_air", [east, south])):
            with self.subTest(east_face=east_face):
                world = self._blocked_stair_world(y=y, hazard="stone")
                world.blocks[2, y + 1, 0] = east_face
                ex, state = world.session()
                with (
                    patch.object(diamond, "monotonic", _Clock()),
                    patch.object(diamond, "_observe_excavation", wraps=diamond._observe_excavation) as probe,
                    patch.object(diamond, "column_touches_natural_cave",
                                 wraps=diamond.column_touches_natural_cave) as cave,
                ):
                    drive(MineDiamond(count=1)._down_step(
                        ex, state, origin, [origin], {(0, 0)}, (1, 0), lambda *_: None,
                    ), ex)
                self.assertEqual(tuple(map(floor, state.pos)), expected[-1])
                self.assertEqual([call.kwargs["landing"] for call in probe.call_args_list], expected)
                self.assertEqual([call.args[1] for call in cave.call_args_list], expected)

    def test_open_descent_resumes_probing_after_cave_breach(self):
        y = -54
        origin, east, south = (0, y, 0), (1, y - 1, 0), (0, y - 1, 1)
        world = self._blocked_stair_world(y=y, hazard="stone", fill=1)
        original_dig = world.dig

        def dig_and_open_cave(pos, **kwargs):
            result = original_dig(pos, **kwargs)
            if tuple(pos) == (1, y, 0):
                world.blocks[2, y, 0] = "cave_air"
                world.invalidate_block_cache((2, y, 0))
            return result

        ex, state = world.session()
        reasons = {}
        with (
            patch.object(diamond, "monotonic", _Clock()),
            patch.object(world, "dig", dig_and_open_cave),
            patch.object(diamond, "_observe_excavation", wraps=diamond._observe_excavation) as probe,
        ):
            steps = drive(MineDiamond(count=1)._down_step(
                ex, state, origin, [origin], {(0, 0)}, (1, 0), lambda *_: None, reasons=reasons,
            ), ex)
        self.assertEqual(tuple(map(floor, state.pos)), south)
        self.assertEqual(reasons, {"east": "cave_breach"})
        self.assertEqual([step["op"] for step in steps[:2]], ["dig", "place"])
        self.assertEqual(world.blocks[1, y, 0], "cobblestone")
        self.assertEqual([call.kwargs["landing"] for call in probe.call_args_list], [east, south])

    def test_open_descent_tries_deferred_cave_before_more_probes(self):
        y = -54
        origin, east, south = (0, y, 0), (1, y - 1, 0), (0, y - 1, 1)
        world = self._blocked_stair_world(y=y, hazard="stone", fill=1)
        world.blocks[east] = world.blocks[1, y, 0] = "air"
        world.blocks[2, y + 1, 0] = "cave_air"
        original_dig = world.dig

        def dig_and_open_cave(pos, **kwargs):
            result = original_dig(pos, **kwargs)
            if tuple(pos) == (0, y, 1):
                world.blocks[0, y, 2] = "cave_air"
                world.invalidate_block_cache((0, y, 2))
            return result

        ex, state = world.session()
        reasons = {}
        with (
            patch.object(diamond, "monotonic", _Clock()),
            patch.object(world, "dig", dig_and_open_cave),
            patch.object(diamond, "_observe_excavation", wraps=diamond._observe_excavation) as probe,
        ):
            drive(MineDiamond(count=1)._down_step(
                ex, state, origin, [origin], {(0, 0)}, (1, 0), lambda *_: None, reasons=reasons,
            ), ex)
        self.assertEqual(tuple(map(floor, state.pos)), east)
        self.assertEqual(reasons, {"south": "cave_breach"})
        # Revalidate the deferred cave fallback after the plug, without probing west or north.
        self.assertEqual([call.kwargs["landing"] for call in probe.call_args_list], [east, south, east])
        self.assertTrue(probe.call_args.kwargs["force"])

    def test_descent_clears_gravity_seam_in_only_supported_direction(self):
        y = -5
        origin, landing = (0, y, 0), (1, y - 1, 0)
        top, middle = (1, y + 1, 0), (1, y, 0)
        floor_cell, roof = (1, y - 2, 0), (1, y + 2, 0)
        for names in (("stone", "gravel", "stone"), ("gravel", "sand", "red_sand")):
            with self.subTest(names=names):
                world = self._blocked_stair_world(y=y, hazard="stone")
                world.blocks.update(zip((top, middle, landing), names))
                world.blocks[-1, y - 2, 0] = "gravel"
                world.blocks[-1, y - 3, 0] = "air"
                ex, state = world.session()
                reasons = {}
                drive(MineDiamond(count=1)._down_step(
                    ex, state, origin, [origin], {(0, 0), (0, 1), (0, -1)}, (-1, 0), lambda *_: None,
                    recover_water=False, reasons=reasons,
                ), ex)
                self.assertEqual(reasons, {"west": "support"})
                digs = [args for op, args in world.calls if op == "dig"]
                self.assertEqual([tuple(args["pos"]) for args in digs], [top, middle, landing])
                self.assertTrue(all(args["stance"] == origin and not args["collect"] for args in digs))
                self.assertEqual(tuple(map(floor, state.pos)), landing)
                self.assertEqual((world.blocks[floor_cell], world.blocks[roof]), ("stone", "stone"))

    def test_descent_does_not_open_gravity_seam_without_dry_stable_envelope(self):
        y = -5
        origin, middle = (0, y, 0), (1, y, 0)
        roof, floor_cell, face = (1, y + 2, 0), (1, y - 2, 0), (2, y, 0)
        for cell, name, fields, reason in (
            (roof, "gravel", {}, "roof"),
            (roof, "cave_air", {}, "roof"),
            (roof, "stone", {"properties": {"waterlogged": True}}, "roof"),
            (floor_cell, "gravel", {}, "support"),
            (face, "lava", {}, "face_fluid"),
            (middle, "bedrock", {}, "cut_not_solid:bedrock"),
            (middle, "gravel", {"diggable": False}, "cut_not_solid:gravel"),
        ):
            with self.subTest(cell=cell, name=name, fields=fields):
                world = self._blocked_stair_world(y=y, hazard="stone")
                world.blocks[middle] = "gravel"
                world.blocks[cell] = name
                get_block = world.get_block

                def observe(pos, **kwargs):
                    block = get_block(pos, **kwargs)
                    return {**block, **fields} if tuple(pos) == cell else block

                ex, state = world.session()
                reasons = {}
                with patch.object(world, "get_block", observe):
                    drive(MineDiamond(count=1)._down_step(
                        ex, state, origin, [origin], {(0, 0), (0, 1), (0, -1), (-1, 0)}, (1, 0),
                        lambda *_: None, recover_water=False, reasons=reasons,
                    ), ex)
                self.assertEqual(reasons["east"], reason)
                self.assertEqual(ex.acts, [])
                self.assertEqual(tuple(map(floor, state.pos)), origin)

    def test_descent_rechecks_gravity_seam_roof_even_after_last_gravel_is_cut(self):
        y = -5
        origin = (0, y, 0)
        top, middle, roof = (1, y + 1, 0), (1, y, 0), (1, y + 2, 0)
        world = self._blocked_stair_world(y=y, hazard="stone")
        world.blocks[top] = "gravel"
        ex, state = world.session()

        def change_roof():
            with closing(MineDiamond(count=1)._down_step(
                ex, state, origin, [origin], {(0, 0), (0, 1), (0, -1), (-1, 0)}, (1, 0),
                lambda *_, **__: None, recover_water=False,
            )) as flow:
                for step in flow:
                    yield step
                    if step["op"] == "dig":
                        world.blocks[roof] = "cave_air"
                        world.invalidate_block_cache(roof)

        steps = drive(change_roof(), ex)
        self.assertEqual([tuple(step["pos"]) for step in steps if step["op"] == "dig"], [top])
        self.assertEqual(tuple(map(floor, state.pos)), origin)
        self.assertEqual(world.blocks[middle], "stone")

    def test_surface_descent_clears_only_dry_ground_cover(self):
        y = 60
        feet = (0, y, 0)
        cover = (1, y, 0)
        landing = (1, y - 1, 0)
        for name, properties, diggable, rejection in (
            ("snow", {"layers": 1}, True, None),
            ("short_grass", {}, True, None),
            ("snow", {"layers": 3}, True, "cut_not_solid:snow"),
            ("snow", {"layers": 1, "waterlogged": "true"}, True, "cut_fluid"),
            ("short_grass", {}, False, "cut_not_solid:short_grass"),
            ("vine", {}, True, "cut_not_solid:vine"),
            ("glow_lichen", {}, True, "cut_not_solid:glow_lichen"),
            ("spruce_leaves", {}, True, "cut_not_solid:spruce_leaves"),
        ):
            with self.subTest(name=name, properties=properties, diggable=diggable):
                blocks = {(x, by, z): "grass_block" if by == y - 1 else "stone"
                          for x in range(-2, 3) for z in range(-2, 3) for by in range(y - 3, y)}
                for x, z in ((0, 1), (-1, 0), (0, -1)):
                    blocks[x, y - 1, z] = "bedrock"
                blocks.update({feet: "snow", cover: name})
                world = ProspectWorld(start=(0.5, y, 0.5), blocks=blocks, exposures={})
                world.st["is_day"] = True
                get_block = world.get_block

                def observe(pos, **kwargs):
                    block = get_block(pos, **kwargs)
                    if tuple(pos) == cover and block["name"] == name:
                        return {**block, "properties": properties, "diggable": diggable}
                    if tuple(pos) == feet and block["name"] == "snow":
                        return {**block, "properties": {"layers": 1}}
                    return block

                ex, state = world.session()
                steps = []

                def first_stair():
                    with closing(MineDiamond(count=1).run(ex, state)) as flow:
                        for step in flow:
                            steps.append(step)
                            yield step
                            if state.pos[1] < y:
                                return

                with patch.object(world, "get_block", observe):
                    if rejection is None:
                        drive(first_stair(), ex)
                        self.assertEqual([tuple(step["pos"]) for step in steps if step["op"] == "dig"],
                                         [cover, landing])
                        self.assertEqual(tuple(map(floor, state.pos)), landing)
                        self.assertNotIn(cover, world.blocks)
                        self.assertEqual(world.blocks[feet], "snow")
                    else:
                        with self.assertRaises(EnvBlocked):
                            drive(first_stair(), ex)
                        reasons = next(step["result"]["reasons"] for step in steps if step["op"] == "descent_blocked")
                        self.assertEqual(reasons["east"], rejection)
                        self.assertEqual(ex.acts, [])

    def test_descent_admits_only_dry_diggable_low_cover_above_top_cut(self):
        y = 66
        origin, landing, roof = (0, y, 0), (1, y - 1, 0), (1, y + 2, 0)
        for name, properties, diggable, allowed in (
            ("short_grass", {}, True, True),
            ("leaf_litter", {}, True, True),
            ("snow", {"layers": 1}, True, True),
            ("spruce_leaves", {}, True, False),
            ("water", {}, True, False),
            ("vine", {}, True, False),
            ("snow", {"layers": 3}, True, False),
            ("snow", {"layers": 1, "waterlogged": "true"}, True, False),
            ("short_grass", {}, False, False),
        ):
            with self.subTest(name=name, properties=properties, diggable=diggable):
                world = self._blocked_stair_world(y=y, hazard="stone")
                world.blocks[1, y + 1, 0] = "grass_block"
                world.blocks[roof] = name
                get_block = world.get_block

                def observe(pos, **kwargs):
                    block = get_block(pos, **kwargs)
                    if tuple(pos) == roof:
                        return {**block, "properties": properties, "diggable": diggable}
                    return block

                ex, state = world.session()
                with patch.object(world, "get_block", observe):
                    steps = drive(MineDiamond(count=1)._down_step(
                        ex, state, origin, [origin], {(0, 0)}, (1, 0), lambda *_: None,
                        directions=((1, 0),), recover_water=False,
                    ), ex)
                if allowed:
                    self.assertEqual([tuple(step["pos"]) for step in steps if step["op"] == "dig"],
                                     [(1, y + 1, 0), (1, y, 0), landing])
                    self.assertEqual(tuple(map(floor, state.pos)), landing)
                    self.assertEqual(world.blocks[roof], name)
                else:
                    reasons = next(step["result"]["reasons"] for step in steps if step["op"] == "descent_blocked")
                    self.assertEqual(reasons["east"], "roof")
                    self.assertEqual(ex.acts, [])

    def test_shallow_descent_fills_cave_face_before_first_cut(self):
        for hazard in ("air", "cave_air"):
            with self.subTest(hazard=hazard):
                world = self._blocked_stair_world(fill=32, hazard=hazard)
                ex, state = world.session()
                actions = []

                def first_stair():
                    with closing(MineDiamond(count=1).run(ex, state)) as flow:
                        for step in flow:
                            actions.append(step["op"])
                            yield step
                            if state.pos[1] < 60:
                                return

                drive(first_stair(), ex)
                self.assertEqual(actions[:2], ["descent_blocked", "place"])
                self.assertEqual(ex.acts, ["place", "dig", "dig", "move_to"])
                self.assertEqual(world.blocks[2, 61, 0], "cobblestone")
                self.assertEqual(tuple(map(floor, state.pos)), (1, 59, 0))

    def _fluid_stair_world(self, *, fill, fluid="water"):
        world = self._blocked_stair_world(y=49, fill=fill, hazard="stone")
        world.st["pos"][0] = 0.65
        for dx, dz in ((-1, 0), (0, -1), (0, 1)):
            for y in (47, 48, 49):
                world.blocks[dx, y, dz] = "bedrock"
        # The upper cut is wet as well as its faces. Level 0 sources must be
        # placed before the flowing water, even though the cut comes first in the scan.
        cuts_and_faces = {(1, 50, 0): 2, (2, 50, 0): 0, (1, 50, 1): 0, (1, 50, -1): 0}
        for cell in cuts_and_faces:
            world.blocks[cell] = fluid
        get_block = world.get_block

        def block_with_level(pos, *, use_cache=True):
            block = get_block(pos, use_cache=use_cache)
            if block["name"] == fluid:
                block["properties"] = {"level": cuts_and_faces[tuple(pos)]}
            return block

        world.get_block = block_with_level
        return world

    def test_water_sources_are_plugged_before_flow_and_descent(self):
        world = self._fluid_stair_world(fill=4)
        ex, state = world.session()

        def first_stair():
            with closing(MineDiamond(count=1).run(ex, state)) as flow:
                for step in flow:
                    yield step
                    if state.pos[1] < 49:
                        return

        steps = drive(first_stair(), ex)
        self.assertEqual(steps[0]["result"]["reasons"]["east"], "cut_fluid")
        self.assertEqual(ex.acts, ["place"] * 4 + ["dig"] * 3 + ["move_to"])
        plugged = [tuple(step["pos"]) for step in steps if step["op"] == "place"]
        self.assertEqual(set(plugged[:3]), {(2, 50, 0), (1, 50, 1), (1, 50, -1)})
        self.assertEqual(plugged[3], (1, 50, 0))
        self.assertTrue(all(world.blocks[cell] == "cobblestone" for cell in plugged[:3]))
        self.assertEqual(world.st["pos"], [1.5, 48.0, 0.5])

    def test_south_descent_scoops_water_and_reprobes_without_placing(self):
        origin, landing = (0, 49, 0), (0, 48, 1)
        source, flow = (0, 50, 1), (0, 49, 1)
        world = self._blocked_stair_world(y=49, fill=10, hazard="stone")
        world.items["bucket"] = 1
        world.blocks.update({source: "water", flow: "water"})
        get_block = world.get_block

        def observe(pos, **kwargs):
            block = get_block(pos, **kwargs)
            if block["name"] == "water":
                block["properties"] = {"level": "0" if tuple(pos) == source else 1}
            return block

        def collect(world, *, pos, item, **_):
            self.assertEqual((tuple(pos), item), (source, "bucket"))
            world.items["bucket"], world.items["water_bucket"] = 0, 1
            world.blocks[source] = world.blocks[flow] = "air"
            return {"target": pos, "gained": {"water_bucket": 1}, "used": {"bucket": 1}}

        world.get_block = observe
        world.queue("interact", collect)
        ex, state = world.session()
        steps = drive(MineDiamond(count=1)._down_step(
            ex, state, origin, [origin], {(0, 0)}, (0, 1), lambda *_: None,
            directions=((0, 1),), recover_water=False,
        ), ex)
        self.assertEqual(steps[0]["result"]["reasons"]["south"], "cut_fluid")
        self.assertEqual(ex.acts, ["interact", "dig", "move_to"])
        self.assertEqual((state.count("bucket"), state.count("water_bucket"), state.count("cobblestone")), (0, 1, 10))
        self.assertEqual(tuple(map(floor, state.pos)), landing)

    def test_descent_plugs_inflow_beside_shaft_even_with_no_face_patch_budget(self):
        world = self._fluid_stair_world(fill=10)
        origin, landing = (0, 49, 0), (1, 48, 0)
        source = (1, 50, 1)
        flows = ((1, 50, 0), (2, 50, 0))
        world.blocks[1, 50, -1] = "stone"
        get_block, place = world.get_block, world.place

        def observe(pos, **kwargs):
            block = get_block(pos, **kwargs)
            if block["name"] == "water":
                block["properties"] = {"level": 0 if tuple(pos) == source else 2}
            return block

        def place_and_drain(item, pos, **kwargs):
            receipt = place(item, pos, **kwargs)
            if tuple(pos) == source:
                for cell in flows:
                    world.blocks[cell] = "air"
                    world.invalidate_block_cache(cell)
            return receipt

        ex, state = world.session()
        with (patch.object(world, "get_block", observe), patch.object(world, "place", place_and_drain),
              patch.object(diamond, "_MAX_STAIR_PATCH", 0)):
            steps = drive(MineDiamond(count=1)._down_step(
                ex, state, origin, [origin], {(0, 0)}, (1, 0), lambda *_: None,
                directions=((1, 0),), recover_water=False,
                patch_air={source}, patch_guard=lambda _: True,
            ), ex)
        self.assertEqual(steps[0]["result"]["reasons"]["east"], "cut_fluid")
        self.assertEqual([tuple(step["pos"]) for step in steps if step["op"] == "place"], [source])
        self.assertEqual(world.blocks[source], "cobblestone")
        self.assertTrue(all(world.blocks[cell] == "air" for cell in flows))
        self.assertEqual(tuple(map(floor, state.pos)), landing)

    def test_descent_spends_fluid_budget_across_directions_even_on_unconfirmed_place(self):
        world = self._blocked_stair_world(fill=10, hazard="stone")
        east, west = (1, 61, 0), (-1, 61, 0)
        world.blocks[east] = world.blocks[west] = "water"
        world.queue("place", {"placed": "cobblestone"})
        ex, state = world.session()
        origin = (0, 60, 0)
        with patch.object(diamond, "_MAX_DESCENT_FLUID_PLUGS", 1):
            steps = drive(MineDiamond(count=1)._down_step(
                ex, state, origin, [origin], {(0, 0)}, (1, 0), lambda *_: None,
                directions=((1, 0), (-1, 0)), recover_water=False,
            ), ex)
        self.assertEqual([tuple(step["pos"]) for step in steps if step["op"] == "place"], [east])
        self.assertEqual([(step["result"]["landing"], step["result"]["why"], step["result"]["remaining"])
                          for step in steps if step["op"] == "plug_skip"],
                         [((1, 59, 0), "verify", 0), ((-1, 59, 0), "budget", 0)])
        self.assertEqual(ex.acts, ["place"])

    def test_descends_after_covering_lava_beyond_two_solid_blocks(self):
        world = self._blocked_stair_world(y=49, fill=1, hazard="stone")
        world.st["pos"][0] = 0.2
        world.blocks.update({(1, 49, 0): "air", (2, 49, 0): "air", (2, 48, 0): "lava"})
        ex, state = world.session()
        origin = (0, 49, 0)
        steps = drive(MineDiamond(count=1)._down_step(
            ex, state, origin, [origin], {(-1, 0), (0, -1), (0, 1)}, (1, 0),
            lambda *args, **kwargs: None,
        ), ex)
        self.assertEqual(steps[0]["result"]["reasons"]["east"], "face_fluid")
        self.assertEqual(ex.acts, ["place", "dig", "move_to"])
        self.assertEqual(world.blocks[2, 48, 0], "cobblestone")
        self.assertEqual(world.st["pos"], [1.5, 48.0, 0.5])

    def test_descent_preserves_shaft_without_fluid_isolation_or_plug_stock(self):
        for fill, fluid in ((4, "lava"), (0, "water")):
            with self.subTest(fluid=fluid):
                world = self._fluid_stair_world(fill=fill, fluid=fluid)
                ex, state = world.session()
                with self.assertRaises(EnvBlocked) as blocked:
                    drive(MineDiamond(count=1), ex, state)
                self.assertIn("保留现有井道待续挖", str(blocked.exception))
                self.assertEqual(ex.acts, [])
                self.assertEqual(world.blocks[1, 50, 0], fluid)

    def test_descent_patches_air_support_but_not_over_lava(self):
        for below in ("stone", "lava"):
            with self.subTest(below=below):
                world = self._blocked_stair_world(fill=32)
                world.st["pos"][0] = 0.73  # Clear view into the open column from the old tread.
                world.blocks[1, 59, 0] = world.blocks[1, 60, 0] = world.blocks[1, 58, 0] = "air"
                world.blocks[2, 61, 0] = "stone"
                world.blocks[1, 57, 0] = below
                world.blocks[0, 58, 1] = world.blocks[-1, 58, 0] = world.blocks[0, 58, -1] = "bedrock"
                ex, state = world.session()

                def first_stair():
                    with closing(MineDiamond(count=1).run(ex, state)) as flow:
                        for step in flow:
                            yield step
                            if state.pos[1] < 60:
                                return

                if below == "lava":
                    with self.assertRaises(EnvBlocked):
                        drive(first_stair(), ex)
                    self.assertEqual(ex.acts, [])
                    self.assertEqual(world.blocks[1, 58, 0], "air")
                else:
                    drive(first_stair(), ex)
                    self.assertEqual(ex.acts, ["place", "move_to"])
                    self.assertEqual(world.blocks[1, 58, 0], "cobblestone")

    def test_unconfirmed_water_plug_never_authorizes_a_dig(self):
        world = self._blocked_stair_world(fill=32, hazard="water")
        world.queue("place", *[{"placed": "cobblestone"}] * 4)  # The world stays unchanged.
        ex, state = world.session()
        with self.assertRaises(EnvBlocked):
            drive(MineDiamond(count=1), ex, state)
        self.assertEqual(ex.acts, ["place"] * 4)
        self.assertEqual(world.blocks[2, 61, 0], "water")

    def test_unfillable_shallow_stair_reasons_reach_step_log_and_environment_block(self):
        world = self._blocked_stair_world()
        ex, state = world.session()
        steps = []

        def trace():
            for step in MineDiamond(count=1).run(ex, state):
                steps.append(step)
                yield step

        with self.assertRaises(EnvBlocked) as blocked:
            drive(trace(), ex)

        reasons = {"east": "face_air", "south": "face_air", "west": "face_air", "north": "face_air"}
        self.assertEqual([step["result"] for step in steps if step["op"] == "descent_blocked"],
                         [{"y": 60, "reasons": reasons}])
        for direction, reason in reasons.items():
            self.assertIn(f"{direction}={reason}", blocked.exception.searched_volume)
        self.assertEqual(blocked.exception.wake_on, "cooldown")
        self.assertEqual(ex.acts, [])

    def test_surface_stall_on_farmland_and_missing_support_requests_relocation(self):
        y = 60
        world = self._blocked_stair_world(y=y, hazard="stone")
        world.blocks.pop((0, y + 2, 0))
        world.blocks.pop((0, y + 3, 0))
        world.blocks.update({
            (1, y - 1, 0): "farmland",
            (0, y - 2, 1): "lava",
            (-1, y - 1, 0): "lava",
            (0, y - 2, -1): "air",
        })
        ex, state = world.session()

        def no_dry_detour(*args, **kwargs):
            yield from ()

        with (patch.object(MineDiamond, "_detour_around_hollow", no_dry_detour),
              self.assertRaises(EnvBlocked) as blocked):
            drive(MineDiamond(count=1), ex, state)

        for veto in ("east=cut_not_solid:farmland", "south=support",
                     "west=cut_fluid", "north=landing_air"):
            self.assertIn(veto, blocked.exception.searched_volume)
        self.assertEqual(blocked.exception.wake_on, "chunk_moved")
        self.assertIsNone(memo_for(state).get_mine_shaft())
        self.assertEqual(ex.acts, [])

    def test_repeated_shallow_shaft_stall_cools_entry_and_starts_a_local_stair(self):
        entry, tip = (-3, 58, 0), (0, 55, 0)
        local, landing = (18, 60, 0), (19, 59, 0)
        world = self._blocked_stair_world(y=tip[1])
        world.blocks.update({(18, 59, 0): "stone", (19, 58, 0): "stone", landing: "stone"})
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_mine_shaft(entry, lowest_pos=tip)

        with patch.object(memo, "_clock", return_value=100.0) as clock:
            # A prior approach miss has expired; a descent stall still gets only 300 seconds.
            cool_shaft_entry(state, entry, dimension="overworld")
            clock.return_value = 401.0
            for wake in ("cooldown", "chunk_moved"):
                with self.assertRaises(EnvBlocked) as blocked:
                    drive(MineDiamond(count=1), ex, state)
                self.assertEqual(blocked.exception.wake_on, wake)
                self.assertEqual(shaft_entry_cooling(state, entry, dimension="overworld"),
                                 wake == "chunk_moved")
                clock.return_value += 31.0
            self.assertEqual(ex.acts, [])

            world.st["pos"] = [local[0] + 0.5, local[1], local[2] + 0.5]
            world.calls.clear()

            def open_first_stair():
                with closing(MineDiamond(count=1).run(ex, state)) as flow:
                    for step in flow:
                        yield step
                        if tuple(map(floor, state.pos)) == landing:
                            return

            drive(open_first_stair(), ex)
            self.assertEqual([tuple(row["pos"]) for op, row in world.calls if op == "dig"], [landing])
            self.assertEqual([tuple(map(floor, row["pos"])) for op, row in world.calls if op == "move_to"],
                             [landing])
            clock.return_value = 732.0
            self.assertFalse(shaft_entry_cooling(state, entry, dimension="overworld"))

    def test_shallow_stalls_share_a_chunk_across_new_entrances_two_blocks_apart(self):
        first, second, third = (0, 55, 0), (2, 39, 0), (9, 45, 0)
        world = self._blocked_stair_world(y=first[1])
        other = self._blocked_stair_world(y=second[1])
        world.blocks.update({(x + 2, y, z): name for (x, y, z), name in other.blocks.items()})
        for x, y, z in (first, second):
            world.blocks.update({
                (x + 2, y + 1, z): "stone", (x + 1, y + 1, z): "stone",
                (x + 2, y - 2, z): "bedrock", (x + 1, y - 2, z + 1): "bedrock",
                (x + 1, y - 2, z - 1): "bedrock",
            })
        world.blocks.update({(9, 44, 0): "stone", (10, 43, 0): "stone", (10, 44, 0): "stone"})
        ex, state = world.session()
        memo = memo_for(state)

        with (patch.object(memo, "_clock", return_value=100.0) as clock,
              patch.object(diamond, "monotonic", clock)):
            with self.assertRaises(EnvBlocked) as blocked:
                drive(MineDiamond(count=1), ex, state)
            self.assertEqual(blocked.exception.wake_on, "cooldown")
            self.assertFalse(shaft_entry_cooling(state, first, dimension="overworld"))

            world.st["pos"] = [second[0] + 0.5, second[1], 0.5]
            with self.assertRaises(EnvBlocked) as blocked:
                drive(MineDiamond(count=1), ex, state)
            self.assertEqual(tuple(map(floor, state.pos)), (3, 38, 0))
            self.assertEqual(blocked.exception.wake_on, "chunk_moved")
            self.assertTrue(shaft_entry_cooling(state, first, dimension="overworld"))
            self.assertTrue(shaft_entry_cooling(state, second, dimension="overworld"))

            world.st["pos"] = [third[0] + 0.5, third[1], 0.5]
            world.calls.clear()
            with self.assertRaises(EnvBlocked) as blocked:
                drive(MineDiamond(count=1), ex, state)
            self.assertEqual(blocked.exception.wake_on, "chunk_moved")
            self.assertFalse(any(op in ("dig", "move_to") for op, _ in world.calls))
            clock.return_value = 400.0
            self.assertFalse(shaft_entry_cooling(state, second, dimension="overworld"))

            def resume_after_cooldown():
                with closing(MineDiamond(count=1).run(ex, state)) as flow:
                    for step in flow:
                        yield step
                        if step["op"] == "move_to":
                            return

            drive(resume_after_cooldown(), ex)
            self.assertEqual(tuple(map(floor, state.pos)), (10, 44, 0))

    def test_new_shallow_stair_prefers_confirmed_radar_diamond_bearing(self):
        ore = (20, 10, 45)
        for depleted, expected in ((False, (20, 54, 1)), (True, (21, 54, 0))):
            with self.subTest(depleted=depleted):
                world = self._blocked_stair_world(y=36)
                world.blocks.update({
                    ore: "diamond_ore", (20, 54, 0): "stone",
                    (21, 53, 0): "stone", (21, 54, 0): "stone",
                    (20, 53, 1): "stone", (20, 54, 1): "stone",
                })
                scan = world.find_blocks

                def find_blocks(types=None, radius=16, **kwargs):
                    if radius == 128 and set(types or ()) == DIAMOND_ORES:
                        return {"blocks": [{"name": "diamond_ore", "pos": list(ore)}]}
                    return scan(types=types, radius=radius, **kwargs)

                ex, state = world.session()
                with patch.object(world, "find_blocks", side_effect=find_blocks):
                    with self.assertRaises(EnvBlocked):
                        drive(MineDiamond(count=1), ex, state)
                if depleted:
                    memo_for(state).mark_depleted(ore, category="diamond_ore")
                world.st["pos"] = [20.5, 55, 0.5]

                def first_landing():
                    with closing(MineDiamond(count=1).run(ex, state)) as flow:
                        for step in flow:
                            yield step
                            if step["op"] == "move_to":
                                return

                drive(first_landing(), ex)
                self.assertEqual(tuple(map(floor, state.pos)), expected)

    def test_first_stall_after_following_shaft_cools_entry_for_five_minutes(self):
        world = self._blocked_stair_world(y=27)
        route = [(x, 27 - x, 0) for x in range(-9, 1)]
        entry, tip = route[0], route[-1]
        for x, y, z in route:
            world.blocks[x, y - 1, z] = "stone"
            for dy in (0, 1, 2):
                world.blocks[x, y + dy, z] = "air"
        world.st["pos"] = [entry[0] + 0.5, entry[1], 0.5]
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_mine_shaft(entry, lowest_pos=tip, route=route)

        with patch.object(memo, "_clock", return_value=100.0) as clock:
            with self.assertRaises(EnvBlocked) as blocked:
                drive(MineDiamond(count=1), ex, state)
            self.assertEqual(tuple(map(floor, state.pos)), tip)
            self.assertEqual(blocked.exception.wake_on, "chunk_moved")
            self.assertIn("井口已冷却", str(blocked.exception))
            clock.return_value = 399.0
            self.assertTrue(shaft_entry_cooling(state, entry, dimension="overworld"))
            clock.return_value = 401.0
            self.assertFalse(shaft_entry_cooling(state, entry, dimension="overworld"))

    def test_shallow_stall_count_survives_an_intervening_replan_away_from_tip(self):
        entry, tip = (-3, 30, 0), (0, 27, 0)
        world = self._blocked_stair_world(y=tip[1])
        world.blocks[5, 26, 0] = "stone"
        ex, state = world.session()
        memo_for(state).set_mine_shaft(entry, lowest_pos=tip)

        with self.assertRaises(EnvBlocked) as first:
            drive(MineDiamond(count=1), ex, state)
        self.assertEqual(first.exception.wake_on, "cooldown")
        self.assertFalse(shaft_entry_cooling(state, entry, dimension="overworld"))

        world.st["pos"] = [5.5, 27.0, 0.5]
        del world.items[IRON]
        with self.assertRaisesRegex(Replan, "开采暴露钻矿前请补有耐久"):
            drive(MineDiamond(count=1), ex, state)

        world.st["pos"] = [0.5, 27.0, 0.5]
        world.items[IRON] = 1
        with self.assertRaises(EnvBlocked) as second:
            drive(MineDiamond(count=1), ex, state)
        self.assertEqual(second.exception.wake_on, "chunk_moved")
        self.assertTrue(shaft_entry_cooling(state, entry, dimension="overworld"))

    def test_shallow_stall_cools_same_shaft_even_after_another_lower_tread(self):
        entry, tip, lower = (-3, 58, 0), (0, 55, 0), (1, 54, 0)
        world = self._blocked_stair_world(y=tip[1])
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_mine_shaft(entry, lowest_pos=tip)

        with self.assertRaises(EnvBlocked):
            drive(MineDiamond(count=1), ex, state)

        # Open one more dry tread, then block every further descent from it.
        for pos, name in {
            (2, 56, 0): "stone", (1, 56, 0): "stone",
            (2, 53, 0): "bedrock", (1, 53, 1): "bedrock", (1, 53, -1): "bedrock",
        }.items():
            world.blocks[pos] = name
            world.invalidate_block_cache(pos)
        with self.assertRaises(EnvBlocked) as blocked:
            drive(MineDiamond(count=1), ex, state)
        self.assertEqual(memo.get_mine_shaft()["lowest_y"], lower[1])
        self.assertEqual(blocked.exception.wake_on, "chunk_moved")
        self.assertTrue(shaft_entry_cooling(state, entry, dimension="overworld"))

    def test_first_stall_is_counted_when_this_attempt_opens_the_shaft(self):
        entry, landing = (0, 55, 0), (1, 54, 0)
        world = self._blocked_stair_world(y=entry[1])
        world.blocks.update({
            (2, 56, 0): "stone", (1, 56, 0): "stone",
            (2, 53, 0): "bedrock", (1, 53, 1): "bedrock", (1, 53, -1): "bedrock",
        })
        ex, state = world.session()
        memo = memo_for(state)

        with self.assertRaises(EnvBlocked) as first:
            drive(MineDiamond(count=1), ex, state)
        self.assertEqual(first.exception.wake_on, "cooldown")
        self.assertEqual(saved_shaft_route(memo.get_mine_shaft()), [entry, landing])
        self.assertFalse(shaft_entry_cooling(state, entry, dimension="overworld"))

        with self.assertRaises(EnvBlocked) as second:
            drive(MineDiamond(count=1), ex, state)
        self.assertEqual(second.exception.wake_on, "chunk_moved")
        self.assertTrue(shaft_entry_cooling(state, entry, dimension="overworld"))

    def test_shallow_shaft_crosses_two_open_treads_and_resumes_from_recorded_tip(self):
        entry = (0, 40, 0)
        treads = [(0, 40, 1), (0, 40, 2)]
        tip, lower = (0, 39, 3), (0, 38, 4)
        blocks = {(x, y, z): "bedrock" for x in range(-2, 3) for y in range(36, 44) for z in range(-2, 7)}
        for x, y, z in [entry, *treads]:
            blocks[x, y - 1, z] = "stone"
            blocks[x, y, z] = blocks[x, y + 1, z] = "air"
            blocks[x, y + 2, z] = "stone"
        blocks[1, 40, 1] = "cave_air"  # Old enclosed detour declines the first tread.
        blocks.update({(0, y, 3): "stone" for y in range(38, 43)})
        world = ProspectWorld(start=(0.5, 40, 0.5), blocks=blocks, exposures={})
        ex, state = world.session()

        with self.assertRaises(EnvBlocked) as stopped:
            drive(MineDiamond(count=1), ex, state)
        self.assertEqual(stopped.exception.wake_on, "cooldown")
        moves = [tuple(map(floor, row["pos"])) for op, row in world.calls if op == "move_to"]
        self.assertEqual(moves, [*treads, tip])
        self.assertTrue(any([tuple(map(floor, pos)) for pos in trail] == [entry, *treads, tip]
                            for trail in recorded_mine_waypoints(state)))
        self.assertEqual(saved_shaft_route(memo_for(state).get_mine_shaft()), [entry, *treads, tip])

        world.st["pos"] = [0.5, 40.0, 0.5]
        world.calls.clear()
        for y in range(37, 42):
            world.blocks[0, y, 4] = "stone"
            world.invalidate_block_cache((0, y, 4))
        with self.assertRaises(EnvBlocked):
            drive(MineDiamond(count=1), ex, state)
        moves = [tuple(map(floor, row["pos"])) for op, row in world.calls if op == "move_to"]
        self.assertIn(tip, moves[:-1])
        self.assertEqual(moves[-1], lower)

    def test_brake_redirect_crosses_dry_lateral_treads_before_cutting_stairs(self):
        start = (0.5, 40, 0.5)
        blocks = {(x, y, z): "bedrock" for x in range(-3, 4) for y in range(37, 44) for z in range(-2, 5)}
        for x, z in ((0, 0), (0, 1), (0, 2)):
            blocks[x, 39, z] = blocks[x, 42, z] = "stone"
            blocks[x, 40, z] = blocks[x, 41, z] = "air"
        for x, z in ((1, 0), (0, 3)):
            for y in range(38, 43):
                blocks[x, y, z] = "stone"
        world = ProspectWorld(start=start, blocks=blocks, exposures={})
        ex, state = world.session()
        record_mine_trail(state, [(-1.5, 42, 0.5), (-0.5, 41, 0.5), start],
                          scope=state.world_scope(), dry_descent=True, surface_entry=True)
        skill = MineDiamond(count=1)
        skill.shaft_redirect = 3
        with self.assertRaises(EnvBlocked):
            drive(skill, ex, state)
        moves = [tuple(map(floor, row["pos"])) for op, row in world.calls if op == "move_to"]
        self.assertEqual(moves[:3], [(0, 40, 1), (0, 40, 2), (0, 39, 3)])

    def test_redirect_mines_a_level_branch_when_no_stair_is_safe(self):
        for y in (-13, 0, 1):
            with self.subTest(y=y):
                start, rib, ore = (0.5, y, 0.5), (0, y, 1), (1, y + 1, 1)
                blocks = {(x, by, z): "deepslate" for x in range(-3, 4)
                          for by in range(y - 2, y + 4) for z in range(-3, 5)}
                blocks.update({(0, y, 0): "air", (0, y + 1, 0): "air",
                               (0, y, -1): "water", (1, y, 0): "water",
                               ore: "deepslate_diamond_ore"})
                world = ProspectWorld(start=start, blocks=blocks, exposures={rib: (ore,)})
                ex, state = world.session()
                record_mine_trail(state, [(0.5, y + 3, 1.5), (-0.5, y + 2, 1.5),
                                          (-0.5, y + 1, 0.5), start],
                                  scope=state.world_scope(), dry_descent=True, surface_entry=True)
                skill = MineDiamond(count=1)
                skill.shaft_redirect = 3

                if y > 0:
                    with self.assertRaises(EnvBlocked):
                        drive(skill, ex, state)
                    self.assertEqual(state.count("diamond"), 0)
                    continue

                steps = drive(skill, ex, state)

                vetoes = next(row["result"]["reasons"] for row in steps if row["op"] == "descent_blocked")
                self.assertEqual(set(vetoes), {"north", "east", "south", "west"})
                moves = [tuple(map(floor, row["pos"])) for row in steps if row["op"] == "move_to"]
                self.assertIn(rib, moves)
                self.assertTrue(all(pos[1] == y for pos in moves))
                self.assertEqual(state.count("diamond"), 1)

    def _descent_rpc_fixture(self):
        clock, gateway = _Clock(), _MiningGateway()
        origin, landing, side = (15, 70, 8), (16, 69, 8), (17, 71, 8)
        gateway.position = [15.5, 70.0, 8.5]
        gateway.motion["on_ground"] = True
        gateway.blocks.update({(14, 69, 8): "stone", (15, 69, 8): "stone",
                               (16, 68, 8): "stone", (16, 71, 8): "stone", side: "oak_slab"})
        gateway.properties[side] = {"waterlogged": False}
        pick = {"name": IRON, "count": 1, "slot": 0, "durability": [50, 250]}
        inventory_reads = []

        def call(route, body, method, timeout):
            if route == "inventory":
                inventory_reads.append((gateway.sections.copy(), gateway.reads.copy()))
                return {"items": [pick], "held": pick}
            result = gateway(route, body, method, timeout)
            if route == "dig":
                result["tool"] = IRON  # This fixture's inventory exposes only an iron pick.
            return result

        client = Client(Config("http://example.invalid", "", "", max_rps=100000,
                               block_cache_ttl_s=15), log=lambda _: None)
        self.addCleanup(client.session.close)
        client._call = call
        client.terrain_view = type(client.terrain_view)(client, clock=clock)
        state = State()
        state.set_status(client.status())
        ex = CountingExecutor(client, state)
        flow = MineDiamond()._down_step(
            ex, state, origin, [origin], {(14, 8), (15, 7), (15, 9)}, (1, 0),
            lambda *args, **kwargs: None, recover_water=False,
        )
        return gateway, clock, ex, flow, landing, side, inventory_reads

    def test_descent_reuses_candidate_rpc_reads_until_first_dig(self):
        for section_unavailable in (False, True):
            with self.subTest(section_unavailable=section_unavailable):
                world, clock, ex, flow, landing, side, inventory = self._descent_rpc_fixture()
                section = tuple(axis // 16 for axis in landing)
                if section_unavailable:
                    world.section_errors[section] = ApiError("not_loaded", "section unavailable")
                with patch("mcagent.skills.diamond.monotonic", clock), closing(flow):
                    first = next(flow)
                    self.assertEqual((first["op"], tuple(first["pos"])), ("dig", (16, 71, 8)))
                    sections, blocks = inventory[0]  # Before the tool budget and first cut.
                    self.assertEqual(sections[section], 1)
                    self.assertEqual(blocks[side], 1)

                    # The dig exposes water in a face that was dry at selection.
                    world.properties[side]["waterlogged"] = True
                    ex.client.invalidate_block_cache(side, radius=0)
                    remaining = drive(flow, ex)
                    self.assertEqual([step["op"] for step in remaining], ["descent_blocked"])
                    self.assertIn("east", remaining[0]["result"]["reasons"])
                    self.assertGreater(world.sections[section], sections[section])
                    self.assertGreater(world.reads[side], blocks[side])
                    self.assertEqual(ex.acts, ["dig"])

    def test_descent_rechecks_waterlogged_face_after_action_or_expiry(self):
        original_cut = MineDiamond._cut_descent
        for invalidation in ("place", "dig", "expiry", "moved"):
            with self.subTest(invalidation=invalidation):
                world, clock, ex, flow, landing, side, inventory = self._descent_rpc_fixture()
                section = tuple(axis // 16 for axis in landing)
                edit = (13, 70, 8)  # Does not invalidate the cached face in the landing section.
                if invalidation == "dig":
                    world.blocks[edit] = "stone"

                def before_cut(skill, *args, **kwargs):
                    if invalidation == "place":
                        yield rec("place", ex.place("stone", pos=edit))
                    elif invalidation == "dig":
                        yield rec("dig", ex.dig(edit, collect=False))
                    elif invalidation == "expiry":
                        clock.advance(1.1)
                    else:
                        world.position[0] -= 1
                    world.properties[side]["waterlogged"] = True
                    world.sections.clear()
                    world.reads.clear()
                    inventory.clear()  # Executor may read inventory for the injected action.
                    return (yield from original_cut(skill, *args, **kwargs))

                with patch("mcagent.skills.diamond.monotonic", clock), \
                        patch.object(MineDiamond, "_cut_descent", before_cut):
                    drive(flow, ex)
                self.assertEqual(ex.acts, [invalidation] if invalidation in ("place", "dig") else [])
                self.assertFalse(inventory, "unsafe cut reached the tool budget")
                if invalidation != "moved":
                    self.assertEqual(world.sections[section], 1)
                    self.assertEqual(world.reads[side], 1)

    def test_descent_turns_toward_observed_diamond_instead_of_following_old_heading(self):
        ore = (-1, -20, -2)
        blocks = {(x, y, z): "deepslate" for x in range(-8, 10)
                  for y in range(-24, -9) for z in range(-10, 5)}
        blocks[(0, -12, 0)] = blocks[(0, -11, 0)] = "air"
        blocks[ore] = "deepslate_diamond_ore"
        blocks[(-1, -21, -2)] = "air"  # One opening exposes the ore without a natural cave.
        world = ProspectWorld(start=(0.5, -12, 0.5), blocks=blocks, exposures={})
        world.picks[IRON] = 35
        world.exposed.append(ore)
        ex, state = world.session()

        steps = drive(MineDiamond(count=1), ex, state)

        landings = [tuple(map(floor, row["pos"])) for row in steps if row["op"] == "move_to"]
        self.assertEqual(landings[0], (0, -13, -1))
        self.assertEqual(state.count("diamond"), 1)
        self.assertNotIn(ore, world.blocks)

    @staticmethod
    def _first_shaft_landing(world, *, ores=()):
        ex, state = world.session()
        for ore in ores:
            memo_for(state).record_seen("diamond_ore", "deepslate_diamond_ore", ore)
        skill = MineDiamond(count=4)
        landings = []
        try:
            for _ in range(40):
                if skill.step(ex, state):
                    break
                last = skill.last or {}
                if last.get("op") == "move_to":
                    landings.append(tuple(map(floor, last["pos"])))
                    break
        except (EnvBlocked, Replan):
            pass
        finally:
            skill.abort()
        return landings

    def test_first_shaft_step_follows_a_remembered_ore_column_not_the_default_heading(self):
        # A shaft drifts ~1 格 per 2 levels, and the radar never reaches a remembered ore
        # 80 格 below the surface (64 格 3D). The fresh-shaft bearing has to.
        blocks = {(x, y, z): "stone" for x in range(-6, 7) for y in range(54, 64) for z in range(-8, 8)}
        world = ProspectWorld(start=(0.5, 64.0, 0.5), blocks=blocks, exposures={})
        self.assertEqual(self._first_shaft_landing(world, ores=[(0, -16, -10)]), [(0, 63, -1)])

    def test_every_unconfirmed_cut_is_a_stance_sync_stall_not_a_shallow_one(self):
        # API §4.2: dig_unconfirmed means the server did not accept the break (position out of
        # sync), not that the rock cannot be cut. Four such vetoes must not be reported as a
        # shallow/terrain stall that cools the shaft, and the retry must be short.
        class UnconfirmedWorld(DiamondWorld):
            def dig(self, pos, collect=True, *, tool=None, stop_on=None):
                raise ApiError("dig_unconfirmed", "server did not confirm breaking stone")

        blocks = {(x, y, z): "stone" for x in range(-4, 5) for y in range(50, 67) for z in range(-4, 5)}
        blocks[(0, 63, 0)] = blocks[(0, 64, 0)] = "air"
        world = UnconfirmedWorld(items={IRON: 1}, blocks=blocks, picks={IRON: 250}, held=IRON)
        world.st["pos"] = [0.5, 63.0, 0.5]
        ex, state = world.session()

        with self.assertRaises(EnvBlocked) as caught:
            drive(MineDiamond(count=4), ex, state)

        self.assertEqual(caught.exception.missing_predicate, "dig_stance_sync")
        self.assertEqual(caught.exception.wake_on, "cooldown")
        self.assertAlmostEqual(caught.exception.retry_after_s, diamond._DIG_UNCONFIRMED_RETRY_S)
        self.assertGreaterEqual(ex.acts.count("dig"), 6, ex.acts)

    def test_first_shaft_step_still_heads_east_without_a_remembered_ore(self):
        blocks = {(x, y, z): "stone" for x in range(-6, 7) for y in range(54, 64) for z in range(-8, 8)}
        world = ProspectWorld(start=(0.5, 64.0, 0.5), blocks=blocks, exposures={})
        self.assertEqual(self._first_shaft_landing(world), [(1, 63, 0)])

    def test_descent_does_not_use_a_known_diamond_as_stair_support(self):
        ore = (1, -22, 0)
        blocks = {(x, y, z): "deepslate" for x in range(-3, 5)
                  for y in range(-25, -16) for z in range(-3, 4)}
        blocks[(0, -20, 0)] = blocks[(0, -19, 0)] = "air"
        blocks[ore], blocks[(2, -22, 0)] = "deepslate_diamond_ore", "water"
        world = ProspectWorld(start=(0.5, -20, 0.5), blocks=blocks, exposures={})
        world.exposed.append(ore)
        ex, state = world.session()
        skill = MineDiamond(count=1)
        self.addCleanup(skill.abort)

        for _ in range(4):
            self.assertFalse(skill.step(ex, state))
        self.assertEqual(skill.last["op"], "move_to")
        self.assertEqual(tuple(map(floor, skill.last["pos"])), (0, -21, 1))
        self.assertEqual(world.blocks[ore], "deepslate_diamond_ore")

    def test_midlevel_observed_diamond_opens_a_level_branch_before_descending(self):
        start, ore = (0.5, -20, 0.5), (0, -19, -9)  # Six treads plus at most two sightline cuts.
        blocks = {(x, y, z): "deepslate" for x in range(-2, 5)
                  for y in range(-26, -16) for z in range(-15, 3)}
        blocks[(0, -20, 0)] = blocks[(0, -19, 0)] = "air"
        blocks[ore] = "deepslate_diamond_ore"
        blocks[(1, -19, -9)] = "air"
        world = ProspectWorld(start=start, blocks=blocks, exposures={})
        world.exposed.append(ore)
        ex, state = world.session()

        steps = drive(MineDiamond(count=1), ex, state)

        landings = [tuple(map(floor, row["pos"])) for row in steps if row["op"] == "move_to"]
        self.assertEqual(landings[0], (0, -20, -1))
        self.assertTrue(all(y == -20 for _, y, _ in landings), landings)
        self.assertEqual(state.count("diamond"), 1)

    def test_known_ore_approach_stops_without_wear_for_horizontal_or_downhill_route(self):
        origin = (0, -20, 0)
        for ore in ((0, -19, -12), (0, -26, -2)):
            with self.subTest(ore=ore):
                blocks = {(x, y, z): "deepslate" for x in range(-2, 5)
                          for y in range(-28, -16) for z in range(-14, 3)}
                blocks[origin] = blocks[(0, -19, 0)] = "air"
                blocks[ore] = "deepslate_diamond_ore"
                world = ProspectWorld(start=(0.5, -20, 0.5), blocks=blocks, exposures={})
                world.exposed.append(ore)
                world.picks[IRON] = 10
                ex, state = world.session()

                with self.assertRaises(MiningToolUnavailable):
                    drive(MineDiamond(count=1), ex, state)

                self.assertEqual(ex.acts, [])
                self.assertEqual(world.picks[IRON], 10)
                self.assertEqual([entry.pos for entry in memo_for(state).query("diamond_ore_known")], [ore])

    def test_deferred_ore_requires_replacement_even_above_generic_pick_threshold(self):
        ore = (0, -19, -12)
        world = ProspectWorld(start=(0.5, -20, 0.5), blocks={
            (0, -21, 0): "deepslate", ore: "deepslate_diamond_ore",
        }, exposures={})
        world.exposed.append(ore)
        world.picks[IRON] = 20
        world.items.update(iron_ingot=3, stick=2)
        ex, state = world.session()
        with self.assertRaises(MiningToolUnavailable):
            drive(MineDiamond(count=1), ex, state)
        self.assertFalse(MineDiamond(count=1).can_start(state))
        self.assertTrue(make("craft_iron_gear", {"item": IRON}).can_start(state))

        world.picks[IRON] = 26  # Exactly the estimated budget for 12 horizontal blocks.
        state.set_inventory(world.inventory())
        self.assertTrue(MineDiamond(count=1).can_start(state))

    def test_stone_pick_budget_resumes_deferred_diamond_without_new_iron_pick(self):
        origin, ore = (0, -20, 0), (0, -19, -9)
        blocks = {(x, y, z): "deepslate" for x in range(-2, 5)
                  for y in range(-26, -16) for z in range(-15, 3)}
        blocks[origin] = blocks[(0, -19, 0)] = "air"
        blocks[ore] = "deepslate_diamond_ore"
        world = ProspectWorld(start=(0.5, -20, 0.5), blocks=blocks, exposures={})
        world.exposed.append(ore)
        world.picks[IRON] = 17  # Enough for dispatch, not the saved 20-use approach.
        ex, state = world.session()

        with self.assertRaises(MiningToolUnavailable):
            drive(MineDiamond(count=1), ex, state)
        self.assertFalse(MineDiamond(count=1).can_start(state))

        world.items[STONE] = 1
        world.picks[STONE] = 63
        state.set_inventory(world.inventory())
        self.assertTrue(MineDiamond(count=1).can_start(state))
        steps = drive(MineDiamond(count=1), ex, state)

        self.assertEqual(state.count("diamond"), 1)
        digs = [(tuple(row["pos"]), row["result"]["tool"]) for row in steps if row["op"] == "dig"]
        self.assertEqual(digs[0][1], STONE)
        self.assertEqual(digs[-1], (ore, IRON))
        self.assertFalse(any(op == "craft" for op, _ in world.calls))

    def test_worn_iron_pick_recovers_deferred_diamond_with_stone_pick(self):
        origin, ore = (0, -20, 0), (0, -19, -9)
        for wear in (3, 5):
            with self.subTest(wear=wear):
                blocks = {(x, y, z): "deepslate" for x in range(-2, 5)
                          for y in range(-26, -16) for z in range(-15, 3)}
                blocks.update({origin: "air", (0, -19, 0): "air", ore: "deepslate_diamond_ore",
                               (1, -19, -9): "air"})
                world = ProspectWorld(start=(0.5, -20, 0.5), blocks=blocks, exposures={})
                world.items[STONE] = 1
                world.picks.update({IRON: wear, STONE: 63})
                ex, state = world.session()
                memo = memo_for(state)
                memo.record_seen("diamond_ore_known", "deepslate_diamond_ore", ore, tag="pick_uses:20")
                skill = MineDiamond(count=1)

                self.assertTrue(diamond.diamond_mining_supplied(state, 1, "overworld"))
                self.assertTrue(check_item_expr(state, "@diamond_pick_ready:1>=1"))
                self.assertTrue(skill.can_start(state))
                steps = drive(skill, ex, state)

                self.assertEqual(state.count("diamond"), 1)
                digs = [(tuple(row["pos"]), row["result"]["tool"]) for row in steps if row["op"] == "dig"]
                self.assertEqual(digs[-1], (ore, IRON))
                self.assertTrue(digs[:-1])
                self.assertEqual({tool for _, tool in digs[:-1]}, {STONE})
                self.assertEqual(world.picks[IRON], wear - 1)
                self.assertFalse(any(op == "craft" for op, _ in world.calls))

    def test_worn_iron_pick_recovery_gate_requires_eligible_ore_and_budget(self):
        skill = MineDiamond(count=1)
        ore = (0, -19, -9)
        for case, wear, stone, category, target, dimension, tag, expected in (
            ("no ore", 5, 63, None, ore, "overworld", None, False),
            ("too little iron", 2, 63, "diamond_ore_known", ore, "overworld", "pick_uses:20", False),
            ("too little total", 5, 14, "diamond_ore_known", ore, "overworld", "pick_uses:20", False),
            ("exact total", 5, 15, "diamond_ore_known", ore, "overworld", "pick_uses:20", True),
            ("saved budget", 5, 63, "diamond_ore_known", ore, "overworld", "pick_uses:69", False),
            ("other dimension", 5, 63, "diamond_ore_known", ore, "the_nether", "pick_uses:20", False),
            ("out of range", 5, 63, "diamond_ore_known", (0, -19, -25), "overworld", None, False),
            ("blocked", 5, 63, "diamond_ore_known", ore, "overworld", None, False),
            ("untagged", 5, 63, "diamond_ore_known", ore, "overworld", None, True),
            ("observed ore", 5, 63, "diamond_ore", ore, "overworld", None, True),
        ):
            with self.subTest(case=case):
                world = ProspectWorld(start=(0.5, -20, 0.5), blocks={}, exposures={})
                world.items[STONE] = 1
                world.picks.update({IRON: wear, STONE: stone})
                _, state = world.session()
                memo = memo_for(state)
                if category is not None:
                    memo.record_seen(category, "deepslate_diamond_ore", target, dimension=dimension, tag=tag)
                if case == "blocked":
                    memo.mark_unreachable(ore, category="diamond_ore", error_code="path_not_found")
                self.assertEqual(skill.can_start(state), expected)

    def test_worn_iron_pick_does_not_prospect_after_a_deferred_diamond_disappears(self):
        ore = (0, -19, -9)
        world = ProspectWorld(start=(0.5, -20, 0.5), blocks={(0, -21, 0): "deepslate"}, exposures={})
        world.items[STONE] = 1
        world.picks.update({IRON: 5, STONE: 63})
        ex, state = world.session()
        memo_for(state).record_seen("diamond_ore_known", "deepslate_diamond_ore", ore, tag="pick_uses:20")
        skill = MineDiamond(count=1)

        self.assertTrue(skill.can_start(state))
        with self.assertRaisesRegex(Replan, "矿.*消失"):
            drive(skill, ex, state)
        self.assertFalse(any(op in ("dig", "move_to") for op in ex.acts))
        self.assertFalse(MineDiamond(count=1).can_start(state))

    def test_guided_cut_rechecks_reserve_after_first_dig(self):
        for ore in ((0, -19, -6), (0, -25, -2)):
            with self.subTest(ore=ore):
                blocks = {(x, y, z): "deepslate" for x in range(-3, 4)
                          for y in range(-27, -16) for z in range(-8, 4)}
                blocks[(0, -20, 0)] = blocks[(0, -19, 0)] = "air"
                blocks[ore] = "deepslate_diamond_ore"
                world = ProspectWorld(start=(0.5, -20, 0.5), blocks=blocks, exposures={})
                world.exposed.append(ore)
                ex, state = world.session()
                skill = MineDiamond(count=1)
                self.addCleanup(skill.abort)
                self.assertFalse(skill.step(ex, state))
                self.assertEqual(skill.last["op"], "dig")
                world.picks[IRON] = 2
                world.items[STONE] = 1
                world.picks[STONE] = 63

                with self.assertRaises(MiningToolUnavailable):
                    drive(skill, ex, state)
                self.assertEqual(ex.acts, ["dig"])
                self.assertEqual(world.picks[IRON], 2)
                self.assertEqual([entry.pos for entry in memo_for(state).query("diamond_ore_known")], [ore])

    def test_night_pause_returns_to_known_ore_via_old_stairs_in_daylight(self):
        route = [(0, -18, 2), (0, -19, 1), (0, -20, 0)]
        origin, ore = route[-1], (0, -19, -5)
        blocks = {(x, y, z): "deepslate" for x in range(-3, 4)
                  for y in range(-24, -14) for z in range(-8, 5)}
        for x, y, z in route:
            for dy in range(2 if (x, y, z) == route[0] else 3):
                blocks[(x, y + dy, z)] = "air"
        blocks[ore] = "deepslate_diamond_ore"
        world = ProspectWorld(start=(0.5, -20, 0.5), blocks=blocks, exposures={})
        world.exposed.append(ore)
        world.st.update(is_day=False, time_of_day=15000)
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_mine_shaft(route[0], lowest_pos=origin, heading=(0, -1), route=route)
        skill = MineDiamond(count=1)
        self.addCleanup(skill.abort)
        self.assertFalse(skill.step(ex, state))
        self.assertEqual(skill.last["op"], "dig")
        # C-1554: >8 blocks no longer pauses night work; an in-range unproven foe still does.
        world.st["nearest_hostile"] = {"name": "zombie", "dist": 7.0}

        with self.assertRaises(EnvBlocked) as paused:
            drive(skill, ex, state)
        self.assertEqual(paused.exception.wake_on, "day")
        self.assertIn(str(ore), str(paused.exception))
        self.assertEqual(ex.acts, ["dig"])
        self.assertEqual([entry.pos for entry in memo.query("diamond_ore_known")], [ore])

        # Simulate retreat: no scan at the old stance will report the deferred ore.
        world.exposed.clear()
        world.st.update(pos=[0.5, -18, 2.5], is_day=True, time_of_day=1000)
        world.st.pop("nearest_hostile")
        state.set_status(world.status())
        actions = drive(MineDiamond(count=1), ex, state)

        self.assertEqual(tuple(map(floor, actions[0]["pos"])), origin)
        self.assertIn("iron_mine_resume", [row["op"] for row in actions])
        self.assertEqual(actions[0]["op"], "move_to")
        self.assertEqual(state.count("diamond"), 1)
        self.assertNotIn(ore, world.blocks)
        self.assertEqual(memo.query("diamond_ore_known"), [])

    def test_known_nearby_diamond_takes_priority_over_descending_the_rest_of_the_shaft(self):
        route = [(0, -19, 1), (0, -20, 0), (0, -21, -1), (0, -22, -2)]
        ore = (-2, -19, 0)
        blocks = {(x, y, z): "deepslate" for x in range(-4, 4)
                  for y in range(-25, -16) for z in range(-4, 4)}
        for x, y, z in route:
            for dy in range(3):
                blocks[(x, y + dy, z)] = "air"
        blocks[(-1, -19, 0)] = "air"
        blocks[ore] = "deepslate_diamond_ore"
        world = ProspectWorld(start=(0.5, -20, 0.5), blocks=blocks, exposures={})
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_mine_shaft(route[0], lowest_pos=route[-1], heading=(0, -1), route=route)
        memo.record_seen("diamond_ore_known", "deepslate_diamond_ore", ore)

        actions = drive(MineDiamond(count=1), ex, state)

        self.assertEqual([(row["op"], tuple(row["pos"])) for row in actions], [("dig", ore)])
        self.assertEqual(state.count("diamond"), 1)

    def test_guided_diamond_does_not_enter_dry_natural_cave(self):
        landing, ore = (1, -53, 0), (5, -52, 0)
        blocker = (3, -52, 0)
        blocks = {(x, y, z): "bedrock" for x in range(-2, 8)
                  for y in range(-57, -49) for z in range(-2, 3)}
        for x in range(5):
            blocks[x, -53, 0] = blocks[x, -52, 0] = "cave_air" if x else "air"
            blocks[x, -54, 0] = "deepslate"
        blocks[blocker], blocks[ore] = "deepslate", "deepslate_diamond_ore"
        world = ProspectWorld(start=START, blocks=blocks, exposures={})
        world.exposed.append(ore)
        ex, state = world.session()

        with self.assertRaises(EnvBlocked):
            drive(MineDiamond(count=1), ex, state)

        self.assertNotIn(landing, [tuple(map(floor, req["pos"])) for op, req in world.calls if op == "move_to"])
        self.assertEqual(world.blocks[blocker], "deepslate")
        self.assertEqual(world.blocks[ore], "deepslate_diamond_ore")
        self.assertEqual(state.count("diamond"), 0)
        self.assertEqual(tuple(state.pos), START)

    def test_guided_diamond_step_does_not_enter_fluid_or_drop_more_than_one_block(self):
        ore = (6, -22, 0)
        for hazard in ("water", "lava", "deep_drop"):
            with self.subTest(hazard=hazard):
                blocks = {(x, y, z): "deepslate" for x in range(-3, 9)
                          for y in range(-26, -16) for z in range(-3, 4)}
                for x in (0, 1):
                    blocks[x, -20, 0] = blocks[x, -19, 0] = "air"
                blocks[ore] = "deepslate_diamond_ore"
                blocks[6, -22, 1] = "cave_air"
                if hazard == "deep_drop":
                    blocks[1, -21, 0] = blocks[1, -22, 0] = "cave_air"
                else:
                    blocks[1, -19, 1] = hazard
                world = ProspectWorld(start=(0.5, -20, 0.5), blocks=blocks, exposures={})
                world.exposed.append(ore)
                ex, state = world.session()
                skill = MineDiamond(count=1)

                with closing(skill.run(ex, state)) as prospect:
                    for step in prospect:
                        if step["op"] == "move_to":
                            self.assertNotEqual(tuple(map(floor, step["pos"]))[::2], (1, 0))
                            break
                    else:
                        self.fail("expected prospecting to continue in another direction")

    def test_four_level_ore_hint_uses_an_open_one_block_downstep(self):
        landing, ore = (1, -59, 0), (3, -62, 0)
        blocks = {(x, y, z): "deepslate" for x in range(-3, 6)
                  for y in range(-64, -54) for z in range(-3, 4)}
        blocks[0, -58, 0] = blocks[0, -57, 0] = "air"
        for dy in (0, 1, 2):
            blocks[1, landing[1] + dy, 0] = "air"
        blocks[3, -62, 1] = "air"
        blocks[ore] = "deepslate_diamond_ore"
        world = ProspectWorld(start=(0.5, -58, 0.5), blocks=blocks, exposures={})
        world.exposed.append(ore)
        ex, state = world.session()
        skill = MineDiamond(count=1)
        self.addCleanup(skill.abort)

        self.assertFalse(skill.step(ex, state))

        self.assertEqual(ex.acts, ["move_to"])
        self.assertEqual(tuple(map(floor, world.st["pos"])), landing)

    def test_guided_diamond_reuses_dry_columns_after_fork_retreat(self):
        start, tip, fork = (0, -11, -1), (2, -12, 0), (0, -12, 0)
        treads = [(1, -12, 0), tip]
        ore = (5, -16, 4)
        blocks = {(x, y, z): "bedrock" for x in range(-2, 8)
                  for y in range(-17, -8) for z in range(-3, 6)}
        blocks.update({(0, -12, -1): "deepslate", start: "air", (0, -10, -1): "air"})
        for x, y, z in ((1, -12, -1), fork):
            blocks.update({(x, y + dy, z): "deepslate" for dy in (-1, 0, 1, 2, 3)})
        for x, y, z in treads:
            blocks.update({(x, y + dy, z): "deepslate" for dy in (-1, 0, 1, 2)})
        blocks[ore], blocks[5, -16, 3] = "deepslate_diamond_ore", "air"
        for floor_lost in (False, True):
            with self.subTest(floor_lost=floor_lost):
                world = ProspectWorld(start=(0.5, -11, -0.5), blocks=blocks, exposures={(1, -12, -1): (ore,)},
                                      openings={fork: ((1, -13, 0),)} if floor_lost else {})
                ex, state = world.session()
                with self.assertRaises(EnvBlocked):
                    drive(MineDiamond(count=1), ex, state)

                moves = [tuple(map(floor, args["pos"])) for op, args in world.calls if op == "move_to"]
                expected = [(1, -12, -1), *treads, treads[0], (1, -12, -1), start, fork]
                self.assertEqual(moves, expected if floor_lost else expected + treads)

    def test_guided_diamond_caps_steps_towards_one_ore(self):
        ore = (14, -19, 0)
        blocks = {(x, y, z): "bedrock" for x in range(-2, 17)
                  for y in range(-23, -17) for z in range(-2, 3)}
        for x in range(15):
            blocks.update({(x, y, 0): "deepslate" for y in range(-21, -17)})
        blocks[0, -20, 0] = blocks[0, -19, 0] = "air"
        blocks[ore] = "deepslate_diamond_ore"
        world = ProspectWorld(start=(0.5, -20, 0.5), blocks=blocks, exposures={})
        world.exposed.append(ore)
        ex, state = world.session()
        # The ore-directed approach is capped even when ordinary hollow recovery can keep cutting.
        with patch("mcagent.skills.diamond.card_hit") as hit:
            steps = drive(MineDiamond(count=1), ex, state)

        moves = [tuple(map(floor, row["pos"])) for row in steps if row["op"] == "move_to"]
        self.assertEqual(moves[:6], [(x, -20, 0) for x in range(1, 7)])
        self.assertEqual(sum(call.args[0] == "C-654" for call in hit.call_args_list), 6)
        self.assertEqual(state.count("diamond"), 1)

    def test_cave_edge_uses_reachable_foothold_when_guided_step_cannot(self):
        ore = (5, -11, 1)
        for scenario in ("dry", "no_floor", "interrupted"):
            with self.subTest(scenario=scenario):
                # The near stance reaches the ore, but its bedrock roof precludes a corridor cut.
                # Starting at the far edge of the current cell puts the ore outside early eye reach+1.
                blocks = {(0, -13, 0): "deepslate", (1, -10, 0): "bedrock", ore: "deepslate_diamond_ore"}
                if scenario != "no_floor":
                    blocks[1, -13, 0] = "deepslate"
                world = ProspectWorld(start=(0.02, -12, 0.5), blocks=blocks, exposures={})
                world.exposed.append(ore)
                ex, state = world.session()

                if scenario == "dry":
                    steps = drive(MineDiamond(count=1), ex, state)
                    self.assertEqual([(row["op"], tuple(map(floor, row["pos"]))) for row in steps],
                                     [("move_to", (1, -12, 0)), ("dig", ore)])
                    self.assertEqual(state.count("diamond"), 1)
                elif scenario == "interrupted":
                    world.queue("move_to", ApiError("interrupted", extra={"cause": "hurt"}))
                    with self.assertRaisesRegex(Replan, "interrupted"):
                        drive(MineDiamond(count=1), ex, state)
                    self.assertEqual(ex.acts, ["move_to"])
                else:
                    with self.assertRaises(EnvBlocked):
                        drive(MineDiamond(count=1), ex, state)
                    self.assertNotIn("move_to", ex.acts)

    def test_diamond_missed_micro_step_falls_back_to_clearing_from_actual_stance(self):
        ore, blocker = (3, -52, 1), (1, -52, 0)

        def inexact_landing(world, **_):
            world.st["pos"][2] = 0.86  # Within move_local's tolerance, still in the original cell.
            return {"pos": list(world.st["pos"])}

        for reply in (ApiError("path_not_found"), inexact_landing, ApiError("interrupted")):
            with self.subTest(reply=reply):
                blocks = {(x, y, z): "deepslate" for x in range(-2, 6)
                          for y in range(-57, -49) for z in range(-2, 4)}
                # Start in a tall working alcove with a dry adjacent foothold, not in an enclosed seam.
                for dy in range(4):
                    blocks[0, -53 + dy, 0] = "air"
                blocks[0, -53, 1] = "air"
                for x in range(3):
                    blocks[x, -52, 1] = "air"
                blocks[2, -52, 0] = "air"
                blocks[ore] = "deepslate_diamond_ore"
                world = ProspectWorld(start=START, blocks=blocks, exposures={})
                world.exposed.append(ore)
                world.queue("move_to", reply)
                ex, state = world.session()

                if isinstance(reply, ApiError) and reply.code == "interrupted":
                    with self.assertRaises(Replan):
                        drive(MineDiamond(count=1), ex, state)
                    self.assertEqual(ex.acts, ["move_to"])
                    self.assertIn(blocker, world.blocks)
                else:
                    steps = drive(MineDiamond(count=1), ex, state)
                    self.assertEqual([(row["op"], tuple(row["pos"])) for row in steps if row["op"] == "dig"],
                                     [("dig", blocker), ("dig", ore)])
                    self.assertEqual(ex.acts, ["move_to", "dig", "dig"])
                    self.assertEqual(state.count("diamond"), 1)
                world.assert_exhausted()

    def test_night_approaches_close_diamond_only_with_dry_enclosed_footing(self):
        origin, ore = (0, -20, 0), (0, -19, -6)
        for hazard in ("air", "water", "gravel", "cave_air"):
            with self.subTest(hazard=hazard):
                blocks = {(x, y, z): "deepslate" for x in range(-3, 4)
                          for y in range(-24, -15) for z in range(-9, 4)}
                blocks[origin] = blocks[(0, -19, 0)] = "air"
                blocks[ore], blocks[(1, -19, -6)] = "deepslate_diamond_ore", "air"
                # The first approach is a walk; the next one safely clears rock.
                blocks[(0, -20, -1)] = hazard
                blocks[(0, -19, -1)] = "air"
                world = ProspectWorld(start=(0.5, -20, 0.5), blocks=blocks, exposures={})
                world.exposed.append(ore)
                world.st.update({"is_day": False, "time_of_day": 15000})
                ex, state = world.session()
                memo_for(state).set_mine_shaft((0, -17, 2), lowest_pos=origin, heading=(1, 0))

                if hazard == "air":
                    record_mine_trail(state, (origin, (0, -20, -1)), scope=state.world_scope(),
                                      extend=True, allow_level=True)
                    steps = drive(MineDiamond(count=1), ex, state)
                    first_move = next(row["pos"] for row in steps if row["op"] == "move_to")
                    self.assertEqual(tuple(map(floor, first_move)), (0, -20, -1))
                    self.assertEqual(state.count("diamond"), 1)
                else:
                    skill = MineDiamond(count=1)
                    self.addCleanup(skill.abort)
                    self.assertFalse(skill.step(ex, state))
                    self.assertEqual(skill.last["op"], "dig")
                    self.assertEqual(tuple(skill.last["pos"]), (1, -19, 0))
                    self.assertEqual(world.blocks[(0, -20, -1)], hazard)

    def test_night_clears_a_safe_sightline_without_leaving_the_shaft(self):
        origin, ore = (0, -20, 0), (2, -19, 0)
        blocks = {(x, y, z): "deepslate" for x in range(-3, 5)
                  for y in range(-24, -15) for z in range(-3, 4)}
        blocks[origin] = blocks[(0, -19, 0)] = blocks[(2, -19, 1)] = "air"
        blocks[ore] = "deepslate_diamond_ore"
        world = ProspectWorld(start=(0.5, -20, 0.5), blocks=blocks, exposures={})
        world.exposed.append(ore)
        world.st.update({"is_day": False, "time_of_day": 15000})
        ex, state = world.session()
        memo_for(state).set_mine_shaft((0, -17, 2), lowest_pos=origin, heading=(1, 0))

        steps = drive(MineDiamond(count=1), ex, state)

        self.assertEqual([(row["op"], tuple(row["pos"])) for row in steps],
                         [("dig", (1, -19, 0)), ("dig", ore)])
        self.assertEqual(state.count("diamond"), 1)

    def test_unconfirmed_descent_cut_recenters_before_retrying_same_block(self):
        deep_ore = (2, -54, 0)
        off_center = [0.32, START[1], START[2]]
        world = DiamondWorld(items={IRON: 1}, held=IRON, picks={IRON: 20},
                             blocks={**dict.fromkeys(CUTS, "deepslate"), (1, -55, 0): "deepslate",
                                     deep_ore: "deepslate_diamond_ore"})
        world.st["pos"] = off_center

        def dig(world, *, pos, collect, **kwargs):
            if world.st["pos"] == off_center:
                raise ApiError("dig_unconfirmed", "position out of sync")
            return _dig("diamond" if collect else None)(world, pos=pos)

        def recenter(world, *, pos, rng, timeout, stop_on, **kwargs):
            self.assertEqual((tuple(pos), rng, timeout, stop_on), (START, 0, 3, ("hurt", "death")))
            world.st["pos"] = pos
            return {"pos": pos}

        def descend(world, *, pos, **kwargs):
            self.assertEqual(tuple(pos), (1.5, -54.0, 0.5))
            world.st["pos"] = pos
            world.exposed.append(deep_ore)
            return {"pos": pos}

        world.queue("dig", dig, dig, dig, dig, dig)
        world.queue("move_to", recenter, descend)
        ex, state = world.session()
        with patch("mcagent.skills.mining.time.sleep"):
            steps = drive(MineDiamond(count=1), ex, state)

        self.assertEqual([r["op"] for r in steps], ["dig", "move_to", "dig", "dig", "dig", "move_to", "dig"])
        self.assertEqual(steps[0]["error_code"], "dig_unconfirmed")
        self.assertEqual([tuple(r["pos"]) for r in steps if r["op"] == "dig"], [CUTS[0], *CUTS, deep_ore])
        self.assertEqual(state.count("diamond"), 1)
        world.assert_exhausted()

    def test_descent_cuts_side_ore_without_pickup_moving_the_bot(self):
        origin, landing = (0, 24, 0), (1, 23, 0)
        start, dest = [0.5, 24.0, 0.5], [1.5, 23.0, 0.5]

        def dig_ore(world, *, pos, collect, **kwargs):
            result = _dig()(world, pos=pos)
            if collect:
                # Simulate the gateway chasing the drop into the newly cleared column.
                world.st["pos"] = dest
            return result

        def descend(world, *, pos, **kwargs):
            self.assertEqual(world.st["pos"], start)
            world.st["pos"] = pos
            return {"pos": pos}

        for ore in ("coal_ore", "copper_ore", "iron_ore"):
            with self.subTest(ore=ore):
                world = DiamondWorld(items={IRON: 1}, held=IRON, picks={IRON: 20}, blocks={
                    (0, 23, 0): "stone", (1, 22, 0): "stone",
                    (1, 25, 0): "stone", (1, 24, 0): "stone", landing: ore,
                })
                world.st["pos"] = start
                world.queue("dig", _dig(), _dig(), dig_ore)
                world.queue("move_to", descend)
                ex, state = world.session()

                flow = MineDiamond()._cut_descent(
                    ex, state, origin, [origin], {(0, 0)}, landing, lambda *args, **kwargs: None,
                )
                steps = drive(flow, ex)

                self.assertEqual([row["op"] for row in steps], ["dig", "dig", "dig", "move_to"])
                self.assertEqual(world.st["pos"], dest)
                world.assert_exhausted()

    def test_descent_pauses_for_visible_diamond_at_four_and_a_half_blocks(self):
        origin, landing, ore = (0, -6, 0), (1, -7, 0), (0, -7, 4)
        start = [0.5, -6.0, 0.5]
        for fluid in (False, True):
            with self.subTest(fluid=fluid):
                world = DiamondWorld(items={IRON: 1}, held=IRON, picks={IRON: 20}, exposed=(ore,), blocks={
                    (0, -7, 0): "stone", (1, -8, 0): "stone",
                    (1, -5, 0): "stone", (1, -6, 0): "stone", landing: "stone",
                    ore: "diamond_ore",
                })
                if fluid:
                    world.blocks[(0, -7, 5)] = "lava"
                world.st["pos"] = start[:]
                ex, state = world.session()

                steps = drive(MineDiamond()._cut_descent(
                    ex, state, origin, [origin], {(0, 0)}, landing, lambda *args, **kwargs: None,
                ), ex)

                if fluid:
                    self.assertEqual([row["op"] for row in steps], ["dig", "dig", "dig", "move_to"])
                else:
                    self.assertEqual([row["op"] for row in steps], ["dig"])
                    self.assertEqual(world.st["pos"], start)

    def test_descent_sweeps_dry_side_ores_from_confirmed_landing_and_returns(self):
        iron, coal, diamond = (1, -53, 1), (1, -53, -1), (2, -53, 0)
        protected = ((0, -54, 0), (1, -55, 0), (0, -51, 0))
        world = ProspectWorld(
            start=START,
            blocks={**dict.fromkeys(CUTS, "deepslate"), STAIR: "coal_ore",
                    **dict.fromkeys(protected, "iron_ore"),
                    iron: "iron_ore", coal: "coal_ore", diamond: "deepslate_diamond_ore",
                    (1, -55, 1): "deepslate", (1, -55, -1): "deepslate"},
            exposures={STAIR: (diamond,)},
            side_drops={iron: "raw_iron", coal: "coal"},
        )
        world.exposed.extend((*protected, iron, coal))
        world.items[STONE], world.picks[STONE] = 1, 100
        ex, state = world.session()

        steps = drive(MineDiamond(count=1), ex, state)

        actions = [(op, tuple(map(floor, req["pos"])), req.get("collect"), req.get("tool"))
                   for op, req in world.calls if op in ("dig", "move_to")]
        self.assertEqual(actions[:4],
                         [("dig", cell, False, STONE) for cell in CUTS] + [("move_to", STAIR, None, None)])
        self.assertCountEqual([action for action in actions[4:-1] if action[0] == "dig"],
                              [("dig", iron, False, STONE), ("dig", coal, False, STONE)])
        for ore in (iron, coal):
            start = actions.index(("dig", ore, False, STONE))
            self.assertEqual(actions[start + 1:start + 3],
                             [("move_to", (ore[0], STAIR[1], ore[2]), None, None),
                              ("move_to", STAIR, None, None)])
        side_stances = [req["stance"] for op, req in world.calls
                        if op == "dig" and tuple(req["pos"]) in (iron, coal)]
        self.assertEqual(side_stances, [STAIR, STAIR])
        self.assertEqual(actions[-1], ("dig", diamond, True, None))
        pickup_steps = [row["reason"] for row in steps
                        if row.get("reason") in ("ore_sweep_pickup", "ore_sweep_return")]
        self.assertEqual(pickup_steps, ["ore_sweep_pickup", "ore_sweep_return"] * 2)
        self.assertEqual([world.blocks[cell] for cell in protected], ["iron_ore"] * 3)
        self.assertEqual(tuple(state.count(item) for item in ("raw_iron", "coal", "diamond")), (1, 1, 1))
        self.assertEqual(world.picks, {IRON: 249, STONE: 95})

    def test_descent_side_sweep_checks_pickup_space_for_each_ore(self):
        origin = tuple(map(floor, START))
        gem, iron = (1, -52, 0), (0, -52, 1)
        for case, stock, expected_cell, loot, ops in (
            ("merge", {"diamond": 4, "tuff": 3}, gem, "diamond", ["dig"]),
            ("no_space_for_diamond", {"diamond": 64, "raw_iron": 1}, iron, "raw_iron", ["dig"]),
            ("clear_slot", {"tuff": 3}, gem, "diamond", ["drop", "dig"]),
        ):
            with self.subTest(case=case):
                ores = {gem: "diamond_ore"}
                if expected_cell == iron:
                    ores[iron] = "iron_ore"
                world = PackedDiamondWorld(
                    free_slots=0, items={IRON: 1, **stock}, picks={IRON: 40}, held=IRON, blocks=ores,
                )
                ex, state = world.session()

                def dig(pos, *, collect, tool, stop_on):
                    # A nearby drop enters pickup range without a gateway chase.
                    cell = tuple(pos)
                    item = "diamond" if cell == gem else "raw_iron"
                    return {**_dig(item)(world, pos=pos), "tool": tool}

                with patch.object(world, "dig", new=dig):
                    steps = drive(sweep_descent_side_ores(
                        ex, state, origin=origin, protected=(), target_ores=(),
                        eligible_ores=tuple(ores.values()), allowed_picks=(IRON,), min_high_uses=15,
                        blocks=[{"name": name, "pos": cell} for cell, name in ores.items()],
                    ), ex)

                self.assertEqual(ex.acts, ops)
                self.assertEqual(tuple(steps[-1]["pos"]), expected_cell)
                self.assertEqual(steps[-1]["result"]["tool"], IRON)
                self.assertEqual(state.count(loot), stock.get(loot, 0) + 1)
                if expected_cell == iron:
                    self.assertEqual(world.blocks[gem], "diamond_ore")

    def test_side_sweep_steps_back_from_overhang_and_retries_ore_after_cooldown(self):
        origin = tuple(map(floor, START))
        ore = (0, -52, 1)
        world = DiamondWorld(items={IRON: 1}, held=IRON, picks={IRON: 40}, blocks={ore: "iron_ore"})
        ex, state = world.session()
        dig = world.dig
        now = 100.0

        def slip_on_first_attempt(pos, **kwargs):
            if now == 100.0:
                world.st["pos"] = [1.1, START[1], START[2]]
                raise ApiError("dig_unconfirmed", "position shifted before the dig was confirmed")
            return {**dig(pos, **kwargs), "gained": {"raw_iron": 1}}

        def sweep():
            return sweep_descent_side_ores(
                ex, state, origin=origin, protected=(), target_ores=(),
                eligible_ores=("iron_ore",), allowed_picks=(IRON,), min_high_uses=15,
                blocks=[{"name": "iron_ore", "pos": ore}],
            )

        with patch.object(world, "dig", side_effect=slip_on_first_attempt) as attempts, \
                patch.object(voxel_cache_for(state), "_clock", side_effect=lambda: now):
            steps = drive(sweep(), ex)
            self.assertEqual([tuple(row["pos"]) for row in steps if row["op"] == "move_to"], [START])
            self.assertEqual(tuple(state.pos), START)
            self.assertEqual(world.blocks[ore], "iron_ore")
            now = 159.9
            drive(sweep(), ex)
            attempts.assert_called_once()
            now = 160.0
            world.queue("dig", _dig("raw_iron"))
            drive(sweep(), ex)
            self.assertEqual(attempts.call_count, 2)
            self.assertEqual(state.count("raw_iron"), 1)
            self.assertNotIn(ore, world.blocks)

    def test_descent_continues_after_side_dig_slips_to_previous_tread(self):
        first, tip, lower = STAIR, (2, -55, 0), (3, -56, 0)
        iron, diamond = (2, -54, 1), (3, -55, 1)
        blocks = {(x, y + dy, z): "deepslate" for x, y, z in (first, tip, lower)
                  for dy in (-1, 0, 1, 2)}
        blocks.update({iron: "iron_ore", diamond: "deepslate_diamond_ore"})
        world = ProspectWorld(
            start=START, blocks=blocks, exposures={tip: (iron,), lower: (diamond,)},
        )
        world.items[STONE], world.picks[STONE] = 1, 100
        ex, state = world.session()
        dig = world.dig

        def slip_after_dig(pos, **kwargs):
            receipt = dig(pos, **kwargs)
            if tuple(pos) == iron:
                world.st["pos"] = [1.5, -54.0, 0.5]
            return receipt

        with patch.object(world, "dig", side_effect=slip_after_dig):
            steps = drive(MineDiamond(count=1), ex, state)

        self.assertEqual([tuple(map(floor, row["pos"])) for row in steps if row["op"] == "move_to"],
                         [first, tip, tip, lower])
        self.assertNotIn(iron, world.blocks)
        self.assertEqual(state.count("diamond"), 1)

    def test_descent_side_dig_rejoins_unrecorded_tread_only_with_dry_support(self):
        first, lower = STAIR, (2, -55, 0)
        iron, diamond = (1, -53, 1), (2, -54, 1)
        for flooded in (False, True):
            with self.subTest(flooded=flooded):
                blocks = {(x, y + dy, z): "deepslate" for x, y, z in (first, lower)
                          for dy in (-1, 0, 1, 2)}
                blocks.update({iron: "iron_ore", diamond: "deepslate_diamond_ore"})
                world = ProspectWorld(start=START, blocks=blocks, exposures={first: (iron,), lower: (diamond,)})
                world.items[STONE], world.picks[STONE] = 1, 100
                ex, state = world.session()
                dig = world.dig

                def backstep_after_dig(pos, **kwargs):
                    receipt = dig(pos, **kwargs)
                    if tuple(pos) == iron:
                        # At the first step the entry is not in a recorded mine trail.
                        world.st["pos"] = list(START)
                        if flooded:
                            support = (0, -54, 0)
                            world.blocks[support] = "water"
                            world.invalidate_block_cache(support)
                    return receipt

                with patch.object(world, "dig", side_effect=backstep_after_dig):
                    if flooded:
                        with self.assertRaisesRegex(Replan, "未确认邻近矿道站位安全"):
                            drive(MineDiamond(count=1), ex, state)
                    else:
                        drive(MineDiamond(count=1), ex, state)

                moves = [tuple(map(floor, args["pos"])) for op, args in world.calls if op == "move_to"]
                self.assertEqual(moves, [first] if flooded else [first, first, lower])
                self.assertEqual(state.count("diamond"), 0 if flooded else 1)

    def test_descent_rejoins_verified_treads_after_pick_restock_moves_back(self):
        start = (0.5, 24.0, 0.5)
        first, tip, lower = (1, 23, 0), (2, 22, 0), (3, 21, 0)
        diamond = (3, 22, 1)
        for missing_support in (False, True):
            with self.subTest(missing_support=missing_support):
                world = ProspectWorld(
                    start=start,
                    blocks={
                        (0, 23, 0): "stone", diamond: "deepslate_diamond_ore",
                        **{(x, y + dy, z): "stone" for x, y, z in (first, tip, lower)
                           for dy in (-1, 0, 1, 2)},
                    },
                    exposures={lower: (diamond,)},
                )
                ex, state = world.session()

                def restock(_ex, _state, **kwargs):
                    if tuple(map(floor, world.st["pos"])) == tip:
                        # Collecting the reclaimed table moves the bot two treads back.
                        world.items[STONE], world.picks[STONE] = 1, 100
                        world.st["pos"] = list(start)
                        if missing_support:
                            world.blocks.pop((2, 21, 0))
                            world.invalidate_block_cache((2, 21, 0))
                        return True
                    yield from ()
                    return False

                with patch("mcagent.skills.diamond.restock_conservation_pick", new=restock):
                    if missing_support:
                        with self.assertRaisesRegex(Replan, "备镐后未能安全返回阶梯末端"):
                            drive(MineDiamond(count=1), ex, state)
                    else:
                        drive(MineDiamond(count=1), ex, state)

                moves = [tuple(map(floor, req["pos"])) for op, req in world.calls if op == "move_to"]
                cuts = [req for op, req in world.calls
                        if op == "dig" and (req["pos"][0], req["pos"][2]) == (lower[0], lower[2])]
                if missing_support:
                    self.assertEqual(moves, [first, tip, first])
                    self.assertFalse(cuts)
                else:
                    self.assertEqual(moves, [first, tip, first, tip, lower])
                    self.assertEqual([(tuple(req["pos"]), req["stance"]) for req in cuts],
                                     [((3, y, 0), tip) for y in (23, 22, 21)])
                    self.assertEqual(state.count("diamond"), 1)

    def test_descent_redstone_quota_is_independent_of_gold_spare_pick_gate(self):
        gold, redstone, diamond = (1, -53, 1), (1, -53, -1), (2, -53, 0)
        ores = {gold: "deepslate_gold_ore", redstone: "deepslate_redstone_ore"}
        drops = {gold: "raw_gold", redstone: "redstone"}
        for uses, spare, gold_bonus, redstone_bonus in ((250, 0, 0, 1), (9, 9, 0, 0), (250, 200, 1, 1)):
            with self.subTest(uses=uses, spare=spare):
                world = ProspectWorld(
                    start=START,
                    blocks={**dict.fromkeys((*CUTS, (1, -55, 0), (1, -55, 1), (1, -55, -1)), "deepslate"),
                            **ores, diamond: "deepslate_diamond_ore"},
                    exposures={STAIR: (gold, redstone, diamond)},
                    side_drops=drops,
                )
                world.picks[IRON] = uses
                if spare:
                    world.items[IRON] = 2
                    world.spare_iron.append(spare)
                ex, state = world.session()

                drive(MineDiamond(count=1), ex, state)

                digs = [(tuple(req["pos"]), req["collect"], req["tool"], req["stance"])
                        for op, req in world.calls if op == "dig"]
                self.assertEqual(digs[:3], [(cell, False, IRON, (0, -53, 0)) for cell in CUTS])
                self.assertEqual(digs[3:-1],
                                 [(gold, False, IRON, STAIR)] * gold_bonus
                                 + [(redstone, True, None, STAIR)] * redstone_bonus)
                self.assertEqual(digs[-1], (diamond, True, None, STAIR))
                self.assertEqual({cell: world.blocks.get(cell) for cell in ores},
                                 {gold: None if gold_bonus else ores[gold],
                                  redstone: None if redstone_bonus else ores[redstone]})
                self.assertEqual(tuple(state.count(item) for item in drops.values()), (gold_bonus, redstone_bonus))
                self.assertEqual(state.count("diamond"), 1)
                self.assertEqual(world.picks[IRON], uses - 4 - gold_bonus - redstone_bonus)
                self.assertEqual(world.spare_iron, [spare] if spare else [])

    def test_high_descent_skips_empty_diamond_scans_but_stops_at_new_water(self):
        for start_y, wide_scan_heights in ((60, set()), (50, {48, 47})):
            with self.subTest(start_y=start_y):
                landings = [(x, start_y - x, 0) for x in range(1, 5)]
                cuts = [(x, y + dy, z) for x, y, z in landings for dy in (2, 1, 0)]
                world = DiamondWorld(
                    items={IRON: 1}, held=IRON, picks={IRON: 50},
                    blocks={**dict.fromkeys(cuts, "stone"), (0, start_y - 1, 0): "stone",
                            **{(x, y - 1, z): "stone" for x, y, z in landings}},
                )
                world.st["pos"] = [0.5, start_y, 0.5]
                world.queue("dig", *[_dig() for _ in cuts[:9]], _dig(irrigate=(5, start_y - 2, 0)))
                ex, state = world.session()

                with self.assertRaises(EnvBlocked):
                    drive(MineDiamond(count=1), ex, state)

                calls = world.calls
                self.assertEqual(
                    {(args["y"], args["radius"]) for op, args in calls
                     if op == "find_blocks" and DIAMOND_ORES.intersection(args["types"])},
                    {(y, 32) for y in wide_scan_heights},
                )
                self.assertEqual([tuple(map(floor, args["pos"])) for op, args in calls if op == "move_to"],
                                 landings[:3])
                self.assertEqual([tuple(args["pos"]) for op, args in calls if op == "dig"], cuts[:10])
                world.assert_exhausted()

    def test_diamond_scans_resume_at_y21_and_harvest_a_newly_exposed_ore(self):
        landings = [(x, 21 - x, 0) for x in range(1, 5)]
        cuts = [(x, y + dy, z) for x, y, z in landings for dy in (2, 1, 0)]
        ore = (3, 16, 1)
        world = DiamondWorld(
            items={IRON: 1}, held=IRON, picks={IRON: 50},
            blocks={**dict.fromkeys(cuts, "stone"), (0, 20, 0): "stone", ore: "diamond_ore",
                    **{(x, y - 1, z): "stone" for x, y, z in landings}},
        )
        world.st["pos"] = [0.5, 21, 0.5]
        world.queue("dig", *[_dig() for _ in cuts[:9]], _dig(expose=ore), _dig("diamond"))
        ex, state = world.session()

        steps = drive(MineDiamond(count=1), ex, state)

        self.assertEqual(
            {(args["y"], args["radius"]) for op, args in world.calls
             if op == "find_blocks" and DIAMOND_ORES.intersection(args["types"])},
            {(y, radius) for y in range(18, 22) for radius in (5, 32)} | {(21, 128), (18, 7)},
        )
        self.assertEqual([tuple(row["pos"]) for row in steps if row["op"] == "dig"], [*cuts[:10], ore])
        self.assertEqual(tuple(map(floor, state.pos)), landings[2])  # No move into the half-cut stair.
        self.assertEqual(state.count("diamond"), 1)
        world.assert_exhausted()

    def test_off_layer_memo_ore_does_not_divert_descent(self):
        start_y = -48
        landings = [(x, start_y - x, 0) for x in range(1, 11)]
        bottom = landings[-1]
        ore = (bottom[0], -57, 1)
        old_ore = (-12, -62, 0)
        blocks = {(x, y + dy, z): "deepslate" for x, y, z in landings for dy in (-1, 0, 1, 2)}
        blocks.update({(0, start_y - 1, 0): "deepslate", ore: "deepslate_diamond_ore"})
        world = ProspectWorld(
            start=(0.5, start_y, 0.5), blocks=blocks, exposures={bottom: (ore,)},
        )
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_seen("diamond_ore", "deepslate_diamond_ore", old_ore)

        steps = drive(MineDiamond(count=1), ex, state, max_steps=260)

        self.assertEqual([tuple(map(floor, s["pos"])) for s in steps if s["op"] == "move_to"], landings)
        self.assertEqual(state.count("diamond"), 1)
        self.assertFalse(memo.is_blocked(old_ore, category="diamond_ore"))

    def test_descent_keeps_its_staircase_when_memo_ore_is_unreachable_or_gone(self):
        for chase in ("filtered", "timeout", "depleted", "return_missed"):
            with self.subTest(chase=chase):
                start_y = 0 if chase == "filtered" else -47
                start = (0.5, start_y, 0.5)
                landings = [(x, start_y - x, 0) for x in range(1, start_y + 59)]
                tip, bottom = landings[0], landings[-1]
                old_ore = (-24, tip[1], 0)
                arrival = (-23.5, tip[1], 2.5)
                ore = (bottom[0], -57, 1)
                blocks = {(x, y + dy, z): "deepslate" for x, y, z in landings for dy in (-1, 0, 1, 2)}
                blocks.update({(0, start_y - 1, 0): "deepslate", (-24, tip[1] - 1, 2): "deepslate",
                               ore: "deepslate_diamond_ore"})
                world = ProspectWorld(start=start, blocks=blocks, exposures={bottom: (ore,)})
                ex, state = world.session()
                memo = memo_for(state)
                move_to = world.move_to
                moves = []

                def move(*args, pos, **kwargs):
                    cell = tuple(map(floor, pos))
                    moves.append(cell)
                    if cell == tip and len(moves) == 1:
                        # The ledger becomes relevant only after the first stair was cut.
                        memo.record_seen("diamond_ore", "deepslate_diamond_ore", old_ore)
                        if chase == "filtered":
                            # Within the narrowed query radius, but still beyond the long-move threshold.
                            memo.record_seen("diamond_ore", "deepslate_diamond_ore", (-5, tip[1], 0))
                        elif chase == "return_missed":
                            # An alternative must not trigger another detour from off the stairs.
                            memo.record_seen("diamond_ore", "deepslate_diamond_ore", (-32, tip[1], 0))
                    elif cell == tip:
                        self.assertEqual((kwargs["rng"], kwargs["timeout"]), (0, 15.0))
                        if chase == "return_missed":
                            return {"pos": pos}  # The status sample, not the receipt, decides whether to cut.
                    if cell == old_ore:
                        if chase != "depleted":
                            world.st["pos"] = list(start)
                            raise ApiError("timeout")
                        return move_to(*args, pos=list(arrival), **kwargs)
                    return move_to(*args, pos=pos, **kwargs)

                with patch.object(world, "move_to", side_effect=move):
                    if chase == "return_missed":
                        with self.assertRaises(EnvBlocked):
                            drive(MineDiamond(count=1), ex, state, max_steps=260)
                        self.assertEqual(moves, [tip, old_ore, tip])
                        self.assertEqual([tuple(args["pos"]) for op, args in world.calls if op == "dig"],
                                         [(tip[0], tip[1] + dy, tip[2]) for dy in (2, 1, 0)])
                        continue
                    drive(MineDiamond(count=1), ex, state, max_steps=260)

                expected = landings if chase == "filtered" else [tip, old_ore, *landings]
                self.assertEqual(moves, expected)
                self.assertEqual(tuple(map(floor, state.pos)), bottom)
                self.assertEqual(state.count("diamond"), 1)

    def _night_shaft(self, *, saved=True, ore_landing=(2, 8, 0)):
        route = ((1, 12, -2), (1, 11, -1), (0, 11, -1), (0, 10, 0))
        blocks = {(x, y, z): "stone" for x in range(-3, 6)
                  for y in range(5, 17) for z in range(-4, 4)}
        for x, y, z in route:
            for dy in (0, 1, 2):
                blocks[x, y + dy, z] = "air"
        x, y, z = ore_landing
        ore = (x + 1, y + 1, z)
        blocks[ore] = "deepslate_diamond_ore"
        world = ProspectWorld(start=(0.5, 10, 0.5), blocks=blocks, exposures={ore_landing: (ore,)})
        world.st.update({"is_day": False, "time_of_day": 15000})
        ex, state = world.session()
        # A legacy shaft may have the right bottom but no entrance-connected route.
        entry = route[0] if saved else (1, 13, -2)
        memo_for(state).set_mine_shaft(
            entry, lowest_pos=route[-1], heading=(-1, 0), route=route if saved else (),
        )
        if not saved:
            record_mine_trail(state, route, scope=state.world_scope(), dry_descent=True, surface_entry=True)
        return world, ex, state

    def test_night_shaft_recognizes_its_own_air_and_prefers_two_enclosed_stairs(self):
        for saved in (True, False):
            with self.subTest(saved=saved):
                world, ex, state = self._night_shaft(saved=saved)
                # West (preferred heading) is a real cave; east adjoins the cut at
                # (1, 11, -1) in the old stair. The other two floors are unusable.
                world.blocks.update({(-2, 10, 0): "cave_air", (0, 8, -1): "water", (0, 8, 1): "water"})

                steps = drive(MineDiamond(count=1), ex, state)

                self.assertEqual([tuple(map(floor, row["pos"])) for row in steps if row["op"] == "move_to"],
                                 [(1, 9, 0), (2, 8, 0)])
                self.assertEqual(state.count("diamond"), 1)

    def test_night_shaft_uses_dry_stairs_when_all_safe_directions_touch_a_cave(self):
        world, ex, state = self._night_shaft()
        world.blocks.update({(-1, 8, 0): "air", (0, 8, -1): "water", (0, 8, 1): "water",
                             (1, 9, 1): "cave_air"})

        steps = drive(MineDiamond(count=1), ex, state)

        self.assertEqual([tuple(map(floor, row["pos"])) for row in steps if row["op"] == "move_to"],
                         [(1, 9, 0), (2, 8, 0)])
        self.assertEqual(state.count("diamond"), 1)

    def test_night_shaft_detours_horizontally_over_a_missing_stair_support(self):
        world, ex, state = self._night_shaft(ore_landing=(2, 9, 0))
        world.blocks.update({(1, 8, 0): "air", (-1, 9, 0): "water",
                             (0, 9, -1): "water", (0, 9, 1): "water"})

        steps = drive(MineDiamond(count=1), ex, state)

        self.assertEqual([tuple(map(floor, row["pos"])) for row in steps if row["op"] == "move_to"],
                         [(1, 10, 0), (2, 9, 0)])
        self.assertEqual(state.count("diamond"), 1)

    def test_night_shaft_plugs_water_before_mining_a_dry_enclosed_tread(self):
        world, ex, state = self._night_shaft()
        world.blocks.update({(1, 11, 0): "water", (-1, 8, 0): "bedrock",
                             (0, 8, -1): "bedrock", (0, 8, 1): "bedrock"})
        world.items["cobblestone"] = 1

        steps = drive(MineDiamond(count=1), ex, state)
        self.assertEqual(ex.acts[:5], ["place", "dig", "dig", "dig", "move_to"])
        self.assertEqual(next(step["pos"] for step in steps if step["op"] == "place"), [1, 11, 0])
        self.assertEqual(state.count("diamond"), 1)

    def test_night_shaft_stops_between_fallback_cuts_if_hostile_approaches(self):
        world, ex, state = self._night_shaft()
        world.blocks.update({(-1, 8, 0): "air", (0, 8, -1): "water", (0, 8, 1): "water",
                             (1, 9, 1): "cave_air"})
        skill = MineDiamond(count=1)
        self.assertFalse(skill.step(ex, state))
        world.st["nearest_hostile"] = {"name": "zombie", "dist": 5.0, "pos": [0.5, 10.0, 5.5]}

        with self.assertRaisesRegex(Replan, "夜间矿道作业有同层近敌或未确认隔层"):
            drive(skill, ex, state)

        self.assertEqual(ex.acts, ["dig"])

    def test_night_shaft_resumes_daytime_descent_at_dawn_despite_hostile_behind_rock(self):
        entry, origin = (-1, -51, 0), (0, -52, 0)
        first, bottom = (1, -53, 0), (2, -54, 0)
        diamond = (2, -53, -1)
        blocks = {(x, y, z): "deepslate" for x in range(-3, 6)
                  for y in range(-57, -47) for z in range(-4, 5)}
        for x, y, z in (entry, origin):
            for dy in (0, 1, 2):
                blocks[(x, y + dy, z)] = "air"
        blocks[diamond] = "deepslate_diamond_ore"
        world = ProspectWorld(start=(0.5, -52.0, 0.5), blocks=blocks, exposures={bottom: (diamond,)})
        world.picks[IRON] = 50
        world.st.update(is_day=False, time_of_day=15000)
        ex, state = world.session()
        memo_for(state).set_mine_shaft(entry, lowest_pos=origin, heading=(1, 0), route=(entry, origin))

        def descend(world, *, pos, **kwargs):
            world.st["pos"] = pos
            if tuple(map(floor, pos)) == first:
                world.st.update(is_day=True, time_of_day=1490,
                                nearest_hostile={"id": 1, "name": "zombie", "dist": 5.0})
            return {"pos": pos}

        world.queue("move_to", descend, descend)
        steps = drive(MineDiamond(count=1), ex, state)

        self.assertEqual([tuple(map(floor, row["pos"])) for row in steps if row["op"] == "move_to"],
                         [first, bottom])
        self.assertEqual(state.count("diamond"), 1)
        self.assertNotIn(diamond, world.blocks)

    def _sealed_diamond_pit(self, *, cap="cobblestone", pick_uses=20):
        cap_pos = (0, -51, 0)
        blocks = {(x, y, z): "deepslate" for x in range(-3, 4)
                  for y in range(-57, -48) for z in range(-3, 5)}
        blocks.update({(0, -53, 0): "air", (0, -52, 0): "air", cap_pos: cap})
        world = ProspectWorld(start=START, blocks=blocks, exposures={})
        world.picks[IRON] = pick_uses
        world.st.update({"is_day": False, "time_of_day": 14000})
        ex, state = world.session()
        state.set_sealed_shelter({
            "kind": "dig2", "dim": "overworld", "pos": START, "cap": cap_pos,
            "exit_cells": ((1, -52, 0), (2, -51, 0)), "exit_pick_uses": 5,
        })
        return world, ex, state

    def _deep_sealed_branch(self, *, iron_uses=10, stone_uses=131, stone_count=2):
        world, ex, state = self._sealed_diamond_pit(pick_uses=iron_uses)
        world.blocks.update({(x, y, z): "deepslate" for x in range(-3, 4)
                             for y in range(-59, -52) for z in range(-1, 8)})
        route = [START]
        for dz in range(1, 4):
            y = -53 - dz
            route.append((0.5, float(y), dz + 0.5))
            for dy in (0, 1, 2):
                world.blocks[0, y + dy, dz] = "air"
        for dx, dz in ((0, 1), (1, 0), (-1, 0)):
            world.blocks[dx, -58, 3 + dz] = "air"  # Flat rib may proceed, not a lower stair.
        ore = (0, -55, 5)
        world.blocks[ore] = "deepslate_diamond_ore"
        world.exposures[0, -56, 4] = (ore,)
        world.st["pos"] = list(route[-1])
        state.set_status(world.status())
        state.set_sealed_shelter({**state.get_sealed_shelter(), "exit_pick_uses": 12})
        record_mine_trail(state, route, scope=state.world_scope(), extend=True, shelter=True)
        world.items["stone_pickaxe"] = stone_count
        world.picks["stone_pickaxe"] = stone_uses
        return world, ex, state, ore

    def test_sealed_branch_spends_stone_for_exit_budget_and_saves_iron_for_ore(self):
        world, ex, state, ore = self._deep_sealed_branch()
        world.queue("equip", _equip)

        steps = drive(MineDiamond(count=1), ex, state)

        self.assertEqual([tuple(row["pos"]) for row in steps if row["op"] == "move_to"], [(0.5, -56, 4.5)])
        self.assertEqual([(tuple(args["pos"]), args["tool"]) for op, args in world.calls if op == "dig"],
                         [((0, -55, 4), "stone_pickaxe"), ((0, -56, 4), "stone_pickaxe"), (ore, None)])
        self.assertEqual(world.picks[IRON], 9)
        self.assertEqual(state.count("diamond"), 1)
        self.assertEqual(world.blocks[(0, -51, 0)], "cobblestone")
        world.assert_exhausted()

    def test_sealed_branch_restocks_worn_stone_pick_at_safe_worksite(self):
        world, ex, state, _ = self._deep_sealed_branch(iron_uses=12, stone_uses=2, stone_count=1)
        world.items.update(cobblestone=3, oak_log=1)
        table = (-1, -55, 3)
        world.blocks[table] = "crafting_table"
        world.exposed.append(table)

        def craft(world, *, item, count, **kwargs):
            self.assertEqual(tuple(world.st["pos"]), (0.5, -56, 3.5))
            self.assertEqual(count, 1)
            needs, made = {
                "oak_planks": ({"oak_log": 1}, 4),
                "stick": ({"oak_planks": 2}, 4),
                "stone_pickaxe": ({"cobblestone": 3, "stick": 2}, 1),
            }[item]
            for material, qty in needs.items():
                self.assertGreaterEqual(world.items[material], qty)
                world.items[material] -= qty
            world.items[item] = world.items.get(item, 0) + made
            if item == "stone_pickaxe":
                world.picks[item] = 131
            return {"crafted": item, "gained": made}

        world.queue("craft", craft, craft, craft)
        world.queue("equip", _equip)

        steps = drive(MineDiamond(count=1), ex, state)

        self.assertEqual([row["item"] for row in steps if row["op"] == "craft"],
                         ["oak_planks", "stick", "stone_pickaxe"])
        self.assertEqual([args["tool"] for op, args in world.calls if op == "dig"],
                         ["stone_pickaxe", "stone_pickaxe", None])
        self.assertEqual(world.picks[IRON], 11)
        self.assertEqual(state.count("diamond"), 1)
        world.assert_exhausted()

    def test_sealed_branch_stops_if_either_diamond_or_exit_budget_is_missing(self):
        for iron_uses, stone_uses in ((1, 131), (10, 2)):
            with self.subTest(iron_uses=iron_uses, stone_uses=stone_uses):
                world, ex, state, _ = self._deep_sealed_branch(
                    iron_uses=iron_uses, stone_uses=stone_uses, stone_count=1,
                )
                world.held = "stone_pickaxe"  # The held mirror must not inflate exit stock.
                world.items.update(cobblestone=3, oak_log=1)
                with self.assertRaisesRegex(MiningToolUnavailable, "出口"):
                    drive(MineDiamond(count=1), ex, state)
                self.assertEqual(ex.acts, [])

    def _daytime_shelter_trail(self):
        world, ex, state = self._sealed_diamond_pit()
        landing = (0.5, -54.0, 1.5)
        for y in (-54, -53, -52):
            world.blocks[(0, y, 1)] = "air"
        world.st.update(pos=list(landing), is_day=True, time_of_day=1000)
        state.set_status(world.status())
        record_mine_trail(state, (START, landing), scope=state.world_scope(), extend=True, shelter=True)
        return world, ex, state

    def test_daylight_pit_with_no_exit_plan_blocks_and_cools_without_digging_blindly(self):
        world, ex, state = self._sealed_diamond_pit()
        world.st.update(is_day=True, time_of_day=1000)
        state.set_status(world.status())
        skill = MineDiamond(count=1)

        self.assertIn("拆封离坑", skill.blocked(state))
        self.assertFalse(skill.can_start(state))
        for cooling in (False, True):
            with self.assertRaisesRegex(Replan, "黎明出洞未完成.*安全出口"):
                drive(MineDiamond(count=1), ex, state)
            self.assertEqual(MineDiamond(count=1).is_cooling(state), cooling)
        self.assertEqual(ex.acts, [])
        self.assertTrue(state.is_in_sealed_shelter())

    def test_daylight_sealed_pit_exits_before_ordinary_diamond_descent(self):
        world, ex, state = self._sealed_diamond_pit(pick_uses=100)
        first, exit_cell, landing = (1, -52, 0), (2, -51, 0), (3, -52, 0)
        ore = (3, -51, 1)
        cap = (0, -51, 0)
        world.st.update(is_day=True, time_of_day=600)
        state.set_status(world.status())
        state.set_sealed_shelter({
            **state.get_sealed_shelter(), "entrance": cap, "exit_cells": (first, exit_cell),
            "exit_plan": {"mode": "dig2", "stand_y": -53, "cap_cell": cap},
        })
        for x in (0, 1, 2):
            for y in (-50, -49):
                world.blocks.pop((x, y, 0), None)
        world.blocks.pop(exit_cell)
        # Leave the shelter mouth open above, but provide a dry stair and enclosed ore face below it.
        world.blocks.update({(x, y, z): "deepslate" for x in (4, 5)
                             for y in range(-54, -48) for z in range(-1, 3)})
        world.blocks[ore] = "deepslate_diamond_ore"
        world.exposures[landing] = (ore,)
        skill = MineDiamond(count=1)

        self.assertEqual(skill.blocked(state), "")
        self.assertTrue(skill.can_start(state))
        steps = drive(skill, ex, state)

        self.assertEqual([tuple(map(floor, row["pos"])) for row in steps if row["op"] == "move_to"],
                         [first, exit_cell, landing])
        self.assertNotIn(cap, world.blocks)
        self.assertIsNone(state.get_sealed_shelter())
        self.assertEqual(state.count("diamond"), 1)

    def test_daylight_mines_diamonds_in_old_shelter_trail(self):
        world, ex, state = self._daytime_shelter_trail()
        ore = (0, -53, 2)
        world.blocks[ore] = "deepslate_diamond_ore"
        world.exposed.append(ore)
        skill = MineDiamond(count=1)

        self.assertEqual(skill.blocked(state), "")
        with patch("mcagent.skills.diamond.card_hit") as hit:
            steps = drive(skill, ex, state)

        self.assertEqual([tuple(step["pos"]) for step in steps if step["op"] == "dig"], [ore])
        self.assertEqual(state.count("diamond"), 1)
        self.assertEqual(world.blocks[(0, -51, 0)], "cobblestone")
        self.assertTrue(any(call.args[0] == "C-778" for call in hit.call_args_list))

    def test_daylight_crafts_diamond_pickaxe_in_old_shelter_trail(self):
        world, ex, state = self._daytime_shelter_trail()
        table = (1, -53, 1)
        world.items.update(diamond=3, stick=2)
        world.blocks[table] = "crafting_table"
        world.exposed.append(table)
        world.queue("craft", _craft)

        with patch("mcagent.skills.diamond.card_hit") as hit:
            steps = drive(CraftDiamondGear(item="diamond_pickaxe"), ex, state)

        self.assertEqual([step["op"] for step in steps], ["craft"])
        self.assertEqual(state.count("diamond_pickaxe"), 1)
        self.assertEqual(world.blocks[(0, -51, 0)], "cobblestone")
        self.assertTrue(any(call.args[0] == "C-778" for call in hit.call_args_list))
        world.assert_exhausted()

    def test_night_mining_rejects_unknown_stance_even_near_primary_shaft(self):
        for floor_name in ("stone", "dirt_path"):
            with self.subTest(floor_name=floor_name):
                world = DiamondWorld(items={IRON: 1}, held=IRON, picks={IRON: 20},
                                     blocks={(0, -54, 0): floor_name, (1, -54, 0): "stone"})
                world.st.update({"is_day": False, "time_of_day": 14000})
                ex, state = world.session()
                memo_for(state).set_mine_shaft((2, 12, 0), lowest_y=-58, lowest_pos=(2, -58, 0))
                self.assertFalse(diamond_night_site(state, state.st))
                self.assertIn("夜间", MineDiamond.blocked(state))
                with self.assertRaisesRegex(Replan, "夜间"):
                    drive(MineDiamond(count=1), ex, state)
                self.assertEqual(ex.acts, [])

    def test_dusk_on_new_dry_stair_continues_to_diamond_layer(self):
        first_landing, bottom, ore = (1, -56, 0), (3, -58, 0), (3, -57, 1)
        for hostile in (False, True):
            with self.subTest(hostile=hostile):
                blocks = {(x, y, z): "deepslate" for x in range(-2, 6)
                          for y in range(-61, -51) for z in range(-2, 3)}
                blocks.update({(0, -55, 0): "air", (0, -54, 0): "air", ore: "deepslate_diamond_ore"})
                world = ProspectWorld(start=(0.5, -55, 0.5), blocks=blocks, exposures={bottom: (ore,)})
                world.st.update(is_day=True, time_of_day=12599)
                ex, state = world.session()
                # An unrelated, deeper primary shaft cannot vouch for our new staircase.
                memo_for(state).set_mine_shaft((30, 30, 0), lowest_y=-59, lowest_pos=(30, -59, 0))

                def at_dusk():
                    skill = MineDiamond(count=1)
                    while not skill.step(ex, state):
                        if skill.last["op"] == "move_to" and tuple(map(floor, world.st["pos"])) == first_landing:
                            world.st.update(is_day=False, time_of_day=12600)
                            if hostile:
                                world.st["nearest_hostile"] = {"name": "zombie", "dist": 5}
                            state.set_status(world.status())
                        yield skill.last

                if hostile:
                    with self.assertRaisesRegex(Replan, "夜间矿道作业有同层近敌或未确认隔层"):
                        drive(at_dusk(), ex)
                    self.assertEqual(ex.acts, ["dig", "dig", "dig", "move_to"])
                else:
                    steps = drive(at_dusk(), ex)
                    landings = [tuple(map(floor, row["pos"])) for row in steps if row["op"] == "move_to"]
                    self.assertEqual(landings, [first_landing, (2, -57, 0), bottom])
                    self.assertEqual(state.count("diamond"), 1)

    def test_dusk_below_mining_health_threshold_still_seals_a_safe_recorded_tread(self):
        route = ((-2, 4, 0), (-1, 3, 0), (0, 3, 0))
        rear_plugs = ((-1, 3, 0), (-1, 4, 0))
        for hostile in (False, True):
            with self.subTest(hostile=hostile):
                blocks = {(x, y, z): "stone" for x in range(-4, 4)
                          for y in range(0, 10) for z in range(-3, 4)}
                for x, y, z in route:
                    blocks[x, y, z] = blocks[x, y + 1, z] = "air"
                world = ProspectWorld(start=(0.5, 3, 0.5), blocks=blocks, exposures={})
                world.items["cobblestone"] = 8
                # Low health permits sealing the recorded tread; food 7 still bars excavation.
                world.st.update(is_day=True, time_of_day=12599, health=13.8, food=7)
                ex, state = world.session()
                memo_for(state).set_mine_shaft(route[0], lowest_pos=route[-1], route=route)

                skill = MineDiamond(count=1)
                self.assertFalse(skill.step(ex, state))
                self.assertEqual(ex.acts, ["dig"])
                world.st.update(is_day=False, time_of_day=12600)
                if hostile:
                    world.st["nearest_hostile"] = {"name": "zombie", "dist": 11.0}
                state.set_status(world.status())

                if hostile:
                    with self.assertRaisesRegex(Replan, "夜间矿道作业安全条件已变化"):
                        drive(skill, ex, state)
                    self.assertEqual(ex.acts, ["dig"])
                    self.assertIsNone(state.get_sealed_shelter())
                else:
                    drive(skill, ex, state)
                    self.assertTrue(state.is_in_sealed_shelter())
                    self.assertEqual([world.blocks[cell] for cell in rear_plugs], ["cobblestone"] * 2)
                    self.assertEqual(set(ex.acts[1:]), {"place"})

    def test_dusk_at_exposed_stair_entrance_stops_before_next_cut(self):
        world = ProspectWorld(start=(0.5, 64, 0.5), blocks={
            (0, 63, 0): "stone", **{(1, y, 0): "stone" for y in range(62, 66)},
        }, exposures={})
        world.st.update(is_day=True, time_of_day=12599)
        ex, state = world.session()
        skill = MineDiamond(count=1)
        self.assertFalse(skill.step(ex, state))
        self.assertEqual(ex.acts, ["dig"])
        world.st.update(is_day=False, time_of_day=12600)
        state.set_status(world.status())

        with self.assertRaisesRegex(Replan, "夜间矿道作业安全条件已变化"):
            drive(skill, ex, state)
        self.assertEqual(ex.acts, ["dig"])

    def test_night_mine_checks_nearest_hostile_layer_before_digging(self):
        start, ore = (0.5, -40, 0.5), (1, -40, 0)
        rock = {(x, y, z): "deepslate" for x in range(-3, 4)
                for y in range(-44, -36) for z in range(-3, 4)}
        rock.update({(0, -40, 0): "air", (0, -39, 0): "air", ore: "deepslate_diamond_ore"})
        for dy, hurt, blocked in ((7, False, ""), (0, False, "同层近敌"),
                                  (None, False, "未确认隔层"), (7, True, "安全条件已变化")):
            with self.subTest(dy=dy, hurt=hurt):
                world = ProspectWorld(start=start, blocks=rock, exposures={})
                world.exposed.append(ore)
                mob = {"id": 42, "name": "zombie", "dist": 7.0}
                world.st.update(is_day=False, time_of_day=14000, nearest_hostile=mob)
                ex, state = world.session()
                bind_sections(world, state)
                memo_for(state).set_mine_shaft((0, 65, 0), lowest_y=-40, lowest_pos=(0, -40, 0))
                if hurt:
                    state.last_hurt_at = monotonic()
                    state.last_hurt_info = {"source": "mob_attack"}
                else:
                    rows = [] if dy is None else [{**mob, "pos": [7.5 if dy == 0 else 0.5, -40 + dy, 0.5]}]
                    if dy == 0:
                        # Same layer with a clear head ray must still stop.
                        for x in range(1, 4):
                            world.blocks.pop((x, -39, 0))
                    world.get_entities = lambda **_: {"entities": rows}
                if blocked:
                    with self.assertRaisesRegex(Replan, blocked):
                        drive(MineDiamond(count=1), ex, state)
                    self.assertEqual(ex.acts, [])
                else:
                    drive(MineDiamond(count=1), ex, state)
                    self.assertNotIn(ore, world.blocks)
                    self.assertEqual(state.count("diamond"), 1)
                    self.assertTrue(diamond_night_site(state, state.st))
                world.assert_exhausted()

    def test_shallow_night_shaft_unisolated_zombie_cools_only_current_stance(self):
        origin, entry = (0, 60, 0), (0, 63, -3)
        world = ProspectWorld(start=(0.5, 60, 0.5), blocks={
            (0, 59, 0): "stone", (0, 62, 0): "stone",
            (2, 60, 0): "stone",  # Feet screened, head ray open.
        }, exposures={})
        zombie = {"id": 42, "name": "zombie", "pos": [7.5, 60.0, 0.5], "dist": 7.0}
        world.st.update(is_day=False, time_of_day=14000, nearest_hostile=zombie)
        world.get_entities = lambda **_: {"entities": [zombie]}
        ex, state = world.session()
        bind_sections(world, state)
        memo_for(state).set_mine_shaft(entry, lowest_pos=origin)
        with patch("mcagent.skills.diamond.monotonic", return_value=100.0) as clock:
            with self.assertRaisesRegex(EnvBlocked, "同层近敌或未确认隔层") as stopped:
                drive(MineDiamond(count=1), ex, state)
            self.assertEqual((stopped.exception.wake_on, stopped.exception.retry_after_s), ("cooldown", 45.0))
            self.assertEqual(ex.acts, [])
            world.st.pop("nearest_hostile")
            state.set_status(world.status())
            clock.return_value = 144.9
            self.assertFalse(diamond_night_site(state, state.st))
            clock.return_value = 145.0
            self.assertTrue(diamond_night_site(state, state.st))
        world.assert_exhausted()

    def test_shallow_sealed_pit_checks_nearby_zombie_on_fresh_descent(self):
        root, landing = (0.5, 61, 0.5), (0, 60, 1)
        zombie = {"id": 42, "name": "zombie", "pos": [7.5, 62.0, 1.5]}
        for covered in (False, True):
            for isolated in (False, True):
                with self.subTest(covered=covered, isolated=isolated):
                    blocks = {(x, y, z): "stone" for x in range(-3, 8)
                              for y in range(58, 66) for z in range(-3, 5)}
                    blocks.update({(0, 61, 0): "air", (0, 62, 0): "air", (-1, 60, 0): "bedrock"})
                    world = ProspectWorld(start=root, blocks=blocks, exposures={})
                    world.st.update(is_day=False, time_of_day=14000)
                    world.queue("get_entities", {"entities": []})  # Initial seal surroundings check.
                    ex, state = world.session()
                    bind_sections(world, state)
                    state.set_sealed_shelter({
                        "kind": "dig2", "dim": "overworld", "pos": root, "cap": (0, 63, 0),
                        "exit_cells": ((1, 62, 0), (2, 63, 0)), "exit_pick_uses": 5,
                        "mining_exhausted": True,
                    })
                    skill = MineDiamond(count=1)
                    self.addCleanup(skill.abort)
                    skill.covered_mining = skill.start_from_shelter = covered
                    while not skill.step(ex, state):
                        if skill.last["op"] == "move_to":
                            self.assertEqual(tuple(map(floor, world.st["pos"])), landing)
                            break
                    else:
                        self.fail("采钻未下到浅井台阶")
                    world.st["nearest_hostile"] = zombie
                    before = len(ex.acts)
                    if not isolated:
                        for x in range(1, 7):
                            for y in range(60, 65):
                                world.blocks.pop((x, y, 1))
                    with patch.object(world, "get_entities", return_value={"entities": [zombie]}):
                        if isolated:
                            while len(ex.acts) == before and not skill.step(ex, state):
                                pass
                            self.assertEqual(ex.acts[before:], ["dig"])
                        else:
                            with self.assertRaisesRegex(EnvBlocked, "同层近敌或未确认隔层"):
                                drive(skill, ex, state)
                            self.assertEqual(ex.acts[before:], [])
                            self.assertIsNotNone(shelter_mining_safety_pause(state, state.get_sealed_shelter()))
                            world.st["pos"] = list(root)
                            world.st.pop("nearest_hostile")
                            state.set_status(world.status())
                            self.assertFalse(diamond_night_site(state, state.st))

    def test_night_wall_does_not_waive_point_blank_creeper_or_recent_hurt(self):
        for name, distance, hurt in (("creeper", 2.9, False), ("zombie", 7.0, True)):
            with self.subTest(name=name, hurt=hurt):
                world = ProspectWorld(start=(0.5, 60, 0.5), blocks={
                    (0, 59, 0): "stone", (0, 62, 0): "stone",
                    (1, 60, 0): "stone", (1, 61, 0): "stone",
                }, exposures={})
                mob = {"id": 42, "name": name, "pos": [0.5 + distance, 60, 0.5], "dist": distance}
                world.st.update(is_day=False, time_of_day=14000, nearest_hostile=mob)
                ex, state = world.session()
                memo_for(state).set_mine_shaft((0, 63, -3), lowest_pos=(0, 60, 0))
                now = monotonic()
                if hurt:
                    state.last_hurt_at = now - 3.5
                    state.last_hurt_info = {"source": "mob_attack"}
                with (patch("mcagent.runtime.time.monotonic", return_value=now),
                      self.assertRaisesRegex(EnvBlocked, "同层近敌或未确认隔层")):
                    drive(MineDiamond(count=1), ex, state)
                self.assertEqual(ex.acts, [])

    def test_sealed_pit_descends_without_adopting_or_creating_main_shaft(self):
        for other_shaft in (False, True):
            with self.subTest(other_shaft=other_shaft):
                world, ex, state = self._sealed_diamond_pit()
                landing, ore = (0, -54, 1), (0, -53, 2)
                world.blocks[ore] = "deepslate_diamond_ore"
                world.exposures[landing] = (ore,)
                memo = memo_for(state)
                if other_shaft:
                    memo.set_mine_shaft((30, -51, 0), lowest_y=-58, lowest_pos=(37, -58, 0))
                primary = memo.get_mine_shaft()
                self.assertTrue(diamond_night_site(state, state.st))
                world.queue("get_entities", {"entities": []})

                steps = drive(MineDiamond(count=1), ex, state)

                self.assertEqual([tuple(row["pos"]) for row in steps if row["op"] == "dig"],
                                 [(0, -52, 1), (0, -53, 1), landing, ore])
                self.assertEqual(world.picks[IRON], 16)
                self.assertEqual(world.blocks[(0, -51, 0)], "cobblestone")
                self.assertEqual(world.blocks[(1, -52, 0)], "deepslate")
                self.assertEqual(memo.get_mine_shaft(), primary)
                self.assertEqual(list(recorded_mine_waypoints(state)), [])
                self.assertEqual(list(recorded_mine_waypoints(state, shelter=True)), [[START, (0.5, -54.0, 1.5)]])
                retreat = drive(return_to_surface_from_mine(ex, state), ex)
                self.assertEqual([(row["op"], row["pos"]) for row in retreat], [("move_to", list(START))])
                self.assertEqual(world.blocks[(0, -51, 0)], "cobblestone")
                world.assert_exhausted()

    def test_sealed_pit_registers_a_deep_staircase_without_opening_the_cap(self):
        root = (0, 28, 0)
        cap = (0, 30, 0)
        route = [root, *((0, 28 - step, step) for step in range(1, 13))]
        ore = (1, 16, 12)
        for covered in (False, True):
            with self.subTest(covered=covered):
                width = 1 if covered else 2
                blocks = {(x, y, z): "stone" for x in range(-width, width + 1)
                          for y in range(14, 33) for z in range(-2, 15)}
                blocks.update({root: "air", (0, 29, 0): "air", cap: "cobblestone", ore: "deepslate_diamond_ore",
                               (2, 16, 12): "stone"})
                world = ProspectWorld(start=(0.5, 28, 0.5), blocks=blocks, exposures={route[-1]: (ore,)})
                world.st.update(is_day=False, time_of_day=14000)
                ex, state = world.session()
                state.set_sealed_shelter({
                    "kind": "dig2", "dim": "overworld", "pos": root, "cap": cap,
                    "exit_cells": ((1, 29, 0), (2, 30, 0)), "exit_pick_uses": 5, "mining_exhausted": True,
                })
                world.queue("get_entities", {"entities": []})
                skill = MineDiamond(count=1)
                skill.covered_mining = skill.start_from_shelter = covered

                drive(skill, ex, state)

                shaft = memo_for(state).get_mine_shaft()
                saved = saved_shaft_route(shaft)
                self.assertEqual(saved[:len(route)], route)
                self.assertLessEqual(shaft["lowest_y"], 16)
                self.assertEqual(shaft["lowest_pos"], list(saved[-1]))
                self.assertEqual(world.blocks[cap], "cobblestone")
                self.assertEqual(state.count("diamond"), 1)

    def test_covered_stair_spends_stone_pick_and_keeps_the_last_iron_uses(self):
        root, cap = (0, 28, 0), (0, 30, 0)
        blocks = {(x, y, z): "andesite" if z >= 5 else "stone" for x in range(-1, 2)
                  for y in range(20, 33) for z in range(-2, 15)}
        blocks.update({root: "air", (0, 29, 0): "air", cap: "cobblestone"})
        world = ProspectWorld(start=(0.5, 28, 0.5), blocks=blocks, exposures={})
        world.items[STONE], world.picks[STONE] = 1, 50
        world.picks[IRON] = 2
        world.st.update(is_day=False, time_of_day=14000)
        ex, state = world.session()
        state.set_sealed_shelter({
            "kind": "dig2", "dim": "overworld", "pos": root, "cap": cap,
            "exit_cells": ((1, 29, 0), (2, 30, 0)), "exit_pick_uses": 1, "mining_exhausted": True,
        })
        world.queue("get_entities", {"entities": []})
        skill = MineDiamond(count=1)
        skill.covered_mining = skill.start_from_shelter = True

        with self.assertRaises(EnvBlocked) as stopped:
            drive(skill, ex, state)
        self.assertNotIsInstance(stopped.exception, MiningToolUnavailable)

        digs = [req for op, req in world.calls if op == "dig" and req.get("collect") is False]
        self.assertGreater(len(digs), 15)
        self.assertEqual({req.get("tool") for req in digs}, {STONE})
        self.assertEqual(world.picks[IRON], 2)
        self.assertEqual(world.picks[STONE], 50 - len(digs))
        self.assertEqual(world.blocks[cap], "cobblestone")

    def test_guarded_conservation_pick_keeps_stone_when_iron_covers_the_exit_reserve(self):
        world = ProspectWorld(start=(0.5, -20, 0.5), blocks={(0, -21, 0): "deepslate"}, exposures={})
        world.items[STONE] = 1
        world.picks.update({IRON: 250, STONE: 12})
        _, state = world.session()
        state.set_sealed_shelter({
            "kind": "dig2", "dim": "overworld", "pos": (0, -20, 0), "cap": (0, -19, 0),
            "exit_cells": ((1, -19, 0),), "exit_pick_uses": 5,
        })
        allowed = frozenset((IRON, STONE))

        self.assertEqual(select_conservation_pick(state, "stone", allowed, guarded=True), STONE)
        for stone_uses in (17, 18):
            with self.subTest(stone_uses=stone_uses):
                world.picks[STONE] = stone_uses
                state.set_inventory(world.inventory())
                self.assertEqual(select_conservation_pick(state, "stone", allowed, guarded=True), STONE)
        # Open-trip work keeps its two-spare rule even when an iron pick covers MIN_EXIT_USES.
        state.set_sealed_shelter(None)
        for stone_uses in (17, 18):
            with self.subTest(open_trip_stone_uses=stone_uses):
                world.picks[STONE] = stone_uses
                state.set_inventory(world.inventory())
                self.assertIsNone(select_conservation_pick(state, "stone", allowed, guarded=True))

    def test_surface_reenters_deep_shaft_a_hundred_blocks_away(self):
        start, entry = (0.5, 72, 0.5), (100, 72, 0)
        route = [(100 + n, 72 - n, 0) for n in range(72)]
        tip = route[-1]
        ore = (tip[0], tip[1], 1)
        blocks = {(x, 71, 0): "stone" for x in range(101)}
        blocks.update({(x, y - 1, z): "stone" for x, y, z in route})
        blocks[ore] = "deepslate_diamond_ore"
        world = ProspectWorld(start=start, blocks=blocks, exposures={tip: (ore,)})
        ex, state = world.session()
        memo_for(state).set_mine_shaft(entry, lowest_pos=tip, route=route)

        steps = drive(MineDiamond(count=1), ex, state)

        landings = [tuple(map(floor, row["pos"])) for row in steps if row["op"] == "move_to"]
        self.assertIn(entry, landings)
        self.assertEqual(landings[-1], tip)
        self.assertEqual([tuple(row["pos"]) for row in steps if row["op"] == "dig"], [ore])
        self.assertEqual(state.count("diamond"), 1)

    def test_surface_approaches_distant_camp_mouth_without_discarding_another_shaft(self):
        entry = (100, 72, 0)
        for recorded in (None, entry, (200, 72, 0)):
            with self.subTest(recorded=recorded):
                world = ProspectWorld(start=(0.5, 72, 0.5),
                                      blocks={(x, 71, 0): "stone" for x in range(101)}, exposures={})
                ex, state = world.session()
                memo = memo_for(state)
                memo.set_camp(entry, mine_entry=entry)
                if recorded == entry:
                    memo.set_mine_shaft(entry)
                elif recorded is not None:
                    memo.set_mine_shaft(recorded, lowest_pos=(201, 1, 0))
                old_shaft = memo.get_mine_shaft()

                def approach_only():
                    with closing(MineDiamond(count=1).run(ex, state)) as flow:
                        for step in flow:
                            yield step
                            if step["op"] == "move_to" and dist(state.pos, (100.5, 72, 0.5)) <= 2:
                                return

                drive(approach_only(), ex)

                self.assertLessEqual(dist(state.pos, (100.5, 72, 0.5)), 2)
                self.assertNotIn("dig", ex.acts)
                if old_shaft is not None:
                    self.assertEqual(memo.get_mine_shaft(), old_shaft)

    def test_diamond_cooldown_holds_outward_relocation_near_deep_shaft(self):
        world = ProspectWorld(start=(0.5, 72, 0.5), blocks={(0, 71, 0): "stone"}, exposures={})
        _, state = world.session()
        memo_for(state).set_mine_shaft((100, 72, 0), lowest_pos=(101, 1, 0))
        now = 100.0
        planner = RulePlanner(clock=lambda: now)
        error = EnvBlocked("浅层起井受阻", missing_predicate="reachable_diamond",
                           searched_volume="当前地表站位", wake_on="cooldown", retry_after_s=30)
        planner.record_environment_block(MineDiamond(count=1), error, state)
        scout = make("scout_island", {"radius": 36})

        choice = planner._campaign_explore_decision(state, scout, "外迁", None)

        self.assertIsNone(choice.skill)
        self.assertEqual(choice.cooldown_remaining_s, 30)
        self.assertEqual(choice.idle_wake_on, "cooldown_expired")
        self.assertIsNone(planner.make_relocate_skill(state))

        world.st["pos"] = [-60.5, 72.0, 0.5]
        state.set_status(world.status())
        self.assertIs(planner._campaign_explore_decision(state, scout, "外迁", None).skill, scout)

        world.st["pos"] = [0.5, 72.0, 0.5]
        state.set_status(world.status())
        now = 130.0
        self.assertIs(planner._campaign_explore_decision(state, scout, "外迁", None).skill, scout)

    def test_sealed_pit_checks_cap_at_dispatch_and_between_cuts(self):
        cap = (0, -51, 0)
        for broken_at_start in (True, False):
            with self.subTest(broken_at_start=broken_at_start):
                world, ex, state = self._sealed_diamond_pit(cap="air" if broken_at_start else "cobblestone")
                skill = MineDiamond(count=1)
                if not broken_at_start:
                    world.queue("get_entities", {"entities": []})
                    self.assertFalse(skill.step(ex, state))
                    world.blocks[cap] = "air"
                    world.invalidate_block_cache(cap)
                with self.assertRaisesRegex(Replan, "封口"):
                    drive(skill, ex, state)
                self.assertEqual(ex.acts, [] if broken_at_start else ["dig"])

    def test_sealed_pit_cannot_spend_exit_reserve_on_descent(self):
        world, ex, state = self._sealed_diamond_pit(pick_uses=8)
        world.queue("get_entities", {"entities": []})
        with self.assertRaisesRegex(MiningToolUnavailable, "出口"):
            drive(MineDiamond(count=1), ex, state)
        self.assertEqual(ex.acts, [])
        world.assert_exhausted()

    def test_sealed_pit_refuses_open_caves_and_never_plugs_water(self):
        world, ex, state = self._sealed_diamond_pit()
        world.blocks.update({(0, -54, 1): "water", (-2, -53, 0): "cave_air",
                             (0, -53, -2): "cave_air"})
        # Other than the capped column, the fourth neighboring column is reserved for exit.
        world.items["cobblestone"] = 4
        world.queue("get_entities", {"entities": []})
        with self.assertRaises(EnvBlocked):
            drive(MineDiamond(count=1), ex, state)
        self.assertEqual(ex.acts, [])
        self.assertIsNone(memo_for(state).get_mine_shaft())

    def test_sealed_pit_resume_keeps_exit_reserve_below_original_stance(self):
        world, ex, state = self._sealed_diamond_pit(pick_uses=5)
        landing, ore = (0.5, -54.0, 1.5), (0, -53, 2)
        for y in (-54, -53, -52):
            world.blocks[(0, y, 1)] = "air"
        world.blocks[ore] = "deepslate_diamond_ore"
        world.exposed.append(ore)
        world.st["pos"] = list(landing)
        state.set_status(world.status())
        record_mine_trail(state, (START, landing), scope=state.world_scope(), extend=True, shelter=True)

        self.assertTrue(diamond_night_site(state, state.st))
        with self.assertRaisesRegex(MiningToolUnavailable, "出口"):
            drive(MineDiamond(count=1), ex, state)
        self.assertEqual(ex.acts, [])

    def test_sealed_pit_checks_exit_reserve_between_branch_cuts(self):
        world, ex, state = self._sealed_diamond_pit(pick_uses=8)
        for x, z in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            world.blocks[(x, -55, z)] = "air"  # Flat dry floor, but no lower stair.
        world.blocks[(0, -53, 2)] = "bedrock"
        world.queue("get_entities", {"entities": []})

        with self.assertRaisesRegex(MiningToolUnavailable, "出口"):
            drive(MineDiamond(count=4), ex, state)

        digs = [tuple(args["pos"]) for op, args in world.calls if op == "dig"]
        self.assertEqual(digs, [(0, -52, 1), (0, -53, 1)])
        self.assertEqual(world.picks[IRON], 6)
        self.assertEqual(world.blocks[(0, -51, 0)], "cobblestone")

    def test_deep_primary_branch_reuse_without_chasing_remote_ore(self):
        entry, bottom, ore = (0, -54, -4), (0, -58, 0), (-2, -57, 0)
        route = [(0.5, -54.0 - step, -3.5 + step) for step in range(5)]
        for reenter in (False, True):
            with self.subTest(reenter=reenter):
                blocks = {(x, y, z): "deepslate" for x in range(-4, 4)
                          for y in range(-60, -52) for z in range(-5, 4)}
                blocks[ore] = "deepslate_diamond_ore"
                for x, y, z in (tuple(map(floor, point)) for point in route):
                    blocks[x, y, z] = blocks[x, y + 1, z] = "air"
                world = ProspectWorld(start=route[0 if reenter else -1], blocks=blocks,
                                      exposures={(-1, -58, 0): (ore,)})
                if not reenter:
                    world.st.update({"is_day": False, "time_of_day": 14000})
                ex, state = world.session()
                memo = memo_for(state)
                memo.set_mine_shaft(entry, lowest_y=-58, lowest_pos=bottom, heading=(0, 1))
                if not reenter:
                    cool_shaft_entry(state, entry, dimension="overworld")
                    self.assertTrue(shaft_entry_cooling(state, entry, dimension="overworld"))
                    self.assertTrue(diamond_night_site(state, state.st))
                record_mine_trail(state, route, scope=state.world_scope(), dry_descent=True, surface_entry=True)
                memo.mark_reachable((30, -58, 0), category="diamond_ore", block="deepslate_diamond_ore")
                rib = (-0.5, -58.0, 0.5)

                with patch("mcagent.skills.diamond.card_hit") as hit:
                    steps = drive(MineDiamond(count=1), ex, state)

                self.assertEqual([tuple(row["pos"]) for row in steps if row["op"] == "dig"],
                                 [(-1, -57, 0), (-1, -58, 0), ore])
                self.assertEqual([tuple(row["pos"]) for row in steps if row["op"] == "move_to"],
                                 ([route[-1]] if reenter else []) + [rib])
                self.assertEqual(list(recorded_mine_waypoints(state)), [route, [*route, rib]])
                self.assertEqual(memo.get_mine_shaft()["branch_index"], {"-58": 1})
                self.assertTrue(any(call.args[0] == "C-475" for call in hit.call_args_list))

    def test_mine_trail_only_accepts_flat_extensions_connected_by_verified_steps(self):
        _, state = DiamondWorld().session()
        scope = state.world_scope()
        root, tail = (0.5, -51.0, -1.5), (0.5, -53.0, 0.5)
        route = (root, (0.5, -52.0, -0.5), tail)
        record_mine_trail(state, route, scope=scope, dry_descent=True, surface_entry=True)
        record_mine_trail(state, (tail, (9.5, -53.0, 0.5)), scope=scope, extend=True)
        record_mine_trail(state, ((4.5, -52.0, -0.5), (4.5, -53.0, 0.5)), scope=scope, dry_descent=True)
        self.assertEqual(list(recorded_mine_waypoints(state)), [list(route)])
        branch = (1.5, -53.0, 0.5)
        record_mine_trail(state, (tail, branch), scope=scope, extend=True)
        self.assertEqual(list(recorded_mine_waypoints(state)), [list(route), [*route, branch]])
        fork = (1.5, -52.0, -0.5)
        record_mine_trail(state, (route[1], fork), scope=scope, extend=True)
        self.assertEqual(list(recorded_mine_waypoints(state)), [list(route), [*route, branch], [*route[:2], fork]])

    def test_midlevel_hollow_detour_through_copper_rejoins_descent_and_records_return_trail(self):
        start = (1, 12, 0)
        upper = [(1, 11, -1), (0, 10, -1), (0, 9, 0)]
        detour = [(-1, 9, 0), (-2, 9, 0)]
        lower = [(-3, 8, 0), (-4, 7, 0), (-5, 6, 0)]
        hint, ore = (-11, 1, 0), (-5, 6, 1)
        blocks = {(x, y, z): "stone" for x in range(-12, 4)
                  for y in range(0, 16) for z in range(-3, 4)}
        # Force the first three stairs to turn around the middle stance. Its
        # east and north columns are then visited, west and south overlook air.
        holes = (start, (1, 13, 0), (2, 10, 0), (0, 10, 0), (1, 10, 1),
                 (1, 9, -2), (2, 9, -1), (-1, 8, -1), (0, 8, -2),
                 (-1, 7, 0), (0, 7, 1), (-2, 7, 0),
                 (-11, 1, 1), (-5, 7, 1),  # Hint points downhill but stays out of the near-ore band.
                 *((x, 7, z) for x in (-2, -1) for z in (-1, 1)),
                 *((x, y - 2, z) for x, y, _ in lower for z in (-1, 1)))
        blocks.update(dict.fromkeys(holes, "air"))
        blocks[hint] = blocks[ore] = "deepslate_diamond_ore"
        copper = detour[0]
        copper_head = (copper[0], copper[1] + 1, copper[2])
        blocks[copper_head] = blocks[copper] = "copper_ore"

        class CollectMovesWorld(ProspectWorld):
            def dig(self, pos, collect=True, *, tool=None, stop_on=None):
                result = super().dig(pos, collect, tool=tool, stop_on=stop_on)
                if collect and tuple(pos) == copper:
                    # As in the recorded gateway response, pickup enters the cut tread.
                    x, y, z = copper
                    self.st["pos"] = [x + 0.5, y, z + 0.5]
                return result

        world = CollectMovesWorld(start=(1.5, 12, 0.5), blocks=blocks,
                                  exposures={upper[-1]: (hint,), lower[-1]: (ore,)},
                                  side_drops={copper: "raw_copper"})
        ex, state = world.session()

        detour_cuts = [((x, y + 1, z), (x, y, z)) for x, y, z in detour]
        section_reads = []

        def section_blocks(_, cells):
            if cells not in detour_cuts:
                return {}
            section_reads.append(cells)
            return {cell: {"name": world.blocks[cell], "diggable": True} for cell in cells}

        with (
            patch("mcagent.skills.diamond.section_mining_blocks", side_effect=section_blocks),
            patch("mcagent.skills.diamond.observe_block", side_effect=AssertionError("unexpected point read")),
        ):
            steps = drive(MineDiamond(count=1), ex, state)
        self.assertEqual(section_reads, detour_cuts)

        route = upper + detour + lower
        self.assertEqual([tuple(map(floor, row["pos"])) for row in steps if row["op"] == "move_to"], route)
        self.assertEqual(world.items.get("raw_copper"), 1)  # Picked up on the checked move.
        self.assertEqual(state.count("diamond"), 1)
        self.assertEqual([tuple(map(floor, pos)) for pos in next(recorded_mine_waypoints(state))],
                         [start, *route])
        self.assertEqual(memo_for(state).get_mine_shaft()["lowest_pos"], list(lower[-1]))

    def test_middle_hollow_after_69_stairs_resumes_descent_before_fishbone(self):
        for obstacle in ("air", "water"):
            with self.subTest(obstacle=obstacle):
                tip_y = -2
                upper = [(x, 67 - x, 0) for x in range(1, 70)]
                blocks = {(x, y, z): "deepslate" for x in range(66, 74)
                          for y in range(-6, 2) for z in range(-2, 5)}
                for x, y, z in [(0, 67, 0), *upper]:
                    blocks[x, y - 1, z] = "stone"
                    blocks.update({(x, y + dy, z): "air" for dy in (0, 1, 2)})
                blocks.update({(69, -4, -1): "air", (69, -4, 1): "air", (70, -4, 0): obstacle})
                if obstacle == "water":
                    detour, lower, ore = (69, -2, 1), (69, -3, 2), (69, -2, 3)
                else:
                    detour, lower, ore = (70, -2, 0), (71, -3, 0), (71, -2, 1)
                blocks[ore] = "deepslate_diamond_ore"
                world = ProspectWorld(start=(0.5, 67.0, 0.5), blocks=blocks, exposures={lower: (ore,)})
                ex, state = world.session()

                steps = drive(MineDiamond(count=1), ex, state, max_steps=500)

                moves = [tuple(map(floor, row["pos"])) for row in steps if row["op"] == "move_to"]
                self.assertEqual(moves, [*upper, detour, lower])
                self.assertEqual(state.count("diamond"), 1)
                if obstacle == "air":
                    blocked = next(row["result"]["reasons"] for row in steps
                                   if row["op"] == "descent_blocked" and row["result"]["y"] == tip_y)
                    self.assertEqual(blocked, dict(east="landing_air", south="landing_air",
                                                   north="landing_air", west="visited"))
                self.assertFalse(any(op == "find_blocks" and args["y"] == tip_y and args["radius"] == 6
                                     and DIAMOND_ORES.intersection(args["types"]) for op, args in world.calls))

    def test_midlevel_visited_dead_end_crosses_dry_treads_before_resuming_descent(self):
        for prefix, flooded, detour in ((1, False, False), (2, False, False), (2, True, False), (2, False, True)):
            with self.subTest(prefix=prefix, flooded=flooded, detour=detour):
                tip_y = -16
                columns = [(0, -2), (0, -1), (-1, -1), (-1, 0), (-1, 1),
                           (0, 1), (1, 1), (1, 0), (0, 0)][2 - prefix:]
                upper = [(x, tip_y + max(0, len(columns) - i - 1 - detour), z)
                         for i, (x, z) in enumerate(columns)]
                bridge = [(0, tip_y, -n) for n in range(1, prefix + 2)]
                lower, ore = (0, tip_y - 1, -prefix - 2), (1, tip_y, -prefix - 2)
                blocks = {(x, y, z): "bedrock" for x in range(-3, 4) for y in range(-21, -2)
                          for z in range(-7, 4)}
                for x, y, z in (*upper, lower):
                    blocks.update({(x, y + dy, z): "stone" for dy in (-1, 0, 1, 2, 3)})
                x, y, z = upper[0]
                blocks[x, y, z] = blocks[x, y + 1, z] = "air"
                openings = {}
                for x, y, z in bridge:
                    blocks[x, y - 1, z] = "stone"
                    blocks[x, y + 2, z] = "stone"
                    blocks[x, y, z] = blocks[x, y + 1, z] = "air"
                if detour:
                    # Expose the passage only after the ordinary detour reaches the new tip.
                    # Otherwise its open entrance is vetoed as a cave breach before the detour.
                    entrance = (bridge[0], diamond._above(bridge[0], 1))
                    blocks.update(dict.fromkeys(entrance, "stone"))
                    openings[upper[-1]] = entrance
                if flooded:
                    # Head and feet are clear, but the crossing is no longer supported.
                    blocks[0, -17, -1] = "water"
                blocks[ore] = "deepslate_diamond_ore"
                world = ProspectWorld(start=diamond._center(upper[0]), blocks=blocks, exposures={lower: (ore,)},
                                      openings=openings)
                ex, state = world.session()

                if flooded:
                    with self.assertRaises(EnvBlocked) as blocked:
                        drive(MineDiamond(count=1), ex, state)
                    for side in ("east", "west", "south", "north"):
                        self.assertIn(f"{side}=visited", blocked.exception.searched_volume)
                else:
                    drive(MineDiamond(count=1), ex, state)
                moves = [tuple(map(floor, req["pos"])) for op, req in world.calls if op == "move_to"]
                self.assertEqual(moves, upper[1:] + ([] if flooded else [*bridge, lower]))
                self.assertEqual(state.count("diamond"), 0 if flooded else 1)

    def test_visited_dead_end_forks_six_treads_back_across_a_flat_tail(self):
        path = [(x, -10 - x, 0) for x in range(7)] + [(6, -16, 1), (6, -16, 2)]
        fork = path[2]
        retreat = path[2:-1][::-1]
        landing = (fork[0], fork[1] - 1, -1)
        blocks = {(x, y, z): "bedrock" for x in range(-2, 11) for y in range(-19, -6) for z in range(-3, 5)}
        for x, y, z in path:
            blocks[x, y - 1, z] = "stone"
            for dy in (0, 1, 2):
                blocks[x, y + dy, z] = "air"
        x, y, z = landing
        blocks.update({(x, y + dy, z): "stone" for dy in (-1, 0, 1, 2, 3)})
        waypoints = [diamond._center(cell) for cell in path]
        dry_waypoints = waypoints.copy()
        world = ProspectWorld(start=waypoints[-1], blocks=blocks, exposures={})
        ex, state = world.session()

        steps = drive(MineDiamond(count=1)._fork_after_hollow(
            ex, state, path, waypoints, dry_waypoints, {(x, z) for x, _, z in path},
            len(path) - 1, (0, 1), lambda *_args, **_kwargs: None, visited_dead_end=True,
        ), ex)

        moves = [tuple(map(floor, row["pos"])) for row in steps if row["op"] == "move_to"]
        self.assertEqual(moves, [*retreat, landing])
        self.assertEqual(tuple(map(floor, state.pos)), landing)
        self.assertEqual(path[-1], fork)
        self.assertEqual(waypoints, dry_waypoints)
        self.assertEqual(list(map(diamond._cell, dry_waypoints)), path)

    def _midlevel_fork_world(self):
        upper = [(x, 24 - x, 0) for x in range(6)]
        fork = upper[3]
        lower = [(fork[0], fork[1] - n, -n) for n in range(1, fork[1] + 55)]
        # Only the designated stair columns have diggable cuts and solid floors.
        blocks = {(x + dx, y + dy, z + dz): "bedrock" for x, y, z in (*upper, *lower)
                  for dx in range(-2, 3) for dy in range(-2, 4) for dz in range(-2, 3)}
        for x, y, z in (*upper[1:], *lower):
            blocks.update({(x, y + dy, z): "stone" for dy in range(-1, 4)})
        blocks[(0, 23, 0)] = "stone"
        blocks.update({(0, y, 0): "air" for y in range(24, 28)})
        # A hollow cuts off the foot and same-level exits of the final tread.
        for x, z in ((6, 0), (5, -1), (5, 1)):
            blocks.update({(x, y, z): "cave_air" for y in range(17, 21)})
        x, y, z = lower[-1]
        ore = (x + 1, y + 1, z)
        blocks[ore] = "deepslate_diamond_ore"
        return ProspectWorld(start=(0.5, 24.0, 0.5), blocks=blocks, exposures={lower[-1]: (ore,)}), upper, lower

    def test_midlevel_hollow_forks_two_treads_back_and_keeps_return_route(self):
        world, upper, lower = self._midlevel_fork_world()
        ex, state = world.session()

        steps = drive(MineDiamond(count=1), ex, state, max_steps=500)

        moves = [tuple(map(floor, row["pos"])) for row in steps if row["op"] == "move_to"]
        self.assertEqual(moves, [*upper[1:], upper[-2], upper[-3], *lower])
        self.assertEqual(state.pos[1], -54)
        self.assertEqual(state.count("diamond"), 1)
        route = [*upper[:-2], *lower]
        self.assertEqual([tuple(map(floor, wp)) for wp in next(recorded_mine_waypoints(state))], route)
        self.assertEqual(saved_shaft_route(memo_for(state).get_mine_shaft()), route)

    def test_dawn_forks_from_verified_covered_stairs_when_the_tip_is_blocked(self):
        world, upper, lower = self._midlevel_fork_world()
        trail = [(x + 0.5, float(y), z + 0.5) for x, y, z in upper]
        for x, y, z in upper[1:]:
            for dy in (0, 1, 2):
                world.blocks[x, y + dy, z] = "air"
        cap = (0, 26, 0)
        world.blocks[cap] = "cobblestone"
        world.st["pos"] = list(trail[-1])
        ex, state = world.session()
        state.set_sealed_shelter({
            "kind": "dig2", "dim": "overworld", "pos": trail[0], "cap": cap, "departed_for_mine": True,
        })
        record_mine_trail(state, trail, scope=state.world_scope(), shelter=True)

        steps = drive(MineDiamond(count=1), ex, state, max_steps=500)

        moves = [tuple(map(floor, row["pos"])) for row in steps if row["op"] == "move_to"]
        self.assertEqual(moves, [upper[-2], upper[-3], *lower])
        self.assertEqual(state.count("diamond"), 1)
        self.assertEqual(world.blocks[cap], "cobblestone")
        self.assertIn([*upper[:-2], *lower], [
            [tuple(map(floor, wp)) for wp in route] for route in recorded_mine_waypoints(state, shelter=True)
        ])

    def test_midlevel_hollow_does_not_fork_if_retreat_landing_is_unconfirmed(self):
        world, upper, lower = self._midlevel_fork_world()
        ex, state = world.session()
        move = world.move_to

        def stay_at_tip(*args, **kwargs):
            if tuple(map(floor, world.st["pos"])) == upper[-1]:
                return {"pos": kwargs["pos"]}  # Receipt claims success; /status stays at the tip.
            return move(*args, **kwargs)

        with patch.object(world, "move_to", side_effect=stay_at_tip), self.assertRaises(EnvBlocked):
            drive(MineDiamond(count=1), ex, state)

        self.assertEqual(tuple(map(floor, state.pos)), upper[-1])
        self.assertEqual(world.blocks[lower[0]], "stone")
        self.assertEqual([tuple(map(floor, wp)) for wp in next(recorded_mine_waypoints(state))], upper)

    def test_midlevel_hollow_detour_stops_before_unsafe_floor(self):
        for floor_block in ("water", "lava", "air"):
            with self.subTest(floor_block=floor_block):
                blocks = {(0, 8, 0): "stone", (1, 8, 0): "stone", (2, 8, 0): floor_block,
                          **dict.fromkeys(((1, 9, 0), (1, 10, 0), (2, 9, 0), (2, 10, 0)), "stone")}
                world = ProspectWorld(start=(0.5, 9, 0.5), blocks=blocks, exposures={})
                world.items["cobblestone"] = 2  # The detour must not invoke water plugging.
                ex, state = world.session()

                with self.assertRaises(EnvBlocked) as blocked:
                    drive(MineDiamond(count=1), ex, state)

                self.assertEqual((blocked.exception.wake_on, blocked.exception.retry_after_s), ("cooldown", 15.0))
                self.assertEqual(ex.acts, ["dig", "dig", "move_to"])
                self.assertEqual(world.st["pos"], [1.5, 9, 0.5])
                self.assertEqual(world.blocks[(2, 8, 0)], floor_block)
                self.assertEqual(memo_for(state).get_mine_shaft()["lowest_pos"], [1, 9, 0])

    def test_midlevel_hollow_detour_preserves_last_iron_use(self):
        blocks = {(0, 8, 0): "stone", (1, 8, 0): "stone",
                  (1, 9, 0): "stone", (1, 10, 0): "stone"}
        world = ProspectWorld(start=(0.5, 9, 0.5), blocks=blocks, exposures={})
        world.picks[IRON] = 2
        ex, state = world.session()

        with self.assertRaisesRegex(Replan, "耐久"):
            drive(MineDiamond(count=1), ex, state)

        self.assertEqual(ex.acts, [])

    def test_midlevel_hollow_detour_continues_past_four_and_resumes_descent(self):
        for side in (0, 1, -1):
            with self.subTest(side=side):
                start = (0, 19, 0)
                if side:
                    flat = [(x, 19, 0) for x in range(1, 5)] + [(4, 19, side), (4, 19, 2 * side)]
                    lower = [(4, 19 - n, (n + 2) * side) for n in range(1, 4)]
                else:
                    flat = [(x, 19, 0) for x in range(1, 6)]
                    lower = [(5 + n, 19 - n, 0) for n in range(1, 4)]
                # A thin shelf above the hollow; only the lower route has rock
                # beneath its descending cells. Keep forward open in the turn cases.
                shelf = [(x, 19, 0) for x in range(1, 9)] if side else flat
                blocks = {(x, y - 1, z): "stone" for x, y, z in (start, *flat, *shelf, *lower)}
                ore = (lower[-1][0], 16, lower[-1][2] + (side or 1))
                blocks[ore] = "deepslate_diamond_ore"
                world = ProspectWorld(start=(0.5, 19, 0.5), blocks=blocks, exposures={lower[-1]: (ore,)})
                ex, state = world.session()

                steps = drive(MineDiamond(count=1), ex, state)

                route = flat + lower
                self.assertEqual([tuple(map(floor, row["pos"])) for row in steps if row["op"] == "move_to"], route)
                self.assertEqual(state.count("diamond"), 1)
                self.assertEqual([tuple(map(floor, pos)) for pos in next(recorded_mine_waypoints(state))],
                                 [start, *route])

    def test_midlevel_hollow_detour_stops_after_eight_level_steps(self):
        blocks = {(x, 8, 0): "stone" for x in range(10)}
        world = ProspectWorld(start=(0.5, 9, 0.5), blocks=blocks, exposures={})
        ex, state = world.session()

        with self.assertRaises(EnvBlocked):
            drive(MineDiamond(count=1), ex, state)

        self.assertEqual(ex.acts, ["move_to"] * 8)
        self.assertEqual(world.st["pos"], [8.5, 9, 0.5])
        self.assertEqual(memo_for(state).get_mine_shaft()["lowest_pos"], [8, 9, 0])

    def test_midlevel_hollow_detour_stops_after_four_crossings(self):
        start = (0, 9, 0)
        route = [(x, 9 - x // 2, 0) for x in range(1, 11)]
        blocks = {(x, y - 1, z): "stone" for x, y, z in (start, *route)}
        world = ProspectWorld(start=(0.5, 9, 0.5), blocks=blocks, exposures={})
        ex, state = world.session()

        with self.assertRaises(EnvBlocked):
            drive(MineDiamond(count=1), ex, state)

        moves = [tuple(map(floor, args["pos"])) for op, args in world.calls if op == "move_to"]
        self.assertEqual(moves, route[:8])
        self.assertEqual(memo_for(state).get_mine_shaft()["lowest_pos"], list(route[7]))

    def test_blocked_shaft_descends_from_current_stance_and_skips_retry(self):
        entry = (30, -53, 0)
        local_start = (4.5, -53.0, 0.5)
        cuts = tuple((x + 4, y, z) for x, y, z in CUTS)
        deep_ore = (6, -54, 0)
        world = DiamondWorld(
            items={IRON: 1}, held=IRON, picks={IRON: 20},
            blocks={**dict.fromkeys(cuts, "deepslate"), (5, -55, 0): "deepslate",
                    (4, -54, 0): "stone", deep_ore: "deepslate_diamond_ore", ORE: "diamond_ore"},
        )

        def blocked_approach(*args, **kwargs):
            world.st["pos"] = list(local_start)
            raise NavRouteBlocked("井口路线受阻", waypoint=(10, -53, 0))

        def land(world, *, pos, **kwargs):
            world.st["pos"] = pos
            world.exposed.append(deep_ore)
            return {"pos": pos}

        world.queue("move_to", land)
        world.queue("dig", _dig(), _dig(), _dig(), _dig("diamond"), _dig("diamond"))
        ex, state = world.session()
        memo = memo_for(state)
        shaft = memo.set_mine_shaft(entry, lowest_y=-56, lowest_pos=(32, -56, 0), heading=(0, 1))
        with patch("mcagent.skills.diamond.navigate_to_shaft", side_effect=blocked_approach) as navigate:
            steps = drive(MineDiamond(count=1), ex, state)
            self.assertEqual([tuple(row["pos"]) for row in steps if row["op"] == "dig"], [*cuts, deep_ore])
            self.assertEqual(state.count("diamond"), 1)
            self.assertTrue(shaft_entry_cooling(state, entry, dimension="overworld"))
            self.assertEqual(memo.get_mine_shaft(), shaft)

            world.st["pos"] = list(START)
            world.exposed.append(ORE)
            drive(MineDiamond(count=2), ex, state)
            navigate.assert_called_once()
        self.assertEqual(state.count("diamond"), 2)
        world.assert_exhausted()

    def test_blocked_shaft_does_not_dig_after_water_or_dimension_change(self):
        for change in ({"in_water": True}, {"dimension": "the_nether"}):
            with self.subTest(change=change):
                world = DiamondWorld(items={IRON: 1}, held=IRON, picks={IRON: 20},
                                     blocks={ORE: "diamond_ore"}, exposed=(ORE,))
                ex, state = world.session()
                memo_for(state).set_mine_shaft((30, -53, 0), lowest_y=-56, lowest_pos=(32, -56, 0))

                def blocked_approach(*args, **kwargs):
                    world.st.update(change)
                    raise NavRouteBlocked("井口路线受阻")

                with patch("mcagent.skills.diamond.navigate_to_shaft", side_effect=blocked_approach):
                    with self.assertRaisesRegex(Replan, "安全站位"):
                        drive(MineDiamond(count=1), ex, state)
                self.assertEqual(ex.acts, [])

    def test_retry_after_one_failure_then_cool_down_longer_after_second(self):
        entry = (5, -53, 0)
        ores = (ORE, (0, -52, 2), (0, -52, -2))
        world = DiamondWorld(items={IRON: 1}, held=IRON, picks={IRON: 20},
                             blocks=dict.fromkeys(ores, "diamond_ore"))
        world.queue("dig", *(_dig("diamond") for _ in ores))
        ex, state = world.session()
        memo = memo_for(state)
        shaft = memo.set_mine_shaft(entry, lowest_pos=(7, -56, 0))
        with (
            patch.object(memo, "_clock", return_value=100.0) as clock,
            patch("mcagent.skills.diamond.navigate_to_shaft",
                  side_effect=NavRouteBlocked("井口路线受阻")) as navigate,
        ):
            world.exposed = [ores[0]]
            drive(MineDiamond(count=1), ex, state)
            self.assertTrue(shaft_entry_cooling(state, entry, dimension="overworld"))
            clock.return_value = 399.0  # 299 seconds after the first failure.
            self.assertTrue(shaft_entry_cooling(state, entry, dimension="overworld"))
            clock.return_value = 401.0
            self.assertFalse(shaft_entry_cooling(state, entry, dimension="overworld"))
            self.assertTrue(shaft_entry_recently_blocked(state, entry, dimension="overworld"))
            world.exposed = [ores[1]]
            drive(MineDiamond(count=2), ex, state)
            clock.return_value = 702.0
            self.assertTrue(shaft_entry_cooling(state, entry, dimension="overworld"))
            world.exposed = [ores[2]]
            drive(MineDiamond(count=3), ex, state)
            self.assertEqual(navigate.call_count, 2)
            clock.return_value = 2200.0  # 1799 seconds after the second failure.
            self.assertTrue(shaft_entry_cooling(state, entry, dimension="overworld"))
            clock.return_value = 2202.0
            self.assertFalse(shaft_entry_cooling(state, entry, dimension="overworld"))
        self.assertEqual(memo.get_mine_shaft(), shaft)
        self.assertEqual(state.count("diamond"), 3)
        world.assert_exhausted()

    def _drive_staircase_past_blocked_primary(
        self, *, inherited, target_y, airborne_reads=0, stale_grounded=False,
        prefix_gap=0, after_cooldown=False,
    ):
        # Turn near the entrance so the route cannot be projected backward from its tail.
        route = [(0, 64, 0), (0, 63, 1)] + [(x, 62 - x, 2) for x in range(63 - target_y)]
        waypoints = [(x + 0.5, float(y), z + 0.5) for x, y, z in route]
        start_idx = 28 if inherited else 0  # SmeltIron stopped at Y=36.
        blocks = {(x, y - 1, z): "stone" for x, y, z in route}
        for x, y, z in route[start_idx + 1:]:
            blocks.update({(x, y + dy, z): "stone" for dy in (0, 1, 2)})
        if inherited:
            x, y, z = route[start_idx]
            blocks[(x, y + 8, z)] = "stone"
        sx, sy, sz = route[start_idx]
        if stale_grounded:
            blocks[(sx, sy - 1, sz - 1)] = "stone"
            blocks[(sx, sy + 8, sz - 1)] = "stone"
        x, y, z = route[-1]
        ore = (x, y, z + 2)
        blocks[ore] = "deepslate_diamond_ore"
        world = ProspectWorld(start=waypoints[start_idx], blocks=blocks, exposures={route[-1]: (ore,)})
        ex, state = world.session()
        memo = memo_for(state)
        old_entry = (-10, 64, -8)
        old_shaft = memo.set_mine_shaft(old_entry, lowest_y=16, lowest_pos=(-10, 16, 40), heading=(0, 1))
        read_status = world.status

        def sample_status(**kwargs):
            nonlocal airborne_reads, stale_grounded
            status = read_status(**kwargs)
            if world.calls:  # The first loot scan is complete.
                if stale_grounded:
                    self.assertFalse(ex.acts)
                    stale_grounded = False
                    status["pos"] = [sx + 0.5, float(sy), sz - 0.5]
                elif airborne_reads:
                    self.assertFalse(ex.acts)
                    airborne_reads -= 1
                    status.update(on_ground=False, pos=[sx + 0.5, sy + 0.25, sz - 0.5])
            return status

        with (
            patch.object(memo, "_clock", return_value=100.0) as clock,
            patch.object(world, "status", side_effect=sample_status),
            patch("mcagent.skills.diamond_site.time.sleep"),
        ):
            cool_shaft_entry(state, old_entry, dimension="overworld")
            if inherited:
                record_mine_trail(state, waypoints[:start_idx + 1 - prefix_gap], scope=state.world_scope(),
                                  dry_descent=True, surface_entry=True)
            if after_cooldown:
                clock.return_value = 1899.0  # 1799 seconds after the only failure.
                self.assertFalse(shaft_entry_cooling(state, old_entry, dimension="overworld"))
                self.assertTrue(shaft_entry_recently_blocked(state, old_entry, dimension="overworld"))
            steps = drive(MineDiamond(count=1), ex, state)
            if after_cooldown:
                clock.return_value = 1901.0
                self.assertFalse(shaft_entry_recently_blocked(state, old_entry, dimension="overworld"))
        self.assertEqual(airborne_reads, 0)
        self.assertEqual([tuple(map(floor, row["pos"])) for row in steps if row["op"] == "move_to"],
                         route[start_idx + 1:])
        self.assertEqual(state.count("diamond"), 1)
        return world, memo, old_shaft, route

    def test_blocked_primary_is_replaced_by_surface_connected_diamond_descent(self):
        for inherited, gap, elapsed in ((False, 0, False), (True, 0, False), (True, 1, False), (True, 0, True)):
            with self.subTest(inherited=inherited, prefix_gap=gap, after_cooldown=elapsed):
                _, memo, _, route = self._drive_staircase_past_blocked_primary(
                    inherited=inherited, target_y=32, prefix_gap=gap, after_cooldown=elapsed,
                )
                shaft = memo.get_mine_shaft()
                self.assertEqual(saved_shaft_route(shaft), route)
                self.assertEqual(tuple(shaft["entry"]), route[0])
                self.assertEqual(shaft["lowest_y"], 32)
                self.assertEqual(tuple(shaft["lowest_pos"]), route[-1])

    def test_diamond_descent_anchors_route_at_confirmed_landing(self):
        for stale_grounded in (False, True):
            with self.subTest(stale_grounded=stale_grounded):
                _, memo, _, route = self._drive_staircase_past_blocked_primary(
                    inherited=False, target_y=32, airborne_reads=5, stale_grounded=stale_grounded,
                )
                self.assertEqual(saved_shaft_route(memo.get_mine_shaft()), route)

    def test_diamond_descent_does_not_act_if_landing_never_settles(self):
        world = DiamondWorld(items={IRON: 1}, held=IRON, picks={IRON: 20},
                             blocks={ORE: "diamond_ore"}, exposed=(ORE,))
        ex, state = world.session()
        read_status = world.status

        def sample_status(**kwargs):
            status = read_status(**kwargs)
            if world.calls:
                status["on_ground"] = False
            return status

        with patch.object(world, "status", side_effect=sample_status), patch("mcagent.skills.diamond_site.time.sleep"):
            with self.assertRaisesRegex(Replan, "安全站位"):
                drive(MineDiamond(count=1), ex, state)
        self.assertEqual(ex.acts, [])
        self.assertIsNone(memo_for(state).get_mine_shaft())

    def test_deeper_blocked_primary_is_unchanged_before_diamond_descent_qualifies(self):
        for elapsed in (False, True):
            with self.subTest(after_cooldown=elapsed):
                _, memo, old_shaft, _ = self._drive_staircase_past_blocked_primary(
                    inherited=True, target_y=33, after_cooldown=elapsed,
                )
                self.assertEqual(memo.get_mine_shaft(), old_shaft)

    def test_unrelated_underground_descent_does_not_extend_primary(self):
        ore = (2, -54, 0)
        world = ProspectWorld(
            start=START,
            blocks={**dict.fromkeys(CUTS, "deepslate"), (1, -55, 0): "deepslate",
                    (0, -45, 0): "stone", ore: "deepslate_diamond_ore"},
            exposures={STAIR: (ore,)},
        )
        ex, state = world.session()
        memo = memo_for(state)
        primary = memo.set_mine_shaft((30, 64, 0), lowest_pos=(30, -52, 30))
        drive(MineDiamond(count=1), ex, state)
        self.assertEqual(state.count("diamond"), 1)
        self.assertEqual(memo.get_mine_shaft(), primary)

    def test_diamond_uses_promoted_route_after_checkpoint_reload(self):
        world, memo, _, route = self._drive_staircase_past_blocked_primary(inherited=False, target_y=32)
        x, y, z = route[0]
        world.st["pos"] = [x + 0.5, float(y), z + 0.5]
        x, y, z = route[-1]
        ore = (x, y, z - 2)
        world.blocks[ore] = "deepslate_diamond_ore"
        world.exposures[route[-1]] = (ore,)
        ex, restarted = world.session()
        restored = memo_for(restarted)
        with TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "memo.json"
            memo.save_checkpoint(checkpoint)
            self.assertTrue(restored.load_checkpoint(checkpoint))
        self.assertEqual(saved_shaft_route(restored.get_mine_shaft()), route)
        steps = drive(MineDiamond(count=2), ex, restarted)
        moves = [tuple(map(floor, row["pos"])) for row in steps if row["op"] == "move_to"]
        self.assertEqual(moves[0], route[2])
        self.assertEqual(moves[-1], route[-1])
        self.assertEqual([tuple(row["pos"]) for row in steps if row["op"] == "dig"], [ore])
        self.assertEqual(restarted.count("diamond"), 2)

    def test_mine_descends_from_leaf_litter_without_clearing_it(self):
        feet, landing, ore = (0, 17, 0), (1, 16, 0), (2, 16, 0)
        world = ProspectWorld(
            start=(0.5, 17.0, 0.5),
            blocks={
                (0, 16, 0): "grass_block", feet: "leaf_litter", ore: "deepslate_diamond_ore",
                **{(1, y, 0): "stone" for y in range(15, 19)},
            },
            exposures={landing: (ore,)},
        )
        ex, state = world.session()
        self.assertEqual(MineDiamond.blocked(state), "")
        steps = drive(MineDiamond(count=1), ex, state)
        self.assertEqual([tuple(map(floor, row["pos"])) for row in steps if row["op"] == "move_to"],
                         [landing])
        self.assertEqual(state.count("diamond"), 1)
        self.assertEqual(world.blocks[feet], "leaf_litter")

    def test_surface_descent_reaches_deep_diamond_and_records_only_static_lava_sources(self):
        for start_y, spare in ((40, False), (64, False), (43, True)):
            with self.subTest(start_y=start_y, spare=spare):
                # A single pick can reuse a pre-cut section; two can cut the entire path.
                depth = start_y + 54
                landings = [(n, start_y - n, 0) for n in range(1, depth + 1)]
                blocks = {(0, start_y - 1, 0): "stone"}
                for x, y, z in landings:
                    blocks[x, y - 1, z] = "deepslate"
                    if spare or x > depth - 80:
                        blocks.update({(x, y + dy, z): "deepslate" for dy in (0, 1, 2)})
                lx, ly, _ = landings[47]
                source, flowing, blocked = (lx, ly - 1, 2), (lx, ly - 1, -2), (lx + 1, ly - 1, 2)
                blocks.update(dict.fromkeys((source, flowing, blocked), "lava"))
                blocks[lx, ly - 1, -1] = blocks[lx, ly - 1, 1] = "deepslate"
                ore = (depth, -53, 2)
                blocks[ore] = "deepslate_diamond_ore"
                world = ProspectWorld(start=(0.5, start_y, 0.5), blocks=blocks,
                                      exposures={landings[47]: (source, flowing, blocked), landings[-1]: (ore,)})
                if spare:
                    world.picks[IRON] = 177
                    world.items[IRON] = 2
                    world.spare_iron.append(250)
                ex, state = world.session()
                steps = drive(MineDiamond(count=1), ex, state, max_steps=500)
                self.assertEqual([tuple(map(floor, row["pos"])) for row in steps if row["op"] == "move_to"],
                                 landings)
                self.assertEqual(state.count("diamond"), 1)
                if spare:
                    self.assertEqual(world.picks[IRON], 177 + 250 - (3 * depth + 1))
                memo = memo_for(state)
                self.assertCountEqual([entry.pos for entry in memo.query("lava_source")], [source, blocked])
                self.assertFalse(set(memo.landmarks("surface_lava")) & {source, blocked, flowing})

    def test_mine_diamond_fills_reachable_lava_then_keeps_mining(self):
        stance, source, ore = (0, -55, 0), (0, -55, 3), (-2, -54, 0)
        blocks = {(0, y, z): "deepslate" for z in range(-1, 4) for y in (-57, -56, -53)}
        blocks.update({(0, -54, 0): "air", source: "lava", ore: "deepslate_diamond_ore"})
        world = ProspectWorld(start=(0.5, -55, 0.5), blocks=blocks, exposures={})
        world.exposed.extend((ore, source))
        world.items.update(bucket=1, water_bucket=1, cobblestone=8)
        world.st.update(time_of_day=6000)

        def scoop(w, *, pos, item, **_):
            self.assertEqual((tuple(pos), item), (source, "bucket"))
            w.blocks.pop(source)
            w.items.update(bucket=0, lava_bucket=1)
            return {"changed": True}

        world.queue("interact", scoop)
        world.queue("advancements", {"ready": True, "advancements": []})
        ex, state = world.session()

        drive(MineDiamond(count=1), ex, state)

        self.assertLess(ex.acts.index("interact"), ex.acts.index("dig"))
        self.assertEqual((state.count("lava_bucket"), state.count("diamond")), (1, 1))
        self.assertEqual(state.count("water_bucket"), 1)
        self.assertEqual(tuple(map(floor, state.pos)), stance)
        world.assert_exhausted()

    def test_deep_prospect_keeps_cutting_after_two_branch_passes(self):
        stance, ore, source = (6, -54, 3), (6, -53, 4), (8, -55, 3)
        blocks = {(x, y, z): "deepslate" for x in range(-2, 12)
                  for y in range(-55, -51) for z in range(-18, 19)}
        blocks[(0, -54, 0)] = blocks[(0, -53, 0)] = "air"
        blocks[ore], blocks[source] = "deepslate_diamond_ore", "lava"
        blocks[8, -54, 3] = "air"  # A separate pocket exposes the lava without opening the rib wall.
        world = ProspectWorld(start=(0.5, -54, 0.5), blocks=blocks, exposures={stance: (ore, source)})
        ex, state = world.session()
        steps = drive(MineDiamond(count=1), ex, state, max_steps=350)
        self.assertEqual([tuple(map(floor, row["pos"])) for row in steps
                          if row["op"] == "move_to" and floor(row["pos"][2]) == 1],
                         [(x, -54, 1) for x in (0, 3, 6)])
        self.assertEqual(state.count("diamond"), 1)
        self.assertEqual([entry.pos for entry in memo_for(state).query("lava_source")], [source])

    def test_empty_deep_rib_advances_three_blocks_to_parallel_rib_and_collects_four(self):
        y = -54
        ores = [(4, y + 1, z) for z in (1, 3, 5, 7)]
        blocks = {(x, by, z): "deepslate" for x in range(-2, 8)
                  for by in range(y - 1, y + 3) for z in range(-25, 26)}
        blocks.update({(0, y, 0): "air", (0, y + 1, 0): "air",
                       **dict.fromkeys(ores, "deepslate_diamond_ore")})
        world = ProspectWorld(start=(0.5, y, 0.5), blocks=blocks,
                              exposures={(3, y, ore[2]): (ore,) for ore in ores})
        ex, state = world.session()

        steps = drive(MineDiamond(count=4), ex, state, max_steps=350)

        moves = [tuple(map(floor, row["pos"])) for row in steps if row["op"] == "move_to"]
        self.assertEqual(moves[:24], [(0, y, z) for z in range(1, 25)])
        self.assertEqual(moves[-10:], [(x, y, 0) for x in (1, 2, 3)] + [(3, y, z) for z in range(1, 8)])
        self.assertEqual([tuple(row["pos"]) for row in steps if row["op"] == "dig"
                          and tuple(row["pos"]) in ores], ores)
        self.assertEqual(state.count("diamond"), 4)

    def test_deep_prospect_rotates_when_spine_cannot_advance(self):
        y = -54
        side, ore = (-1, y, 0), (-2, y + 1, 0)
        blocks = {(x, by, z): "deepslate" for x in range(-3, 3)
                  for by in range(y - 1, y + 3) for z in range(-17, 18)}
        blocks.update({(0, y, 0): "air", (0, y + 1, 0): "air",
                       (1, y, 0): "bedrock", ore: "deepslate_diamond_ore"})
        world = ProspectWorld(start=(0.5, y, 0.5), blocks=blocks, exposures={side: (ore,)})
        ex, state = world.session()

        steps = drive(MineDiamond(count=1), ex, state)

        moves = [tuple(map(floor, row["pos"])) for row in steps if row["op"] == "move_to"]
        self.assertEqual(moves[-3:], [(0, y, -16), (0, y, 0), side])
        self.assertEqual(world.blocks[(1, y, 0)], "bedrock")
        self.assertEqual(state.count("diamond"), 1)

    def test_empty_deep_fishbone_does_not_open_a_fourth_group(self):
        y = -54
        blocks = {(x, by, z): "deepslate" for x in range(-2, 14)
                  for by in range(y - 1, y + 3) for z in range(-17, 18)}
        blocks[(0, y, 0)] = blocks[(0, y + 1, 0)] = "air"
        world = ProspectWorld(start=(0.5, y, 0.5), blocks=blocks, exposures={})
        ex, state = world.session()

        with self.assertRaises(EnvBlocked):
            drive(MineDiamond(count=4), ex, state, max_steps=350)

        self.assertNotIn((6, y, 16), world.blocks)
        self.assertEqual(world.blocks[(9, y, 1)], "deepslate")
        self.assertGreaterEqual(ex.acts.count("dig"), 120)

    def test_short_deep_ribs_continue_past_three_groups_when_under_cut_budget(self):
        y = -54
        blocks = {(x, by, z): "deepslate" for x in range(-2, 25)
                  for by in range(y - 1, y + 3) for z in range(-4, 5)}
        blocks[(0, y, 0)] = blocks[(0, y + 1, 0)] = "air"
        world = ProspectWorld(start=(0.5, y, 0.5), blocks=blocks, exposures={})
        ex, state = world.session()

        with self.assertRaises(EnvBlocked):
            drive(MineDiamond(count=4), ex, state, max_steps=350)

        self.assertNotIn((9, y, 1), world.blocks)
        self.assertGreaterEqual(ex.acts.count("dig"), 120)

    def test_partial_diamond_at_minus_21_turns_after_unconfirmed_stair_cut(self):
        y = -21
        first = (-1, y + 1, 0)
        more = [(-1, y + 1, 3), (-1, y, 3), (1, y + 1, 3)]
        blocked = (1, y + 1, 0)
        for limit in ("none", "deadline", "wear"):
            with self.subTest(limit=limit):
                blocks = {(x, by, z): "deepslate" for x in range(-2, 3)
                          for by in range(y - 1, y + 3) for z in range(-2, 6)}
                blocks.update({(0, y, 0): "air", (0, y + 1, 0): "air", (1, y - 2, 0): "deepslate",
                               **dict.fromkeys((first, *more), "deepslate_diamond_ore")})
                world = ProspectWorld(start=(0.5, y, 0.5), blocks=blocks,
                                      exposures={(0, y, 3): more})
                world.exposed.append(first)
                if limit == "wear":
                    # With no cheap spare, the fallback still spends and guards iron wear.
                    world.picks[IRON] = 6
                    lapis = (-1, y + 1, 2)
                    world.blocks[lapis] = "deepslate_lapis_ore"
                    world.exposures[(0, y, 2)] = (lapis,)
                ex, state = world.session()
                dig = world.dig

                def unconfirmed(pos, **kwargs):
                    if tuple(pos) == blocked:
                        raise ApiError("dig_unconfirmed", "position out of sync")
                    return dig(pos, **kwargs)

                def now():
                    return 570.0 if limit == "deadline" and world.st["pos"][2] >= 2.5 else 0.0

                with (patch.object(world, "dig", side_effect=unconfirmed) as dig_calls,
                      patch("mcagent.skills.mining.time.sleep"),
                      patch("mcagent.skills.diamond.monotonic", side_effect=now)):
                    if limit == "none":
                        drive(MineDiamond(count=4), ex, state)
                    else:
                        error = Replan if limit == "deadline" else MiningToolUnavailable
                        with self.assertRaisesRegex(error, "预算" if limit == "deadline" else "耐久"):
                            drive(MineDiamond(count=4), ex, state)

                self.assertIn(blocked, [tuple(call.args[0]) for call in dig_calls.call_args_list])
                self.assertEqual(world.blocks[blocked], "deepslate")
                self.assertEqual(state.count("diamond"), 4 if limit == "none" else 1)
                moves = [tuple(map(floor, args["pos"])) for op, args in world.calls if op == "move_to"]
                cells = [(0, y, z) for z in range(1, 4 if limit == "none" else 3)]
                self.assertEqual(moves[-len(cells):], cells)
                if limit != "none":
                    self.assertEqual(world.blocks[(0, y + 1, 3)], "deepslate")
                if limit == "wear":
                    self.assertEqual(world.picks[IRON], 1)
                    self.assertEqual(world.blocks[lapis], "deepslate_lapis_ore")

    def test_partial_with_blocked_ribs_can_resume_descent_via_hollow_detour(self):
        y = -21
        first, second = (0, y + 2, 0), (-3, y, 0)
        side, lower = (-1, y, 0), (-2, y - 1, 0)
        blocks = {(x, by, z): "deepslate" for x in range(-4, 3)
                  for by in range(y - 1, y + 3) for z in range(-2, 3)}
        blocks.update({(0, y, 0): "air", (0, y + 1, 0): "air",
                       **dict.fromkeys((first, second), "deepslate_diamond_ore"),
                       (-2, y - 2, 0): "deepslate",
                       **{(x, y, z): "gravel" for x, z in ((1, 0), (0, 1), (0, -1))}})
        world = ProspectWorld(start=(0.5, y, 0.5), blocks=blocks, exposures={lower: (second,)})
        world.exposed.append(first)
        ex, state = world.session()

        with patch("mcagent.skills.diamond.card_hit") as hit:
            steps = drive(MineDiamond(count=2), ex, state)

        self.assertEqual([tuple(map(floor, row["pos"])) for row in steps if row["op"] == "move_to"],
                         [side, lower])
        self.assertEqual(state.count("diamond"), 2)
        self.assertTrue(any(call.args[0] == "C-589" and "正交鱼骨无可用落脚" in call.args[1]
                            for call in hit.call_args_list))
        self.assertFalse(any(op == "find_blocks" and args["y"] == y and args["radius"] == 6
                            and DIAMOND_ORES.intersection(args["types"]) for op, args in world.calls))

    def test_middle_fishbone_requires_failed_bypasses_and_y_at_most_minus_16(self):
        for y in (-15, -16):
            with self.subTest(y=y):
                landings = [(x, y + 12 - x, 0) for x in range(1, 13)]
                branch, ore = (12, y, 1), (12, y + 1, 2)
                blocks = {(x, by + dy, 0): "deepslate" for x, by, _ in landings for dy in (-1, 0, 1, 2)}
                blocks.update({(x, by, z): "deepslate" for x in range(11, 14)
                               for by in range(y - 1, y + 3) for z in (1, 2, 3)})
                blocks.update({(0, y + 11, 0): "deepslate", ore: "deepslate_diamond_ore"})
                world = ProspectWorld(start=(0.5, y + 12, 0.5), blocks=blocks, exposures={branch: (ore,)})
                ex, state = world.session()
                recovery = []

                def blocked_route(name):
                    def blocked(*args, **kwargs):
                        recovery.append(name)
                        yield from ()
                    return blocked

                # Force both dry routes to fail without editing the terrain available to the fishbone.
                with (patch.object(MineDiamond, "_detour_around_hollow", blocked_route("detour")),
                      patch.object(MineDiamond, "_fork_after_hollow", blocked_route("fork"))):
                    if y == -15:
                        with self.assertRaises(EnvBlocked):
                            drive(MineDiamond(count=1), ex, state)
                    else:
                        drive(MineDiamond(count=1), ex, state)

                self.assertEqual(recovery, ["detour", "fork"])
                moves = [tuple(map(floor, args["pos"])) for op, args in world.calls if op == "move_to"]
                self.assertEqual(moves, landings if y == -15 else [*landings, branch])
                self.assertEqual(state.count("diamond"), int(y == -16))

    def test_upper_diamond_layer_tries_one_fishbone_after_a_long_blocked_descent(self):
        def no_bypass(*args, **kwargs):
            yield from ()

        for y, stairs, expected_landing in ((4, 25, True), (16, 25, True), (17, 25, False), (4, 24, False)):
            with self.subTest(y=y, stairs=stairs):
                landings = [(x, y + stairs - x, 0) for x in range(1, stairs + 1)]
                branch, ore = (stairs, y, 1), (stairs, y, 2)
                blocks = {(x, by + dy, 0): "stone" for x, by, _ in landings for dy in (-1, 0, 1, 2)}
                blocks.update({(x, by, z): "stone" for x in range(stairs - 1, stairs + 2)
                               for by in range(y - 1, y + 3) for z in (1, 2, 3)})
                blocks.update({(0, y + stairs - 1, 0): "stone", ore: "diamond_ore"})
                world = ProspectWorld(start=(0.5, y + stairs, 0.5), blocks=blocks,
                                      exposures={branch: (ore,)}, side_drops={ore: "diamond"})
                ex, state = world.session()

                # Keep real stairs and fishbone cuts; force local bypasses to fail at the dead end.
                with (patch.object(MineDiamond, "_detour_around_hollow", no_bypass),
                      patch.object(MineDiamond, "_fork_after_hollow", no_bypass),
                      self.assertRaises(EnvBlocked) as blocked):
                    drive(MineDiamond(count=2), ex, state)

                moves = [tuple(map(floor, args["pos"])) for op, args in world.calls if op == "move_to"]
                self.assertEqual(moves, [*landings, branch, landings[-1]] if expected_landing else landings)
                self.assertEqual(state.count("diamond"), int(expected_landing))
                self.assertEqual(blocked.exception.wake_on, "cooldown")
                if y <= 16:
                    self.assertEqual(blocked.exception.retry_after_s, 15.0)
                if y in (16, 17):
                    wide_scans = [args["y"] for op, args in world.calls if op == "find_blocks"
                                  and args["radius"] == 128 and DIAMOND_ORES.intersection(args["types"])]
                    self.assertEqual(wide_scans[0], 40)
                    self.assertEqual(16 in wide_scans, y == 16)

    def test_upper_fishbone_counts_a_saved_shaft_after_restart(self):
        def no_bypass(*args, **kwargs):
            yield from ()

        y = 3
        for drop, on_route in ((60, True), (25, True), (24, True), (60, False)):
            with self.subTest(drop=drop, on_route=on_route):
                route = [(x, y + drop - x, 0) for x in range(drop + 1)]
                x, _, z = route[-1]
                if not on_route:
                    z += 4
                branch, ore = (x, y, z + 1), (x, y, z + 2)
                blocks = {(bx, by + dy, bz): "stone" for bx, by, bz in route for dy in (-1, 2)}
                blocks.update({(bx, by, bz): "stone" for bx in range(x - 1, x + 2)
                               for by in range(y - 1, y + 3) for bz in range(z + 1, z + 4)})
                # The rib has solid same-level support, but no floor for a downward step.
                blocks[x, y - 1, z] = "stone"
                blocks[ore] = "deepslate_diamond_ore"
                world = ProspectWorld(start=(x + 0.5, y, z + 0.5), blocks=blocks,
                                      exposures={branch: (ore,)})
                _, old_state = world.session()
                memo = memo_for(old_state)
                memo.set_mine_shaft(route[0], lowest_pos=route[-1], heading=(1, 0), route=route)
                ex, state = world.session()
                with TemporaryDirectory() as tmp:
                    checkpoint = Path(tmp) / "memo.json"
                    memo.save_checkpoint(checkpoint)
                    self.assertTrue(memo_for(state).load_checkpoint(checkpoint))

                # Isolate fallback selection; the fishbone cuts and ore pickup are real.
                with (patch.object(MineDiamond, "_detour_around_hollow", no_bypass),
                      patch.object(MineDiamond, "_fork_after_hollow", no_bypass)):
                    if on_route and drop >= 25:
                        drive(MineDiamond(count=1), ex, state)
                        self.assertEqual(state.count("diamond"), 1)
                    else:
                        with self.assertRaises(EnvBlocked) as blocked:
                            drive(MineDiamond(count=1), ex, state)
                        self.assertEqual((blocked.exception.wake_on, blocked.exception.retry_after_s), ("cooldown", 15.0))
                        self.assertEqual(world.blocks[ore], "deepslate_diamond_ore")

    def test_blocked_upper_fishbone_cools_only_a_shaft_rewalked_to_its_tip(self):
        y = 7
        route = [(x, y - x, 0) for x in range(-60, 1)]
        entry, tip = route[0], route[-1]
        for walked, detour in ((True, False), (True, True), (False, False)):
            with self.subTest(walked=walked, detour=detour):
                world = self._blocked_stair_world(y=y)
                for x, height, z in route:
                    world.blocks[x, height - 1, z] = "stone"
                    for dy in (0, 1, 2):
                        world.blocks[x, height + dy, z] = "air"
                world.blocks.update({(1, y, 0): "lava", (0, y, 1): "water", (0, y, -1): "water"})
                if detour:
                    # One supported horizontal foothold, but no way to extend it.
                    world.blocks.update({(0, y, 1): "lava", (0, y, -1): "stone", (0, y - 2, -1): "air"})
                    world.blocks.update({(x, by, z): "bedrock" for x, z in ((-1, -1), (1, -1), (0, -2))
                                         for by in (y - 1, y, y + 1)})
                start = entry if walked else tip
                world.st["pos"] = [start[0] + 0.5, start[1], 0.5]
                ex, state = world.session()
                memo = memo_for(state)
                memo.set_mine_shaft(entry, lowest_pos=tip, heading=(1, 0), route=route)

                with patch.object(memo, "_clock", return_value=100.0) as clock:
                    with self.assertRaises(EnvBlocked) as blocked:
                        drive(MineDiamond(count=1), ex, state)
                    self.assertEqual(tuple(map(floor, state.pos)), (0, y, -1) if detour else tip)
                    self.assertEqual(blocked.exception.wake_on, "chunk_moved" if walked else "cooldown")
                    self.assertIn("下探否决", blocked.exception.searched_volume)
                    self.assertEqual(shaft_entry_cooling(state, entry, dimension="overworld"), walked)
                    if not walked:
                        continue

                    clock.return_value = 399.0
                    world.st["pos"] = [entry[0] + 0.5, entry[1], 4.5]
                    world.blocks[entry[0], entry[1] - 1, 4] = "stone"
                    world.calls.clear()
                    with self.assertRaises(EnvBlocked):
                        drive(MineDiamond(count=1), ex, state)
                    self.assertFalse(any(op == "move_to" and tuple(map(floor, args["pos"])) in route
                                         for op, args in world.calls))
                    self.assertTrue(shaft_entry_cooling(state, entry, dimension="overworld"))
                    clock.return_value = 400.0
                    self.assertFalse(shaft_entry_cooling(state, entry, dimension="overworld"))

    def test_blocked_middle_descent_cools_rewalked_shaft_above_fishbone_band(self):
        cases = ((-8, True, False), (-8, True, True), (-15, True, False),
                 (0, True, False), (-16, True, False), (-8, False, False))
        for y, walked, stops_short in cases:
            with self.subTest(y=y, walked=walked, stops_short=stops_short):
                route = [(x, y - x, 0) for x in range(-70, 1)]
                entry, tip = route[0], route[-1]
                world = self._blocked_stair_world(y=y)
                world.blocks = dict.fromkeys(world.blocks, "bedrock")
                for x, height, z in route:
                    world.blocks[x, height - 1, z] = "stone"
                    for dy in (0, 1, 2):
                        world.blocks[x, height + dy, z] = "air"
                world.blocks.update({
                    (1, y, 0): "oak_fence", (1, y - 1, 0): "cave_air",
                    (-1, y - 1, 0): "cave_air",
                    (0, y, 1): "water", (0, y, -1): "water",
                })
                start = entry if walked else tip
                world.st["pos"] = [start[0] + 0.5, start[1], 0.5]
                ex, state = world.session()
                if stops_short:
                    route.append((1, y - 1, 0))
                memo_for(state).set_mine_shaft(entry, lowest_pos=route[-1], heading=(1, 0), route=route)

                with (patch.object(diamond, "cool_shaft_entry", wraps=cool_shaft_entry) as cool_entry,
                      self.assertRaises(EnvBlocked) as blocked):
                    drive(MineDiamond(count=1), ex, state)

                self.assertEqual(tuple(map(floor, state.pos)), tip)
                self.assertIn("下探否决", blocked.exception.searched_volume)
                self.assertEqual(blocked.exception.wake_on, "chunk_moved" if walked else "cooldown")
                if walked:
                    cool_entry.assert_called_once_with(
                        state, entry, dimension="overworld", ttl_s=300.0, stage="inside",
                    )
                    self.assertIn("井口已冷却，请换区块另开干燥井道", str(blocked.exception))
                    self.assertTrue(shaft_entry_cooling(state, entry, dimension="overworld"))
                else:
                    cool_entry.assert_not_called()
                    self.assertFalse(shaft_entry_cooling(state, entry, dimension="overworld"))

                if (y, walked, stops_short) == (-8, True, False):
                    # Simulate returning to the surface beside the old mouth.
                    world.st["pos"] = [entry[0] + 0.5, entry[1], 4.5]
                    world.blocks[entry[0], entry[1] - 1, 4] = "stone"
                    world.calls.clear()
                    with self.assertRaises(EnvBlocked):
                        drive(MineDiamond(count=1), ex, state)
                    self.assertFalse(any(op == "move_to" and tuple(map(floor, args["pos"])) in route
                                         for op, args in world.calls))

    def test_blocked_upper_fishbone_cools_shaft_when_saved_route_stops_short(self):
        y = 7
        route = [(x, y - x, 0) for x in range(-60, 2)]
        entry, last_dry, blocked_tread = route[0], route[-2], route[-1]
        world = self._blocked_stair_world(y=y)
        world.blocks = dict.fromkeys(world.blocks, "bedrock")
        for x, height, z in route[:-1]:
            world.blocks[x, height - 1, z] = "stone"
            for dy in (0, 1, 2):
                world.blocks[x, height + dy, z] = "air"
        world.st["pos"] = [entry[0] + 0.5, entry[1], 0.5]
        ex, state = world.session()
        memo_for(state).set_mine_shaft(entry, lowest_pos=blocked_tread, heading=(1, 0), route=route)
        with self.assertRaises(EnvBlocked) as blocked:
            drive(MineDiamond(count=1), ex, state)

        self.assertEqual(tuple(map(floor, state.pos)), last_dry)
        self.assertEqual(blocked.exception.wake_on, "chunk_moved")
        self.assertTrue(shaft_entry_cooling(state, entry, dimension="overworld"))

    def test_prospect_budget_stops_before_second_cut(self):
        for branch in (False, True):
            with self.subTest(branch=branch):
                if branch:
                    cuts = ((0, -47, 1), (0, -48, 1))
                    blocks = {**dict.fromkeys(cuts, "deepslate"), (0, -49, 0): "deepslate",
                              (0, -49, 1): "deepslate"}
                else:
                    cuts = CUTS
                    blocks = {**dict.fromkeys(cuts, "deepslate"), (1, -55, 0): "deepslate"}
                world = DiamondWorld(items={IRON: 1}, held=IRON, picks={IRON: 20}, blocks=blocks)
                if branch:
                    world.st["pos"] = [0.5, -48.0, 0.5]
                now = 0.0

                def expire_after_cut(world, *, pos, **kwargs):
                    nonlocal now
                    now = 570.0
                    return _dig()(world, pos=pos)

                world.queue("dig", expire_after_cut)
                ex, state = world.session()
                with patch("mcagent.skills.diamond.monotonic", side_effect=lambda: now):
                    with self.assertRaisesRegex(Replan, "预算"):
                        drive(MineDiamond(count=1), ex, state)
                self.assertEqual([args["pos"] for name, args in world.calls if name == "dig"], [list(cuts[0])])
                self.assertEqual(ex.acts, ["dig"])

    def test_low_iron_reaches_diamond_layer_without_spending_wear_on_stairs(self):
        start_y = -48
        landings = [(x, start_y - x, 0) for x in range(1, 11)]
        ore = (10, -57, 2)
        blocks = {(0, start_y - 1, 0): "stone", ore: "deepslate_diamond_ore"}
        for x, y, z in landings:
            blocks.update({(x, y + dy, z): "deepslate" for dy in (-1, 0, 1, 2)})
        world = ProspectWorld(start=(0.5, start_y, 0.5), blocks=blocks, exposures={landings[-1]: (ore,)})
        stone = "stone_pickaxe"
        world.items.update({stone: 1, "iron_ingot": 3})
        world.picks.update({IRON: 8, stone: 100})
        world.queue("equip", _equip)
        ex, state = world.session()
        drive(MineDiamond(count=1), ex, state)
        self.assertEqual(state.pos[1], -58)
        self.assertEqual(state.count("diamond"), 1)
        self.assertEqual(world.picks, {IRON: 7, stone: 70})
        self.assertNotIn("craft", ex.acts)
        self.assertEqual([req["tool"] for op, req in world.calls if op == "dig"], [stone] * 30 + [None])
        world.assert_exhausted()

    def test_stone_budget_does_not_bypass_required_iron_reserve(self):
        stone = "stone_pickaxe"
        world = DiamondWorld(items={IRON: 1, stone: 1}, held=stone, picks={IRON: 3, stone: 131},
                             blocks={**dict.fromkeys(CUTS, "deepslate"), (1, -55, 0): "deepslate"})
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "耐久"):
            drive(MineDiamond(count=1), ex, state)
        self.assertEqual(ex.acts, [])

    def test_descent_replaces_worn_pick_on_site_without_blocking_stairs(self):
        start = (0, -15, 0)
        ledge = (0, -15, 1)
        landings = [(i, -15 - i, 0) for i in range(1, 7)]
        ore = (6, -20, 2)
        for worksite in ("carried_table", "craft_table", "reuse_table", "craft_fails", "no_iron"):
            with self.subTest(worksite=worksite):
                blocks = {(0, -16, 0): "stone", (-1, -15, 0): "stone", ore: "deepslate_diamond_ore"}
                for x, y, z in landings:
                    blocks.update({(x, y + dy, z): "deepslate" for dy in (-1, 0, 1, 2)})
                blocks[0, -16, 1] = "stone"
                if worksite == "craft_table":
                    # Fully backed one-block recess; the next stair is in a different column.
                    blocks.update(dict.fromkeys((ledge, (0, -14, 1), (0, -15, 2),
                                                (-1, -15, 1), (1, -15, 1)), "deepslate"))
                if worksite in ("reuse_table", "craft_fails"):
                    blocks[ledge] = "crafting_table"
                world = ProspectWorld(start=(0.5, -15.0, 0.5), blocks=blocks, exposures={landings[-1]: (ore,)})
                world.picks[IRON] = 12
                world.items.update(iron_ingot=0 if worksite == "no_iron" else 3,
                                   stick=0 if worksite == "craft_table" else 2)
                if worksite in ("carried_table", "no_iron"):
                    world.items["crafting_table"] = 1
                if worksite == "craft_table":
                    world.items["oak_log"] = 2

                table_cell = ledge

                def place_table(world, *, item, pos, **kwargs):
                    nonlocal table_cell
                    table_cell = tuple(pos)
                    self.assertEqual(item, "crafting_table")
                    self.assertEqual(world.blocks.get(table_cell, "air"), "air")
                    return _place_table(world, item=item, pos=pos)

                def craft(world, *, item, count, **kwargs):
                    self.assertEqual(tuple(map(floor, world.st["pos"])), start)
                    self.assertEqual(count, 1)
                    ingredients, output = {
                        "oak_planks": ({"oak_log": 1}, 4),
                        "crafting_table": ({"oak_planks": 4}, 1),
                        "stick": ({"oak_planks": 2}, 4),
                        IRON: ({"iron_ingot": 3, "stick": 2}, 1),
                    }[item]
                    for ingredient, needed in ingredients.items():
                        self.assertGreaterEqual(world.items[ingredient], needed)
                        world.items[ingredient] -= needed
                    if item == IRON:
                        self.assertEqual(world.blocks[table_cell], "crafting_table")
                        world.spare_iron.append(250)
                    world.items[item] = world.items.get(item, 0) + output
                    return {"crafted": item, "gained": output}

                ex, state = world.session()
                memo_for(state).set_mine_shaft((0, 20, 0), lowest_y=-15, lowest_pos=start, heading=(1, 0))
                record_mine_trail(state, [(-0.5, -14, 0.5), (0.5, -15, 0.5)],
                                  scope=state.world_scope(), extend=True)
                if worksite == "craft_fails":
                    world.exposed.append(ledge)
                    world.queue("craft", ApiError("missing_ingredients"))
                    with self.assertRaises(MiningToolUnavailable):
                        drive(MineDiamond(count=1), ex, state)
                    self.assertEqual(state.pos[1], -15)
                    self.assertEqual(world.picks[IRON], 12)
                    world.assert_exhausted()
                    continue
                if worksite == "no_iron":
                    with self.assertRaises(MiningToolUnavailable):
                        drive(MineDiamond(count=1), ex, state)
                    self.assertEqual(state.pos[1], -18)
                    self.assertEqual(world.picks[IRON], 3)
                    self.assertNotIn("craft", ex.acts)
                    self.assertNotIn("place", ex.acts)
                    continue
                world.queue("craft", *([craft] * (5 if worksite == "craft_table" else 1)))
                if worksite != "reuse_table":
                    world.queue("place", place_table)
                else:
                    world.exposed.append(ledge)
                steps = drive(MineDiamond(count=1), ex, state)
                self.assertEqual([tuple(map(floor, row["pos"])) for row in steps if row["op"] == "move_to"],
                                 landings)
                if worksite == "reuse_table":
                    self.assertEqual(world.blocks[ledge], "crafting_table")
                else:
                    self.assertNotIn(table_cell, world.blocks)
                    self.assertEqual(state.count("crafting_table"), 1)
                    reclaimed = next(i for i, row in enumerate(steps)
                                     if row["op"] == "dig" and tuple(row["pos"]) == table_cell
                                     and row.get("item") == "crafting_table")
                    self.assertLess(reclaimed, next(i for i, row in enumerate(steps) if row["op"] == "move_to"))
                self.assertEqual(state.count("diamond"), 1)
                self.assertGreater(world.picks[IRON], 230)
                world.assert_exhausted()

    def test_descent_retries_lapis_at_next_stance_but_leaves_redstone_with_low_wear(self):
        deep_lapis = (1, -53, -2)
        unused_lapis = (5, -56, 0)
        deep_ore = (4, -56, -2)
        deep_redstone = (4, -56, 2)
        landings = [(x, -53 - x, 0) for x in range(1, 5)]
        cuts = [(x, y + dy, z) for x, y, z in landings for dy in (2, 1, 0)]
        world = DiamondWorld(
            items={IRON: 1}, held=IRON, picks={IRON: 20},
            blocks={**dict.fromkeys(cuts, "deepslate"),
                    **{(x, y - 1, z): "deepslate" for x, y, z in landings},
                    **dict.fromkeys((deep_lapis, unused_lapis), "deepslate_lapis_ore"),
                    LAPIS: "lapis_ore", deep_ore: "deepslate_diamond_ore", deep_redstone: "redstone_ore"},
            exposed=(LAPIS,),
        )
        ex, state = world.session()

        def descend(world, *, pos, **kwargs):
            self.assertEqual(state.count("lapis_lazuli"), 0 if pos[0] == 1.5 else 1)
            world.st["pos"] = pos
            if pos[0] == 1.5:
                world.exposed.append(deep_lapis)
            if pos[0] == 4.5:
                world.exposed.extend((deep_ore, deep_redstone, unused_lapis))
            return {"pos": pos}

        def spend_pick(world, *, pos, **kwargs):
            world.picks[IRON] -= 1
            return _dig("lapis_lazuli" if tuple(pos) == deep_lapis else None)(world, pos=pos)

        def mine_diamond(world, *, pos, **kwargs):
            self.assertEqual([entry.pos for entry in memo_for(state).query("redstone_ore")],
                             [deep_redstone])
            self.assertEqual(state.count("redstone"), 0)
            return _dig("diamond")(world, pos=pos)

        world.queue("dig", *[spend_pick] * (2 + len(cuts)), mine_diamond)
        world.queue("move_to", *[descend for _ in landings])
        with patch("mcagent.skills.diamond.sleep"):
            steps = drive(MineDiamond(count=1), ex, state)
        self.assertEqual([tuple(row["pos"]) for row in steps if row["op"] == "dig"],
                         [LAPIS, *cuts[:3], deep_lapis, *cuts[3:], deep_ore])
        self.assertEqual((state.count("diamond"), state.count("redstone")), (1, 0))
        self.assertEqual(world.blocks[deep_redstone], "redstone_ore")
        self.assertEqual(world.blocks[unused_lapis], "deepslate_lapis_ore")
        self.assertTrue(memo_for(state).is_blocked(LAPIS, category="lapis_ore"))
        world.assert_exhausted()

    def test_fishbone_collects_only_enclosed_side_ore_from_landing_before_next_cut(self):
        start, rib, next_rib = (0, -58, 0), (0, -58, 1), (0, -58, 2)
        under_ore, ore, diamond = (1, -58, 1), (1, -57, 1), (0, -57, 3)
        redstone = (-1, -57, 2)
        for name, drop, pick in (
            ("deepslate_iron_ore", "raw_iron", STONE),
            ("deepslate_lapis_ore", "lapis_lazuli", STONE),
            ("deepslate_gold_ore", "raw_gold", IRON),
        ):
            for enclosed in (True, False):
                with self.subTest(ore=name, enclosed=enclosed):
                    blocks = {(x, y, z): "deepslate" for x in range(-2, 3)
                              for y in range(-60, -53) for z in range(-2, 5)}
                    blocks.update({start: "air", (0, -57, 0): "air", ore: name,
                                   diamond: "deepslate_diamond_ore", redstone: "deepslate_redstone_ore"})
                    if not enclosed:
                        blocks[under_ore] = "air"  # Unverified air below the exposed face.
                    world = ProspectWorld(
                        start=(0.5, -58.0, 0.5), blocks=blocks,
                        exposures={rib: (ore,), next_rib: (diamond, redstone)},
                    )
                    world.items[STONE], world.picks[STONE] = 1, 100
                    if pick == IRON:
                        world.items[IRON] = 2
                        world.spare_iron.append(200)
                    ex, state = world.session()
                    dig = world.dig

                    def bounce_into_tunnel(pos, **kwargs):
                        result = dig(pos, **kwargs)
                        if tuple(pos) == ore:
                            world.items[drop] = 1
                        return result

                    with patch.object(world, "dig", side_effect=bounce_into_tunnel):
                        drive(MineDiamond(count=1), ex, state)

                    actions = [(op, tuple(map(floor, req["pos"])), req.get("collect"), req.get("tool"))
                               for op, req in world.calls if op in ("dig", "move_to")]
                    cut_pick = IRON if pick == IRON else STONE  # The gold case carries 450 iron uses.
                    self.assertEqual(actions, [
                        ("dig", (0, -57, 1), False, cut_pick), ("dig", rib, False, cut_pick),
                        ("move_to", rib, None, None),
                        *([("dig", ore, False, pick)] if enclosed else []),
                        ("dig", (0, -57, 2), False, cut_pick), ("dig", next_rib, False, cut_pick),
                        ("move_to", next_rib, None, None), ("dig", diamond, True, None),
                    ])
                    if enclosed:
                        self.assertEqual(next(req["stance"] for op, req in world.calls
                                              if op == "dig" and tuple(req["pos"]) == ore), rib)
                    self.assertEqual(ore in world.blocks, not enclosed)
                    self.assertEqual(world.blocks[redstone], "deepslate_redstone_ore")
                    self.assertEqual(tuple(state.count(item) for item in ("diamond", drop, "redstone")),
                                     (1, int(enclosed), 0))

    def test_branch_collects_redstone_before_fourth_diamond_only_with_spare_wear(self):
        y = -54
        redstone = [(1, y + 1, 1), (-1, y + 1, 2)]
        diamond = (0, y + 1, 4)
        cuts = [((0, y + 1, z), (0, y, z)) for z in (1, 2, 3)]
        walls = {(x, by, z): "deepslate" for x in range(-2, 3)
                 for by in range(y - 1, y + 3) for z in range(-1, 6)}
        # C-1532: the stock target is 8 and one sweep may spend four blocks, so a 2-stock
        # bot takes both faces and a 6-stock bot takes one (6 + 4 >= 8). Wear still vetoes.
        for stock, wear, bonus_count in ((0, 30, 2), (2, 30, 2), (6, 30, 1), (0, 16, 0)):
            with self.subTest(stock=stock, wear=wear):
                world = DiamondWorld(
                    items={IRON: 1, "diamond": 3, "lapis_lazuli": 14, "redstone": stock},
                    held=IRON, picks={IRON: wear},
                    blocks={**walls, (0, y, 0): "air", (0, y + 1, 0): "air",
                            **dict.fromkeys(redstone, "deepslate_redstone_ore"),
                            diamond: "deepslate_diamond_ore"},
                )
                world.st["pos"] = [0.5, y, 0.5]
                ex, state = world.session()

                def advance(world, *, pos, **kwargs):
                    world.st["pos"] = pos
                    z = floor(pos[2])
                    world.exposed.append(redstone[z - 1] if z < 3 else diamond)
                    return {"pos": pos}

                def dig(world, *, pos, **kwargs):
                    name = world.blocks[tuple(pos)]
                    world.picks[IRON] -= 1
                    if name == "deepslate_redstone_ore":
                        self.assertEqual(state.count("diamond"), 3)
                        world.items["redstone"] += 4
                        return {**_dig()(world, pos=pos), "gained": {"redstone": 4}}
                    return _dig("diamond" if name == "deepslate_diamond_ore" else None)(world, pos=pos)

                world.queue("move_to", advance, advance, advance)
                world.queue("dig", *[dig] * (7 + bonus_count))
                steps = drive(MineDiamond(count=4), ex, state)
                expected = [pos for i, pair in enumerate(cuts)
                            for pos in (*pair, *redstone[:bonus_count][i:i + 1])]
                self.assertEqual([tuple(row["pos"]) for row in steps if row["op"] == "dig"],
                                 [*expected, diamond])
                self.assertEqual((state.count("diamond"), state.count("redstone")), (4, stock + 4 * bonus_count))
                self.assertEqual(world.picks[IRON], wear - 7 - bonus_count)
                world.assert_exhausted()

    def test_redstone_quota_works_at_y15_with_full_bag_but_not_at_y16(self):
        for y in (15, 16):
            with self.subTest(y=y):
                ore = (2, y + 1, 0)
                world = PackedDiamondWorld(
                    free_slots=0, items={IRON: 1, "granite": 64, "diorite": 64},
                    held=IRON, picks={IRON: 30}, blocks={(0, y - 1, 0): "stone", ore: "redstone_ore"},
                    exposed=(ore,),
                )
                world.st["pos"] = [0.5, y, 0.5]
                if y == 15:
                    world.queue("dig", _dig("redstone"))
                ex, state = world.session()
                drive(collect_bonus_ores(ex, state, max_blocks=0, lapis_quota=False,
                                         redstone_quota=True, keep_last_pick=True), ex)
                self.assertEqual(ex.acts, ["drop", "drop", "dig"] if y == 15 else [])
                self.assertEqual(state.count("redstone"), int(y == 15))
                self.assertEqual(ore in world.blocks, y == 16)
                world.assert_exhausted()

    def test_night_enclosed_redstone_quota_digs_a_face_beside_a_sealed_mine_tread(self):
        # C-1532: at night the open-sky redstone quota stays closed, but a sealed mine tread
        # may spend it; the ore sits at head height two blocks from the stance.
        ore = (2, -52, 0)
        for enclosed in (False, True):
            with self.subTest(enclosed=enclosed):
                world = PackedDiamondWorld(
                    free_slots=2, items={IRON: 1}, held=IRON, picks={IRON: 20},
                    blocks={(0, -54, 0): "stone", ore: "redstone_ore"}, exposed=(ore,),
                )
                world.st.update(is_day=False, time_of_day=16000)
                ex, state = world.session()
                state.set_sealed_shelter({
                    "kind": "mine", "scope": state.world_scope(), "dim": "overworld",
                    "pos": (0, -53, 0), "cap": (0, -52, 1), "mine_cells": {(0, -53, 0): None},
                    "work_air": ((0, -53, 0), (0, -52, 0)),
                    "exit_plan": {"seal_cells": ((0, -52, 1),)}, "breach_plugs": (), "exit_pick_uses": 1,
                })
                self.assertTrue(state.is_in_sealed_shelter())
                if enclosed:
                    world.queue("dig", _dig("redstone"))
                steps = drive(collect_bonus_ores(
                    ex, state, max_blocks=0, lapis_quota=False, redstone_quota=True,
                    keep_last_pick=True, night_enclosed=enclosed,
                ), ex)
                self.assertEqual(state.count("redstone"), int(enclosed))
                self.assertEqual(ore in world.blocks, not enclosed)
                if enclosed:
                    self.assertTrue(any(step and step["op"] == "dig" for step in steps))
                    world.assert_exhausted()

    def test_bonus_checks_room_again_before_the_second_ore(self):
        world = PackedDiamondWorld(
            free_slots=2, items={IRON: 1, "lapis_lazuli": 4}, held=IRON, picks={IRON: 20},
            blocks={LAPIS: "lapis_ore", REDSTONE: "redstone_ore"}, exposed=(LAPIS, REDSTONE),
        )

        def first_ore(world, *, pos, **kwargs):
            world.items["granite"] = 1  # An incidental pickup consumes one of the two free slots.
            return _dig("lapis_lazuli")(world, pos=pos)

        world.queue("dig", first_ore, _dig("redstone"))
        ex, state = world.session()
        drive(collect_bonus_ores(ex, state), ex)
        self.assertEqual(ex.acts, ["dig", "drop", "dig"])
        self.assertEqual((state.count("granite"), state.count("lapis_lazuli"), state.count("redstone")), (0, 5, 1))
        world.assert_exhausted()

    def test_bonus_waits_for_delayed_pickup_or_takes_one_safe_step(self):
        cell = (0, -53, 1)
        ore = LAPIS
        for outcome in ("delayed", "step", "void"):
            with self.subTest(outcome=outcome):
                world = PackedDiamondWorld(
                    free_slots=3, items={IRON: 1}, held=IRON, picks={IRON: 20},
                    blocks={ore: "lapis_ore", (0, -54, 1): "air" if outcome == "void" else "deepslate"},
                    exposed=(ore,),
                )
                world.queue("dig", _dig())

                def settle(_seconds):
                    if outcome == "delayed":
                        world.items["lapis_lazuli"] = 4

                def pick_up(world, *, pos, **kwargs):
                    self.assertEqual(tuple(map(floor, pos)), cell)
                    world.st["pos"] = list(pos)
                    world.items["lapis_lazuli"] = 4
                    return {"pos": pos}

                def return_to_stance(world, *, pos, **kwargs):
                    world.st["pos"] = list(pos)
                    return {"pos": pos}

                if outcome != "delayed":
                    world.queue("get_entities", {"entities": [
                        {"id": 7, "name": "item", "item": "lapis_lazulix4", "pos": [0.5, -52.9, 2.1]},
                    ]})
                if outcome == "step":
                    world.queue("move_to", pick_up, return_to_stance)
                ex, state = world.session()
                with patch("mcagent.skills.diamond.sleep", side_effect=settle) as wait:
                    rows = drive(collect_bonus_ores(ex, state), ex)
                wait.assert_called_once_with(0.5)
                self.assertEqual(state.count("lapis_lazuli"), 0 if outcome == "void" else 4)
                self.assertEqual(ex.acts, ["dig", "move_to", "move_to"] if outcome == "step" else ["dig"])
                self.assertEqual(tuple(state.pos), START)
                self.assertEqual(any(row["op"] == "bonus_ore_drop_pending" for row in rows), outcome != "delayed")
                recovered = [row["gained"] for row in rows if row["op"] == "bonus_ore_drop_recovered"]
                self.assertEqual(recovered, [] if outcome == "void" else [4])
                world.assert_exhausted()

    def test_needed_lapis_has_its_own_bonus_budget_and_scan(self):
        for held_lapis, wet in ((2, False), (3, False), (2, True)):
            with self.subTest(held_lapis=held_lapis, wet=wet):
                other_ores = [(1, -52, 0), (0, -52, -1), (0, -53, -1), (-1, -52, 0)]
                world = DiamondWorld(
                    items={IRON: 1, "lapis_lazuli": held_lapis}, held=IRON, picks={IRON: 20},
                    blocks={**dict.fromkeys(other_ores, "redstone_ore"), LAPIS: "deepslate_lapis_ore",
                            **({(0, -53, 2): "water"} if wet else {})},
                    exposed=(*other_ores, LAPIS),
                )
                needs_lapis = held_lapis < 3 and not wet
                world.queue("dig", *([_dig("lapis_lazuli")] if needs_lapis else []), _dig("redstone"))
                ex, state = world.session()
                drive(collect_bonus_ores(ex, state, max_blocks=1), ex)
                self.assertEqual(state.count("lapis_lazuli"), held_lapis + int(needs_lapis))
                self.assertEqual(state.count("redstone"), 1)
                world.assert_exhausted()

    def test_lapis_requires_pickup_room_before_dig_but_can_merge_in_full_bag(self):
        for lapis in (0, 2):
            with self.subTest(lapis=lapis):
                items = {IRON: 1}
                if lapis:
                    items["lapis_lazuli"] = lapis
                world = PackedDiamondWorld(
                    free_slots=0, items=items, held=IRON, picks={IRON: 20},
                    blocks={LAPIS: "deepslate_lapis_ore"}, exposed=(LAPIS,),
                )
                ex, state = world.session()
                tried = set()
                if not lapis:
                    steps = drive(collect_bonus_ores(ex, state, max_blocks=0, tried=tried), ex)
                    self.assertIn("lapis_skip_full_bag", [row["op"] for row in steps])
                    self.assertIn(LAPIS, world.blocks)
                    self.assertEqual(ex.acts, [])
                    del world.items["kept_stack_0"], world.items["kept_stack_1"]

                world.queue("dig", _dig("lapis_lazuli"))
                drive(collect_bonus_ores(ex, state, max_blocks=0, tried=tried), ex)
                self.assertEqual(state.count("lapis_lazuli"), lapis + 1)
                self.assertNotIn(LAPIS, world.blocks)
                world.assert_exhausted()

    def test_two_uncollected_lapis_attempts_still_leave_ordinary_bonus_budget(self):
        veins = (LAPIS, (0, -52, -3), (0, -52, 4))
        world = DiamondWorld(items={IRON: 1}, held=IRON, picks={IRON: 20},
                             blocks={**dict.fromkeys(veins, "lapis_ore"), REDSTONE: "redstone_ore"},
                             exposed=(*veins, REDSTONE))
        world.queue("dig", _dig(), _dig(), _dig("redstone"))
        ex, state = world.session()
        with patch("mcagent.skills.diamond.sleep"):
            steps = drive(collect_bonus_ores(ex, state, max_blocks=1), ex)
        self.assertEqual([tuple(row["pos"]) for row in steps if row["op"] == "dig"],
                         [*veins[:2], REDSTONE])
        self.assertIn(veins[2], world.blocks)
        self.assertEqual((state.count("lapis_lazuli"), state.count("redstone")), (0, 1))
        world.assert_exhausted()

    def test_bonus_at_stable_stop_does_not_complete_short_diamond_batch(self):
        world = DiamondWorld(items={IRON: 1}, held=IRON, picks={IRON: 20},
                             blocks={LAPIS: "lapis_ore"}, exposed=(LAPIS,))
        world.queue("dig", _dig("lapis_lazuli"))
        ex, state = world.session()
        with self.assertRaises(EnvBlocked) as blocked:
            drive(MineDiamond(count=1), ex, state)
        self.assertEqual(blocked.exception.missing_predicate, "reachable_diamond")
        self.assertEqual(state.count("lapis_lazuli"), 1)
        world.assert_exhausted()

    def _world_with_bonus_after_diamond(self):
        world = DiamondWorld(items={IRON: 1}, held=IRON, picks={IRON: 20},
                             blocks={ORE: "diamond_ore", LAPIS: "lapis_ore", REDSTONE: "redstone_ore"},
                             exposed=(ORE, LAPIS, REDSTONE))
        world.queue("dig", _dig("diamond"))
        return world

    def test_finishing_after_stairs_sweeps_lapis_only_if_missing_and_has_spare_wear(self):
        start_y = -2
        landing, ore, lapis = (1, -3, 0), (1, -2, 1), (2, -2, 0)
        for held_lapis, wear, collects in ((0, 250, True), (1, 250, False), (0, 18, False)):
            with self.subTest(held_lapis=held_lapis, wear=wear):
                world = ProspectWorld(
                    start=(0.5, start_y, 0.5),
                    blocks={(0, -3, 0): "stone", (1, -4, 0): "stone", (1, -1, 0): "stone",
                            (1, -2, 0): "stone", landing: "stone", ore: "diamond_ore", lapis: "lapis_ore"},
                    exposures={landing: (ore,)}, side_drops={ore: "diamond", lapis: "lapis_lazuli"},
                )
                world.items["lapis_lazuli"] = held_lapis
                world.picks[IRON] = wear
                dig = world.dig

                def reveal_lapis(pos, **kwargs):
                    result = dig(pos, **kwargs)
                    if tuple(pos) == ore:
                        world.exposed.append(lapis)
                    return result

                ex, state = world.session()
                with patch.object(world, "dig", side_effect=reveal_lapis):
                    drive(MineDiamond(count=1), ex, state)

                self.assertEqual(tuple(map(floor, state.pos)), landing)
                self.assertEqual(state.count("diamond"), 1)
                self.assertEqual(state.count("lapis_lazuli"), held_lapis + collects)
                self.assertEqual(world.blocks.get(lapis, "air"), "air" if collects else "lapis_ore")

    def test_missing_bonus_drop_preserves_diamond_and_retries_lapis_at_same_stance(self):
        world = self._world_with_bonus_after_diamond()
        further = (0, -52, -3)
        world.blocks[further] = "deepslate_lapis_ore"
        world.exposed.append(further)
        world.queue("dig", _dig(), _dig("lapis_lazuli"), _dig("redstone"))
        ex, state = world.session()
        with patch("mcagent.skills.diamond.sleep"):
            steps = drive(MineDiamond(count=1), ex, state)
        self.assertEqual([tuple(row["pos"]) for row in steps if row["op"] == "dig"],
                         [ORE, LAPIS, further, REDSTONE])
        self.assertEqual((state.count("diamond"), state.count("lapis_lazuli"), state.count("redstone")),
                         (1, 1, 1))
        pending = next(row for row in steps if row["op"] == "bonus_ore_drop_pending")
        self.assertEqual((pending["pos"], pending["item"]), (list(LAPIS), "lapis_lazuli"))
        self.assertTrue(memo_for(state).is_blocked(LAPIS, category="lapis_ore"))
        self.assertTrue(memo_for(state).is_blocked(further, category="lapis_ore"))
        world.assert_exhausted()

    def test_bonus_errors_other_than_uncollected_drop_still_interrupt(self):
        def interrupted(world, *, pos, **kwargs):
            return {**_dig()(world, pos=pos), "interrupted_by": "hurt"}

        def changed_status(**changes):
            def dig(world, *, pos, **kwargs):
                result = _dig()(world, pos=pos)
                world.st.update(changes)
                return result
            return dig

        for outcome, error in (
            (ApiError("interrupted", "受击", {"cause": "hurt"}), "interrupted"),
            (interrupted, "挖掘中断：hurt"),
            (changed_status(health=17), "受击"),
            (changed_status(alive=False), "维度或生存状态"),
            (changed_status(dimension="the_nether"), "维度或生存状态"),
            (changed_status(pos=[0.5, -53.0, 1.5]), "安全站位"),
            (_dig(break_pick=True), "工具已变化或损坏"),
            (ApiError("dig_unconfirmed", "没有确认破坏"), "dig_unconfirmed"),
            ({"dug": "lapis_ore", "gained": {}}, "未确认目标格"),
        ):
            with self.subTest(error=error):
                world = self._world_with_bonus_after_diamond()
                world.queue("dig", outcome)
                ex, state = world.session()
                with self.assertRaisesRegex(Replan, error):
                    drive(MineDiamond(count=1), ex, state)
                self.assertEqual(state.count("diamond"), 1)
                self.assertIn(REDSTONE, world.blocks)
                world.assert_exhausted()

    def test_lava_water_and_missing_support_stop_excavation(self):
        for support, hazard in (("deepslate", "lava"), ("deepslate", "water"), ("air", "air")):
            with self.subTest(support=support, hazard=hazard):
                world = DiamondWorld(items={IRON: 1}, picks={IRON: 20},
                                     blocks={**dict.fromkeys(CUTS, "deepslate"),
                                             (1, -55, 0): support, (2, -53, 0): hazard})
                ex, state = world.session()
                with self.assertRaises(EnvBlocked) as blocked:
                    drive(MineDiamond(count=1), ex, state)
                self.assertEqual(blocked.exception.missing_predicate, "reachable_diamond")
                self.assertIn("0/5", blocked.exception.searched_volume)
                self.assertEqual((blocked.exception.wake_on, blocked.exception.retry_after_s), ("cooldown", 15.0))
                self.assertEqual(ex.acts, [])

    def test_water_exposed_by_cut_checks_other_dry_direction(self):
        side_cuts = ((0, -52, 1), (0, -53, 1), (0, -54, 1))
        world = DiamondWorld(items={IRON: 1}, held=IRON, picks={IRON: 20},
                             blocks={**dict.fromkeys((*CUTS, *side_cuts), "deepslate"),
                                     (1, -55, 0): "deepslate", (0, -55, 1): "deepslate"})
        world.queue("dig", _dig(irrigate=(2, -52, 0)), _dig(), _dig(), _dig())
        ex, state = world.session()
        with self.assertRaises(EnvBlocked):
            drive(MineDiamond(count=1), ex, state)
        self.assertEqual([tuple(args["pos"]) for name, args in world.calls if name == "dig"], [CUTS[0], *side_cuts])
        self.assertEqual(world.st["pos"], [0.5, -54.0, 1.5])

    def test_waterlogged_neighbor_stops_harvest(self):
        class WaterloggedWorld(DiamondWorld):
            def get_block(self, pos):
                if tuple(pos) == (-3, -52, 0):
                    return {"name": "oak_stairs", "properties": {"waterlogged": True}}
                return super().get_block(pos)

        world = WaterloggedWorld(items={IRON: 1}, blocks={ORE: "diamond_ore"},
                                 exposed=(ORE,), picks={IRON: 20})
        ex, state = world.session()
        with self.assertRaises(EnvBlocked):
            drive(MineDiamond(count=1), ex, state)
        self.assertEqual(ex.acts, [])

    def test_mid_cut_rescan_switches_to_reachable_ore_before_descending(self):
        world = DiamondWorld(items={IRON: 1}, held=IRON, picks={IRON: 20},
                             blocks={**dict.fromkeys(CUTS, "deepslate"), (1, -55, 0): "deepslate",
                                     ORE: "diamond_ore"})
        world.queue("dig", _dig(expose=ORE), _dig("diamond"))
        ex, state = world.session()
        steps = drive(MineDiamond(count=1), ex, state)
        self.assertEqual([tuple(s["pos"]) for s in steps], [CUTS[0], ORE])
        self.assertEqual(world.st["pos"], list(START))
        world.assert_exhausted()

    def test_receipt_success_without_landing_stops_descent(self):
        world = DiamondWorld(items={IRON: 1}, held=IRON, picks={IRON: 20},
                             blocks={(1, -55, 0): "deepslate"})
        world.queue("move_to", {"pos": [1.5, -54.0, 0.5]})
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "落脚点"):
            drive(MineDiamond(count=1), ex, state)
        self.assertEqual(ex.acts, ["move_to"])
        world.assert_exhausted()

    def test_false_diamond_receipt_fails_inventory_postcondition(self):
        world = DiamondWorld(items={IRON: 1}, held=IRON, picks={IRON: 20},
                             blocks={ORE: "diamond_ore"}, exposed=(ORE,))
        world.queue("dig", {"dug": "diamond_ore", "gained": {"diamond": 1}})
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "未确认目标格"):
            drive(MineDiamond(count=1), ex, state)
        self.assertEqual(state.count("diamond"), 0)
        world.assert_exhausted()

    def test_one_diamond_keeps_scoring_evidence_when_batch_is_partial(self):
        world = DiamondWorld(items={IRON: 1}, held=IRON, picks={IRON: 20},
                             blocks={ORE: "diamond_ore"}, exposed=(ORE,))
        world.queue("dig", _dig("diamond"))
        ex, state = world.session()
        skill = MineDiamond(count=4)
        self.assertFalse(skill.step(ex, state))
        self.assertFalse(skill.step(ex, state))
        self.assertEqual(skill.last["op"], "descent_blocked")
        self.assertFalse(skill.step(ex, state))
        self.assertEqual(skill.last["op"], "diamond_partial")
        self.assertEqual(skill.last["result"], {"held": 1, "gained": 1, "requested": 4, "inventory_criterion": True})
        with self.assertRaises(EnvBlocked):
            skill.step(ex, state)
        self.assertEqual(ex.acts, ["dig"])

    def test_broken_mining_pick_is_replaced_before_second_harvest(self):
        next_ore = (1, -52, 0)
        world = DiamondWorld(items={IRON: 1, "diamond_pickaxe": 1}, held=IRON, picks={IRON: 1, "diamond_pickaxe": 40},
                             blocks={ORE: "diamond_ore", next_ore: "diamond_ore"}, exposed=(ORE,))
        world.queue("equip", _equip)
        world.queue("dig", _dig("diamond", break_pick=True, expose=next_ore), _dig("diamond"))
        ex, state = world.session()
        steps = drive(MineDiamond(count=2), ex, state)
        self.assertEqual([s["op"] for s in steps], ["dig", "equip", "dig"])
        self.assertEqual(steps[1]["item"], "diamond_pickaxe")
        world.assert_exhausted()

    def test_mine_abort_after_cut_never_issues_next_action(self):
        world = DiamondWorld(items={IRON: 1}, held=IRON, picks={IRON: 20},
                             blocks={**dict.fromkeys(CUTS, "deepslate"), (1, -55, 0): "deepslate"})
        world.queue("dig", _dig())
        ex, state = world.session()
        skill = MineDiamond(count=1)
        self.assertFalse(skill.step(ex, state))
        skill.abort()
        self.assertIsNone(skill._flow)
        self.assertFalse(state.st.get("sneaking"))
        self.assertEqual(ex.acts, ["dig"])
        self.assertEqual(world.st["pos"], list(START))
        world.assert_exhausted()

    def test_exact_netherite_piece_and_usable_pick_skip_actions(self):
        world = DiamondWorld(items={"netherite_pickaxe": 1}, picks={"netherite_pickaxe": 40},
                             armor={"chest": {"name": "netherite_chestplate", "count": 1}})
        ex, state = world.session()
        self.assertFalse(CraftDiamondGear(item="diamond_boots").can_start(state))
        for item in ("diamond_chestplate", "diamond_pickaxe"):
            self.assertEqual(drive(CraftDiamondGear(item=item), ex, state), [])
            self.assertEqual(CraftDiamondGear.material_plan({"item": item}, state), ())
        self.assertEqual(world.calls, [])

    def test_equips_only_requested_held_armor_without_crafting(self):
        for item, piece, slot in (("diamond_leggings", "diamond_leggings", "legs"),
                                  ("diamond_chestplate", "netherite_chestplate", "chest")):
            with self.subTest(piece=piece):
                world = DiamondWorld(items={piece: 1, "diamond_helmet": 1},
                                     armor={slot: {"name": item.replace("diamond_", "iron_"), "count": 1}})
                ex, state = world.session()
                skill = CraftDiamondGear(item=item)
                self.assertFalse(diamond_armor_equipped(item, state))
                self.assertEqual(CraftDiamondGear.blocked(state), "")
                self.assertTrue(skill.can_start(state))
                self.assertEqual(CraftDiamondGear.material_plan(skill.args, state), ())
                with patch("mcagent.skills.diamond.card_hit") as hit:
                    steps = drive(skill, ex, state)
                self.assertEqual([(row["op"], row["item"]) for row in steps], [("equip", piece)])
                self.assertTrue(diamond_armor_equipped(item, state))
                self.assertFalse(diamond_armor_equipped("diamond_helmet", state))
                self.assertEqual(drive(CraftDiamondGear(item=item), ex, state), [])
                self.assertTrue(any(call.args[0] == "C-475" for call in hit.call_args_list))

    def test_loot_requested_diamond_armor_without_diamonds(self):
        world = DiamondWorld(blocks={CHEST: "chest"}, exposed=(CHEST,))
        world.queue("window_view", _container("diamond_helmet", 1), _container("diamond_helmet", 0))
        world.queue("window_act", _take)
        ex, state = world.session()
        steps = drive(CraftDiamondGear(item="diamond_helmet"), ex, state)
        self.assertEqual([row["op"] for row in steps], ["window_view", "window_act", "window_view", "equip"])
        self.assertEqual(state.inventory["armor"]["head"]["name"], "diamond_helmet")
        self.assertEqual(state.count("diamond_helmet"), 1)
        world.assert_exhausted()

    def test_craft_from_known_chest_diamonds_in_current_dimension(self):
        world = DiamondWorld(blocks={CHEST: "chest", TABLE: "crafting_table"},
                             exposed=(CHEST, TABLE))
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_camp(START, chest=CHEST, stored_items={"diamond": 4}, dimension="the_nether")
        self.assertIn("钻石", CraftDiamondGear.blocked(state))
        memo.set_camp(START, chest=CHEST, stored_items={"diamond": 4})
        self.assertEqual(CraftDiamondGear.blocked(state), "")
        self.assertTrue(CraftDiamondGear(item="diamond_boots").can_start(state))
        self.assertFalse(CraftDiamondGear(item="diamond_pickaxe").can_start(state))

        world.queue("window_view", _container("diamond", 4), _container("diamond", 0))
        world.queue("window_act", _take)
        world.queue("craft", _craft)
        steps = drive(CraftDiamondGear(item="diamond_boots"), ex, state)
        self.assertEqual([row["op"] for row in steps], ["window_view", "window_act", "window_view", "craft", "equip"])
        self.assertEqual(state.count("diamond_boots"), 1)
        world.assert_exhausted()

    def test_craft_and_equip_all_diamond_pieces_after_pickaxe(self):
        slots = {
            "diamond_boots": "feet", "diamond_chestplate": "chest",
            "diamond_leggings": "legs", "diamond_helmet": "head",
        }
        world = DiamondWorld(items={"diamond": 27, "stick": 2}, blocks={TABLE: "crafting_table"}, exposed=(TABLE,),
                             armor={slot: {"name": item.replace("diamond_", "iron_"), "count": 1}
                                    for item, slot in slots.items()})
        world.queue("craft", *[_craft] * len(_DIAMOND_COST))
        ex, state = world.session()
        for item, cost in _DIAMOND_COST.items():
            with self.subTest(item=item):
                skill = make("craft_diamond_gear", {"item": item})
                slot = slots.get(item)
                before = state.count("diamond")
                plan = (("diamond", cost, "consume"),)
                if not slot:
                    plan += (("stick", 2, "consume"),)
                self.assertTrue(skill.can_start(state))
                self.assertEqual(CraftDiamondGear.material_plan({"item": item}, state), plan)
                steps = drive(skill, ex, state)
                self.assertEqual([row["op"] for row in steps], ["craft", "equip"] if slot else ["craft"])
                self.assertEqual(state.count("diamond"), before - cost)
                self.assertEqual(state.count(item), 1)
                if slot:
                    self.assertEqual(state.inventory["armor"][slot]["name"], item)
                    self.assertEqual(state.count(item.replace("diamond_", "iron_")), 1)
                self.assertEqual(CraftDiamondGear.material_plan({"item": item}, state), ())
        self.assertEqual(state.count("diamond"), 0)
        world.assert_exhausted()

    def test_mine_craft_uses_backed_recess_and_recovers_portable_table_without_axe(self):
        blocks = {(x, y, z): "deepslate" for x in range(-2, 3)
                  for y in range(-55, -49) for z in range(-3, 3)}
        for cell in ((0, -53, 0), (0, -52, 0)):
            blocks[cell] = "air"
        world = DiamondWorld(items={IRON: 1, "crafting_table": 1, "diamond": 8},
                             blocks=blocks, picks={IRON: 250}, held=IRON)
        world.queue("dig", _dig(), _dig("crafting_table"))
        world.queue("place", _place_table)
        world.queue("craft", _craft)
        ex, state = world.session()

        steps = drive(CraftDiamondGear(item="diamond_chestplate"), ex, state)

        self.assertEqual([step["op"] for step in steps], ["dig", "place", "craft", "equip", "dig"])
        self.assertIn(steps[0]["pos"], [
            [x, y, z] for x, z in ((1, 0), (-1, 0), (0, 1), (0, -1)) for y in (-53, -52)
        ])
        self.assertEqual(steps[0]["pos"], steps[1]["pos"])
        self.assertEqual(steps[1]["pos"], steps[-1]["pos"])
        self.assertNotIn(tuple(steps[1]["pos"]), world.blocks)
        self.assertEqual(world.blocks[(0, -54, 0)], "deepslate")
        self.assertEqual(state.count("crafting_table"), 1)
        self.assertEqual(state.count("diamond"), 0)
        self.assertTrue(diamond_armor_equipped("diamond_chestplate", state))
        world.assert_exhausted()

    def test_diamond_table_recess_uses_stone_or_copper_without_spending_the_exit_pick(self):
        for spare in (STONE, "copper_pickaxe"):
            for uses, rock, opens in ((2, "deepslate", True), (1, "deepslate", False),
                                      (2, "deepslate_diamond_ore", False)):
                with self.subTest(spare=spare, uses=uses, rock=rock):
                    world, ex, state = self._sealed_diamond_pit(pick_uses=5)
                    landing = (0.5, -55.0, 2.5)
                    world.st["pos"] = list(landing)
                    world.blocks.update({(0, -55, 2): "air", (0, -54, 2): "air"})
                    # The old approach is no longer open; the covered stance needs a side recess.
                    for x, z in ((1, 2), (-1, 2), (0, 1), (0, 3)):
                        for y in (-55, -54):
                            world.blocks[x, y, z] = rock
                    world.items.update({spare: 1, "crafting_table": 1, "diamond": 4})
                    world.picks[spare] = uses
                    state.set_status(world.status())
                    record_mine_trail(state, (START, (0.5, -54.0, 1.5), landing),
                                      scope=state.world_scope(), extend=True, shelter=True)

                    skill = CraftDiamondGear(item="diamond_boots")
                    if opens:
                        world.queue("place", _place_table)
                        world.queue("craft", _craft)
                        steps = drive(skill, ex, state)
                        self.assertEqual([step["op"] for step in steps], ["dig", "place", "craft", "equip", "dig"])
                        cell = steps[0]["pos"]
                        self.assertEqual(steps[1]["pos"], cell)
                        self.assertEqual(steps[-1]["pos"], cell)
                        self.assertNotIn(tuple(cell), world.blocks)
                        dig = next(args for op, args in world.calls if op == "dig")
                        self.assertEqual(dig["tool"], spare)
                        self.assertEqual(world.picks[spare], 1)
                        self.assertTrue(diamond_armor_equipped("diamond_boots", state))
                    else:
                        with self.assertRaises(TempStationUnavailable):
                            drive(skill, ex, state)
                        self.assertEqual(ex.acts, [])
                        self.assertEqual(state.count("diamond"), 4)
                        self.assertEqual(world.picks[spare], uses)
                    self.assertEqual(state.count("crafting_table"), 1)
                    self.assertEqual(world.blocks[0, -51, 0], "cobblestone")
                    self.assertEqual(world.picks[IRON], 5)
                    world.assert_exhausted()

    def test_night_mine_mouth_blocks_diamond_crafting_before_any_action(self):
        table, stance = (6, 69, 5), (5.5, 69.0, 5.5)
        for hostile in ({"name": "zombie", "dist": 11.0}, None):
            with self.subTest(hostile=hostile):
                blocks = {(5, 68, 5): "stone", table: "crafting_table"}
                if hostile:
                    blocks.update(dict.fromkeys(((5, 71, 5), (3, 71, 5), (7, 71, 5),
                                                (5, 71, 3), (5, 71, 7)), "stone"))
                world = DiamondWorld(items={"diamond": 4}, blocks=blocks, exposed=(table,))
                world.st.update(pos=list(stance), is_day=False, time_of_day=15000, nearest_hostile=hostile)
                ex, state = world.session()
                memo_for(state).set_mine_shaft((4, 70, 5), lowest_y=69, lowest_pos=(5, 69, 5), heading=(1, 0))
                if not hostile:
                    gateway = _MiningGateway()
                    gateway.position = list(stance)
                    gateway.blocks.update(blocks)
                    client = Client(Config("http://example.invalid", "", "", block_cache_ttl_s=15), log=lambda _: None)
                    self.addCleanup(client.session.close)
                    client._call = gateway
                    client.status()
                    state.terrain_view = client.terrain_view
                skill = CraftDiamondGear(item="diamond_boots")

                self.assertIn("安全", skill.blocked(state))
                self.assertFalse(skill.can_start(state))
                with self.assertRaises(EnvBlocked) as blocked:
                    drive(skill.run(ex, state), ex)
                self.assertEqual(blocked.exception.missing_predicate, "night_work_safe")
                self.assertEqual(blocked.exception.wake_on, "chunk_moved")
                self.assertEqual(ex.acts, [])
                self.assertEqual(state.count("diamond"), 4)

    def test_night_crafting_hold_releases_in_same_chunk_at_dawn_or_in_shelter(self):
        for dawn in (True, False):
            with self.subTest(dawn=dawn):
                world = DiamondWorld(items={"diamond": 4}, blocks={TABLE: "crafting_table"}, exposed=(TABLE,))
                world.st.update(is_day=False, time_of_day=15000)
                ex, state = world.session()
                memo_for(state).set_mine_shaft((1, -52, 0), lowest_y=-53, lowest_pos=(0, -53, 0))
                skill = CraftDiamondGear(item="diamond_boots")
                with self.assertRaises(EnvBlocked) as blocked:
                    drive(skill.run(ex, state), ex)
                planner = RulePlanner(target_goal="shiny_gear")
                planner.record_environment_block(skill, blocked.exception, state)
                planner.refresh_environment_blocks(state)
                self.assertIsNotNone(planner.environment_block(skill.goal))

                if dawn:
                    world.st.update(is_day=True, time_of_day=1000)
                    state.set_status(world.status())
                else:
                    state.set_sealed_shelter({
                        "pos": START, "dim": "overworld", "kind": "dig2", "cap": (0, -51, 0),
                    })
                planner.refresh_environment_blocks(state)
                self.assertIsNone(planner.environment_block(skill.goal))
                self.assertTrue(skill.can_start(state))

    def test_diamond_gear_uses_only_verified_worksite_in_and_below_sealed_pit(self):
        for below in (False, True):
            for cap in ("cobblestone", "air"):
                with self.subTest(below=below, cap=cap):
                    world, ex, state = self._sealed_diamond_pit(cap=cap)
                    world.items["diamond"] = 4
                    world.blocks[CHEST] = "chest"
                    world.exposed.append(CHEST)
                    if below:
                        table = (1, -53, 1)
                        landing = (0.5, -54.0, 1.5)
                        for y in (-54, -53, -52):
                            world.blocks[(0, y, 1)] = "air"
                        world.st["pos"] = list(landing)
                        state.set_status(world.status())
                        record_mine_trail(state, (START, landing), scope=state.world_scope(),
                                          extend=True, shelter=True)
                    else:
                        table = (-1, -53, 0)
                        info = state.get_sealed_shelter()
                        state.set_sealed_shelter({**info, "work_stations": {"crafting_table": table}})
                        if cap != "air":
                            world.queue("get_entities", {"entities": []}, {"entities": []})
                    world.blocks[table] = "crafting_table"
                    world.exposed.append(table)

                    skill = CraftDiamondGear(item="diamond_boots")
                    if cap == "air":
                        with self.assertRaisesRegex(Replan, "封口"):
                            drive(skill, ex, state)
                        self.assertEqual(ex.acts, [])
                        self.assertEqual(world.items["diamond"], 4)
                    else:
                        world.queue("craft", _craft)
                        self.assertEqual([step["op"] for step in drive(skill, ex, state)], ["craft", "equip"])
                        self.assertTrue(diamond_armor_equipped("diamond_boots", state))
                    self.assertFalse(any(op in ("window_view", "window_act", "move_to") for op, _ in world.calls))
                    self.assertEqual(world.blocks[(0, -51, 0)], cap)
                    world.assert_exhausted()

    def test_pickaxe_prepares_sticks_from_planks(self):
        world = DiamondWorld(items={"diamond": 3, "oak_planks": 2}, blocks={TABLE: "crafting_table"}, exposed=(TABLE,))

        def sticks(fixture, *, item, count, **kwargs):
            self.assertEqual((item, count), ("stick", 1))
            fixture.items["oak_planks"] -= 2
            fixture.items["stick"] = 4
            return {"crafted": "stick", "gained": 4}

        world.queue("craft", sticks, _craft)
        ex, state = world.session()
        skill = CraftDiamondGear(item="diamond_pickaxe")
        self.assertTrue(skill.can_start(state))
        self.assertEqual([row["op"] for row in drive(skill, ex, state)], ["craft", "craft"])
        self.assertEqual((state.count("diamond_pickaxe"), state.count("stick")), (1, 2))
        world.assert_exhausted()

    def test_unavailable_equip_keeps_successful_craft(self):
        world = DiamondWorld(items={"diamond": 4}, blocks={TABLE: "crafting_table"}, exposed=(TABLE,))
        world.queue("craft", _craft)
        world.queue("equip", ApiError("unsupported_api", "equip unavailable"))
        ex, state = world.session()
        drive(CraftDiamondGear(item="diamond_boots"), ex, state)
        self.assertEqual(state.count("diamond_boots"), 1)
        self.assertFalse(state.inventory["armor"])
        world.assert_exhausted()

    def test_surface_pickaxe_crafts_and_recovers_its_own_table(self):
        def wood_recipe(product, material, cost, gained):
            def craft(world, *, item, count, **kwargs):
                self.assertEqual((item, count), (product, 1))
                self.assertGreaterEqual(world.items.get(material, 0), cost)
                world.items[material] -= cost
                world.items[item] = world.items.get(item, 0) + gained
                return {"crafted": item, "gained": gained}
            return craft

        for wood, qty in (("oak_planks", 6), ("oak_log", 2)):
            with self.subTest(wood=wood):
                world = DiamondWorld(
                    items={"diamond": 3, wood: qty},
                    blocks={(120, 68, 180): "grass_block", (121, 68, 180): "grass_block",
                            (120, 68, 181): "grass_block"},
                )
                world.st.update(pos=[120.5, 69.0, 180.5], is_day=True, in_water=False)
                if wood == "oak_log":
                    planks = wood_recipe("oak_planks", "oak_log", 1, 4)
                    world.queue("craft", planks)
                world.queue("craft", wood_recipe("stick", "oak_planks", 2, 4))
                if wood == "oak_log":
                    world.queue("craft", planks)
                world.queue("craft", wood_recipe("crafting_table", "oak_planks", 4, 1), _craft)
                world.queue("place", _place_table)
                world.queue("dig", _dig("crafting_table"))
                ex, state = world.session()

                steps = drive(CraftDiamondGear(item="diamond_pickaxe"), ex, state)

                self.assertEqual(state.count("diamond_pickaxe"), 1)
                self.assertEqual(state.count("crafting_table"), 1)
                self.assertNotIn("crafting_table", world.blocks.values())
                self.assertFalse(any(row["op"] == "move_to" for row in steps))
                world.assert_exhausted()

    def test_diamond_gear_dispatch_waits_for_dry_grounded_status(self):
        for item, items in (("diamond_pickaxe", {"diamond": 3, "stick": 2}),
                            ("diamond_boots", {"diamond_boots": 1})):
            with self.subTest(item=item):
                world = DiamondWorld(items=items)
                world.st.update(on_ground=False, in_water=False)
                _, state = world.session()
                skill = CraftDiamondGear(item=item)

                self.assertIn("站位", skill.blocked(state))
                self.assertFalse(skill.can_start(state))

                world.st.update(on_ground=True, in_water=True)
                state.set_status(world.status())
                self.assertIn("站位", skill.blocked(state))
                self.assertFalse(skill.can_start(state))

                world.st["in_water"] = False
                state.set_status(world.status())
                self.assertEqual(skill.blocked(state), "")
                self.assertTrue(skill.can_start(state))

    def test_craft_start_checks_only_requested_recipe_or_gear(self):
        for item, items, expected in (
            ("diamond_pickaxe", {"diamond": 2, "stick": 2}, False),
            ("diamond_pickaxe", {"diamond_boots": 1}, False),
            ("diamond_pickaxe", {"diamond": 3, "stick": 1}, False),
            ("diamond_pickaxe", {"diamond": 3, "stick": 2}, True),
            ("diamond_boots", {"diamond": 3}, False),
            ("diamond_boots", {"diamond": 4}, True),
        ):
            with self.subTest(item=item, items=items):
                _, state = DiamondWorld(items=items).session()
                skill = CraftDiamondGear(item=item)
                self.assertEqual(skill.can_start(state), expected)
                self.assertEqual(validate_choice({"skill": skill.name, "args": {"item": item}}, state)[0],
                                 expected)

        _, state = DiamondWorld(
            items={"diamond": 2}, armor={"feet": {"name": "diamond_boots", "count": 1}},
        ).session()
        self.assertIn("钻石", CraftDiamondGear.blocked(state))
        self.assertTrue(CraftDiamondGear(item="diamond_boots").can_start(state))

    def test_three_diamonds_are_not_enough_for_boots(self):
        world = DiamondWorld(items={"diamond": 3, "stick": 2}, blocks={TABLE: "crafting_table"}, exposed=(TABLE,))
        ex, state = world.session()
        self.assertFalse(CraftDiamondGear(item="diamond_boots").can_start(state))
        with self.assertRaisesRegex(Replan, "缺材料"):
            drive(CraftDiamondGear(item="diamond_boots"), ex, state)
        self.assertEqual(ex.acts, [])

    def test_no_table_supplies_report_local_shortage(self):
        world = DiamondWorld(items={"diamond": 4})
        ex, state = world.session()
        with self.assertRaises(TempStationUnavailable) as blocked:
            drive(CraftDiamondGear(item="diamond_boots"), ex, state)
        self.assertTrue(blocked.exception.missing_supplies)
        self.assertFalse(blocked.exception.nearby_hostile)
        self.assertEqual(ex.acts, [])
        self.assertEqual(state.count("diamond"), 4)

    def test_local_workbench_can_use_open_tread_and_reclaim_it_after_use(self):
        for exits in (((1, -53, 0), (0, -53, 1)), ((1, -53, 0),)):
            with self.subTest(exits=exits):
                floor_blocks = {(x, y - 1, z): "stone" for x, y, z in exits}
                world = DiamondWorld(items={"diamond": 4, "crafting_table": 1}, blocks=floor_blocks)

                world.queue("place", _place_table)
                world.queue("craft", _craft)
                world.queue("dig", _dig("crafting_table"))
                ex, state = world.session()
                steps = drive(CraftDiamondGear(item="diamond_boots"), ex, state)

                self.assertEqual([row["op"] for row in steps], ["place", "craft", "equip", "dig"])
                table = tuple(steps[0]["pos"])
                self.assertIn(table, exits)
                self.assertEqual(tuple(steps[-1]["pos"]), table)
                self.assertTrue(all(cell not in world.blocks for cell in exits))
                self.assertEqual(state.count("crafting_table"), 1)
                self.assertEqual(state.count("diamond"), 0)
                self.assertTrue(diamond_armor_equipped("diamond_boots", state))
                world.assert_exhausted()

    def test_opaque_or_remote_table_does_not_trigger_unobserved_route(self):
        distant_table, hidden_table = (8, -53, 0), (2, -53, 0)
        wall = {(1, y, z): "deepslate" for y in range(-54, -50) for z in range(-1, 2)}
        world = DiamondWorld(items={"diamond": 4}, exposed=(distant_table, hidden_table),
                             blocks={**wall, distant_table: "crafting_table", hidden_table: "crafting_table"})
        ex, state = world.session()
        with self.assertRaises(TempStationUnavailable) as blocked:
            drive(CraftDiamondGear(item="diamond_boots"), ex, state)
        self.assertTrue(blocked.exception.missing_supplies)
        self.assertEqual(ex.acts, [])

    def test_false_craft_receipt_fails_inventory_postcondition(self):
        world = DiamondWorld(items={"diamond": 4}, blocks={TABLE: "crafting_table"}, exposed=(TABLE,))
        world.queue("craft", {"crafted": "diamond_boots", "gained": 1})
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "背包仅增加"):
            drive(CraftDiamondGear(item="diamond_boots"), ex, state)
        self.assertEqual(state.count("diamond_boots"), 0)
        world.assert_exhausted()

    def test_craft_abort_after_window_read_does_not_mutate(self):
        world = DiamondWorld(blocks={CHEST: "chest"}, exposed=(CHEST,))
        world.queue("window_view", _container("diamond_boots", 1))
        ex, state = world.session()
        skill = CraftDiamondGear(item="diamond_boots")
        self.assertFalse(skill.step(ex, state))
        skill.abort()
        self.assertIsNone(skill._flow)
        self.assertEqual(ex.acts, ["window/view"])
        self.assertEqual(state.count("diamond_boots"), 0)
        world.assert_exhausted()

    def test_unreachable_container_falls_back_to_recipe(self):
        world = DiamondWorld(items={"diamond": 4}, blocks={CHEST: "chest", TABLE: "crafting_table"},
                             exposed=(CHEST, TABLE))
        world.queue("window_view", ApiError("out_of_reach", "too far"))
        world.queue("craft", _craft)
        ex, state = world.session()
        drive(CraftDiamondGear(item="diamond_boots"), ex, state)
        self.assertEqual(ex.acts, ["window/view", "craft", "equip"])
        world.assert_exhausted()

    def test_zero_stair_roof_veto_waits_for_chunk_change(self):
        directions = ("east", "south", "west", "north")
        y = 66
        for roof in ("spruce_leaves", "water"):
            with self.subTest(roof=roof):
                world = self._blocked_stair_world(y=y, hazard="stone")
                for x, z in ((1, 0), (0, 1), (-1, 0), (0, -1)):
                    world.blocks[x, y + 2, z] = roof
                ex, state = world.session()

                with self.assertRaises(EnvBlocked) as blocked:
                    drive(MineDiamond(count=1), ex, state)

                self.assertIn("0/", blocked.exception.searched_volume)
                for direction in directions:
                    self.assertIn(f"{direction}=roof", blocked.exception.searched_volume)
                self.assertEqual(blocked.exception.wake_on, "chunk_moved")
                self.assertEqual(blocked.exception.retry_after_s, 0.0)
                self.assertEqual(ex.acts, [])

    def test_hollow_detour_rejoins_path_before_cutting_after_pick_restock(self):
        start, lower, origin, target = (0, 12, 0), (1, 11, 0), (2, 11, 0), (3, 11, 0)
        for missing_support in (False, True):
            with self.subTest(missing_support=missing_support):
                path = [start, lower, origin]
                known_air = {(x, y + dy, z) for x, y, z in path for dy in (0, 1)}
                known_air.add((1, 13, 0))  # Headroom for the descending edge.
                blocks = {(x, y, z): "stone" for x in range(-1, 5)
                          for y in range(9, 15) for z in range(-1, 2)}
                blocks.update(dict.fromkeys(known_air, "air"))
                world = ProspectWorld(start=(2.5, 11.0, 0.5), blocks=blocks, exposures={})
                ex, state = world.session()

                def restock(_ex, _state, **kwargs):
                    # Reclaiming the work table ends at the upper tread.
                    world.items[STONE], world.picks[STONE] = 1, 100
                    world.st["pos"] = [0.5, 12.0, 0.5]
                    if missing_support:
                        world.blocks[2, 10, 0] = "air"
                        world.invalidate_block_cache((2, 10, 0))
                    yield from ()
                    return True

                def down_step(*args, **kwargs):
                    yield from ()

                with patch("mcagent.skills.diamond.restock_conservation_pick", new=restock):
                    flow = MineDiamond(count=1)._detour_around_hollow(
                        ex, state, path, {(x, z) for x, _, z in path}, (1, 0),
                        lambda *_args, **_kwargs: None,
                        lambda pos, **_: path.append(tuple(map(floor, pos))), down_step,
                        ore_hint=None, known_air=known_air, max_steps=1,
                    )
                    if missing_support:
                        with self.assertRaisesRegex(Replan, "备镐后未能安全返回阶梯末端"):
                            drive(flow, ex)
                    else:
                        drive(flow, ex)

                moves = [tuple(map(floor, req["pos"])) for op, req in world.calls if op == "move_to"]
                cuts = [(tuple(req["pos"]), req["stance"]) for op, req in world.calls if op == "dig"]
                if missing_support:
                    self.assertEqual(moves, [lower])
                    self.assertEqual(cuts, [])
                    self.assertEqual(path, [start, lower, origin])
                else:
                    self.assertEqual(moves, [lower, origin, target])
                    self.assertEqual(cuts, [((3, 12, 0), origin), (target, origin)])
                    self.assertEqual(path, [start, lower, origin, target])


class DiamondGoalRecoveryTests(unittest.TestCase):
    def assert_dispatch(self, planner, state, name, **args):
        decision = planner.choose(state)
        self.assertIsNotNone(decision.skill, decision.reason)
        self.assertEqual(decision.skill.name, name, decision.reason)
        for key, value in args.items():
            self.assertEqual(decision.skill.args[key], value, decision.reason)
        return decision.skill

    def test_failed_canopy_descent_blocks_mining_until_relocation(self):
        world = ProspectWorld(start=(0.5, 80, 0.5), blocks={
            (0, 79, 0): "spruce_leaves", (32, 63, 0): "stone",
        }, exposures={})
        ex, state = world.session()
        ledger = tuple(GOAL_MAP[name] for name in ("smelt_iron", "iron_tools", "mine_diamond"))
        planner = RulePlanner(ledger=ledger, target_goal="mine_diamond")
        planner.completed_advancements.update({"minecraft:story/iron_tools", "minecraft:story/smelt_iron"})
        skill = self.assert_dispatch(planner, state, "mine_diamond")

        with self.assertRaisesRegex(EnvBlocked, "树冠.*落点") as blocked:
            drive(skill, ex, state)

        self.assertEqual(blocked.exception.missing_predicate, "solid_ground")
        self.assertEqual(blocked.exception.wake_on, "chunk_moved")
        self.assertEqual(ex.acts, [])
        planner.record_environment_block(skill, blocked.exception, state)
        self.assert_dispatch(planner, state, "scout_island")

        world.st["pos"] = [32.5, 64, 0.5]
        state.set_status(world.status())
        self.assert_dispatch(planner, state, "mine_diamond")

    def test_post_diamond_goals_restock_then_craft_without_a_surviving_iron_pick(self):
        for goal, item, count in (
            ("shiny_gear", "diamond_boots", 4),
            ("prep_diamond_pickaxe", "diamond_pickaxe", 3),
        ):
            with self.subTest(goal=goal):
                world = DiamondWorld(
                    items={"diamond": 1, "stick": 2, "oak_planks": 4, "raw_iron": 3, "coal": 1, "furnace": 1},
                    blocks={TABLE: "crafting_table"}, exposed=(TABLE,),
                )
                ex, state = world.session()
                planner = RulePlanner(target_goal=goal)
                planner.completed_advancements.update({
                    "minecraft:story/mine_diamond", "minecraft:story/iron_tools", "minecraft:story/smelt_iron",
                })
                if goal == "prep_diamond_pickaxe":
                    planner.completed_advancements.add("minecraft:story/shiny_gear")
                self.assert_dispatch(planner, state, "smelt_iron", count=3)
                # The furnace finishes and the ingots have been collected.
                del world.items["raw_iron"]
                world.items["iron_ingot"] = 3
                state.set_inventory(world.inventory())
                skill = self.assert_dispatch(planner, state, "craft_iron_gear", item=IRON)
                world.queue("craft", self._craft_iron_pick)
                self.assertEqual([row["op"] for row in drive(skill, ex, state)], ["craft"])
                self.assert_dispatch(planner, state, "mine_diamond", count=count)

                # The requested batch is now in the bag, but its last dig broke the tool.
                del world.items[IRON]
                world.items.update(diamond=count, iron_ingot=3)
                state.set_inventory(world.inventory())
                skill = self.assert_dispatch(planner, state, "craft_diamond_gear", item=item)
                if item == "diamond_pickaxe":
                    world.queue("craft", self._craft_sticks, _craft)
                    expected = ["craft", "craft"]
                else:
                    world.queue("craft", _craft)
                    expected = ["craft", "equip"]
                self.assertEqual([row["op"] for row in drive(skill, ex, state)], expected)
                self.assertEqual(state.count(item), 1)
                world.assert_exhausted()

    def test_campaign_only_recovers_pick_through_diamond_goals_after_first_diamond(self):
        _, state = DiamondWorld(items={"iron_ingot": 3, "stick": 2}).session()
        for goal in ("shiny_gear", "prep_diamond_pickaxe"):
            with self.subTest(goal=goal):
                ledger = (GOAL_MAP["mine_diamond"], GOAL_MAP[goal])
                planner = RulePlanner(ledger=ledger)
                if goal == "prep_diamond_pickaxe":
                    planner.completed_advancements.add("minecraft:story/shiny_gear")
                self.assertIsNone(planner.expand_objective_skill(state)[0])
                planner.completed_advancements.add("minecraft:story/mine_diamond")
                self.assert_dispatch(planner, state, "craft_iron_gear", item=IRON)

    def test_mine_goal_replaces_a_depleted_pick_still_listed_in_the_bag(self):
        world = DiamondWorld(
            items={IRON: 1, "iron_ingot": 3, "stick": 2},
            picks={IRON: 0}, blocks={TABLE: "crafting_table"}, exposed=(TABLE,),
        )
        ex, state = world.session()
        planner = RulePlanner(target_goal="mine_diamond")
        planner.completed_advancements.update({"minecraft:story/iron_tools", "minecraft:story/smelt_iron"})
        skill = self.assert_dispatch(planner, state, "craft_iron_gear", item=IRON)
        world.queue("craft", self._craft_iron_pick)
        self.assertEqual([row["op"] for row in drive(skill, ex, state)], ["craft"])
        self.assertEqual(state.count(IRON), 2)
        self.assert_dispatch(planner, state, "mine_diamond", count=4)
        world.assert_exhausted()

    def test_surface_batch_replaces_worn_pick_before_descending(self):
        for wear in (2, 9):
            with self.subTest(wear=wear):
                table = (1, 64, 0)
                world = DiamondWorld(
                    items={"diamond": 1, IRON: 1, "stick": 2, "oak_planks": 4,
                           "raw_iron": 3, "coal": 1, "furnace": 1},
                    picks={IRON: wear}, held=IRON, blocks={table: "crafting_table"}, exposed=(table,),
                )
                world.st["pos"] = [0.5, 64.0, 0.5]
                ex, state = world.session()
                mining = MineDiamond(count=4)
                self.assertFalse(mining.can_start(state))
                self.assertEqual(mining.material_plan(mining.args, state), ())
                self.assertFalse(check_item_expr(state, "@diamond_pick_ready:4>=1"))
                planner = RulePlanner(target_goal="shiny_gear")
                planner.completed_advancements.update({
                    "minecraft:story/mine_diamond", "minecraft:story/iron_tools", "minecraft:story/smelt_iron",
                })
                self.assert_dispatch(planner, state, "smelt_iron", count=6)

                del world.items["raw_iron"]
                world.items["iron_ingot"] = 3
                state.set_inventory(world.inventory())
                self.assertFalse(mining.can_start(state))
                skill = self.assert_dispatch(planner, state, "craft_iron_gear", item=IRON)
                world.queue("craft", self._craft_iron_pick)
                self.assertEqual([row["op"] for row in drive(skill, ex, state)], ["craft"])
                self.assertEqual(state.count(IRON), 2)
                self.assertTrue(check_item_expr(state, "@diamond_pick_ready:4>=1"))
                self.assert_dispatch(planner, state, "mine_diamond", count=4)
                world.assert_exhausted()

    def test_post_diamond_goals_withdraw_known_stock_before_mining_again(self):
        for goal, count in (("prep_diamond_pickaxe", 3), ("shiny_gear", 4)):
            with self.subTest(goal=goal):
                _, state = DiamondWorld(items={"diamond": 1, "iron_ingot": 3, "stick": 2}).session()
                memo_for(state).set_camp(START, chest=CHEST, stored_items={"diamond": count - 1})
                planner = RulePlanner(target_goal=goal)
                if goal == "prep_diamond_pickaxe":
                    planner.completed_advancements.add("minecraft:story/shiny_gear")
                skill, why = planner.expand_objective_skill(state)
                self.assertIsNotNone(skill, why)
                self.assertEqual(skill.name, "manage_camp_chest", why)
                self.assertEqual(skill.args, {"mode": "withdraw", "item": "diamond", "count": count})

    def _craft_iron_pick(self, world, *, item, count, **kwargs):
        self.assertEqual((item, count), (IRON, 1))
        world.items.update(iron_ingot=0, stick=0, iron_pickaxe=world.items.get(IRON, 0) + 1)
        world.picks[IRON] = 250
        return {"crafted": item}

    def _craft_sticks(self, world, *, item, count, **kwargs):
        self.assertEqual((item, count), ("stick", 1))
        world.items["oak_planks"] -= 2
        world.items["stick"] = 4
        return {"crafted": item, "gained": 4}


CAMP_ENTRY = (0, 0, 0)
CAMP_ROUTE = ((0, 0, 0), (1, -1, 0), (2, -2, 0))
CAMP_POS = CAMP_ROUTE[-1]


def _seed_camp(state, *, route=CAMP_ROUTE, heading=(1, 0), tunnel=()):
    memo = memo_for(state)
    return memo.set_diamond_camp(
        route[-1], dimension="overworld", shaft_entry=route[0], depth=route[-1][1],
        heading=heading, route=route, tunnel=tunnel,
    )


class DiamondCampTests(unittest.TestCase):
    def test_first_negative_y_landing_registers_camp_route_and_depth(self):
        world = ScriptedWorld(pos=(2.5, -2.0, 0.5), blocks={(2, -3, 0): "deepslate"})
        world.st["dimension"] = "overworld"
        ex, state = world.session()
        memo = memo_for(state)
        shaft = memo.set_mine_shaft(
            CAMP_ENTRY, lowest_y=-2, lowest_pos=CAMP_POS, heading=(1, 0), route=CAMP_ROUTE,
        )

        steps = drive(ensure_diamond_camp(ex, state, state.st, shaft=shaft, walked=CAMP_ROUTE), ex, state)

        self.assertEqual(steps, [])
        camp = memo.get_diamond_camp()
        self.assertIsNotNone(camp)
        self.assertEqual(camp["pos"], list(CAMP_POS))
        self.assertEqual(camp["depth"], -2)
        self.assertEqual(camp["shaft_entry"], list(CAMP_ENTRY))
        self.assertEqual(camp["route"], [list(cell) for cell in CAMP_ROUTE])

    def test_missing_shaft_is_restored_from_the_camp_route(self):
        world = DiamondWorld(items={IRON: 1}, picks={IRON: 250}, held=IRON)
        _, state = world.session()
        memo = memo_for(state)
        _seed_camp(state)
        self.assertIsNone(memo.get_mine_shaft())

        restored = restore_camp_shaft(memo, memo.get_diamond_camp())

        self.assertEqual(restored["entry"], list(CAMP_ENTRY))
        self.assertEqual(restored["lowest_pos"], list(CAMP_POS))
        self.assertEqual(saved_shaft_route(restored), [tuple(cell) for cell in CAMP_ROUTE])

    def test_restore_never_overwrites_a_deeper_or_foreign_shaft(self):
        deep = DiamondWorld(items={IRON: 1}, picks={IRON: 250}, held=IRON)
        _, state = deep.session()
        memo = memo_for(state)
        _seed_camp(state)
        memo.set_mine_shaft(CAMP_ENTRY, lowest_y=-58, lowest_pos=(58, -58, 0), heading=(1, 0))
        self.assertIsNone(restore_camp_shaft(memo, memo.get_diamond_camp(), existing=memo.get_mine_shaft()))

        foreign = DiamondWorld(items={IRON: 1}, picks={IRON: 250}, held=IRON)
        _, other = foreign.session()
        other_memo = memo_for(other)
        _seed_camp(other)
        other_memo.set_mine_shaft((9, 0, 9), lowest_y=-30, lowest_pos=(39, -30, 9), heading=(1, 0))
        self.assertIsNone(restore_camp_shaft(other_memo, other_memo.get_diamond_camp(),
                                             existing=other_memo.get_mine_shaft()))

    def test_blocked_camp_route_falls_back_to_a_fresh_descent(self):
        world = DiamondWorld(items={IRON: 1}, picks={IRON: 250}, held=IRON)
        _, state = world.session()
        memo = memo_for(state)
        broken = {
            "pos": list(CAMP_POS), "depth": -2, "shaft_entry": list(CAMP_ENTRY),
            "heading": [1, 0], "route": [[0, 0, 0], [3, -3, 0], list(CAMP_POS)],
            "tunnel": [], "stations": {}, "sealed": True, "created_at": 0.0, "updated_at": 0.0,
        }
        self.assertFalse(route_ready(broken))
        self.assertIsNone(restore_camp_shaft(memo, broken))

    def test_kit_requires_food_spare_pick_and_cobble(self):
        base = {IRON: 1, "cooked_beef": 8, "stone_pickaxe": 1, "cobblestone": 32, "torch": 1}
        world = DiamondWorld(items=dict(base), picks={IRON: 250}, held=IRON)
        _, state = world.session()
        self.assertEqual(camp_kit_missing(state), ())

        # C-1528: torches are optional and no longer hold the descent.
        no_torch = DiamondWorld(items={k: v for k, v in base.items() if k != "torch"},
                                picks={IRON: 250}, held=IRON)
        _, no_torch_state = no_torch.session()
        self.assertEqual(camp_kit_missing(no_torch_state), ())

        hungry = DiamondWorld(items={**base, "cooked_beef": 1}, picks={IRON: 250}, held=IRON)
        _, hungry_state = hungry.session()
        self.assertIn("食物", " ".join(camp_kit_missing(hungry_state)))

        worn = DiamondWorld(items={"iron_pickaxe": 1, "stone_pickaxe": 1, "cooked_beef": 8,
                                   "cobblestone": 32, "torch": 1}, picks={IRON: 10}, held=IRON)
        _, worn_state = worn.session()
        self.assertIn("备用镐", " ".join(camp_kit_missing(worn_state)))

        poor = DiamondWorld(items={**base, "cobblestone": 4, "cobbled_deepslate": 2}, picks={IRON: 250}, held=IRON)
        _, poor_state = poor.session()
        self.assertIn("圆石", " ".join(camp_kit_missing(poor_state)))

    def test_kit_accepts_raw_food_and_sticks_for_a_shaft_crafted_pick(self):
        # C-1528: the herd is often gone, so four raw beef with a fed bar pass, and
        # two sticks + three cobble stand in for a second pick cut on the way down.
        world = DiamondWorld(items={IRON: 1, "beef": 4, "stick": 2, "cobblestone": 12},
                             picks={IRON: 40}, held=IRON)
        world.st["food"] = 18
        _, state = world.session()
        self.assertEqual(camp_kit_missing(state), ())

    def test_kit_accepts_restore_points_even_with_a_low_bar(self):
        world = DiamondWorld(items={IRON: 1, "cooked_beef": 3, "stick": 2, "cobblestone": 12},
                             picks={IRON: 250}, held=IRON)
        world.st["food"] = 6
        _, state = world.session()
        self.assertEqual(camp_kit_missing(state), ())

    def test_two_failed_top_ups_descend_with_the_current_kit(self):
        world = ScriptedWorld(pos=(0.5, 64.0, 0.5), blocks={(0, 63, 0): "grass_block"})
        world.st["dimension"] = "overworld"
        world.items.update({IRON: 1, "cooked_beef": 1, "cobblestone": 12})
        _, state = world.session()
        _seed_camp(state)

        with patch("mcagent.skills.diamond_camp.KIT_MISS_WINDOW_S", 0.0):
            first = MineDiamond.blocked(state)
            second = MineDiamond.blocked(state)

        self.assertIn("营地补给不足", first)
        self.assertIn("食物", first)
        self.assertEqual(second, "")

    def test_stone_only_pick_cannot_start_diamond_ore_work(self):
        world = DiamondWorld(items={STONE: 1}, picks={STONE: 250}, held=STONE)
        _, state = world.session()

        self.assertTrue(only_stone_picks(state))
        self.assertFalse(MineDiamond(count=1).can_start(state))
        self.assertIn("石镐", MineDiamond.blocked(state))
        self.assertIn("不掉落", MineDiamond.blocked(state))

    def test_next_trip_restores_camp_shaft_instead_of_cutting_from_surface(self):
        blocks = {(2, -3, 0): "deepslate", (2, 0, 0): "deepslate"}
        world = ProspectWorld(start=(2.5, -2.0, 0.5), blocks=blocks, exposures={})
        ex, state = world.session()
        memo = memo_for(state)
        _seed_camp(state)
        self.assertIsNone(memo.get_mine_shaft())

        with self.assertRaises((Replan, EnvBlocked)):
            drive(MineDiamond(count=1), ex, state)

        shaft = memo.get_mine_shaft()
        self.assertIsNotNone(shaft)
        self.assertEqual(shaft["entry"], list(CAMP_ENTRY))
        self.assertEqual(shaft["lowest_pos"], list(CAMP_POS))
        self.assertTrue(all(args["pos"][1] <= 0 for op, args in world.calls if op == "dig"))

    def test_surface_start_with_incomplete_camp_kit_is_not_dispatched(self):
        world = ScriptedWorld(pos=(0.5, 64.0, 0.5), blocks={(0, 63, 0): "grass_block"})
        world.st["dimension"] = "overworld"
        ex, state = world.session()
        _seed_camp(state)

        reason = MineDiamond.blocked(state)

        self.assertIn("营地补给不足", reason)
        self.assertIn("食物", reason)

    def test_camp_ingots_and_table_allow_an_in_place_pick_repair(self):
        world = ScriptedWorld(pos=(2.5, -2.0, 0.5), blocks={(2, -3, 0): "deepslate", (2, 0, 0): "deepslate"})
        world.st["dimension"] = "overworld"
        world.items.update({"iron_ingot": 3, "stick": 2, "crafting_table": 1})
        ex, state = world.session()
        _seed_camp(state)

        self.assertTrue(camp_pick_repair_ready(state, state.st))
        self.assertNotIn("请先补镐", MineDiamond.blocked(state))

        world.items.pop("iron_ingot")
        ex, state = world.session()
        _seed_camp(state)
        self.assertFalse(camp_pick_repair_ready(state, state.st))
        self.assertIn("补镐", MineDiamond.blocked(state))

    def test_camp_survives_a_checkpoint_round_trip(self):
        world = DiamondWorld(items={IRON: 1}, picks={IRON: 250}, held=IRON)
        _, state = world.session()
        memo = memo_for(state)
        _seed_camp(state)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "memo.json"
            memo.save_checkpoint(path)
            _, other_state = DiamondWorld().session()
            other = memo_for(other_state)
            self.assertTrue(other.load_checkpoint(path))
            self.assertEqual(other.get_diamond_camp(), memo.get_diamond_camp())

    def test_tunnel_column_rejects_gravel_or_lava_above(self):
        sides = ("deepslate",) * 4
        self.assertTrue(rock_column_ok("deepslate", "deepslate", "stone", "deepslate", sides))
        self.assertFalse(rock_column_ok("deepslate", "deepslate", "stone", "gravel", sides))
        self.assertFalse(rock_column_ok("deepslate", "deepslate", "stone", "lava", sides))
        self.assertFalse(rock_column_ok("deepslate", "deepslate", "stone", "air", sides))
        self.assertFalse(rock_column_ok("deepslate", "deepslate", "gravel", "deepslate", sides))
        self.assertFalse(rock_column_ok("lava", "deepslate", "stone", "deepslate", sides))

    def test_tunnel_heading_follows_nearest_same_layer_diamond(self):
        st = {"pos": [2.5, -2.0, 0.5]}
        camp = {"pos": [2, -2, 0], "heading": [0, 1]}

        self.assertEqual(tunnel_heading(st, camp, ((2, -2, 9), (0, -2, 0))), (-1, 0))
        self.assertEqual(tunnel_heading(st, camp, ((0, -8, 0),)), (0, 1))

    def test_night_work_only_on_the_verified_camp_route(self):
        world = ScriptedWorld(pos=(2.5, -2.0, 0.5), blocks={(2, -3, 0): "deepslate"})
        world.st.update(dimension="overworld", time_of_day=18000)
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_mine_shaft(CAMP_ENTRY, lowest_y=-2, lowest_pos=CAMP_POS, heading=(1, 0), route=CAMP_ROUTE)
        _seed_camp(state)

        self.assertTrue(night_work_ready(state, state.st))

        state.st["pos"] = [12.5, -2.0, 0.5]
        self.assertFalse(night_work_ready(state, state.st))

    def test_camp_tunnel_round_cuts_a_level_lane_and_returns(self):
        blocks = {(x, y, z): "deepslate" for x in range(2, 6) for y in (-3, -2, -1, 0) for z in (-1, 0, 1)}
        blocks[(2, -3, 0)] = "deepslate"
        world = ProspectWorld(start=(2.5, -2.0, 0.5), blocks=blocks, exposures={})
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_mine_shaft(CAMP_ENTRY, lowest_y=-2, lowest_pos=CAMP_POS, heading=(1, 0), route=CAMP_ROUTE)
        _seed_camp(state)
        memo.record_exposed_ore("diamond_ore", "deepslate_diamond_ore", (5, -2, 0), dimension="overworld")

        moved = None

        def flow():
            nonlocal moved
            moved = yield from camp_tunnel_round(
                ex, state, state.st, memo.get_diamond_camp(), steps=1,
            )

        drive(flow(), ex, state)

        self.assertEqual(moved, 1)
        camp = memo.get_diamond_camp()
        self.assertIn([3, -2, 0], camp["tunnel"])
        self.assertEqual([args["pos"] for op, args in world.calls if op == "dig"],
                         [[3, -1, 0], [3, -2, 0]])
        self.assertEqual(world.st["pos"], [2.5, -2.0, 0.5])


    def test_camp_tunnel_digs_redstone_beside_its_tread_before_cutting_on(self):
        # C-1532: redstone shares the diamond layer, so the camp round spends one nearby
        # recorded face before cutting the lane toward its diamond.
        redstone = (2, -1, 1)
        blocks = {(x, y, z): "deepslate" for x in range(2, 6) for y in (-3, -2, -1, 0) for z in (-1, 0, 1)}
        blocks[(2, -3, 0)] = "deepslate"
        blocks[(2, -1, 0)] = "air"  # The camp's own head cell: the face the ore is exposed through.
        blocks[redstone] = "deepslate_redstone_ore"
        world = ProspectWorld(start=(2.5, -2.0, 0.5), blocks=blocks, exposures={},
                              side_drops={redstone: "redstone"})
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_mine_shaft(CAMP_ENTRY, lowest_y=-2, lowest_pos=CAMP_POS, heading=(1, 0), route=CAMP_ROUTE)
        _seed_camp(state)
        memo.record_exposed_ore("redstone_ore", "deepslate_redstone_ore", redstone, dimension="overworld")
        memo.record_exposed_ore("diamond_ore", "deepslate_diamond_ore", (5, -2, 0), dimension="overworld")

        moved = None

        def flow():
            nonlocal moved
            moved = yield from camp_tunnel_round(
                ex, state, state.st, memo.get_diamond_camp(), steps=1,
            )

        drive(flow(), ex, state)

        self.assertEqual(moved, 1)
        digs = [tuple(args["pos"]) for op, args in world.calls if op == "dig"]
        self.assertEqual(digs[0], redstone)
        self.assertEqual(state.count("redstone"), 1)
        self.assertEqual(world.st["pos"], [2.5, -2.0, 0.5])
        world.assert_exhausted()

    def test_camp_route_alone_makes_night_work_dispatchable(self):
        start, ore = (0.5, -40, 0.5), (1, -40, 0)
        rock = {(x, y, z): "deepslate" for x in range(-3, 4)
                for y in range(-44, -36) for z in range(-3, 4)}
        rock.update({(0, -40, 0): "air", (0, -39, 0): "air", ore: "deepslate_diamond_ore"})
        world = ProspectWorld(start=start, blocks=rock, exposures={})
        world.st.update(is_day=False, time_of_day=14000)
        ex, state = world.session()
        bind_sections(world, state)
        route = ((0, 64, 0), *((i % 2, 64 - i, 0) for i in range(1, 105)))
        memo = memo_for(state)
        memo.set_diamond_camp(
            (0, -40, 0), dimension="overworld", shaft_entry=route[0], depth=-40,
            heading=(1, 0), route=route,
        )
        self.assertEqual(memo.get_diamond_camp()["route"][-1], [0, -40, 0])
        self.assertIsNone(memo.get_mine_shaft())

        self.assertTrue(diamond_night_site(state, state.st))
        self.assertEqual(MineDiamond.blocked(state), "")
        self.assertTrue(MineDiamond(count=1).can_start(state))

    def test_planner_holds_night_surface_trip_at_the_diamond_camp(self):
        world = ScriptedWorld(pos=(2.5, -2.0, 0.5), blocks={(2, -3, 0): "deepslate"})
        world.st.update(dimension="overworld", is_day=False, time_of_day=14000)
        world.items.update({"cooked_beef": 8, "iron_pickaxe": 1, "cobblestone": 32, "torch": 1})
        ex, state = world.session()
        _seed_camp(state)

        planner = RulePlanner(ledger=())
        hold = planner._night_mine_surface_wait(state, "gather_wood", food_return=False)

        self.assertIsNotNone(hold)
        self.assertIsNone(hold.skill)
        self.assertEqual(hold.idle_wake_on, "day")
        self.assertIn("冒夜返表", hold.reason)

        state.st["pos"] = [12.5, -2.0, 0.5]
        self.assertIsNone(planner._night_mine_surface_wait(state, "gather_wood", food_return=False))

    def test_camp_tunnel_turns_away_from_a_gravel_roof(self):
        blocks = {(x, y, z): "deepslate" for x in range(1, 8) for y in (-3, -2, -1, 0) for z in (-3, -2, -1, 0, 1, 2)}
        blocks[(3, 0, 0)] = "gravel"
        world = ProspectWorld(start=(2.5, -2.0, 0.5), blocks=blocks, exposures={})
        ex, state = world.session()
        memo = memo_for(state)
        _seed_camp(state)
        memo.record_seen("diamond_ore_known", "deepslate_diamond_ore", (6, -2, 0), dimension="overworld")

        moved = None

        def flow():
            nonlocal moved
            moved = yield from camp_tunnel_round(
                ex, state, state.st, memo.get_diamond_camp(), steps=1,
            )

        drive(flow(), ex, state)

        self.assertEqual(moved, 1)
        digs = [args["pos"] for op, args in world.calls if op == "dig"]
        self.assertEqual(digs, [[2, -1, -1], [2, -2, -1]])
        self.assertNotIn([3, -1, 0], digs)
        self.assertIn([2, -2, -1], memo.get_diamond_camp()["tunnel"])


    def test_carved_camp_room_returns_to_the_shaft_tread(self):
        blocks = {
            (3, -3, 0): "deepslate", (3, -2, 0): "deepslate", (3, -1, 0): "deepslate", (3, 0, 0): "deepslate",
            (4, -2, 0): "deepslate", (4, -1, 0): "deepslate",
            (3, -2, 1): "deepslate", (3, -1, 1): "deepslate",
            (3, -2, -1): "deepslate", (3, -1, -1): "deepslate",
        }
        world = ProspectWorld(start=(2.5, -2.0, 0.5), blocks=blocks, exposures={})
        ex, state = world.session()
        memo = memo_for(state)
        shaft = memo.set_mine_shaft(CAMP_ENTRY, lowest_y=-2, lowest_pos=CAMP_POS, heading=(1, 0), route=CAMP_ROUTE)

        drive(ensure_diamond_camp(ex, state, state.st, shaft=shaft, walked=CAMP_ROUTE), ex, state)

        camp = memo.get_diamond_camp()
        self.assertEqual(camp["pos"], list(CAMP_POS))
        self.assertEqual(camp["route"], [list(cell) for cell in CAMP_ROUTE])
        self.assertEqual(state.st["pos"], [2.5, -2.0, 0.5])
        self.assertEqual([args["pos"] for op, args in world.calls if op == "dig"],
                         [[3, -1, 0], [3, -2, 0]])

    def test_deepening_from_the_camp_keeps_the_surface_entry(self):
        world = ScriptedWorld(pos=(6.5, -6.0, 0.5), blocks={(6, -7, 0): "deepslate"})
        world.st["dimension"] = "overworld"
        ex, state = world.session()
        memo = memo_for(state)
        _seed_camp(state)
        deeper = ((2, -2, 0), (3, -3, 0), (4, -4, 0), (5, -5, 0), (6, -6, 0))

        drive(ensure_diamond_camp(ex, state, state.st, walked=deeper), ex, state)

        camp = memo.get_diamond_camp()
        self.assertEqual(camp["depth"], -6)
        self.assertEqual(camp["route"], [list(cell) for cell in (*CAMP_ROUTE, *deeper[1:])])
        self.assertEqual(camp["shaft_entry"], list(CAMP_ENTRY))
        self.assertTrue(route_ready(camp))


if __name__ == "__main__":
    unittest.main()
