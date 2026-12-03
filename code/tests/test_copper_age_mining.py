"""Offline regressions for stationary copper bonuses on the stone and iron paths."""
from __future__ import annotations

import math
import unittest
from copy import deepcopy

from mcagent.client import ApiError
from mcagent.loop.starter_skills import MineStone, reset_world_memo
from mcagent.runtime import Replan
from mcagent.skills.copper_mining import COPPER_ORE_FAMILY, collect_bonus_copper
from mcagent.skills.iron import SmeltIron, reset_iron_memo
from mcagent.skills.mine_shaft import branch_mine_level
from mcagent.skills.ore_ledger import mine_reachable_ores_and_record
from mcagent.skills.sightline import voxel_line_cells
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for

_VEIN = ((1, 64, 0), (0, 64, 1), (-1, 64, 0), (0, 64, -1), (1, 65, -1))
_IRON, _FURNACE = (-1, 65, 0), (0, 64, 2)
_DROPS = {"iron_ore": "raw_iron", "coal_ore": "coal", "stone": "cobblestone"}


class _CopperWorld(GridWorld):
    def __init__(self, blocks, *, items, pos=(0.5, 64, 0.5), uses=100, armor=0):
        super().__init__(pos=pos, blocks={(0, 63, 0): "stone", **blocks}, items=items)
        self.st.update(dimension="overworld", is_day=True, time_of_day=1000, armor_points=armor, held=None)
        self.uses = uses
        self.fail_digs = set()

    def inventory(self, timeout=10):
        inv = {**super().inventory(timeout), "held": self.st["held"]}
        for stack in inv["items"]:
            if self.uses is not None and stack["name"].endswith("_pickaxe"):
                stack["durability"] = [self.uses, 131]
        return inv

    def equip(self, item, slot="hand", *, stop_on=None):
        result = super().equip(item, slot, stop_on=stop_on)
        if slot == "hand":
            self.st["held"] = {"name": item}
            return {**result, "held": self.st["held"]}
        return result

    def find_blocks(self, types=None, radius=16, limit=20):
        return {"blocks": [{"pos": list(pos), "name": name} for pos, name in self.blocks.items()
                           if name in (types or ()) and math.dist(pos, self.st["pos"]) <= radius][:limit]}

    def dig(self, pos, collect=True, *, stop_on=None):
        if tuple(pos) in self.fail_digs:
            self.calls.append(("dig", {"pos": list(pos), "collect": collect}))
            raise ApiError("dig_unconfirmed", "test target remained")
        result = super().dig(pos, collect=collect, stop_on=stop_on)
        self.calls[-1][1]["collect"] = collect
        if self.uses is not None:
            self.uses -= 1
        if collect and (drop := _DROPS.get(result["dug"])):
            self.items[result["dug"]] -= 1
            self.items[drop] = self.items.get(drop, 0) + 1
        return result

    def digs(self):
        return [(tuple(fields["pos"]), fields["collect"]) for action, fields in self.calls if action == "dig"]


class _IronWorld(_CopperWorld):
    def __init__(self, blocks, *, items):
        super().__init__(blocks, items=items)
        self.sections = {key: [] for key in ("input", "output", "fuel")}

    def window_view(self, target, *, stop_on=None):
        assert self.blocks[tuple(target["pos"])] == "furnace"
        return {"window": "furnace", "sections": deepcopy(self.sections), "info": {}}

    def window_act(self, target, ops, *, stop_on=None):
        done = []
        for op in ops:
            if op["op"] == "put":
                item, count, section = op["item"], op["count"], op["to"]
                assert self.items[item] >= count and not self.sections[section]
                self.items[item] -= count
                self.sections[section] = [{"name": item, "count": count}]
                done.append({**op, "put": item})
            else:
                assert op["op"] == "take"
                section = op["from"]
                stack, = self.sections[section]
                item, count = stack["name"], stack["count"]
                assert op.get("item", item) == item and op.get("count", count) == count
                self.items[item] = self.items.get(item, 0) + count
                self.sections[section] = []
                done.append({**op, "took": {item: count}})
        if self.sections["input"] and self.sections["fuel"]:
            stack, = self.sections["input"]
            assert stack["name"] == "raw_iron"
            self.sections["output"] = [{"name": "iron_ingot", "count": stack["count"]}]
            self.sections["input"] = self.sections["fuel"] = []
        return {"done": done, "window": self.window_view(target)}


def _drive_result(flow, ex, state):
    result = None

    def capture():
        nonlocal result
        result = yield from flow

    steps = drive(capture(), ex, state)
    return result, steps


class CopperAgeMiningTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        reset_iron_memo()
        self.addCleanup(reset_world_memo)
        self.addCleanup(reset_iron_memo)

    def test_only_dry_visible_stationary_targets_are_cut(self):
        safe = ((2, 64, 0), (0, 64, 1))
        support, edge_support, hidden, flooded, roof, far = (
            (0, 63, 0), (1, 63, 0), (0, 65, -2), (2, 64, 1), (-1, 65, 0), (3, 65, 2),
        )
        ores = dict.fromkeys((*safe, support, edge_support, hidden, flooded, roof, far), "copper_ore")
        ores[safe[1]] = "deepslate_copper_ore"
        world = _CopperWorld({**ores, (0, 65, -1): "stone", (2, 64, 2): "water", (-1, 66, 0): "gravel"},
                             items={"stone_pickaxe": 1}, pos=(0.9, 64, 0.5))
        ex, state = world.session()
        attempts, _ = _drive_result(collect_bonus_copper(ex, state, budget=4), ex, state)
        self.assertEqual(attempts, 2)
        self.assertCountEqual(world.digs(), [(pos, False) for pos in safe])
        self.assertEqual(ex.acts, ["equip", "dig", "dig"])

    def test_failed_dig_consumes_budget_and_batch_never_exceeds_four(self):
        for budget, expected in ((2, 2), (10, 4)):
            with self.subTest(budget=budget):
                world = _CopperWorld(dict.fromkeys(_VEIN, "copper_ore"), items={"stone_pickaxe": 1})
                world.fail_digs.add(_VEIN[-1])
                ex, state = world.session()
                attempts, steps = _drive_result(collect_bonus_copper(ex, state, budget=budget), ex, state)
                self.assertEqual(attempts, expected)
                self.assertEqual(len(world.digs()), expected)
                self.assertEqual(sum(step.get("error_code") == "dig_unconfirmed" for step in steps), 1)

    def test_requires_stone_or_better_spare_swings_and_unmet_gear(self):
        for pick, armor, uses, expected in (
            ("wooden_pickaxe", 0, 50, 0), ("stone_pickaxe", 0, 2, 0), ("stone_pickaxe", 0, None, 4),
            ("stone_pickaxe", 6, 3, 2), ("iron_pickaxe", 5, 3, 2), ("iron_pickaxe", 6, 10, 0),
        ):
            with self.subTest(pick=pick, armor=armor, uses=uses):
                world = _CopperWorld(dict.fromkeys(_VEIN, "copper_ore"), items={pick: 1}, armor=armor, uses=uses)
                ex, state = world.session()
                attempts, _ = _drive_result(collect_bonus_copper(ex, state, budget=4), ex, state)
                self.assertEqual(attempts, expected)
                self.assertEqual(len(world.digs()), expected)
                self.assertEqual(world.uses, None if uses is None else uses - expected)
                if not expected:
                    self.assertEqual(ex.acts, [])

    def test_excluded_and_raw_copper_blocks_do_not_make_up_a_batch(self):
        a, b, raw = _VEIN[:3]
        world = _CopperWorld({a: "copper_ore", b: "copper_ore", raw: "raw_copper_block"}, items={"stone_pickaxe": 1})
        ex, state = world.session()
        self.assertEqual(_drive_result(collect_bonus_copper(ex, state, budget=4, excluded={b}), ex, state), (0, []))
        self.assertEqual(ex.acts, [])

    def test_does_not_start_if_second_target_changes_during_equip(self):
        first, second = _VEIN[:2]

        class ChangedVein(_CopperWorld):
            def equip(self, item, slot="hand", *, stop_on=None):
                result = super().equip(item, slot, stop_on=stop_on)
                self.blocks[second] = "iron_ore"
                return result

        world = ChangedVein({first: "copper_ore", second: "copper_ore"}, items={"stone_pickaxe": 1})
        ex, state = world.session()
        attempts, _ = _drive_result(collect_bonus_copper(ex, state, budget=4), ex, state)
        self.assertEqual(attempts, 0)
        self.assertEqual(ex.acts, ["equip"])
        self.assertEqual(world.blocks[second], "iron_ore")

    def test_hurt_receipt_stops_batch_immediately(self):
        class InterruptedVein(_CopperWorld):
            def dig(self, pos, collect=True, *, stop_on=None):
                assert stop_on == ("hurt", "death")
                return {**super().dig(pos, collect=collect, stop_on=stop_on), "interrupted_by": "hurt"}

        world = InterruptedVein(dict.fromkeys(_VEIN, "copper_ore"), items={"stone_pickaxe": 1})
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "中断"):
            drive(collect_bonus_copper(ex, state, budget=4), ex, state)
        self.assertEqual(ex.acts, ["equip", "dig"])

    def test_does_not_start_if_sightline_changes_during_equip(self):
        near, far = (0, 64, 1), (2, 65, 0)

        class BlockedVein(_CopperWorld):
            def equip(self, item, slot="hand", *, stop_on=None):
                result = super().equip(item, slot, stop_on=stop_on)
                self.blocks[(1, 65, 0)] = "stone"
                return result

        world = BlockedVein({near: "copper_ore", far: "copper_ore"}, items={"stone_pickaxe": 1})
        ex, state = world.session()
        attempts, _ = _drive_result(collect_bonus_copper(ex, state, budget=4), ex, state)
        self.assertEqual(attempts, 0)
        self.assertEqual(ex.acts, ["equip"])

    def test_branch_excludes_copper_as_bonus_but_still_records_it(self):
        # The branch protects the return column behind its origin.
        copper, coal = (0, 65, 1), (1, 65, 0)
        for exclusions in ((), COPPER_ORE_FAMILY):
            with self.subTest(exclusions=exclusions):
                world = _CopperWorld({copper: "raw_copper_block", coal: "coal_ore"}, items={"stone_pickaxe": 1})
                ex, state = world.session()
                drive(branch_mine_level(
                    ex, state, level_y=64, target_ores=("iron_ore",), max_length=1,
                    excluded_bonus_ores=exclusions,
                ), ex, state)
                self.assertEqual(world.digs(), [(coal, False)] if exclusions else [(coal, False), (copper, False)])
                if exclusions:
                    self.assertEqual([entry.pos for entry in memo_for(state).query("copper_ore")], [copper])

    def test_branch_rechecks_excluded_ores_after_equipping(self):
        target = (1, 65, 0)

        class ChangedOre(_CopperWorld):
            def equip(self, item, slot="hand", *, stop_on=None):
                result = super().equip(item, slot, stop_on=stop_on)
                self.blocks[target] = "raw_copper_block"
                return result

        world = ChangedOre({target: "coal_ore"}, items={"stone_pickaxe": 1})
        ex, state = world.session()
        drive(branch_mine_level(
            ex, state, level_y=64, target_ores=("iron_ore",), max_length=1,
            excluded_bonus_ores=COPPER_ORE_FAMILY,
        ), ex, state)
        self.assertEqual(ex.acts, ["equip"])
        self.assertEqual(world.blocks[target], "raw_copper_block")

    def test_ledger_rechecks_bonus_exclusions_after_equipping(self):
        target = (-1, 65, 0)

        class ChangedOre(_CopperWorld):
            def equip(self, item, slot="hand", *, stop_on=None):
                result = super().equip(item, slot, stop_on=stop_on)
                self.blocks[target] = "raw_copper_block"
                return result

        for world_type, exclusions, expected in (
            (_CopperWorld, (), [(target, True)]),
            (ChangedOre, (), []),
            (ChangedOre, COPPER_ORE_FAMILY, []),
        ):
            with self.subTest(world_type=world_type, exclusions=exclusions):
                world = world_type({target: "coal_ore"}, items={"stone_pickaxe": 1})
                ex, state = world.session()
                drive(mine_reachable_ores_and_record(
                    ex, state, allow_scan=True, excluded_bonus_ores=exclusions,
                ), ex, state)
                self.assertEqual(world.digs(), expected)
                if world_type is ChangedOre:
                    self.assertEqual(ex.acts, ["equip"])
                    self.assertEqual(world.blocks[target], "raw_copper_block")

    def test_step_ledger_keeps_exclusions_for_discovered_vein_neighbors(self):
        seed, neighbor = (1, 65, 0), (1, 65, 1)
        for exclusions in ((), ("minecraft:raw_copper_block",)):
            with self.subTest(exclusions=exclusions):
                world = _CopperWorld(
                    {seed: "copper_ore", neighbor: "raw_copper_block"}, items={"stone_pickaxe": 1},
                )
                ex, state = world.session()
                count, _ = _drive_result(mine_reachable_ores_and_record(
                    ex, state, blocks=[{"name": "copper_ore", "pos": seed}], allow_step=True,
                    excluded_bonus_ores=exclusions,
                ), ex, state)
                expected = [(seed, False)] if exclusions else [(seed, False), (neighbor, False)]
                self.assertEqual(count, len(expected))
                self.assertEqual(world.digs(), expected)
                if exclusions:
                    self.assertEqual([entry.pos for entry in memo_for(state).query("copper_ore")], [neighbor])

    def test_branch_keeps_explicit_target_priority_even_if_excluded_as_bonus(self):
        copper, coal = (-1, 65, 0), (1, 65, 0)
        world = _CopperWorld({copper: "copper_ore", coal: "coal_ore"}, items={"stone_pickaxe": 1})
        ex, state = world.session()
        hits, _ = _drive_result(branch_mine_level(
            ex, state, level_y=64, target_ores=("copper_ore",), max_length=1,
            excluded_bonus_ores=COPPER_ORE_FAMILY,
        ), ex, state)
        self.assertEqual(hits, [list(copper)])
        self.assertEqual(ex.acts, [])

    def test_stone_mining_uses_stationary_copper_path_before_resuming(self):
        copper = ((1, 64, 0), (-1, 65, 0))
        coal, stone = (0, 65, -1), (0, 65, 1)
        world = _CopperWorld({**dict.fromkeys(copper, "copper_ore"), coal: "coal_ore", stone: "stone"},
                             items={"stone_pickaxe": 1})
        ex, state = world.session()
        drive(MineStone(count=1), ex, state)
        first, *bonus, last = world.digs()
        self.assertEqual(first, (coal, True))
        self.assertCountEqual(bonus, [(pos, False) for pos in copper])
        self.assertEqual(last, (stone, True))
        self.assertNotIn("move_to", ex.acts)
        self.assertEqual(state.count("cobblestone"), 1)

    def test_stone_approach_picks_up_on_route_without_a_detour(self):
        stone, on_route, off_route = (6, 65, 0), (2, 64, 0), (0, 64, -2)

        class PassivePickupWorld(_CopperWorld):
            def __init__(self, blocks):
                super().__init__(blocks, items={"stone_pickaxe": 1})
                self.drops = {}

            def dig(self, pos, collect=True, *, stop_on=None):
                result = super().dig(pos, collect=collect, stop_on=stop_on)
                if result["dug"] == "copper_ore":
                    assert not collect
                    self.drops[tuple(pos)] = 2
                return result

            def move_to(self, *args, **kwargs):
                start = self.st["pos"]
                assert kwargs.get("entity_id") is None
                super().move_to(*args, **kwargs)
                # Model only the known collision with a settled drop. The normal
                # stone approach stops within its requested range of the face.
                dest = [4.5, 64.0, 0.5]
                for cell in voxel_line_cells(start, dest):
                    if amount := self.drops.pop(cell, 0):
                        self.items["raw_copper"] = self.items.get("raw_copper", 0) + amount
                self.st["pos"] = dest
                return {"pos": dest}

        floor = {(x, 63, 0): "dirt" for x in range(1, 6)}
        control = PassivePickupWorld({**floor, stone: "stone"})
        world = PassivePickupWorld({**floor, stone: "stone", on_route: "copper_ore", off_route: "copper_ore"})
        for fixture in (control, world):
            ex, state = fixture.session()
            drive(MineStone(count=1), ex, state)
            self.assertEqual(state.count("cobblestone"), 1)
            self.assertEqual(state.count("raw_copper"), 2 if fixture is world else 0)

        control_moves = [fields for action, fields in control.calls if action == "move_to"]
        self.assertEqual([move["pos"] for move in control_moves], [list(stone)])
        self.assertEqual([fields for action, fields in world.calls if action == "move_to"], control_moves)
        self.assertCountEqual(world.digs()[:-1], [(on_route, False), (off_route, False)])
        self.assertEqual(world.drops, {off_route: 2})

    def test_stone_mining_cannot_bypass_copper_gate_via_generic_bonus(self):
        stone = (0, 65, 1)
        world = _CopperWorld({**dict.fromkeys(_VEIN, "copper_ore"), stone: "stone"},
                             items={"iron_pickaxe": 1}, armor=6)
        ex, state = world.session()
        drive(MineStone(count=1), ex, state)
        self.assertEqual(world.digs(), [(stone, True)])
        self.assertEqual(state.count("cobblestone"), 1)

    def test_iron_mined_before_any_opportunistic_copper(self):
        blocks = {_IRON: "iron_ore", _FURNACE: "furnace", **dict.fromkeys(_VEIN, "copper_ore")}
        world = _IronWorld(blocks, items={"stone_pickaxe": 1, "furnace": 1, "coal": 1})
        ex, state = world.session()
        drive(SmeltIron(count=1), ex, state)
        first, *bonus, reclaimed = world.digs()
        self.assertEqual(first, (_IRON, True))
        self.assertEqual(len(bonus), 4)
        self.assertTrue(all(pos in _VEIN and not collect for pos, collect in bonus))
        self.assertEqual(reclaimed, (_FURNACE, True))
        self.assertEqual(state.count("iron_ingot"), 1)
