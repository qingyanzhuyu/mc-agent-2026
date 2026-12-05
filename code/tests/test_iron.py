"""GridWorld + 显式窗口响应脚本；不模拟熔炉计时/物理，协议见 API §4.9。"""
from __future__ import annotations

import copy
import math
import tempfile
import unittest
from dataclasses import replace
from functools import partial
from itertools import product
from pathlib import Path
from unittest.mock import patch

from requests import ReadTimeout

from mcagent.client import ApiError
from mcagent.loop import CampaignPlanner, RulePlanner
from mcagent.loop.goals import GOAL_MAP
from mcagent.loop.reserve import ReservationBook, bind_reservation_book
from mcagent.loop.starter_skills import ScoutIsland, reset_world_memo
from mcagent.planner import skill_choice
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import REGISTRY
from mcagent.skills import base as skill_base
from mcagent.skills import reach
from mcagent.skills.declutter import drop_junk_in_place
from mcagent.skills.field import LocalMoveMiss, _KNOWN_SUPPORT, _standable_cell, move_local
from mcagent.skills.furnace_lease import lease_book_for
from mcagent.skills.iron import (
    FIRST_TRIP_BATCH, TRIP_MINING_SECONDS, SmeltIron, _IronRibsEmpty, _OreExclusions, _UnsafeOreBatch, _cave_edges_for,
    _cool_iron_route, _exhausted_shafts_for, _flooded_chunks_for, _prospect_step_limit,
    _retry_surface_start, reset_iron_memo,
)
from mcagent.skills.iron_gear import CraftIronGear
from mcagent.skills.iron_lava import FillLavaBucket
from mcagent.skills.iron_trip import MIN_EXIT_USES, SURFACE_RETRY_Y
from mcagent.skills.landmark_nav import LandmarkRouteBlocked, walk_to_landmark_anchor
from mcagent.skills.mine_return import (
    MINE_TRAILS, record_mine_trail, recorded_mine_waypoints, return_to_surface_from_mine,
)
from mcagent.skills.mine_shaft import (
    branch_mine_level, column_has_water, horizontal_step, navigate_to_shaft, safe_horizontal_cell,
    plug_or_detour_water,
    shaft_entry_cooling, shaft_entry_recently_blocked,
)
from mcagent.skills.mining import (
    SOLID_SUPPORT, MineStepUnsafe, MiningToolUnavailable, mine_step, safe_mine_column, try_craft_spare_stone_pick,
)
from mcagent.skills.nav import NavRouteBlocked, _blacklist_hop
from mcagent.skills.ore_ledger import mine_reachable_ores_and_record, record_ore_observations
from mcagent.skills.recipes import CraftWindowFault, craft_recipe
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.sightline import block_cell
from mcagent.skills.surface_return import is_underground, remember_underground
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.workstations import TempStationUnavailable
from mcagent.skills.world_memo import memo_for


def view(input_count=0, output=0, fuel=None):
    return {"window": "furnace", "sections": {
        "input": [{"name": "raw_iron", "count": input_count}] if input_count else [],
        "fuel": [{"name": fuel, "count": 1}] if fuel else [],
        "output": [{"name": "iron_ingot", "count": output}] if output else [],
    }, "info": {"burning": bool(input_count), "progress": 0.5, "fuel_left": 0.5}}


class IronWorld(GridWorld):
    """只返回测试明确安排的暴露矿与窗口快照，不扩展共享 GridWorld。"""

    def __init__(self, items=None, blocks=None, views=None):
        ground = {(x, 63, z): "stone" for x in range(-2, 10) for z in range(-2, 3)}
        ground.update(blocks or {})
        super().__init__(blocks=ground, items=items if items is not None else
                         {"stone_pickaxe": 1, "furnace": 1, "coal": 1})
        self.views = list(views or [view(), view(input_count=3), view(output=3), view()])
        self.last_view = view()
        self.no_drop = False

    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        return {**inv, "empty_slots": 36 - len(inv["items"])}

    def find_blocks(self, types=None, radius=16, limit=20):
        self.calls.append(("find_blocks", {"types": types, "radius": radius, "limit": limit}))
        if types is None:
            return {"radius": radius, "blocks": {}}
        return {"blocks": [{"pos": list(p), "name": n} for p, n in self.blocks.items()
                           if n in types and sum((a-b)**2 for a, b in zip(p, self.st["pos"])) <= radius**2][:limit]}

    def craft(self, item, count=1, *, stop_on=None):
        self.calls.append(("craft", {"item": item, "count": count}))
        if item == "raw_iron":
            self._need("raw_iron_block")
            self.items["raw_iron_block"] -= count
            self.items["raw_iron"] = self.items.get("raw_iron", 0) + 9 * count
        elif item.endswith("_planks"):
            log = item.removesuffix("_planks") + "_log"
            self._need(log)
            self.items[log] -= count
            self.items[item] = self.items.get(item, 0) + 4 * count
        else:
            raise ApiError("missing_item", f"不支持夹具配方 {item}")
        return {"crafted": item, "count": count}

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        if tool is not None:
            self._need(tool)
        result = super().dig(pos, collect=collect, stop_on=stop_on)
        self.calls[-1][1]["collect"] = collect
        if tool is not None:
            self.calls[-1][1]["tool"] = result["tool"] = tool
        name = result["dug"]
        # 此用例显式安排的掉落；不声称是通用矿石/附魔规则。
        if name in ("iron_ore", "deepslate_iron_ore", "coal_ore", "deepslate_coal_ore"):
            if collect:
                self.items[name] -= 1
            drop = "raw_iron" if "iron" in name else "coal"
            if not self.no_drop:
                self.items[drop] = self.items.get(drop, 0) + 1
        return result

    def window_view(self, target, *, stop_on=None):
        self.calls.append(("window_view", {"target": target}))
        if self.views:
            self.last_view = self.views.pop(0)
        return copy.deepcopy(self.last_view)

    def window_act(self, target, ops, *, stop_on=None):
        self.calls.append(("window_act", {"target": target, "ops": ops}))
        for op in ops:
            if op["op"] == "put":
                assert self.items.get(op["item"], 0) >= op["count"]
                self.items[op["item"]] -= op["count"]
            elif op["from"] == "output":
                self.items["iron_ingot"] = self.items.get("iron_ingot", 0) + op["count"]
        return {}


class MineFurnaceWorld(IronWorld):
    table = (-1, 40, 0)

    def __init__(self, items, *, local_table=False, full=False):
        blocks = {(x, 39, z): "stone" for x in range(-2, 3) for z in range(-2, 3)}
        blocks.update(dict.fromkeys(((0, 42, 0), (-1, 41, 0), (-2, 40, 0),
                                     (-1, 40, -1), (-1, 40, 1)), "stone"))
        if local_table:
            blocks[self.table] = "crafting_table"
        super().__init__(items=items, blocks=blocks, views=[view(), view(output=3), view()])
        self.st.update(dimension="overworld", pos=[0.5, 40.0, 0.5])
        self.full = full

    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        if self.full:
            inv["empty_slots"] = int(not self.items.get("leaf_litter"))
        return inv

    def drop(self, item, count=1, *, stop_on=None):
        self.calls.append(("drop", {"item": item, "count": count}))
        self.items[item] -= count
        return {"dropped": item, "count": count}

    def craft(self, item, count=1, *, stop_on=None):
        if item not in ("crafting_table", "furnace"):
            return super().craft(item, count, stop_on=stop_on)
        self.calls.append(("craft", {"item": item, "count": count}))
        if item == "furnace" and not self.find_blocks(types=["crafting_table"], radius=4)["blocks"]:
            raise ApiError("need_crafting_table", "no table at the scripted worksite")
        material, cost = ("oak_planks", 4) if item == "crafting_table" else ("cobblestone", 8)
        if self.items.get(material, 0) < cost * count:
            raise ApiError("missing_ingredients", item)
        if self.inventory()["empty_slots"] == 0:
            raise ApiError("inventory_full", item)
        self.items[material] -= cost * count
        self.items[item] = self.items.get(item, 0) + count
        return {"crafted": item, "gained": count}


class _StackedIronWorld(IronWorld):
    def inventory(self, timeout=10):
        stacks = []
        for item, count in self.items.items():
            for start in range(0, count, 64):
                stacks.append({"name": item, "count": min(64, count - start), "slot": len(stacks)})
        return {"items": stacks, "empty_slots": 36 - len(stacks)}

    def drop(self, item, count, *, stop_on=None):
        self.calls.append(("drop", {"item": item, "count": count}))
        self.items[item] -= count
        return {"inventory": dict(self.items)}


class VeinWorld(IronWorld):
    def __init__(self, blocks, *, uses=40, slots=2, items=None):
        super().__init__(blocks=blocks, items=items)
        self.slots = slots
        self.st["held"] = {"name": "stone_pickaxe", "durability": [uses, 131]}

    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        held = copy.deepcopy(self.st["held"])
        inv["held"] = held
        for item in inv["items"]:
            if item["name"] == held["name"]:
                item["durability"] = held["durability"]
        if self.slots is not None:
            inv["empty_slots"] = self.slots
        else:
            inv.pop("empty_slots")
        return inv

    def dig(self, pos, collect=True, *, stop_on=None):
        result = super().dig(pos, collect=collect, stop_on=stop_on)
        self.st["held"]["durability"][0] -= 1
        return result


class ProspectingWorld(IronWorld):
    """显式安排揭开表层后的暴露矿；不模拟矿物生成、重力或寻路。"""

    def __init__(self, *args, exposed_after=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.exposed_after = exposed_after or {}

    def find_blocks(self, *args, **kwargs):
        result = super().find_blocks(*args, **kwargs)
        result["blocks"] = [b for b in result["blocks"]
                            if self.exposed_after.get(tuple(b["pos"])) not in self.blocks]
        return result


class LandingSweepWorld(ProspectingWorld):
    """Expose side ores after a real stair cut; optionally delay the diamond until pickup."""

    def __init__(self, ores, *, picks, y=42, blocks=None, items=None, views=None, delayed_diamond=None):
        self.landing = (1, y - 1, 0)
        self.landing_pos = [1.5, float(y - 1), 0.5]
        floor = {(0, y - 1, 0): "stone", (1, y - 2, 0): "stone"}
        super().__init__(blocks=floor | {self.landing: "stone"} | ores | (blocks or {}),
                         items={**{pick: len(uses) for pick, uses in picks.items()},
                                "charcoal": 1, **(items or {})},
                         exposed_after=dict.fromkeys(ores, self.landing), views=views)
        self.st["pos"][1] = float(y)
        self.pick_uses = picks
        self.delayed_diamond = delayed_diamond
        self.pending_diamond = None

    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        rows = [row for row in inv["items"] if row["name"] not in self.pick_uses]
        for pick, uses in self.pick_uses.items():
            for life in uses:
                rows.append({"name": pick, "count": 1, "slot": len(rows), "durability": [life, 250]})
        inv["items"] = rows
        return inv

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        receipt = super().dig(pos, collect=collect, tool=tool, stop_on=stop_on)
        self.calls[-1][1].update(stance=tuple(self.st["pos"]), on_ground=self.st["on_ground"])
        if tuple(pos) == self.delayed_diamond:
            self.pending_diamond = (pos[0], self.landing[1], pos[2])
        elif drop := {"diamond_ore": "diamond", "gold_ore": "raw_gold"}.get(receipt["dug"]):
            self.items[drop] = self.items.get(drop, 0) + 1
            receipt["gained"] = {drop: 1}
        return receipt

    def move_to(self, *args, pos=None, rng=1, **kwargs):
        receipt = super().move_to(*args, pos=pos, rng=rng, **kwargs)
        self.calls[-1][1]["range"] = rng
        if block_cell(receipt["pos"]) == self.pending_diamond:
            self.items["diamond"] = self.items.get("diamond", 0) + 1
            self.pending_diamond = None
        return receipt


class SnowProspectingWorld(ProspectingWorld):
    def __init__(self):
        # The scripted scan lists exposed surface blocks before hidden rock.
        blocks = {(x, y, z): ("snow" if y == 68 else "snow_block" if y == 67 else
                              "dirt" if y == 66 else "stone")
                  for y in range(68, 49, -1) for x in range(-1, 8) for z in range(-1, 2)}
        ore = (6, 63, 0)
        blocks[ore] = "iron_ore"
        # The snowpack hides the rock/soil from find_blocks, as on the recorded start.
        hidden = {pos: (0, 68, 0) for pos in blocks if pos[1] < 67}
        hidden[ore] = (5, 63, 0)
        super().__init__(blocks=blocks, exposed_after=hidden, views=[view(), view(output=1), view()])
        self.blocks = blocks
        self.st["pos"][1] = 68.0
        self.snow_properties = {"layers": "1"}

    def get_block(self, pos):
        block = super().get_block(pos)
        if block["name"] == "snow":
            block["properties"] = dict(self.snow_properties)
        if block["name"] in ("snow", "snow_block"):
            block["harvest_tool_ok"] = False
        return block

    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        next(row for row in inv["items"] if row["name"] == "stone_pickaxe")["durability"] = [131, 131]
        return inv

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        result = super().dig(pos, collect=collect, tool=tool, stop_on=stop_on)
        if result["dug"] in ("snow", "snow_block"):
            result["warning"] = "Tool may not harvest drops"
        return result


class IronBranchWorld(ProspectingWorld):
    def __init__(self, *, y=16, ore=None, exposed_by=None, flooded_spine=False, blocks=None):
        if blocks is None:
            blocks = {(x, by, z): "stone" for x in range(-17, 19) for by in range(y - 1, y + 4)
                      for z in range(-17, 18) if (x, by, z) not in ((0, y, 0), (0, y + 1, 0))}
        if ore is not None:
            blocks[ore] = "iron_ore"
        if flooded_spine:
            blocks[(1, y, 0)] = "water"
        super().__init__(blocks=blocks, exposed_after={ore: exposed_by} if ore is not None else {},
                         views=[view(), view(output=1), view()])
        self.st["pos"][1] = float(y)
        self.pick_uses = 131

    def inventory(self, timeout=10):
        inventory = super().inventory(timeout)
        for row in inventory["items"]:
            if row["name"] == "stone_pickaxe":
                row["durability"] = [self.pick_uses, 131]
        return inventory


class BlockedIronBranchWorld(IronBranchWorld):
    def __init__(self, *, y=16, allow_digs=(), **kwargs):
        super().__init__(y=y, **kwargs)
        self.allow_digs = allow_digs
        self.coal = (2, y + 1, 2)
        self.blocks[self.coal] = "coal_ore"
        self.blocks.pop((2, y + 2, 2))  # Exposed above, but not reachable from the tunnel.

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        if tuple(pos) in self.allow_digs:
            return super().dig(pos, collect=collect, tool=tool, stop_on=stop_on)
        self.calls.append(("dig", {"pos": list(pos)}))
        code = "protected_region" if pos[2] < 0 else "dig_unconfirmed"
        raise ApiError(code, "test cut remained intact")

    def get_block(self, pos):
        self.calls.append(("get_block", {"pos": tuple(pos)}))
        return super().get_block(pos)


class ProspectPickWorld(ProspectingWorld):
    passive_dig_drops = frozenset({"crafting_table"})

    def __init__(self, supplies, *, y=40, table=False, break_fault=None):
        side = (0, y, 1)
        blocks = {(1, by, 0): "stone" for by in range(y - 2, y + 2)}
        blocks.update({(0, y - 1, 0): "stone", (0, y - 1, 1): "stone",
                       (-1, y, 0): "stone", (2, y - 2, 0): "stone",
                       (2, y - 1, 0): "iron_ore", (2, y, 0): "stone"})
        if y < 56:
            blocks[(0, y + 3, 0)] = "stone"
        if table:
            blocks[side] = "crafting_table"
        super().__init__(items={"stone_pickaxe": 1, "furnace": 1, "coal": 1, "blackstone": 3,
                               **supplies},
                         blocks=blocks, exposed_after={(2, y - 1, 0): (1, y - 1, 0)},
                         views=[view(), view(output=1), view()])
        self.st["pos"][1] = float(y)
        self.first_cut = (1, y + 1, 0)
        self.side = side
        self.break_fault = break_fault
        self.held = "stone_pickaxe"
        self.dug_with = {}

    def enclose_worksite(self, *, open_side=False):
        x, y, z = block_cell(self.st["pos"])
        self.blocks.update(dict.fromkeys(product(range(x - 4, x + 5), range(y - 4, y + 7),
                                                range(z - 4, z + 5)), "bedrock"))
        self.blocks.update({(x, y - 1, z): "stone", (x, y, z): "air", (x, y + 1, z): "air"})
        if open_side:
            self.blocks[self.side] = "air"
        self.invalidate_block_cache()

    def inventory(self, timeout=10):
        return {**super().inventory(timeout), "held": {"name": self.held} if self.held else None}

    def equip(self, item, slot="hand", *, stop_on=None):
        result = super().equip(item, slot, stop_on=stop_on)
        self.held = item
        return result

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        cell = tuple(pos)
        self.dug_with[cell] = tool or self.held
        result = super().dig(pos, collect=collect, tool=tool, stop_on=stop_on)
        result["tool"] = self.dug_with[cell]
        if cell == self.first_cut and result["dug"] == "stone":
            self.items["stone_pickaxe"] -= 1
            if not self.items["stone_pickaxe"]:
                self.held = None
            if self.break_fault == "warning":
                result["warning"] = "injected wrong-tier warning"
            if self.break_fault == "wet":
                self.st["in_water"] = True
            if self.break_fault == "lava":
                self.st["in_lava"] = True
        return result

    def craft(self, item, count=1, *, stop_on=None):
        if item not in ("stick", "crafting_table", "stone_pickaxe"):
            return super().craft(item, count, stop_on=stop_on)
        materials, gained = {
            "stick": ({"oak_planks": 2}, 4),
            "crafting_table": ({"oak_planks": 4}, 1),
            "stone_pickaxe": ({"blackstone": 3, "stick": 2}, 1),
        }[item]
        self.calls.append(("craft", {"item": item, "count": count}))
        if item == "stone_pickaxe" and not self.find_blocks(types=["crafting_table"], radius=5)["blocks"]:
            raise ApiError("need_crafting_table", "no table at the scripted worksite")
        if any(self.items.get(name, 0) < n * count for name, n in materials.items()):
            raise ApiError("missing_ingredients", item)
        for name, n in materials.items():
            self.items[name] -= n * count
        self.items[item] = self.items.get(item, 0) + gained * count
        return {"crafted": item, "gained": gained * count}


class MineStairRetreatTests(unittest.TestCase):
    def test_brake_retries_take_opposite_first_stairs_from_the_same_working(self):
        for attempt, expected_z in ((3, 4), (4, 2)):
            with self.subTest(attempt=attempt):
                start = (3.5, 40, 3.5)
                blocks = {(x, y, z): "stone" for x in range(9) for y in range(35, 44) for z in range(9)}
                for x, y in ((1, 42), (2, 41), (3, 40)):
                    for dy in (0, 1, 2):
                        blocks.pop((x, y + dy, 3), None)
                world = ProspectingWorld(blocks=blocks)
                world.st["pos"] = list(start)
                ex, state = world.session()
                record_mine_trail(state, [(1.5, 42, 3.5), (2.5, 41, 3.5), start],
                                  scope=state.world_scope(), dry_descent=True, surface_entry=True)
                skill = SmeltIron(count=1)
                skill.shaft_redirect = attempt

                def first_landing():
                    flow = skill._prospect(ex, state, _OreExclusions(), in_reach_only=True)
                    try:
                        for step in flow:
                            yield step
                            if step["op"] == "move_to":
                                return
                    finally:
                        flow.close()

                drive(first_landing(), ex)
                self.assertEqual(block_cell(state.pos), (3, 39, expected_z))

    def test_ore_pickup_drift_keeps_coal_only_on_known_dry_tread(self):
        coal = (1, 133, 1)
        route = [(0.5, 134.0, 3.5), (0.5, 133.0, 2.5), (0.5, 133.0, 1.5), (0.5, 132.0, 0.5)]
        landing = [0.5, 133.0, 2.3]
        floor = (0, 132, 2)

        class PickupWorld(IronWorld):
            def dig(self, pos, collect=True, *, stop_on=None):
                result = super().dig(pos, collect=collect, stop_on=stop_on)
                if collect and tuple(pos) == coal:
                    self.st["pos"] = landing
                    self.blocks[floor] = live_floor
                return result

        for recorded, live_floor in (
            ("trail", "stone"), ("shaft", "stone"), (None, "stone"), ("shaft", "air"), ("shaft", "water"),
        ):
            with self.subTest(recorded=recorded, floor=live_floor):
                world = PickupWorld(items={"stone_pickaxe": 1}, blocks={
                    (0, 131, 0): "stone", (0, 132, 1): "stone", floor: "stone", coal: "coal_ore",
                })
                world.st["pos"] = list(route[-1])
                ex, state = world.session()
                if recorded == "trail":
                    record_mine_trail(state, route, scope=state.world_scope(), dry_descent=True, surface_entry=True)
                elif recorded == "shaft":
                    cells = list(map(block_cell, route))
                    memo_for(state).set_mine_shaft(cells[0], lowest_pos=cells[-1], lowest_y=132, route=cells)

                def sweep():
                    mined = yield from mine_reachable_ores_and_record(
                        ex, state, blocks=[{"name": "coal_ore", "pos": coal}],
                    )
                    self.assertEqual(mined, 1)

                if recorded and live_floor == "stone":
                    drive(sweep(), ex)
                    self.assertNotIn("move_to", ex.acts)
                else:
                    with self.assertRaisesRegex(Replan, "顺手采矿后未确认邻近矿道站位安全"):
                        drive(sweep(), ex)
                self.assertEqual(state.count("coal"), 1)
                self.assertEqual(state.pos, landing)

    def test_ore_pickup_can_retreat_three_steps_on_recorded_mine_stairs(self):
        coal = (1, 52, 0)
        route = [(x + 0.5, float(52 - x), 0.5) for x in range(-4, 1)]

        class PickupWorld(IronWorld):
            def dig(self, pos, collect=True, *, stop_on=None):
                result = super().dig(pos, collect=collect, stop_on=stop_on)
                if collect and tuple(pos) == coal:
                    self.st["pos"] = list(route[1])
                return result

        world = PickupWorld(items={"stone_pickaxe": 1},
                            blocks={**{(x, 51 - x, 0): "stone" for x in range(-4, 1)}, coal: "coal_ore"})
        world.st["pos"] = list(route[-1])
        ex, state = world.session()
        record_mine_trail(state, route, scope=state.world_scope(), dry_descent=True, surface_entry=True)

        def sweep():
            mined = yield from mine_reachable_ores_and_record(
                ex, state, blocks=[{"name": "coal_ore", "pos": coal}],
            )
            self.assertEqual(mined, 1)

        drive(sweep(), ex)
        self.assertEqual(state.count("coal"), 1)
        self.assertEqual(tuple(state.pos), route[1])

    def test_ore_sweep_retraces_after_dry_dig_approach_but_rejects_unsafe_drift(self):
        coal = (5, 65, 0)
        origin = (0.5, 64.0, 0.5)

        class ApproachWorld(IronWorld):
            def dig(client, pos, collect=True, *, stop_on=None):
                self.assertEqual(tuple(client.st["pos"]), (1.5, 64.0, 0.5))
                self.assertFalse(collect)
                result = super().dig(pos, collect=collect, stop_on=stop_on)
                client.st["pos"] = list(landing)
                if unsafe == "no_floor":
                    x, y, z = block_cell(landing)
                    client.blocks.pop((x, y - 1, z))
                elif unsafe == "airborne":
                    client.st["on_ground"] = False
                elif unsafe == "disconnected":
                    del client.blocks[(1, 63, 1)], client.blocks[(2, 63, 0)]
                return result

        for landing, unsafe in (
            ((2.5, 64.0, 0.5), None),
            ((2.5, 64.0, 1.5), None),
            ((2.5, 64.0, 0.5), "no_floor"),
            ((2.5, 64.0, 0.5), "airborne"),
            ((2.5, 64.0, 1.5), "disconnected"),
            ((4.5, 64.0, 0.5), "off_route"),
        ):
            with self.subTest(landing=landing, unsafe=unsafe):
                world = ApproachWorld(items={"stone_pickaxe": 1}, blocks={coal: "coal_ore"})
                world.st["pos"] = list(origin)
                ex, state = world.session()

                def sweep():
                    mined = yield from mine_reachable_ores_and_record(
                        ex, state, blocks=[{"name": "coal_ore", "pos": coal}], allow_step=True,
                        collect_in_place=False,
                    )
                    self.assertEqual(mined, 1)

                if unsafe is not None:
                    with self.assertRaisesRegex(Replan, "顺手采矿期间离开已确认的矿道站位"):
                        drive(sweep(), ex)
                    self.assertEqual(tuple(state.pos), landing)
                else:
                    steps = drive(sweep(), ex)
                    self.assertEqual(steps[-1]["reason"], "ore_sweep_return")
                    self.assertEqual(tuple(state.pos), origin)
                    self.assertEqual(state.count("coal"), 1)

    def test_field_support_contains_mining_support(self):
        self.assertEqual(SOLID_SUPPORT - _KNOWN_SUPPORT, set())

    def test_local_move_returns_to_previous_stair_on_rock_support(self):
        previous = (1.5, -30.0, 0.5)
        for support in ("dripstone_block", "calcite", "smooth_basalt", "terracotta", "obsidian"):
            with self.subTest(support=support):
                world = GridWorld(pos=(0.5, -31.0, 0.5), blocks={(0, -32, 0): "stone", (1, -31, 0): support})
                ex, state = world.session()
                self.assertTrue(_standable_cell(ex, previous))
                drive(move_local(ex, state, previous, require_move=True), ex)
                self.assertEqual(tuple(state.pos), previous)

    def test_local_move_still_rejects_blocked_headroom_on_dripstone(self):
        world = GridWorld(pos=(0.5, -31.0, 0.5), blocks={
            (0, -32, 0): "stone", (1, -31, 0): "dripstone_block", (1, -29, 0): "stone",
        })
        ex, state = world.session()
        previous = (1.5, -30.0, 0.5)
        self.assertFalse(_standable_cell(ex, previous))
        with self.assertRaisesRegex(LocalMoveMiss, "两格净空尚未确认"):
            drive(move_local(ex, state, previous, require_move=True), ex)
        self.assertNotIn("move_to", ex.acts)

    def test_prospect_backtracks_into_previous_stair_cell(self):
        previous = (0.5, 41.0, 0.5)
        lower = (0.5, 40.0, 1.5)
        world = IronWorld(blocks={(0, 40, 0): "stone", (0, 39, 1): "stone", (0, 40, 1): "stone"})
        world.st["pos"] = list(previous)
        ex, state = world.session()
        move = world.move_to
        retreat_ranges = []

        def move_with_early_stop(*args, pos, rng, **kwargs):
            if tuple(pos) == previous and tuple(world.st["pos"]) == lower:
                retreat_ranges.append(rng)
                if rng >= 1:
                    # seg/C-347/seg-003: gateway reports success one cell short.
                    pos = (lower[0], previous[1], lower[2])
            return move(*args, pos=pos, rng=rng, **kwargs)

        with patch.object(world, "move_to", move_with_early_stop):
            with self.assertRaises(EnvBlocked) as blocked:
                drive(SmeltIron()._prospect(ex, state, _OreExclusions(), in_reach_only=False), ex)
        self.assertEqual(blocked.exception.missing_predicate, "exposed_iron")
        self.assertEqual(retreat_ranges, [0.4])
        self.assertEqual(block_cell(state.pos), (0, 41, 0))

    def test_prospect_backtracks_to_thin_snow_at_surface_threshold(self):
        y = SURFACE_RETRY_Y
        start, lower = (0, y, 0), (0, y - 1, 1)
        world = IronWorld(blocks={
            start: "snow", (0, y - 1, 0): "stone", (0, y - 2, 1): "stone", lower: "stone",
        })
        world.st["pos"] = [0.5, float(y), 0.5]
        ex, state = world.session()
        get_block = world.get_block

        def get_snow_layers(pos):
            block = get_block(pos)
            if block["name"] == "snow":
                block["properties"] = {"layers": "1"}
            return block

        with patch.object(world, "get_block", get_snow_layers):
            with self.assertRaises(EnvBlocked) as blocked:
                drive(SmeltIron()._prospect(ex, state, _OreExclusions(), in_reach_only=False), ex)

        self.assertEqual(blocked.exception.missing_predicate, "exposed_iron")
        moves = [block_cell(args["pos"]) for op, args in world.calls if op == "move_to"]
        self.assertEqual(moves, [lower, start])
        self.assertEqual(block_cell(state.pos), start)
        self.assertEqual(world.blocks[start], "snow")

    def test_long_prospect_rejoins_stair_after_restock_before_mining(self):
        previous, origin, next_step = (0, 42, 0), (1, 41, 0), (2, 40, 0)
        for hazard in (None, "missing_support", "wet_cut"):
            with self.subTest(hazard=hazard):
                world = LandingSweepWorld(
                    {}, y=previous[1], blocks={(2, 39, 0): "stone", next_step: "iron_ore"},
                    picks={"stone_pickaxe": (MIN_EXIT_USES + 2,), "iron_pickaxe": (200,)},
                )
                world.exposed_after[next_step] = next_step  # Hidden until the next stair is cut.
                ex, state = world.session()
                skill = SmeltIron(count=12)
                skill._begin_trip(ex, state, state.st, target=1)

                def restock(_ex, _state, *, reserved_columns):
                    yield from ()
                    if block_cell(world.st["pos"]) != origin:
                        return False
                    world.st["pos"] = [0.5, float(previous[1]), 0.5]
                    world.pick_uses["stone_pickaxe"] = (120,)
                    if hazard == "missing_support":
                        del world.blocks[(1, 40, 0)]
                    elif hazard == "wet_cut":
                        world.blocks[(2, 40, 1)] = "water"
                    return True

                with patch("mcagent.skills.iron.restock_conservation_pick", new=restock):
                    flow = skill._prospect(ex, state, _OreExclusions(), in_reach_only=True)
                    if hazard is None:
                        drive(flow, ex)
                    else:
                        with self.assertRaisesRegex(Replan, "探铁补镐后不能从原阶续挖"):
                            drive(flow, ex)

                actions = [(op, block_cell(args["pos"])) for op, args in world.calls
                           if op in ("move_to", "dig")]
                moves = [cell for op, cell in actions if op == "move_to"]
                expected_moves = [origin] if hazard == "missing_support" else [origin, origin]
                self.assertEqual(moves, expected_moves)
                cuts = [args for op, args in world.calls if op == "dig" and tuple(args["pos"]) == next_step]
                if hazard is None:
                    self.assertEqual([block_cell(args["stance"]) for args in cuts], [origin])
                    self.assertEqual(actions[-2:], [("move_to", origin), ("dig", next_step)])
                    self.assertEqual(state.count("raw_iron"), 1)
                else:
                    self.assertFalse(cuts)

    def test_prospect_backs_past_sealed_cave_and_branches_at_y16(self):
        side = [(7, 22 - z, z) for z in range(1, 7)]
        blocked_cut, plug = (11, 18, 0), (11, 20, 0)
        ore = (8, 16, 6)
        for sealed, bypass, retreat_count in ((True, True, 3), (True, False, 4), (False, False, 2)):
            with self.subTest(sealed=sealed, bypass=bypass):
                # A dry dead end at Y=19 now branches in place instead of retreating.
                start_y = 29 if sealed else 30
                east = [(x, start_y - x, 0) for x in range(1, 11)]
                blocks = {(x, y + dy, z): "stone"
                          for x, y, z in east + (side if bypass else []) for dy in (-1, 0, 1, 2)}
                blocks[(0, start_y - 1, 0)] = "stone"
                if sealed:
                    blocks.update({plug: "cobblestone", (12, 20, 0): "cave_air"})
                if bypass:
                    blocks.update({(8, 15, 6): "stone", ore: "iron_ore", (8, 17, 6): "stone"})
                world = ProspectingWorld(blocks=blocks, exposed_after={ore: (8, 17, 6)})
                world.st["pos"][1] = float(start_y)
                ex, state = world.session()
                # The next two retreat stances have no supported side route, even without a plug of their own.
                if sealed:
                    _cave_edges_for(state, state.world_scope())[(east[-1], blocked_cut)] = (plug, math.inf)

                flow = SmeltIron()._prospect(ex, state, _OreExclusions(), in_reach_only=False)
                if bypass:
                    drive(flow, ex)
                    self.assertEqual(memo_for(state).get_mine_shaft()["branch_index"], {"16": 1})
                else:
                    reason = "遇到已封自然洞口" if sealed else "安全阶梯探矿仍未发现"
                    with self.assertRaisesRegex(EnvBlocked, reason):
                        drive(flow, ex)
                moves = [block_cell(args["pos"]) for op, args in world.calls if op == "move_to"]
                self.assertEqual(moves, east + east[-2::-1][:retreat_count] + (side if bypass else []))
                if sealed:
                    self.assertEqual(world.blocks[plug], "cobblestone")

    def test_prospect_retires_wet_detour_after_sealed_cave(self):
        start = (0, 42, 0)
        stairs = [(1, 41, 0), (2, 40, 0), (3, 39, 0)]
        detour = (3, 39, 1)
        blocked_cut, plug = (4, 38, 1), (4, 40, 1)
        fork, fork_head = (1, 40, 1), (1, 42, 1)
        water = (3, 37, -1)
        for bypass in (True, False):
            with self.subTest(bypass=bypass):
                blocks = {(x, y + dy, z): "stone" for x, y, z in stairs for dy in (-1, 0, 1, 2)}
                blocks.update({
                    (0, 41, 0): "stone", (3, 38, 1): "stone", (3, 40, 1): "stone",
                    (4, 37, 1): "stone", plug: "cobblestone", water: "water",
                })
                if bypass:
                    blocks.update({(1, 39, 1): "stone", fork: "iron_ore", fork_head: "stone"})
                else:
                    blocks[(0, 44, 1)] = "water"  # Wet alternative at the final retreat stance.
                world = ProspectingWorld(blocks=blocks, exposed_after={fork: fork_head})
                world.st["pos"] = [0.5, 42.0, 0.5]
                ex, state = world.session()
                _cave_edges_for(state, state.world_scope())[(detour, blocked_cut)] = (plug, math.inf)
                flow = SmeltIron()._prospect(ex, state, _OreExclusions(), in_reach_only=False)

                if bypass:
                    drive(flow, ex)
                    self.assertEqual(state.count("raw_iron"), 1)
                    self.assertFalse(_flooded_chunks_for(world, "overworld"))
                else:
                    with self.assertRaises(EnvBlocked) as blocked:
                        drive(flow, ex)
                    self.assertEqual(blocked.exception.missing_predicate, "dry_iron_shaft")
                    self.assertEqual(_flooded_chunks_for(world, "overworld"), {(0, 0)})

                moves = [block_cell(args["pos"]) for op, args in world.calls if op == "move_to"]
                self.assertEqual(moves, stairs + [detour] + stairs[::-1] + [fork if bypass else start])
                self.assertEqual(world.blocks[plug], "cobblestone")
                self.assertEqual(world.blocks[water], "water")

    def test_water_detour_skips_visited_and_sealed_columns(self):
        for excluded in ("visited", "excluded_cols"):
            with self.subTest(excluded=excluded):
                blocks = {(x, y, z): "stone" for x in range(-1, 3) for y in range(27, 34)
                          for z in range(-2, 3)}
                blocks.update({(0, 30, 0): "air", (0, 31, 0): "air", (1, 30, 0): "water"})
                world = GridWorld(blocks=blocks, pos=[0.5, 30.0, 0.5], items={"stone_pickaxe": 1})
                ex, state = world.session()

                def flow():
                    recovered, _ = yield from plug_or_detour_water(
                        ex, state, (0, 30, 0), (1, 0), **{excluded: {(0, 1)}},
                    )
                    self.assertTrue(recovered)

                drive(flow(), ex)
                moves = [block_cell(args["pos"]) for op, args in world.calls if op == "move_to"]
                self.assertEqual(moves, [(0, 30, -1)])
                self.assertEqual(world.blocks[(0, 30, 1)], "stone")

    def test_prospect_prefers_side_cut_over_viable_collinear_cut_after_cave_retreat(self):
        approach, fork, tip = (1, 25, -1), (1, 24, 0), (2, 23, 0)
        reverse, side = (0, 23, 0), (1, 23, 1)
        blocked_cut, plug = (3, 22, 0), (3, 24, 0)
        blocks = {(x, y + dy, z): "stone"
                  for x, y, z in (approach, fork, tip, reverse) for dy in (-1, 0, 1, 2)}
        blocks.update({(0, 25, -1): "stone", plug: "cobblestone", (4, 24, 0): "cave_air"})
        world = ProspectingWorld(blocks=blocks, exposed_after={side: (1, 24, 1)})
        world.st["pos"] = [0.5, 26.0, -0.5]
        ex, state = world.session()
        _cave_edges_for(state, state.world_scope())[(tip, blocked_cut)] = (plug, math.inf)
        move = world.move_to

        def move_and_open_new_cut(*args, pos, **kwargs):
            if block_cell(pos) == fork and block_cell(world.st["pos"]) == approach:
                self.assertTrue(any(tuple(map(block_cell, trail)) == ((0, 26, -1), approach)
                                    for trail in recorded_mine_waypoints(state)))
            receipt = move(*args, pos=pos, **kwargs)
            if block_cell(pos) == tip:
                # Script a side column becoming available after the first pass through the fork.
                world.blocks.update({(1, y, 1): "stone" for y in range(22, 26)})
                world.blocks[side] = "iron_ore"
            return receipt

        world.move_to = move_and_open_new_cut
        drive(SmeltIron()._prospect(ex, state, _OreExclusions(), in_reach_only=False), ex)
        moves = [block_cell(args["pos"]) for op, args in world.calls if op == "move_to"]
        self.assertEqual(moves, [approach, fork, tip, fork, side])
        self.assertEqual(state.count("raw_iron"), 1)


class MineObservationTests(unittest.TestCase):
    class CountingWorld(IronWorld):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.reads = []

        def get_block(self, pos):
            self.reads.append(tuple(pos))
            return super().get_block(pos)

        def get_blocks_batch(self, positions, **kwargs):
            return {tuple(pos): self.get_block(pos) for pos in positions}

    def test_stair_and_water_probes_share_observations_only_within_one_dimension(self):
        column = (1, 63, 0)
        world = self.CountingWorld(blocks={column: "air", (1, 62, 0): "stone"})
        ex, state = world.session()
        self.assertTrue(safe_mine_column(ex, column))
        world.reads.clear()
        self.assertFalse(column_has_water(ex, column))
        self.assertEqual(world.reads, [])

        world.st["dimension"] = "the_nether"
        world.blocks[column] = "water"
        state.refresh_status(ex.client, max_age_s=0)
        self.assertTrue(column_has_water(ex, column))
        self.assertIn(column, world.reads)
        self.assertFalse(safe_mine_column(ex, column))

    def test_adjacent_shaft_steps_reuse_unchanged_cells_after_local_dig(self):
        world = self.CountingWorld(blocks={(1, 64, 0): "stone"})
        ex, state = world.session()
        self.assertTrue(safe_horizontal_cell(ex, (1, 64, 0)))
        self.assertIn((2, 65, 0), world.reads)
        steps = drive(horizontal_step(ex, state, (1, 64, 0), avoid_caves=False, plug_caves=False), ex)
        self.assertEqual([s["op"] for s in steps if s["op"] != "equip"], ["dig", "move_to"])
        world.reads.clear()
        self.assertTrue(safe_horizontal_cell(ex, (2, 64, 0)))
        self.assertNotIn((2, 65, 0), world.reads)
        self.assertIn((3, 65, 0), world.reads)

    def test_batched_stair_rechecks_support_after_a_cut(self):
        world = self.CountingWorld(blocks={(1, y, 0): "stone" for y in range(62, 66)})
        ex, state = world.session()

        def flow():
            for step in mine_step(ex, state, (1, 63, 0), plug_caves=False):
                if step["op"] == "dig":
                    world.blocks.pop((1, 62, 0), None)
                yield step

        with self.assertRaisesRegex(MineStepUnsafe, "保留支撑"):
            drive(flow(), ex)
        self.assertEqual(ex.acts.count("dig"), 1)
        self.assertNotIn("move_to", ex.acts)

    def test_horizontal_step_rechecks_support_after_a_cut(self):
        world = self.CountingWorld(blocks={(1, 64, 0): "stone", (1, 65, 0): "stone"})
        ex, state = world.session()

        def flow():
            for step in horizontal_step(ex, state, (1, 64, 0), avoid_caves=False, plug_caves=False):
                if step["op"] == "dig":
                    world.blocks.pop((1, 63, 0), None)
                yield step

        with self.assertRaisesRegex(MineStepUnsafe, "承重"):
            drive(flow(), ex)
        self.assertEqual(ex.acts.count("dig"), 1)
        self.assertNotIn("move_to", ex.acts)

    def test_temporary_furnace_rechecks_changed_shaft_observation_and_reclaims(self):
        world = self.CountingWorld(views=[view()])
        ex, state = world.session()
        previously_open = (1, 64, 0)
        self.assertTrue(safe_horizontal_cell(ex, previously_open))
        world.blocks[previously_open] = "bedrock"
        world.invalidate_block_cache()

        def witness(pos, kind, *, temporary, worksite_check):
            yield from ()
            worksite_check()
            self.assertTrue(temporary)
            self.assertEqual(world.blocks[tuple(pos)], kind)

        steps = drive(SmeltIron()._furnace(ex, state, work=witness), ex)
        placed = next(tuple(s["pos"]) for s in steps if s["op"] == "place")
        self.assertNotEqual(placed, previously_open)
        self.assertEqual(world.blocks[previously_open], "bedrock")
        self.assertEqual(world.get_block(placed)["name"], "air")
        self.assertEqual(state.count("furnace"), 1)

    def test_temporary_furnace_works_through_cover_at_extended_reach(self):
        cell = (4, 65, 0)
        world = IronWorld(blocks={(4, 64, 0): "stone", (2, 65, 0): "grass"}, views=[view()])
        world.st["pos"] = [0.8, 64.0, 0.5]
        ex, state = world.session()
        excluded = set(product(range(-4, 6), range(61, 71), range(-4, 6))) - {cell}

        def witness(pos, kind, *, temporary, worksite_check):
            yield from ()
            self.assertEqual((tuple(pos), kind, temporary), (cell, "furnace", True))
            worksite_check()

        steps = drive(SmeltIron()._furnace(ex, state, work=witness, excluded=excluded), ex)
        self.assertEqual([s["pos"] for s in steps if s["op"] == "place"], [list(cell)])
        self.assertEqual(state.count("furnace"), 1)
        self.assertNotIn("move_to", ex.acts)


class SmeltIronTests(unittest.TestCase):
    def setUp(self):
        patcher = patch("mcagent.skills.iron.time.sleep")
        self.sleep = patcher.start()
        self.addCleanup(patcher.stop)

    def run_skill(self, world, count=3, *, camp_furnace=None):
        ex, state = world.session()
        if camp_furnace is not None:
            memo_for(state).record_station("furnace", camp_furnace, scope="camp")
        return drive(SmeltIron(count=count, async_lease=False), ex, state), ex, state

    def test_registered_and_normal_mine_place_smelt_take(self):
        self.assertIs(REGISTRY["smelt_iron"], SmeltIron)
        world = IronWorld(blocks={(2, 64, z): "iron_ore" for z in (-1, 0, 1)})
        steps, ex, state = self.run_skill(world)
        self.assertEqual(
            [s["collect"] for s in steps if s["op"] == "dig" and s["result"]["dug"] == "iron_ore"],
            [False, False, True],
        )
        self.assertEqual(steps[-1].get("reason"), "temp_station_reclaim")
        ops = [c[1]["ops"][0] for c in world.calls if c[0] == "window_act"]
        self.assertEqual(ops, [
            {"op": "put", "item": "raw_iron", "count": 3, "to": "input"},
            {"op": "put", "item": "coal", "count": 1, "to": "fuel"},
            {"op": "take", "from": "output", "item": "iron_ingot", "count": 3}])
        self.assertEqual(state.count("iron_ingot"), 3)
        self.assertEqual(SmeltIron().verify_done(state, {}), "")
        self.assertIn("未增加", SmeltIron().verify_done(state, {"iron_ingot": 3}))
        self.assertEqual(self.sleep.call_count, 1)

    def test_full_bag_at_start_drops_bulk_stone_and_continues_to_smelt(self):
        world = _StackedIronWorld(
            items={"stone_pickaxe": 1, "furnace": 1, "coal": 1,
                   "cobblestone": 766, "dirt": 178, "copper_ingot": 18 * 64},
            blocks={(2, 64, z): "iron_ore" for z in (-1, 0, 1)},
        )
        ex, state = world.session()
        self.assertEqual(state.inventory["empty_slots"], 0)
        self.assertEqual(state.count("raw_iron"), 0)
        book = ReservationBook()
        self.assertTrue(book.reserve(state, "build", "dirt", 178))
        bind_reservation_book(state, book)

        steps = drive(SmeltIron(count=3, async_lease=False), ex, state)

        first_work = next(s for s in steps if s["op"] in ("drop", "dig"))
        self.assertEqual((first_work["op"], first_work["item"], first_work["count"]),
                         ("drop", "cobblestone", 702))
        self.assertTrue(any(s["op"] == "dig" and s["result"]["dug"] == "iron_ore" for s in steps))
        self.assertEqual(state.count("cobblestone"), 64)
        self.assertEqual(state.count("dirt"), 178)
        self.assertEqual(state.count("iron_ingot"), 3)

    def test_full_bag_pickup_backoff_stays_blocked_after_copper_inventory_changes(self):
        world = _StackedIronWorld(items={"stone_pickaxe": 1, "furnace": 1, "coal": 1,
                                        "cobblestone": 766, "copper_ingot": 21 * 64})
        ex, state = world.session()
        self.enterContext(patch.dict(skill_base._COOLDOWN, clear=True))
        now = 100.0
        self.enterContext(patch("mcagent.skills.declutter.monotonic", side_effect=lambda: now))
        planner = RulePlanner(registry={SmeltIron.name: SmeltIron}, ledger=(), clock=lambda: now)
        # Seed a real same-site pickup lock with no other discardable item.
        drive(drop_junk_in_place(ex, state, target_slots=2), ex)
        now += 2.0
        world.items["cobblestone"] = 766
        skill = SmeltIron()
        with self.assertRaises(EnvBlocked) as caught:
            drive(skill, ex, state)
        self.assertEqual(caught.exception.missing_predicate, "iron_pickup_space")
        self.assertEqual(caught.exception.wake_on, "cooldown")
        self.assertEqual(caught.exception.retry_after_s, 30.0)
        self.assertEqual(state.inventory["empty_slots"], 0)
        self.assertEqual(ex.acts, ["drop"])
        planner.record_environment_block(skill, caught.exception, state)
        retry_at = now + caught.exception.retry_after_s

        for delta in (1, -1):
            world.items["copper_ingot"] -= delta
            state.set_inventory(world.inventory())
            self.assertEqual(state.inventory["empty_slots"], 0)
            now += 1.0
            planner.refresh_environment_blocks(state)
            self.assertIsNone(planner._try_make(SmeltIron.name, {}, state))

        now = retry_at
        planner.refresh_environment_blocks(state)
        self.assertIsInstance(planner._try_make(SmeltIron.name, {}, state), SmeltIron)

    def test_full_bag_does_not_drop_from_stationary_mode_or_without_support(self):
        for stationary in (True, False):
            with self.subTest(stationary=stationary):
                world = _StackedIronWorld(
                    items={"stone_pickaxe": 1, "furnace": 1, "coal": 1, "cobblestone": 33 * 64},
                    blocks=None if stationary else {(0, 63, 0): "water"},
                )
                ex, state = world.session()
                skill = SmeltIron()
                skill.covered_mining = stationary
                with self.assertRaises(EnvBlocked) as caught:
                    drive(skill, ex, state)
                self.assertEqual(caught.exception.missing_predicate, "iron_pickup_space")
                self.assertFalse(ex.acts)

    def test_tactical_menu_only_exposes_public_iron_args(self):
        _, state = IronWorld().session()
        registry = {SmeltIron.name: SmeltIron}
        self.enterContext(patch.dict(skill_base._COOLDOWN, clear=True))

        menu = skill_choice.menu(state, registry)
        self.assertIn("- smelt_iron(count:", menu)
        self.assertIn("async_lease:", menu)
        self.assertNotIn("collect_only", menu)

        public_choice = {"skill": "smelt_iron", "args": {}}
        self.assertEqual(skill_choice.validate_choice(public_choice, state, registry), (True, []))
        skill = skill_choice.from_choice(public_choice, state, registry)
        self.assertFalse(skill.args["collect_only"])
        bad_choice = {**public_choice, "args": {"count": 3, "async_lease": True, "collect_only": True}}
        ok, errors = skill_choice.validate_choice(bad_choice, state, registry)
        self.assertFalse(ok)
        self.assertIn("不认识这些参数: ['collect_only']", errors[0])

    def test_rules_can_dispatch_collect_only_once_iron_lease_is_ready(self):
        furnace = (2, 64, 0)
        world = IronWorld(blocks={furnace: "furnace"}, views=[view(output=2), view()])
        ex, state = world.session()
        registry = {SmeltIron.name: SmeltIron}
        rules = RulePlanner(registry=registry, ledger=())
        self.enterContext(patch.dict(skill_base._COOLDOWN, clear=True))
        args = {"collect_only": True}
        self.assertIsNone(rules._try_make("smelt_iron", args, state))

        lease_book_for(state).register_lease(furnace, input_item="raw_iron", count=2, ready_at=0.0)
        pickup = rules._try_make("smelt_iron", args, state)
        self.assertIsNotNone(pickup)
        drive(pickup, ex, state)
        self.assertEqual(state.count("iron_ingot"), 2)
        self.assertFalse(any(step in ex.acts for step in ("dig", "place", "craft")))

    def test_collect_only_reclaims_settled_empty_furnace_before_replan(self):
        furnace = (2, 64, 0)
        world = IronWorld(items={"stone_pickaxe": 1, "iron_ingot": 3},
                          blocks={furnace: "furnace"}, views=[view()])
        ex, state = world.session()
        memo_for(state).record_station("furnace", furnace, scope="field")
        book = lease_book_for(state)
        book.register_lease(furnace, input_item="raw_iron", count=3, ready_at=0.0)

        with self.assertRaisesRegex(Replan, "熔炉租约输出槽为空，未取到铁锭"):
            drive(SmeltIron(count=3, async_lease=True, collect_only=True), ex, state)

        self.assertIsNone(book.get_lease(furnace))
        self.assertEqual(world.get_block(furnace)["name"], "air")
        self.assertEqual(world.items.get("furnace"), 1)
        self.assertEqual(world.items["iron_ingot"], 3)

    def test_collect_only_replans_without_reclaiming_unfinished_furnace(self):
        furnace = (2, 64, 0)
        world = IronWorld(items={"stone_pickaxe": 1}, blocks={furnace: "furnace"},
                          views=[view(input_count=3)])
        ex, state = world.session()
        memo_for(state).record_station("furnace", furnace, scope="field")
        book = lease_book_for(state)
        lease = book.register_lease(furnace, input_item="raw_iron", count=3, ready_at=0.0)

        with self.assertRaisesRegex(Replan, "熔炉租约输出槽为空，未取到铁锭"):
            drive(SmeltIron(count=3, async_lease=True, collect_only=True), ex, state)

        self.assertIs(book.get_lease(furnace), lease)
        self.assertEqual(world.get_block(furnace)["name"], "furnace")

    def test_empty_collection_blocks_prospecting_without_opening_a_furnace(self):
        world = IronWorld(views=[view()])
        ex, state = world.session()
        skill = SmeltIron(count=1, async_lease=False)
        with patch.object(skill, "_collect", return_value=iter(())):
            with self.assertRaises(EnvBlocked) as caught:
                drive(skill, ex, state)

        self.assertEqual(caught.exception.missing_predicate, "reachable_iron")
        self.assertEqual(caught.exception.wake_on, "chunk_moved")
        self.assertEqual(skill.attempted_scope, skill.goal)
        self.assertFalse(ex.acts)

    def test_collection_limit_cools_and_exhausts_the_walked_shaft_across_surface_relocation(self):
        entry, bottom = (0, 64, 0), (48, 16, 0)
        route = [(x, 64 - x, 0) for x in range(49)]
        blocks = {(x, y - 1, z): "stone" for x, y, z in route}
        blocks.update({(0, 63, z): "stone" for z in range(41)})
        blocks.update({(x, 63, 0): "stone" for x in range(-5, 0)})
        world = IronWorld(blocks=blocks)
        world.st["pos"] = [-4.5, 64.0, 0.5]
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_mine_shaft(entry, lowest_pos=bottom, route=route)

        def branch_with_unreachable_ore(*args, **kwargs):
            yield from ()
            return [[48, 16, 12]]

        with (patch.object(memo, "_clock", return_value=100.0) as clock,
              patch.object(voxel_cache_for(state), "_clock", clock),
              patch("mcagent.skills.iron.branch_mine_level", branch_with_unreachable_ore),
              patch.object(SmeltIron, "_mine", side_effect=NavRouteBlocked("露铁没有可确认的干路"))):
            with self.assertRaisesRegex(EnvBlocked, "采集后当前无待冶炼的粗铁") as blocked:
                drive(SmeltIron(count=1, async_lease=False), ex, state)
            self.assertEqual(blocked.exception.wake_on, "chunk_moved")
            self.assertEqual(block_cell(state.pos), bottom)
            self.assertEqual(state.count("raw_iron"), 0)

            cooling = shaft_entry_cooling(state, entry, dimension="overworld")
            exhausted = _exhausted_shafts_for(world, "overworld").copy()
            world.st["pos"] = [0.5, 64.0, 40.5]  # Surfaced and moved out of the shaft chunks.
            state.refresh_status(world, max_age_s=0)
            world.calls.clear()
            clock.return_value += 1801  # Chunk exhaustion outlives the entry cooldown.
            with self.assertRaises(EnvBlocked):
                drive(SmeltIron(count=1, async_lease=False), ex, state)

        self.assertNotIn(entry, [block_cell(args["pos"]) for op, args in world.calls if op == "move_to"])
        self.assertTrue(cooling)
        self.assertEqual(exhausted, {(0, 0), (3, 0)})

    def test_empty_collection_keeps_partial_iron_recovered_from_old_furnace(self):
        world = IronWorld(items={"stone_pickaxe": 1}, blocks={(2, 64, 0): "furnace"},
                          views=[view(output=1), view()])
        ex, state = world.session()
        skill = SmeltIron(count=3, async_lease=False)
        with patch.object(skill, "_collect", return_value=iter(())):
            drive(skill, ex, state)

        self.assertEqual(state.count("iron_ingot"), 1)
        self.assertEqual(skill.verify_done(state, {"iron_ingot": 0}), "")
        self.assertEqual(state.count("furnace"), 1)
        self.assertEqual(ex.acts, ["window/view", "window/act", "window/view", "dig"])

    def test_obtain_armor_defers_prospecting_at_seven_hp_until_food_is_available(self):
        world = ProspectingWorld(
            items={"stone_pickaxe": 1, "iron_pickaxe": 1, "furnace": 1, "coal": 1},
            blocks={(1, 62, 0): "stone", (2, 63, 0): "iron_ore",
                    (2, 62, 0): "stone", (2, 64, 0): "stone"},
            exposed_after={(2, 63, 0): (1, 63, 0)},
            views=[view(), view(output=1), view()],
        )
        world.st.update(dimension="overworld", is_day=True, health=7.0, food=13, armor_points=0)
        ex, state = world.session()
        self.assertEqual(SmeltIron.blocked(state), "")
        planner = CampaignPlanner(strategy="rule", target_goal="obtain_armor")
        planner.rules.completed_advancements.update({
            "minecraft:story/mine_stone", "minecraft:story/upgrade_tools", "minecraft:story/smelt_iron",
        })
        with patch.dict(skill_base._COOLDOWN, clear=True):
            decision = planner.select(state, [])
            self.assertEqual(decision.skill.name, "gather_food", decision.reason)
            world.items["bread"] = 4
            world.st["food"] = 20
            state.set_inventory(world.inventory())
            state.set_status(world.status())
            decision = planner.select(state, [])
            self.assertIsInstance(decision.skill, SmeltIron, decision.reason)
            steps = drive(decision.skill, ex, state)
        self.assertTrue(any(step["op"] == "move_to" and step["pos"][1] == 63 for step in steps))
        self.assertEqual(state.count("iron_ingot"), 1)

    def test_critical_health_blocks_dark_cave_and_known_mine_but_not_sealed_shelter(self):
        world = IronWorld(items={"stone_pickaxe": 1, "cobblestone": 16, "coal": 1})
        world.st.update(dimension="overworld", health=6.0, pos=[0.5, 40.0, 0.5])
        _, state = world.session()
        self.assertIn("低血量", SmeltIron.blocked(state))

        state.set_sealed_shelter({"pos": state.pos, "dim": "overworld"})
        self.assertEqual(SmeltIron.blocked(state), "")
        state.set_sealed_shelter(None)

        world.st["pos"] = [1.5, 63.0, 0.5]
        state.set_status(world.status())
        self.assertIn("暂缓下矿寻铁", SmeltIron.blocked(state))
        memo_for(state).set_mine_shaft((0, 64, 0), lowest_y=63, lowest_pos=(1, 63, 0))
        self.assertIn("身处地下", SmeltIron.blocked(state))

    def test_iron_mining_blocks_nearby_hostile_or_recent_hurt(self):
        world = IronWorld()
        world.st.update(dimension="overworld", health=7.0,
                        nearest_hostile={"name": "zombie", "dist": 12.0})
        _, state = world.session()
        self.assertIn("敌怪", SmeltIron.blocked(state))
        world.st["nearest_hostile"]["dist"] = 12.1
        state.set_status(world.status())
        self.assertEqual(SmeltIron.blocked(state), "")

        with patch("mcagent.runtime.time.monotonic", return_value=100.0) as clock:
            state.drain(world)
            with patch.object(world, "events", return_value={"events": [
                {"seq": 1, "type": "hurt", "source": "mob_attack", "health": 7.0},
            ], "last_seq": 1}):
                state.drain(world)
            clock.return_value = 104.0
            self.assertIn("受伤", SmeltIron.blocked(state))
            clock.return_value = 104.1
            self.assertEqual(SmeltIron.blocked(state), "")

    def test_iron_mining_rechecks_hostiles_after_dispatch(self):
        world = IronWorld()
        world.st.update(dimension="overworld", health=7.0)
        ex, state = world.session()
        self.assertEqual(SmeltIron.blocked(state), "")
        world.st["nearest_hostile"] = {"name": "zombie", "dist": 11.0}
        with self.assertRaisesRegex(Replan, "敌怪"):
            drive(SmeltIron(), ex, state)
        self.assertFalse(ex.acts)

    def test_one_raw_iron_can_be_smelted_at_critical_health_in_cave(self):
        world = IronWorld(
            items={"raw_iron": 1, "coal": 1},
            blocks={(0, 39, 0): "stone", (1, 40, 0): "furnace"},
            views=[view(), view(output=1), view()],
        )
        world.st.update(dimension="overworld", health=6.0, pos=[0.5, 40.0, 0.5])
        self.assertEqual(SmeltIron.blocked(world.session()[1]), "")
        _, ex, state = self.run_skill(world, count=1)
        self.assertEqual(state.count("iron_ingot"), 1)
        self.assertNotIn("dig", ex.acts)

    def test_ore_approach_rescans_exposed_vein_once_after_landing(self):
        from mcagent.skills import reach

        seed, neighbor = (8, 64, 0), (8, 64, 1)
        mixed, excluded, below, blacklisted = (8, 65, 0), (8, 64, -1), (6, 63, 0), (7, 64, -1)

        class LandingWorld(IronWorld):
            def find_blocks(self, types=None, radius=16, limit=20):
                found = super().find_blocks(types, radius, limit)
                if self.st["pos"][0] < 6 or not self.st["on_ground"]:
                    found["blocks"] = [b for b in found["blocks"] if tuple(b["pos"]) == seed]
                scans.append((radius, limit, self.st["on_ground"]))
                return found

            def move_to(self, *args, **kwargs):
                self.calls.append(("move_to", {}))
                self.st.update(pos=[6.5, 64.5, 0.5], on_ground=False)
                return {"pos": self.st["pos"][:]}

        scans = []
        world = LandingWorld(blocks={**dict.fromkeys((seed, neighbor, excluded, below, blacklisted), "iron_ore"),
                                     mixed: "deepslate_iron_ore"})
        ex, state = world.session()
        skill = SmeltIron()
        excluded_cells = _OreExclusions(points={excluded})
        vc = voxel_cache_for(state)
        vc.mark_unreachable("smelt_iron", blacklisted, dimension="overworld", stance_cell=None)
        candidates = skill._ore_candidates(ex, state, excluded=excluded_cells)
        self.assertEqual(candidates, [list(seed)])

        def land(_):
            world.st.update(pos=[6.5, 64.0, 0.5], on_ground=True)

        settle = reach.settle_dry_landing
        with patch.object(reach, "settle_dry_landing", side_effect=lambda ex, st: settle(ex, st, sleep_fn=land)):
            drive(skill._mine(ex, state, candidates[0], ("iron_ore",), "raw_iron",
                              candidates=candidates, excluded=excluded_cells, max_blocks=5), ex)
        self.assertEqual(scans, [(32, 64, True), (5, 16, True)])
        self.assertEqual([(tuple(a["pos"]), a["collect"]) for op, a in world.calls if op == "dig"],
                         [(seed, False), (neighbor, True)])
        self.assertEqual(state.count("raw_iron"), 2)
        for cell in (seed, neighbor):
            self.assertEqual(vc.get_block(world, cell)["name"], "air")
            self.assertTrue(memo_for(state).is_blocked(cell, category="iron_ore", dimension="overworld"))

    def test_cover_cut_rescans_exposed_neighbor_without_approaching(self):
        cover, seed, neighbor = (1, 65, 0), (2, 65, 0), (2, 65, 1)
        world = ProspectingWorld(blocks={cover: "dirt", seed: "iron_ore", neighbor: "iron_ore"},
                                 exposed_after={neighbor: cover})
        ex, state = world.session()
        drive(SmeltIron(count=2)._mine(ex, state, list(seed), ("iron_ore",), "raw_iron", max_blocks=2), ex)
        self.assertNotIn("move_to", ex.acts)
        self.assertEqual([(tuple(a["pos"]), a["collect"]) for op, a in world.calls if op == "dig"],
                         [(cover, False), (seed, False), (neighbor, True)])
        self.assertEqual(state.count("raw_iron"), 2)
        self.assertEqual(state.count("dirt"), 0)

    def test_first_ore_dig_equips_spare_from_fresh_inventory_after_approach(self):
        class ToolSwapWorld(IronWorld):
            def inventory(self, timeout=10):
                inv = super().inventory(timeout=timeout)
                inv["held"] = self.st["held"]
                for item in inv["items"]:
                    if item["name"] == "iron_pickaxe":
                        item["durability"] = [0 if self.st["pos"][0] >= 6 else 15, 250]
                    elif item["name"] == "stone_pickaxe":
                        item["durability"] = [38, 131]
                return inv

            def move_to(self, *args, **kwargs):
                result = super().move_to(*args, **kwargs)
                self.st["held"] = after_move
                return result

            def equip(self, item, slot="hand", *, stop_on=None):
                super().equip(item, slot, stop_on=stop_on)
                self.st["held"] = {"name": item, "durability": [38, 131]}
                return {"held": self.st["held"]}

        for after_move in (None, {"name": "dirt"}, {"name": "iron_pickaxe", "durability": [0, 250]}):
            with self.subTest(after_move=after_move):
                world = ToolSwapWorld(blocks={(8, 64, 0): "iron_ore"})
                world.items["iron_pickaxe"] = 1
                world.st["held"] = {"name": "iron_pickaxe", "durability": [15, 250]}
                ex, state = world.session()
                drive(SmeltIron(count=1)._collect(ex, state), ex)
                self.assertEqual(ex.acts, ["move_to", "equip", "dig"])
                self.assertEqual([a["item"] for op, a in world.calls if op == "equip"], ["stone_pickaxe"])
                self.assertEqual([a["collect"] for op, a in world.calls if op == "dig"], [True])
                self.assertEqual(state.count("raw_iron"), 1)

    def test_first_ore_dig_stops_if_equipped_pick_is_not_confirmed(self):
        world = IronWorld(blocks={(2, 64, 0): "iron_ore"})
        world.st["held"] = None  # Successful equip receipt, but live hand stays empty.
        ex, state = world.session()
        with self.assertRaises(MiningToolUnavailable):
            drive(SmeltIron(count=1)._collect(ex, state), ex)
        self.assertEqual(ex.acts, ["equip"])

    def test_vein_attempts_only_one_supplemental_pickup(self):
        class PickupWorld(IronWorld):
            def inventory(self, timeout=10):
                self.calls.append(("inventory", {}))
                return super().inventory(timeout=timeout)

            def dig(self, pos, collect=True, *, stop_on=None):
                self.no_drop = not collect
                return super().dig(pos, collect=collect, stop_on=stop_on)

            def get_entities(self, types=None, radius=32):
                self.calls.append(("get_entities", {}))
                return {"entities": [
                    {"id": 4, "type": "item", "item": "raw_ironx1", "pos": [1.5, 64, 0.5]},
                    {"id": 5, "type": "item", "item": "raw_ironx1", "pos": [2.5, 64, 0.5]},
                ]}

            def move_to(self, *args, **kwargs):
                receipt = super().move_to(*args, **kwargs)
                self.items["raw_iron"] += 1
                return receipt

        world = PickupWorld(blocks={(2, 64, z): "iron_ore" for z in (-1, 0, 1)})
        world.st["held"] = {"name": "stone_pickaxe", "durability": [38, 131]}
        ex, state = world.session()
        steps = drive(SmeltIron()._collect(ex, state), ex)
        self.assertEqual([op for op, _ in world.calls if op in ("dig", "get_entities", "move_to")],
                         ["dig", "dig", "dig", "get_entities", "move_to"])
        self.assertEqual([a["collect"] for op, a in world.calls if op == "dig"], [False, False, True])
        dig_indices = [i for i, (op, _) in enumerate(world.calls) if op == "dig"]
        self.assertNotIn("inventory", [op for op, _ in world.calls[dig_indices[0]:dig_indices[-1]]])
        self.assertEqual(state.count("raw_iron"), 2)
        summary = next(s for s in steps if s["op"] == "ore_batch_summary")
        self.assertEqual((summary["vein_size"], summary["pickup_calls"], summary["raw_iron_gained"]), (3, 1, 2))

    def test_mine_finishes_visible_connected_iron_past_demand(self):
        vein = [(2, 65, z) for z in (0, 1, -1, 2)]
        separate, hidden = (-2, 65, 0), (3, 65, 0)
        world = VeinWorld(dict.fromkeys((*vein, separate, hidden), "iron_ore"))
        ex, state = world.session()
        with patch("mcagent.skills.iron.card_hit") as hit:
            steps = drive(SmeltIron(count=2)._mine(
                ex, state, list(vein[0]), ("iron_ore",), "raw_iron",
                candidates=[list(p) for p in (*vein, separate, hidden)], max_blocks=2,
            ), ex)
        cuts = [step for step in steps if step["op"] == "dig"]
        self.assertEqual([tuple(s["pos"]) for s in cuts], vein)
        self.assertEqual([s["collect"] for s in cuts], [False, False, False, True])
        self.assertEqual(ex.acts, ["dig"] * 4)
        self.assertEqual(state.count("raw_iron"), 4)
        self.assertEqual([c.args[0] for c in hit.call_args_list].count("C-509"), 1)

    def test_smelt_iron_keeps_surplus_from_its_first_reachable_batch(self):
        vein = [(2, 65, z) for z in (0, 1, -1, 2)]
        furnace = (0, 64, -2)
        world = VeinWorld(dict.fromkeys(vein, "iron_ore") | {furnace: "furnace"})
        world.views = [view(), view(output=2), view()]
        with patch("mcagent.skills.iron.card_hit") as hit:
            steps, ex, state = self.run_skill(world, count=2)
        self.assertEqual([s["vein_size"] for s in steps if s["op"] == "ore_batch_summary"], [4])
        self.assertNotIn("move_to", ex.acts)
        self.assertEqual((state.count("iron_ingot"), state.count("raw_iron")), (2, 2))
        self.assertEqual([c.args[0] for c in hit.call_args_list].count("C-509"), 1)

    def test_mine_keeps_requested_cuts_when_surplus_is_unsafe(self):
        vein = [(2, 65, z) for z in (0, 1, 2, 3)]
        for fault in ("water", "lava", "durability", "unknown_slots"):
            with self.subTest(fault=fault):
                blocks = dict.fromkeys(vein, "iron_ore")
                if fault in ("water", "lava"):
                    blocks[(3, 65, 2)] = fault  # Unsafe third cut cannot connect the fourth.
                world = VeinWorld(blocks, uses=19 if fault == "durability" else 40,
                                  slots=None if fault == "unknown_slots" else 2)
                ex, state = world.session()
                with patch("mcagent.skills.iron.card_hit") as hit:
                    steps = drive(SmeltIron(count=2)._mine(
                        ex, state, list(vein[0]), ("iron_ore",), "raw_iron",
                        candidates=list(map(list, vein)), max_blocks=2,
                    ), ex)
                cuts = [s for s in steps if s["op"] == "dig"]
                self.assertEqual([tuple(s["pos"]) for s in cuts], vein[:2])
                self.assertEqual([s["collect"] for s in cuts], [False, True])
                self.assertEqual(ex.acts, ["dig", "dig"])
                self.assertEqual(state.count("raw_iron"), 2)
                self.assertNotIn("C-509", [c.args[0] for c in hit.call_args_list])

    def test_mine_caps_one_connected_batch_at_twelve(self):
        wall = [(2, y, z) for y in (65, 64, 66) for z in (0, 1, -1, 2, -2)]
        world = VeinWorld(dict.fromkeys(wall, "deepslate_iron_ore"))
        ex, state = world.session()
        steps = drive(SmeltIron(count=2)._mine(
            ex, state, list(wall[0]), ("deepslate_iron_ore",), "raw_iron",
            candidates=list(map(list, wall)), max_blocks=2,
        ), ex)
        self.assertEqual([s["collect"] for s in steps if s["op"] == "dig"], [False] * 11 + [True])
        self.assertEqual(ex.acts, ["dig"] * 12)
        self.assertEqual(state.count("raw_iron"), 12)
        self.assertEqual(sum(cell in world.blocks for cell in wall), 3)

    def test_mine_rechecks_new_fluid_before_first_surplus_cut(self):
        vein = [(2, 65, z) for z in (0, 1, 2)]
        world = VeinWorld(dict.fromkeys(vein, "iron_ore"))
        ex, state = world.session()

        def flow():
            for step in SmeltIron(count=2)._mine(
                ex, state, list(vein[0]), ("iron_ore",), "raw_iron",
                candidates=list(map(list, vein)), max_blocks=2,
            ):
                yield step
                if step["op"] == "dig" and tuple(step["pos"]) == vein[1]:
                    world.blocks[(3, 65, 2)] = "lava"
                    world.invalidate_block_cache()

        with patch("mcagent.skills.iron.card_hit") as hit:
            drive(flow(), ex)
        self.assertEqual(ex.acts, ["dig", "dig"])
        self.assertEqual(world.blocks[vein[-1]], "iron_ore")
        self.assertEqual(state.count("raw_iron"), 2)
        self.assertNotIn("C-509", [c.args[0] for c in hit.call_args_list])

    def test_local_fuel_takes_surplus_only_from_reachable_coal_cluster(self):
        for ore in ("coal_ore", "deepslate_coal_ore"):
            with self.subTest(ore=ore):
                vein = [(2, 65, z) for z in (0, 1, -1)]
                separate = (-3, 65, 0)
                world = VeinWorld(dict.fromkeys((*vein, separate), ore), items={"stone_pickaxe": 1})
                ex, state = world.session()
                with patch("mcagent.skills.iron.card_hit") as hit:
                    drive(SmeltIron(count=9)._mine_local_fuel_coal(ex, state, 9), ex)
                self.assertEqual({tuple(a["pos"]) for op, a in world.calls if op == "dig"}, set(vein))
                self.assertEqual(ex.acts, ["dig"] * 3)
                self.assertEqual(state.count("coal"), 3)
                self.assertEqual([c.args[0] for c in hit.call_args_list].count("C-509"), 1)

    def test_vein_stops_after_first_dig_on_unsafe_change(self):
        for change in ("stance", "preemption", "dimension", "death", "broken_pick", "warning", "blocked_los"):
            with self.subTest(change=change):
                world = IronWorld(blocks={(2, 65, z): "iron_ore" for z in (0, 1, -1)})
                world.st["held"] = {"name": "stone_pickaxe", "durability": [10, 131]}
                ex, state = world.session()

                def flow():
                    for step in SmeltIron()._collect(ex, state):
                        yield step
                        if step["op"] != "dig":
                            continue
                        if change == "stance":
                            world.st["pos"][0] += 0.6
                        elif change == "preemption":
                            ex.emergency("offline safety interruption")
                        elif change == "dimension":
                            world.st["dimension"] = "the_nether"
                        elif change == "death":
                            world.st["alive"] = False
                        elif change == "broken_pick":
                            world.st["held"] = {"name": "stone_pickaxe", "durability": [0, 131]}
                        elif change == "warning":
                            step["result"]["warning"] = "unsuitable tool"
                        else:
                            for z in (-1, 0, 1):
                                world.blocks[(1, 65, z)] = "stone"
                            world.invalidate_block_cache()

                error = MiningToolUnavailable if change in ("broken_pick", "warning") else _UnsafeOreBatch
                with self.assertRaises(error):
                    drive(flow(), ex)
                self.assertEqual(ex.acts, ["dig"])
                self.assertEqual([a["collect"] for op, a in world.calls if op == "dig"], [False])

    def test_no_exposed_ore_suspends_until_new_chunk(self):
        world = IronWorld()
        with self.assertRaisesRegex(EnvBlocked, "半径 32/64.*需换区域探索") as caught:
            self.run_skill(world)
        self.assertEqual(caught.exception.missing_predicate, "exposed_iron")
        self.assertEqual(caught.exception.wake_on, "chunk_moved")
        self.assertNotIn("环境缺铁矿", str(caught.exception))
        self.assertEqual([args["radius"] for op, args in world.calls if op == "find_blocks"],
                         [32, 64])
        self.assertFalse(any(op in ("dig", "move_to", "place") for op, _ in world.calls))

    def test_replacement_pick_restarts_prospecting_without_waiting_for_timeout(self):
        goal = replace(GOAL_MAP["smelt_iron"], prereq_goals=(), skill_args=(("count", 1),))
        registry = {name: REGISTRY[name] for name in ("smelt_iron", "scout_island", "survey_island")}
        for broken, replacement in ((True, "stone_pickaxe"), (False, "iron_pickaxe")):
            with (
                self.subTest(broken=broken),
                patch.dict(skill_base._COOLDOWN, clear=True),
                patch("mcagent.skills.base.time.time", return_value=1000.0),
            ):
                world = ProspectingWorld(
                    blocks={(1, 62, 0): "stone", (1, 64, 0): "dirt", (2, 64, 0): "iron_ore"},
                    exposed_after={(2, 64, 0): (1, 64, 0)},
                    views=[view(), view(output=1), view()],
                )
                world.st["is_day"] = True
                dig = world.dig

                def fail_first_cut(*args, **kwargs):
                    world.dig = dig
                    result = dig(*args, **kwargs)
                    if broken:
                        del world.items["stone_pickaxe"]
                    else:
                        result["warning"] = "unsuitable tool"
                    return result

                world.dig = fail_first_cut
                ex, state = world.session()
                planner = CampaignPlanner(registry=registry, ledger=(goal,), target_goal=goal.id)
                skill = planner.select(state, []).skill
                self.assertIsInstance(skill, SmeltIron)
                with self.assertRaisesRegex(Replan, "探矿工具告警或已无所需镐"):
                    drive(skill, ex, state)
                skill.mark_failed()
                planner.record_skill_outcome(skill.name, ok=False)

                world.items.update(wooden_pickaxe=1, golden_pickaxe=1)
                state.invalidate_inventory()
                state.refresh_inventory(world)
                for _ in range(3):
                    self.assertIsNone(planner.select(state, []).skill)
                    self.assertTrue(skill.is_cooling())

                world.items[replacement] = 1
                state.invalidate_inventory()
                state.refresh_inventory(world)
                resumed = planner.select(state, []).skill
                self.assertIsInstance(resumed, SmeltIron)
                drive(resumed, ex, state)
                self.assertEqual(state.count("iron_ingot"), 1)

    def test_plain_cooldown_tries_other_goals_but_does_not_dispatch_exploration(self):
        iron = replace(GOAL_MAP["smelt_iron"], prereq_goals=())
        stone = replace(GOAL_MAP["mine_stone"], prereq_goals=())
        registry = {name: REGISTRY[name] for name in ("smelt_iron", "mine_stone", "scout_island", "survey_island")}
        for strategy in ("legacy", "rule"):
            with self.subTest(strategy=strategy), patch.dict(skill_base._COOLDOWN, clear=True):
                world = IronWorld()
                world.st["is_day"] = True
                _, state = world.session()
                planner = CampaignPlanner(strategy=strategy, registry=registry, ledger=(iron, stone))
                SmeltIron().mark_failed(cooldown_s=120)
                world.items["iron_pickaxe"] = 1
                state.invalidate_inventory()
                state.refresh_inventory(world)
                alternative = planner.select(state, []).skill
                self.assertEqual(alternative.name, "mine_stone")
                alternative.mark_failed(cooldown_s=120)
                for _ in range(3):
                    decision = planner.select(state, [])
                    self.assertIsNone(decision.skill)
                    self.assertTrue(decision.cooldown_blocked)
                self.assertTrue(SmeltIron().is_cooling())

    def test_spatial_iron_block_still_allows_exploration_when_other_goal_is_cooling(self):
        iron = replace(GOAL_MAP["smelt_iron"], prereq_goals=())
        stone = replace(GOAL_MAP["mine_stone"], prereq_goals=())
        registry = {name: REGISTRY[name] for name in ("smelt_iron", "mine_stone", "scout_island", "survey_island")}
        world = IronWorld()
        world.st["is_day"] = True
        _, state = world.session()
        planner = RulePlanner(registry=registry, ledger=(iron, stone))
        planner.record_environment_block(
            SmeltIron(),
            EnvBlocked("附近没有可达铁矿", missing_predicate="exposed_iron", searched_volume="附近", wake_on="chunk_moved"),
            state,
        )
        with patch.dict(skill_base._COOLDOWN, clear=True):
            REGISTRY["mine_stone"]().mark_failed()
            recovery = planner.choose(state)
            self.assertEqual(recovery.skill.name, "survey_island")
            self.assertTrue(recovery.environment_recovery)

    def test_unreachable_deep_ore_does_not_preempt_bounded_prospecting(self):
        deep_ore = [2, 35, 1]
        world = ProspectingWorld(
            blocks={tuple(deep_ore): "iron_ore", (1, 62, 0): "stone",
                    (1, 64, 0): "dirt", (2, 64, 0): "iron_ore"},
            exposed_after={(2, 64, 0): (1, 64, 0)},
            views=[view(), view(output=1), view()],
        )
        move = world.move_to

        def reject_direct_deep_goal(*args, pos, **kwargs):
            if list(map(math.floor, pos)) == deep_ore:
                self.fail("must not send a direct move to a deep ore")
            return move(*args, pos=pos, **kwargs)

        world.move_to = reject_direct_deep_goal
        steps, _, state = self.run_skill(world, count=1)
        self.assertNotIn("ore_route_skip", [step["op"] for step in steps])
        self.assertEqual(next(step["pos"] for step in steps if step["op"] == "dig"), [1, 64, 0])
        self.assertEqual(world.blocks[tuple(deep_ore)], "iron_ore")
        self.assertEqual(state.count("iron_ingot"), 1)

    def test_far_cave_ore_on_wide_scan_yields_to_local_prospecting(self):
        cave, cut, local = (35, 55, 0), (1, 65, 0), (2, 65, 0)
        world = ProspectingWorld(
            blocks={cave: "iron_ore", cut: "stone", local: "iron_ore", (0, 65, 0): "stone",
                    (1, 64, 0): "stone", (2, 64, 0): "stone", (2, 66, 0): "stone"},
            exposed_after={local: cut},
        )
        world.st["pos"][1] = 66.0
        ex, state = world.session()
        skill = SmeltIron(count=1)
        self.assertEqual(skill._ore_candidates(ex, state, radius=64), [])

        steps = drive(skill._collect(ex, state), ex)
        self.assertEqual([s["route_target"] for s in steps if s["op"] == "move_to"], [[1.5, 65.0, 0.5]])
        self.assertEqual([tuple(s["pos"]) for s in steps if s["op"] == "dig"], [cut, local])
        self.assertEqual(state.count("raw_iron"), 1)

    def test_surface_scan_keeps_shallow_outcrops_and_near_lower_ore(self):
        shallow, near, far = (45, 62, 0), (12, 55, 0), (16, 55, 0)
        world = IronWorld(blocks=dict.fromkeys((shallow, near, far), "iron_ore"))
        world.st["pos"][1] = 66.0
        ex, state = world.session()

        candidates = SmeltIron()._ore_candidates(ex, state, radius=64)
        self.assertCountEqual(candidates, [list(shallow), list(near)])

    def test_far_cave_ore_requires_connected_shaft_and_both_entry_cooldowns_clear(self):
        cave, off_route = (35, 55, 0), (35, 55, 16)
        world = IronWorld(blocks=dict.fromkeys((cave, off_route), "iron_ore"))
        world.st["pos"][1] = 66.0
        ex, state = world.session()
        skill = SmeltIron()
        trail = [(x, 66 - (x + 1) // 2, 0) for x in range(23)]
        entry = trail[0]
        shaft_floor = (0, 65, 0)
        memo_for(state).set_mine_shaft(shaft_floor, lowest_pos=trail[-1])
        self.assertEqual(skill._ore_candidates(ex, state, radius=64), [])

        record_mine_trail(state, trail, scope=state.world_scope(), dry_descent=True, surface_entry=True)
        self.assertEqual(skill._ore_candidates(ex, state, radius=64), [list(cave)])
        with patch("mcagent.skills.mine_return.monotonic", return_value=100.0):
            MINE_TRAILS[state].cooldowns[entry] = 101.0
            self.assertEqual(skill._ore_candidates(ex, state, radius=64), [])
            del MINE_TRAILS[state].cooldowns[entry]
        _cool_iron_route(state, shaft_floor, "overworld")
        self.assertEqual(skill._ore_candidates(ex, state, radius=64), [])

    def test_exhausted_direct_routes_switch_to_local_stair_scan(self):
        # Distinct cave bands within the surface cap can still exhaust the direct route budget.
        deep_ores = [(2, 51, 1), (2, 51, -3), (-4, 51, 2), (-5, 51, -3)]
        world = ProspectingWorld(
            blocks={**dict.fromkeys(deep_ores, "iron_ore"), (1, 62, 0): "stone",
                    (1, 64, 0): "dirt", (2, 64, 0): "iron_ore"},
            exposed_after={(2, 64, 0): (1, 64, 0)},
            views=[view(), view(output=1), view()],
        )
        move = world.move_to

        def reject_approach_before_cut(*args, **kwargs):
            if (1, 64, 0) in world.blocks:
                raise ApiError("path_not_found", "No path to the cave")
            return move(*args, **kwargs)

        world.move_to = reject_approach_before_cut
        steps, _, state = self.run_skill(world, count=1)
        skipped = [tuple(step["pos"]) for step in steps if step["op"] == "ore_route_skip"]
        self.assertEqual(skipped, deep_ores[:3])
        self.assertEqual(state.count("iron_ingot"), 1)

    def test_stationary_route_miss_skips_rest_of_observed_vein(self):
        for code, x in (("path_not_found", 9), ("arrival_unconfirmed", 14)):
            with self.subTest(code=code):
                vein = [(x, y, z) for y in (64, 65) for z in (0, 1)]
                ores = dict.fromkeys(vein, "iron_ore")
                world = IronWorld(blocks=ores)
                world.items["raw_iron"] = 1  # Finish collection after the exposed ores are exhausted.
                if code == "arrival_unconfirmed":
                    # Beyond one hop, with no dry intermediate waypoint.
                    world.blocks = {(0, 63, 0): "stone", **ores}

                def reject_move(*args, pos, **kwargs):
                    world.calls.append(("move_to", {"pos": pos}))
                    raise ApiError("path_not_found", "No path across the cave")

                world.move_to = reject_move
                ex, state = world.session()
                stance = block_cell(state.pos)
                cache = voxel_cache_for(state)
                with patch.object(cache, "_clock", return_value=100.0) as clock:
                    steps = drive(SmeltIron(count=2)._collect(ex, state), ex)
                    skips = [s for s in steps if s["op"] == "ore_route_skip"]
                    self.assertEqual([s["error_code"] for s in skips], [code])
                    self.assertIn(tuple(skips[0]["pos"]), vein)
                    self.assertEqual(ex.acts.count("move_to"), int(code == "path_not_found"))
                    clock.return_value = 279.0
                    for ore in vein:
                        self.assertTrue(cache.is_unreachable("smelt_iron", ore, stance_cell=stance))
                        self.assertFalse(cache.is_unreachable("smelt_iron", ore, stance_cell=(1, 64, 0)))
                    clock.return_value = 280.0
                    for ore in vein:
                        self.assertFalse(cache.is_unreachable("smelt_iron", ore, stance_cell=stance))

    def test_route_failure_after_moving_still_allows_adjacent_ore(self):
        vein = [(9, 64, 0), (9, 64, 1)]
        world = IronWorld(blocks=dict.fromkeys(vein, "iron_ore"))
        move = world.move_to
        attempted = []

        def approach(*args, pos, **kwargs):
            attempted.append(block_cell(pos))
            if len(attempted) == 1:
                world.st["pos"] = [1.5, 64.0, 0.5]
                raise ApiError("path_not_found", "Path failed after moving")
            # Stop two cells short of the solid ore, as allowed by range 2.
            return move(*args, pos=[pos[0] - 2, *pos[1:]], **kwargs)

        world.move_to = approach
        ex, state = world.session()
        steps = drive(SmeltIron(count=1)._collect(ex, state, pick_target=1), ex)
        self.assertEqual(attempted, vein)
        self.assertEqual([tuple(s["pos"]) for s in steps if s["op"] == "ore_route_skip"], vein[:1])
        self.assertEqual(state.count("raw_iron"), 1)

    def test_expands_exposed_ore_search_before_digging_stairs(self):
        ore, furnace = (34, 64, 0), (31, 64, 1)
        world = IronWorld(items={"stone_pickaxe": 1, "coal": 1},
                          blocks={**dict.fromkeys(((x, 63, z) for x in range(36) for z in (0, 1)), "stone"),
                                  ore: "iron_ore", furnace: "furnace"},
                          views=[view(), view(output=1), view()])
        hops = []
        move = world.move_to

        def record_move(*args, pos, rng, timeout, **kwargs):
            if ore in world.blocks:
                hops.append((tuple(world.st["pos"]), tuple(pos), timeout))
                if rng >= 1:
                    # Range 2 stops on the near side of the solid ore.
                    pos = [pos[0] - 2, pos[1], pos[2]]
            return move(*args, pos=pos, rng=rng, timeout=timeout, **kwargs)

        world.move_to = record_move
        _, _, state = self.run_skill(world, count=1, camp_furnace=furnace)
        self.assertGreater(len(hops), 1)
        for start, end, timeout in hops:
            self.assertLessEqual(math.dist(start, end), 10)
            self.assertLessEqual(timeout, 12)
        scans = [args["radius"] for op, args in world.calls
                 if op == "find_blocks" and "iron_ore" in (args["types"] or ())]
        self.assertEqual(scans[:2], [32, 64])
        self.assertEqual([args["pos"] for op, args in world.calls if op == "dig"], [list(ore)])
        self.assertEqual(state.count("iron_ingot"), 1)

    def test_prospecting_can_use_an_unrecorded_nearby_furnace(self):
        world = IronWorld(items={"stone_pickaxe": 1, "coal": 1},
                          blocks={(2, 64, 0): "iron_ore", (1, 64, 2): "furnace"},
                          views=[view(), view(), view(output=1), view()])
        _, _, state = self.run_skill(world, count=1)
        self.assertEqual(state.count("iron_ingot"), 1)
        self.assertFalse(any(op == "place" for op, _ in world.calls))

    def test_prospecting_without_an_iron_furnace_stops_before_the_first_cut(self):
        for count, station in ((3, None), (12, None), (3, "smoker"), (3, "cooled_furnace")):
            with self.subTest(count=count, station=station):
                items = {"stone_pickaxe": 1, "coal": 1}
                blocks = {(1, 62, 0): "stone", (2, 63, 0): "iron_ore",
                          (2, 62, 0): "stone", (2, 64, 0): "stone"}
                furnace = (3, 64, 0)
                if station == "smoker":
                    items["smoker"] = 1
                    blocks[furnace] = "smoker"
                elif station == "cooled_furnace":
                    blocks[furnace] = "furnace"
                world = ProspectingWorld(items=items, blocks=blocks,
                                         exposed_after={(2, 63, 0): (1, 63, 0)})
                ex, state = world.session()
                if station == "smoker":
                    memo_for(state).record_station("smoker", furnace)
                elif station == "cooled_furnace":
                    memo_for(state).record_station("furnace", furnace)
                    lease_book_for(state).record_unleased_iron_window_timeout(
                        furnace, block_cell(state.pos), scope=state.world_scope(),
                    )

                with self.assertRaises(EnvBlocked) as caught:
                    drive(SmeltIron(count=count), ex, state)

                self.assertEqual(caught.exception.missing_predicate, "station_ready:furnace")
                self.assertEqual(caught.exception.wake_on, "cell_or_inventory_changed")
                self.assertEqual(ex.acts, [])

    def test_empty_scan_prospects_then_smelts_newly_exposed_iron(self):
        # INC-003 的空扫描前缀；以下可安全揭露的矿是合成回归夹具，不是原磁带证据。
        world = ProspectingWorld(blocks={(1, 62, 0): "stone", (2, 63, 0): "iron_ore",
                                         (2, 62, 0): "stone", (2, 64, 0): "stone"},
                                 exposed_after={(2, 63, 0): (1, 63, 0)},
                                 views=[view(), view(output=1), view()])
        steps, _, state = self.run_skill(world)
        digs = [args["pos"] for op, args in world.calls if op == "dig"]
        # 前两次为探矿与采铁，末次为清空野外临时熔炉后有镐回收
        self.assertEqual(digs[:2], [[1, 63, 0], [2, 63, 0]])
        self.assertEqual(steps[-1].get("reason"), "temp_station_reclaim")
        self.assertEqual(world.blocks[(1, 62, 0)], "stone")
        self.assertEqual(state.count("iron_ingot"), 1)
        self.assertEqual(SmeltIron().verify_done(state, {}), "")
        self.assertTrue(any(step["op"] == "window_act" for step in steps))

    def test_prospects_and_smelts_from_snowpack_without_relocating(self):
        world = SnowProspectingWorld()
        steps, _, state = self.run_skill(world, count=1)

        moves = [block_cell(args["pos"]) for op, args in world.calls if op == "move_to"]
        self.assertEqual(moves[:5], [(1, 67, 0), (2, 66, 0), (3, 65, 0), (4, 64, 0), (5, 63, 0)])
        self.assertEqual([step["result"]["dug"] for step in steps if step["op"] == "dig"][:2],
                         ["snow", "snow_block"])
        self.assertEqual(world.blocks[(0, 67, 0)], "snow_block")  # Original footing is not cut.
        self.assertEqual(state.count("iron_ingot"), 1)

    def test_snow_cut_defers_pick_equip_only_when_discarding_without_a_guard(self):
        def reserve_pick(_cell):
            return iter(())

        for collect_ores, before_dig, expected_prefix in (
            ((), None, ["dig", "dig"]),
            ({"snow"}, None, ["equip", "dig", "dig"]),
            ({"snow_block"}, None, ["dig", "equip", "dig"]),
            ((), reserve_pick, ["equip", "dig"]),
        ):
            with self.subTest(collect_ores=collect_ores, guarded=before_dig is not None):
                world = SnowProspectingWorld()
                ex, state = world.session()
                landing = (1, 67, 0)
                steps = drive(mine_step(
                    ex, state, landing, surface=True, plug_caves=False,
                    collect_ores=collect_ores, before_dig=before_dig,
                ), ex)

                snow, snow_block = (step for step in steps if step["op"] == "dig")
                self.assertEqual((snow["result"]["dug"], snow["collect"]), ("snow", "snow" in collect_ores))
                self.assertEqual((snow_block["result"]["dug"], snow_block["collect"]),
                                 ("snow_block", "snow_block" in collect_ores))
                self.assertEqual(ex.acts[:len(expected_prefix)], expected_prefix)
                dig_tools = [args.get("tool") for op, args in world.calls if op == "dig"]
                self.assertEqual(dig_tools, ["stone_pickaxe"] * 2 if before_dig else [None, None])
                self.assertEqual(block_cell(state.pos), landing)

    def test_long_trip_starts_on_snowpack_and_confirms_the_return_entrance(self):
        world = SnowProspectingWorld()
        ex, state = world.session()
        skill = SmeltIron(count=12, async_lease=True)
        move = world.move_to
        with patch("mcagent.skills.iron.time.monotonic", return_value=100.0) as clock:
            def arrive(*args, pos, **kwargs):
                receipt = move(*args, pos=pos, **kwargs)
                if block_cell(receipt["pos"]) == (2, 66, 0):
                    clock.return_value += TRIP_MINING_SECONDS
                return receipt

            world.move_to = arrive
            with self.assertRaisesRegex(EnvBlocked, "时间边界"):
                drive(skill, ex, state)
        self.assertEqual(block_cell(state.pos), (2, 66, 0))

    def test_snowpack_relocation_can_use_an_exposed_snow_block_floor(self):
        world = SnowProspectingWorld()
        ex, state = world.session()
        dest = (3, 68, 0)
        steps = drive(_retry_surface_start(ex, state, state.st, lambda cell: cell == dest, set()), ex)

        self.assertEqual(block_cell(state.pos), dest)
        self.assertEqual([step["op"] for step in steps], ["move_to"])

    def test_snowpack_never_allows_wet_cover_or_gravity_roofs(self):
        for hazard in ("waterlogged snow", "thick snow", "sand", "gravel"):
            with self.subTest(hazard=hazard):
                world = SnowProspectingWorld()
                if hazard == "waterlogged snow":
                    world.snow_properties["waterlogged"] = "true"
                elif hazard == "thick snow":
                    world.snow_properties["layers"] = "8"
                else:
                    for dx, y, dz in list(world.blocks):
                        if y == 68 and (dx, dz) != (0, 0):
                            world.blocks[(dx, 70, dz)] = hazard
                ex, state = world.session()
                with self.assertRaises(EnvBlocked):
                    drive(SmeltIron(), ex, state)
                self.assertFalse(any(op == "dig" for op, _ in world.calls))

    def test_underground_mine_step_still_rejects_surface_blocks(self):
        for block in ("snow_block", "short_grass"):
            with self.subTest(block=block):
                world = IronWorld(blocks={(0, 39, 0): "stone", (1, 38, 0): "stone", (1, 40, 0): block})
                world.st["pos"][1] = 40.0
                ex, state = world.session()
                with self.assertRaises(MineStepUnsafe):
                    drive(mine_step(ex, state, (1, 39, 0)), ex)
                self.assertFalse(ex.acts)

    def test_long_trip_without_lease_marks_flooded_start_and_waits_for_new_chunk(self):
        platform = {(x, 63, z): "stone" for x in range(7, 10) for z in range(7, 10)}
        water = {(x, y, z): "water" for x, _, z in platform for y in range(60, 63)}
        world = IronWorld(blocks=platform | water | {(40, 63, 8): "stone"})
        world.st.update(pos=[8.5, 64.0, 8.5], is_day=True)
        ex, state = world.session()
        skill = SmeltIron(count=12, async_lease=True)
        goal = replace(GOAL_MAP["smelt_iron"], prereq_goals=(),
                       skill_args=(("count", 12), ("async_lease", True)))
        now = 100.0
        planner = CampaignPlanner(ledger=(goal,), target_goal=goal.id, clock=lambda: now)

        with self.assertRaises(EnvBlocked) as blocked:
            drive(skill, ex, state)

        self.assertEqual(blocked.exception.missing_predicate, "dry_iron_shaft")
        self.assertEqual(blocked.exception.wake_on, "chunk_moved")
        self.assertEqual(_flooded_chunks_for(world, "overworld"), {(0, 0)})
        self.assertEqual(ex.acts, [])
        planner.record_environment_block(skill, blocked.exception, state)

        now += 31.0
        self.assertIn(goal.id, planner.blocked_targets(state, [goal.id]))
        world.st["pos"] = [40.5, 64.0, 8.5]
        state.set_status(world.status())
        self.assertNotIn(goal.id, planner.blocked_targets(state, [goal.id]))

    def test_long_trip_stops_after_mining_the_missing_pick_ingots(self):
        class DurablePickWorld(ProspectingWorld):
            def inventory(self, timeout=10):
                inventory = super().inventory(timeout)
                for row in inventory["items"]:
                    if row["name"] == "stone_pickaxe":
                        row["durability"] = [131, 131]
                return inventory

        cover = (1, 63, 0)
        vein = {(2, 63, z): "iron_ore" for z in (-1, 0, 1)}
        coal = (0, 65, -1)
        shelf = {(x, 62, z): "stone" for x in (1, 2) for z in (-1, 0, 1)}
        furnace = (2, 64, 0)
        shelf.update({(1, 63, -1): "air", (1, 63, 1): "air", furnace: "furnace"})
        for ingots in (2, 1):
            with self.subTest(ingots=ingots):
                shortfall = 3 - ingots
                world = DurablePickWorld(
                    items={"stone_pickaxe": 1, "furnace": 1, "coal": 1, "iron_ingot": ingots},
                    blocks=shelf | vein | {coal: "coal_ore"},
                    exposed_after=dict.fromkeys([*vein, coal], cover), views=[view(), view(output=shortfall), view()],
                )
                ex, state = world.session()

                steps = drive(SmeltIron(count=12), ex, state)

                first, *ores, reclaimed = [tuple(step["pos"]) for step in steps if step["op"] == "dig"]
                self.assertEqual(first, cover)
                self.assertEqual(len(ores), shortfall)
                self.assertTrue(all(pos in vein for pos in ores))
                self.assertEqual(world.blocks[coal], "coal_ore")
                self.assertEqual(reclaimed, furnace)
                puts = [(tuple(args["target"]["pos"]), op["count"]) for kind, args in world.calls if kind == "window_act"
                        for op in args["ops"] if op["op"] == "put" and op["item"] == "raw_iron"]
                self.assertEqual(puts, [(furnace, shortfall)])
                self.assertEqual(state.count("iron_ingot"), 3)
                self.assertFalse(lease_book_for(state).active_leases())

    def test_short_trip_smelts_only_the_missing_or_requested_ingots_without_sweeping(self):
        vein = {(2, 64, z): "iron_ore" for z in (-1, 0, 1)}
        for pick, requested, carried, batch in (
            ("stone_pickaxe", 6, 0, 2),
            ("copper_pickaxe", 6, 1, 2),
            ("stone_pickaxe", 1, 0, 1),
        ):
            with self.subTest(pick=pick, requested=requested, carried=carried):
                world = IronWorld(
                    items={pick: 1, "furnace": 1, "coal": 1, "iron_ingot": 1, "raw_iron": carried},
                    blocks=vein, views=[view(), view(output=batch), view()],
                )
                ex, state = world.session()

                drive(SmeltIron(count=requested), ex, state)

                self.assertEqual(sum(world.blocks.get(pos) == "iron_ore" for pos in vein), len(vein) - batch + carried)
                self.assertEqual(state.count("iron_ingot"), 1 + batch)
                self.assertFalse(lease_book_for(state).active_leases())

    def test_long_trip_with_iron_pick_still_smelts_the_requested_batch(self):
        world = IronWorld(
            items={"iron_pickaxe": 1, "furnace": 1, "coal": 2, "raw_iron": 12, "iron_ingot": 2},
            views=[view(), view(output=12), view()],
        )
        ex, state = world.session()

        drive(SmeltIron(count=12), ex, state)

        self.assertEqual(state.count("raw_iron"), 0)
        self.assertEqual(state.count("iron_ingot"), 14)

    def test_start_below_iron_peak_has_no_descent_budget(self):
        for long_trip in (False, True):
            self.assertEqual(_prospect_step_limit(12, long_trip, high_shaft=False), 0)

    def test_empty_first_fishbone_continues_on_same_level_and_smelts_second_rib_ore(self):
        ore = (3, 16, 2)
        world = IronBranchWorld(ore=ore, exposed_by=(3, 16, 1))
        steps, _, state = self.run_skill(world, count=1)
        digs = [tuple(step["pos"]) for step in steps if step["op"] == "dig"]
        self.assertLess(digs.index((0, 16, 16)), digs.index((3, 16, 0)))
        self.assertLess(digs.index((3, 16, 0)), digs.index(ore))
        self.assertTrue(all(y >= 16 for _, y, _ in digs))
        self.assertEqual(state.count("iron_ingot"), 1)
        self.assertFalse(_exhausted_shafts_for(world, "overworld"))

    def test_flooded_spine_turns_into_a_verified_rib_and_reaches_new_ore(self):
        ore = (1, 16, 4)
        world = IronBranchWorld(ore=ore, exposed_by=(1, 16, 3), flooded_spine=True)
        ex, state = world.session()
        steps = drive(SmeltIron(count=1, async_lease=False), ex, state, max_steps=600)
        landings = [block_cell(step["pos"]) for step in steps if step["op"] == "move_to"]
        self.assertIn((0, 16, 3), landings)
        self.assertNotIn((1, 16, 0), landings)
        self.assertEqual(world.blocks[(1, 16, 0)], "water")
        self.assertEqual(state.count("iron_ingot"), 1)

    def test_shallow_iron_band_turns_at_a_blocked_spine_and_smelts_ore(self):
        y = 17
        ore = (1, y, 4)
        world = IronBranchWorld(y=y, ore=ore, exposed_by=(1, y, 3), flooded_spine=True)
        ex, state = world.session()

        steps = drive(SmeltIron(count=1, async_lease=False), ex, state, max_steps=600)

        self.assertEqual(state.count("iron_ingot"), 1)
        self.assertEqual(world.blocks[(1, y, 0)], "water")
        self.assertTrue(all(block_cell(step["pos"])[1] == y for step in steps if step["op"] == "move_to"))

    def test_blocked_wings_and_spine_scan_and_verify_bonus_only_once(self):
        world = BlockedIronBranchWorld()
        ex, state = world.session()

        def guard(_cell):
            yield from ()
            return True

        drive(branch_mine_level(
            ex, state, level_y=16, target_ores=("iron_ore",), before_dig=guard,
            track_primary_shaft=False,
        ), ex)

        self.assertEqual([tuple(args["pos"]) for op, args in world.calls if op == "dig"],
                         [(0, 17, 1), (0, 17, -1), (1, 17, 0)])
        self.assertNotIn("move_to", ex.acts)
        self.assertEqual(sum(op == "find_blocks" for op, _ in world.calls), 1)
        self.assertEqual(sum(op == "get_block" and args["pos"] == world.coal
                             for op, args in world.calls), 1)

    def test_partial_cut_can_expose_iron_before_the_player_moves(self):
        head, ore = (0, 17, 1), (0, 17, 2)
        world = BlockedIronBranchWorld(ore=ore, exposed_by=head, allow_digs=(head,))
        ex, state = world.session()
        hits = []

        def branch():
            hits.extend((yield from branch_mine_level(
                ex, state, level_y=16, target_ores=("iron_ore",), collect_bonus=False,
                track_primary_shaft=False,
            )))

        drive(branch(), ex)

        self.assertEqual(hits, [list(ore)])
        self.assertNotIn("move_to", ex.acts)

    def test_failed_zero_step_fishbone_exhausts_shaft_after_one_resync(self):
        for y, pick_target in ((16, None), (-1, 3)):
            with self.subTest(y=y):
                world = BlockedIronBranchWorld(y=y)
                ex, state = world.session()
                with self.assertRaises(_IronRibsEmpty) as blocked:
                    drive(SmeltIron(count=1)._prospect(
                        ex, state, _OreExclusions(), in_reach_only=True, pick_target=pick_target,
                    ), ex)

                digs = [tuple(args["pos"]) for op, args in world.calls if op == "dig"]
                self.assertEqual(digs, [(0, y + 1, 1), (0, y + 1, 1), (0, y + 1, -1), (1, y + 1, 0)])
                self.assertEqual(blocked.exception.wake_on, "chunk_moved")
                self.assertEqual(blocked.exception.retry_after_s, 0)
                self.assertIn((0, 0), _exhausted_shafts_for(world, "overworld"))

                with self.assertRaises(EnvBlocked) as revisit:
                    drive(SmeltIron(count=1)._prospect(
                        ex, state, _OreExclusions(), in_reach_only=True, pick_target=pick_target,
                    ), ex)
                self.assertEqual(revisit.exception.wake_on, "chunk_moved")
                self.assertEqual([tuple(args["pos"]) for op, args in world.calls if op == "dig"], digs)

    def test_failed_cut_after_walking_existing_rib_can_still_turn(self):
        head, ore = (-1, 17, 0), (-2, 17, 0)
        world = BlockedIronBranchWorld(ore=ore, exposed_by=head, allow_digs=(head,))
        del world.blocks[(0, 16, 1)], world.blocks[(0, 17, 1)]
        ex, state = world.session()
        hits = []

        def prospect():
            hits.extend((yield from SmeltIron(count=1)._prospect(
                ex, state, _OreExclusions(), in_reach_only=True,
            )))

        steps = drive(prospect(), ex)

        self.assertEqual(hits, [list(ore)])
        self.assertEqual(
            [(block_cell(step["pos"]), step.get("reason") == "dig_position_resync")
             for step in steps if step["op"] == "move_to"],
            [((0, 16, 1), False), ((0, 16, 1), True), ((0, 16, 0), False), ((0, 16, 0), True)],
        )

    def test_first_zero_round_checks_the_fourth_direction_before_exhaustion(self):
        ore = (-3, 16, 1)
        world = IronBranchWorld(ore=ore, exposed_by=(-3, 16, 0), flooded_spine=True)
        for z in (-1, 1):
            world.blocks[(0, 16, z)] = "bedrock"
        steps, _, state = self.run_skill(world, count=1)
        self.assertIn((-3, 16, 0), [block_cell(s["pos"]) for s in steps if s["op"] == "move_to"])
        self.assertEqual(state.count("iron_ingot"), 1)
        self.assertFalse(_exhausted_shafts_for(world, "overworld"))

    def test_three_empty_fishbones_exhaust_the_shaft_only_after_new_horizontal_cuts(self):
        world = IronBranchWorld()
        ex, state = world.session()
        with self.assertRaises(EnvBlocked) as blocked:
            drive(SmeltIron(count=1), ex, state, max_steps=600)
        feet_cuts = {tuple(args["pos"]) for op, args in world.calls if op == "dig" and args["pos"][1] == 16}
        self.assertGreaterEqual(len(feet_cuts), 24)
        self.assertIn((6, 16, 1), feet_cuts)
        self.assertNotIn((9, 16, 1), feet_cuts)
        self.assertEqual(blocked.exception.wake_on, "chunk_moved")
        self.assertIn((0, 0), _exhausted_shafts_for(world, "overworld"))

    def test_long_trip_keeps_shaft_when_only_nine_cells_are_cut_in_three_rounds(self):
        world = IronBranchWorld()
        for x in range(10):
            for z in (-1, 1):
                world.blocks[(x, 16, z)] = "bedrock"
        ex, state = world.session()
        with self.assertRaisesRegex(EnvBlocked, "保留原井") as blocked:
            drive(SmeltIron(count=12), ex, state)
        self.assertEqual(blocked.exception.wake_on, "cooldown")
        self.assertEqual(block_cell(state.pos), (9, 16, 0))
        self.assertFalse(_exhausted_shafts_for(world, "overworld"))

    def test_long_trip_budget_can_stop_at_first_spine_end_without_exhausting_shaft(self):
        for reason in ("时间边界", "返程耐久"):
            with self.subTest(reason=reason):
                world = IronBranchWorld()
                ex, state = world.session()
                move = world.move_to
                with patch("mcagent.skills.iron.time.monotonic", return_value=100.0) as clock:
                    def arrive(*args, pos, **kwargs):
                        result = move(*args, pos=pos, **kwargs)
                        if block_cell(pos) == (3, 16, 0):
                            if reason == "时间边界":
                                clock.return_value += TRIP_MINING_SECONDS
                            else:
                                world.pick_uses = 17
                        return result

                    world.move_to = arrive
                    flow = SmeltIron(count=12)._prospect(ex, state, _OreExclusions(), in_reach_only=True)
                    with self.assertRaisesRegex(EnvBlocked, reason):
                        drive(flow, ex)
                self.assertEqual(block_cell(state.pos), (3, 16, 0))
                self.assertNotIn([3, 16, 1], [args["pos"] for op, args in world.calls if op == "dig"])
                self.assertIn(12, {args["radius"] for op, args in world.calls if op == "find_blocks"})
                self.assertFalse(_exhausted_shafts_for(world, "overworld"))

    def test_long_trip_at_y66_loads_three_ore_before_mining_the_rest(self):
        class LongTripWorld(IronWorld):
            def inventory(self, timeout=10):
                inv = super().inventory(timeout)
                for row in inv["items"]:
                    if row["name"] == "stone_pickaxe":
                        row["durability"] = [131, 131]
                return inv

        y = 66
        vein = {(x, y, z) for x in range(1, 5) for z in (1, 2, 3)}
        world = LongTripWorld(
            items={"stone_pickaxe": 1, "coal": 3, "furnace": 1},
            blocks={**dict.fromkeys(((x, y - 1, z) for x in range(-2, 7) for z in range(-2, 4)), "stone"),
                    **dict.fromkeys(vein, "iron_ore"), (-1, y, 0): "furnace"},
            views=[view(), view(output=3), view(), view(output=9)],
        )
        world.st["pos"] = [0.5, float(y), 0.5]
        ex, state = world.session()
        skill = SmeltIron(count=12)
        skill._begin_trip(ex, state, state.st)
        self.assertEqual(skill._trip_batch_threshold(state), 3)

        with patch("mcagent.skills.iron.card_hit") as hit:
            steps = drive(skill, ex, state)

        leases = [(i, step["result"]["count"]) for i, step in enumerate(steps)
                  if step["op"] == "smelt_lease_started"]
        cuts = [i for i, step in enumerate(steps) if step["op"] == "dig" and tuple(step["pos"]) in vein]
        self.assertEqual([count for _, count in leases], [3, 9])
        self.assertEqual(len(cuts), 12)
        self.assertLess(cuts[2], leases[0][0])
        self.assertLess(leases[0][0], cuts[3])
        self.assertEqual(state.count("iron_ingot"), 12)
        self.assertEqual(sum(call.args[0] == "C-514" for call in hit.call_args_list), 1)

    def test_long_trip_uses_standard_batch_when_first_pick_is_available(self):
        for items in ({"stone_pickaxe": 1, "iron_ingot": 3}, {"iron_pickaxe": 1},
                      {"diamond_pickaxe": 1}, {"netherite_pickaxe": 1}):
            with self.subTest(items=items):
                ex, state = GridWorld(items=items).session()
                skill = SmeltIron(count=12)
                skill._begin_trip(ex, state, state.st)
                self.assertEqual(skill._trip_batch_threshold(state), FIRST_TRIP_BATCH)

    @staticmethod
    def high_stair_blocks(first, last):
        return {(x, y, 0): "stone" for x in range(first, last + 1) for y in range(108 - x, 110)}

    def test_high_shaft_branches_at_y16_or_a_dry_floor_in_the_band(self):
        for bottom, extra in ((16, 2), (17, 0), (24, 0)):
            with self.subTest(bottom=bottom):
                x = 109 - bottom
                blocks = self.high_stair_blocks(1, x + extra) | {(0, 108, 0): "stone"}
                blocks.update({(bx, y, z): "stone" for bx in range(x - 1, x + 2)
                               for y in range(bottom - 1, bottom + 3) for z in range(1, 5)})
                world = IronBranchWorld(blocks=blocks)
                world.st["pos"][1] = 109.0
                ex, state = world.session()

                with self.assertRaises(EnvBlocked):
                    drive(SmeltIron(), ex, state, max_steps=1000)

                self.assertEqual(memo_for(state).get_mine_shaft()["lowest_pos"], [x, bottom, 0])
                digs = [args["pos"] for op, args in world.calls if op == "dig"]
                self.assertIn([x, bottom, 1], digs)
                self.assertTrue(all(pos[1] >= bottom for pos in digs))

    def test_high_shaft_stopped_at_y53_stays_reusable_after_surface_restock(self):
        world = IronWorld(blocks=self.high_stair_blocks(1, 56) | {(0, 108, 0): "stone"})
        world.st["pos"][1] = 109.0
        ex, state = world.session()

        with self.assertRaises(EnvBlocked):
            drive(SmeltIron(), ex, state, max_steps=600)
        self.assertEqual(memo_for(state).get_mine_shaft()["lowest_pos"], [56, 53, 0])
        self.assertFalse(_exhausted_shafts_for(world, "overworld"))
        drive(return_to_surface_from_mine(ex, state, target_y=112, max_climb_steps=0), ex)
        self.assertEqual(state.pos, [0.5, 109.0, 0.5])

        world.blocks.update(self.high_stair_blocks(57, 93))
        world.invalidate_block_cache(full=True)
        world.calls.clear()
        with self.assertRaises(EnvBlocked):
            drive(SmeltIron(), ex, state, max_steps=600)

        first_cut = next(i for i, (op, _) in enumerate(world.calls) if op == "dig")
        moves = [args["pos"] for op, args in world.calls[:first_cut] if op == "move_to"]
        self.assertEqual(moves[-1], [56.5, 53.0, 0.5])
        self.assertEqual(world.calls[first_cut][1]["pos"][0], 57)
        shaft = memo_for(state).get_mine_shaft()
        self.assertEqual((shaft["entry"], shaft["lowest_y"]), ([0, 109, 0], 16))

    def test_high_shaft_does_not_walk_a_flooded_stair_or_recut_at_entry(self):
        route = [(x + 0.5, 109.0 - x, 0.5) for x in range(10)]
        blocks = {(x, 108 - x, 0): "stone" for x in range(10)}
        blocks[(2, 107, 0)] = "water"
        world = IronWorld(blocks=blocks)
        world.st["pos"][1] = 109.0
        ex, state = world.session()
        memo_for(state).set_mine_shaft((0, 109, 0), lowest_y=100, lowest_pos=(9, 100, 0))
        record_mine_trail(state, route, scope=state.world_scope(), dry_descent=True, surface_entry=True)

        with self.assertRaises(EnvBlocked):
            drive(SmeltIron(), ex, state)

        self.assertFalse(any(op in ("dig", "move_to") for op, _ in world.calls))
        self.assertEqual(memo_for(state).get_mine_shaft()["lowest_y"], 100)

    def test_high_first_iron_batch_smelts_three_from_near_or_freshly_exposed_vein(self):
        class RoomyWorld(ProspectingWorld):
            def inventory(self, timeout=10):
                return {**super().inventory(timeout), "empty_slots": 2}

        for descend in (False, True):
            with self.subTest(descend=descend):
                y = 108 if descend else 109
                vein = {(2, y, z): "iron_ore" for z in (-1, 0, 1, 2)}
                ground = {(x, 108, z): "stone" for x in range(-2, 5) for z in range(-2, 3)}
                remote = (25, 109, 0)
                cover = None
                if descend:
                    ground |= self.high_stair_blocks(1, 2) | {(2, 107, z): "stone" for _, _, z in vein}
                    cover = (1, 109, 0)
                world = RoomyWorld(blocks=ground | vein | {remote: "iron_ore"},
                                   views=[view(), view(output=3), view()],
                                   exposed_after=dict.fromkeys(vein, cover))
                world.st["pos"][1] = 109.0

                _, _, state = self.run_skill(world, count=10)

                self.assertEqual(state.count("iron_ingot"), 3)
                self.assertEqual(sum(p in world.blocks for p in vein), 1)
                self.assertEqual(world.blocks[remote], "iron_ore")
                shaft = memo_for(state).get_mine_shaft()
                if descend:
                    self.assertEqual(shaft["lowest_pos"], [1, 108, 0])
                else:
                    self.assertIsNone(shaft)

    def test_prospect_skips_cooled_hop_and_confirms_safe_side_landing(self):
        front, side, wet = (4, 63, 0), (3, 63, 1), (2, 63, 0)
        ore = (3, 63, 2)
        for cool_after_cut in (False, True):
            with self.subTest(cool_after_cut=cool_after_cut):
                world = ProspectingWorld(
                    blocks={(4, 62, 0): "stone", (3, 62, 1): "stone",
                            (2, 62, 0): "stone", (2, 64, 0): "water", ore: "iron_ore"},
                    exposed_after={ore: side},
                )
                world.st["pos"][0] = 3.5
                ex, state = world.session()
                _blacklist_hop(state, "the_nether", side, side)
                if cool_after_cut:
                    dig = world.dig

                    def cool_front_after_dig(pos, **kwargs):
                        result = dig(pos, **kwargs)
                        if tuple(pos) == front:
                            _blacklist_hop(state, "overworld", front, front)
                        return result

                    world.dig = cool_front_after_dig
                else:
                    _blacklist_hop(state, "overworld", front, front)
                drive(SmeltIron()._prospect(ex, state, _OreExclusions(), in_reach_only=False), ex)
                digs = [tuple(args["pos"]) for op, args in world.calls if op == "dig"]
                self.assertEqual(digs, [front, side, ore] if cool_after_cut else [side, ore])
                self.assertEqual(world.blocks[wet], "stone")
                moves = [args["pos"] for op, args in world.calls if op == "move_to"]
                self.assertEqual(moves, [[3.5, 63.0, 1.5]])
                self.assertEqual(state.pos, [3.5, 63.0, 1.5])
                self.assertTrue(state.st["on_ground"])
                self.assertEqual(memo_for(state).get_mine_shaft()["lowest_pos"], list(side))

    def test_prospect_sweeps_after_confirmed_landing_and_returns_from_dry_pickup(self):
        iron, coal, gold = (1, 42, -1), (2, 43, -1), (2, 42, 0)
        floor, excluded = (1, 40, 0), (2, 43, 1)
        for gap in (False, True):
            with self.subTest(gap=gap):
                diamond = (1, 42, 2 if gap else 1)
                world = LandingSweepWorld(
                    {iron: "iron_ore", coal: "coal_ore", gold: "gold_ore",
                     diamond: "diamond_ore", floor: "diamond_ore", excluded: "diamond_ore"},
                    picks={"stone_pickaxe": (120,), "iron_pickaxe": (200, 180)},
                    blocks={(diamond[0], 40, diamond[2]): "stone"}, delayed_diamond=diamond,
                )
                ex, state = world.session()
                drive(SmeltIron()._prospect(
                    ex, state, _OreExclusions(points={excluded}), in_reach_only=False,
                ), ex)

                actions = [(op, args) for op, args in world.calls if op in ("dig", "move_to")]
                self.assertEqual([(op, a["pos"]) for op, a in actions[:2]],
                                 [("dig", list(world.landing)), ("move_to", world.landing_pos)])
                self.assertCountEqual(
                    [(tuple(a["pos"]), a.get("tool"), a["collect"], a["stance"], a["on_ground"])
                     for op, a in actions[2:] if op == "dig"],
                    [(cell, pick, False, tuple(world.landing_pos), True) for cell, pick in
                     ((diamond, "iron_pickaxe"), (gold, "iron_pickaxe"),
                      (iron, "stone_pickaxe"), (coal, "stone_pickaxe"))],
                )
                cut = next(i for i, (op, a) in enumerate(actions) if op == "dig" and tuple(a["pos"]) == diamond)
                moves = [(a["pos"], a["range"]) for op, a in actions[2:] if op == "move_to"]
                if gap:
                    self.assertEqual(moves, [])
                else:
                    self.assertEqual(moves, [([1.5, 41.0, 1.5], 0), (world.landing_pos, 0)])
                    self.assertEqual([op for op, _ in actions[cut + 1:cut + 4]], ["move_to", "move_to", "dig"])
                self.assertEqual(state.count("diamond"), int(not gap))
                self.assertEqual((state.count("raw_gold"), state.count("raw_iron"), state.count("coal")), (1, 1, 1))
                self.assertEqual(world.blocks[floor], "diamond_ore")
                self.assertEqual(world.blocks[excluded], "diamond_ore")
                self.assertEqual(state.pos, world.landing_pos)
                self.assertEqual(memo_for(state).get_mine_shaft()["lowest_pos"], list(world.landing))

    def test_prospect_sweep_preserves_high_tier_ores_without_the_right_reserve(self):
        iron, coal, gold, diamond = (1, 42, -1), (2, 43, -1), (2, 42, 0), (1, 42, 1)
        for cheap, high_uses, collect_diamond in (
            ("copper_pickaxe", (), False),
            ("stone_pickaxe", (8, MIN_EXIT_USES - 8), False),
            ("stone_pickaxe", (200,), True),
        ):
            with self.subTest(cheap=cheap, high_uses=high_uses):
                picks = {cheap: (120,)}
                if high_uses:
                    picks["iron_pickaxe"] = high_uses
                world = LandingSweepWorld(
                    {iron: "iron_ore", coal: "coal_ore", gold: "gold_ore", diamond: "diamond_ore"},
                    picks=picks,
                )
                ex, state = world.session()
                drive(SmeltIron()._prospect(ex, state, _OreExclusions(), in_reach_only=False), ex)

                expected = [(iron, cheap, False), (coal, cheap, False)]
                if collect_diamond:
                    expected.append((diamond, "iron_pickaxe", False))
                self.assertCountEqual(
                    [(tuple(a["pos"]), a.get("tool"), a["collect"]) for op, a in world.calls
                     if op == "dig" and tuple(a["pos"]) != world.landing],
                    expected,
                )
                self.assertEqual(world.blocks[gold], "gold_ore")
                self.assertEqual(world.blocks.get(diamond), None if collect_diamond else "diamond_ore")
                self.assertEqual((state.count("raw_gold"), state.count("diamond")), (0, int(collect_diamond)))
                self.assertEqual((state.count("raw_iron"), state.count("coal")), (1, 1))

    def test_prospect_skips_opportunistic_sweep_while_restoring_pick(self):
        iron, coal = (1, 42, -1), (2, 43, -1)
        world = LandingSweepWorld({iron: "iron_ore", coal: "coal_ore"}, picks={"stone_pickaxe": (120,)})
        ex, state = world.session()
        hits = []

        def prospect():
            hits.extend((yield from SmeltIron()._prospect(
                ex, state, _OreExclusions(), in_reach_only=False, pick_target=1,
            )))

        drive(prospect(), ex)

        self.assertEqual([tuple(a["pos"]) for op, a in world.calls if op == "dig"], [world.landing])
        self.assertEqual(hits, [list(iron)])
        self.assertEqual(state.pos, world.landing_pos)
        self.assertEqual((state.count("raw_iron"), state.count("coal")), (0, 0))

    def test_long_trip_stair_sweep_checks_in_at_first_iron_batch(self):
        vein = {(1, 109, -1), (1, 109, 1)}
        furnace = (2, 108, 0)
        world = LandingSweepWorld(
            dict.fromkeys(vein, "iron_ore"), y=109, blocks={furnace: "furnace", (2, 107, 0): "stone"},
            picks={"stone_pickaxe": (120,), "iron_pickaxe": (200,)},
            items={"raw_iron": FIRST_TRIP_BATCH - 1},
            views=[view(), view(input_count=FIRST_TRIP_BATCH)],
        )
        ex, state = world.session()
        drive(SmeltIron(count=12, async_lease=True)._prospect(
            ex, state, _OreExclusions(), in_reach_only=False,
        ), ex)

        cuts = [a for op, a in world.calls if op == "dig"]
        self.assertEqual(len(cuts), 2)
        self.assertEqual(tuple(cuts[0]["pos"]), world.landing)
        self.assertIn(tuple(cuts[1]["pos"]), vein)
        self.assertEqual((cuts[1].get("tool"), cuts[1]["collect"], cuts[1]["stance"]),
                         ("stone_pickaxe", False, tuple(world.landing_pos)))
        self.assertEqual(sum(world.blocks.get(cell) == "iron_ore" for cell in vein), 1)
        self.assertEqual(state.pos, world.landing_pos)
        puts = [(tuple(a["target"]["pos"]), op["count"]) for kind, a in world.calls if kind == "window_act"
                for op in a["ops"] if op["op"] == "put" and op["item"] == "raw_iron"]
        self.assertEqual(puts, [(furnace, FIRST_TRIP_BATCH)])
        self.assertEqual(state.count("raw_iron"), 0)
        self.assertEqual([(lease.pos, lease.count) for lease in lease_book_for(state).active_leases()],
                         [(furnace, FIRST_TRIP_BATCH)])

    def test_promotes_dry_shaft_after_airborne_start_and_first_cooldown_expiry(self):
        dim = "overworld"
        entry, turn, old = (0, 44, 0), (3, 41, 0), (3, 43, -2)
        route = ([(x, 44 - x, 0) for x in range(4)]
                 + [(3, 41 - z, z) for z in range(1, 11)])
        shallow = route[2]
        shallow_ore, deep_ore = (2, 43, -1), (4, 32, 10)
        outside = [-2.5, 44.0, 0.5]
        world = ProspectingWorld(
            items={"iron_pickaxe": 1, "furnace": 1, "coal": 2},
            exposed_after={shallow_ore: shallow, deep_ore: route[-1]},
            views=[view(), view(output=1), view()] * 2,
        )
        world.blocks = {(x, by, z): "stone" for x, y, z in route[1:] for by in range(y - 1, y + 3)}
        world.blocks.update({
            (0, 43, 0): "stone", (-3, 43, 0): "stone", (3, 42, -2): "stone",
            shallow_ore: "iron_ore", deep_ore: "iron_ore",
            (2, 43, 1): "furnace", (2, 32, 10): "furnace",
        })
        world.st.update(pos=outside, dimension=dim)
        ex, state = world.session()
        memo = memo_for(state)
        old_shaft = memo.set_mine_shaft(old, lowest_pos=(3, -15, -2))
        move, read_status = world.move_to, world.status
        refused = []

        def move_with_blocked_old_entrance(*args, pos, **kwargs):
            dest = block_cell(pos)
            if dest == old:
                refused.append(old)
                raise ApiError("path_not_found", "old shaft entrance is blocked")
            if dest == route[-1]:
                # The route must already be published at Y=32, not just on exit.
                self.assertEqual(memo.get_mine_shaft().get("route"), list(map(list, route[:-1])))
            return move(*args, pos=pos, **kwargs)

        def land_late(timeout=10):
            nonlocal airborne_reads
            if world.st["on_ground"] is False and any(
                op == "find_blocks" and args["radius"] == 64 for op, args in world.calls
            ):
                if airborne_reads == 0:
                    world.st.update(pos=[0.5, 44.0, 0.5], on_ground=True)
                else:
                    airborne_reads -= 1
            return read_status(timeout=timeout)

        def landings():
            return [block_cell(args["pos"]) for op, args in world.calls if op == "move_to"]

        with (patch.object(memo, "_clock", return_value=100.0) as clock,
              patch.object(voxel_cache_for(state), "_clock", clock),
              patch.object(world, "move_to", move_with_blocked_old_entrance)):
            with self.assertRaisesRegex(EnvBlocked, "矿井入口不可达"):
                drive(SmeltIron(count=1), ex, state)
            self.assertEqual(refused, [old])
            self.assertTrue(shaft_entry_cooling(state, old, dimension=dim))

            # Still airborne after the initial bounded wait; land in the same block cell.
            world.calls.clear()
            world.st.update(pos=[0.5, 44.8, 0.5], on_ground=False)
            airborne_reads = 6
            settle = partial(reach.settle_dry_landing, sleep_fn=lambda _: None)
            with (patch.object(reach, "settle_dry_landing", settle),
                  patch.object(world, "status", land_late)):
                drive(SmeltIron(count=1), ex, state)
            self.assertEqual(state.count("iron_ingot"), 1)
            self.assertEqual(landings(), route[1:3])
            self.assertEqual(memo.get_mine_shaft(), old_shaft)

            # Redispatch on the shallow tail after the first navigation retry is allowed.
            clock.return_value += 301.0
            self.assertFalse(shaft_entry_cooling(state, old, dimension=dim))
            self.assertTrue(shaft_entry_recently_blocked(state, old, dimension=dim))
            world.calls.clear()
            drive(SmeltIron(count=1), ex, state)
            self.assertEqual(refused, [old])
            self.assertEqual(state.count("iron_ingot"), 2)
            self.assertEqual(landings(), route[3:])

        shaft = memo.get_mine_shaft()
        self.assertEqual(shaft["entry"], list(entry))
        self.assertEqual(shaft["lowest_pos"], list(route[-1]))
        self.assertEqual(shaft["route"], list(map(list, route)))
        checkpoint = Path(self.enterContext(tempfile.TemporaryDirectory())) / "memo.json"
        memo.save_checkpoint(checkpoint)
        for flooded in (False, True):
            with self.subTest(flooded=flooded):
                if flooded:
                    world.blocks[route[4]] = "water"
                world.st["pos"] = outside
                replay_ex, replay_state = world.session()
                self.assertNotIn(replay_state, MINE_TRAILS)
                self.assertTrue(memo_for(replay_state).load_checkpoint(checkpoint))
                with patch.object(memo_for(replay_state), "_clock", return_value=401.0):
                    self.assertFalse(shaft_entry_cooling(replay_state, old, dimension=dim))
                    self.assertTrue(shaft_entry_recently_blocked(replay_state, old, dimension=dim))
                world.calls.clear()
                steps = drive(navigate_to_shaft(replay_ex, replay_state, target_y=16), replay_ex)
                self.assertEqual(landings()[0], entry)
                if flooded:
                    self.assertIn("shaft_nav_fallback", [step["op"] for step in steps])
                    self.assertIn(block_cell(replay_state.pos), route[:4])
                else:
                    self.assertIn(turn, landings()[:-1])
                    self.assertEqual(block_cell(replay_state.pos), route[-1])

    @patch.dict(skill_base._COOLDOWN, clear=True)
    def test_all_stair_hops_cooling_suspends_prospect_without_blocking_smelting(self):
        cuts = [(1, 63, 0), (-1, 63, 0), (0, 63, 1), (0, 63, -1)]
        world = IronWorld(blocks={(x, y - 1, z): "stone" for x, y, z in cuts},
                          views=[view(), view(output=1), view()])
        world.st["is_day"] = True
        ex, state = world.session()
        for cut in cuts:
            _blacklist_hop(state, "overworld", cut, cut)
        goal = replace(GOAL_MAP["smelt_iron"], prereq_goals=(), skill_args=(("count", 1),))
        planner = CampaignPlanner(ledger=(goal,), target_goal=goal.id)
        skill = planner.select(state, []).skill
        self.assertIsInstance(skill, SmeltIron)
        with self.assertRaises(EnvBlocked) as blocked:
            drive(skill, ex, state)
        self.assertEqual(blocked.exception.missing_predicate, "reachable_iron_route")
        self.assertEqual(blocked.exception.wake_on, "chunk_moved")
        planner.record_environment_block(skill, blocked.exception, state)
        self.assertNotIsInstance(planner.select(state, []).skill, SmeltIron)
        with self.assertRaises(EnvBlocked):
            drive(SmeltIron(count=1), ex, state)
        self.assertEqual(ex.acts, [])

        world.items["raw_iron"] = 1
        state.invalidate_inventory()
        state.refresh_inventory(world)
        smelting = planner.select(state, []).skill
        self.assertIsInstance(smelting, SmeltIron)
        drive(smelting, ex, state)
        self.assertEqual(state.count("iron_ingot"), 1)
        self.assertIn({"op": "put", "item": "raw_iron", "count": 1, "to": "input"},
                      [action for op, args in world.calls if op == "window_act" for action in args["ops"]])

    def test_prospect_replaces_broken_pick_on_site_and_reclaims_its_table(self):
        for supplies, recipes in (
            ({"stick": 2, "crafting_table": 1}, ["stone_pickaxe"]),
            ({"oak_log": 2}, ["oak_planks", "oak_planks", "crafting_table", "stick", "stone_pickaxe"]),
        ):
            with self.subTest(supplies=supplies):
                world = ProspectPickWorld({**supplies, "stone_axe": 1})
                ex, state = world.session()
                memo_for(state).set_spawn((0, 64, 0))
                steps = drive(SmeltIron(count=1, async_lease=False), ex, state)

                craft = [s for s in steps if s["op"] == "craft"]
                self.assertEqual([s["item"] for s in craft], recipes)
                first_cut = next(i for i, s in enumerate(steps) if s.get("pos") == list(world.first_cut))
                rebuilt = steps.index(craft[-1])
                next_cut = next(i for i, s in enumerate(steps) if s["op"] == "dig" and s.get("pos") == [1, 40, 0])
                self.assertLess(first_cut, rebuilt)
                self.assertLess(rebuilt, next_cut)
                self.assertNotIn("move_to", [s["op"] for s in steps[first_cut:next_cut]])
                self.assertEqual(world.dug_with[(1, 40, 0)], "stone_pickaxe")
                placed = next(s["pos"] for s in steps if s["op"] == "place" and s["item"] == "crafting_table")
                reclaimed = next(s for s in steps if s.get("reason") == "temp_station_reclaim"
                                 and s["item"] == "crafting_table")
                self.assertEqual(reclaimed["pos"], placed)
                self.assertLess(steps.index(reclaimed), next_cut)
                self.assertEqual(world.get_block(placed)["name"], "air")
                self.assertEqual(state.count("crafting_table"), 1)
                self.assertEqual(state.count("iron_ingot"), 1)

    def test_reuses_existing_table_without_dismantling_it(self):
        world = ProspectPickWorld({"oak_planks": 2, "stone_axe": 1}, table=True)
        steps, _, state = self.run_skill(world, count=1)
        self.assertEqual([s["item"] for s in steps if s["op"] == "craft"], ["stick", "stone_pickaxe"])
        self.assertEqual(world.blocks[world.side], "crafting_table")
        self.assertEqual(world.dug_with[(1, 40, 0)], "stone_pickaxe")
        self.assertEqual(state.count("iron_ingot"), 1)

    def test_prospect_does_not_craft_when_wood_is_missing_or_stance_unsafe_or_dig_warned(self):
        for fault in ("no_wood", "wet", "lava", "warning"):
            with self.subTest(fault=fault):
                supplies = {"crafting_table": 1}
                if fault != "no_wood":
                    supplies["stick"] = 2
                world = ProspectPickWorld(supplies, break_fault=fault)
                with self.assertRaisesRegex(MiningToolUnavailable, "探矿工具告警或已无所需镐"):
                    self.run_skill(world, count=1)
                self.assertEqual(world.dug_with, {world.first_cut: "stone_pickaxe"})
                self.assertFalse(any(op in ("craft", "place", "move_to") for op, _ in world.calls))

    def test_prospect_pick_recovery_stops_when_no_table_site_is_available(self):
        world = ProspectPickWorld({"crafting_table": 1, "stick": 2, "stone_pickaxe": 0})
        world.held = None
        world.enclose_worksite()
        ex, state = world.session()

        self.assertEqual(drive(try_craft_spare_stone_pick(ex, state, can_carve=True), ex), [])
        self.assertEqual(ex.acts, [])
        self.assertEqual(state.count("crafting_table"), 1)
        self.assertEqual(state.count("stone_pickaxe"), 0)

    def test_prospect_can_use_and_reclaim_a_table_on_a_recorded_return_turn(self):
        world = ProspectPickWorld({"crafting_table": 1, "stick": 2, "stone_pickaxe": 0})
        world.held = None
        world.enclose_worksite(open_side=True)
        ex, state = world.session()
        record_mine_trail(state, [(0.5, 40, 1.5), state.pos], scope=state.world_scope())

        steps = drive(try_craft_spare_stone_pick(ex, state), ex)

        self.assertEqual([s["pos"] for s in steps if s["op"] == "place"], [list(world.side)])
        self.assertEqual(world.get_block(world.side)["name"], "air")
        self.assertEqual(state.count("stone_pickaxe"), 1)
        self.assertEqual(state.count("crafting_table"), 1)
        self.assertNotIn("move_to", ex.acts)

    def test_prospect_does_not_dig_a_table_replaced_after_pick_craft(self):
        world = ProspectPickWorld({"crafting_table": 1, "stick": 2, "stone_pickaxe": 0})
        world.held = None
        world.enclose_worksite(open_side=True)
        craft = world.craft

        def replace_table(item, *args, **kwargs):
            result = craft(item, *args, **kwargs)
            if item == "stone_pickaxe":
                world.blocks[world.side] = "stone"
                world.invalidate_block_cache()
            return result

        world.craft = replace_table
        ex, state = world.session()
        steps = drive(try_craft_spare_stone_pick(ex, state), ex)

        self.assertEqual([s["pos"] for s in steps if s["op"] == "place"], [list(world.side)])
        self.assertEqual(world.blocks[world.side], "stone")
        self.assertNotIn(world.side, world.dug_with)
        self.assertEqual(state.count("stone_pickaxe"), 1)

    def test_prospect_prepares_at_most_one_spare_at_a_surface_table(self):
        for initial_picks in (1, 2):
            with self.subTest(initial_picks=initial_picks):
                world = ProspectPickWorld({"stick": 2, "stone_pickaxe": initial_picks}, y=105, table=True)
                steps, _, state = self.run_skill(world, count=1)
                first_cut = next(i for i, s in enumerate(steps) if s.get("pos") == list(world.first_cut))
                self.assertEqual([s["item"] for s in steps[:first_cut] if s["op"] == "craft"],
                                 ["stone_pickaxe"] if initial_picks == 1 else [])
                self.assertFalse(any(s["op"] == "craft" for s in steps[first_cut:]))
                self.assertEqual(state.count("stone_pickaxe"), 1)

    def test_prospecting_does_not_cut_a_deeper_stair_from_the_iron_layer(self):
        start_y = 16
        blocks = {(x, y, 0): "stone" for x in range(1, 8)
                  for y in range(start_y - 1 - x, start_y)}
        world = IronWorld(blocks=blocks)
        world.st["pos"][1] = float(start_y)
        with self.assertRaisesRegex(Replan, "安全阶梯探矿仍未发现"):
            self.run_skill(world)
        moves = [args["pos"] for op, args in world.calls if op == "move_to"]
        self.assertEqual(moves, [])
        self.assertFalse(any(op == "dig" for op, _ in world.calls))
        for x in range(1, 8):
            self.assertEqual(world.blocks[(x, start_y - 1 - x, 0)], "stone")
        self.assertEqual(world.blocks[(7, start_y - 7, 0)], "stone")
        self.assertEqual(world.items.get("raw_iron", 0), 0)

    def test_surface_prospecting_reaches_shallow_iron_band_before_exhaustion(self):
        start_y = 26
        blocks = {(x, y, 0): "stone" for x in range(1, 12)
                  for y in range(start_y - 1 - x, start_y)}
        blocks[0, start_y - 1, 0] = "stone"
        world = IronWorld(blocks=blocks)
        world.st["pos"][1] = float(start_y)
        ex, state = world.session()
        with self.assertRaises(EnvBlocked):
            drive(SmeltIron(), ex, state)
        moves = [args["pos"] for op, args in world.calls if op == "move_to"]
        self.assertEqual([int(pos[1]) for pos in moves], list(range(25, 15, -1)))
        self.assertEqual(memo_for(state).get_mine_shaft()["branch_index"], {"16": 2})
        self.assertEqual(world.blocks[(10, 15, 0)], "stone")
        self.assertEqual(world.blocks[(11, 14, 0)], "stone")

    def test_covered_stair_ignores_remote_ore_and_reaches_y16_after_backtracking(self):
        # Two dead ends at Y=25 exhaust the baseline's spare landing at this elevation.
        east = [(x, 71 - x, 0) for x in range(1, 47)]
        south_dead_end = (45, 25, 1)
        north = [(45, 26 - z, -z) for z in range(1, 11)]
        blocks = {(x, y + dy, z): "stone"
                  for x, y, z in east + [south_dead_end] + north for dy in (-1, 0, 1, 2)}
        blocks.update({(x, y + 3, z): "stone" for x, y, z in east[9:13]})
        remote = (50, 65, 0)
        branch_cut = (44, 16, -10)
        blocks.update({(0, 70, 0): "stone", (50, 64, 0): "stone", remote: "iron_ore"})
        blocks.update({(44, y, -10): "stone" for y in range(15, 18)})
        world = ProspectingWorld(exposed_after={remote: (10, 61, 0)})
        world.blocks = blocks
        world.st["pos"][1] = 71.0
        ex, state = world.session()
        move = world.move_to
        covered_landing = [10.5, 61.0, 0.5]

        def move_and_observe_shelf(*args, pos, **kwargs):
            receipt = move(*args, pos=pos, **kwargs)
            if receipt["pos"] == covered_landing:
                # Another observer could already have recorded this isolated shelf.
                record_ore_observations(state, [{"name": "iron_ore", "pos": remote}], origin=receipt["pos"])
            return receipt

        world.move_to = move_and_observe_shelf
        flow = SmeltIron()._prospect(ex, state, _OreExclusions(), in_reach_only=False)
        with self.assertRaisesRegex(EnvBlocked, "安全阶梯探矿仍未发现"):
            drive(flow, ex, max_steps=600)

        moves = [block_cell(args["pos"]) for op, args in world.calls if op == "move_to"]
        expected_stair = east + [east[-2], south_dead_end, east[-2]] + north
        self.assertEqual(moves[:len(expected_stair)], expected_stair)
        self.assertIn(branch_cut, [tuple(args["pos"]) for op, args in world.calls if op == "dig"])
        landing_idx = next(i for i, (op, args) in enumerate(world.calls)
                           if op == "move_to" and args["pos"] == covered_landing)
        ore_radii = [args["radius"] for op, args in world.calls[landing_idx + 1:]
                     if op == "find_blocks" and "iron_ore" in (args["types"] or ())]
        self.assertTrue(ore_radii)
        self.assertLessEqual(max(ore_radii), 16)

    def test_prospecting_rejects_unsafe_floor_clearance_and_roof(self):
        hazards = [(62, name) for name in ("air", "water", "lava", "sand", "gravel", "unknown")]
        hazards += [(64, name) for name in ("water", "lava", "sand", "gravel", "furnace", "unknown")]
        hazards += [(66, name) for name in ("water", "lava", "sand", "red_sand", "gravel", "unknown")]
        for y, name in hazards:
            with self.subTest(y=y, name=name):
                world = IronWorld(blocks={(1, 62, 0): "stone", (1, y, 0): name})
                with self.assertRaises(Replan):
                    self.run_skill(world)
                self.assertFalse(any(op in ("dig", "move_to") for op, _ in world.calls))

    def test_prospecting_rechecks_support_position_and_tool_after_each_yield(self):
        for change in ("support", "position", "tool"):
            with self.subTest(change=change):
                world = IronWorld(blocks={(1, y, 0): "stone" for y in range(62, 66)})
                ex, state = world.session()
                skill = SmeltIron()
                while not skill.step(ex, state):
                    if skill.last["op"] == "dig":
                        break
                self.assertEqual(skill.last["pos"], [1, 65, 0])
                if change == "support":
                    world.blocks.pop((1, 62, 0))
                elif change == "position":
                    world.st["pos"] = [1.5, 65, 0.5]
                else:
                    world.items.pop("stone_pickaxe")
                reason = {"support": "保留支撑", "position": "站位变化", "tool": "探矿工具"}[change]
                with self.assertRaisesRegex(Replan, reason):
                    drive(skill, ex, state)
                self.assertEqual(world.blocks[(1, 64, 0)], "stone")
                self.assertEqual(sum(op == "dig" for op, _ in world.calls), 1)
                self.assertFalse(any(op == "move_to" for op, _ in world.calls))

    def test_prospecting_requires_observed_arrival_before_further_descent(self):
        world = IronWorld(blocks={(1, 62, 0): "stone", (2, 61, 0): "stone"})
        move = world.move_to
        def stays_put(*args, **kwargs):
            old = list(world.st["pos"])
            result = move(*args, **kwargs)
            world.st["pos"] = old
            return result
        world.move_to = stays_put
        with self.assertRaises(EnvBlocked) as blocked:
            self.run_skill(world)
        self.assertEqual(blocked.exception.missing_predicate, "reachable_iron_route")
        self.assertEqual(world.st["pos"], [0.5, 64.0, 0.5])
        self.assertEqual(sum(op == "move_to" for op, _ in world.calls), 1)
        self.assertEqual(world.blocks[(2, 63, 0)], "stone")

    def test_abort_during_prospecting_stops_all_further_actions(self):
        for stop_at in range(1, 8):
            with self.subTest(stop_at=stop_at):
                world = IronWorld(blocks={(x, y, 0): "stone" for x in range(1, 4)
                                          for y in range(63 - x, 64)})
                ex, state = world.session()
                skill = SmeltIron()
                for _ in range(stop_at):
                    self.assertFalse(skill.step(ex, state))
                before = list(ex.acts)
                skill.abort()
                self.assertIsNone(skill._flow)
                self.assertEqual(ex.acts, before)
                self.assertFalse(world.st["sneaking"])

    def test_missing_pickaxe_and_gold_cannot_mine(self):
        for pick in ("wooden_pickaxe", "golden_pickaxe"):
            with self.subTest(pick=pick):
                world = IronWorld(items={pick: 1, "coal": 1, "furnace": 1})
                ex, state = world.session()
                self.assertIn("石镐", SmeltIron.blocked(state))
                with self.assertRaisesRegex(Replan, "石镐"):
                    drive(SmeltIron(), ex, state)

    def test_mines_with_copper_and_uses_pale_oak_fuel(self):
        world = IronWorld(
            items={"copper_pickaxe": 1, "furnace": 1, "pale_oak_planks": 1},
            blocks={(1, 63, 0): "tuff", (2, 64, 0): "iron_ore"},
            views=[view(), view(output=1), view()],
        )
        _, _, state = self.run_skill(world, count=1)
        self.assertEqual(state.count("iron_ingot"), 1)
        fuel = [a["ops"][0]["item"] for op, a in world.calls
                if op == "window_act" and a["ops"][0].get("to") == "fuel"]
        self.assertEqual(fuel, ["pale_oak_planks"])

    def test_smelt_iron_skips_dig_unconfirmed_ore_candidate(self):
        world = IronWorld(
            items={"stone_pickaxe": 1, "furnace": 1, "coal": 1},
            blocks={(2, 64, 0): "iron_ore", (3, 64, 0): "iron_ore"},
            views=[view(), view(output=1), view()],
        )
        orig_dig = world.dig
        failed_once = {"done": False}

        def flaky_dig(pos, collect=True, *, tool=None, stop_on=None):
            if list(pos) == [2, 64, 0] and not failed_once["done"]:
                failed_once["done"] = True
                world.calls.append(("dig", {"pos": list(pos)}))
                raise ApiError("dig_unconfirmed", "unconfirmed", {"pos": [2, 64, 0], "eye_dist": 4.8})
            return orig_dig(pos, collect=collect, tool=tool, stop_on=stop_on)

        world.dig = flaky_dig
        steps, _, state = self.run_skill(world, count=1)
        self.assertTrue(any(s["op"] == "ore_route_skip" and s["error_code"] == "dig_unconfirmed" for s in steps))
        self.assertEqual(state.count("iron_ingot"), 1)
        self.assertEqual(world.blocks[(2, 64, 0)], "iron_ore")

    def test_raw_iron_skips_mining_and_no_pick_needed(self):
        world = IronWorld(items={"raw_iron": 1, "oak_planks": 1, "furnace": 1},
                          views=[view(), view(output=1), view()])
        _, _, state = self.run_skill(world)
        self.assertEqual(state.count("iron_ingot"), 1)
        self.assertFalse(any(c[0] == "dig" for c in world.calls))

    def mine_furnace_world(self, blocks, *, pos=(0.5, 40.0, 0.5)):
        world = IronWorld(items={"raw_iron": 1, "coal": 1, "furnace": 1, "stone_pickaxe": 1},
                          views=[view(), view(output=1), view()])
        world.st.update(pos=list(pos), dimension="overworld")
        room = dict.fromkeys(product(range(-4, 5), range(36, 47), range(-4, 5)), "bedrock")
        world.blocks = {**room, (0, 39, 0): "stone", (0, 40, 0): "air", (0, 41, 0): "air", **blocks}
        return world

    def test_temporary_furnace_waits_for_dry_landing_before_smelting(self):
        for hazard in (None, "in_water", "in_lava", "unsupported", "hurt"):
            with self.subTest(hazard=hazard):
                world = self.mine_furnace_world({(1, 41, 0): "air"})
                ex, state = world.session()
                world.st.update(pos=[0.5, 41.2, 0.5], on_ground=False)
                if hazard in ("in_water", "in_lava"):
                    world.st[hazard] = True
                if hazard == "unsupported":
                    world.blocks[(0, 39, 0)] = "lava"
                waits = []

                def land(delay):
                    waits.append(delay)
                    world.st.update(pos=[0.5, 40.0, 0.5], on_ground=True)
                    if hazard == "hurt":
                        world.st["health"] -= 1

                with patch.object(reach, "settle_dry_landing",
                                  partial(reach.settle_dry_landing, sleep_fn=land)):
                    if hazard is None:
                        drive(SmeltIron(count=1, async_lease=False), ex, state)
                    else:
                        with self.assertRaises(Replan):
                            drive(SmeltIron(count=1, async_lease=False), ex, state)

                self.assertEqual(bool(waits), hazard in (None, "hurt"))
                self.assertEqual(state.count("iron_ingot"), int(hazard is None))
                if hazard is None:
                    placed, = [args["pos"] for op, args in world.calls if op == "place"]
                    self.assertLessEqual(abs(placed[1] - 40), 1)
                else:
                    self.assertEqual(ex.acts, [])

    def test_deep_mine_smelts_locally_with_a_home_furnace_above(self):
        from mcagent.skills.home_room import HomeRoom

        room = HomeRoom((0, 58, -2), (0, 57, 0), (0, 1))
        world = self.mine_furnace_world({(1, 41, 0): "air"})
        world.blocks = {(x, y - 25, z): name for (x, y, z), name in world.blocks.items()}
        world.blocks[room.furnace] = "furnace"
        world.st["pos"][1] = 15.0
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_home_room(room.entry, room.door, room.forward)
        memo.record_station("furnace", room.furnace)
        record_mine_trail(state, [(0.5, 16.0, 0.5), state.pos], scope=state.world_scope())

        drive(SmeltIron(count=1, async_lease=False), ex, state)

        placed, = [tuple(args["pos"]) for op, args in world.calls if op == "place"]
        self.assertLessEqual(abs(placed[1] - 15), 1)
        self.assertEqual(world.blocks[room.furnace], "furnace")
        self.assertNotIn("move_to", ex.acts)
        self.assertEqual(state.count("iron_ingot"), 1)

    def test_blocked_home_furnace_route_defers_approach_and_smelts_locally(self):
        from mcagent.skills.home_room import HomeRoom

        room = HomeRoom((0, 65, -2), (0, 64, 0), (0, 1))
        for already_deferred in (False, True):
            with self.subTest(already_deferred=already_deferred):
                world = IronWorld(items={"raw_iron": 1, "coal": 1, "furnace": 1},
                                  blocks={room.furnace: "furnace"}, views=[view(), view(output=1), view()])
                world.st.update(pos=[0.5, 64.0, -0.5], dimension="overworld")
                ex, state = world.session()
                memo = memo_for(state)
                memo.set_home_room(room.entry, room.door, room.forward)
                origin = block_cell(state.pos)
                book = lease_book_for(state)
                if already_deferred:
                    book.record_iron_approach_failure(room.furnace, dimension="overworld", origin=origin)
                with patch("mcagent.skills.home_room.ensure_home_fixture",
                           side_effect=NavRouteBlocked("没有已核验的进门路线")) as home:
                    drive(SmeltIron(count=1, async_lease=False), ex, state)

                self.assertEqual(home.call_count, int(not already_deferred))
                self.assertTrue(book.iron_approach_deferred(room.furnace, dimension="overworld", origin=origin))
                self.assertIn("place", ex.acts)
                self.assertNotIn("move_to", ex.acts)
                self.assertEqual(state.count("iron_ingot"), 1)

    def test_temporary_furnace_clears_cover_or_one_recess_then_smelts_and_reclaims(self):
        cell = (1, 41, 0)
        for block in ("leaf_litter", "stone"):
            with self.subTest(block=block):
                world = self.mine_furnace_world({cell: block})
                steps, ex, state = self.run_skill(world, count=1)
                cuts = [(tuple(req["pos"]), req["collect"]) for op, req in world.calls if op == "dig"]
                self.assertEqual(cuts, [(cell, False), (cell, True)])
                self.assertEqual([s["op"] for s in steps[:3]], ["dig", "place", "window_view"])
                self.assertEqual(world.get_block(cell)["name"], "air")
                self.assertNotIn(cell, memo_for(state).stations("furnace"))
                self.assertEqual(state.count("iron_ingot"), 1)
                self.assertEqual(state.count("furnace"), 1)
                self.assertNotIn("move_to", ex.acts)

    def test_temporary_furnace_refuses_fluid_or_falling_material_at_recess(self):
        for hazard, name in (((1, 42, 0), "gravel"), ((1, 42, 0), "water"), ((1, 42, 0), "lava"),
                             ((1, 42, 0), "red_sand"), ((1, 42, 0), "chipped_anvil"),
                             ((2, 41, 0), "water")):
            with self.subTest(hazard=hazard, name=name):
                world = self.mine_furnace_world({(1, 41, 0): "stone", hazard: name})
                ex, state = world.session()
                with self.assertRaises(TempStationUnavailable):
                    drive(SmeltIron(count=1), ex, state)
                self.assertEqual(ex.acts, [])
                self.assertEqual(state.count("raw_iron"), 1)

    def test_temporary_furnace_rechecks_safety_and_stance_after_carving(self):
        cell = (1, 41, 0)
        for fault in ("flood", "hurt", "death", "scope", "displacement"):
            with self.subTest(fault=fault):
                world = self.mine_furnace_world({cell: "stone"})
                ex, state = world.session()
                dig = world.dig

                def dig_then_fault(pos, **kwargs):
                    result = dig(pos, **kwargs)
                    if fault == "flood":
                        world.blocks[(2, 41, 0)] = "water"
                    elif fault in ("hurt", "death"):
                        result["interrupted_by"] = fault
                    elif fault == "scope":
                        state.death_epoch += 1
                    else:
                        world.st["pos"] = [0.5, 40.0, 1.5]
                    return result

                world.dig = dig_then_fault
                with self.assertRaises(Replan):
                    drive(SmeltIron(count=1), ex, state)
                self.assertEqual(ex.acts, ["dig"])
                self.assertEqual(state.count("furnace"), 1)

    def test_temporary_furnace_uses_and_clears_recorded_route_without_retreating(self):
        world = self.mine_furnace_world({(-1, 40, 0): "air", (-1, 41, 0): "air"})
        ex, state = world.session()
        record_mine_trail(state, [(-0.5, 40.0, 0.5), state.pos], scope=state.world_scope())

        steps = drive(SmeltIron(count=1), ex, state)

        placed = next(s["pos"] for s in steps if s["op"] == "place")
        self.assertEqual(placed[::2], [-1, 0])
        self.assertEqual(world.get_block(placed)["name"], "air")
        self.assertNotIn("move_to", ex.acts)
        self.assertEqual(state.count("iron_ingot"), 1)
        self.assertEqual(state.count("furnace"), 1)

    def test_temporary_furnace_preempted_in_place_leaves_recoverable_lease(self):
        world = IronWorld(items={"raw_iron": 3, "coal": 1, "furnace": 1, "iron_pickaxe": 1},
                          views=[view(), view(input_count=3)])
        ex, state = world.session()
        flow = SmeltIron(count=3).run(ex, state)
        for step in flow:
            if step["op"] == "window_view" and step["result"]["sections"]["input"]:
                break
        else:
            self.fail("temporary furnace never entered the smelt wait")
        cell = tuple(step["target"]["pos"])
        book = lease_book_for(state)
        lease = book.get_lease(cell)
        self.assertEqual(lease.count, 3)
        self.assertEqual(memo_for(state).get_station_meta("furnace", cell)["scope"], "field")

        state.set_safety_intent({"severity": "urgent"})
        with self.assertRaises(Replan):
            drive(flow, ex)
        self.assertIs(book.get_lease(cell), lease)
        self.assertEqual(world.get_block(cell)["name"], "furnace")
        self.assertNotIn("dig", ex.acts)

    def test_temporary_furnace_waits_for_full_batch_even_when_async_enabled(self):
        world = IronWorld(items={"raw_iron": 3, "coal": 1, "furnace": 1, "iron_pickaxe": 1},
                          views=[view(), view(input_count=2, output=1), view(output=3), view()])
        ex, state = world.session()

        steps = drive(SmeltIron(count=3), ex, state)

        self.assertEqual(state.count("iron_ingot"), 3)
        self.assertEqual([op["count"] for action, req in world.calls if action == "window_act"
                          for op in req["ops"] if op.get("from") == "output"], [3])
        self.assertEqual(state.count("furnace"), 1)
        self.assertFalse(lease_book_for(state).active_leases())
        self.assertNotIn("smelt_lease_started", [s["op"] for s in steps])
        self.assertNotIn("move_to", ex.acts)

    def test_partial_ore_supply_finishes_available(self):
        world = IronWorld(blocks={(2, 64, 0): "deepslate_iron_ore"},
                          views=[view(), view(output=1), view()])
        _, _, state = self.run_skill(world)
        self.assertEqual(state.count("iron_ingot"), 1)

    def test_fuel_shortfall_ignores_far_occluded_and_support_coal(self):
        coal = [(10, 65, 0), (3, 65, 0), (0, 63, 0)]
        world = IronWorld(
            items={"raw_iron": 3, "stone_pickaxe": 1},
            blocks={**dict.fromkeys(coal, "coal_ore"),
                    **dict.fromkeys(((1, y, 0) for y in (64, 65, 66)), "stone"),
                    (0, 64, -2): "furnace"},
        )
        with self.assertRaisesRegex(Replan, "燃料不足.*缺 3"):
            self.run_skill(world)
        self.assertEqual(world.items["raw_iron"], 3)
        self.assertFalse(any(op in ("move_to", "dig", "window_act") for op, _ in world.calls))

    def test_leaf_litter_fuels_full_batch_without_detour_to_unreachable_coal(self):
        furnace = (0, 64, -2)
        world = IronWorld(
            items={"raw_iron": 6, "leaf_litter": 24, "stone_pickaxe": 1},
            blocks={furnace: "furnace", (10, 65, 0): "coal_ore", (11, 65, 0): "coal_ore"},
            views=[view(), view(output=6), view()],
        )
        world.move_to = lambda *args, **kwargs: self.fail(f"unexpected move_to: {kwargs}")
        _, _, state = self.run_skill(world, count=6, camp_furnace=furnace)
        self.assertFalse(any(op == "dig" for op, _ in world.calls))
        self.assertEqual(
            [op for _, a in world.calls if a.get("target") == {"pos": list(furnace)}
             for op in a.get("ops", ()) if op["op"] == "put"],
            [{"op": "put", "item": "raw_iron", "count": 6, "to": "input"},
             {"op": "put", "item": "leaf_litter", "count": 12, "to": "fuel"}],
        )
        self.assertEqual(state.count("iron_ingot"), 6)

    def test_converts_inventory_log_before_mining_near_coal(self):
        coal = (2, 64, 0)
        world = IronWorld(
            items={"raw_iron": 6, "stone_pickaxe": 1, "oak_log": 1, "stick": 2},
            blocks={coal: "coal_ore", (0, 64, -2): "furnace"},
            views=[view(), view(output=6), view()],
        )
        _, _, state = self.run_skill(world, count=6)
        self.assertEqual(state.count("iron_ingot"), 6)
        self.assertEqual(state.count("stick"), 2)
        self.assertEqual(world.blocks[coal], "coal_ore")

    def test_fuel_shortfall_mines_only_reachable_coal_until_batch_is_fueled(self):
        for count in (6, 16):
            with self.subTest(count=count):
                local = [(2, 65, 0), (0, 65, 2), (-2, 65, 0)]
                world = IronWorld(
                    items={"raw_iron": count, "stone_pickaxe": 1},
                    blocks={**dict.fromkeys(local, "coal_ore"),
                            (10, 65, 0): "deepslate_coal_ore", (0, 64, -2): "furnace"},
                    views=[view(), view(output=count), view()],
                )
                _, _, state = self.run_skill(world, count=count, camp_furnace=(0, 64, -2))
                mined = {tuple(a["pos"]) for op, a in world.calls if op == "dig"}
                needed = math.ceil(count / 8)
                self.assertEqual(len(mined), needed)
                self.assertLessEqual(mined, set(local))
                self.assertFalse(any(op == "move_to" for op, _ in world.calls))
                self.assertEqual(state.count("iron_ingot"), count)
                self.assertEqual(state.count("coal"), 0)

    def test_local_coal_route_failure_smelts_partial_batch_and_keeps_unfueled_iron(self):
        coal = (2, 64, 0)
        world = IronWorld(
            items={"raw_iron": 3, "stone_pickaxe": 1, "oak_planks": 1},
            blocks={coal: "coal_ore", (0, 64, -2): "furnace"},
            views=[view(), view(output=1), view()],
        )

        def reject_dig(pos, **kwargs):
            self.assertEqual(tuple(pos), coal)
            raise ApiError("path_not_found", "no safe pickup route")

        world.dig = reject_dig
        _, ex, state = self.run_skill(world, camp_furnace=(0, 64, -2))
        self.assertIn("dig", ex.acts)
        self.assertNotIn("move_to", ex.acts)
        self.assertEqual(state.count("iron_ingot"), 1)
        self.assertEqual(state.count("raw_iron"), 2)

    def test_local_coal_fallback_propagates_safety_and_readiness_interruptions(self):
        for code, cause in (("interrupted", "hurt"), ("interrupted", "stop"), ("dead", "death"),
                            ("not_ready", ""), ("partial", "hurt")):
            with self.subTest(code=code, cause=cause):
                world = IronWorld(
                    items={"raw_iron": 3, "stone_pickaxe": 1, "oak_planks": 1},
                    blocks={(2, 64, 0): "coal_ore", (0, 64, -2): "furnace"},
                )
                dig = world.dig

                def interrupt(pos, **kwargs):
                    if code == "partial":
                        return {**dig(pos, **kwargs), "interrupted_by": cause}
                    raise ApiError(code, f"{code}: {cause}", {"cause": cause})

                world.dig = interrupt
                with self.assertRaisesRegex(Replan, code if code != "partial" else "中断"):
                    self.run_skill(world)
                self.assertEqual(world.items["raw_iron"], 3)
                self.assertFalse(any(op == "window_act" for op, _ in world.calls))

    def test_mixed_wood_is_separate_batches(self):
        world = IronWorld(items={"raw_iron": 2, "oak_planks": 1, "birch_log": 1, "furnace": 1},
                          views=[view(), view(output=1), view(), view(output=1), view()])
        _, _, state = self.run_skill(world)
        fuels = [c[1]["ops"][0]["item"] for c in world.calls if c[0] == "window_act"
                 and c[1]["ops"][0].get("to") == "fuel"]
        self.assertEqual(fuels, ["oak_planks", "birch_planks"])
        self.assertEqual(state.count("iron_ingot"), 2)
        self.assertEqual(state.count("birch_log"), 0)
        self.assertEqual(state.count("birch_planks"), 3)

    def test_small_batch_converts_log_to_planks_before_smelting(self):
        with self.subTest("single_iron_with_log"):
            world = IronWorld(items={"raw_iron": 1, "oak_log": 1, "furnace": 1},
                              views=[view(), view(output=1), view()])
            _, _, state = self.run_skill(world, count=1)
            fuels = [c[1]["ops"][0]["item"] for c in world.calls if c[0] == "window_act"
                     and c[1]["ops"][0].get("to") == "fuel"]
            self.assertEqual(fuels, ["oak_planks"])
            self.assertEqual(state.count("iron_ingot"), 1)
            self.assertEqual(state.count("oak_log"), 0)
            self.assertEqual(state.count("oak_planks"), 3)

        with self.subTest("log_with_sticks_prefers_crafting_planks_over_raw_log"):
            world = IronWorld(items={"raw_iron": 2, "oak_log": 1, "stick": 4, "furnace": 1},
                              views=[view(), view(output=2), view()])
            _, _, state = self.run_skill(world, count=2)
            fuels = [c[1]["ops"][0]["item"] for c in world.calls if c[0] == "window_act"
                     and c[1]["ops"][0].get("to") == "fuel"]
            self.assertEqual(fuels, ["oak_planks"])
            self.assertEqual(state.count("iron_ingot"), 2)
            self.assertEqual(state.count("oak_planks"), 2)
            self.assertEqual(state.count("stick"), 4)

    def test_reuses_furnace_and_collects_all_output(self):
        world = IronWorld(items={"raw_iron": 3, "coal": 1}, blocks={(2, 64, 0): "furnace"},
                          views=[view(output=2), view(output=5), view()])
        _, _, state = self.run_skill(world)
        self.assertEqual(state.count("iron_ingot"), 5)
        self.assertFalse(any(c[0] == "place" for c in world.calls))

    def test_smelt_iron_without_furnace_reports_missing_station(self):
        for stock in ({"cobblestone": 16, "oak_planks": 3}, {"cobblestone": 7, "crafting_table": 1}):
            with self.subTest(stock=stock):
                world = MineFurnaceWorld({"raw_iron": 7, "coal": 8, **stock})
                ex, state = world.session()
                with self.assertRaises(EnvBlocked) as caught:
                    drive(SmeltIron(count=2), ex, state)
                self.assertEqual(caught.exception.missing_predicate, "station_ready:furnace")
                self.assertEqual(world.items["raw_iron"], 7)
                self.assertFalse(ex.acts)

    def test_surface_smelting_makes_and_recovers_furnace_with_exactly_eight_cobble(self):
        world = MineFurnaceWorld({
            "raw_iron": 3, "coal": 1, "cobblestone": 8, "crafting_table": 1, "stone_pickaxe": 1,
        })
        world.st.update(pos=[0.5, 64.0, 0.5], is_day=True)
        world.blocks = {(0, 63, 0): "stone"}
        _, ex, state = self.run_skill(world)
        self.assertEqual(state.count("iron_ingot"), 3)
        self.assertEqual(state.count("furnace"), 1)
        self.assertEqual(state.count("crafting_table"), 1)
        self.assertEqual(state.count("cobblestone"), 0)
        self.assertEqual(world.blocks, {(0, 63, 0): "stone"})
        self.assertNotIn("move_to", ex.acts)

    def test_crafts_and_places_missing_furnace_in_mine(self):
        for stock, local, full, expected_crafts in (
            ({"crafting_table": 1, "leaf_litter": 1}, False, True, ["furnace"]),
            ({"oak_log": 2}, False, False, ["oak_planks", "crafting_table", "furnace"]),
            ({}, True, False, ["furnace"]),
        ):
            with self.subTest(stock=stock, local_table=local):
                world = MineFurnaceWorld(
                    {"raw_iron": 3, "coal": 1, "cobblestone": 16, **stock}, local_table=local, full=full,
                )
                steps, ex, state = self.run_skill(world)

                self.assertEqual([s["item"] for s in steps if s["op"] == "craft"], expected_crafts)
                self.assertEqual([s["item"] for s in steps if s["op"] == "place"],
                                 ["furnace"] if local else ["crafting_table", "furnace"])
                self.assertIn("furnace", world.blocks.values())
                self.assertEqual(state.count("cobblestone"), 8)
                self.assertNotIn("move_to", ex.acts)
                if full:
                    self.assertEqual([s["item"] for s in steps if s["op"] == "drop"], ["leaf_litter"])

    def test_mine_furnace_skips_distant_or_cross_layer_furnaces_when_supplied(self):
        for old, supplies, local_table, expected_crafts in (
            ((9, 58, 0), {"crafting_table": 1}, False, ["furnace"]),
            ((5, 48, 0), {"oak_log": 1}, False, ["oak_planks", "crafting_table", "furnace"]),
            ((14, 40, 0), {"furnace": 1}, False, []),
            ((5, 48, 0), {}, True, ["furnace"]),
        ):
            with self.subTest(old=old, supplies=supplies, local_table=local_table):
                world = MineFurnaceWorld({"cobblestone": 16, **supplies}, local_table=local_table)
                world.blocks[old] = "furnace"
                ex, state = world.session()
                memo = memo_for(state)
                memo.record_station("furnace", old)
                used = []

                def work(pos, kind, *, temporary=False, worksite_check=None):
                    yield from ()
                    used.append(tuple(pos))
                    self.assertTrue(temporary)
                    worksite_check()
                    self.assertEqual(world.blocks[tuple(pos)], kind)

                steps = drive(SmeltIron()._furnace(ex, state, work=work), ex)

                self.assertNotIn("move_to", ex.acts)
                self.assertEqual([s["item"] for s in steps if s["op"] == "craft"], expected_crafts)
                placed, = [tuple(s["pos"]) for s in steps if s["op"] == "place" and s["item"] == "furnace"]
                self.assertNotEqual(placed, old)
                self.assertEqual(used, [placed])
                self.assertIn(old, memo.stations("furnace"))

    def test_mine_furnace_reuses_nearby_old_furnace_before_crafting(self):
        world = MineFurnaceWorld({"raw_iron": 3, "coal": 1, "cobblestone": 16, "crafting_table": 1})
        furnace = (1, 40, 0)
        world.blocks[furnace] = "furnace"

        _, ex, state = self.run_skill(world)

        loaded = {tuple(args["target"]["pos"]) for op, args in world.calls if op == "window_act"
                  and any(entry["op"] == "put" for entry in args["ops"])}
        self.assertEqual(loaded, {furnace})
        self.assertEqual(state.count("iron_ingot"), 3)
        self.assertNotIn("craft", ex.acts)

    def test_mine_furnace_still_approaches_distant_old_furnace_without_a_local_option(self):
        world = MineFurnaceWorld({"cobblestone": 16, "oak_planks": 3})
        furnace = (14, 40, 0)
        world.blocks.update({(x, 39, z): "stone" for x in range(15) for z in (-1, 0, 1)})
        world.blocks[furnace] = "furnace"
        ex, state = world.session()
        memo_for(state).record_station("furnace", furnace)
        used = []

        def work(pos, kind):
            yield from ()
            used.append((tuple(pos), kind))

        drive(SmeltIron()._furnace(ex, state, work=work), ex)

        self.assertIn("move_to", ex.acts)
        self.assertNotIn("place", ex.acts)
        self.assertEqual(used, [(furnace, "furnace")])

    def test_mine_furnace_craft_rechecks_fuel_spent_on_worktable(self):
        world = MineFurnaceWorld({"raw_iron": 3, "cobblestone": 16, "oak_log": 2})
        steps, ex, state = self.run_skill(world)

        fuel = [op for verb, args in world.calls if verb == "window_act" for op in args["ops"]
                if op.get("to") == "fuel"]
        self.assertEqual(fuel, [{"op": "put", "item": "oak_planks", "count": 2, "to": "fuel"}])
        self.assertTrue(any(s["op"] == "place" and s["item"] == "furnace" for s in steps))
        self.assertEqual(state.count("iron_ingot"), 3)
        self.assertNotIn("move_to", ex.acts)

    def test_mine_furnace_craft_does_not_start_when_worksite_is_unsafe(self):
        for danger in ({"submerged": True}, {"on_fire": True}, {"nearest_hostile": {"dist": 3.0}}):
            with self.subTest(danger=danger):
                world = MineFurnaceWorld({"cobblestone": 16, "crafting_table": 1, "coal": 1, "raw_iron": 3})
                world.st.update(danger)
                ex, state = world.session()
                with self.assertRaises(Replan) as caught:
                    drive(SmeltIron(), ex, state)
                if danger.get("submerged"):
                    # C-1496: 水域站位先尝试登上 12 格内干岸（允许 move_to），仍不确认安全站位就不开工位。
                    self.assertTrue(set(ex.acts) <= {"move_to"})
                    self.assertIn("站位", str(caught.exception))
                else:
                    self.assertRegex(str(caught.exception), "井下补炉未确认安全干地站位")
                    self.assertFalse(ex.acts)

    def test_mine_furnace_craft_stops_at_safety_preemption_between_actions(self):
        world = MineFurnaceWorld({"cobblestone": 16, "crafting_table": 1, "coal": 1, "raw_iron": 3})
        ex, state = world.session()
        flow = SmeltIron().run(ex, state)
        first = next(flow)
        self.assertEqual((first["op"], first["item"]), ("place", "crafting_table"))

        state.set_safety_intent({"severity": "urgent"})
        with self.assertRaisesRegex(Replan, "被安全层抢占"):
            drive(flow, ex)
        self.assertEqual(ex.acts, ["place"])
        self.assertEqual(state.count("cobblestone"), 16)

    def side_iron_planner(self, *, items=None, blocks=None, target=None, other_goals=()):
        world = IronWorld(items={"stone_pickaxe": 1, "coal": 1, "cobblestone": 8, **(items or {})},
                          blocks=blocks)
        world.st.update(dimension="overworld", is_day=True)
        _, state = world.session()
        memo_for(state).record_landmark("bee_nest", (16, 64, 0), dimension="overworld")
        rules = RulePlanner(
            target_goal=target,
            ledger=(GOAL_MAP["wax_on"], GOAL_MAP["prep_furnace"], *other_goals),
            station_client=world,
        )
        return rules, world, state

    def test_side_iron_prepares_furnace_before_wax_materials_in_both_paths(self):
        rules, _, state = self.side_iron_planner(blocks={(2, 64, 0): "crafting_table"})
        objective = rules.for_objective("wax_on")
        for skill in (objective.expand_objective_skill(state)[0], rules.choose(state).skill):
            self.assertEqual((skill.name, skill.args["item"]), ("craft_gear", "furnace"))

    def test_side_iron_can_prepare_with_a_placeable_table(self):
        rules, _, state = self.side_iron_planner(items={"crafting_table": 1}, target="wax_on")
        self.assertEqual(rules.choose(state).skill.args["item"], "furnace")

    def test_side_iron_preserves_requested_count_with_portable_or_reachable_furnace(self):
        for items, blocks in (({"furnace": 1}, {}), ({"blast_furnace": 1}, {}),
                              ({}, {(2, 64, 0): "furnace"}), ({}, {(2, 64, 0): "blast_furnace"})):
            with self.subTest(items=items, blocks=blocks):
                rules, _, state = self.side_iron_planner(items=items, blocks=blocks, target="wax_on")
                for skill in (rules.expand_objective_skill(state)[0], rules.choose(state).skill):
                    self.assertIsInstance(skill, SmeltIron)
                    self.assertEqual(skill.args["count"], 2)
                    self.assertFalse(skill.args["collect_only"])

    def test_side_iron_ignores_stale_occluded_wrong_dimension_and_non_iron_stations(self):
        for blocks in ({}, {(2, 64, 0): "smoker"}, {(6, 64, 0): "furnace"},
                       {(2, 64, 0): "furnace", (1, 64, 0): "stone", (1, 65, 0): "stone"}):
            with self.subTest(blocks=blocks):
                rules, _, state = self.side_iron_planner(
                    blocks={(-2, 64, 0): "crafting_table", **blocks}, target="wax_on",
                )
                memo_for(state).record_station("furnace", (0, 64, 2), dimension="overworld")
                memo_for(state).record_station("furnace", (0, 64, -2), dimension="the_nether")
                self.assertEqual(rules.expand_objective_skill(state)[0].args["item"], "furnace")
                self.assertEqual(rules.choose(state).skill.args["item"], "furnace")

    def test_side_iron_lets_next_goal_run_without_local_furnace_plan(self):
        sword = GOAL_MAP["prep_stone_sword"]
        # There is a table at the current site, but not enough stone for a furnace.
        rules, _, state = self.side_iron_planner(
            items={"cobblestone": 2, "stick": 1}, blocks={(2, 64, 0): "crafting_table"},
            target="wax_on,prep_stone_sword", other_goals=(sword,),
        )
        memo_for(state).record_station("crafting_table", (2, 64, 0), dimension="overworld")
        for skill in (rules.expand_objective_skill(state)[0], rules.choose(state).skill):
            self.assertEqual((skill.name, skill.args["item"]), ("craft_gear", "stone_sword"))

    def test_side_iron_does_not_use_cold_or_distant_tables_to_prepare(self):
        self.enterContext(patch.dict(skill_base._COOLDOWN, clear=True))
        for table, cooling in (((12, 64, 0), False), ((2, 64, 0), True)):
            with self.subTest(table=table, cooling=cooling):
                rules, _, state = self.side_iron_planner(blocks={table: "crafting_table"}, target="wax_on")
                memo_for(state).record_station("crafting_table", table, dimension="overworld")
                if cooling:
                    rules.registry["craft_gear"](item="furnace").mark_failed()
                with self.subTest(path="expand"):
                    self.assertIsNone(rules.expand_objective_skill(state)[0])
                with self.subTest(path="rule"):
                    skill = rules.choose(state).skill
                    self.assertNotIsInstance(skill, SmeltIron)
                    self.assertFalse(skill and skill.args.get("item") == "furnace")

    def test_side_iron_does_not_require_portable_furnace_to_collect_ready_lease(self):
        rules, _, state = self.side_iron_planner(target="wax_on")
        lease_book_for(state).register_lease(
            (12, 64, 0), dimension="overworld", station_kind="furnace",
            input_item="raw_iron", expected_output="iron_ingot", count=2,
            consumer="smelt_iron", ready_at=0.0,
        )
        pickup = rules.choose(state).skill
        self.assertIsInstance(pickup, SmeltIron)
        self.assertTrue(pickup.args["collect_only"])
        self.assertEqual(rules.expand_objective_skill(state)[0].name, "smelt_iron")

    def test_no_safe_furnace_placement(self):
        world = IronWorld(items={"raw_iron": 3, "coal": 1, "furnace": 1})
        world.blocks.clear()
        with self.assertRaises(TempStationUnavailable):
            self.run_skill(world)
        self.assertFalse(any(c[0] == "dig" for c in world.calls))

    def test_mining_no_drop_and_no_safe_prospecting_blocks_on_exposed_iron(self):
        world = IronWorld(blocks={(2, 64, 0): "iron_ore"})
        world.no_drop = True
        with self.assertRaises(EnvBlocked) as blocked:
            self.run_skill(world)
        self.assertEqual(blocked.exception.missing_predicate, "exposed_iron")

    def test_mining_failed_drop_pickup_continues_to_ore_outside_nearby_scan(self):
        first, other = (2, 64, 0), (12, 64, 0)
        drop_pos = [3.5, 64.0, 0.5]
        floor = {(x, 63, z): "stone" for x in range(10, 15) for z in range(-2, 3)}
        world = IronWorld(blocks={**floor, first: "iron_ore", other: "iron_ore"})
        dig, move = world.dig, world.move_to

        def dig_with_missing_first_drop(pos, **kwargs):
            world.no_drop = tuple(pos) == first
            return dig(pos, **kwargs)

        def scan_drops(*, radius, types):
            if first not in world.blocks:
                return {"entities": [{"id": 1, "name": "item", "item": "raw_iron", "pos": drop_pos}]}
            return {"entities": []}

        def reject_pickup(*args, pos, **kwargs):
            if pos == drop_pos:
                raise ApiError("path_not_found", "no safe pickup route", {"dist_left": 3})
            return move(*args, pos=pos, **kwargs)

        world.dig = dig_with_missing_first_drop
        world.get_entities = scan_drops
        world.move_to = reject_pickup
        ex, state = world.session()
        steps = drive(SmeltIron(count=1)._collect(ex, state), ex)

        self.assertTrue(any(s.get("error_code") == "path_not_found" and s.get("pos") == drop_pos for s in steps))
        self.assertEqual([tuple(s["pos"]) for s in steps if s["op"] == "dig"], [first, other])
        self.assertEqual(state.count("raw_iron"), 1)

    def test_pickup_during_empty_drop_scan_does_not_dig_the_next_ore(self):
        first, second = (1, 65, 0), (2, 65, 0)
        world = IronWorld(
            blocks=dict.fromkeys((first, second), "iron_ore"),
            views=[view(), view(output=1), view()],
        )
        world.no_drop = True

        def scan_after_pickup(*, radius, types):
            world.items["raw_iron"] = 1
            return {"entities": []}

        world.get_entities = scan_after_pickup
        _, _, state = self.run_skill(world, count=1)
        self.assertEqual(state.count("iron_ingot"), 1)
        self.assertNotIn(first, world.blocks)
        self.assertEqual(world.blocks.get(second), "iron_ore")

    def test_two_missing_drops_blacklist_the_vein_across_dispatches(self):
        first, second = (2, 65, 0), (2, 65, 1)
        remaining = [(x, 65, 1) for x in range(3, 7)]
        world = ProspectingWorld(
            blocks=dict.fromkeys([first, second, *remaining], "iron_ore"),
            exposed_after=dict.fromkeys(remaining, second),
            views=[view(), view(output=1), view()],
        )
        world.no_drop = True

        def scan_drops(*, radius, types):
            world.calls.append(("get_entities", {"radius": radius, "types": types}))
            return {"entities": []}

        world.get_entities = scan_drops
        ex, state = world.session()
        with self.assertRaises(EnvBlocked):
            drive(SmeltIron(count=2, async_lease=False), ex, state)
        mining = [(op, args.get("pos", args.get("radius"))) for op, args in world.calls
                  if op in ("dig", "get_entities")]
        self.assertEqual(mining, [
            ("dig", list(first)), ("dig", list(second)), ("get_entities", 6),
        ])

        # 同一连接再派发时，已拉黑的矿仍在且更近，但应采另一处矿。
        other = (0, 65, -4)
        world.blocks[other] = "iron_ore"
        world.no_drop = False
        drive(SmeltIron(count=1, async_lease=False), ex, state)
        self.assertEqual(state.count("iron_ingot"), 1)
        self.assertNotIn(other, world.blocks)
        self.assertTrue(all(world.blocks.get(pos) == "iron_ore" for pos in remaining))

    def test_pick_recovery_keeps_same_vein_ore_with_a_verified_floor_after_drop_losses(self):
        first, second = (2, 65, 0), (2, 65, 1)
        supported, unsupported = (3, 65, 1), (3, 65, 0)
        world = ProspectingWorld(
            items={"stone_pickaxe": 1, "furnace": 1, "coal": 1, "iron_ingot": 2},
            blocks=dict.fromkeys((first, second, supported, unsupported), "iron_ore")
            | {(3, 64, 1): "coal_ore"},
            exposed_after={supported: second, unsupported: second},
            views=[view(), view(output=1), view()],
        )
        dig = world.dig

        def dig_with_missing_drops(pos, **kwargs):
            world.no_drop = tuple(pos) in (first, second, unsupported)
            return dig(pos, **kwargs)

        world.dig = dig_with_missing_drops
        steps, _, state = self.run_skill(world, count=1)
        self.assertEqual([tuple(s["pos"]) for s in steps
                          if s["op"] == "dig" and s["result"]["dug"] == "iron_ore"],
                         [first, second, supported])
        self.assertEqual(world.blocks[unsupported], "iron_ore")
        self.assertEqual(state.count("iron_ingot"), 3)

    def test_bonus_vein_sweep_stops_after_two_missing_drops(self):
        productive = [(1, 65, 0), (1, 65, -1)]
        missed = [(2, 65, 0), (2, 65, -1)]
        untouched = (3, 65, 0)
        world = ProspectingWorld(
            blocks=dict.fromkeys([*productive, *missed, untouched], "iron_ore"),
            exposed_after={untouched: missed[-1]},
            views=[view(), view(output=2), view()],
        )
        dig = world.dig

        def dig_with_missing_drops(pos, **kwargs):
            world.no_drop = tuple(pos) in missed
            return dig(pos, **kwargs)

        world.dig = dig_with_missing_drops
        steps, _, state = self.run_skill(world, count=2)
        skipped = [step for step in steps if step.get("error_code") == "drop_uncollected"]
        self.assertEqual(len(skipped), 1)
        self.assertIn(tuple(skipped[0]["pos"]), missed)
        self.assertEqual(skipped[0]["vein_blacklisted"], 1)
        self.assertEqual([tuple(a["pos"]) for op, a in world.calls if op == "dig"
                          and tuple(a["pos"]) in missed], missed)
        self.assertEqual(world.blocks.get(untouched), "iron_ore")
        self.assertEqual(state.count("iron_ingot"), 2)

    def test_does_not_dig_support_after_move(self):
        world = IronWorld(blocks={(8, 63, 0): "iron_ore"})
        move = world.move_to
        def move_above(*args, **kwargs):
            result = move(*args, **kwargs)
            world.st["pos"][1] += 1
            return result
        world.move_to = move_above
        with self.assertRaisesRegex(Replan, "脚下"):
            self.run_skill(world)
        self.assertFalse(any(c[0] == "dig" for c in world.calls))

    def test_poll_budget_replans_without_real_sleep(self):
        world = IronWorld(items={"raw_iron": 3, "coal": 1, "furnace": 1},
                          views=[view(), view(input_count=3)])
        with self.assertRaisesRegex(Replan, "轮询上限"):
            self.run_skill(world)
        # A 50 s budget includes an initial view and at most one new view per 2 s.
        self.assertEqual(sum(c[0] == "window_view" for c in world.calls), 27)
        self.assertEqual(self.sleep.call_count, 25)

    def test_occupied_old_furnace_switches_without_mutation_and_retries_after_cooldown(self):
        old, other = (1, 64, 0), (2, 64, 0)
        for spare in (False, True):
            with self.subTest(spare=spare):
                world = IronWorld(
                    items={"raw_iron": 1, "coal": 1, "furnace": int(spare)},
                    blocks={old: "furnace"} if spare else {old: "furnace", other: "furnace"},
                    views=[view(), view(output=1), view()],
                )
                ex, state = world.session()
                cache = voxel_cache_for(state)
                read = world.window_view
                busy = view(input_count=1)
                busy["sections"]["input"][0]["name"] = "raw_copper"
                now = 100.0

                def read_station(target, **kwargs):
                    if tuple(target["pos"]) == old and now == 100.0:
                        return busy
                    return read(target, **kwargs)

                working = other
                with (
                    patch.object(cache, "_clock", side_effect=lambda: now),
                    patch.object(world, "window_view", side_effect=read_station) as opens,
                ):
                    for now in (100.0, 159.9, 160.0):
                        if spare and now == 160.0:
                            world.blocks.pop(working, None)
                            cache.invalidate(working, dimension=state.world_scope()[0])
                        world.items.update(raw_iron=1, coal=1)
                        world.views = [view(), view(output=1), view()]
                        world.calls.clear()
                        opens.reset_mock()
                        drive(SmeltIron(count=1, async_lease=False), ex, state)
                        targets = [tuple(c.args[0]["pos"]) for c in opens.call_args_list]
                        loads = [tuple(data["target"]["pos"]) for op, data in world.calls if op == "window_act"
                                 and any(row.get("to") == "input" for row in data["ops"])]
                        placed = [tuple(data["pos"]) for op, data in world.calls if op == "place"]
                        if spare and now == 100.0:
                            working, = placed
                        if now == 160.0:
                            self.assertEqual(loads, [old])
                        else:
                            self.assertEqual(loads, [working])
                            self.assertEqual(targets.count(old), int(now == 100.0))
                            self.assertNotIn(old, [tuple(data["target"]["pos"]) for op, data in world.calls
                                                   if op == "window_act"])
                self.assertEqual(state.count("iron_ingot"), 3)

    def test_unleased_raw_iron_is_registered_without_loading_second_batch(self):
        old = (1, 64, 0)
        for burning in (False, True):
            with self.subTest(burning=burning):
                old_batch = view(input_count=1, output=1)
                old_batch["info"]["burning"] = burning
                world = IronWorld(items={"raw_iron": 3, "coal": 1}, blocks={old: "furnace"},
                                  views=[old_batch, view(output=2)])
                ex, state = world.session()
                book = lease_book_for(state)
                with patch.object(book, "_clock", return_value=100.0) as clock:
                    drive(SmeltIron(count=3, async_lease=False), ex, state)
                    self.assertEqual(state.count("raw_iron"), 3)
                    acts = [(action["op"], action.get("to")) for kind, req in world.calls
                            if kind == "window_act" for action in req["ops"]]
                    self.assertEqual(acts, [] if burning else [("put", "fuel")])
                    clock.return_value = book.get_lease(old).ready_at
                    drive(SmeltIron(collect_only=True), ex, state)
                self.assertEqual(state.count("iron_ingot"), 2)
                self.assertIsNone(book.get_lease(old))

    def test_near_iron_unconfirmed_step_returns_and_cools_target(self):
        target = (7, 40, 0)
        start = (0.5, 40.0, 0.5)
        world = IronWorld(items={"stone_pickaxe": 1}, blocks={
            (0, 39, 0): "stone", (1, 39, 0): "stone", target: "iron_ore",
        })
        world.st["pos"] = list(start)
        ex, state = world.session()
        skill = SmeltIron()
        move = world.move_to

        def slip_on_step(*args, pos, **kwargs):
            receipt = move(*args, pos=pos, **kwargs)
            if block_cell(pos) == (1, 40, 0):
                world.blocks.pop((1, 39, 0))
                world.st["pos"] = [1.1, 40.0, 0.5]
            return receipt

        now = 100.0
        with patch.object(world, "move_to", side_effect=slip_on_step), \
                patch.object(voxel_cache_for(state), "_clock", side_effect=lambda: now):
            def cut():
                return skill._cut_to_near_iron(ex, state, target, start=start,
                                               epoch=ex._preempt_epoch, scope=state.world_scope())

            steps = drive(cut(), ex)
            self.assertEqual([tuple(step["pos"]) for step in steps if step["op"] == "move_to"],
                             [(1.5, 40., 0.5), start])
            self.assertEqual(tuple(state.pos), start)
            self.assertEqual(world.blocks[target], "iron_ore")
            now = 159.9
            self.assertEqual(drive(cut(), ex), [])
            self.assertNotIn(list(target), skill._ore_candidates(ex, state, radius=16))
            now = 160.0
            self.assertIn(list(target), skill._ore_candidates(ex, state, radius=16))

    def test_deadline_replans(self):
        world = IronWorld(items={"raw_iron": 3, "coal": 1, "furnace": 1},
                          views=[view(), view(input_count=3)])
        # 仅替换技能本地 clock 对象，不影响 Executor 的计时。
        with patch("mcagent.skills.iron.time") as clock:
            clock.monotonic.side_effect = [0, 51]
            with self.assertRaisesRegex(Replan, "等待 50s"):
                self.run_skill(world)

    def test_take_requires_inventory_evidence(self):
        world = IronWorld(items={"raw_iron": 3, "coal": 1, "furnace": 1})
        act = world.window_act
        def no_pickup(target, ops, **kwargs):
            result = act(target, ops, **kwargs)
            if ops[0].get("from") == "output":
                world.items["iron_ingot"] = 0
            return result
        world.window_act = no_pickup
        with self.assertRaisesRegex(Replan, "背包未确认收到 3 个 iron_ingot"):
            self.run_skill(world)

    def test_abort_at_each_yield_has_no_posture_or_window_leak(self):
        # §4.9 的窗口响应已自动关窗；abort 不再发额外阻塞动作。
        for stop_at in range(1, 9):
            with self.subTest(stop_at=stop_at):
                world = IronWorld(items={"raw_iron": 3, "coal": 1, "furnace": 1})
                ex, state = world.session()
                skill = SmeltIron()
                for _ in range(stop_at):
                    if skill.step(ex, state):
                        break
                before = len(ex.acts)
                skill.abort()
                self.assertIsNone(skill._flow)
                self.assertEqual(len(ex.acts), before)
                self.assertFalse(world.st["sneaking"])
                self.assertFalse(world.st.get("blocking", False))
                self.assertFalse(any(c[0] == "posture" for c in world.calls))

    def test_unreachable_ores_cached_across_retries_and_scout_climbs_mine_trail(self):
        reset_iron_memo()
        reset_world_memo()
        self.addCleanup(reset_iron_memo)
        self.addCleanup(reset_world_memo)
        deep_ores = [(x, 54, 1) for x in range(2, 5)]
        stair_blocks = {(x, y, 0): "stone" for x in range(1, 5) for y in range(63 - x, 64)}
        surface_far = {(x, 63, 0): "grass_block" for x in range(5, 21)}
        lower_ledge = {(x, 57, 1): "stone" for x in (0, 1)}
        world = IronWorld(blocks={**dict.fromkeys(deep_ores, "iron_ore"), **stair_blocks,
                                  **surface_far, **lower_ledge})
        move = world.move_to
        rejected = []

        def reject_ledge_path(*args, **kwargs):
            target = tuple(map(math.floor, kwargs["pos"]))
            if target in ((0, 58, 1), (1, 58, 1)) and kwargs["rng"] == 0:
                rejected.append(target)
                raise ApiError("path_not_found", "No path to the ledge")
            return move(*args, **kwargs)

        world.move_to = reject_ledge_path
        ex, state = world.session()
        with self.assertRaises(EnvBlocked):
            drive(SmeltIron(count=1), ex, state)
        self.assertEqual(len(rejected), 1)
        self.assertEqual(int(state.pos[1]), 62)
        self.assertEqual(len(MINE_TRAILS[state].trails), 1)

        # 同一洞簇再次进入 SmeltIron 时不再触发移动。
        rejected.clear()
        with self.assertRaises(EnvBlocked):
            drive(SmeltIron(count=1), ex, state)
        self.assertEqual(rejected, [])

        world.move_to = move

        # ScoutIsland 在井底 Y=60 沿记录阶梯先退回井口 Y=64，再外迁至新区块 x=20.5。
        drive(ScoutIsland(radius=36), ex, state)
        self.assertLessEqual(abs(state.pos[0] - 20.5), 2.0)
        self.assertEqual(int(state.pos[1]), 64)

    def test_prospect_turns_around_mid_stair_water_and_smelts_without_blocking_return(self):
        # ep-0003：沿 +x 下探露出地下水，转到干燥侧向阶梯，采铁后保留上一级返程。
        blocks = {
            (0, 62, 0): "stone",
            (1, 62, 0): "stone", (1, 63, 0): "stone", (1, 64, 0): "stone",
            (2, 61, 0): "stone", (2, 62, 0): "stone", (2, 63, 0): "stone", (2, 64, 0): "granite",
            (1, 61, 1): "stone", (1, 62, 1): "stone", (1, 63, 1): "stone", (1, 64, 1): "stone",
            (1, 62, 2): "iron_ore", (1, 61, 2): "stone",
            (2, 62, 1): "stone", (0, 62, 1): "stone", (1, 62, 3): "stone",
        }
        world = ProspectingWorld(
            blocks=blocks,
            exposed_after={(1, 62, 2): (1, 62, 1)},
            views=[view(), view(output=1), view()],
        )
        orig_dig = world.dig

        def flood_on_granite(pos, **kwargs):
            res = orig_dig(pos, **kwargs)
            if list(pos) == [2, 64, 0]:
                world.blocks[(2, 65, 0)] = "water"
            return res

        world.dig = flood_on_granite
        _, _, state = self.run_skill(world, count=1)
        self.assertEqual(state.count("iron_ingot"), 1)
        # 渗水列下层未挖、未踏入；新发现的矿脉来自侧向阶梯的落脚后扫描。
        self.assertEqual(world.blocks[(2, 63, 0)], "stone")
        moves = [args["pos"] for op, args in world.calls if op == "move_to"]
        self.assertNotIn([2.5, 62.0, 0.5], moves)
        self.assertIn([1.5, 62.0, 1.5], moves)
        placed = [args["pos"] for op, args in world.calls if op == "place"]
        self.assertEqual(len(placed), 1)
        self.assertEqual(world.get_block(placed[0])["name"], "air")
        self.assertEqual(state.count("furnace"), 1)

    def test_converts_log_to_planks_and_uses_retired_wooden_pickaxe_fuel(self):
        with self.subTest("log_to_4_planks"):
            world = IronWorld(items={"raw_iron": 3, "pale_oak_log": 1, "furnace": 1},
                              views=[view(), view(output=3), view()])
            _, _, state = self.run_skill(world, count=3)
            self.assertEqual(state.count("iron_ingot"), 3)
            self.assertEqual(state.count("pale_oak_planks"), 2)

        with self.subTest("post_furnace_cold_start_inventory"):
            world = IronWorld(
                items={"raw_iron": 3, "stone_pickaxe": 1, "wooden_pickaxe": 1,
                       "oak_planks": 1, "stick": 3, "furnace": 1},
                views=[view(), view(output=1), view(), view(output=1), view(), view(output=1), view()],
            )
            _, _, state = self.run_skill(world, count=3)
            self.assertEqual(state.count("iron_ingot"), 3)
            self.assertEqual(state.count("stone_pickaxe"), 1)
            self.assertEqual(state.count("stick"), 1)

    def test_unpacks_raw_iron_block_and_recovers_interrupted_placed_furnace(self):
        with self.subTest("raw_iron_block"):
            world = IronWorld(
                items={"stone_pickaxe": 1, "coal": 1, "furnace": 1},
                blocks={(2, 64, 0): "raw_iron_block"},
                views=[view(), view(output=3), view()],
            )
            _, _, state = self.run_skill(world, count=3)
            self.assertEqual(state.count("iron_ingot"), 3)
            self.assertEqual(state.count("raw_iron"), 6)

        with self.subTest("recover_placed_furnace_output"):
            world = IronWorld(
                items={"stone_pickaxe": 1},
                blocks={(2, 64, 0): "furnace"},
                views=[view(output=3)],
            )
            _, _, state = self.run_skill(world, count=3)
            self.assertEqual(state.count("iron_ingot"), 3)
            self.assertFalse(any(op == "dig" for op, _ in world.calls))

    def test_old_furnace_no_window_retries_in_place_and_recovers_smelting_batch(self):
        old = (2, 64, 0)
        world = IronWorld(items={}, blocks={old: "furnace"})
        ex, state = world.session()
        with patch.object(world, "window_view", side_effect=[
            ApiError("no_window", "furnace did not open a GUI"),
            view(input_count=1), view(output=1), view(),
        ]) as opens:
            drive(SmeltIron(count=1), ex, state)

        self.assertEqual([tuple(c.args[0]["pos"]) for c in opens.call_args_list], [old] * 4)
        self.assertEqual(state.count("iron_ingot"), 1)
        self.assertFalse(any(op in ("move_to", "dig", "place") for op, _ in world.calls))

    def test_old_furnace_repeated_no_window_defers_that_stance_and_collects_from_next(self):
        old, other = (2, 64, 0), (0, 64, 2)
        world = IronWorld(items={}, blocks={old: "furnace", other: "furnace"})
        ex, state = world.session()
        book = lease_book_for(state)
        with patch.object(book, "_clock", return_value=100.0), patch.object(
            world, "window_view", side_effect=[
                ApiError("no_window", "furnace did not open a GUI"),
                ApiError("no_window", "furnace did not open a GUI"),
                view(output=1),
            ],
        ) as opens:
            drive(SmeltIron(count=1), ex, state)
            self.assertEqual(book.unleased_iron_window_retry_mode(
                old, block_cell(state.pos), scope=state.world_scope(),
            ), "deferred")

        self.assertEqual([tuple(c.args[0]["pos"]) for c in opens.call_args_list], [old, old, other])
        self.assertEqual([tuple(data["target"]["pos"]) for op, data in world.calls if op == "window_act"], [other])
        self.assertEqual(state.count("iron_ingot"), 1)

    def test_old_furnace_legacy_gui_timeout_skips_to_next_furnace(self):
        old, other = (2, 64, 0), (0, 64, 2)
        world = IronWorld(items={}, blocks={old: "furnace", other: "furnace"})
        ex, state = world.session()
        with patch.object(world, "window_view", side_effect=[
            ApiError("timeout", "Event windowOpen did not fire within timeout of 20000ms"),
            view(output=1),
        ]) as opens:
            drive(SmeltIron(count=1), ex, state)

        self.assertEqual([tuple(c.args[0]["pos"]) for c in opens.call_args_list], [old, other])
        self.assertEqual(state.count("iron_ingot"), 1)

    def test_old_furnace_no_window_does_not_retry_after_safety_preemption(self):
        old = (2, 64, 0)
        world = IronWorld(items={}, blocks={old: "furnace"})
        ex, state = world.session()
        skill = SmeltIron(count=1)
        with patch.object(world, "window_view", side_effect=[
            ApiError("no_window", "furnace did not open a GUI"), view(output=1),
        ]) as opens:
            self.assertFalse(skill.step(ex, state))
            ex.emergency("hurt")
            with self.assertRaises(Replan):
                drive(skill, ex, state)
        opens.assert_called_once()
        self.assertEqual(lease_book_for(state).unleased_iron_window_retry_mode(
            old, block_cell(state.pos), scope=state.world_scope(),
        ), "normal")

    def test_old_furnace_timeout_skips_to_next_furnace_and_allows_verified_new_stance(self):
        old, other = (5, 64, 0), (3, 64, 2)
        arrived = [3.5, 64, 0.5]
        world = IronWorld(items={}, blocks={old: "furnace", other: "furnace"})
        ex, state = world.session()
        book = lease_book_for(state)
        views = iter([view(output=1), view(), view(output=1), view(output=1)])

        def read(target, **kwargs):
            if tuple(target["pos"]) == old and world.st["pos"] == arrived and state.count("iron_ingot") == 0:
                raise ApiError("window_timeout", "windowOpen")
            return next(views)

        def arrive(*args, **kwargs):
            world.st["pos"] = arrived
            return {"pos": arrived}

        with (
            patch.object(book, "_clock", return_value=100.0),
            patch.object(world, "move_to", side_effect=arrive) as move,
            patch.object(world, "window_view", side_effect=read) as opens,
        ):
            drive(SmeltIron(count=1), ex, state)
            self.assertEqual(state.count("iron_ingot"), 1)
            with self.assertRaisesRegex(Replan, "缺石镐"):
                drive(SmeltIron(count=1), ex, state)
            world.st["pos"] = [5.5, 64, 2.5]
            drive(SmeltIron(count=1), ex, state)
            world.st["pos"] = arrived
            drive(SmeltIron(count=1), ex, state)

        move.assert_called_once()
        self.assertEqual([tuple(c.args[0]["pos"]) for c in opens.call_args_list], [old, other, other, old, old])
        self.assertEqual([tuple(data["target"]["pos"]) for op, data in world.calls if op == "window_act"],
                         [other, old, old])
        self.assertEqual(state.count("iron_ingot"), 3)
        self.assertIn(old, memo_for(state).stations("furnace"))
        self.assertEqual(book.active_leases(), [])

    def test_old_furnace_retry_requires_verified_stance_or_expiry_and_is_scoped(self):
        old = (2, 64, 0)
        for wake in ("expiry", "dimension"):
            with self.subTest(wake=wake):
                world = IronWorld(items={}, blocks={old: "furnace"})
                ex, state = world.session()
                book = lease_book_for(state)
                with (
                    patch.object(book, "_clock", return_value=100.0) as clock,
                    patch.object(world, "window_view", side_effect=[
                        ApiError("window_timeout", "windowOpen"), view(output=1),
                    ]) as opens,
                    patch.object(world, "move_to", wraps=world.move_to) as move,
                ):
                    with self.assertRaisesRegex(Replan, "缺石镐"):
                        drive(SmeltIron(count=1), ex, state)
                    clock.return_value = 219.9
                    world.st["pos"] = [-2.5, 64.0, 0.5]
                    with self.assertRaisesRegex(Replan, "缺石镐"):
                        drive(SmeltIron(count=1), ex, state)
                    world.st["pos"] = [0.5, 64.0, 0.5]
                    with self.assertRaisesRegex(Replan, "缺石镐"):
                        drive(SmeltIron(count=1), ex, state)
                    opens.assert_called_once()
                    move.assert_not_called()
                    if wake == "expiry":
                        clock.return_value = 220.0
                    else:
                        world.st["dimension"] = "the_nether"
                    drive(SmeltIron(count=1), ex, state)
                    self.assertEqual(state.count("iron_ingot"), 1)

    def test_loading_uses_another_furnace_or_places_spare_when_old_window_is_deferred(self):
        old, other = (1, 64, 0), (2, 64, 0)
        for spare in (False, True):
            with self.subTest(spare=spare):
                world = IronWorld(items={}, blocks={old: "furnace"}, views=[view(), view(output=1), view()])
                ex, state = world.session()
                read = world.window_view

                def read_other(target, **kwargs):
                    if tuple(target["pos"]) == old:
                        raise ApiError("window_timeout", "windowOpen")
                    return read(target, **kwargs)

                with (
                    patch.object(lease_book_for(state), "_clock", return_value=100.0),
                    patch.object(world, "window_view", side_effect=read_other) as opens,
                ):
                    with self.assertRaisesRegex(Replan, "缺石镐"):
                        drive(SmeltIron(count=1), ex, state)
                    world.items.update(raw_iron=1, coal=1)
                    if spare:
                        world.items["furnace"] = 1
                    else:
                        world.blocks[other] = "furnace"
                    drive(SmeltIron(count=1, async_lease=False), ex, state)
                self.assertEqual(state.count("iron_ingot"), 1)
                self.assertEqual(world.blocks[old], "furnace")
                placed = [tuple(data["pos"]) for op, data in world.calls if op == "place"]
                self.assertEqual(len(placed), int(spare))
                destinations = placed if spare else [other]
                self.assertEqual([tuple(c.args[0]["pos"]) for c in opens.call_args_list],
                                 [old, *destinations * (2 if spare else 3)])
                self.assertEqual([tuple(data["target"]["pos"]) for op, data in world.calls if op == "window_act"],
                                 destinations * 3)

    def test_loading_retries_no_window_then_switches_and_defers_across_runs(self):
        old, other = (1, 64, 0), (2, 64, 0)
        for spare in (False, True):
            with self.subTest(spare=spare):
                world = IronWorld(
                    items={"raw_iron": 1, "coal": 1, "furnace": int(spare)},
                    blocks={old: "furnace"} if spare else {old: "furnace", other: "furnace"},
                    views=[view(), view(output=1), view()] * 2,
                )
                ex, state = world.session()
                book = lease_book_for(state)
                read = world.window_view

                def read_other(target, **kwargs):
                    if tuple(target["pos"]) == old:
                        raise ApiError("no_window", "furnace did not open a GUI")
                    return read(target, **kwargs)

                with (
                    patch.object(book, "_clock", return_value=100.0),
                    patch.object(world, "window_view", side_effect=read_other) as opens,
                ):
                    drive(SmeltIron(count=1, async_lease=False), ex, state)
                    self.assertEqual(state.count("iron_ingot"), 1)
                    self.assertEqual(book.unleased_iron_window_retry_mode(
                        old, block_cell(state.pos), scope=state.world_scope(),
                    ), "deferred")
                    placed = [tuple(data["pos"]) for op, data in world.calls if op == "place"]
                    self.assertEqual(len(placed), int(spare))
                    working = placed[0] if spare else other
                    self.assertEqual([tuple(c.args[0]["pos"]) for c in opens.call_args_list],
                                     [old, old, *([working] * (2 if spare else 3))])

                    world.items.update(raw_iron=1, coal=1)
                    world.views = [view(), view(output=1), view()]
                    opens.reset_mock()
                    drive(SmeltIron(count=1, async_lease=False), ex, state)
                    self.assertEqual([tuple(c.args[0]["pos"]) for c in opens.call_args_list], [working] * 3)
                self.assertEqual(state.count("iron_ingot"), 2)
                self.assertEqual(world.blocks[old], "furnace")

    def test_loading_no_window_does_not_reopen_or_switch_after_leaving_stance(self):
        old, other = (1, 64, 0), (2, 64, 0)
        world = IronWorld(items={"raw_iron": 1, "coal": 1}, blocks={old: "furnace", other: "furnace"})
        ex, state = world.session()
        origin = block_cell(state.pos)
        skill = SmeltIron(count=1, async_lease=False)
        with patch.object(world, "window_view", side_effect=ApiError(
            "no_window", "furnace did not open a GUI",
        )) as opens:
            self.assertFalse(skill.step(ex, state))
            world.st["pos"] = [-0.5, 64.0, 0.5]
            with self.assertRaisesRegex(Replan, "站位"):
                drive(skill, ex, state)
        opens.assert_called_once()
        self.assertEqual(lease_book_for(state).unleased_iron_window_retry_mode(
            old, origin, scope=state.world_scope(),
        ), "normal")
        self.assertEqual(state.count("raw_iron"), 1)

    def test_loading_window_timeout_after_food_lease_release_switches_furnace(self):
        old, other = (1, 64, 0), (2, 64, 0)
        world = IronWorld(items={"raw_iron": 1, "coal": 1}, blocks={old: "furnace", other: "furnace"})
        ex, state = world.session()
        book = lease_book_for(state)
        book.register_lease(old, input_item="beef", expected_output="cooked_beef", count=1)
        # The food lease's furnace is empty; its post-release view fails to open.
        with (
            patch.object(book, "_clock", return_value=100.0),
            patch.object(world, "window_view", side_effect=[
                view(), ApiError("window_timeout", "windowOpen"), view(), view(output=1), view(),
            ]) as opens,
        ):
            drive(SmeltIron(count=1, async_lease=False), ex, state)
            self.assertEqual(book.unleased_iron_window_retry_mode(
                old, block_cell(state.pos), scope=state.world_scope(),
            ), "deferred")
        self.assertIsNone(book.get_lease(old))
        self.assertEqual([tuple(c.args[0]["pos"]) for c in opens.call_args_list], [old, old, *([other] * 3)])
        self.assertEqual(state.count("iron_ingot"), 1)

    def test_old_furnace_probe_propagates_non_open_errors_and_take_timeout(self):
        old, other = (2, 64, 0), (0, 64, 2)

        def transport_timeout(*args, **kwargs):
            raise ApiError("network", "ReadTimeout") from ReadTimeout()

        for error in (
            ApiError("window_timeout", "windowOpen", {"cause": "hurt"}),
            ApiError("no_window", "furnace did not open a GUI", {"cause": "hurt"}),
            ApiError("no_window", "furnace did not open a GUI", {"interrupted_by": "death"}),
            ApiError("no_window", "furnace did not open a GUI", {"cause": "server_changed"}),
            ApiError("timeout", "generic timeout"),
            transport_timeout,
        ):
            with self.subTest(error=error):
                world = IronWorld(items={}, blocks={old: "furnace", other: "furnace"}, views=[view(output=1)])
                ex, state = world.session()
                with patch.object(world, "window_view", side_effect=error) as opens:
                    with self.assertRaisesRegex(Replan, "no_window|window_timeout|timeout|network"):
                        drive(SmeltIron(count=1), ex, state)
                    opens.assert_called_once()
                with patch.object(world, "window_act", side_effect=ApiError("window_timeout", "windowOpen")) as acts:
                    with self.assertRaisesRegex(Replan, "window_timeout"):
                        drive(SmeltIron(count=1), ex, state)
                    acts.assert_called_once()
                    self.assertEqual(tuple(acts.call_args.args[0]["pos"]), old)
                drive(SmeltIron(count=1), ex, state)
                self.assertEqual(state.count("iron_ingot"), 1)

    def test_fake_mining_arrival_skips_route_across_retries_until_dimension_changes(self):
        ore = [9, 64, 0]  # Beyond the short dry approach; exercise the segmented route blacklist.
        world = IronWorld(blocks={tuple(ore): "iron_ore"})
        world.st["dimension"] = "overworld"
        attempts = []

        def stays_put(*args, **kwargs):
            pos = kwargs["pos"]
            attempts.append(list(map(math.floor, pos)))
            return {"pos": pos}

        world.move_to = stays_put
        ex, state = world.session()
        for dimension, times in (("overworld", 1), ("overworld", 1), ("the_nether", 2)):
            world.st["dimension"] = dimension
            with self.assertRaises(EnvBlocked):
                drive(SmeltIron(count=1), ex, state)
            self.assertEqual(attempts, [ore] * times)
        self.assertNotIn("dig", ex.acts)

    def test_material_plan_counts_transformed_log_once(self):
        world = IronWorld(items={"pale_oak_log": 1, "raw_iron": 3, "furnace": 1})
        _, state = world.session()
        expected = (("raw_iron", 3, "consume"), ("pale_oak_log", 1, "consume"))
        self.assertEqual(SmeltIron.material_plan({"count": 3}, state), expected)


class CraftIronGearTests(unittest.TestCase):
    def test_owned_shears_without_iron_does_not_open_crafting_menu(self):
        _, state = GridWorld(items={"shears": 1}).session()

        self.assertTrue(CraftIronGear.blocked(state))
        reason, params = CraftIronGear.menu_entry(state)
        self.assertTrue(reason)
        self.assertNotIn("item", params)

    def test_menu_only_offers_missing_affordable_gear(self):
        world = GridWorld(items={"iron_ingot": 3, "stick": 2, "crafting_table": 1})
        _, state = world.session()

        reason, params = CraftIronGear.menu_entry(state)
        self.assertEqual(reason, "")
        self.assertEqual(set(params["item"].choices), {"iron_pickaxe", "bucket", "iron_sword", "shears"})

        world.items["shears"] = 1
        state.set_inventory(world.inventory())
        reason, params = CraftIronGear.menu_entry(state)
        self.assertEqual(reason, "")
        self.assertEqual(set(params["item"].choices), {"iron_pickaxe", "bucket", "iron_sword"})
        self.assertFalse(CraftIronGear(item="shears").can_start(state))

    def test_registered_and_copper_tool_does_not_replace_explicit_iron_pickaxe(self):
        self.assertIs(REGISTRY["craft_iron_gear"], CraftIronGear)
        world = ScriptedWorld(blocks={(1, 64, 0): "crafting_table"},
                              items={"iron_ingot": 3, "stick": 2, "copper_pickaxe": 1})
        world.queue("find_blocks", {"blocks": [{"pos": [1, 64, 0], "name": "crafting_table"}]})

        def craft(fixture, item, count, **_):
            self.assertEqual((item, count), ("iron_pickaxe", 1))
            fixture.items.update(iron_ingot=0, stick=0, iron_pickaxe=1)
            return {"crafted": item}

        world.queue("craft", craft)
        ex, state = world.session()
        skill = CraftIronGear(item="iron_pickaxe")
        self.assertEqual([step["op"] for step in drive(skill, ex, state)], ["craft"])
        self.assertEqual(state.count("iron_pickaxe"), 1)
        self.assertEqual(skill.verify_done(state, {}), "")
        world.assert_exhausted()

    def test_shield_waits_for_plank_window_or_ready_planks(self):
        world = ScriptedWorld(items={"iron_ingot": 1, "dark_oak_log": 2, "crafting_table": 1})
        world.queue("craft", ApiError("window_timeout", "dark_oak_planks updateSlot timeout"))
        ex, state = world.session()
        shield = CraftIronGear(item="shield")
        self.assertTrue(shield.can_start(state))
        with patch("mcagent.skills.recipes.time") as clock:
            clock.monotonic.return_value = 100.0
            with self.assertRaisesRegex(CraftWindowFault, "dark_oak_planks"):
                drive(shield, ex, state)

            clock.monotonic.return_value = 129.0
            self.assertFalse(shield.can_start(state))
            self.assertRegex(CraftIronGear.blocked(state), r"oak_planks.*2×2 槽位确认故障退避")

            world.items.update(oak_planks=4, birch_planks=2)
            state.set_inventory(world.inventory())
            self.assertTrue(shield.can_start(state))
            self.assertEqual(CraftIronGear.blocked(state), "")

            world.items.update(oak_planks=0, birch_planks=0)
            state.set_inventory(world.inventory())
            clock.monotonic.return_value = 130.0
            self.assertTrue(shield.can_start(state))
            self.assertEqual(CraftIronGear.blocked(state), "")
        self.assertEqual(ex.acts, ["craft"])

    def test_2x2_backoff_blocks_missing_sticks_and_new_table_not_existing_tables(self):
        world = ScriptedWorld(items={"iron_ingot": 3, "oak_planks": 4, "stick": 1, "oak_log": 1})
        world.queue("craft", ApiError("window_timeout", "oak_planks updateSlot timeout"))
        ex, state = world.session()
        pick = CraftIronGear(item="iron_pickaxe")
        bucket = CraftIronGear(item="bucket")
        with patch("mcagent.skills.recipes.time") as clock:
            clock.monotonic.return_value = 100.0
            with self.assertRaises(CraftWindowFault):
                drive(craft_recipe(ex, state, "oak_planks", goal_qty=8), ex)
            self.assertFalse(pick.can_start(state))
            self.assertFalse(bucket.can_start(state))

            memo = memo_for(state)
            memo.record_station("crafting_table", (30, 64, 0))
            memo.record_station("crafting_table", (1, 64, 0), dimension="the_nether")
            self.assertFalse(bucket.can_start(state))
            memo.record_station("crafting_table", (2, 64, 0))
            self.assertTrue(bucket.can_start(state))
            self.assertEqual(CraftIronGear.blocked(state), "")
            self.assertFalse(pick.can_start(state))

            memo.mark_unreachable((2, 64, 0), category="station", error_code="window_timeout")
            self.assertFalse(bucket.can_start(state))
            world.items.update(crafting_table=1, stick=2)
            state.set_inventory(world.inventory())
            self.assertTrue(bucket.can_start(state))
            self.assertTrue(pick.can_start(state))
            self.assertFalse(CraftIronGear(item="shears").can_start(state))

    def test_3x3_backoff_leaves_ready_2x2_gear_selectable(self):
        table = (1, 64, 0)
        world = ScriptedWorld(items={"iron_ingot": 4}, blocks={table: "crafting_table"})

        def timeout_after_debit(fixture, **_):
            fixture.items["iron_ingot"] -= 1
            raise ApiError("window_timeout", "bucket updateSlot timeout")

        world.queue("craft", timeout_after_debit)
        ex, state = world.session()
        with patch("mcagent.skills.recipes.time") as clock:
            clock.monotonic.return_value = 100.0
            with self.assertRaisesRegex(CraftWindowFault, "材料减少"):
                drive(craft_recipe(ex, state, "bucket", table_pos=table), ex)
            self.assertFalse(CraftIronGear(item="bucket").can_start(state))
            self.assertTrue(CraftIronGear(item="shears").can_start(state))
            self.assertEqual(CraftIronGear.blocked(state), "")
            reason, params = CraftIronGear.menu_entry(state)
            self.assertEqual(reason, "")
            self.assertEqual(params["item"].choices, ("shears",))

    def test_missing_ingredients_replan_without_action(self):
        world = ScriptedWorld(items={"iron_ingot": 2, "stick": 2})
        ex, state = world.session()
        skill = CraftIronGear(item="iron_pickaxe")
        self.assertFalse(skill.can_start(state))
        self.assertTrue(CraftIronGear(item="shears").can_start(state))
        with self.assertRaisesRegex(Replan, "缺材料"):
            drive(skill, ex, state)
        self.assertEqual(ex.acts, [])

    def test_missing_table_has_bounded_environment_evidence(self):
        world = ScriptedWorld(items={"iron_ingot": 4})
        world.queue("find_blocks", {"blocks": []}, {"blocks": []})
        ex, state = world.session()
        with self.assertRaises(EnvBlocked) as caught:
            drive(CraftIronGear(item="iron_boots"), ex, state)
        self.assertEqual(caught.exception.missing_predicate, "station_ready:crafting_table")
        self.assertIn("16", caught.exception.searched_volume)
        self.assertEqual(caught.exception.wake_on, "cell_or_inventory_changed")
        self.assertEqual(ex.acts, [])
        self.assertEqual([req["radius"] for op, req in world.calls if op == "find_blocks"], [6, 16])
        world.assert_exhausted()

    def test_false_craft_receipt_without_inventory_evidence_fails(self):
        world = ScriptedWorld(items={"iron_ingot": 2})
        world.queue("craft", {"crafted": "shears"})
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "背包仅增加 0"):
            drive(CraftIronGear(item="shears"), ex, state)
        self.assertEqual(ex.acts, ["craft"])
        world.assert_exhausted()

    def test_existing_product_does_not_spend_materials(self):
        world = ScriptedWorld(items={"iron_boots": 1, "iron_ingot": 4})
        ex, state = world.session()
        self.assertEqual(drive(CraftIronGear(item="iron_boots"), ex, state), [])
        self.assertEqual(CraftIronGear.material_plan({"item": "iron_boots"}, state), ())

    def test_material_plan_resolves_tag_and_shares_exact_iron_amounts(self):
        _, state = ScriptedWorld(items={"iron_ingot": 6, "stick": 2,
                                       "oak_planks": 4, "birch_planks": 2}).session()
        self.assertEqual(CraftIronGear.material_plan({"item": "iron_pickaxe"}, state),
                         (("iron_ingot", 3, "consume"), ("stick", 2, "consume")))
        self.assertEqual(CraftIronGear.material_plan({"item": "iron_boots"}, state),
                         (("iron_ingot", 4, "consume"),))
        self.assertEqual(CraftIronGear.material_plan({"item": "shield"}, state),
                         (("oak_planks", 4, "consume"), ("birch_planks", 2, "consume"),
                          ("iron_ingot", 1, "consume")))

    def test_abort_after_craft_has_no_additional_action(self):
        world = ScriptedWorld(items={"iron_ingot": 2})
        world.queue("craft", {"crafted": "shears"})
        ex, state = world.session()
        skill = CraftIronGear(item="shears")
        self.assertFalse(skill.step(ex, state))
        skill.abort()
        self.assertIsNone(skill._flow)
        self.assertEqual(ex.acts, ["craft"])
        world.assert_exhausted()


class LavaFixture(ScriptedWorld):
    def __init__(self, *, items=None, source=(2, 64, 0), level=0, support=True, scan=True):
        terrain = {(x, 63, 0): "stone" for x in (range(-2, 3) if support else (0,))}
        super().__init__(blocks=terrain, items={"bucket": 1} if items is None else items)
        if source:
            self.blocks[source] = "lava"
        self.source = source
        self.level = level
        self.st["dimension"] = "overworld"
        if scan:
            self.queue("find_blocks", self._find_source)

    def find_blocks(self, types=None, radius=16, limit=20, properties=None, mature=None):
        if types == ["lava", "lava_cauldron"] and properties is None:
            # The fallback sees the same terrain, without consuming a later
            # scripted source-only scan made after the bot reaches a landmark.
            self.calls.append(("find_blocks", dict(types=types, radius=radius, limit=limit, properties=properties)))
            return self._find_source(self, radius=radius, limit=limit)
        return super().find_blocks(types=types, radius=radius, limit=limit, properties=properties, mature=mature)

    @staticmethod
    def _find_source(world, radius, **_):
        source = world.source
        return {"blocks": [{"name": "lava", "pos": list(source)}]
                if source and math.dist(world.st["pos"], source) <= radius else []}

    def get_block(self, pos):
        data = super().get_block(pos)
        if data.get("name") == "lava":
            data["properties"] = {"level": self.level}
        return data


class FillLavaBucketTests(unittest.TestCase):
    def test_missing_ground_flag_waits_only_over_a_confirmed_dry_landing(self):
        from mcagent.skills import iron_lava

        for hazard in (None, "in_lava", "unsupported"):
            with self.subTest(hazard=hazard):
                world = LavaFixture(scan=hazard is None)
                if hazard is None:
                    self._expect_fill(world)
                ex, state = world.session()
                world.st.pop("on_ground")
                world.st["pos"] = [0.5, 65.2, 0.5]
                if hazard == "in_lava":
                    world.st["in_lava"] = True
                if hazard == "unsupported":
                    world.blocks[(0, 63, 0)] = "lava"
                waits = []

                def land(delay):
                    waits.append(delay)
                    world.st.update(pos=[0.5, 64.0, 0.5], on_ground=True)

                with patch.object(iron_lava, "settle_dry_landing",
                                  partial(reach.settle_dry_landing, sleep_fn=land)):
                    if hazard is None:
                        drive(FillLavaBucket(), ex, state)
                    else:
                        with self.assertRaises(Replan):
                            drive(FillLavaBucket(), ex, state)

                self.assertEqual(bool(waits), hazard is None)
                self.assertEqual(ex.acts, ["interact"] if hazard is None else [])
                self.assertEqual(state.count("lava_bucket"), int(hazard is None))
                world.assert_exhausted()

    def test_deep_lava_bucket_checks_current_footing_not_the_approach_lane(self):
        from mcagent.skills.iron_lava import try_fill_mine_lava

        source = (3, -55, 0)
        for condition in ("", "bridge", "gap", "low_hp", "head_lava", "no_blocks"):
            with self.subTest(condition=condition):
                world = LavaFixture(source=source, items={"bucket": 1, "cobblestone": int(condition != "no_blocks")})
                world.st.update(pos=[0.5, -55, 0.5], time_of_day=6000, health=7 if condition == "low_hp" else 20)
                world.blocks.update({(x, y, 0): "stone" for x in range(-1, 5) for y in (-57, -56, -53)})
                if condition == "bridge":
                    world.blocks[(0, -57, 0)] = "lava"
                if condition == "gap":
                    world.blocks.pop((2, -56, 0))
                if condition == "head_lava":
                    world.blocks[(0, -54, 0)] = "lava"
                safe = condition not in ("low_hp", "head_lava")
                if safe:
                    self._expect_fill(world)
                ex, state = world.session()
                drive(try_fill_mine_lava(ex, state, state.st), ex)
                self.assertEqual(ex.acts, ["interact"] if safe else [])
                self.assertEqual(state.count("lava_bucket"), int(safe))
                if safe:
                    memo = memo_for(state)
                    pool, = memo.lava_pools(include_unavailable=True)
                    self.assertEqual((pool.pos, pool.status, pool.successes), (source, "depleted", 1))
                    self.assertEqual(memo.query("lava_source"), [])

    def test_surface_fill_does_not_follow_a_deep_source_from_memo(self):
        world = LavaFixture(source=None)
        ex, state = world.session()
        source = (12, 48, 0)
        memo_for(state).record_seen("lava_source", "lava", source)
        with self.assertRaises(EnvBlocked):
            drive(FillLavaBucket(), ex, state)
        self.assertEqual(ex.acts, [])
        self.assertFalse(memo_for(state).is_blocked(source, category="landmark"))

    def test_deep_fill_walks_a_connected_memo_source_and_retreats_from_uncut_wall(self):
        source = (12, -55, 0)
        for wall in (False, True):
            with self.subTest(wall=wall):
                world = LavaFixture(source=source, scan=False, items={"bucket": 1, "cobblestone": 8})
                world.st.update(pos=[0.5, -55, 0.5], time_of_day=6000)
                world.blocks.update({(x, y, 0): "stone" for x in range(-1, 13) for y in (-57, -56, -53)})
                world.queue("find_blocks", {"blocks": []})
                if wall:
                    world.blocks.update({(4, y, 0): "stone" for y in (-55, -54)})
                else:
                    self._expect_fill(world)
                ex, state = world.session()
                memo_for(state).record_seen("lava_source", "lava", source)
                if wall:
                    with self.assertRaises(EnvBlocked) as caught:
                        drive(FillLavaBucket(), ex, state)
                    self.assertEqual(caught.exception.missing_predicate, "safe_lava_access")
                    self.assertNotIn("dig", ex.acts)
                    self.assertNotIn("interact", ex.acts)
                    self.assertEqual(block_cell(state.pos), (0, -55, 0))
                    self.assertEqual(world.blocks[(4, -55, 0)], "stone")
                    memo = memo_for(state)
                    self.assertTrue(memo.lava_cooling(source))
                    self.assertEqual(memo.query("lava_source"), [])
                    self.assertEqual([cell for pool in memo.lava_pools() for cell in pool.sources], [source])
                else:
                    drive(FillLavaBucket(), ex, state)
                    self.assertEqual(ex.acts[0], "move_to")
                    self.assertEqual(ex.acts[-1], "interact")
                    self.assertEqual(state.count("lava_bucket"), 1)
                    self.assertLess(state.pos[0], source[0])
                world.assert_exhausted()

    def test_registered_fills_observed_source_and_reads_separate_advancement(self):
        self.assertIs(REGISTRY["fill_lava_bucket"], FillLavaBucket)
        world = LavaFixture()

        def collect(fixture, **request):
            self.assertEqual(request["pos"], [2, 64, 0])
            self.assertEqual(request["item"], "bucket")
            fixture.items.update(bucket=0, lava_bucket=1)
            fixture.blocks.pop(fixture.source)
            return {"changed": True}

        world.queue("interact", collect)
        world.queue("advancements", {"ready": True, "advancements": [
            {"id": "minecraft:story/lava_bucket", "status": "completed"},
        ]})
        ex, state = world.session()
        skill = FillLavaBucket()
        result = drive(skill, ex, state)
        self.assertEqual(ex.acts, ["interact"])
        self.assertEqual([step["op"] for step in result], ["interact", "lava_bucket_evidence"])
        self.assertTrue(result[-1]["advancement_confirmed"])
        self.assertEqual(skill.verify_done(state, {}), "")
        # find_blocks omitted properties; a point read confirmed the now-consumed source.
        pool, = memo_for(state).lava_pools(include_unavailable=True)
        self.assertEqual((pool.pos, pool.status, pool.successes), ((2, 64, 0), "depleted", 1))
        self.assertIsNotNone(pool.confirmed_at)
        world.assert_exhausted()

    def test_surface_fill_steps_away_from_remaining_flow_before_handoff(self):
        world = LavaFixture()

        def collect(fixture, **request):
            self.assertEqual(request["pos"], list(fixture.source))
            fixture.items.update(bucket=0, lava_bucket=1)
            fixture.blocks.pop(fixture.source)
            fixture.blocks[1, 63, 0] = "flowing_lava"
            return {"changed": True}

        def retreat(fixture, **keys):
            self.assertTrue(keys["forward"])
            self.assertAlmostEqual(keys["yaw"], math.pi / 2)
            fixture.st["pos"] = [-.5, 64, .5]
            return {"moved": 1.0}

        world.queue("interact", collect)
        world.queue("advancements", {"advancements": []})
        world.queue("control", retreat)
        ex, state = world.session()
        drive(FillLavaBucket(), ex, state)
        self.assertEqual(ex.acts, ["interact", "control"])
        self.assertEqual(state.count("lava_bucket"), 1)
        self.assertEqual(state.pos, [-.5, 64, .5])

    def test_scans_past_flowing_outer_ring(self):
        class RimWorld(LavaFixture):
            @staticmethod
            def _find_source(world, limit, **_):
                blocks = [{"name": "lava", "pos": [x, 62, z], "properties": {"level": "4"}}
                          for x in range(-2, 2) for z in range(-1, 2)]
                blocks.append({"name": "lava", "pos": list(world.source), "properties": {"level": "0"}})
                return {"blocks": blocks[:limit]}

        world = RimWorld(source=(4, 64, 0))
        self._expect_fill(world)
        ex, state = world.session()
        drive(FillLavaBucket(), ex, state)
        self.assertEqual(state.count("lava_bucket"), 1)
        world.assert_exhausted()

    def test_no_bucket_replans_and_owned_product_skips_search(self):
        for items in ({}, {"lava_bucket": 1}):
            with self.subTest(items=items):
                world = ScriptedWorld(items=items)
                ex, state = world.session()
                if items:
                    self.assertEqual(drive(FillLavaBucket(), ex, state), [])
                    self.assertEqual(FillLavaBucket.material_plan({}, state), ())
                else:
                    with self.assertRaisesRegex(Replan, "空桶"):
                        drive(FillLavaBucket(), ex, state)
                self.assertEqual(ex.acts, [])

    def test_no_source_flow_unknown_and_unguarded_flow_are_environment_blocks(self):
        incoming = LavaFixture(support=False)
        incoming.blocks[(-1, 64, 0)] = "lava"
        for fixture, predicate in (
            (LavaFixture(source=None), "lava_source"),
            (LavaFixture(level=4), "lava_source"),
            (LavaFixture(level=None), "lava_source"),
            (incoming, "safe_lava_access"),
        ):
            with self.subTest(level=fixture.level, predicate=predicate):
                ex, state = fixture.session()
                with self.assertRaises(EnvBlocked) as caught:
                    drive(FillLavaBucket(), ex, state)
                self.assertEqual(caught.exception.missing_predicate, predicate)
                self.assertIn("半径 32 格内最多 32", caught.exception.searched_volume)
                self.assertEqual(caught.exception.wake_on, "chunk_moved")
                self.assertEqual(ex.acts, [])
                fixture.assert_exhausted()

    def test_source_is_refreshed_after_approach_and_abort_sends_no_interaction(self):
        for abort in (True, False):
            with self.subTest(abort=abort):
                world = LavaFixture(source=(4, 64, 0))
                ex, state = world.session()
                skill = FillLavaBucket()
                self.assertFalse(skill.step(ex, state))
                self.assertEqual(ex.acts, ["move_to"])
                if abort:
                    skill.abort()
                    self.assertIsNone(skill._flow)
                else:
                    world.level = 1
                    world.queue("find_blocks", {"blocks": []})  # C-1616：源格失效后原岸位复扫一次静止源
                    with self.assertRaises(EnvBlocked) as caught:
                        drive(skill, ex, state)
                    self.assertEqual(caught.exception.missing_predicate, "lava_source")
                self.assertEqual(ex.acts, ["move_to"])
                world.assert_exhausted()

    def test_fills_source_24_blocks_away_at_a_dry_landing(self):
        world = LavaFixture(source=(24, 64, 0))
        world.blocks.update({(x, 63, 0): "stone" for x in range(3, 24)})
        self._expect_fill(world)
        ex, state = world.session()
        drive(FillLavaBucket(), ex, state)
        self.assertEqual(ex.acts, ["move_to", "interact"])
        self.assertEqual(state.count("lava_bucket"), 1)
        world.assert_exhausted()

    def test_two_below_source_has_diagonal_sightline_from_dry_stance(self):
        world = LavaFixture(source=(2, 62, 1))
        self._expect_fill(world)
        ex, state = world.session()
        drive(FillLavaBucket(), ex, state)
        self.assertEqual(ex.acts, ["interact"])
        self.assertEqual(state.count("lava_bucket"), 1)
        world.assert_exhausted()

    def test_prefers_nearby_confirmed_source_and_falls_back_for_stale_or_other_dimension(self):
        source = (2, 62, 1)
        for hint, dimension, scans in (
            (source, "overworld", False),
            ((1, 62, 1), "overworld", True),
            (source, "the_nether", True),
        ):
            with self.subTest(hint=hint, dimension=dimension):
                world = LavaFixture(source=source, scan=scans)
                self._expect_fill(world)
                ex, state = world.session()
                memo_for(state).ingest_find_blocks(
                    {"blocks": [{"name": "lava", "pos": hint, "properties": {"level": "0"}}]},
                    dimension=dimension,
                )

                drive(FillLavaBucket(), ex, state)

                self.assertEqual(ex.acts, ["interact"])
                self.assertEqual(state.count("lava_bucket"), 1)
                self.assertEqual(any(op == "find_blocks" for op, _ in world.calls), scans)
                world.assert_exhausted()

    def test_frozen_ocean_waits_for_departure_then_finds_lava_from_snowy_sand(self):
        class SnowyBeach(LavaFixture):
            def get_block(self, pos):
                block = super().get_block(pos)
                if block["name"] == "snow":
                    block["properties"] = {"layers": 1}
                return block

        world = SnowyBeach(source=(4, 64, 0), scan=False)
        world.st.update(pos=[-16.5, 64, 0.5], time_of_day=6000)
        world.blocks.update({(-17, 63, 0): "ice", (-17, 62, 0): "water",
                             (0, 63, 0): "sand", (0, 64, 0): "snow", (3, 63, 0): "stone",
                             (1, 63, 1): "stone"})  # Verified lateral retreat from the working bank.
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_seen("lava_source", "lava", world.source)
        with self.assertRaises(EnvBlocked) as paused:
            drive(FillLavaBucket(), ex, state)
        self.assertEqual(paused.exception.wake_on, "chunk_moved")
        self.assertEqual(ex.acts, [])
        self.assertFalse(memo.is_blocked(world.source, category="landmark"))

        # The ocean departure skill leaves the player on the beach in another chunk.
        world.st["pos"] = [0.5, 64, 0.5]
        self._expect_fill(world)
        drive(FillLavaBucket(), ex, state)
        self.assertEqual(ex.acts, ["move_to", "interact"])
        self.assertEqual(block_cell(state.pos), (1, 64, 0))
        self.assertEqual(state.count("lava_bucket"), 1)
        world.assert_exhausted()

    def test_nearby_cave_memo_is_checked_before_scanning_for_lava(self):
        source = (1, 32, 1)
        for stale in (False, True):
            with self.subTest(stale=stale):
                world = LavaFixture(source=source, scan=False)
                world.st.update(pos=[0.5, 34, 0.5], time_of_day=6000)
                world.blocks.update({(0, 33, 0): "stone", (0, 37, 0): "stone", (-1, 33, 0): "stone"})
                ex, state = world.session()
                memo_for(state).record_seen("lava_source", "lava", source)
                if stale:
                    world.blocks.pop(source)
                    world.source = (2, 34, 0)
                    world.blocks[world.source] = "lava"
                    world.queue("find_blocks", world._find_source)
                self._expect_fill(world)

                drive(FillLavaBucket(), ex, state)

                self.assertEqual(ex.acts, ["interact"])
                self.assertEqual(state.count("lava_bucket"), 1)
                self.assertEqual(any(op == "find_blocks" for op, _ in world.calls), stale)
                world.assert_exhausted()

    def test_steps_down_one_block_to_diagonal_stance_with_uphill_retreat(self):
        world = LavaFixture(source=(3, 62, 1))
        world.blocks = {(0, 63, 0): "stone", (1, 62, 0): "stone", world.source: "lava"}
        self._expect_fill(world)
        ex, state = world.session()
        drive(FillLavaBucket(), ex, state)
        self.assertEqual(ex.acts, ["move_to", "interact"])
        self.assertEqual(block_cell(state.pos), (1, 63, 0))
        world.assert_exhausted()

    def test_four_below_requires_two_dry_steps_before_filling(self):
        for bank in ("stone", "lava"):
            with self.subTest(bank=bank):
                world = LavaFixture(source=(4, 63, 1))
                world.st["pos"] = [0.5, 67.0, 0.5]
                world.blocks = {(0, 66, 0): "stone", (1, 65, 0): bank,
                                (2, 64, 0): "stone", world.source: "lava"}
                ex, state = world.session()
                if bank == "lava":
                    with self.assertRaises(EnvBlocked) as caught:
                        drive(FillLavaBucket(), ex, state)
                    self.assertEqual(caught.exception.missing_predicate, "safe_lava_access")
                    self.assertEqual(ex.acts, [])
                else:
                    self._expect_fill(world)
                    steps = drive(FillLavaBucket(), ex, state)
                    self.assertEqual([block_cell(s["pos"]) for s in steps if s["op"] == "move_to"],
                                     [(1, 66, 0), (2, 65, 0)])
                    self.assertEqual(state.count("lava_bucket"), 1)
                world.assert_exhausted()

    def test_lava_landmark_approach_rescans_and_skips_cooled_anchors(self):
        for cooling in (False, True):
            with self.subTest(cooling=cooling):
                world = LavaFixture(source=None)
                anchor = (40, 64, 0)
                world.blocks.update({(x, 63, 0): "stone" for x in range(3, 42)})
                ex, state = world.session()
                memo = memo_for(state)
                memo.record_landmark("lava", anchor)
                if cooling:
                    memo.mark_unreachable(anchor, category="landmark")
                    with self.assertRaises(EnvBlocked) as caught:
                        drive(FillLavaBucket(), ex, state)
                    self.assertEqual(caught.exception.missing_predicate, "lava_source")
                    self.assertEqual(ex.acts, [])
                else:
                    world.source = (39, 64, 1)  # The old anchor itself no longer contains a source.
                    world.blocks[world.source] = "lava"

                    def rescan(w, **_):
                        self.assertGreater(w.st["pos"][0], 36)
                        return {"blocks": [{"name": "lava", "pos": list(w.source)}]}

                    world.queue("find_blocks", rescan)
                    self._expect_fill(world)
                    drive(FillLavaBucket(), ex, state)
                    self.assertEqual(ex.acts, ["move_to", "move_to", "interact"])
                    self.assertEqual(state.count("lava_bucket"), 1)
                world.assert_exhausted()

    def test_underground_does_not_cool_off_level_lava_anchors(self):
        for anchor, category in (((18, 64, 0), "surface_lava"), ((18, 41, 0), "lava_source")):
            with self.subTest(category=category):
                world = LavaFixture(source=None)
                world.st["pos"] = [0.5, 25, 0.5]
                world.blocks = {(0, 24, 0): "stone", (0, 27, 0): "stone"}
                ex, state = world.session()
                remember_underground(state)
                memo = memo_for(state)
                if category == "lava_source":
                    memo.ingest_find_blocks(
                        {"blocks": [{"name": "lava", "pos": anchor, "properties": {"level": "0"}}]})
                else:
                    memo.record_landmark(category, anchor)

                with self.assertRaises(EnvBlocked) as caught:
                    drive(FillLavaBucket(), ex, state)
                expected = "surface_lava_exit_ready" if category == "surface_lava" else "lava_source"
                self.assertEqual(caught.exception.missing_predicate, expected)
                self.assertFalse(memo.is_blocked(anchor, category="landmark"))
                self.assertEqual(ex.acts, [])
                world.assert_exhausted()

    def test_recorded_deep_mine_does_not_return_to_surface_for_lava(self):
        from mcagent.skills.surface_return import ReturnToSurface

        for route_kind in ("shaft", "trail"):
            with self.subTest(route_kind=route_kind):
                world = LavaFixture(source=(149, 65, 0))
                depth = 45 if route_kind == "shaft" else 126
                bottom = (-depth, 70 - depth, 0)
                world.st["pos"] = [bottom[0] + 0.5, bottom[1], 0.5]
                world.blocks[(bottom[0], bottom[1] - 1, 0)] = "stone"
                ex, state = world.session()
                memo = memo_for(state)
                memo.record_landmark("surface_lava", world.source)
                if route_kind == "shaft":
                    memo.set_mine_shaft((0, 70, 0), lowest_pos=bottom, heading=(-1, 0))
                else:
                    trail = [(x + 0.5, 70 + x, 0.5) for x in range(0, -depth - 1, -1)]
                    record_mine_trail(state, trail, scope=state.world_scope(), surface_entry=True)
                self.assertTrue(is_underground(state))

                with patch.object(ReturnToSurface, "run", side_effect=AssertionError("unexpected surface return")):
                    with self.assertRaises(EnvBlocked) as caught:
                        drive(FillLavaBucket(), ex, state)
                self.assertEqual(caught.exception.missing_predicate, "surface_lava_exit_ready")
                self.assertEqual(caught.exception.wake_on, "chunk_moved")
                self.assertEqual(ex.acts, [])
                self.assertFalse(memo.is_blocked(world.source, category="landmark"))
                world.assert_exhausted()

    def test_night_rejects_distant_memo_sources_but_allows_nearby_source(self):
        for local in (False, True):
            with self.subTest(local=local):
                world = LavaFixture(source=(2 if local else 18, 50, 0), scan=False)
                world.st.update(pos=[0.5, 50, 0.5], time_of_day=15000)
                world.blocks.update({(x, 49, 0): "stone" for x in range(-2, 19)})
                ex, state = world.session()
                remember_underground(state)
                memo = memo_for(state)
                memo.record_landmark("surface_lava", (40, 65, 0))
                memo.ingest_find_blocks(
                    {"blocks": [{"name": "lava", "pos": world.source, "properties": {"level": "0"}}]})

                if local:
                    self._expect_fill(world)
                    self.assertEqual(FillLavaBucket.blocked(state), "")
                    drive(FillLavaBucket(), ex, state)
                    self.assertEqual(state.count("lava_bucket"), 1)
                    self.assertEqual(ex.acts, ["interact"])
                    self.assertFalse(any(op == "find_blocks" for op, _ in world.calls))
                else:
                    self.assertIn("夜间", FillLavaBucket.blocked(state))
                    with self.assertRaises(EnvBlocked) as caught:
                        drive(FillLavaBucket(), ex, state)
                    self.assertEqual(caught.exception.missing_predicate, "surface_lava_exit_ready")
                    self.assertEqual(caught.exception.wake_on, "day")
                    self.assertEqual(ex.acts, [])
                world.assert_exhausted()

    def test_underground_same_level_source_stops_short_of_lava(self):
        world = LavaFixture(source=(18, 50, 0), scan=False)
        world.st["pos"] = [0.5, 50, 0.5]
        world.blocks.update({(x, 49, 0): "stone" for x in range(19)})
        world.queue("find_blocks", {"blocks": []})
        self._expect_fill(world)
        ex, state = world.session()
        remember_underground(state)
        memo_for(state).ingest_find_blocks(
            {"blocks": [{"name": "lava", "pos": world.source, "properties": {"level": "0"}}]})

        drive(FillLavaBucket(), ex, state)

        self.assertEqual(state.count("lava_bucket"), 1)
        self.assertEqual(block_cell(state.pos), (16, 50, 0))
        landings = [block_cell(args["pos"]) for op, args in world.calls if op == "move_to"]
        self.assertEqual(landings, [(x, 50, 0) for x in range(1, 17)])
        world.assert_exhausted()

    def test_lava_landmark_finds_dry_valley_bank_below_current_height_band(self):
        world = LavaFixture(source=(18, 64, 0))
        world.st["pos"] = [0.5, 83, 0.5]
        world.blocks = {(0, 82, 0): "stone", world.source: "lava"}
        world.blocks.update({(x, 63, 0): "stone" for x in range(14, 22)})
        world.queue("find_blocks", world._find_source)
        self._expect_fill(world)
        ex, state = world.session()
        memo_for(state).record_landmark("surface_lava", world.source)

        steps = drive(FillLavaBucket(), ex, state)

        landing = block_cell(next(step["pos"] for step in steps if step["op"] == "move_to"))
        self.assertEqual(landing[1], 64)
        self.assertNotEqual(landing, world.source)
        self.assertEqual(state.count("lava_bucket"), 1)
        world.assert_exhausted()

    def test_surface_nav_does_not_use_anchor_height_for_deep_buried_structures(self):
        target = (18, 64, 0)
        world = LavaFixture(source=None, scan=False)
        world.st["pos"] = [0.5, 83, 0.5]
        world.blocks = {(0, 82, 0): "stone", (18, 63, 0): "stone"}
        ex, state = world.session()

        with self.assertRaises(LandmarkRouteBlocked):
            drive(walk_to_landmark_anchor(ex, state, state.st, target, label="trial_chambers", surface=True), ex)
        self.assertTrue(memo_for(state).is_blocked(target, category="landmark"))
        self.assertEqual(ex.acts, [])

    def test_blocked_lava_landmark_tries_the_next_anchor(self):
        first, second = (14, 64, 0), (0, 64, 38)
        for second_reachable in (True, False):
            with self.subTest(second_reachable=second_reachable):
                world = LavaFixture(source=second if second_reachable else None)
                ex, state = world.session()
                memo = memo_for(state)
                memo.record_landmark("surface_lava", first)
                memo.record_landmark("surface_lava", second)
                if second_reachable:
                    world.blocks.update({(0, 63, z): "stone" for z in range(1, 39)})
                    world.queue("find_blocks", world._find_source)
                    self._expect_fill(world)
                    drive(FillLavaBucket(), ex, state)
                    self.assertEqual(state.count("lava_bucket"), 1)
                    self.assertFalse(memo.is_blocked(second, category="landmark"))
                else:
                    with self.assertRaises(LandmarkRouteBlocked):
                        drive(FillLavaBucket(), ex, state)
                    self.assertTrue(memo.is_blocked(second, category="landmark"))
                self.assertTrue(memo.is_blocked(first, category="landmark"))
                world.assert_exhausted()

    def test_visits_lava_landmark_beyond_old_range_and_height_limits(self):
        world = LavaFixture(source=(75, 63, 0), level="0")
        world.st["pos"] = [0.5, 72.0, 0.5]
        world.blocks = (
            {(x, 71 if x < 20 else 68 if x < 45 else 65 if x < 65 else 63, 0): "stone"
             for x in range(-1, 80)}
            | {world.source: "lava"}
        )
        ex, state = world.session()
        memo_for(state).record_landmark("surface_lava", world.source)
        world.queue("find_blocks", world._find_source)
        self._expect_fill(world)

        drive(FillLavaBucket(), ex, state)

        self.assertEqual(state.count("lava_bucket"), 1)
        self.assertLessEqual(math.dist(state.pos, world.source), 5)
        self.assertNotEqual(block_cell(state.pos), world.source)
        pool, = memo_for(state).lava_pools(include_unavailable=True)
        self.assertEqual((pool.pos, pool.status), (world.source, "depleted"))
        world.assert_exhausted()

    def test_prefers_remembered_source_over_closer_generic_lava_landmark(self):
        world = LavaFixture(source=(48, 63, 0))
        world.blocks.update({(x, 63, 0): "stone" for x in range(3, 50) if x != 48})
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_landmark("surface_lava", (33, 64, 0))
        memo.ingest_find_blocks(
            {"blocks": [{"name": "lava", "pos": world.source, "properties": {"level": "0"}}]})

        def rescan(w, **request):
            self.assertLessEqual(math.dist(w.st["pos"], w.source), 5)
            return w._find_source(w, **request)

        world.queue("find_blocks", rescan)
        self._expect_fill(world)
        drive(FillLavaBucket(), ex, state)
        self.assertEqual(state.count("lava_bucket"), 1)
        world.assert_exhausted()

    def _expect_fill(self, world):
        def collect(w, pos, **_):
            self.assertEqual(tuple(pos), w.source)
            self.assertEqual(w.blocks.pop(w.source), "lava")
            w.items.update(bucket=0, lava_bucket=1)
            return {"changed": True}

        world.queue("interact", collect)
        world.queue("advancements", {"ready": True, "advancements": []})

    def test_receipt_without_new_lava_bucket_fails(self):
        # C-1616：装桶回执没换来岩浆桶时只冷却这一格、在原岸位复扫其他静止源（level=0），都没有才报缺岩浆源
        world = LavaFixture()
        world.queue("interact", {"changed": True}, {"changed": True})
        world.queue("find_blocks", {"blocks": []})
        ex, state = world.session()
        self.assertEqual(FillLavaBucket.material_plan({}, state), (("bucket", 1, "borrow"),))
        with self.assertRaises(EnvBlocked) as blocked:
            drive(FillLavaBucket(), ex, state)
        self.assertEqual(blocked.exception.missing_predicate, "lava_source")
        self.assertEqual(ex.acts, ["interact", "interact"])
        self.assertEqual(state.count("lava_bucket"), 0)
        world.assert_exhausted()

    def test_filled_bucket_can_be_verified_before_advancement_arrives(self):
        world = LavaFixture(level="0")

        def collect(fixture, **_):
            fixture.items.update(bucket=0, lava_bucket=1)
            return {}

        world.queue("interact", collect)
        world.queue("advancements", {"ready": True, "advancements": []})
        ex, state = world.session()
        steps = drive(FillLavaBucket(), ex, state)
        self.assertTrue(steps[-1]["inventory_confirmed"])
        self.assertFalse(steps[-1]["advancement_confirmed"])
        world.assert_exhausted()

    def test_lava_cauldron_overhang_raycast_and_cannot_interact(self):
        overhang = LavaFixture(source=(2, 63, 0))
        overhang.blocks[(2, 64, 0)] = "stone"
        ex, state = overhang.session()
        with self.assertRaises(EnvBlocked) as blocked:
            drive(FillLavaBucket(), ex, state)
        self.assertEqual(blocked.exception.missing_predicate, "safe_lava_access")
        overhang.assert_exhausted()

        cauldron_world = ScriptedWorld(
            blocks={(x, 63, 0): "stone" for x in range(-2, 3)} | {(2, 64, 0): "lava_cauldron"},
            items={"bucket": 1},
        )
        cauldron_world.st["dimension"] = "overworld"
        cauldron_world.queue("find_blocks", {"blocks": [{"name": "lava_cauldron", "pos": [2, 64, 0]}]})

        def take_cauldron(w, **req):
            self.assertEqual(req["pos"], [2, 64, 0])
            w.blocks[(2, 64, 0)] = "cauldron"
            w.items.update(bucket=0, lava_bucket=1)
            return {"block": "lava_cauldron", "changed": True, "gained": {"lava_bucket": 1}}

        cauldron_world.queue("interact", take_cauldron)
        cauldron_world.queue("advancements", {"ready": True, "advancements": []})
        ex2, state2 = cauldron_world.session()
        drive(FillLavaBucket(), ex2, state2)
        self.assertEqual(state2.count("lava_bucket"), 1)
        cauldron_world.assert_exhausted()

        # C-1616：服务端拒绝交互（cannot_interact）只冷却这一格并复扫其他静止源，都没有才报缺岩浆源
        reject_world = LavaFixture()
        reject_world.queue("interact", *(ApiError("cannot_interact", "hit solid block") for _ in range(2)))
        reject_world.queue("find_blocks", {"blocks": []})
        ex3, state3 = reject_world.session()
        with self.assertRaises(EnvBlocked) as rejected:
            drive(FillLavaBucket(), ex3, state3)
        self.assertEqual(rejected.exception.missing_predicate, "lava_source")
        self.assertEqual(state3.count("lava_bucket"), 0)
        reject_world.assert_exhausted()


if __name__ == "__main__":
    unittest.main()
