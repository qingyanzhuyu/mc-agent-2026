"""离线回归单测：放宽版夜间挖洞封口避难（NightShelter）、夜间策略门控与高 RTT 提速优化。"""
from __future__ import annotations

import math
import time
import unittest
from contextlib import closing
from itertools import islice
from typing import Any
from unittest.mock import Mock, patch

from requests import ReadTimeout

from mcagent.client import ApiError
from mcagent.loop.engine import LoopConfig, MainLoop, _roadside_structure_blocks
from mcagent.loop.policy import CampaignPlanner, PlanDecision, RulePlanner, _armor_points_of, _night_shelter_reason
from mcagent.loop.subgoals import effective_armor_points, ominous_ready
from mcagent.runtime import EnvBlocked, Executor, Replan, RuntimeConfig, Safety, State, _EarlyMoveStall
from mcagent.skills import REGISTRY, contract_errors
from mcagent.skills import base as skill_base
from mcagent.skills.copper_mining import _safe_at_stance
from mcagent.skills.field import scan_blocks
from mcagent.skills.iron_gear import copper_work_safe
from mcagent.skills.night_shelter import (
    SHELTER_DAWN_TICK, NightShelter, NightShelterLandingBlocked, NightShelterSiteBlocked,
    _bury_full, _is_solid_excavation_site, _probe_shelter,
    can_dig_night_shelter, is_night_shelter_window, safe_for_night_work,
)
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.shelter_work import shelter_work_candidates
from mcagent.skills.spawn_shelter import shelter_blueprint
from mcagent.skills.strider_track import verify_overworld_lava_track
from mcagent.skills.survival_camp import _bed_craft_blocker
from mcagent.skills.t4_strider_and_trident import _scan_track_grid
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for, reset_all_world_memos
from tests.test_d0_core import FakeResponse, FakeSession
from tests.test_spawn_shelter_exit import _ExitWorld


class _ShelterGridWorld(GridWorld):
    """支持时间推进、get_blocks_batch 计数与下挖自动落地的离线世界夹具。"""

    def __init__(
        self,
        *,
        blocks: dict[tuple[int, int, int], str],
        pos: tuple[float, float, float] = (0.5, 64.0, 0.5),
        items: dict[str, int] | None = None,
        tod_seq: list[int] | None = None,
    ) -> None:
        super().__init__(blocks=blocks, pos=pos, items=items or {})
        self.st["dimension"] = "overworld"
        self.st["is_day"] = False
        self.st["time_of_day"] = (tod_seq[0] if tod_seq else 18000)
        self._tod_seq = list(tod_seq or [18000, 18200, 23600])
        self._tod_idx = 0
        self.batch_calls: int = 0
        self.batch_total_cells: int = 0
        self.hostiles: list[dict[str, Any]] = []

    def status(self, timeout: float = 10) -> dict:
        if self._tod_idx < len(self._tod_seq):
            tod = self._tod_seq[self._tod_idx]
            self._tod_idx += 1
        else:
            tod = self._tod_seq[-1]
        self.st["time_of_day"] = tod
        self.st["is_day"] = tod % 24000 < 12000
        return super().status(timeout=timeout)

    def set_dawn(self, tod: int, *mobs: tuple[str, float]) -> None:
        self._tod_seq = [tod]
        self._tod_idx = 0
        self.hostiles = [
            {"id": i, "name": name, "dist": abs(dx), "pos": [self.st["pos"][0] + dx, 64.0, 0.5]}
            for i, (name, dx) in enumerate(mobs, 1)
        ]
        self.st["nearest_hostile"] = (
            {k: self.hostiles[0][k] for k in ("id", "name", "dist")} if self.hostiles else None
        )

    def get_entities(self, radius=32, types=None) -> dict:
        return {"entities": [
            mob for mob in self.hostiles
            if mob["dist"] <= radius and (not types or "hostile" in types or mob["name"] in types)
        ]}

    def find_blocks(self, types, radius=16, limit=20) -> dict:
        if not 1 <= limit <= 500:
            raise ApiError("bad_args", "limit must be between 1 and 500")
        hits = []
        for cell, name in self.blocks.items():
            if name in types:
                dist = math.dist(self.st["pos"], tuple(axis + 0.5 for axis in cell))
                if dist <= radius:
                    hits.append({"name": name, "pos": cell, "dist": dist})
        return {"blocks": sorted(hits, key=lambda hit: hit["dist"])[:limit]}

    def equip(self, item, slot="hand", *, stop_on=None) -> dict:
        res = super().equip(item, slot, stop_on=stop_on)
        self.st["offhand" if slot == "off-hand" else "held"] = {"name": item}
        return res

    def inventory(self, timeout: float = 10) -> dict:
        # C-1618 起避难所挖硬方块会点名最省的镐并核对 /inventory 的 held；把 equip 后手上的镐如实回报
        inv = super().inventory(timeout)
        held = ((self.st.get("held") or {}).get("name") or "").removeprefix("minecraft:")
        if held and "held" not in inv:
            inv["held"] = next((dict(row) for row in inv["items"] if row["name"] == held), {"name": held})
        return inv

    def get_block(self, pos, *, use_cache=True) -> dict:
        return super().get_block(pos)

    def get_blocks_batch(self, positions, *, max_workers: int = 8, use_cache: bool = True) -> dict:
        self.batch_calls += 1
        pos_list = list(positions)
        self.batch_total_cells += len(pos_list)
        out = {}
        for p in pos_list:
            key = (int(p[0]), int(p[1]), int(p[2]))
            out[key] = self.get_block(list(key))
        return out

    def dig(self, pos, collect: bool = True, *, tool=None, stop_on=None) -> dict:
        cell = (int(pos[0]), int(pos[1]), int(pos[2]))
        old_name = self.blocks.get(cell, "air")
        res = super().dig(pos, collect=collect, stop_on=stop_on)
        drop = {
            "grass_block": "dirt", "stone": "cobblestone", "deepslate": "cobbled_deepslate", "coal_ore": "coal",
            "iron_ore": "raw_iron",
        }.get(old_name)
        if collect and drop:
            self.items[old_name] -= 1
            self.items[drop] = self.items.get(drop, 0) + 1
        # 模拟脚下挖空后自然落入坑内
        px, py, pz = self.st["pos"]
        if cell == (int(px // 1), int(py // 1) - 1, int(pz // 1)):
            self.st["pos"] = [px, py - 1.0, pz]
        return res


class _SnowShelterWorld(_ShelterGridWorld):
    def __init__(self, *, layers: int, snow_diggable: bool = True, **kwargs) -> None:
        super().__init__(**kwargs)
        self.layers = layers
        self.snow_diggable = snow_diggable

    def get_block(self, pos, *, use_cache=True) -> dict:
        block = super().get_block(pos, use_cache=use_cache)
        if block["name"] == "snow":
            block.update(properties={"layers": self.layers}, diggable=self.snow_diggable)
        return block


class _MangroveShelterWorld(_ShelterGridWorld):
    """Report the 14/16-block mud collision height; roots and stone stand at full height."""

    def __init__(self, *, soil="mud", bottom="stone", surface_y=63, miss_first_drop=False):
        super().__init__(
            blocks={(x, y + surface_y - 64, z): soil if y >= 61 else name
                    for (x, y, z), name in _flat_terrain().items()},
            pos=(0.5, surface_y - 0.125 if soil == "mud" else surface_y, 0.5),
            tod_seq=[18000],
        )
        self.blocks[0, surface_y - 4, 0] = bottom
        self.miss_first_drop = miss_first_drop

    def dig(self, pos, collect=True, *, stop_on=None):
        px, py, pz = self.st["pos"]
        x, y, z = pos
        below = (x, y - 1, z)
        underfoot = (x, z) == (math.floor(px), math.floor(pz)) and (
            py == y + (0.875 if self.blocks.get(tuple(pos)) == "mud" else 1)
        )
        result = super().dig(pos, collect=collect and not (
            self.miss_first_drop and not self.calls
        ), stop_on=stop_on)
        if underfoot:
            self.st["pos"] = [px, y - (0.125 if self.blocks.get(below) == "mud" else 0), pz]
        return result

    def move_to(self, *args, **kwargs):
        result = super().move_to(*args, **kwargs)
        x, y, z = self.st["pos"]
        if y.is_integer() and self.blocks.get((math.floor(x), int(y) - 1, math.floor(z))) == "mud":
            self.st["pos"][1] -= 0.125
        return {**result, "pos": self.st["pos"].copy()}


class _FirstShelterDropWorld(_ShelterGridWorld):
    """The first grass block drops dirt at the rim, not into inventory."""

    def __init__(self, *, offset=1.5, hurt_on_pickup=False, empty_item_scans=0):
        super().__init__(blocks=_flat_terrain(), tod_seq=[18000] * 20 + [23600])
        self.drop = {"id": 17, "type": "item", "name": "item", "item": "dirtx1",
                     "pos": [0.5 + offset, 64.0, 0.5]}
        self.drop_visible = False
        self.empty_item_scans = empty_item_scans
        self.hurt_on_pickup = hurt_on_pickup
        self.pickup_moves = []

    def dig(self, pos, collect=True, *, stop_on=None):
        if not self.calls and pos == [0, 63, 0]:
            self.drop_visible = True
            return {**super().dig(pos, collect=False, stop_on=stop_on), "gained": {}}
        return super().dig(pos, collect=collect, stop_on=stop_on)

    def get_entities(self, radius=32, types=None):
        if types and "item" in types and self.drop_visible:
            if self.empty_item_scans:
                self.empty_item_scans -= 1
                return {"entities": []}
            return {"entities": [self.drop] if math.dist(self.drop["pos"], self.st["pos"]) <= radius else []}
        return super().get_entities(radius, types)

    def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None):
        if self.drop_visible and entity_id == self.drop["id"]:
            self.pickup_moves.append(entity_id)
            result = super().move_to(pos=self.drop["pos"], rng=rng, timeout=timeout, stop_on=stop_on)
            if self.hurt_on_pickup:
                self.st["health"] -= 3
                return {**result, "interrupted_by": "hurt"}
            self.drop_visible = False
            self.items["dirt"] = 1
            return result
        return super().move_to(x, z, y, entity_id, rng, pos, timeout, stop_on=stop_on)


class _SecondShelterDropWorld(_ShelterGridWorld):
    def dig(self, pos, collect=True, *, stop_on=None):
        if tuple(pos) in ((0, 63, 0), (0, 62, 0)):
            return {**super().dig(pos, collect=False, stop_on=stop_on), "gained": {}}
        return super().dig(pos, collect=collect, stop_on=stop_on)

    def craft(self, item, count=1, *, stop_on=None):
        self.calls.append(("craft", {"item": item, "count": count}))
        if item != "dark_oak_planks" or count != 1:
            raise ApiError("no_recipe", "夹具只支持一批深色橡木板")
        self._need("dark_oak_log")
        self.items["dark_oak_log"] -= 1
        self.items[item] = self.items.get(item, 0) + 4
        return {"crafted": item, "gained": 4, "used_table": False}


class _CapPlacementWorld(_ShelterGridWorld):
    def __init__(self, *, first: str, items: dict[str, int]):
        super().__init__(blocks=_flat_terrain(), items=items, tod_seq=[18000, 18000, 23600])
        self.first = first
        self.cap = (0, 63, 0)
        self.cap_calls = 0
        self.failed_block_reads = []
        self.awaiting_read = False
        self.first_pos = None

    def get_block(self, pos, *, use_cache=True) -> dict:
        if tuple(pos) == self.cap and self.awaiting_read:
            self.failed_block_reads.append(use_cache)
            self.awaiting_read = False
            if use_cache:
                return {"name": "air"}  # stale pre-placement observation
        return super().get_block(pos)

    def place(self, item, pos=None, *, stop_on=None) -> dict:
        if tuple(pos) != self.cap:
            return super().place(item, pos, stop_on=stop_on)
        self.cap_calls += 1
        if self.cap_calls == 1:
            self.first_pos = tuple(self.st["pos"])
            if self.first == "landed":
                super().place(item, pos, stop_on=stop_on)
            else:
                self.calls.append(("place", {"item": item, "pos": list(pos)}))
            self.awaiting_read = True
            raise ApiError("place_failed", "blockUpdate did not fire within timeout of 5000ms")
        if self.first == "blocked" or (self.first == "shift" and tuple(self.st["pos"]) == self.first_pos):
            self.calls.append(("place", {"item": item, "pos": list(pos)}))
            raise ApiError("place_failed", "still blocked")
        return super().place(item, pos, stop_on=stop_on)


class _StalledStairShelterWorld(_ShelterGridWorld):
    """第一阶寻路失败后落回坑底；只有垫高才可在同一高度迈上台阶。"""

    def __init__(self, *, shallow: bool, error: str) -> None:
        blocks = _flat_terrain(y3_block="stone" if shallow else "dirt")
        blocks[(0, 65, 0)] = blocks[(1, 65, 0)] = "dirt"
        for dx, dz in ((-1, 0), (0, 1), (0, -1)):
            blocks[(dx, 65, dz)] = "bedrock"
        self.pit_y = 62 if shallow else 61
        self.error = error
        self.attempted_step = False
        super().__init__(blocks=blocks, tod_seq=[18000, 18000, 18000, 18000, 23600])

    def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None) -> dict:
        if pos == [1.5, self.pit_y + 1, 0.5]:
            if any(c in self.blocks for c in ((0, 65, 0), (1, 65, 0))):
                raise AssertionError("第一阶起跳前未清顶")
            if self.st["pos"][1] < self.pit_y + 1:
                self.attempted_step = True
                if self.error == "stalled_early":
                    self.st.update(pos=[0.7, self.pit_y + 0.4, 0.5], on_ground=False)
                    raise _EarlyMoveStall({"pos": self.st["pos"], "cause": "stop"})
                raise ApiError(self.error, "step rejected")
            if (0, self.pit_y, 0) not in self.blocks:
                raise AssertionError("未垫高到台阶同一高度")
        return super().move_to(x, z, y, entity_id, rng, pos, timeout, stop_on=stop_on)

    def status(self, timeout: float = 10) -> dict:
        st = super().status(timeout=timeout)
        if not st["on_ground"]:
            self.st.update(pos=[0.7, self.pit_y, 0.5], on_ground=True)
        return st

    def place(self, item, pos=None, *, stop_on=None) -> dict:
        if pos == [0, self.pit_y, 0] and self.st.get("jumping"):
            if self.st["pos"][1] != self.pit_y or not self.st["on_ground"]:
                raise AssertionError("尚未落回坑底即尝试垫高")
            self._need(item)
            self.st["pos"][1] += 1
        return super().place(item, pos, stop_on=stop_on)


def _flat_terrain(*, y3_block: str = "dirt", radius: int = 5) -> dict[tuple[int, int, int], str]:
    blocks: dict[tuple[int, int, int], str] = {}
    for x in range(-radius, radius + 1):
        for z in range(-radius, radius + 1):
            blocks[(x, 63, z)] = "grass_block"
            blocks[(x, 62, z)] = "dirt"
            blocks[(x, 61, z)] = y3_block
            blocks[(x, 60, z)] = "stone"
            blocks[(x, 59, z)] = "stone"
    return blocks


def _coastal_tip_terrain(shelter_y: int) -> dict[tuple[int, int, int], str]:
    blocks = {(x + 9, y + shelter_y - 64, z): name for (x, y, z), name in _flat_terrain().items()}
    blocks.update({
        (0, 62, 0): "grass_block", (0, 61, 0): "dirt",
        (0, 60, 0): "dirt", (0, 59, 0): "stone",
        (-1, 62, 0): "water", (0, 62, -1): "water", (0, 62, 1): "seagrass",
        (1, 62, 0): "bedrock", (2, 62, 0): "bedrock", (3, min(63, shelter_y - 1), 0): "bedrock",
    })
    # The first dry site at x=4 still has a buried wall on the shoreward side.
    for depth in (2, 3):
        blocks.setdefault((3, shelter_y - depth, 0), "dirt")
    return blocks


class _FragilePickShelterWorld(_ShelterGridWorld):
    """第一块石头挖完后所持镐损坏；dig 仍回报本次使用的镐。"""

    def __init__(self, blocks, *, pickaxes: int, pick="wooden_pickaxe"):
        super().__init__(blocks=blocks, items={"dirt": 4, pick: pickaxes})
        self._fragile_pick = pick
        self._break_next_pick = True
        self._hold(pick)

    def _hold(self, item: str | None) -> None:
        self.st["held"] = {"name": item, "count": 1} if item else None

    def inventory(self, timeout: float = 10) -> dict:
        return {**super().inventory(timeout=timeout), "held": self.st["held"]}

    def equip(self, item, slot="hand", *, stop_on=None) -> dict:
        super().equip(item, slot, stop_on=stop_on)
        self._hold(item)
        return {"held": self.st["held"]}

    def dig(self, pos, collect=True, *, stop_on=None) -> dict:
        tool = (self.st["held"] or {}).get("name")
        res = super().dig(pos, collect=collect, stop_on=stop_on)
        if res["dug"] == "stone" and tool == self._fragile_pick and self._break_next_pick:
            self.items[tool] -= 1
            self._hold(None)
            self._break_next_pick = False
        return {**res, "tool": tool}

    def craft(self, item, count=1, *, stop_on=None):
        if item != "wooden_pickaxe" or count != 1 or "crafting_table" not in self.blocks.values():
            raise ApiError("no_recipe")
        self.calls.append(("craft", {"item": item}))
        for material, cost in (("oak_planks", 3), ("stick", 2)):
            if self.items.get(material, 0) < cost:
                raise ApiError("missing_ingredients")
            self.items[material] -= cost
        self.items[item] = 1
        return {"crafted": item, "gained": 1, "used_table": True}


def _make_state(
    *,
    items: dict[str, int] | None = None,
    is_day: bool = False,
    time_of_day: int | None = 18000,
    health: float = 20.0,
    food: float = 20.0,
    armor_points: float = 0.0,
    pos: tuple[float, float, float] = (20.5, 64.0, 20.5),
    nearest_hostile: dict[str, Any] | None = None,
) -> State:
    st = State()
    payload: dict[str, Any] = {
        "ready": True,
        "alive": True,
        "dimension": "overworld",
        "is_day": is_day,
        "health": health,
        "food": food,
        "armor_points": armor_points,
        "pos": list(pos),
    }
    if time_of_day is not None:
        payload["time_of_day"] = time_of_day
    if nearest_hostile is not None:
        payload["nearest_hostile"] = nearest_hostile
    st.set_status(payload)
    inv_items = [{"name": k, "count": v, "slot": i} for i, (k, v) in enumerate((items or {}).items()) if v > 0]
    st.set_inventory({"items": inv_items})
    return st


class EffectiveArmorTests(unittest.TestCase):
    def setUp(self):
        self.state = _make_state(items={
            "iron_pickaxe": 1, "iron_sword": 1, "ominous_bottle": 1, "copper_chestplate": 1,
        })
        self.state.set_status({**self.state.snapshot(), "on_ground": True})
        self.copper = {
            "head": {"name": "minecraft:copper_helmet"},
            "chest": {"name": "copper_chestplate"},
            "torso": {"name": "copper_chestplate"},
        }

    def wear(self, armor):
        self.state.set_inventory({**self.state.inventory, "armor": armor})

    def test_uses_higher_total_and_ignores_stale_or_duplicate_equipment(self):
        self.wear(self.copper)
        self.assertEqual(effective_armor_points(self.state), 6.0)
        self.wear({**self.copper, "chest": None})
        self.assertEqual(effective_armor_points(self.state), 6.0)
        self.assertEqual(effective_armor_points(self.state, {"armor_points": 5}), 6.0)
        self.assertEqual(effective_armor_points(self.state, {"armor": 9}), 9.0)
        self.state.invalidate_inventory()
        self.assertEqual(effective_armor_points(self.state), 0.0)
        self.assertEqual(effective_armor_points(self.state, {"armor_points": 9}), 9.0)

    def test_worn_copper_allows_outdoor_bed_crafting_but_not_near_enemies(self):
        status = self.state.snapshot()
        self.assertIn("夜间露天无甲", _bed_craft_blocker(self.state, status))
        self.wear(self.copper)
        self.assertEqual(_bed_craft_blocker(self.state, status), "")
        # C-1561：合床原地进行，18 格外的敌怪不再拦；8 格内同层有通路的才拦。
        far = {**status, "nearest_hostile": {"name": "zombie", "dist": 18}}
        self.assertEqual(_bed_craft_blocker(self.state, far), "")
        close = {**status, "nearest_hostile": {
            "name": "zombie", "dist": 5.0,
            "pos": [status["pos"][0], status["pos"][1], status["pos"][2] + 5.0],
        }}
        self.assertIn("8 格内", _bed_craft_blocker(self.state, close))
        self.assertIn("角色状态不适合", _bed_craft_blocker(self.state, {**status, "in_water": True}))
        self.state.invalidate_inventory()
        self.assertIn("夜间露天无甲", _bed_craft_blocker(self.state, status))

    def test_copper_bonus_stops_at_six_points_with_an_iron_pick(self):
        status = self.state.snapshot()
        self.wear({"chest": self.copper["chest"], "feet": {"name": "copper_boots"}})
        self.assertTrue(_safe_at_stance(self.state, status))
        self.wear(self.copper)
        self.assertFalse(_safe_at_stance(self.state, status))

    def test_raid_uses_either_source_of_eight_points_or_two_distinct_pieces(self):
        self.wear(self.copper)
        self.assertTrue(ominous_ready(self.state, "raid"))
        self.wear({"chest": self.copper["chest"], "torso": self.copper["torso"]})
        self.assertFalse(ominous_ready(self.state, "raid"))
        self.wear({"chest": {"name": "diamond_chestplate"}})
        self.assertTrue(ominous_ready(self.state, "raid"))
        self.wear({"chest": self.copper["chest"]})
        self.state.set_status({**self.state.snapshot(), "armor_points": 8})
        self.assertTrue(ominous_ready(self.state, "raid"))


class UndergroundWorkClearanceTests(unittest.TestCase):
    def test_only_observed_other_layer_is_clear_in_known_mine(self):
        for dy, hurt, allowed in ((7, False, True), (-7, False, True),
                                  (0, False, False), (None, False, False), (7, True, False)):
            with self.subTest(dy=dy, hurt=hurt):
                mob = {"id": 42, "name": "zombie", "dist": 7.0}
                if dy is not None:
                    mob["pos"] = [7.5 if dy == 0 else 0.5, -40 + dy, 0.5]
                state = _make_state(pos=(0.5, -40, 0.5), is_day=False, nearest_hostile=mob)
                state.set_status({**state.st, "on_ground": True})
                memo_for(state).set_mine_shaft((0, 65, 0), lowest_y=-40, lowest_pos=(0, -40, 0))
                if hurt:
                    state.last_hurt_at = time.monotonic() - 3.5
                    state.last_hurt_info = {"source": "mob_attack"}
                self.assertEqual(safe_for_night_work(state, state.st, clear_dist=12.0), allowed)
                self.assertEqual(copper_work_safe(state, state.st), allowed)

    def test_depth_without_cover_does_not_waive_hostile_clearance(self):
        mob = {"id": 42, "name": "zombie", "dist": 7.0, "pos": [0.5, -33, 0.5]}
        state = _make_state(pos=(0.5, -40, 0.5), is_day=False, nearest_hostile=mob)
        state.set_status({**state.st, "on_ground": True})
        self.assertFalse(safe_for_night_work(state, state.st, clear_dist=12.0))
        self.assertFalse(copper_work_safe(state, state.st))

    def test_unrecorded_low_stair_needs_observed_roof(self):
        for roof in ("air", "deepslate"):
            with self.subTest(roof=roof):
                world = _ShelterGridWorld(blocks={(0, -41, 0): "deepslate", (0, -37, 0): roof},
                                          pos=(0.5, -40, 0.5))
                world.st["nearest_hostile"] = {
                    "id": 42, "name": "zombie", "dist": 7.0, "pos": [0.5, -33, 0.5],
                }
                ex, state = world.session()
                self.assertEqual(safe_for_night_work(state, state.st, clear_dist=12.0, client=ex.client),
                                 roof == "deepslate")
                self.assertFalse(copper_work_safe(state, state.st, client=ex.client))

    def test_recent_scan_must_match_nearest_id_name_and_range(self):
        for row, allowed in (
            ({"id": 42, "name": "zombie", "pos": [0.5, -33, 0.5]}, True),
            ({"id": 43, "name": "zombie", "pos": [0.5, -33, 0.5]}, False),
            ({"id": 42, "name": "skeleton", "pos": [0.5, -33, 0.5]}, False),
            ({"id": 42, "name": "zombie", "pos": [0.5, -34, 0.5]}, False),
        ):
            with self.subTest(row=row):
                state = _make_state(pos=(0.5, -40, 0.5), is_day=False,
                                    nearest_hostile={"id": 42, "name": "zombie", "dist": 7.0})
                state.set_status({**state.st, "on_ground": True})
                memo_for(state).set_mine_shaft((0, 65, 0), lowest_y=-40, lowest_pos=(0, -40, 0))
                state.record_entity_observation(state.world_scope(), time.monotonic(), state.pos, 12, ("hostile",), [row])
                self.assertEqual(safe_for_night_work(state, state.st, clear_dist=12.0), allowed)
                self.assertEqual(copper_work_safe(state, state.st), allowed)


class NightShelterSkillTests(unittest.TestCase):
    def setUp(self) -> None:
        from mcagent.loop.starter_skills import PROTECTED_ZONES
        PROTECTED_ZONES.clear()
        skill_base._COOLDOWN.clear()
        reset_all_world_memos()

    def test_registered_and_contract_clean(self) -> None:
        self.assertIn("night_shelter", REGISTRY)
        self.assertEqual(REGISTRY["night_shelter"].verified, "live")
        self.assertEqual(contract_errors(NightShelter), [])

    def _mine_refuge_world(self, *, spider_y=63, cap="cobblestone"):
        world = _ShelterGridWorld(
            blocks={(0, 58, 0): "stone", (0, 61, 0): cap},
            pos=(0.5, 59.0, 0.5), tod_seq=[18000, 18000, 23600],
        )
        dx = math.sqrt(7.0 ** 2 - (spider_y - 59) ** 2)
        world.st["nearest_hostile"] = {"id": 1, "name": "spider", "dist": 7.0}
        world.hostiles = [{**world.st["nearest_hostile"], "pos": [0.5 + dx, spider_y, 0.5]}]
        return world

    def test_mine_refuge_waits_for_dawn_under_spider_even_at_low_health(self):
        world = self._mine_refuge_world()
        world.st["health"] = 12
        ex, state = world.session()
        skill = NightShelter(poll_interval_s=1)

        with patch("mcagent.skills.night_shelter.time.sleep"):
            steps = drive(skill._finish_mine_refuge(ex, state), ex, state)

        self.assertEqual([(step["op"], step["result"]["mode"]) for step in steps],
                         [("shelter_wait", "mine_refuge")])
        self.assertEqual(state.st["time_of_day"], 23600)
        self.assertEqual(state.pos, [0.5, 59.0, 0.5])
        self.assertEqual(ex.acts, [])
        self.assertFalse(state.safety_intent)
        self.assertEqual(skill.verify_done(state), "")

    def test_mine_refuge_replans_when_hostiles_are_not_proven_isolated(self):
        for threat in ("same_level", "recent_hurt", "open_roof", "missing_spider", "second_hostile", "flooded"):
            with self.subTest(threat=threat):
                world = self._mine_refuge_world(
                    spider_y=59 if threat == "same_level" else 63,
                    cap="air" if threat == "open_roof" else "cobblestone",
                )
                if threat in ("missing_spider", "second_hostile"):
                    other_y = 63 if threat == "missing_spider" else 59
                    dx = math.sqrt(7.5 ** 2 - (other_y - 59) ** 2)
                    other = {"id": 2, "name": "zombie", "pos": [0.5 + dx, other_y, 0.5], "dist": 7.5}
                    world.hostiles = [other] if threat == "missing_spider" else [*world.hostiles, other]
                if threat == "flooded":
                    world.st["in_water"] = True
                ex, state = world.session()
                if threat == "recent_hurt":
                    state.last_hurt_at = time.monotonic()
                    state.last_hurt_info = {"source": "mob_attack"}

                with patch("mcagent.skills.night_shelter.time.sleep") as sleep, self.assertRaises(Replan):
                    drive(NightShelter()._finish_mine_refuge(ex, state), ex, state)

                sleep.assert_not_called()
                self.assertEqual(ex.acts, [])

    def test_settle_entry_accepts_grounded_sand_and_gravel(self) -> None:
        for floor in ("sand", "red_sand", "gravel"):
            with self.subTest(floor=floor):
                world = _ShelterGridWorld(blocks={(0, 63, 0): floor, (0, 62, 0): "sandstone"})
                ex, state = world.session()

                with self.assertRaises(StopIteration) as settled:
                    next(NightShelter()._settle_entry(ex, state, state.st, None))

                self.assertTrue(settled.exception.value["on_ground"])
                self.assertEqual(settled.exception.value["pos"], [0.5, 64.0, 0.5])
                self.assertEqual(world.calls, [])

    def test_settle_entry_blocks_non_solid_floor_as_site_not_landing(self) -> None:
        for floor in ("water", "lava", "air", "void_air", "oak_leaves"):
            with self.subTest(floor=floor):
                world = _ShelterGridWorld(blocks={(0, 63, 0): floor})
                ex, state = world.session()
                with self.assertRaises(NightShelterSiteBlocked) as blocked:
                    drive(NightShelter()._settle_entry(ex, state, state.st, None), ex, state)
                self.assertEqual(blocked.exception.floor, floor)
                self.assertIsNone(getattr(state, "_night_shelter_entry_hold", None))
                self.assertEqual(ex.acts, [])

    def test_settle_entry_keeps_hold_for_blocked_clearance_on_solid_floor(self) -> None:
        for floor, feet, head in (("sand", "water", "air"), ("sand", "air", "stone")):
            with self.subTest(floor=floor, feet=feet, head=head):
                world = _ShelterGridWorld(blocks={(0, 63, 0): floor, (0, 64, 0): feet, (0, 65, 0): head})
                ex, state = world.session()
                with self.assertRaisesRegex(Replan, "避难进场未确认安全落脚：未确认落脚格承重与净空") as rejected:
                    drive(NightShelter()._settle_entry(ex, state, state.st, None), ex, state)
                self.assertNotIsInstance(rejected.exception, EnvBlocked)
                self.assertIn("同一台阶短期挂起", NightShelter.blocked(state))
                self.assertEqual(world.calls, [])

    def test_landing_on_canopy_replaces_entry_wait_with_short_relocation(self) -> None:
        world = _ShelterGridWorld(blocks={(0, 74, 0): "oak_leaves"}, pos=(0.5, 75, 0.5), tod_seq=[18000])
        world.st["on_ground"] = False
        ex, state = world.session()
        planner = RulePlanner(ledger=(), registry={name: REGISTRY[name] for name in ("night_shelter", "scout_island")})

        shelter = planner.choose(state).skill
        self.assertIsInstance(shelter, NightShelter)
        with patch("mcagent.skills.night_shelter.time.sleep"), self.assertRaises(NightShelterLandingBlocked) as airborne:
            drive(shelter, ex, state)
        planner.record_environment_block(shelter, airborne.exception, state)
        self.assertIsNone(planner.choose(state).skill)

        world.st["on_ground"] = True
        state.set_status(world.status())
        shelter = planner.choose(state).skill
        self.assertIsInstance(shelter, NightShelter)
        with self.assertRaises(NightShelterSiteBlocked) as blocked:
            drive(shelter, ex, state)
        self.assertEqual(blocked.exception.floor, "oak_leaves")
        self.assertEqual(blocked.exception.searched_volume, "当前落脚格与净空")
        self.assertIsNone(state._night_shelter_entry_hold)
        self.assertEqual(ex.acts, [])

        planner.record_environment_block(shelter, blocked.exception, state)
        decision = planner.choose(state)
        self.assertIsNotNone(decision.skill, decision.reason)
        self.assertEqual((decision.skill.name, decision.skill.args["radius"]), ("scout_island", 12))

    def test_hurt_during_first_dig_replans_without_deepening_or_sealing(self) -> None:
        for partial in (False, True):
            with self.subTest(partial=partial):
                w = _ShelterGridWorld(blocks=_flat_terrain(), items={"dirt": 4})
                w.st.update(health=5.8, nearest_hostile={"name": "spider", "dist": 18.2})
                ex, state = w.session()
                original_dig = w.dig
                after_hit = {"health": 2.8, "nearest_hostile": {"name": "spider", "dist": 1.5}}

                def hit_during_dig(pos, collect=True, *, stop_on=None):
                    self.assertEqual(stop_on, ("hurt", "death"))
                    w.st.update(after_hit)
                    if not partial:
                        raise ApiError("interrupted", extra={**after_hit, "cause": "hurt"})
                    result = original_dig(pos, collect=collect, stop_on=stop_on)
                    return {**result, "interrupted_by": "hurt"}

                with patch.object(w, "dig", side_effect=hit_during_dig), self.assertRaises(Replan) as raised:
                    drive(NightShelter(max_wait_s=5, poll_interval_s=0.0), ex, state)

                code, extra = skill_base.failure(raised.exception)
                self.assertEqual(code, "interrupted")
                self.assertEqual(extra.get("cause", extra.get("interrupted_by")), "hurt")
                if not partial:
                    self.assertEqual(extra["nearest_hostile"], after_hit["nearest_hostile"])
                self.assertEqual(ex.acts, ["dig"])
                self.assertEqual(w.blocks.get((0, 63, 0)), None if partial else "grass_block")
                self.assertIsNone(state.get_sealed_shelter())

    def test_night_shelter_does_not_dig_away_the_recorded_camp_apron(self):
        center, apron = (-3, 64, 0), (0, 63, 0)
        shell = shelter_blueprint(*center)
        blocks = _flat_terrain()
        blocks.update(dict.fromkeys((*shell["wall_cells"], *shell["roof_cells"]), "cobblestone"))
        world = _ShelterGridWorld(blocks=blocks, items={"dirt": 24}, tod_seq=[18000])
        ex, state = world.session()
        memo_for(state).set_camp(center, shelter_tier=1)

        skill = NightShelter(max_wait_s=0)
        skill.prefer_pit = True
        drive(skill, ex, state)

        self.assertEqual(world.get_block(apron)["name"], "grass_block")
        self.assertTrue(state.is_in_sealed_shelter())

    def test_unconfirmed_first_pit_cut_still_seals_shelter(self) -> None:
        first = (0, 63, 0)
        for broke_late in (False, True):
            with self.subTest(broke_late=broke_late):
                world = _ShelterGridWorld(blocks=_flat_terrain(), items={"dirt": 4},
                                          tod_seq=[18000] * 14 + [23600])
                ex, state = world.session()
                original = world.dig
                attempts = []
                recentered = False
                move = world.move_to

                def move_and_resync(*args, **kwargs):
                    nonlocal recentered
                    if attempts == [first]:
                        self.assertEqual(kwargs["pos"], [0.5, 64.0, 0.5])
                        self.assertEqual(kwargs["rng"], 0)
                        self.assertEqual(kwargs["timeout"], 2.5)
                        self.assertEqual(kwargs["stop_on"], ("hurt", "death"))
                        recentered = True
                    return move(*args, **kwargs)

                def unconfirmed_once(pos, collect=True, *, stop_on=None):
                    self.assertEqual(stop_on, ("hurt", "death"))
                    attempts.append(tuple(pos))
                    if len(attempts) == 1:
                        if broke_late:
                            original(pos, collect, stop_on=stop_on)
                        raise ApiError("dig_unconfirmed")
                    if tuple(pos) == first and len(attempts) == 2:
                        self.assertTrue(recentered, "未回到安全脚格中心就补挖")
                    return original(pos, collect, stop_on=stop_on)

                shelter = NightShelter(max_wait_s=10, poll_interval_s=0)
                with (patch.object(world, "dig", side_effect=unconfirmed_once),
                      patch.object(world, "move_to", side_effect=move_and_resync)):
                    steps = drive(shelter, ex, state)

                self.assertEqual(attempts[:attempts.index((0, 62, 0))], [first] * (1 if broke_late else 2))
                self.assertEqual(recentered, not broke_late)
                self.assertIn((0, 61, 0), attempts)
                self.assertTrue(any(op == "place" and tuple(args["pos"]) == first for op, args in world.calls))
                self.assertIn("shelter_wait", [step["op"] for step in steps])
                self.assertEqual(shelter.verify_done(state), "")

    def test_unconfirmed_pit_cut_retries_at_most_once_and_not_after_hurt(self) -> None:
        for hurt_on_move in (False, True):
            with self.subTest(hurt_on_move=hurt_on_move):
                world = _ShelterGridWorld(blocks=_flat_terrain(), items={"dirt": 4}, tod_seq=[18000])
                ex, state = world.session()
                move = world.move_to

                def recenter(*args, **kwargs):
                    result = move(*args, **kwargs)
                    if hurt_on_move:
                        world.st["health"] -= 1
                    return result

                with (patch.object(world, "dig", side_effect=ApiError("dig_unconfirmed")),
                      patch.object(world, "move_to", side_effect=recenter),
                      self.assertRaises(Replan) as raised):
                    drive(NightShelter(), ex, state)

                self.assertEqual(ex.acts, ["dig", "move_to"] + ([] if hurt_on_move else ["dig"]))
                if not hurt_on_move:
                    self.assertEqual(skill_base.failure(raised.exception)[0], "dig_unconfirmed")
                self.assertEqual(world.blocks[(0, 63, 0)], "grass_block")
                self.assertIsNone(state.get_sealed_shelter())

    def test_dig3_fill1_full_cycle_and_lazy_batch_budget(self) -> None:
        # 挖三填一完整闭环：预检 -> 下挖 3 格 -> 封顶 y-1 -> 洞内等待 -> 天亮拆顶并沿阶梯安全出坑
        w = _ShelterGridWorld(
            blocks=_flat_terrain(y3_block="dirt"),
            pos=(0.5, 64.0, 0.5),
            items={"dirt": 4},
            tod_seq=[18000] * 9 + [23600, 23650],
        )
        ex, state = w.session()
        sk = NightShelter(max_wait_s=10, poll_interval_s=0.0)
        entry_cells = []

        def cycle():
            for step in sk.run(ex, state):
                if not entry_cells and step["op"] == "shelter_wait":
                    entry_cells.append(w.batch_total_cells)
                yield step

        steps = drive(cycle(), ex, state)
        ops = [s["op"] for s in steps]
        self.assertIn("dig", ops)
        self.assertIn("place", ops)
        self.assertIn("shelter_wait", ops)
        self.assertIn("move_to", ops)
        # Keep the construction preflight budget; the separate dawn check includes
        # a vertical sky column when the legacy fixture has no section API.
        self.assertLessEqual(entry_cells[0], 45)
        self.assertLessEqual(w.batch_total_cells - entry_cells[0], 360)
        # 退出后 sealed_shelter 必然已清理且验证通过
        self.assertIsNone(state.get_sealed_shelter())
        self.assertEqual(sk.verify_done(state), "")
        self.assertGreaterEqual(w.st["pos"][1], 63.0)

    def test_vertical_pits_clear_thin_snow_before_digging_the_floor(self) -> None:
        cover = (0, 64, 0)
        for layers, floor, third, depth, mode in (
            (1, "snow_block", "dirt", 3, "dig3_fill1"),
            (2, "grass_block", "stone", 2, "dig2_anchor_fill1"),
        ):
            with self.subTest(layers=layers, mode=mode):
                blocks = _flat_terrain(y3_block=third)
                blocks[cover] = "snow"
                blocks[(0, 63, 0)] = floor
                world = _SnowShelterWorld(
                    blocks=blocks, layers=layers, pos=(0.5, 64 + (layers - 1) / 8, 0.5),
                    items={"dirt": 1} if depth == 3 else {}, tod_seq=[18000],
                )
                ex, state = world.session()

                steps = drive(NightShelter(max_wait_s=0), ex, state)

                digs = [step for step in steps if step["op"] == "dig"]
                self.assertEqual([tuple(step["pos"]) for step in digs],
                                 [cover, *((0, 64 - d, 0) for d in range(1, depth + 1))])
                self.assertEqual(digs[0]["result"]["dug"], "snow")
                self.assertFalse(digs[0]["collect"])
                self.assertEqual(state.get_sealed_shelter()["kind"], mode)

    def test_vertical_pit_preflight_rejects_snow_it_cannot_clear(self) -> None:
        cover = (0, 64, 0)
        for third in ("dirt", "stone"):
            for blocker in ("protected", "cooling", "not_diggable"):
                with self.subTest(third=third, blocker=blocker):
                    blocks = _flat_terrain(y3_block=third)
                    blocks[cover] = "snow"
                    world = _SnowShelterWorld(blocks=blocks, layers=1, snow_diggable=blocker != "not_diggable")
                    ex, state = world.session()
                    if blocker == "cooling":
                        state._night_shelter_dig_misses = (
                            (state.world_scope(), state.st.get("server")), {cover: math.inf},
                        )
                    # Isolate the foot cell from the already protected shaft cells below it.
                    with patch("mcagent.skills.night_shelter.is_protected_cell",
                               side_effect=lambda cell: blocker == "protected" and cell == cover):
                        plan, _, _ = _probe_shelter(
                            ex, state, cover, dim="overworld", has_pick=False, inv_caps=0,
                            allow_vertical=True, spawn=None, failed_entries=(),
                        )
                    self.assertIsNone(plan)

    def test_unconfirmed_foot_snow_clear_never_starts_shaft(self) -> None:
        cover = (0, 64, 0)
        blocks = _flat_terrain()
        blocks[cover] = "snow"
        world = _SnowShelterWorld(blocks=blocks, layers=1, tod_seq=[18000])
        ex, state = world.session()

        with (patch.object(world, "dig", side_effect=ApiError("dig_unconfirmed")) as dig,
              patch("mcagent.skills.nav.sleep"), self.assertRaises(Replan) as raised):
            drive(NightShelter(max_wait_s=0), ex, state)

        self.assertEqual(skill_base.failure(raised.exception)[0], "dig_unconfirmed")
        self.assertEqual({tuple(call.args[0]) for call in dig.call_args_list}, {cover})
        self.assertEqual(world.blocks[(0, 63, 0)], "grass_block")
        self.assertIsNone(state.get_sealed_shelter())

    def test_snow_excavation_requires_a_guaranteed_or_carried_cap(self) -> None:
        target = (3, 64, 0)
        for lower, items, accepted in (
            (("dirt", "dirt", "stone"), {}, True),
            (("snow_block", "snow_block", "snow_block"), {"oak_planks": 1}, True),
            (("stone", "stone", "stone"), {"stone_pickaxe": 1}, True),
            (("snow_block", "snow_block", "snow_block"), {}, False),
        ):
            with self.subTest(lower=lower, items=items):
                blocks = _flat_terrain()
                blocks.update({(3, y, 0): name for y, name in zip(range(63, 59, -1), ("snow_block", *lower))})
                world = _ShelterGridWorld(blocks=blocks, items=items, tod_seq=[18000])
                ex, state = world.session()
                has_pick = "stone_pickaxe" in items
                plan, snap, _ = _probe_shelter(
                    ex, state, target, dim="overworld", has_pick=has_pick,
                    inv_caps=items.get("oak_planks", 0), allow_vertical=True, spawn=None,
                    failed_entries=(), fresh_landing=True,
                )
                self.assertTrue(_is_solid_excavation_site(snap, target, has_pick=has_pick))
                if accepted:
                    self.assertEqual(plan["mode"], "dig3_fill1")
                    self.assertEqual(plan["dig_cells"], ((3, 63, 0), (3, 62, 0), (3, 61, 0)))
                else:
                    self.assertIsNone(plan)

                drive(NightShelter()._relocate_to_solid_ground(
                    ex, state, state.st, (0, 64, 0), dim="overworld", spawn=None,
                    observe_landings=lambda: (target,), canopy_miss=False,
                ), ex, state)
                self.assertEqual(state.pos, [3.5 if accepted else 0.5, 64.0, 0.5])

    def test_emergency_bury_treats_snow_as_full_but_not_gravity(self) -> None:
        # C-1554 reverses C-959: a full snow block is solid; sand/gravel stay off the cap list.
        self.assertTrue(_bury_full({"name": "snow_block"}))
        self.assertFalse(_bury_full({"name": "sand"}))
        self.assertFalse(_bury_full({"name": "gravel"}))

    def test_unsealable_snow_column_still_searches_nearby_for_shelter(self) -> None:
        blocks = dict.fromkeys(_flat_terrain(), "snow_block")
        blocks[(3, 62, 0)] = blocks[(3, 61, 0)] = "dirt"
        world = _ShelterGridWorld(blocks=blocks, tod_seq=[18000])
        ex, state = world.session()

        with closing(NightShelter().run(ex, state)) as shelter:
            first, = drive(islice(shelter, 1), ex, state)

        self.assertEqual((first["op"], first["phase"]), ("move_to", "shelter_solid_relocate"))
        self.assertEqual(world.st["pos"], [3.5, 64.0, 0.5])

    def test_mangrove_site_preflights_barehand_shaft_but_not_flooded_wall(self) -> None:
        for soil in ("mud", "muddy_mangrove_roots"):
            with self.subTest(soil=soil):
                world = _MangroveShelterWorld(soil=soil)
                ex, state = world.session()
                kwargs = dict(dim="overworld", has_pick=False, inv_caps=0, allow_vertical=True, spawn=None,
                              failed_entries=(), fresh_landing=True)

                plan, _, coastal = _probe_shelter(ex, state, (0, 63, 0), **kwargs)
                self.assertIsNotNone(plan)
                self.assertEqual(plan["mode"], "dig3_fill1")
                self.assertFalse(coastal)

                world.blocks[1, 62, 0] = "water"
                plan, _, coastal = _probe_shelter(ex, state, (0, 63, 0), **kwargs)
                self.assertIsNone(plan)
                self.assertTrue(coastal)

    def test_barehand_mangrove_shaft_seals_and_exits(self) -> None:
        for soil, bottom, surface_y, miss_first_drop in (
            ("mud", "stone", 63, False),
            ("mud", "mud", 65, True),
            ("muddy_mangrove_roots", "stone", 63, False),
        ):
            with self.subTest(soil=soil, bottom=bottom, miss_first_drop=miss_first_drop):
                world = _MangroveShelterWorld(
                    soil=soil, bottom=bottom, surface_y=surface_y, miss_first_drop=miss_first_drop,
                )
                ex, state = world.session()
                shelter = NightShelter(poll_interval_s=0)

                def through_dawn():
                    for step in shelter.run(ex, state):
                        if step["op"] == "shelter_wait":
                            self.assertEqual(world.st["pos"][1], 61.875 if bottom == "mud" else surface_y - 3)
                            self.assertEqual(state.get_sealed_shelter()["kind"], "dig3_fill1")
                            self.assertEqual(world.blocks[0, surface_y - 1, 0], soil)
                            world.set_dawn(23600)
                        yield step

                with patch("mcagent.skills.night_shelter.time.sleep"):
                    steps = drive(through_dawn(), ex, state)

                self.assertEqual(world.calls[:4], [
                    ("dig", {"pos": [0, surface_y - d, 0]}) for d in (1, 2, 3)
                ] + [("place", {"item": soil, "pos": [0, surface_y - 1, 0]})])
                self.assertIn("shelter_wait", [step["op"] for step in steps])
                self.assertEqual(world.blocks[0, surface_y - 4, 0], bottom)
                self.assertIsNone(state.get_sealed_shelter())
                self.assertGreaterEqual(world.st["pos"][1], surface_y - 0.125)

    def test_low_coastal_water_blocks_vertical_shelter_but_dry_site_does_not(self) -> None:
        for water_y in (None, 62, 61):
            with self.subTest(water_y=water_y):
                blocks = {(x, y - 2, z): name for (x, y, z), name in _flat_terrain().items()}
                if water_y is not None:
                    # No other standable ground in reach: the coastal veto must still hold.
                    blocks = {cell: name for cell, name in blocks.items() if cell[::2] == (0, 0)}
                    blocks[1, water_y, 0] = "water"
                world = _ShelterGridWorld(
                    blocks=blocks, pos=(0.5, 62, 0.5), items={"dirt": 4},
                    tod_seq=[18000] * 9 + [23600],
                )
                ex, state = world.session()
                shelter = NightShelter(max_wait_s=10, poll_interval_s=0)

                if water_y is None:
                    self.assertIn("shelter_wait", [s["op"] for s in drive(shelter, ex, state)])
                    self.assertEqual(ex.acts[0], "dig")
                else:
                    with self.assertRaises(NightShelterSiteBlocked):
                        drive(shelter, ex, state)
                    self.assertNotIn("dig", ex.acts)
                    self.assertEqual(world.blocks[0, 61, 0], "grass_block")

    def test_isolated_water_platform_builds_sealed_box_and_opens_onto_solid_footing(self) -> None:
        origin = (0, 63, 0)
        roof = (0, 65, 0)

        class WaterPlatform(_ShelterGridWorld):
            def place(self, item, pos=None, *, stop_on=None):
                cell = tuple(pos)
                if not any(math.dist(cell, support) == 1 and name == "cobblestone"
                           for support, name in self.blocks.items()):
                    raise ApiError("no_support", f"unsupported placement at {cell}")
                # Script the existing pillar_up primitive's successful jump/landing.
                if self.st.get("jumping") and cell == origin:
                    self.st["pos"][1] += 1
                receipt = super().place(item, pos, stop_on=stop_on)
                if lose_roof and cell == roof:
                    del self.blocks[cell]
                return receipt

        dirs = ((1, 0), (-1, 0), (0, 1), (0, -1))
        blocks = {(x, y, z): "water" for x in range(-2, 3) for z in range(-2, 3) for y in range(59, 63)}
        blocks[0, 62, 0] = "cobblestone"
        shell = {roof, *((dx, 63 + dy, dz) for dx, dz in dirs for dy in (0, 1))}
        for stock, lose_roof, spawn in (
            (16, False, None), (12, False, None), (11, False, None), (16, True, None),
            (16, False, (2, 64, 2)), (12, False, (2, 64, 2)), (16, False, (1, 64, 0)),
        ):
            with self.subTest(stock=stock, lose_roof=lose_roof, spawn=spawn):
                world = WaterPlatform(blocks=blocks.copy(), pos=(0.5, 63.0, 0.5),
                                      items={"cobblestone": stock}, tod_seq=[18000])
                ex, state = world.session()
                if spawn is not None:
                    memo_for(state).set_spawn(spawn)
                shelter = NightShelter(max_wait_s=0, poll_interval_s=0)
                if stock < 12 or spawn == (1, 64, 0):
                    with self.assertRaises(NightShelterSiteBlocked):
                        drive(shelter, ex, state)
                    self.assertNotIn("place", ex.acts)
                    self.assertIsNone(state.get_sealed_shelter())
                    continue
                if lose_roof:
                    with self.assertRaisesRegex(Replan, "未确认围盒四壁与屋顶封闭"):
                        drive(shelter, ex, state)
                    self.assertIsNone(state.get_sealed_shelter())
                    continue

                drive(shelter, ex, state)
                info = state.get_sealed_shelter()
                self.assertTrue(state.is_in_sealed_shelter())
                self.assertEqual(info["kind"], "surface_box")
                self.assertEqual(tuple(info["pos"]), origin)
                self.assertTrue(all(world.blocks.get(cell) == "cobblestone" for cell in shell))
                self.assertEqual(tuple(world.st["pos"]), (0.5, 63.0, 0.5))
                self.assertNotIn("move_to", ex.acts)
                digs = [tuple(req["pos"]) for op, req in world.calls if op == "dig"]
                self.assertEqual(digs, [origin] if stock == 12 else [])
                self.assertEqual([world.blocks[0, y, 0] for y in (62, 61, 60, 59)],
                                 ["cobblestone", "water", "water", "water"])
                x, y, z = info["exit_cells"][0]
                self.assertEqual(world.blocks[x, y - 1, z], "cobblestone")

                world.set_dawn(23600)
                drive(NightShelter(poll_interval_s=0), ex, state)
                self.assertIsNone(state.get_sealed_shelter())
                self.assertEqual(tuple(world.st["pos"]), (x + 0.5, float(y), z + 0.5))
                self.assertEqual(world.blocks[x, y - 1, z], "cobblestone")

    def test_coastal_tip_relocates_to_dry_shelter_before_digging(self) -> None:
        for shelter_y, known_spawn in ((65, False), (65, True), (63, False)):
            with self.subTest(shelter_y=shelter_y, known_spawn=known_spawn):
                world = _ShelterGridWorld(
                    blocks=_coastal_tip_terrain(shelter_y), pos=(0.5, 63.0, 0.5), items={"dirt": 4},
                    tod_seq=[18000] * 20 + [23600],
                )
                ex, state = world.session()
                if known_spawn:
                    memo_for(state).set_spawn(world.st["pos"])
                shelter = NightShelter(poll_interval_s=0.0)
                steps = drive(shelter, ex, state)

                self.assertEqual((steps[0]["op"], steps[0]["pos"]), ("move_to", [4.5, float(shelter_y), 0.5]))
                first_dig = [4, shelter_y - 1, 0]
                self.assertEqual(next(s["pos"] for s in steps if s["op"] == "dig"), first_dig)
                self.assertIn(("place", {"item": "dirt", "pos": first_dig}), world.calls)
                self.assertIn("shelter_wait", [s["op"] for s in steps])
                self.assertEqual(world.blocks[0, 62, 0], "grass_block")
                self.assertEqual(shelter.verify_done(state), "")

    def test_coastal_relocation_does_not_dig_if_target_floods_after_move(self) -> None:
        world = _ShelterGridWorld(
            blocks=_coastal_tip_terrain(65), pos=(0.5, 63.0, 0.5), items={"dirt": 4}, tod_seq=[18000],
        )
        ex, state = world.session()
        move = world.move_to

        def flood_on_arrival(*args, **kwargs):
            result = move(*args, **kwargs)
            world.blocks[4, 65, 0] = "water"
            return result

        with patch.object(world, "move_to", side_effect=flood_on_arrival), self.assertRaises(Replan):
            drive(NightShelter(poll_interval_s=0.0), ex, state)
        self.assertEqual(world.st["pos"], [4.5, 65.0, 0.5])
        self.assertNotIn("dig", ex.acts)
        self.assertIsNone(state.get_sealed_shelter())

    @staticmethod
    def _solid_relocation_world(floor, below, distance):
        blocks = {
            (x, y, z): floor if x < distance and y == 63 else name
            for (x, y, z), name in _flat_terrain(radius=distance + 3).items()
            if x >= -1 and abs(z) <= 2
        }
        for depth, name in enumerate(below, 2):
            blocks[(0, 64 - depth, 0)] = name
        blocks[(distance, 63, 0)] = "dirt"
        return _ShelterGridWorld(blocks=blocks, items={"dirt": 4}, tod_seq=[18000])

    def test_non_excavatable_floor_relocates_to_nearest_solid_ground_and_seals(self) -> None:
        for floor, below, distance in (
            ("ice", ("water", "water", "water"), 12),
            ("birch_leaves", ("water", "air", "air"), 8),
            ("furnace", ("dirt", "dirt", "dirt"), 1),
        ):
            with self.subTest(floor=floor):
                world = self._solid_relocation_world(floor, below, distance)
                ex, state = world.session()

                shelter = NightShelter(max_wait_s=5)
                steps = self._drive_to_night_work(shelter, ex, state)

                self.assertEqual((steps[0]["op"], steps[0]["pos"]), ("move_to", [distance + 0.5, 64.0, 0.5]))
                first_dig = [distance, 63, 0]
                self.assertEqual(next(s["pos"] for s in steps if s["op"] == "dig"), first_dig)
                cap = state.get_sealed_shelter()["cap"]
                self.assertEqual(cap[::2], [distance, 0])
                self.assertIn(("place", {"item": "dirt", "pos": cap}), world.calls)
                self.assertTrue(state.is_in_sealed_shelter())
                self.assertEqual(shelter.verify_done(state), "")
                self.assertEqual(world.blocks[(0, 63, 0)], floor)

    def test_low_health_steps_off_furnace_to_observed_adjacent_column(self) -> None:
        for drop in (0, 1):
            with self.subTest(drop=drop):
                terrain = {(x, y - drop, z): name for (x, y, z), name in _flat_terrain().items()}
                terrain[(0, 63, 0)] = "furnace"
                for depth in range(1, 5):
                    terrain[(1, 64 - drop - depth, 0)] = "dirt"
                world = _ShelterGridWorld(blocks=terrain, pos=(0.55, 64.0, 0.5),
                                          items={"dirt": 4}, tod_seq=[18000])
                world.st["health"] = 2.8
                ex, state = world.session()
                shelter = NightShelter(max_wait_s=5)
                with patch.object(world, "find_blocks", return_value={"blocks": []}):
                    steps = self._drive_to_night_work(shelter, ex, state)

                cap = [1, 63 - drop, 0]
                self.assertEqual((steps[0]["op"], steps[0]["pos"]), ("move_to", [1.5, 64.0 - drop, 0.5]))
                self.assertEqual(next(s["pos"] for s in steps if s["op"] == "dig"), cap)
                self.assertEqual(state.get_sealed_shelter()["cap"], cap)
                self.assertTrue(state.is_in_sealed_shelter())
                self.assertEqual(shelter.verify_done(state), "")
                self.assertEqual(world.blocks[(0, 63, 0)], "furnace")

    def test_solid_relocation_skips_nearer_ground_by_a_hostile(self) -> None:
        world = self._solid_relocation_world("furnace", ("dirt", "dirt", "dirt"), 2)
        world.blocks.update({
            (x, y, z): "furnace" if x > -3 and y == 63 else name
            for (x, y, z), name in _flat_terrain(radius=6).items() if x < 0 and abs(z) <= 2
        })
        world.set_dawn(18000, ("zombie", 9.0))
        ex, state = world.session()

        steps = self._drive_to_night_work(NightShelter(max_wait_s=5), ex, state)

        self.assertEqual((steps[0]["op"], steps[0]["pos"]), ("move_to", [-2.5, 64.0, 0.5]))
        self.assertTrue(state.is_in_sealed_shelter())

    def test_solid_relocation_leaves_a_destination_that_floods_undug(self) -> None:
        world = self._solid_relocation_world("furnace", ("dirt", "dirt", "dirt"), 1)
        ex, state = world.session()
        move = world.move_to

        def flood_on_arrival(*args, **kwargs):
            result = move(*args, **kwargs)
            world.blocks[(1, 62, 0)] = "water"
            return result

        with patch.object(world, "move_to", side_effect=flood_on_arrival), self.assertRaises(Replan):
            drive(NightShelter(), ex, state)
        self.assertEqual(world.st["pos"], [1.5, 64.0, 0.5])
        self.assertEqual(ex.acts, ["move_to"])
        self.assertIsNone(state.get_sealed_shelter())

    def test_first_dig_picks_up_cap_at_rim_and_returns_before_deepening(self):
        w = _FirstShelterDropWorld()
        ex, state = w.session()
        skill = NightShelter(poll_interval_s=0.0)
        steps = drive(skill, ex, state)
        self.assertEqual([(s["op"], s.get("pos")) for s in steps[:4]], [
            ("dig", [0, 63, 0]), ("move_to", None), ("move_to", [0.5, 63.0, 0.5]), ("dig", [0, 62, 0]),
        ])
        self.assertEqual(steps[1]["entity_id"], w.drop["id"])
        self.assertEqual(w.pickup_moves, [w.drop["id"]])
        self.assertIn(("place", {"item": "dirt", "pos": [0, 63, 0]}), w.calls)
        self.assertEqual(skill.verify_done(state), "")

    def test_first_cap_waits_for_delayed_grass_drop_before_deepening(self):
        w = _FirstShelterDropWorld(empty_item_scans=1)
        ex, state = w.session()
        skill = NightShelter(poll_interval_s=0.0)
        with patch("mcagent.skills.night_shelter.time.sleep"):
            steps = drive(skill, ex, state)
        self.assertTrue(steps[0]["collect"])
        self.assertEqual(steps[1]["entity_id"], w.drop["id"])
        self.assertEqual((steps[3]["op"], steps[3]["pos"]), ("dig", [0, 62, 0]))
        self.assertIn(("place", {"item": "dirt", "pos": [0, 63, 0]}), w.calls)
        self.assertEqual(skill.verify_done(state), "")

    def test_first_cap_uses_dirt_that_enters_inventory_during_wait(self):
        w = _FirstShelterDropWorld(empty_item_scans=1)
        ex, state = w.session()
        skill = NightShelter(poll_interval_s=0.0)

        def deliver_dirt(seconds):
            if seconds > 0 and w.drop_visible:
                w.items["dirt"] = 1
                w.drop_visible = False

        with patch("mcagent.skills.night_shelter.time.sleep", side_effect=deliver_dirt):
            steps = drive(skill, ex, state)
        self.assertEqual((steps[1]["op"], steps[1]["pos"]), ("dig", [0, 62, 0]))
        self.assertEqual(w.pickup_moves, [])
        self.assertIn(("place", {"item": "dirt", "pos": [0, 63, 0]}), w.calls)
        self.assertEqual(skill.verify_done(state), "")

    def test_first_cap_stops_if_hurt_while_waiting_for_grass_drop(self):
        w = _FirstShelterDropWorld(empty_item_scans=1)
        ex, state = w.session()

        def take_damage(_):
            w.st["health"] -= 3

        with patch("mcagent.skills.night_shelter.time.sleep", side_effect=take_damage), self.assertRaisesRegex(
            Replan, "入场期间会话变化或受伤",
        ):
            drive(NightShelter(poll_interval_s=0.0), ex, state)
        self.assertEqual(ex.acts, ["dig"])
        self.assertIsNone(state.get_sealed_shelter())

    def test_first_cap_skips_out_of_range_drop_and_collects_second_dirt(self):
        w = _FirstShelterDropWorld(offset=2.5)
        ex, state = w.session()
        skill = NightShelter(poll_interval_s=0.0)
        with patch("mcagent.skills.night_shelter.time.sleep") as sleep:
            steps = drive(skill, ex, state)
        self.assertEqual(sleep.call_count, 3)
        self.assertEqual(w.pickup_moves, [])
        self.assertEqual([(s["op"], s["pos"], s["collect"]) for s in steps[:2]], [
            ("dig", [0, 63, 0], True), ("dig", [0, 62, 0], True),
        ])
        self.assertIn(("place", {"item": "dirt", "pos": [0, 63, 0]}), w.calls)
        self.assertEqual(skill.verify_done(state), "")

    def test_first_cap_stops_after_hurt_during_pickup(self):
        w = _FirstShelterDropWorld(hurt_on_pickup=True)
        ex, state = w.session()
        with self.assertRaisesRegex(Replan, "局部移动已中断"):
            drive(NightShelter(poll_interval_s=0.0), ex, state)
        self.assertEqual(w.pickup_moves, [w.drop["id"]])
        self.assertEqual(ex.acts, ["dig", "move_to"])
        self.assertEqual(w.blocks[(0, 62, 0)], "dirt")
        self.assertIsNone(state.get_sealed_shelter())

    def test_second_cap_waits_for_delayed_drop_and_keeps_the_log(self):
        w = _SecondShelterDropWorld(blocks=_flat_terrain(), items={"dark_oak_log": 1},
                                    tod_seq=[18000] * 20 + [23600])
        ex, state = w.session()
        skill = NightShelter(poll_interval_s=0.0)

        def deliver_dirt(seconds):
            if seconds > 0 and w.st["pos"][1] == 62.0:
                w.items["dirt"] = 1

        with patch("mcagent.skills.night_shelter.time.sleep", side_effect=deliver_dirt):
            drive(skill, ex, state)
        self.assertNotIn("craft", ex.acts)
        self.assertEqual(w.items["dark_oak_log"], 1)
        self.assertIn(("place", {"item": "dirt", "pos": [0, 63, 0]}), w.calls)
        self.assertEqual(skill.verify_done(state), "")

    def test_both_drops_missing_crafts_one_log_in_place_and_seals(self):
        for shallow in (False, True):
            with self.subTest(shallow=shallow):
                blocks = _flat_terrain(y3_block="stone" if shallow else "dirt")
                w = _SecondShelterDropWorld(blocks=blocks, items={"dark_oak_log": 1, "shield": 1, "bread": 1},
                                            tod_seq=[18000] * 20 + [23600])
                ex, state = w.session()
                skill = NightShelter(poll_interval_s=0.0)
                with patch("mcagent.skills.night_shelter.time.sleep"):
                    steps = drive(skill, ex, state)
                self.assertEqual([s["op"] for s in steps[:3]], ["dig", "dig", "craft"])
                self.assertEqual(steps[1]["pos"], [0, 62, 0])
                self.assertTrue(steps[1]["collect"])
                self.assertEqual([(op, args) for op, args in w.calls if op == "craft"], [
                    ("craft", {"item": "dark_oak_planks", "count": 1}),
                ])
                placed = [(args["item"], args["pos"]) for op, args in w.calls if op == "place"]
                self.assertEqual(len(placed), 2 if shallow else 1)
                self.assertEqual(placed[-1], ("dark_oak_planks", [0, 64 if shallow else 63, 0]))
                if shallow:
                    self.assertEqual(w.blocks[(0, 61, 0)], "stone")
                self.assertEqual([w.items[item] for item in ("dark_oak_log", "shield", "bread")], [0, 1, 1])
                self.assertEqual(skill.verify_done(state), "")

    def test_shallow_second_dirt_can_seal_without_anchor_if_cap_has_support(self):
        w = _FirstShelterDropWorld(offset=4.0)
        w.blocks.update(_flat_terrain(y3_block="stone"))
        w.blocks[(-1, 64, 0)] = "bedrock"  # A full face at the cap height, not an alcove.
        ex, state = w.session()
        skill = NightShelter(poll_interval_s=0.0)
        with patch("mcagent.skills.night_shelter.time.sleep"):
            drive(skill, ex, state)
        self.assertEqual([args for op, args in w.calls if op == "place"], [
            {"item": "dirt", "pos": [0, 64, 0]},
        ])
        self.assertEqual(w.blocks[(0, 61, 0)], "stone")
        self.assertEqual(skill.verify_done(state), "")

    def test_first_cap_does_not_deepen_after_second_cell_or_surroundings_change(self):
        for cell, block in (((0, 62, 0), "water"), ((0, 61, 0), "air"), ((1, 62, 0), "lava")):
            with self.subTest(cell=cell, block=block):
                w = _FirstShelterDropWorld(offset=4.0)
                ex, state = w.session()
                dig = w.dig

                def change_terrain(pos, collect=True, *, stop_on=None):
                    result = dig(pos, collect=collect, stop_on=stop_on)
                    w.blocks[cell] = block
                    return result

                with patch.object(w, "dig", side_effect=change_terrain), patch(
                    "mcagent.skills.night_shelter.time.sleep",
                ), self.assertRaisesRegex(Replan, "停止加深"):
                    drive(NightShelter(poll_interval_s=0.0), ex, state)
                self.assertEqual([args["pos"] for op, args in w.calls if op == "dig"], [[0, 63, 0]])
                self.assertIsNone(state.get_sealed_shelter())

    def test_both_drops_missing_without_wood_exits_without_digging_third_cell(self):
        w = _SecondShelterDropWorld(blocks=_flat_terrain(), tod_seq=[18000] * 20)
        ex, state = w.session()
        with patch("mcagent.skills.night_shelter.time.sleep"), self.assertRaisesRegex(Replan, "第二格"):
            drive(NightShelter(poll_interval_s=0.0), ex, state)
        self.assertEqual(w.blocks[(0, 61, 0)], "dirt")
        self.assertGreaterEqual(w.st["pos"][1], 63)
        self.assertIsNone(state.get_sealed_shelter())

    def test_pit_uses_planks_at_dawn_even_if_last_pick_broke_during_entry(self):
        for pickaxes in (0, 1):
            with self.subTest(pickaxes=pickaxes):
                blocks = _flat_terrain()
                if pickaxes:
                    blocks[(0, 63, 0)] = "stone"
                w = _FragilePickShelterWorld(blocks, pickaxes=pickaxes)
                w.items.update(dirt=0, oak_planks=1, cobblestone=16)
                ex, state = w.session()
                skill = NightShelter(poll_interval_s=0.0)
                drive(skill, ex, state)
                self.assertEqual(w.items["wooden_pickaxe"], 0)
                self.assertEqual([args["item"] for op, args in w.calls if op == "place"], ["oak_planks"])
                self.assertNotIn((0, 63, 0), w.blocks)
                self.assertEqual(skill.verify_done(state), "")

    def test_small_spawn_sandbar_uses_only_supported_sand_below_feet(self):
        for terrain_case in ("shallow", "layered", "skeleton", "hollow"):
            with self.subTest(terrain=terrain_case):
                beach = {(x, z) for x in range(-4, 5) for z in range(-4, 5) if x*x + z*z <= 16}
                terrain = {(x, 63, z): "sand" if (x, z) in beach else "water"
                           for x in range(-5, 6) for z in range(-5, 6)}
                if terrain_case == "layered":
                    terrain.update({(x, 62, z): "sand" for x, z in beach})
                    terrain.update({(x, 61, z): "sandstone" for x, z in beach})
                elif terrain_case != "hollow":
                    terrain.update({(x, 62, z): "sandstone" for x, z in beach})
                w = _ShelterGridWorld(blocks=terrain)
                mobs = (("zombie", 12), ("skeleton", 15)) if terrain_case == "skeleton" else (("zombie", 12),)
                w.set_dawn(18000, *mobs)
                w._tod_seq = [18000] * 36 + [23600]
                ex, state = w.session()
                memo_for(state).set_spawn(state.pos)
                skill = NightShelter(poll_interval_s=0.0)
                if terrain_case in ("skeleton", "hollow"):
                    with self.assertRaises(NightShelterSiteBlocked):
                        drive(skill, ex, state)
                    self.assertFalse(any(op in ("dig", "place") for op, _ in w.calls))
                    continue

                place = w.place

                def land_on_placed_sand(item, pos, *, stop_on=None):
                    self.assertTrue(w.st["jumping"])
                    self.assertEqual(w.st["pos"][1], pos[1])
                    self.assertEqual(w.blocks[(pos[0], pos[1] - 1, pos[2])], "sand")
                    w.st["pos"][1] = pos[1] + 1.0
                    return place(item, pos, stop_on=stop_on)

                with patch.object(w, "place", side_effect=land_on_placed_sand):
                    steps = drive(skill, ex, state)
                sources = [tuple(args["pos"]) for op, args in w.calls if op == "dig"]
                placed = [tuple(args["pos"]) for op, args in w.calls if op == "place"]
                self.assertEqual(len(sources), 3)
                self.assertTrue(all((x, z) in beach and (x, z) != (0, 0) and y == 63 for x, y, z in sources))
                self.assertEqual([cell[1] for cell in placed], [64, 65, 66])
                self.assertTrue(all(cell[::2] == placed[0][::2] for cell in placed))
                self.assertGreaterEqual(max(map(abs, placed[0][::2])), 2)
                self.assertEqual(w.blocks[(0, 63, 0)], "sand")
                self.assertEqual(w.st["pos"][1], 64.0)
                self.assertEqual(w.blocks[(math.floor(w.st["pos"][0]), 63, math.floor(w.st["pos"][2]))], "sand")
                self.assertIn("shelter_wait", [step["op"] for step in steps])
                self.assertFalse(w.st["jumping"])
                self.assertIsNone(state.get_sealed_shelter())
                self.assertEqual(skill.verify_done(state), "")

    def test_spawn_sandbar_uses_connected_soft_high_ground_beyond_twelve(self):
        terrain = {(x, 63, z): "sand" for x in range(-2, 14) for z in range(-2, 3)}
        terrain.update({(x, 62, z): "sandstone" for x, _, z in tuple(terrain)})
        terrain.update({(x, y, z): "dirt" for x in range(14, 17) for y in range(61, 65) for z in range(-2, 3)})
        terrain.update({(x, 60, z): "stone" for x in range(14, 17) for z in range(-2, 3)})
        w = _ShelterGridWorld(blocks=terrain, tod_seq=[18000] * 30 + [23600])
        ex, state = w.session()
        memo_for(state).set_spawn(state.pos)
        steps = drive(NightShelter(poll_interval_s=0.0), ex, state)
        x, y, z = steps[0]["pos"]
        self.assertGreater(x, 12.5)
        self.assertEqual(y, 65.0)
        self.assertEqual(next(step["pos"] for step in steps if step["op"] == "dig"),
                         [math.floor(x), 64, math.floor(z)])
        self.assertEqual(w.blocks[(0, 63, 0)], "sand")
        self.assertEqual({args["item"] for op, args in w.calls if op == "place"}, {"dirt"})

    def test_spawn_ring_can_build_removable_surface_cover_without_digging_spawn_column(self):
        terrain = {(x, y, z): "sand" if y == 63 else "sandstone"
                   for x in range(-2, 3) for z in range(-2, 3) for y in (62, 63)}
        terrain.update({(3, y, z): "stone" for y in range(64, 67) for z in range(-2, 3)})
        terrain[(2, 66, 0)] = "stone"
        w = _ShelterGridWorld(blocks=terrain, items={"dirt": 8}, tod_seq=[18000] * 30 + [23600])
        ex, state = w.session()
        memo_for(state).set_spawn(state.pos)
        skill = NightShelter(poll_interval_s=0.0)
        steps = drive(skill, ex, state)
        self.assertEqual(steps[0]["pos"], [2.5, 64.0, 0.5])
        self.assertTrue(all(y >= 64 and (x, z) != (0, 0) for op, args in w.calls
                            if op in ("dig", "place") for x, y, z in [args["pos"]]))
        self.assertEqual({args["item"] for op, args in w.calls if op == "place"}, {"dirt"})
        self.assertIsNone(state.get_sealed_shelter())
        self.assertEqual(skill.verify_done(state), "")

    def test_pickless_colored_terracotta_shelters_beyond_twelve(self):
        for natural in (False, True):
            with self.subTest(natural=natural):
                blocks = {(x, y, z): "orange_terracotta"
                          for x in range(-2, 17) for y in range(60, 64) for z in range(-2, 3)}
                if natural:
                    blocks.update({(15, y, z): "orange_terracotta" for y in (64, 65, 66) for z in (-1, 0, 1)})
                else:
                    blocks.update({(x, y, z): "dirt" for x in (14, 15, 16) for y in (61, 62, 63) for z in (-1, 0, 1)})
                w = _ShelterGridWorld(blocks=blocks, tod_seq=[18000] * 20 + [23600])
                ex, state = w.session()
                skill = NightShelter(poll_interval_s=0.0)
                steps = drive(skill, ex, state)
                self.assertEqual(steps[0]["op"], "move_to")
                self.assertGreater(steps[0]["pos"][0], 13.0)
                self.assertIn("shelter_wait", [step["op"] for step in steps])
                if natural:
                    self.assertFalse(any(op in ("dig", "place") for op, _ in w.calls))
                    self.assertIsNone(state.get_sealed_shelter())
                else:
                    self.assertEqual({args["item"] for op, args in w.calls if op == "place"}, {"dirt"})
                self.assertEqual(skill.verify_done(state), "")

    def test_pickless_badlands_retries_at_same_stance_then_repositions_and_backs_off(self):
        terrain = {(x, y, z): "terracotta"
                   for x in range(-4, 5) for z in range(-4, 5) for y in range(60, 64)}
        w = _ShelterGridWorld(blocks=terrain, tod_seq=[18000])
        w.st["health"] = 13
        ex, state = w.session()
        now = time.monotonic()
        with patch("mcagent.skills.night_shelter.time") as clock:
            clock.monotonic.return_value = now
            self._assert_badlands_site_backoff(w, ex, state, clock)

    def _assert_badlands_site_backoff(self, w, ex, state, clock):
        planner = RulePlanner(min_verified="offline", clock=clock.monotonic)
        first = planner.choose(state).skill
        self.assertIsInstance(first, NightShelter)
        with self.assertRaises(NightShelterSiteBlocked) as failed:
            drive(first, ex, state)
        planner.record_environment_block(first, failed.exception, state)
        self.assertEqual(w.calls, [])

        self.assertNotIsInstance(planner.choose(state).skill, NightShelter)
        clock.monotonic.return_value += 20
        second = planner.choose(state).skill
        self.assertIsInstance(second, NightShelter)
        with self.assertRaisesRegex(Replan, "两次避险预检无解"):
            drive(second, ex, state)
        self.assertEqual([op for op, _ in w.calls], ["move_to"])
        self.assertNotEqual(w.st["pos"], [0.5, 64.0, 0.5])
        for _ in range(25):
            self.assertNotIsInstance(planner.choose(state).skill, NightShelter)
        clock.monotonic.return_value += 76
        self.assertIsInstance(planner.choose(state).skill, NightShelter)

    def test_pickless_rock_skips_unsafe_sites_then_digs_soft_ground_ten_blocks_away(self):
        blocks = {(x, y, z): "stone" for x in range(-12, 14) for y in range(60, 64) for z in range(-2, 3)}
        for x in (-8, 6, 10, 11, 12, 13):
            for y in (61, 62, 63):
                blocks[(x, y, 0)] = "dirt"
        blocks[(6, 65, 0)] = "stone"
        w = _ShelterGridWorld(blocks=blocks, items={"cobblestone": 9})
        w.set_dawn(18000, ("zombie", -9))
        w._tod_seq = [18000] * 20 + [23600]
        ex, state = w.session()
        original_move = w.move_to

        def move(*args, **kwargs):
            result = original_move(*args, **kwargs)
            if w.st["pos"][0] > 9:
                w.st["nearest_hostile"] = None
            return result

        with patch.object(w, "move_to", side_effect=move):
            steps = drive(NightShelter(poll_interval_s=0.0), ex, state)
        self.assertEqual((steps[0]["op"], steps[0]["pos"]), ("move_to", [10.5, 64.0, 0.5]))
        self.assertEqual(next(s["pos"] for s in steps if s["op"] == "dig"), [10, 63, 0])
        self.assertIn(("place", {"item": "dirt", "pos": [10, 63, 0]}), w.calls)

    def test_pickless_rock_boxes_in_place_or_next_door_with_four_removable_blocks(self):
        for x in (0, 1):
            with self.subTest(box_x=x):
                blocks = {(a, 63, z): "stone" for a in range(-2, 4) for z in range(-2, 3)}
                natural = {(x, 66, 0), (x + 1, 64, 0), (x + 1, 65, 0), (x, 64, -1), (x, 65, -1)}
                blocks.update(dict.fromkeys(natural, "stone"))
                w = _ShelterGridWorld(blocks=blocks, items={"oak_planks": 4, "cobblestone": 5},
                                      tod_seq=[18000] * 20 + [23600])
                ex, state = w.session()
                skill = NightShelter(poll_interval_s=0.0)
                steps = drive(skill, ex, state)
                if x:
                    self.assertEqual((steps[0]["op"], steps[0]["pos"]), ("move_to", [1.5, 64.0, 0.5]))
                else:
                    self.assertEqual(steps[0]["op"], "place")
                self.assertEqual([args["item"] for op, args in w.calls if op == "place"], ["oak_planks"] * 4)
                self.assertEqual(sum(op == "dig" for op, _ in w.calls), 2)
                self.assertTrue(all(w.blocks[cell] == "stone" for cell in natural))
                self.assertIsNone(state.get_sealed_shelter())
                self.assertEqual(skill.verify_done(state), "")

    def test_surface_box_records_actual_material_without_adding_a_pick_requirement(self):
        roof, wall = (0, 66, 0), (1, 64, 0)
        blocks = {(x, 63, z): "stone" for x in range(-2, 3) for z in range(-2, 3)}
        blocks[roof] = blocks[wall] = "stone"
        missing = {(dx, y, dz) for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1))
                   for y in (64, 65)} - {wall}

        class SwappingWorld(_ShelterGridWorld):
            def place(self, item, pos=None, *, stop_on=None):
                self.requested.append(item)
                return super().place("cobblestone", pos, stop_on=stop_on)

        for dirt, cobble_planned in ((3, True), (10, False)):
            with self.subTest(cobble_planned=cobble_planned):
                # Fewer than four soft blocks selects the expanded box, which
                # can already use rock without a pick (exit digs do not collect).
                world = SwappingWorld(blocks=blocks.copy(), items={"dirt": dirt, "cobblestone": 7},
                                      tod_seq=[18000])
                world.requested = []
                ex, state = world.session()
                shelter = NightShelter(max_wait_s=0, poll_interval_s=0)
                if not cobble_planned:
                    with self.assertRaises(Replan):
                        drive(shelter, ex, state)
                    self.assertIsNone(state.get_sealed_shelter())
                    self.assertEqual(world.requested, ["dirt"])
                    continue

                drive(shelter, ex, state)
                info = state.get_sealed_shelter()
                self.assertTrue(state.is_in_sealed_shelter())
                self.assertEqual(info["kind"], "surface_box")
                self.assertEqual(world.requested, ["dirt"] * len(missing))
                self.assertEqual(info["exit_plan"]["placed"], dict.fromkeys(missing, "cobblestone"))
                self.assertTrue(all(world.blocks[cell] == "cobblestone" for cell in missing))

                world.set_dawn(23600)
                drive(NightShelter(poll_interval_s=0), ex, state)
                self.assertIsNone(state.get_sealed_shelter())
                self.assertEqual(world.blocks[roof], "stone")
                self.assertEqual(world.blocks[wall], "stone")

    def test_pickless_rock_cannot_box_below_hard_block_stock_floor(self):
        blocks = {(x, y, z): "stone" for x in range(-2, 3) for y in range(60, 64) for z in range(-2, 3)}
        w = _ShelterGridWorld(blocks=blocks, items={"cobblestone": 9})
        ex, state = w.session()
        with self.assertRaises(NightShelterSiteBlocked):
            drive(NightShelter(poll_interval_s=0.0), ex, state)
        self.assertEqual(w.calls, [])

    def test_pickless_rock_finds_high_cover_when_low_stone_fills_scan(self):
        # Solid ribs are exposed to the air gaps between them. The closest
        # 500 scan hits are all below the ledge even though it is just 6 blocks away.
        blocks = {
            (x, y, z): "stone" for x in range(-16, 17) if x % 3
            for z in range(-16, 17) for y in range(55, 63)
        }
        blocks.update({(x, 63, z): "stone" for x in range(-16, 17) for z in range(-16, 17)})
        blocks.update(dict.fromkeys(((3, 64, 0), (4, 65, 0), (5, 66, 0), (6, 66, 0)), "oak_planks"))
        blocks.update(dict.fromkeys(((7, 67, 0), (7, 68, 0), (6, 69, 0)), "stone"))
        world = _ShelterGridWorld(blocks=blocks, tod_seq=[18000] * 20 + [23600])
        ex, state = world.session()

        skill = NightShelter(poll_interval_s=0)
        steps = self._drive_to_night_work(skill, ex, state)

        self.assertEqual(steps[0]["pos"], [6.5, 67.0, 0.5])
        self.assertTrue(any(s["result"]["mode"] == "natural_cover" for s in steps if s["op"] == "shelter_wait"))
        self.assertEqual(ex.acts, ["move_to"])
        self.assertEqual(skill.verify_done(state), "")

    @staticmethod
    def _drive_to_night_work(skill, ex, state):
        now = 100.0

        def sleep(seconds):
            nonlocal now
            now += seconds

        with patch("mcagent.skills.night_shelter.time") as clock:
            clock.monotonic.side_effect = lambda: now
            clock.sleep.side_effect = sleep
            return drive(skill, ex, state)

    def test_productive_shelter_handoff_keeps_seal_then_resumes_exit_at_dawn(self) -> None:
        w = _ShelterGridWorld(
            blocks=_flat_terrain(), items={"dirt": 4, "stone_pickaxe": 1}, tod_seq=[18000],
        )
        ex, state = w.session()
        first = NightShelter()
        steps = self._drive_to_night_work(first, ex, state)
        self.assertEqual(first.verify_done(state), "")
        self.assertTrue(state.is_in_sealed_shelter())
        seal = tuple(state.get_sealed_shelter()["cap"])
        self.assertEqual(w.blocks[seal], "dirt")
        self.assertNotIn("move_to", [step["op"] for step in steps])
        self.assertIn("shelter_wait", [step["op"] for step in steps])

        planner = RulePlanner(min_verified="offline")
        self.assertEqual(planner.choose(state).skill.name, "mine_stone")
        w.set_dawn(23550, ("zombie", 6.0))
        state.refresh_status(w, max_age_s=0)
        leave = planner.choose(state).skill
        self.assertIsInstance(leave, NightShelter)
        with patch("mcagent.skills.night_shelter.time.sleep"):
            self._assert_waits_sealed(w, ex, state, leave)
        w.set_dawn(23920)
        # The default wait interval caches status briefly; publish the new dawn sample.
        state.refresh_status(w, max_age_s=0)
        steps = drive(leave, ex, state)
        self.assertNotIn("place", [step["op"] for step in steps])
        self.assertNotIn(seal, w.blocks)
        self.assertIsNone(state.get_sealed_shelter())

    def test_injured_shelter_occupant_does_not_work_or_open_early(self) -> None:
        w = _ShelterGridWorld(
            blocks=_flat_terrain(), items={"dirt": 4, "stone_pickaxe": 1},
            tod_seq=[18000] * 9 + [23600],
        )
        w.st["health"] = 13.0
        ex, state = w.session()
        sk = NightShelter(poll_interval_s=0.0)
        steps = drive(sk, ex, state)
        self.assertIn("shelter_wait", [step["op"] for step in steps])
        self.assertIsNone(state.get_sealed_shelter())
        self.assertEqual(sk.verify_done(state), "")

    def test_shelter_mining_leaves_cap_protected_rock_and_fluid_barrier_intact(self) -> None:
        blocks = _flat_terrain(y3_block="stone")
        blocks[0, 61, 0] = "dirt"
        protected = (-1, 61, 0)
        barrier = (0, 61, -1)
        blocks[0, 60, -1] = "lava"
        world = _ShelterGridWorld(blocks=blocks, items={"dirt": 4, "stone_pickaxe": 1}, tod_seq=[18000])
        ex, state = world.session()
        self._drive_to_night_work(NightShelter(), ex, state)
        seal = tuple(state.get_sealed_shelter()["cap"])
        memo_for(state).mark_protected(protected, dimension="overworld")

        mine = RulePlanner().choose(state).skill
        steps = drive(mine, ex, state)
        self.assertGreater(state.count("cobblestone"), 0)
        self.assertFalse(any(step["op"] in ("move_to", "place") for step in steps))
        self.assertEqual(world.blocks[protected], "stone")
        self.assertEqual(world.blocks[barrier], "stone")
        self.assertEqual(world.blocks[seal], "dirt")
        self.assertTrue(state.is_in_sealed_shelter())

    def _sealed_work_face(self, *layers):
        # One diggable face at eye height; bedrock backs the sides and seals the roof.
        blocks = {(x, y, z): "bedrock"
                  for x in range(-1, len(layers) + 2) for y in range(63, 67) for z in range(-1, 2)}
        del blocks[0, 64, 0], blocks[0, 65, 0]
        blocks.update({(x, 65, 0): name for x, name in enumerate(layers, 1)})
        world = _ShelterGridWorld(
            blocks=blocks, items={"stone_pickaxe": 1, "cobblestone": 23, "coal": 2}, tod_seq=[18000],
        )
        ex, state = world.session()
        state.set_sealed_shelter({
            "pos": state.pos, "dim": "overworld", "kind": "dig3_fill1", "cap": (0, 66, 0),
            "exit_cells": ((-1, 65, 0),), "exit_plan": {"seal_cells": ((0, 66, 0),)},
        })
        return world, ex, state

    def test_shelter_mining_exhausts_dirt_face_and_stops_dispatch(self) -> None:
        for count in (1, 12):
            with self.subTest(count=count):
                world, ex, state = self._sealed_work_face("dirt")
                planner = RulePlanner()
                self.assertEqual(planner.choose(state).skill.name, "mine_stone")
                with self.assertRaises(EnvBlocked) as failure:
                    drive(REGISTRY["mine_stone"](count=count), ex, state)
                self.assertEqual(failure.exception.missing_predicate, "covered_mining_face")
                self.assertEqual(failure.exception.wake_on, "cell_or_inventory_changed")
                self.assertNotIn((1, 65, 0), world.blocks)
                self.assertEqual(state.count("cobblestone"), 23)
                self.assertEqual(state.count("coal"), 2)
                info = state.get_sealed_shelter()
                self.assertTrue(info["mining_exhausted"])
                self.assertTrue(state.is_in_sealed_shelter())
                self.assertNotIn("mine_stone", [name for name, _ in shelter_work_candidates(state, info)])
                waiting = planner.choose(state).skill
                self.assertIsInstance(waiting, NightShelter)
                self.assertFalse(waiting.step(ex, state))
                self.assertEqual(waiting.last["op"], "shelter_wait")

    def test_shelter_soft_budget_waits_for_safe_rock_despite_inventory_and_cooldown(self) -> None:
        world, ex, state = self._sealed_work_face("dirt", "dirt")
        planner = RulePlanner()
        mine = REGISTRY["mine_stone"](count=1)
        with (
            patch("mcagent.skills.shelter_work.monotonic", return_value=100.0),
            patch("mcagent.skills.night_shelter.time") as clock,
        ):
            with self.assertRaises(EnvBlocked) as blocked:
                drive(mine, ex, state)
            planner.record_environment_block(mine, blocked.exception, state)
            with patch("mcagent.skills.base.time.time", return_value=100.0):
                mine.mark_failed(cooldown_s=20)

            world.items["paper"] = 1
            state.set_inventory(world.inventory())
            with patch("mcagent.skills.base.time.time", return_value=150.0):
                self.assertFalse(mine.is_cooling())
                wait = planner.choose(state).skill
            self.assertIsInstance(wait, NightShelter)
            self.assertIsNotNone(planner.environment_block(mine.goal))

            clock.monotonic.return_value = 150.0
            self._assert_waits_sealed(world, ex, state, wait)
            clock.monotonic.return_value = 170.0
            self._assert_waits_sealed(world, ex, state, wait)
            self.assertEqual(ex.acts, ["dig"])
            self.assertEqual(world.blocks[2, 65, 0], "dirt")

            # A rock next to a fluid is not evidence that indoor mining can resume.
            world.blocks[2, 65, 0] = "stone"
            world.blocks[2, 64, 0] = "lava"
            clock.monotonic.return_value = 200.0
            self._assert_waits_sealed(world, ex, state, wait)
            self.assertIsInstance(planner.choose(state).skill, NightShelter)

            world.blocks[2, 64, 0] = "bedrock"
            clock.monotonic.return_value = 250.0
            self.assertEqual(drive(wait, ex, state), [])
            self.assertEqual(ex.acts, ["dig"])
            mine = planner.choose(state).skill
            self.assertEqual(mine.name, "mine_stone")
            before = world.items.copy()
            drive(mine, ex, state)
            self.assertEqual(mine.verify_done(state, before), "")
            self.assertEqual(state.count("cobblestone"), 24)
            self.assertEqual(world.blocks[0, 66, 0], "bedrock")

    def test_shelter_soft_budget_does_not_block_other_work_or_new_shelter(self) -> None:
        world, ex, state = self._sealed_work_face("dirt", "dirt")
        planner = RulePlanner()
        mine = REGISTRY["mine_stone"](count=1)
        with self.assertRaises(EnvBlocked) as blocked:
            drive(mine, ex, state)
        planner.record_environment_block(mine, blocked.exception, state)

        world.items.update(stick=2, crafting_table=1, raw_iron=1, furnace=1)
        state.set_inventory(world.inventory())
        work = list(shelter_work_candidates(state, state.get_sealed_shelter()))
        self.assertIn(("craft_gear", {"item": "stone_sword"}), work)
        self.assertIn(("smelt_shelter_iron", {}), work)
        self.assertNotIn(("mine_stone", {"count": 12}), work)

        # A newly sealed position in the same chunk must not inherit the old goal block.
        new_pos = [0.5, 64.0, 4.5]
        state.set_inventory({"items": [{"name": "stone_pickaxe", "count": 1}]})
        state.set_status({**state.snapshot(), "pos": new_pos})
        state.set_sealed_shelter({"pos": new_pos, "dim": "overworld", "cap": (0, 66, 4)})
        self.assertEqual(planner.choose(state).skill.name, "mine_stone")

    def _pause_mining_after_first_cut(self, world, ex, state):
        mine = RulePlanner().choose(state).skill
        self.assertEqual(mine.name, "mine_stone")
        dig = world.dig

        def dig_then_lose_health(pos, collect=True, *, stop_on=None):
            result = dig(pos, collect=collect, stop_on=stop_on)
            world.st["health"] = 13
            return result

        start = len(ex.acts)
        with patch.object(world, "dig", side_effect=dig_then_lose_health):
            with self.assertRaisesRegex(Replan, "health"):
                drive(mine, ex, state)
        self.assertEqual(ex.acts[start:].count("dig"), 1)
        return mine

    def test_shelter_mining_waits_for_consecutive_fresh_safe_samples(self) -> None:
        world, ex, state = self._sealed_work_face("stone", "coal_ore")
        planner = RulePlanner()
        mine = self._pause_mining_after_first_cut(world, ex, state)
        with patch("mcagent.skills.base.time.time", return_value=100.0):
            mine.mark_failed(cooldown_s=10)
        with patch("mcagent.skills.base.time.time", return_value=120.0):
            self.assertFalse(mine.is_cooling())
            wait = planner.choose(state).skill
        self.assertIsInstance(wait, NightShelter)
        cap = (0, 66, 0)
        with patch("mcagent.skills.night_shelter.time") as clock:
            clock.monotonic.return_value = 100.0
            self._assert_waits_sealed(world, ex, state, wait)

            world.st["health"] = 20  # Only a fresh read of the world will find this.
            for now in (115.0, 118.0):
                clock.monotonic.return_value = now
                self._assert_waits_sealed(world, ex, state, wait)
                self.assertIsInstance(planner.choose(state).skill, NightShelter)

            # A short unsafe state observed between the work checks invalidates the first sample.
            world.st["health"] = 13
            state.refresh_status(world, max_age_s=0)
            clock.monotonic.return_value = 119.0
            self._assert_waits_sealed(world, ex, state, wait)
            world.st["health"] = 20
            clock.monotonic.return_value = 130.0
            self._assert_waits_sealed(world, ex, state, wait)
            self.assertIsInstance(planner.choose(state).skill, NightShelter)

            del world.blocks[cap]
            clock.monotonic.return_value = 145.0
            self.assertFalse(wait.step(ex, state))
            self.assertEqual(wait.last["op"], "shelter_wait")
            world.blocks[cap] = "bedrock"
            clock.monotonic.return_value = 160.0
            self._assert_waits_sealed(world, ex, state, wait)
            self.assertIsInstance(planner.choose(state).skill, NightShelter)
            self.assertEqual(world.blocks[2, 65, 0], "coal_ore")

            clock.monotonic.return_value = 175.0
            self.assertEqual(drive(wait, ex, state), [])
        mine = planner.choose(state).skill
        self.assertEqual(mine.name, "mine_stone")
        drive(mine, ex, state)
        self.assertEqual(state.count("coal"), 3)
        self.assertEqual(world.blocks[cap], "bedrock")

    def test_shelter_mining_pause_does_not_block_static_work_or_new_shelter(self) -> None:
        world, ex, state = self._sealed_work_face("stone", "stone")
        self._pause_mining_after_first_cut(world, ex, state)
        world.st["health"] = 20
        state.refresh_status(world, max_age_s=0)
        world.items.update(stick=2, crafting_table=1, raw_iron=1, furnace=1)
        state.set_inventory(world.inventory())
        info = state.get_sealed_shelter()
        work = list(shelter_work_candidates(state, info))
        self.assertIn(("craft_gear", {"item": "stone_sword"}), work)
        self.assertIn(("smelt_shelter_iron", {}), work)
        self.assertNotIn(("mine_stone", {"count": 12}), work)
        planner = RulePlanner(min_verified="offline")
        self.assertEqual(planner.choose(state).skill.name, "craft_gear")
        del world.items["stick"]
        state.set_inventory(world.inventory())
        self.assertEqual(planner.choose(state).skill.name, "smelt_shelter_iron")

        new_pos = [0.5, 64.0, 4.5]
        state.set_inventory({"items": [{"name": "stone_pickaxe", "count": 1}]})
        state.set_status({**state.snapshot(), "pos": new_pos})
        state.set_sealed_shelter({**info, "pos": new_pos, "cap": (0, 66, 4),
                                  "exit_plan": {"seal_cells": ((0, 66, 4),)}})
        self.assertEqual(RulePlanner().choose(state).skill.name, "mine_stone")

    def test_shelter_mining_pause_does_not_delay_dawn_or_physical_escape(self) -> None:
        for emergency in (False, True):
            with self.subTest(emergency=emergency):
                world = _ShelterGridWorld(
                    blocks=_flat_terrain(y3_block="stone"),
                    items={"stone_pickaxe": 1, "dirt": 4}, tod_seq=[18000],
                )
                world.blocks[0, 61, 0] = "dirt"
                ex, state = world.session()
                self._drive_to_night_work(NightShelter(), ex, state)
                self._pause_mining_after_first_cut(world, ex, state)
                cap = tuple(state.get_sealed_shelter()["cap"])
                if emergency:
                    world.st["in_water"] = True
                else:
                    world.set_dawn(23600)
                state.refresh_status(world, max_age_s=0)
                leave = RulePlanner().choose(state).skill
                self.assertIsInstance(leave, NightShelter)
                steps = drive(leave, ex, state)
                self.assertNotIn("shelter_wait", [step["op"] for step in steps])
                self.assertNotIn(cap, world.blocks)
                self.assertIsNone(state.get_sealed_shelter())

    def test_shelter_mining_pause_is_not_inherited_after_reconnect(self) -> None:
        world, ex, state = self._sealed_work_face("stone", "stone")
        self._pause_mining_after_first_cut(world, ex, state)
        world.st["health"] = 20
        ready = world.status()
        state.set_status(ready)
        planner = RulePlanner()
        self.assertIsInstance(planner.choose(state).skill, NightShelter)

        loop = MainLoop(world, state, ex, CampaignPlanner(), log=lambda *_: None, sleep=lambda _: None)
        disconnected = ApiError("not_connected", "connection lost")
        with (
            patch.object(world, "status", side_effect=[disconnected, ready]),
            patch.object(world, "ensure_connected", create=True),
        ):
            loop._recover_guarded({}, disconnected)
        self.assertEqual(planner.choose(state).skill.name, "mine_stone")

    def test_shelter_mining_can_continue_after_budget_reveals_stone(self) -> None:
        world, ex, state = self._sealed_work_face("dirt", "stone")
        with self.assertRaisesRegex(Replan, "已露出可采石面") as failure:
            drive(REGISTRY["mine_stone"](count=1), ex, state)
        self.assertNotIsInstance(failure.exception, EnvBlocked)
        self.assertNotIn((1, 65, 0), world.blocks)
        self.assertEqual(world.blocks[2, 65, 0], "stone")
        mine = RulePlanner().choose(state).skill
        self.assertEqual(mine.name, "mine_stone")
        before = world.items.copy()
        drive(mine, ex, state)
        self.assertEqual(mine.verify_done(state, before), "")

    def test_shelter_mining_replans_when_rock_breaks_without_pickup(self) -> None:
        world, ex, state = self._sealed_work_face("stone", "stone")
        dig = world.dig

        def dig_without_pickup(pos, collect=True, *, stop_on=None):
            return dig(pos, collect=False, stop_on=stop_on)

        with patch.object(world, "dig", side_effect=dig_without_pickup):
            with self.assertRaisesRegex(Replan, "洞内采矿掉落物未入包"):
                drive(REGISTRY["mine_stone"](count=1), ex, state)
        self.assertNotIn((1, 65, 0), world.blocks)
        self.assertEqual(state.count("cobblestone"), 23)
        self.assertFalse(state.get_sealed_shelter().get("mining_exhausted"))

    def test_shelter_mining_stone_and_ore_drops_pass_postcondition(self) -> None:
        for rock, drop, count in (("stone", "cobblestone", 12), ("deepslate", "cobbled_deepslate", 1),
                                  ("coal_ore", "coal", 12), ("iron_ore", "raw_iron", 12)):
            with self.subTest(rock=rock):
                world, ex, state = self._sealed_work_face(rock)
                before = world.items.copy()
                mine = REGISTRY["mine_stone"](count=count)
                drive(mine, ex, state)
                self.assertEqual(state.count(drop), before.get(drop, 0) + 1)
                self.assertEqual(mine.verify_done(state, before), "")
                self.assertFalse(state.get_sealed_shelter().get("mining_exhausted"))

    def test_cap_timeout_with_landed_block_does_not_place_again(self) -> None:
        w = _CapPlacementWorld(first="landed", items={"dirt": 2, "cobblestone": 2})
        ex, state = w.session()
        sk = NightShelter(max_wait_s=10, poll_interval_s=0.0)
        drive(sk, ex, state)
        self.assertEqual(sk.verify_done(state), "")
        self.assertEqual(w.failed_block_reads, [False])
        self.assertEqual(w.cap_calls, 1)
        self.assertEqual(w.items, {"dirt": 1, "cobblestone": 2})

    def test_empty_cap_retries_with_different_material(self) -> None:
        w = _CapPlacementWorld(first="empty", items={"dirt": 2, "coarse_dirt": 2})
        ex, state = w.session()
        sk = NightShelter(max_wait_s=10, poll_interval_s=0.0)
        drive(sk, ex, state)
        self.assertEqual(sk.verify_done(state), "")
        self.assertEqual(w.failed_block_reads, [False])
        self.assertEqual([args["item"] for op, args in w.calls if op == "place"], ["dirt", "coarse_dirt"])

    def test_empty_cap_retries_after_stance_change_without_diggable_spare(self) -> None:
        w = _CapPlacementWorld(first="shift", items={"dirt": 2, "cobblestone": 2})
        ex, state = w.session()
        sk = NightShelter(max_wait_s=10, poll_interval_s=0.0)
        drive(sk, ex, state)
        self.assertEqual(sk.verify_done(state), "")
        place_indices = [i for i, (op, _) in enumerate(w.calls) if op == "place"]
        first, second = place_indices
        [(op, move)] = w.calls[first + 1:second]
        self.assertEqual(op, "move_to")
        self.assertEqual(int(move["pos"][1]), 61)
        self.assertEqual(tuple(int(v // 1) for v in move["pos"]), (0, 61, 0))
        self.assertEqual(w.calls[second][1]["item"], "dirt")

    def test_second_cap_failure_is_not_retried(self) -> None:
        w = _CapPlacementWorld(first="blocked", items={"dirt": 2, "coarse_dirt": 2})
        ex, state = w.session()
        with self.assertRaisesRegex(Replan, "place_failed"):
            drive(NightShelter(max_wait_s=10, poll_interval_s=0.0), ex, state)
        self.assertEqual(w.cap_calls, 2)
        self.assertIsNone(state.get_sealed_shelter())

    def test_shallow_shelter_clears_ground_cover_before_sealing(self) -> None:
        for cover in ("short_grass", "leaf_litter"):
            with self.subTest(cover=cover):
                blocks = _flat_terrain(y3_block="stone")
                blocks[(0, 64, 0)] = cover
                w = _ShelterGridWorld(blocks=blocks, items={"dirt": 2})
                ex, state = w.session()
                sk = NightShelter(max_wait_s=10, poll_interval_s=0.0)
                steps = drive(sk, ex, state)
                cap_ops = [s for s in steps if s.get("pos") == [0, 64, 0]]
                self.assertEqual([s["op"] for s in cap_ops[:2]], ["dig", "place"])
                self.assertEqual(cap_ops[0]["result"]["dug"], cover)
                self.assertEqual(sk.verify_done(state), "")

    def test_cap_overlapping_player_head_at_adjacent_edge_recenters(self) -> None:
        w = _ShelterGridWorld(
            blocks={(1, 63, 0): "stone"}, pos=(1.15, 64, 0.5), items={"dirt": 1},
        )
        ex, state = w.session()
        drive(NightShelter()._place_cell(ex, state, "dirt", (0, 65, 0), stand_cell=(1, 64, 0), dim="overworld"), ex)
        self.assertEqual([op for op, _ in w.calls], ["move_to", "place"])
        self.assertEqual(w.blocks[(0, 65, 0)], "dirt")

    def test_occluded_cap_does_not_place_or_dig_through_roof(self) -> None:
        w = _ShelterGridWorld(blocks={(0, 66, 0): "stone"}, items={"dirt": 1})
        ex, state = w.session()
        with self.assertRaises(Replan):
            drive(NightShelter()._place_cell(ex, state, "dirt", (0, 67, 0), stand_cell=(0, 64, 0), dim="overworld"), ex)
        self.assertFalse(any(op in ("dig", "place") for op, _ in w.calls))

    def test_stops_before_next_stone_when_last_pick_breaks(self) -> None:
        for mode, first, second in (
            ("pit", (0, 63, 0), (0, 62, 0)),
            ("alcove", (1, 64, 0), (1, 65, 0)),
            ("exit", (1, 63, 0), (1, 62, 0)),
        ):
            with self.subTest(mode=mode):
                blocks = _flat_terrain()
                if mode == "alcove":
                    for x in (1, 2, 3):
                        for y in (64, 65, 66):
                            for z in (-1, 0, 1):
                                blocks[(x, y, z)] = "dirt"
                blocks[first] = blocks[second] = "stone"
                # Unknown durability permits the original rock plan, then the actual dig breaks the tool.
                w = _FragilePickShelterWorld(blocks, pickaxes=1, pick="iron_pickaxe")
                ex, state = w.session()
                error = EnvBlocked if mode == "exit" else Replan
                with self.assertRaisesRegex(error, "缺少挖掘硬方块的镐") as blocked:
                    drive(NightShelter(max_wait_s=10, poll_interval_s=0.0), ex, state)
                self.assertEqual(state.count("iron_pickaxe"), 0)
                self.assertNotIn(first, w.blocks)
                self.assertEqual(w.blocks[second], "stone")
                self.assertNotIn(("dig", {"pos": list(second)}), w.calls)
                if mode == "exit":
                    self.assertEqual(blocked.exception.wake_on, "inventory_changed")
                    self.assertTrue(state.get_sealed_shelter()["opening"])
                    self.assertFalse(NightShelter().can_start(state))
                    planner = RulePlanner(ledger=())
                    for _ in range(3):
                        hold = planner.choose(state)
                        self.assertIsNone(hold.skill)
                        self.assertEqual(hold.idle_wake_on, "inventory_changed")

    def test_replaces_broken_pick_without_leaving_the_opening_stair(self) -> None:
        for portable in (False, True):
            with self.subTest(portable=portable):
                blocks = _flat_terrain()
                blocks[(2, 63, 0)] = blocks[(3, 64, 0)] = "stone"
                table = (2, 64, 1)
                if not portable:
                    blocks[table] = "crafting_table"
                w = _FragilePickShelterWorld(blocks, pickaxes=1)
                ex, state = w.session()
                w.st["pos"] = [1.5, 62.0, 0.5]
                for cell in ((1, 62, 0), (1, 63, 0)):
                    w.blocks.pop(cell)
                state.set_sealed_shelter({
                    "kind": "dig3_fill1", "dim": "overworld", "pos": [0, 61, 0],
                    "cap": [0, 63, 0], "entrance": (0, 64, 0), "exit_plan": {"mode": "dig3_fill1"},
                    "exit_cells": ((1, 62, 0), (2, 63, 0), (3, 64, 0)),
                    "opening": True, "dawn_exit": False, "exit_pick_uses": 2,
                })
                w.set_dawn(23900)
                state.refresh_status(w, max_age_s=0)
                leave = NightShelter()
                with self.assertRaises(EnvBlocked) as blocked:
                    drive(leave, ex, state)
                self.assertEqual(blocked.exception.wake_on, "inventory_changed")
                planner = RulePlanner(ledger=())
                planner.record_environment_block(leave, blocked.exception, state)
                self.assertFalse(NightShelter().can_start(state))
                w.items.update({"oak_planks": 3, "stick": 2})
                if portable:
                    w.items["crafting_table"] = 1
                state.set_inventory(w.inventory())
                choice = planner.choose(state)
                self.assertEqual(choice.skill.name, "craft_gear")
                self.assertEqual(choice.skill.args["item"], "wooden_pickaxe")
                steps = drive(choice.skill, ex, state)
                self.assertEqual(state.count("wooden_pickaxe"), 1)
                self.assertNotIn("move_to", [step["op"] for step in steps])
                self.assertEqual(w.st["pos"], [2.5, 63.0, 0.5])
                leave = planner.choose(state).skill
                self.assertIsInstance(leave, NightShelter)
                drive(leave, ex, state)
                self.assertNotIn((3, 64, 0), w.blocks)
                self.assertIsNone(state.get_sealed_shelter())

    def test_opening_soft_exit_stays_available_without_pick(self) -> None:
        w, ex, state, first = self._seal_flat_shelter()
        w.set_dawn(23900)
        state.refresh_status(w, max_age_s=0)
        self.assertFalse(first.step(ex, state))
        self.assertTrue(state.get_sealed_shelter()["opening"])
        first.abort()

        leave = RulePlanner(ledger=()).choose(state).skill
        self.assertIsInstance(leave, NightShelter)
        drive(leave, ex, state)
        self.assertIsNone(state.get_sealed_shelter())
        self.assertEqual(w.st["pos"], [3.5, 64.0, 0.5])

    def test_equips_same_type_spare_pick_before_next_stone(self) -> None:
        blocks = _flat_terrain()
        blocks[(0, 63, 0)] = blocks[(0, 62, 0)] = "stone"
        w = _FragilePickShelterWorld(blocks, pickaxes=2)
        ex, state = w.session()
        sk = NightShelter(max_wait_s=10, poll_interval_s=0.0)
        steps = drive(sk, ex, state)
        second_dig = next(s for s in steps if s["op"] == "dig" and s["pos"] == [0, 62, 0])
        self.assertEqual(second_dig["result"]["tool"], "wooden_pickaxe")
        self.assertEqual(sk.verify_done(state), "")

    def test_dig2_anchor_fill1_empty_handed_on_stone_y3(self) -> None:
        # 空手无镐且 y-3 为石头：自动降级为挖二 + 侧锚点 + 封顶，不困死在坑里
        w = _ShelterGridWorld(
            blocks=_flat_terrain(y3_block="stone"),
            pos=(0.5, 64.0, 0.5),
            items={},
            tod_seq=[18000, 18000, 18000, 23600, 23650],
        )
        ex, state = w.session()
        sk = NightShelter(max_wait_s=10, poll_interval_s=0.0)
        steps = drive(sk, ex, state)
        place_steps = [s for s in steps if s["op"] == "place"]
        self.assertEqual(len(place_steps), 2, "dig2_anchor_fill1 should place anchor + cap")
        self.assertEqual(sk.verify_done(state), "")

    def _seal_flat_shelter(self, *, ground="dirt", items=None):
        w = _ShelterGridWorld(blocks=_flat_terrain(y3_block=ground), items=items, tod_seq=[18000])
        ex, state = w.session()
        sk = NightShelter(max_wait_s=60, poll_interval_s=0.0)
        for _ in range(10):
            self.assertFalse(sk.step(ex, state))
            if state.get_sealed_shelter():
                return w, ex, state, sk
        self.fail("night_shelter did not seal the pit")

    def _assert_waits_sealed(self, w, ex, state, sk) -> None:
        self.assertFalse(sk.step(ex, state))
        self.assertEqual(sk.last["op"], "shelter_wait")
        self.assertTrue(state.is_in_sealed_shelter())
        self.assertNotEqual(w.get_block(state.get_sealed_shelter()["cap"])["name"], "air")

    def test_dawn_waits_for_close_zombie_even_after_burn_window(self) -> None:
        w, ex, state, sk = self._seal_flat_shelter()
        for tod in (23550, 23900):
            w.set_dawn(tod, ("zombie", 6.0))
            self._assert_waits_sealed(w, ex, state, sk)

        w.set_dawn(23920)
        drive(sk, ex, state)
        self.assertEqual(w.st["pos"], [3.5, 64.0, 0.5])
        self.assertIsNone(state.get_sealed_shelter())

    def test_dawn_tracks_zombie_at_g142_distance_even_behind_closer_creeper(self) -> None:
        w, ex, state, sk = self._seal_flat_shelter(items={"shield": 1, "iron_sword": 1})
        w.set_dawn(23501, ("zombie", 14.5))
        self._assert_waits_sealed(w, ex, state, sk)
        w.set_dawn(23890, ("creeper", 13.0), ("zombie", 14.5))
        self._assert_waits_sealed(w, ex, state, sk)

        w.set_dawn(23920, ("zombie", 14.5))
        steps = drive(sk, ex, state)
        self.assertEqual([s["op"] for s in steps[:3]], ["equip", "equip", "dig"])
        self.assertEqual(w.st["offhand"]["name"], "shield")
        self.assertEqual(w.st["held"]["name"], "iron_sword")
        self.assertEqual(w.st["pos"], [-2.5, 64.0, 0.5])

    def test_dawn_timeout_arms_before_cap_and_reroutes_both_depths(self) -> None:
        for ground, dx, expected_x in (("dirt", 6.0, -2.5), ("stone", -6.0, 2.5)):
            with self.subTest(ground=ground), patch("mcagent.skills.night_shelter.time") as clock:
                clock.monotonic.return_value = 100.0
                gear = {"shield": 1, "wooden_sword": 1, "iron_sword": 1}
                w, ex, state, sk = self._seal_flat_shelter(ground=ground, items=gear)
                cap = state.get_sealed_shelter()["cap"]
                w.set_dawn(23550, ("creeper", dx))
                self._assert_waits_sealed(w, ex, state, sk)
                clock.monotonic.return_value = 124.9
                self._assert_waits_sealed(w, ex, state, sk)
                clock.monotonic.return_value = 125.0
                steps = drive(sk, ex, state)

                self.assertEqual([(s["item"], s["slot"]) for s in steps[:2]],
                                 [("shield", "off-hand"), ("iron_sword", "hand")])
                self.assertEqual((steps[2]["op"], steps[2]["pos"]), ("dig", cap))
                self.assertEqual(w.st["pos"], [expected_x, 64.0, 0.5])

    def test_dawn_reroute_rejects_lava_at_opposite_exit(self) -> None:
        w, ex, state, sk = self._seal_flat_shelter()
        w.blocks[(-3, 65, 0)] = "lava"
        w.set_dawn(23920, ("creeper", 13.0))
        drive(sk, ex, state)
        x, y, z = w.st["pos"]
        self.assertEqual((x, y, abs(z - 0.5)), (0.5, 64.0, 3.0))
        self.assertEqual(w.blocks[(-3, 65, 0)], "lava")

    def test_dawn_reroute_resumes_from_the_alternate_stair(self) -> None:
        w, ex, state, sk = self._seal_flat_shelter()
        w.set_dawn(23920, ("creeper", 13.0))
        for _ in range(10):
            self.assertFalse(sk.step(ex, state))
            if sk.last["op"] == "move_to":
                break
        self.assertEqual(w.st["pos"], [-0.5, 62.0, 0.5])
        sk.abort()
        w.set_dawn(23940)
        drive(NightShelter(poll_interval_s=0), ex, state)
        self.assertEqual(w.st["pos"], [-2.5, 64.0, 0.5])
        self.assertIsNone(state.get_sealed_shelter())

    def _blast_open_shelter_stair(self):
        blocks = _flat_terrain()
        del blocks[3, 63, 0]  # The recorded exit is on terrain one block below the entrance.
        world = _ShelterGridWorld(blocks=blocks, tod_seq=[18000])
        ex, state = world.session()
        shelter = NightShelter(max_wait_s=0)
        drive(shelter, ex, state)
        info = state.get_sealed_shelter()
        world.set_dawn(1000)
        opening = NightShelter()
        self.assertFalse(opening.step(ex, state))
        self.assertEqual(opening.last["pos"], info["cap"])
        opening.abort()
        # The blast removes both upper treads, leaving a level step and two one-block rises.
        for x in (1, 2):
            for y in range(60 + x, 64):
                del world.blocks[x, y, 0]
        world.st["pos"] = [0.99, 61.0, 0.5]  # Straddling the lip after the interrupted exit.
        state.refresh_status(ex.client, max_age_s=0)
        return world, ex, state

    def test_blast_damaged_stair_walks_to_surface_and_resumes_after_abort(self) -> None:
        world, ex, state = self._blast_open_shelter_stair()
        leave = RulePlanner().choose(state).skill
        self.assertIsInstance(leave, NightShelter)
        self.assertFalse(leave.step(ex, state))
        self.assertEqual(world.st["pos"], [1.5, 61.0, 0.5])
        leave.abort()

        steps = drive(NightShelter(), ex, state)
        self.assertEqual([(step["op"], step["pos"]) for step in steps], [
            ("move_to", [2.5, 62.0, 0.5]),
            ("move_to", [3.5, 63.0, 0.5]),
            ("move_to", [4.5, 64.0, 0.5]),  # Continue off the original exit tread onto open ground.
        ])
        self.assertEqual(world.st["pos"], [4.5, 64.0, 0.5])
        self.assertIsNone(state.get_sealed_shelter())

    def test_blast_damaged_stair_hands_off_without_walking_onto_unsafe_floor(self) -> None:
        for later_damage in (False, True):
            with self.subTest(later_damage=later_damage):
                world, ex, state = self._blast_open_shelter_stair()
                leave = NightShelter()
                if later_damage:
                    self.assertFalse(leave.step(ex, state))
                    self.assertEqual(world.st["pos"], [1.5, 61.0, 0.5])
                    world.blocks[2, 61, 0] = "water"  # Route changed after the first move.
                else:
                    world.blocks[1, 60, 0] = "water"  # No safe lowered first tread.
                before = list(world.st["pos"])
                calls = len(world.calls)
                with self.assertRaises(EnvBlocked):
                    drive(leave, ex, state)
                self.assertEqual(world.st["pos"], before)
                self.assertFalse(any(op in ("move_to", "dig", "place") for op, _ in world.calls[calls:]))
                self.assertIsNone(state.get_sealed_shelter())

    def test_spider_approaching_during_exit_triggers_gear_before_surface_dig(self) -> None:
        w, ex, state, sk = self._seal_flat_shelter(items={"shield": 1, "stone_sword": 1})
        w.blocks[(3, 64, 0)] = "dirt"
        w.set_dawn(23920)
        self.assertFalse(sk.step(ex, state))
        self.assertEqual(sk.last["op"], "dig")  # Already committed to this stair.
        w.set_dawn(23940, ("spider", 13.6))

        steps = drive(sk, ex, state)
        breakout = next(i for i, s in enumerate(steps) if s["op"] == "dig" and s["pos"] == [3, 64, 0])
        self.assertEqual([(s["item"], s["slot"]) for s in steps[:breakout] if s["op"] == "equip"],
                         [("shield", "off-hand"), ("stone_sword", "hand")])
        self.assertEqual(w.st["pos"], [3.5, 64.0, 0.5])

    def test_stair_first_move_recovers_with_pillar_after_clearing_both_ceilings(self) -> None:
        for shallow, error in ((True, "stalled_early"), (False, "path_not_found")):
            with self.subTest(shallow=shallow, error=error):
                w = _StalledStairShelterWorld(shallow=shallow, error=error)
                ex, state = w.session()
                sk = NightShelter(max_wait_s=10, poll_interval_s=0.0)
                drive(sk, ex, state)
                self.assertTrue(w.attempted_step)
                self.assertNotIn((0, 65, 0), w.blocks)
                self.assertNotIn((1, 65, 0), w.blocks)
                self.assertEqual(w.blocks[(0, w.pit_y, 0)], "dirt")
                self.assertEqual(w.st["pos"], [2.5 if shallow else 3.5, 64.0, 0.5])
                self.assertFalse(w.st["jumping"])
                self.assertIsNone(state.get_sealed_shelter())
                self.assertEqual(sk.verify_done(state), "")

    def test_stair_interruption_does_not_start_pillar(self) -> None:
        w = _StalledStairShelterWorld(shallow=True, error="interrupted")
        ex, state = w.session()
        with self.assertRaisesRegex(Replan, "interrupted"):
            drive(NightShelter(max_wait_s=10, poll_interval_s=0.0), ex, state)
        self.assertTrue(w.attempted_step)
        self.assertNotIn((0, w.pit_y, 0), w.blocks)
        self.assertTrue(state.get_sealed_shelter()["opening"])
        self.assertFalse(state.is_in_sealed_shelter())
        w.error = "path_not_found"
        leave = RulePlanner().choose(state).skill
        self.assertIsInstance(leave, NightShelter)
        drive(leave, ex, state)
        self.assertEqual(w.st["pos"], [2.5, 64.0, 0.5])
        self.assertIsNone(state.get_sealed_shelter())

    def test_dig2_rejects_unbreakable_shaft_ceiling_before_digging(self) -> None:
        blocks = _flat_terrain(y3_block="stone")
        blocks[(0, 65, 0)] = "bedrock"
        w = _ShelterGridWorld(blocks=blocks)
        ex, state = w.session()
        with self.assertRaises(EnvBlocked):
            drive(NightShelter(max_wait_s=10, poll_interval_s=0.0), ex, state)
        self.assertEqual(ex.acts, [])

    def test_dig2_chooses_exit_with_clearable_ceiling(self) -> None:
        blocks = _flat_terrain(y3_block="stone")
        for dx, dz in ((1, 0), (-1, 0), (0, -1)):
            blocks[(dx, 65, dz)] = "bedrock"
        w = _ShelterGridWorld(blocks=blocks)
        ex, state = w.session()
        sk = NightShelter(max_wait_s=10, poll_interval_s=0.0)
        steps = drive(sk, ex, state)
        first_step = next(s["pos"] for s in steps if s["op"] == "move_to")
        self.assertEqual(first_step, [0.5, 63.0, 1.5])
        self.assertEqual(sk.verify_done(state), "")

    def test_alcove_mode_on_hillside(self) -> None:
        blocks = _flat_terrain(y3_block="stone")
        # 在 +X 方向构建 3×3×3 实心土山坡（可供 1×2×2 侧坡壁龛挖入）
        for x in (1, 2, 3):
            for y in (64, 65, 66):
                for z in (-1, 0, 1):
                    blocks[(x, y, z)] = "dirt"
        w = _ShelterGridWorld(
            blocks=blocks,
            pos=(0.5, 64.0, 0.5),
            items={"dirt": 4},
            tod_seq=[18000, 18000, 18000, 23600, 23650],
        )
        ex, state = w.session()
        sk = NightShelter(max_wait_s=10, poll_interval_s=0.0)
        steps = drive(sk, ex, state)
        place_steps = [s for s in steps if s["op"] == "place"]
        self.assertEqual(len(place_steps), 2, "alcove should seal 2 entrance blocks")
        self.assertEqual(sk.verify_done(state), "")

    def test_alcove_changes_direction_after_unreachable_entrance(self) -> None:
        w = self._two_alcoves()
        ex, state = w.session()
        move_to = w.move_to

        def reject_east(*args, pos=None, **kwargs):
            if pos == [2.5, 64.0, 0.5]:
                raise ApiError("stalled", "east entrance rejected")
            return move_to(*args, pos=pos, **kwargs)

        with patch.object(w, "move_to", side_effect=reject_east) as move:
            self._drive_to_night_work(NightShelter(), ex, state)

        self.assertEqual([call.kwargs["pos"] for call in move.call_args_list],
                         [[2.5, 64.0, 0.5], [-1.5, 64.0, 0.5]])
        self.assertEqual(state.get_sealed_shelter()["pos"], [-2, 64, 0])
        self.assertTrue(state.is_in_sealed_shelter())

    def test_unreachable_alcoves_fall_back_to_pit_or_block_after_two_moves(self) -> None:
        for terrain in ("safe", "bedrock", "spawn"):
            with self.subTest(terrain=terrain):
                w = self._two_alcoves()
                if terrain == "bedrock":
                    w.blocks[(0, 63, 0)] = "bedrock"
                ex, state = w.session()
                if terrain == "spawn":
                    memo_for(state).set_spawn([0, 64, 0])
                planner = CampaignPlanner(mode="focus", focus_skill="night_shelter")
                shelter = planner.select(state, []).skill
                with patch.object(w, "move_to", side_effect=ApiError("path_not_found", "no entry")) as move:
                    if terrain == "safe":
                        self._drive_to_night_work(shelter, ex, state)
                        self.assertEqual(state.get_sealed_shelter()["kind"], "dig3_fill1")
                        self.assertTrue(state.is_in_sealed_shelter())
                    else:
                        with self.assertRaises(EnvBlocked) as failed:
                            drive(shelter, ex, state)
                        self.assertEqual(failed.exception.wake_on, "chunk_moved")
                        planner.record_environment_block(shelter, failed.exception, state)
                        self.assertIsNone(planner.select(state, []).skill)
                        self.assertIsNone(state.get_sealed_shelter())
                        if terrain == "spawn":
                            self.assertEqual(w.blocks[(0, 63, 0)], "grass_block")
                self.assertEqual([call.kwargs["pos"] for call in move.call_args_list],
                                 [[2.5, 64.0, 0.5], [-1.5, 64.0, 0.5]])

    @staticmethod
    def _two_alcoves():
        blocks = _flat_terrain()
        for x in (-3, -2, -1, 1, 2, 3):
            for y in (64, 65, 66):
                for z in (-1, 0, 1):
                    blocks[(x, y, z)] = "dirt"
        return _ShelterGridWorld(blocks=blocks, items={"dirt": 4, "stone_pickaxe": 1}, tod_seq=[18000])

    def test_last_stair_clears_low_launch_roof_after_path_failure(self) -> None:
        w, ex, state, sk = self._seal_flat_shelter()
        roof = (2, 65, 0)
        w.blocks[roof] = "dirt"
        w.set_dawn(23920)
        move_to = w.move_to

        def reject_under_roof(*args, pos=None, **kwargs):
            if pos == [3.5, 64.0, 0.5] and roof in w.blocks:
                raise ApiError("path_not_found", "low launch roof")
            return move_to(*args, pos=pos, **kwargs)

        with patch.object(w, "move_to", side_effect=reject_under_roof) as move:
            drive(sk, ex, state)
        self.assertEqual([call.kwargs["pos"] for call in move.call_args_list[-2:]],
                         [[3.5, 64.0, 0.5], [3.5, 64.0, 0.5]])
        self.assertNotIn(roof, w.blocks)
        self.assertEqual(w.st["pos"], [3.5, 64.0, 0.5])
        self.assertIsNone(state.get_sealed_shelter())

    def test_last_stair_uses_supported_dry_side_exit(self) -> None:
        w, ex, state, sk = self._seal_flat_shelter()
        w.set_dawn(23920)
        w.blocks[(2, 64, 1)] = "lava"
        move_to = w.move_to

        def reject_main_exit(*args, pos=None, **kwargs):
            if pos == [3.5, 64.0, 0.5]:
                raise ApiError("path_not_found", "main exit rejected")
            return move_to(*args, pos=pos, **kwargs)

        with patch.object(w, "move_to", side_effect=reject_main_exit):
            drive(sk, ex, state)
        self.assertEqual(w.st["pos"], [2.5, 64.0, -0.5])
        self.assertIsNone(state.get_sealed_shelter())

    def test_last_stair_persistent_failures_stop_dispatching_exit(self) -> None:
        w, ex, state, sk = self._seal_flat_shelter()
        w.set_dawn(23920)
        move_to = w.move_to

        def reject_surface(*args, pos=None, **kwargs):
            if pos[1] == 64:
                raise ApiError("path_not_found", "no surface route")
            return move_to(*args, pos=pos, **kwargs)

        with patch.object(w, "move_to", side_effect=reject_surface) as move:
            with self.assertRaises(EnvBlocked) as failed:
                drive(sk, ex, state)
        surface = [call.kwargs["pos"] for call in move.call_args_list if call.kwargs["pos"][1] == 64]
        self.assertEqual(len(surface), 2)
        self.assertNotEqual(surface[0], surface[1])
        self.assertEqual(w.st["pos"], [2.5, 63.0, 0.5])
        self.assertIsNone(state.get_sealed_shelter())
        planner = RulePlanner()
        planner.record_environment_block(sk, failed.exception, state)
        self.assertNotIsInstance(planner.choose(state).skill, NightShelter)

    def test_relocates_instead_of_digging_over_a_void(self) -> None:
        blocks = _flat_terrain()
        del blocks[(0, 60, 0)]
        del blocks[(0, 61, 0)]
        w = _ShelterGridWorld(blocks=blocks, tod_seq=[18000] * 15 + [23600])
        ex, state = w.session()
        steps = drive(NightShelter(poll_interval_s=0), ex, state)
        first_dig = next(step["pos"] for step in steps if step["op"] == "dig")
        self.assertNotEqual(first_dig, [0, 63, 0])
        # The neighboring site shares the void at deep-pit foot height, so seal the shallower pit.
        x, _, z = first_dig
        cuts = [step["pos"] for step in steps if step["op"] == "dig"]
        self.assertEqual(cuts[:2], [[x, 63, z], [x, 62, z]])
        self.assertIn([x, 64, z], [step["pos"] for step in steps if step["op"] == "place"])
        self.assertEqual(w.blocks[(0, 63, 0)], "grass_block")

    def test_surface_move_timeout_blocks_the_failed_route(self) -> None:
        w = _ShelterGridWorld(blocks=_flat_terrain())
        ex, _ = w.session()

        def timeout(**_):
            raise Replan("read timeout") from ApiError("timeout")

        with patch.object(ex, "move_to", side_effect=timeout), self.assertRaises(EnvBlocked) as failed:
            drive(NightShelter()._move_to_surface(ex, (2, 64, 0)), ex)
        self.assertEqual(failed.exception.missing_predicate, "reachable_night_shelter_route")
        self.assertEqual(w.calls, [("stop", {})])

    def test_surface_move_does_not_recover_after_session_loss_or_hurt(self) -> None:
        for code, extra, message, status_change in (
            ("not_connected", {}, "disconnected", {}),
            ("interrupted", {"cause": "hurt"}, "hurt", {}),
            ("timeout", {"dimension_changed": {"to": "the_nether"}}, "read timeout", {}),
            ("timeout", {}, "动作被安全层抢占", {}),
            ("timeout", {}, "read timeout", {"ready": False}),
            ("timeout", {}, "read timeout", {"health": 5}),
        ):
            with self.subTest(code=code, extra=extra, message=message, status_change=status_change):
                w = _ShelterGridWorld(blocks=_flat_terrain())
                ex, state = w.session()
                err = Replan(message)

                def fail(**_):
                    if status_change:
                        state.set_status({**w.st, **status_change})
                    raise err from ApiError(code, extra=extra)

                with patch.object(ex, "move_to", side_effect=fail), self.assertRaises(Replan) as failed:
                    drive(NightShelter()._move_to_surface(ex, (2, 64, 0)), ex)
                self.assertIs(failed.exception, err)
                self.assertEqual(w.calls, [])

    @staticmethod
    def _landing_scan(*feet_cells):
        return {"blocks": [{"pos": (x, y - 1, z)} for x, y, z in feet_cells]}

    @staticmethod
    def _hollow_column(blocks, x, z):
        blocks.pop((x, 62, z), None)
        blocks.pop((x, 61, z), None)
        blocks[(x, 60, z)] = "grass_block"

    def _paired_canopy_world(self, *, hollow=()):
        blocks = _flat_terrain()
        blocks[(0, 67, 0)] = "oak_leaves"
        blocks[(0, 63, 0)] = "water"  # Keep leaf descent from masking a landing-probe failure.
        for x, z in hollow:
            self._hollow_column(blocks, x, z)
        return _ShelterGridWorld(
            blocks=blocks, pos=(0.5, 68, 0.5), items={"dirt": 64, "stone_pickaxe": 1}, tod_seq=[18000],
        )

    def test_canopy_skips_hollow_grass_for_confirmed_shelter(self) -> None:
        w = self._paired_canopy_world(hollow=((2, 0),))
        ex, state = w.session()
        with patch.object(w, "find_blocks", return_value=self._landing_scan((2, 64, 0), (-3, 64, 0))) as scan:
            steps = self._drive_to_night_work(NightShelter(), ex, state)
        scan.assert_called_once()
        self.assertEqual([s["pos"] for s in steps if s.get("phase") == "shelter_relocate"], [[-2.5, 64.0, 0.5]])
        landing = next(s for s in steps if s["op"] == "shelter_landing")
        self.assertEqual((landing["pos"], landing["plan"]), ([-3, 64, 0], "dig3_fill1"))
        self.assertEqual(next(s["pos"] for s in steps if s["op"] == "dig"), [-3, 63, 0])
        self.assertEqual(w.blocks[(2, 63, 0)], "grass_block")
        self.assertEqual(state.get_sealed_shelter()["cap"], [-3, 63, 0])

    def test_canopy_limits_probes_when_no_shelter_is_confirmed(self) -> None:
        # Only the fourth candidate can be sealed. Seeing more dry land must not restart the probe budget.
        w = self._paired_canopy_world(hollow=((2, 0), (-3, 0), (0, -4)))
        ex, state = w.session()
        hits = self._landing_scan((2, 64, 0), (-3, 64, 0), (0, 64, -4), (0, 64, 5))
        with patch.object(w, "find_blocks", return_value=hits) as scan, \
                patch.object(w, "get_blocks_batch", wraps=w.get_blocks_batch) as reads, self.assertRaises(EnvBlocked) as failed:
            drive(NightShelter(), ex, state)
        scan.assert_called_once()
        self.assertNotIn((0, 62, 5), {cell for call in reads.call_args_list for cell in call.args[0]})
        self.assertEqual(failed.exception.missing_predicate, "safe_night_shelter_site")
        self.assertEqual(ex.acts, [])
        self.assertIsNone(state.get_sealed_shelter())

    def test_canopy_incomplete_probe_is_not_proof_of_no_route(self) -> None:
        for has_alternate in (False, True):
            with self.subTest(has_alternate=has_alternate):
                w = self._paired_canopy_world()
                ex, state = w.session()
                get_block = w.get_block

                def partial(pos, **kwargs):
                    return {} if tuple(pos) == (2, 62, 0) else get_block(pos, **kwargs)

                sites = ((2, 64, 0), (-3, 64, 0)) if has_alternate else ((2, 64, 0),)
                with patch.object(w, "find_blocks", return_value=self._landing_scan(*sites)), \
                        patch.object(w, "get_block", side_effect=partial):
                    if has_alternate:
                        steps = self._drive_to_night_work(NightShelter(), ex, state)
                        self.assertEqual([s["pos"] for s in steps if s.get("phase") == "shelter_relocate"],
                                         [[-2.5, 64.0, 0.5]])
                        self.assertTrue(state.is_in_sealed_shelter())
                    else:
                        with self.assertRaisesRegex(EnvBlocked, "观测不全"):
                            drive(NightShelter(), ex, state)
                        self.assertEqual(ex.acts, [])

    def test_canopy_revalidates_landing_and_changes_direction_once(self) -> None:
        for change in ("hollow", "no_floor", "wrong_cell", "deadline"):
            with self.subTest(change=change):
                w = self._paired_canopy_world()
                ex, state = w.session()
                move_to = w.move_to
                now = 100.0

                def move_and_change(*args, pos, **kwargs):
                    nonlocal now
                    if pos == [2.5, 64.0, 0.5]:
                        self._hollow_column(w.blocks, 2, 0)
                        if change == "wrong_cell":
                            return {"pos": pos}  # reported success, still on the canopy
                        if change == "no_floor":
                            del w.blocks[(2, 63, 0)]
                        if change == "deadline":
                            now += 12.0
                    return move_to(*args, pos=pos, **kwargs)

                hits = self._landing_scan((2, 64, 0), (-3, 64, 0))
                with patch.object(w, "find_blocks", return_value=hits) as scan, \
                        patch.object(w, "move_to", side_effect=move_and_change) as moves:
                    if change == "deadline":
                        with patch("mcagent.skills.night_shelter.time") as clock, self.assertRaises(EnvBlocked):
                            clock.monotonic.side_effect = lambda: now
                            drive(NightShelter(), ex, state)
                        self.assertEqual(ex.acts, ["move_to"])
                        self.assertIsNone(state.get_sealed_shelter())
                    else:
                        steps = self._drive_to_night_work(NightShelter(), ex, state)
                        self.assertEqual([call.kwargs["pos"] for call in moves.call_args_list],
                                         [[2.5, 64.0, 0.5], [-2.5, 64.0, 0.5]])
                        landings = [(s["pos"], s["plan"]) for s in steps if s["op"] == "shelter_landing"]
                        self.assertEqual(landings, ([([2, 64, 0], None)] if change != "wrong_cell" else [])
                                         + [([-3, 64, 0], "dig3_fill1")])
                        self.assertEqual(next(s["pos"] for s in steps if s["op"] == "dig"), [-3, 63, 0])
                        self.assertEqual(state.get_sealed_shelter()["cap"], [-3, 63, 0])
                scan.assert_called_once()

    def test_canopy_observation_hurt_or_dimension_change_hands_off_before_action(self) -> None:
        for hazard in ("hurt", "dimension"):
            for when in ("before_move", "after_move"):
                with self.subTest(hazard=hazard, when=when):
                    w = self._paired_canopy_world()
                    ex, state = w.session()
                    get_block = w.get_block

                    def observe(pos, **kwargs):
                        if tuple(pos) == (2, 62, 0) and bool(ex.acts) == (when == "after_move"):
                            if hazard == "hurt":
                                w.st["health"] = 5.7
                            else:
                                w.st["dimension"] = "the_nether"
                        return get_block(pos, **kwargs)

                    hits = self._landing_scan((2, 64, 0), (-3, 64, 0))
                    with patch.object(w, "find_blocks", return_value=hits), \
                            patch.object(w, "get_block", side_effect=observe), self.assertRaisesRegex(
                                Replan, "受伤" if hazard == "hurt" else "会话状态已变",
                            ):
                        drive(NightShelter(), ex, state)
                    self.assertEqual(ex.acts, ["move_to"] if when == "after_move" else [])
                    self.assertIsNone(state.get_sealed_shelter())

    def test_canopy_short_drop_does_not_step_onto_hollow_grass(self) -> None:
        class ControlShelterWorld(_ShelterGridWorld, ScriptedWorld):
            pass

        blocks = _flat_terrain()
        blocks[(0, 64, 0)] = "oak_leaves"
        blocks[(0, 63, 0)] = "water"  # No vertical leaf descent; exercise the short-step landing check.
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            self._hollow_column(blocks, dx, dz)
        w = ControlShelterWorld(blocks=blocks, pos=(0.5, 65, 0.5), tod_seq=[18000])
        ex, state = w.session()
        with patch.object(w, "find_blocks", return_value={"blocks": []}), self.assertRaises(EnvBlocked):
            drive(NightShelter(), ex, state)
        self.assertEqual(ex.acts, [])
        self.assertIsNone(state.get_sealed_shelter())
        w.assert_exhausted()

    def test_canopy_skips_floor_that_disappears_during_site_probe(self) -> None:
        w = self._paired_canopy_world()
        ex, state = w.session()
        get_block = w.get_block

        def collapse_during_probe(pos, **kwargs):
            if tuple(pos) == (2, 62, 0):
                w.blocks.pop((2, 63, 0), None)
            return get_block(pos, **kwargs)

        hits = self._landing_scan((2, 64, 0), (-3, 64, 0))
        with patch.object(w, "find_blocks", return_value=hits), \
                patch.object(w, "get_block", side_effect=collapse_during_probe):
            steps = self._drive_to_night_work(NightShelter(), ex, state)
        self.assertEqual([s["pos"] for s in steps if s.get("phase") == "shelter_relocate"], [[-2.5, 64.0, 0.5]])
        self.assertEqual(state.get_sealed_shelter()["cap"], [-3, 63, 0])

    @staticmethod
    def _canopy_terrain() -> dict:
        blocks = {cell: name for cell, name in _flat_terrain().items() if cell[0] <= -3}
        blocks.update({
            (0, 69, 0): "oak_leaves",
            (3, 67, 0): "grass_block",  # first dry target
            (4, 65, 0): "grass_block",  # still east, even from the refreshed stance
            (0, 66, -3): "grass_block",  # north; too high once the first move has dropped us
            (1, 65, 0): "birch_leaves",
            (-2, 64, 0): "oak_leaves",
        })
        # Both remote route targets must have a shelter plan before the path budget is exercised.
        for x, y, z, dx, dz in ((3, 68, 0, 0, 1), (0, 67, -3, 0, -1)):
            blocks.update({(x, y - depth, z): "dirt" for depth in (2, 3, 4)})
            blocks.update({(x + sx, y - depth, z + sz): "dirt"
                           for sx, sz in ((1, 0), (-1, 0), (0, 1), (0, -1)) for depth in (2, 3)})
            blocks.update({(x + n * dx, y - 4 + n, z + n * dz): "dirt" for n in (1, 2, 3)})
            blocks[(x + dx, y - 1, z + dz)] = "dirt"  # side face for the seal
        # Preserve the solid east wall at the western short-drop landing.
        blocks[(-2, 61, 0)] = blocks[(-2, 62, 0)] = "dirt"
        return blocks

    def test_canopy_first_route_stalls_then_rechecks_and_seals_on_alternate(self) -> None:
        for code, stance in (("stalled", [0.5, 70, 0.5]), ("path_not_found", [1.5, 66, 0.5])):
            with self.subTest(code=code):
                blocks = self._canopy_terrain()
                # The alternate remains within a single safe drop from either refreshed stance.
                blocks = {(x, y + 2 if x <= -3 else y, z): name for (x, y, z), name in blocks.items()}
                blocks[(-2, 63, 0)] = blocks[(-2, 64, 0)] = "dirt"
                if code == "stalled":
                    del blocks[(0, 66, -3)]  # east remains a tempting second choice
                w = _ShelterGridWorld(blocks=blocks, pos=(0.5, 70, 0.5), tod_seq=[18000] * 15 + [23600])
                ex, state = w.session()
                memo_for(state).set_spawn((0, 70, 0))
                original_move = w.move_to

                def stall_first(*args, pos, stop_on=None, **kwargs):
                    if len(ex.acts) == 1:
                        self.assertEqual(pos, [3.5, 68.0, 0.5])
                        self.assertEqual(stop_on, ("hurt", "death"))
                        w.st["pos"] = stance
                        raise ApiError(code)
                    return original_move(*args, pos=pos, stop_on=stop_on, **kwargs)

                targets = [(3, 68, 0), (4, 66, 0), (-3, 66, 0)]
                if code != "stalled":
                    targets.append((0, 67, -3))
                with patch.object(w, "find_blocks", return_value=self._landing_scan(*targets)), \
                        patch.object(w, "move_to", side_effect=stall_first):
                    steps = drive(NightShelter(poll_interval_s=0), ex, state)

                relocations = [s for s in steps if s.get("phase") == "shelter_relocate"]
                self.assertEqual([s["pos"] for s in relocations], [[3.5, 68.0, 0.5], [-2.5, 66.0, 0.5]])
                self.assertEqual(relocations[0]["error_code"], code)
                landing = next(i for i, s in enumerate(steps) if s["op"] == "shelter_landing")
                self.assertEqual((steps[landing]["pos"], steps[landing]["plan"]), ([-3, 66, 0], "dig3_fill1"))
                first_dig = next(s for s in steps[landing + 1:] if s["op"] == "dig")
                self.assertEqual(first_dig["pos"], [-3, 65, 0])
                self.assertIn(first_dig["pos"], [s["pos"] for s in steps if s["op"] == "place"])
                self.assertEqual(w.blocks[(0, 69, 0)], "oak_leaves")

    def test_canopy_timeout_stops_before_trying_a_different_landing(self) -> None:
        w = self._paired_canopy_world()
        ex, state = w.session()
        move_to = ex.move_to
        first = [2.5, 64.0, 0.5]
        alternate = [-2.5, 64.0, 0.5]
        attempted = []

        def timeout_first(*, pos, **kwargs):
            attempted.append(pos)
            if pos == first:
                self.assertEqual(kwargs["timeout"], 5.0)
                raise Replan("ReadTimeout") from ApiError("timeout")
            self.assertIn(("stop", {}), w.calls)
            return move_to(pos=pos, **kwargs)

        hits = self._landing_scan((2, 64, 0), (-3, 64, 0))
        with patch.object(w, "find_blocks", return_value=hits), \
                patch.object(ex, "move_to", side_effect=timeout_first):
            steps = self._drive_to_night_work(NightShelter(), ex, state)

        self.assertEqual(attempted, [first, alternate])
        failed_step = next(s for s in steps if s.get("error_code") == "timeout")
        self.assertEqual((failed_step["pos"], failed_step["phase"]), (first, "shelter_relocate"))
        self.assertEqual(state.get_sealed_shelter()["cap"], [-3, 63, 0])

    def test_canopy_move_does_not_continue_on_hurt_or_unconfirmed_ground(self) -> None:
        for outcome in ("hurt", "damage_on_stall", "death", "wrong_cell", "airborne", "floor_removed"):
            with self.subTest(outcome=outcome):
                w = _ShelterGridWorld(blocks=self._canopy_terrain(), pos=(0.5, 70, 0.5), tod_seq=[18000])
                ex, state = w.session()

                def move_report(*args, pos, **kwargs):
                    if outcome == "damage_on_stall":
                        w.st["health"] -= 1
                        raise ApiError("stalled")
                    if outcome != "wrong_cell":
                        w.st["pos"] = list(pos)
                    if outcome == "airborne":
                        w.st["on_ground"] = False
                    if outcome == "floor_removed":
                        del w.blocks[(3, 67, 0)]
                    if outcome == "death":
                        w.st["alive"] = False
                    return {"pos": list(pos), **({"interrupted_by": "hurt"} if outcome == "hurt" else {})}

                with patch.object(w, "find_blocks", return_value=self._landing_scan((3, 68, 0))), \
                        patch.object(w, "move_to", side_effect=move_report), \
                        patch("mcagent.skills.night_shelter.time.sleep"), self.assertRaises(Replan):
                    drive(NightShelter(poll_interval_s=0), ex, state)
                self.assertEqual(ex.acts, ["move_to"])
                self.assertIsNone(state.get_sealed_shelter())

    def test_two_failed_canopy_routes_allow_only_an_observed_short_drop(self) -> None:
        class ControlShelterWorld(_ShelterGridWorld, ScriptedWorld):
            pass

        for clear in (True, False):
            with self.subTest(clear=clear):
                blocks = self._canopy_terrain()
                if not clear:
                    blocks[(-3, 66, 0)] = "oak_leaves"  # above the tread, in the swept corridor
                    blocks[(-2, 64, 0)] = "birch_leaves"  # actual support after the failed move
                    blocks[(-2, 63, 0)] = "water"  # No alternate descent from that support.
                w = ControlShelterWorld(blocks=blocks, pos=(0.5, 70, 0.5), tod_seq=[18000] * 15 + [23600])
                ex, state = w.session()
                original_move = w.move_to

                def fail_twice(*args, pos, **kwargs):
                    if len(ex.acts) == 1:
                        self.assertEqual(pos, [3.5, 68.0, 0.5])
                        raise ApiError("path_not_found")
                    if len(ex.acts) == 2:
                        self.assertEqual(pos, [0.5, 67.0, -2.5])
                        w.st["pos"] = [-1.5, 65, 0.5]
                        raise ReadTimeout("second canopy route timed out")
                    return original_move(*args, pos=pos, **kwargs)

                def step_down(world, **_):
                    world.st["pos"] = [-2.5, 64.0, 0.5]
                    return {"pos": world.st["pos"]}

                hits = self._landing_scan((3, 68, 0), (0, 67, -3), (-3, 64, 0))
                with patch.object(w, "find_blocks", return_value=hits), \
                        patch.object(w, "move_to", side_effect=fail_twice):
                    if clear:
                        w.queue("control", step_down, {"released": True})
                        steps = drive(NightShelter(poll_interval_s=0), ex, state)
                        self.assertIn([-3, 63, 0], [s["pos"] for s in steps if s["op"] == "place"])
                        self.assertEqual(ex.acts[:5], ["move_to", "move_to", "control", "control", "dig"])
                    else:
                        with self.assertRaises(NightShelterSiteBlocked) as failed:
                            drive(NightShelter(poll_interval_s=0), ex, state)
                        self.assertEqual(failed.exception.wake_on, "chunk_moved")
                        self.assertEqual(failed.exception.floor, "birch_leaves")
                        self.assertEqual(ex.acts, ["move_to", "move_to"])
                w.assert_exhausted()

    def test_low_hp_canopy_route_failure_dispatches_short_scout_or_local_recovery(self) -> None:
        w = self._paired_canopy_world()
        w.blocks[(0, 67, 0)] = "spruce_leaves"
        w.st.update(health=4.3, food=17, nearest_hostile=None)
        ex, state = w.session()
        registry = {name: REGISTRY[name] for name in ("night_shelter", "scout_island")}
        now = 100.0
        planner = CampaignPlanner(ledger=(), clock=lambda: now, registry=registry)
        shelter = planner.select(state, []).skill
        self.assertIsInstance(shelter, NightShelter)
        with patch.object(w, "find_blocks", return_value=self._landing_scan((2, 64, 0))), \
                patch.object(w, "move_to", side_effect=ApiError("path_not_found")), \
                self.assertRaises(NightShelterSiteBlocked) as failed:
            drive(shelter, ex, state)
        self.assertEqual(failed.exception.floor, "spruce_leaves")
        self.assertEqual(failed.exception.wake_on, "chunk_moved")
        self.assertEqual(failed.exception.missing_predicate, "reachable_night_shelter_route")
        self.assertIn("已排除落脚格 [(2, 64, 0)]", str(failed.exception))

        legacy = EnvBlocked(
            str(failed.exception), missing_predicate=failed.exception.missing_predicate,
            searched_volume=failed.exception.searched_volume, wake_on="chunk_moved",
        )
        for error in (failed.exception, legacy):
            with self.subTest(error_type=type(error).__name__):
                planner = CampaignPlanner(ledger=(), clock=lambda: now, registry=registry)
                planner.record_environment_block(shelter, error, state)
                state.set_status({**state.snapshot(), "nearest_hostile": {"name": "zombie", "dist": 11.0}})
                hold = planner.select(state, [])
                self.assertIsNone(hold.skill)
                self.assertEqual(hold.idle_wake_on, "day")
                self.assertFalse(hold.env_stalled)
                state.set_status({**state.snapshot(), "nearest_hostile": None})
                decision = planner.select(state, [])
                self.assertIsNotNone(decision.skill, decision.reason)
                self.assertEqual((decision.skill.name, decision.skill.args["radius"]), ("scout_island", 12))

                planner.record_environment_block(decision.skill, EnvBlocked(
                    "近场陆地路线受阻", missing_predicate="safe_scout_route",
                    searched_volume="近场陆地", wake_on="cell_or_inventory_changed",
                ), state)
                self.assertIsNone(planner.select(state, []).skill)
                now += 45
                recovery = planner.select(state, [])
                self.assertTrue(recovery.environment_recovery, recovery.reason)
                self.assertEqual((recovery.skill.name, recovery.skill.args["radius"]), ("scout_island", 12))

    def test_canopy_relocation_retries_after_cooldown_then_wakes_shelter_at_eight_blocks(self) -> None:
        # ep-000062: two leaf layers over air, and a neighboring leaf wall with no roof.
        terrain = {(0, 63, 0): "oak_leaves", (0, 62, 0): "oak_leaves"}
        for c in ((0, 63, 1), (0, 64, 1), (0, 63, 2), (0, 64, 2), (0, 65, 2)):
            terrain[c] = "oak_leaves"
        for strategy, use_llm in (("rule", False), ("legacy", False), ("rule", True)):
            with self.subTest(strategy=strategy, use_llm=use_llm):
                w = _ShelterGridWorld(blocks=terrain, tod_seq=[18000])
                ex, state = w.session()
                planner = CampaignPlanner(
                    strategy=strategy, use_llm=use_llm, llm=Mock() if use_llm else None, min_verified="live",
                )
                planner.rules._night_wood_attempted = True  # 开局夜间短程补木（gather_wood 已是 live）已用过，下面只测避险
                shelter = planner.select(state, []).skill
                self.assertIsInstance(shelter, NightShelter)
                with self.assertRaises(EnvBlocked) as failed:
                    drive(shelter, ex, state)
                self.assertEqual(ex.acts, ["dig"])
                self.assertEqual(state.pos, [0.5, 63.0, 0.5])
                self.assertEqual(failed.exception.floor, "oak_leaves")
                planner.record_environment_block(shelter, failed.exception, state)

                state.set_status({**state.snapshot(), "pos": [0.55, 63.0, 0.55]})
                scout = planner.select(state, []).skill
                self.assertEqual(getattr(scout, "name", None), "scout_island")
                with patch.dict(skill_base._COOLDOWN), patch("mcagent.skills.base.time.time", return_value=1000.0) as now:
                    scout.mark_failed()
                    self.assertIsNone(planner.rules.choose_proactive_survival(state))
                    now.return_value += scout.cooldown_s
                    self.assertEqual(getattr(planner.select(state, []).skill, "name", None), "scout_island")
                state.set_status({**state.snapshot(), "pos": [1.5, 63.0, 0.5]})
                self.assertEqual(getattr(planner.select(state, []).skill, "name", None), "scout_island")
                state.set_status({**state.snapshot(), "pos": [8.5, 63.0, 0.5]})
                self.assertIsInstance(planner.select(state, []).skill, NightShelter)

    def test_same_canopy_night_respawn_prefers_refuge_over_predeath_scout(self) -> None:
        for known_spawn in (False, True):
            with self.subTest(known_spawn=known_spawn):
                world = _ShelterGridWorld(
                    blocks={(0, 63, 0): "oak_leaves", (0, 62, 0): "oak_leaves", (0, 60, 0): "leaf_litter"},
                    tod_seq=[18000],
                )
                ex, state = world.session()
                if known_spawn:
                    memo_for(state).set_spawn(state.pos)
                planner = RulePlanner(min_verified="live")
                planner._night_wood_attempted = True
                shelter = planner.choose(state).skill
                self.assertIsInstance(shelter, NightShelter)
                with self.assertRaises(EnvBlocked) as blocked:
                    drive(shelter, ex, state)
                planner.record_environment_block(shelter, blocked.exception, state)
                self.assertEqual(getattr(planner.choose(state).skill, "name", None), "scout_island")

                state.set_status({**state.snapshot(), "last_death": {"t": 1}})
                with patch.dict(skill_base._COOLDOWN), patch("mcagent.skills.base.time.time", return_value=1000.0):
                    shelter.mark_failed()
                    refuge = planner.choose(state).skill
                    self.assertIsInstance(refuge, NightShelter)
                    self.assertTrue(refuge.args["emergency_bury"])
                    with self.assertRaises(EnvBlocked) as no_refuge:
                        drive(refuge, ex, state)
                    planner.record_environment_block(refuge, no_refuge.exception, state)
                    self.assertIsNone(planner.choose(state).skill)

    def test_failed_night_preflight_and_blocked_scout_use_bounded_local_exit(self) -> None:
        blocks = {(0, 64 - depth, 0): name for depth, name in
                  enumerate(("cobblestone", "cobblestone", "dirt", "dirt"), 1)}
        blocks[(1, 63, 0)] = "cobblestone"  # One safe step, not a sheltered exit corridor.
        world = _ShelterGridWorld(blocks=blocks, items={"stone_pickaxe": 1}, tod_seq=[18000])
        world.st["armor_points"] = 0
        ex, state = world.session()
        now = 100.0
        planner = CampaignPlanner(ledger=(), clock=lambda: now, registry={
            name: REGISTRY[name] for name in ("night_shelter", "scout_island")
        })
        shelter = planner.select(state, []).skill
        self.assertIsInstance(shelter, NightShelter)
        scout = REGISTRY["scout_island"]()
        scout_block = EnvBlocked("已观察陆地及恢复路线均不可达: stalled_early",
                                 missing_predicate="safe_scout_route", searched_volume="近场陆地",
                                 wake_on="cell_or_inventory_changed")
        planner.record_environment_block(scout, scout_block, state)
        with self.assertRaises(NightShelterSiteBlocked) as blocked:
            drive(shelter, ex, state)
        self.assertEqual(blocked.exception.missing_predicate, "safe_night_shelter_site")
        self.assertEqual(blocked.exception.floor, "cobblestone")
        self.assertFalse(state.is_in_sealed_shelter())
        planner.record_environment_block(shelter, blocked.exception, state)

        self.assertIsNone(planner.select(state, []).skill)
        now += 44
        self.assertIsNone(planner.select(state, []).skill)
        now += 1
        decision = planner.select(state, [])
        self.assertTrue(decision.environment_recovery, decision.reason)
        self.assertEqual((decision.skill.name, decision.skill.args["radius"]), ("scout_island", 12))
        self.assertIs(planner.rules.environment_block(scout.goal), scout_block)

        drive(decision.skill, ex, state)
        self.assertEqual(state.pos, [1.5, 64.0, 0.5])
        self.assertIsNone(planner.rules.environment_block(scout.goal))
        self.assertIs(planner.rules.environment_block(shelter.goal), blocked.exception)
        state.set_status({**state.snapshot(), "pos": [8.5, 64.0, 0.5]})
        self.assertIsInstance(planner.select(state, []).skill, NightShelter)

    def _camp_refuge(self, *, door=False):
        world = _ExitWorld()
        bp = shelter_blueprint(0, 64, 0, direction=(-1, 0))
        world.blocks.update(dict.fromkeys((*bp["wall_cells"], *bp["roof_cells"]), "cobblestone"))
        world.blocks.update({bp[kind]: kind for kind in ("crafting_table", "furnace")})
        world.blocks.update({(x, 63, 0): "grass_block" for x in range(-14, -3)})
        world.blocks.update({(-15, y, 0): "sand" for y in range(60, 64)})
        world.items = {"dirt": 2, "raw_iron": 1, "coal": 1, "cobblestone": 3, "stick": 2}
        if door:
            world.door = bp["door_cells"][0]
            world.blocks.update(dict.fromkeys(bp["door_cells"], "oak_door"))
        world.st.update(pos=[-14.5, 64.0, 0.5], is_day=False, time_of_day=18000)
        ex, state = world.session()
        memo_for(state).set_camp(bp["center"], shelter_tier=1, furnace=bp["furnace"],
                                 crafting_table=bp["crafting_table"])
        planner = RulePlanner()
        planner.record_environment_block(
            NightShelter(), NightShelterSiteBlocked("沙地预检失败", floor="sand", searched_volume="脚下四格"), state,
        )
        return world, ex, state, planner, bp

    def test_blocked_sand_retrieves_camp_and_reuses_indoor_work_at_night(self) -> None:
        for door in (True, False):
            with self.subTest(door=door):
                world, ex, state, planner, bp = self._camp_refuge(door=door)
                enter = planner._night_surface_guard(state, state.snapshot(), "沙地无安全封洞").skill
                self.assertEqual(enter.name, "enter_spawn_shelter")
                drive(enter, ex, state)
                self.assertEqual(enter.verify_done(state), "")
                self.assertEqual(state.pos[1:], [64.0, 0.5])
                self.assertEqual(math.floor(state.pos[0]), -1)
                self.assertTrue(state.is_in_sealed_shelter())
                if door:
                    self.assertEqual(world.switches, [((-3, 64, 0), True), ((-1, 64, 0), False)])
                else:
                    self.assertEqual([world.blocks[c] for c in bp["door_cells"]], ["dirt", "dirt"])

                self.assertEqual(planner.choose(state).skill.name, "craft_gear")
                del world.items["stick"]
                state.set_inventory(world.inventory())
                self.assertEqual(planner.choose(state).skill.name, "smelt_shelter_iron")

                world.st.update(is_day=True, time_of_day=0)
                world.get_entities = Mock(return_value={"entities": []})
                state.refresh_status(world, max_age_s=0)
                leave = planner.choose(state).skill
                self.assertIsInstance(leave, NightShelter)
                drive(leave, ex, state)
                self.assertEqual(math.floor(state.pos[0]), -3)
                self.assertIsNone(state.get_sealed_shelter())
                if door:
                    self.assertFalse(world.open)
                else:
                    self.assertTrue(all(c not in world.blocks for c in bp["door_cells"]))

    def test_reenter_camp_through_temporary_plug_and_reseal(self) -> None:
        for material in ("dirt", "oak_planks"):
            with self.subTest(material=material):
                world, ex, state, _, bp = self._camp_refuge()
                lower, upper = bp["door_cells"]
                outer = (lower[0] - 1, lower[1], lower[2])
                inner = (lower[0] + 1, lower[1], lower[2])
                world.blocks.update(dict.fromkeys(bp["door_cells"], material))

                def dig_at_outer(pos, collect=True, *, stop_on=None):
                    self.assertEqual(tuple(map(math.floor, world.st["pos"])), outer)
                    self.assertEqual(stop_on, ("hurt", "death"))
                    return GridWorld.dig(world, pos, collect, stop_on=stop_on)

                enter = REGISTRY["enter_spawn_shelter"]()
                with patch.object(world, "dig", side_effect=dig_at_outer):
                    drive(enter, ex, state)
                self.assertEqual([tuple(call["pos"]) for op, call in world.calls if op == "dig"], [upper, lower])
                self.assertEqual(world.walks[-2:], [(outer, lower), (lower, inner)])
                self.assertEqual(tuple(map(math.floor, state.pos)), inner)
                self.assertEqual([world.blocks[cell] for cell in bp["door_cells"]], ["dirt", "dirt"])
                self.assertTrue(state.is_in_sealed_shelter())

    def test_camp_entry_rejects_non_plug_and_protected_thresholds(self) -> None:
        from mcagent.loop.starter_skills import PROTECTED_ZONES

        for lower_name, protected in (("cobblestone", False), ("water", False), ("dirt", True)):
            with self.subTest(lower=lower_name, protected=protected):
                world, ex, state, _, bp = self._camp_refuge()
                lower, upper = bp["door_cells"]
                world.blocks.update({lower: lower_name, upper: "dirt"})
                if protected:
                    PROTECTED_ZONES.append((lower[0], lower[2]))
                    self.addCleanup(PROTECTED_ZONES.clear)

                with self.assertRaises(Replan):
                    drive(REGISTRY["enter_spawn_shelter"](), ex, state)
                self.assertEqual(ex.acts, [])
                self.assertIsNone(state.get_sealed_shelter())

    def test_camp_entry_stops_if_dig_does_not_clear_upper_plug(self) -> None:
        world, ex, state, _, bp = self._camp_refuge()
        lower, upper = bp["door_cells"]
        world.blocks.update(dict.fromkeys(bp["door_cells"], "dirt"))

        with patch.object(world, "dig", return_value={"dug": "dirt"}) as dig:
            with self.assertRaisesRegex(Replan, "未确认营地临时封口拆除"):
                drive(REGISTRY["enter_spawn_shelter"](), ex, state)
        dig.assert_called_once_with(list(upper), collect=False, stop_on=("hurt", "death"))
        self.assertNotIn(lower, [target for _, target in world.walks])
        self.assertIsNone(state.get_sealed_shelter())

    def test_camp_route_failure_cools_and_does_not_claim_an_unsealed_room(self) -> None:
        world, ex, state, planner, bp = self._camp_refuge()
        del world.blocks[bp["roof_cells"][0]]
        enter = planner._night_surface_guard(state, state.snapshot(), "沙地无安全封洞").skill
        self.assertEqual(enter.name, "enter_spawn_shelter")
        with self.assertRaises(Replan):
            drive(enter, ex, state)
        self.assertIsNone(state.get_sealed_shelter())
        self.assertEqual(ex.acts, [])
        enter.mark_failed()
        self.assertEqual(planner._night_surface_guard(state, state.snapshot(), "沙地无安全封洞").skill.name,
                         "scout_island")

    def test_night_guard_does_not_dispatch_camp_across_dimensions_or_at_unsafe_stances(self) -> None:
        for changes in ({"pos": [-48.0, 64.0, 0.5]}, {"dimension": "the_nether"}, {"on_ground": False},
                        {"in_water": True}, {"nearest_hostile": {"name": "zombie", "dist": 10}}):
            with self.subTest(changes=changes):
                _, _, state, planner, _ = self._camp_refuge(door=True)
                state.set_status({**state.snapshot(), **changes})
                choice = planner._night_surface_guard(state, state.snapshot(), "沙地无安全封洞")
                self.assertNotEqual(getattr(choice and choice.skill, "name", None), "enter_spawn_shelter")

    def test_air_and_stone_floors_allow_repeat_short_relocation(self) -> None:
        for floor in ("cave_air", "stone"):
            with self.subTest(floor=floor):
                world = _ShelterGridWorld(blocks={(0, 63, 0): floor}, tod_seq=[18000])
                ex, state = world.session()
                planner = RulePlanner(min_verified="live")
                planner._night_wood_attempted = True
                shelter = planner.choose(state).skill
                self.assertIsInstance(shelter, NightShelter)
                with self.assertRaises(EnvBlocked) as blocked:
                    drive(shelter, ex, state)
                planner.record_environment_block(shelter, blocked.exception, state)
                if floor == "cave_air":
                    state.set_status({**state.snapshot(), "health": 13.0})
                for _ in range(2):
                    scout = planner.choose(state).skill
                    self.assertIsNotNone(scout)
                    self.assertEqual((scout.name, scout.args["radius"]), ("scout_island", 12))

    def test_pickless_grass_shelter_failure_uses_one_medium_scout_after_short_budget(self) -> None:
        world = _ShelterGridWorld(
            blocks={(x, y, 0): "grass_block" if y == 63 else "stone"
                    for x in (0, 8) for y in range(60, 64)},
            items={"dirt": 1}, tod_seq=[18000],
        )
        ex, state = world.session()
        planner = RulePlanner(ledger=(), registry={name: REGISTRY[name] for name in ("night_shelter", "scout_island")})

        # The scout finds another grass stance eight blocks away in the same chunk.
        for x in (0, 8):
            world.st["pos"] = [x + 0.5, 64.0, 0.5]
            state.set_status(world.status())
            shelter = planner.choose(state).skill
            self.assertIsInstance(shelter, NightShelter)
            with self.assertRaises(NightShelterSiteBlocked) as failed:
                drive(shelter, ex, state)
            self.assertEqual(failed.exception.floor, "grass_block")
            planner.record_environment_block(shelter, failed.exception, state)
            decision = planner.choose(state)
            self.assertIsNotNone(decision.skill, decision.reason)
            self.assertEqual((decision.skill.name, decision.skill.args["radius"]), ("scout_island", 12))

        # Further scouts find no better stance. The budget is for the chunk, not the foot cell.
        for _ in range(planner._max_env_recovery_per_cell - 2):
            scout = planner.choose(state).skill
            self.assertIsNotNone(scout)
            self.assertEqual((scout.name, scout.args["radius"]), ("scout_island", 12))
        with patch.dict(skill_base._COOLDOWN), patch("mcagent.skills.base.time.time", return_value=1000.0) as now:
            scout.mark_failed()
            hold = planner.choose(state)
            self.assertIsNone(hold.skill)
            self.assertEqual(hold.idle_wake_on, "day")
            self.assertFalse(hold.env_stalled)
            self.assertIsNone(hold.blocked_goal_id)

            # An unavailable scout did not spend the medium-distance attempt.
            now.return_value += scout.cooldown_s
            medium = planner.choose(state).skill
            self.assertIsNotNone(medium)
            self.assertEqual((medium.name, medium.args["radius"]), ("scout_island", 24))

        # A same-chunk move does not replenish the medium-distance attempt.
        world.st["pos"] = [0.5, 64.0, 0.5]
        state.set_status(world.status())
        shelter = planner.choose(state).skill
        self.assertIsInstance(shelter, NightShelter)
        with self.assertRaises(NightShelterSiteBlocked) as failed:
            drive(shelter, ex, state)
        planner.record_environment_block(shelter, failed.exception, state)
        hold = planner.choose(state)
        self.assertIsNone(hold.skill)
        self.assertEqual(hold.idle_wake_on, "day")
        self.assertFalse(hold.env_stalled)
        self.assertIsNone(hold.blocked_goal_id)

        planner.record_environment_block(medium, EnvBlocked(
            "中距陆地路线受阻", missing_predicate="safe_scout_route",
            searched_volume="周边陆地", wake_on="cell_or_inventory_changed",
        ), state)
        self.assertEqual(planner.choose(state).idle_wake_on, "day")

        # The generic Tier 2 relocation must not bypass the night safety check.
        world.st["nearest_hostile"] = {"name": "zombie", "dist": 11.0}
        state.set_status(world.status())
        hold = planner.choose(state)
        self.assertIsNone(hold.skill)
        self.assertTrue(hold.safety_escape, hold.reason)
        self.assertIsNone(hold.idle_wake_on)

    def test_thin_stone_over_water_gets_one_wider_night_relocation(self) -> None:
        world = _ShelterGridWorld(
            blocks={(x, y, 0): "stone" if y == 63 else "water"
                    for x in (0, 8) for y in range(60, 64)},
            items={"stone_pickaxe": 1}, tod_seq=[18000],
        )
        ex, state = world.session()
        planner = RulePlanner(ledger=(), registry={name: REGISTRY[name] for name in ("night_shelter", "scout_island")})

        # Eight blocks wakes the shelter, but does not reset the chunk's scout budget.
        for x, radius in ((0.5, 12), (8.5, 24)):
            world.st["pos"] = [x, 64.0, 0.5]
            state.set_status(world.status())
            shelter = planner.choose(state).skill
            self.assertIsInstance(shelter, NightShelter)
            with self.assertRaises(NightShelterSiteBlocked) as failed:
                drive(shelter, ex, state)
            self.assertEqual(failed.exception.floor, "stone")
            planner.record_environment_block(shelter, failed.exception, state)
            if radius == 24:
                state.set_status({**state.snapshot(), "nearest_hostile": {"name": "zombie", "dist": 11.0}})
                self.assertTrue(planner.choose(state).safety_escape)
                state.set_status(world.status())
            decision = planner.choose(state)
            self.assertIsNotNone(decision.skill, decision.reason)
            self.assertEqual((decision.skill.name, decision.skill.args["radius"]), ("scout_island", radius))

        self.assertNotIn("dig", ex.acts)
        hold = planner.choose(state)
        self.assertIsNone(hold.skill)
        self.assertEqual(hold.idle_wake_on, "day")
        self.assertFalse(hold.env_stalled)
        self.assertIsNone(hold.blocked_goal_id)

    def test_engine_releases_rejected_night_target_without_repeating_tier3(self) -> None:
        for site, expected_day_wait in (
            ("exposed", False), ("sealed", True), ("adjacent_to_seal", False),
            ("dry_mine", True), ("open_mine_record", False), ("wet_mine", False), ("threatened_mine", False),
        ):
            with self.subTest(site=site):
                self._check_rejected_night_target(site, expected_day_wait)

    def _check_rejected_night_target(self, site, expected_day_wait) -> None:
        y = 54 if site.endswith("mine") or site == "open_mine_record" else 64
        blocks = {(0, y - 1, 0): "stone"}
        if site in ("dry_mine", "wet_mine", "threatened_mine"):
            blocks[0, y + 2, 0] = "stone"
        world = _ShelterGridWorld(pos=(0.5, y, 0.5), blocks=blocks, tod_seq=[18000])
        if site == "wet_mine":
            world.st["in_water"] = True
        if site == "threatened_mine":
            world.st["nearest_hostile"] = {"name": "zombie", "dist": 4.0}
        ex, state = world.session()
        if y == 54:
            memo_for(state).set_mine_shaft((10, 64, 0), heading=(-1, 0), lowest_pos=(0, y, 0))
        elif site in ("sealed", "adjacent_to_seal"):
            state.set_sealed_shelter({
                "pos": [0 if site == "sealed" else 1, y, 0], "dim": "overworld",
            })
        planner = CampaignPlanner(ledger=(), registry={})
        observer = Mock(server_advancements=(), target_goals=())
        logs = []
        sleeps = []
        now = 1000.0

        def clock():
            return now

        def sleep(seconds):
            nonlocal now
            sleeps.append(seconds)
            now += seconds
            if now >= 1060.0:
                world.set_dawn(23600)

        def select(current, _failures):
            if not is_night_shelter_window(current.st):
                return PlanDecision(None, "idle", "天亮，完成回归场景", stop_episode=True)
            return PlanDecision(None, "idle", "夜间无可用外迁",
                                blocked_goal_id=NightShelter.goal, env_stalled=True)

        loop = MainLoop(world, state, ex, planner, observer=observer, log=logs.append, sleep=sleep, clock=clock,
                        config=LoopConfig(idle_sleep_s=10, max_seconds=120, enable_monitor=False,
                                          enable_mob_relog=False, enable_roadside_scan=False))
        with (
            patch.object(world, "wait_ready", world.status, create=True),
            patch.object(planner, "select", side_effect=select),
            patch.object(planner, "abandon_goal", wraps=planner.abandon_goal) as abandon,
            patch.object(planner, "make_relocate_skill", wraps=planner.make_relocate_skill) as relocate,
            patch("mcagent.loop.engine.time.monotonic", side_effect=clock),
        ):
            result = loop.run()

        self.assertEqual(result.stop_reason, "goal_stopped_out")
        abandon.assert_called_once_with(NightShelter.goal, state=state)
        relocate.assert_not_called()
        self.assertFalse(any("goal_abandoned" in msg for msg in logs), logs)
        self.assertEqual(loop.failure_tier_state, "normal")
        waits = [call.kwargs for call in observer.on_dispatch_idle.call_args_list]
        self.assertGreater(len(waits), 1)
        if expected_day_wait:
            self.assertEqual(sleeps, [10.0] * 6)
        else:
            self.assertTrue(all(0 < seconds <= 4.0 for seconds in sleeps[1:]), sleeps)
            observer.on_skill_start.assert_not_called()
        for wait in waits[1:]:
            self.assertEqual(wait["wake_on"], "day" if expected_day_wait else "night_safety_recheck", waits)
            self.assertEqual(wait["deadline_tod"], SHELTER_DAWN_TICK if expected_day_wait else None, waits)
            if not expected_day_wait:
                self.assertIsNotNone(wait["deadline_mono"], wait)

    def test_canopy_shelter_preflight_reopens_after_daybreak(self) -> None:
        world = _ShelterGridWorld(blocks={(0, 63, 0): "oak_leaves"}, tod_seq=[18000])
        ex, state = world.session()
        planner = RulePlanner(min_verified="live")
        planner._night_wood_attempted = True
        shelter = planner.choose(state).skill
        self.assertIsInstance(shelter, NightShelter)
        with self.assertRaises(EnvBlocked) as blocked:
            drive(shelter, ex, state)
        planner.record_environment_block(shelter, blocked.exception, state)
        state.set_status({**state.snapshot(), "is_day": True, "time_of_day": 6000})
        planner.choose(state)
        state.set_status({**state.snapshot(), "is_day": False, "time_of_day": 18000})
        planner._night_wood_attempted = True
        self.assertIsInstance(planner.choose(state).skill, NightShelter)

    def test_shelter_site_is_reconsidered_when_seal_material_arrives(self) -> None:
        blocks = _flat_terrain()
        for y in (61, 62, 63):
            blocks[(0, y, 0)] = "clay"  # clay balls cannot seal the pit, but this isn't a canopy
        w = _ShelterGridWorld(blocks=blocks, tod_seq=[18000, 18000, 18000, 23600])
        ex, state = w.session()
        planner = CampaignPlanner(mode="focus", focus_skill="night_shelter", focus_args={"poll_interval_s": 0})
        shelter = planner.select(state, []).skill
        with self.assertRaises(EnvBlocked) as failed:
            drive(shelter, ex, state)
        planner.record_environment_block(shelter, failed.exception, state)
        self.assertIsNone(planner.select(state, []).skill)

        w.items["dirt"] = 1
        state.invalidate_inventory()
        state.refresh_inventory(w)
        retry = planner.select(state, []).skill
        self.assertIsInstance(retry, NightShelter)
        self.assertTrue(any(step["op"] == "place" for step in drive(retry, ex, state)))
        self.assertEqual(retry.verify_done(state), "")

    def test_sealed_shelter_suppresses_roof_mob_flee_and_breaks_on_hurt(self) -> None:
        st = _make_state(
            is_day=False,
            pos=(0.5, 61.0, 0.5),
            nearest_hostile={"id": 1, "name": "creeper", "dist": 2.2},
        )
        safety = Safety(RuntimeConfig())
        # 未封洞前，2.2m 苦力怕立即触发 urgent flee
        haz_open = safety.hazards(st)
        self.assertTrue(any(h["kind"] == "flee" and h["severity"] == "urgent" for h in haz_open))

        # 登记已封洞后，洞顶游荡苦力怕不得触发误逃生拆顶
        st.set_sealed_shelter({"pos": [0, 61, 0], "cap": [0, 63, 0], "kind": "dig3_fill1", "dim": "overworld", "entered_at": time.monotonic() - 2.0})
        haz_sealed = safety.hazards(st)
        self.assertFalse(any(h["kind"] == "flee" for h in haz_sealed))

        # 若洞内真的受击掉血，立即解除屏蔽恢复逃生
        st.last_hurt_at = time.monotonic()
        st.last_hurt_info = {"source": "mob_attack"}
        haz_hurt = safety.hazards(st)
        self.assertTrue(any(h["kind"] == "flee" for h in haz_hurt))


class StriderTrackScanTests(unittest.TestCase):
    def test_truncated_scan_verifies_far_lava_and_roof_before_accepting_track(self):
        blocks = {(x, 63, z): "stone" for x in range(-14, 15) for z in range(-14, 15)}
        blocks.update({(x, 64, 0): "lava" for x in range(1, 56)})
        blocks.update({(x, 67, 0): "stone" for x in range(1, 56)})
        for gap, expected in ((None, 55), ((47, 64, 0), 46), ((47, 67, 0), 46)):
            with self.subTest(gap=gap):
                world = _ShelterGridWorld(blocks=blocks)
                if gap is not None:
                    del world.blocks[gap]
                ex, state = world.session()
                grid = _scan_track_grid(ex)

                def verify_track():
                    length = yield from verify_overworld_lava_track(
                        ex, state, state.st, (1, 64, 0), 1, 0, grid,
                    )
                    self.assertEqual(length, expected)

                drive(verify_track(), ex)


class RelaxedNightPolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        skill_base._COOLDOWN.clear()
        reset_all_world_memos()

    def test_night_policy_and_skill_share_12600_boundary(self) -> None:
        planner = RulePlanner(min_verified="live")
        state = _make_state(is_day=True, time_of_day=12200)
        self.assertFalse(is_night_shelter_window(state.snapshot()))
        self.assertIsNone(planner.choose_survival_or_safe_mode(state))
        planner._night_wood_attempted = True  # 白天会清零；开局夜间短程补木（gather_wood 已是 live）已用过，下面只测避险
        state.set_status({**state.snapshot(), "time_of_day": 12600})
        self.assertTrue(is_night_shelter_window(state.snapshot()))
        self.assertEqual(planner.choose_survival_or_safe_mode(state).skill.name, "night_shelter")

    def test_light_defense_allows_work_only_while_healthy_and_clear(self) -> None:
        planner = RulePlanner(min_verified="live")
        planner._night_wood_attempted = True  # 开局夜间短程补木（gather_wood 已是 live）已用过，下面只测避险
        for items, armor in (({"stone_sword": 1, "shield": 1}, 0), ({"stone_sword": 1}, 6)):
            with self.subTest(items=items, armor=armor):
                st = _make_state(items=items, armor_points=armor, health=14.0)
                self.assertIsNone(planner.choose_survival_or_safe_mode(st))
                st.set_status({**st.snapshot(), "health": 13.0})
                self.assertEqual(planner.choose_survival_or_safe_mode(st).skill.name, "night_shelter")
                st.set_status({**st.snapshot(), "health": 20.0,
                               "nearest_hostile": {"name": "zombie", "dist": 11.0}})
                self.assertEqual(planner.choose_survival_or_safe_mode(st).skill.name, "night_shelter")

    def test_equipped_copper_with_sword_clears_night_shelter_gate(self) -> None:
        state = _make_state(items={"stone_sword": 1, "copper_chestplate": 1}, armor_points=0.0)
        sword = state.inventory["items"][0]
        armor = {"head": {"name": "copper_helmet"}, "chest": None, "legs": None, "feet": None}
        state.set_inventory({**state.inventory, "held": sword, "armor": armor})
        self.assertEqual(_armor_points_of(state), 2.0)
        self.assertEqual(_night_shelter_reason(state), "缺少夜间防卫装备(armor=2)")

        armor["chest"] = {"name": "copper_chestplate"}
        state.set_inventory({"items": [sword], "held": sword, "armor": armor})
        self.assertEqual(_armor_points_of(state), 6.0)
        self.assertIsNone(_night_shelter_reason(state))

        state.invalidate_inventory()
        self.assertEqual(_night_shelter_reason(state), "缺少夜间防卫装备(armor=0)")

    def test_night_armor_uses_higher_total_without_double_counting_chest_alias(self) -> None:
        state = _make_state(armor_points=3.0)
        armor = {
            "head": {"name": "minecraft:turtle_helmet"},
            "torso": {"name": "iron_chestplate"},
            "legs": {"name": "copper_leggings"},
            "feet": {"name": "copper_boots"},
        }
        state.set_inventory({"armor": armor})
        self.assertEqual(_armor_points_of(state), 12.0)

        armor["chest"] = armor["torso"]
        state.set_inventory({"armor": armor})
        self.assertEqual(_armor_points_of(state), 12.0)

        state.set_status({**state.snapshot(), "armor_points": 15.0})
        self.assertEqual(_armor_points_of(state), 15.0)

    def test_mob_at_7_5m_prefers_dig_in_while_close_mob_flees_first(self) -> None:
        planner = RulePlanner(min_verified="live")
        # 7.5m 僵尸（介于 6.5m 与无甲逃跑半径 9m 之间）：优先直接挖洞封口而非盲跑拉更多怪
        st_mid = _make_state(
            items={"stone_sword": 1}, is_day=False, time_of_day=16000, armor_points=0.0,
            nearest_hostile={"name": "zombie", "dist": 7.5},
        )
        dec_mid = planner.choose_urgent_survival_or_safe_mode(st_mid)
        self.assertIsNotNone(dec_mid)
        assert dec_mid is not None and dec_mid.skill is not None
        self.assertEqual(dec_mid.skill.name, "night_shelter")

        # 4.0m 贴脸僵尸：必须先 emergency_escape 拉距，绝不原地挨打挖洞
        st_close = _make_state(
            items={"stone_sword": 1}, is_day=False, time_of_day=16000, armor_points=0.0,
            nearest_hostile={"name": "zombie", "dist": 4.0},
        )
        dec_close = planner.choose_urgent_survival_or_safe_mode(st_close)
        self.assertIsNotNone(dec_close)
        assert dec_close is not None and dec_close.skill is not None
        self.assertEqual(dec_close.skill.name, "emergency_escape")

    def test_early_sleep_window_12600_triggers_bed_before_13000(self) -> None:
        planner = RulePlanner(min_verified="live")
        st = _make_state(items={"white_bed": 1}, is_day=True, time_of_day=12600, armor_points=0.0)
        st.set_status({**st.snapshot(), "on_ground": True})
        dec = planner.choose_survival_or_safe_mode(st)
        self.assertIsNotNone(dec)
        assert dec is not None and dec.skill is not None
        self.assertEqual(dec.skill.name, "sleep_in_bed")

    def test_underground_explore_fallback_skips_survey_island(self) -> None:
        planner = RulePlanner(min_verified="live")
        st_ug = _make_state(items={"stone_pickaxe": 1}, is_day=True, time_of_day=6000, pos=(100.5, 52.0, -50.5))
        sk = planner._choose_explore_fallback(
            st_ug, scout_radius=36, survey_reason="survey", scout_reason="scout",
        ).skill
        self.assertIsNotNone(sk)
        assert sk is not None
        self.assertEqual(sk.name, "scout_island")


class HighRttThroughputTests(unittest.TestCase):
    def test_scan_blocks_broad_census_skips_serial_get_block(self) -> None:
        world = ScriptedWorld(pos=(0.5, 64.0, 0.5))
        world.st["dimension"] = "overworld"
        world.queue("find_blocks", {
            "blocks": {
                "stone": {"count": 10, "nearest": [2, 64, 0], "dist": 2.0},
                "dirt": {"count": 10, "nearest": [3, 64, 0], "dist": 3.0},
                "oak_log": {"count": 5, "nearest": [4, 64, 0], "dist": 4.0},
            }
        })
        get_block_calls = 0
        orig_get_block = world.get_block

        def _counting_get_block(pos):
            nonlocal get_block_calls
            get_block_calls += 1
            return orig_get_block(pos)

        world.get_block = _counting_get_block
        ex, state = world.session()
        res = scan_blocks(ex, state, types=None, radius=32, limit=64)
        self.assertEqual(res["status"], "found")
        self.assertEqual(len(res["blocks"]), 3)
        self.assertEqual(get_block_calls, 0, "broad census scan_blocks(types=None) must not issue serial get_block")

    def test_roadside_structure_blocks_excludes_invalid_glow_berries(self) -> None:
        _, blocks = _roadside_structure_blocks("overworld")
        self.assertNotIn("glow_berries", blocks)
        self.assertIn("cave_vines_plant", blocks)
        self.assertIn("cave_vines", blocks)


if __name__ == "__main__":
    unittest.main()
