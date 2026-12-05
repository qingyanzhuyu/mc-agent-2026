"""孤柱顶判断与逐格下挖脱困（C-1559）。

真机 ep-001053：bot 站在自己垫夜留下的 1×2 柱子顶 (28160.5, 71, 10239.5)，
脚下一列 planks/crafting_table/cobblestone，周围 8 方向 4 层全是空气；`move_to`
到任何 8 格外的落点都 `path_not_found`，`recover_move` 又把回退目标选回柱顶，
整段 29 分钟没有技能能推进。

本模块只做两件事：
1. `is_isolated_pillar_top()`：判定"脚下是可挖柱子、四周 4 层无落脚"的孤柱顶，
   给 `nav.recover_move` 拒绝把回退目标选到柱顶；
2. `escape_pillar_top()`：在孤柱顶逐格挖自己脚下的柱子（每挖一格前确认下一格
   不是岩浆/水），离地 ≤3 格时直接走下柱；`collect=True` 保证 crafting_table
   等掉落被捡回。

模块不注册技能、不收坐标参数：坐标全部来自 `state.refresh_status()` 的当场观察。
"""
from __future__ import annotations

import math
import time
from collections.abc import Generator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

from ..cardhit import card_hit
from ..runtime import Replan
from . import nav_control
from .base import failure, rec
from .items import AIR, PASSABLE_COVER, bare, best_pickaxe
from .sightline import block_cell
from .terrain_scan import terrain_blocks
from .voxel_cache import voxel_cache_for

if TYPE_CHECKING:
    from ..runtime import Executor, State

Cell = tuple[int, int, int]

_EIGHT: tuple[tuple[int, int], ...] = (
    (1, 0), (-1, 0), (0, 1), (0, -1),
    (1, 1), (1, -1), (-1, 1), (-1, -1),
)
_CARDINAL: tuple[tuple[int, int], ...] = _EIGHT[:4]
#: 周围 8 方向要连续空出来的层数：脚下那一层 + 再往下 3 层 = 落差 ≥4。
_AIR_LAYERS = 4
#: 再往下探多少格找邻格地面；超出仍无地面时不尝试下挖（可能是悬崖/虚空）。
_GROUND_DEPTH = 12
#: 离地 ≤3 格时走下柱（3 格摔落不掉血）。
_SAFE_DROP = 3
#: 一次最多挖几格，防止异常地形里无限循环。
_MAX_DIGS = 24
_FLUIDS = frozenset({"water", "flowing_water", "lava", "flowing_lava", "bubble_column"})
_HARMFUL = _FLUIDS | frozenset({
    "fire", "soul_fire", "campfire", "soul_campfire", "magma_block",
    "cactus", "powder_snow", "sweet_berry_bush",
})
_GROUND_COVER = PASSABLE_COVER | {"snow"}
#: 这些方块没有镐就无法正常挖开；孤柱顶下挖前必须先确认背包里有镐。
_PICK_BLOCKS = frozenset({
    "stone", "cobblestone", "deepslate", "cobbled_deepslate", "andesite", "diorite", "granite",
    "tuff", "calcite", "dripstone_block", "sandstone", "red_sandstone", "smooth_basalt",
    "mossy_cobblestone", "stone_bricks", "amethyst_block", "coal_ore", "deepslate_coal_ore",
    "copper_ore", "deepslate_copper_ore", "iron_ore", "deepslate_iron_ore",
    "lapis_ore", "deepslate_lapis_ore", "redstone_ore", "deepslate_redstone_ore",
    "gold_ore", "deepslate_gold_ore", "diamond_ore", "deepslate_diamond_ore",
    "emerald_ore", "deepslate_emerald_ore",
})
#: 明确挖不动/不该挖的方块（section 快照没有 hardness 时靠名字兜底）。
_HARD_BLOCKS = frozenset({
    "bedrock", "barrier", "obsidian", "crying_obsidian", "ancient_debris", "reinforced_deepslate",
    "iron_block", "gold_block", "diamond_block", "emerald_block", "netherite_block",
    "copper_block", "raw_iron_block", "raw_copper_block", "raw_gold_block",
    "respawn_anchor", "enchanting_table", "anvil", "chipped_anvil", "damaged_anvil",
})
_SOFT_ACTION_FAILURES = frozenset({
    "missing_item", "out_of_reach", "dig_unconfirmed", "nothing_to_dig", "not_diggable",
    "blocked_by_self", "no_support", "path_not_found", "unreachable", "unreachable_recent",
    "stalled", "move_timeout", "timeout", "unsupported_api",
})


@dataclass(frozen=True)
class PillarTop:
    """一次孤柱顶观察；`ground_y`/`drop` 只在深观察时填写。"""

    feet: Cell
    block: Mapping
    ground_y: Optional[int]
    drop: Optional[int]
    walk_dir: tuple[int, int]


def _name(blocks: Mapping[Cell, dict], cell: Cell) -> str:
    block = blocks.get(cell)
    return bare(block.get("name")) if isinstance(block, Mapping) else ""


def _diggable(block: Mapping) -> bool:
    name = bare(block.get("name"))
    if not name or name in AIR or name in _HARMFUL or name in _HARD_BLOCKS:
        return False
    if block.get("diggable") is False:
        return False
    hardness = block.get("hardness")
    if type(hardness) in (int, float) and (hardness < 0 or hardness > 3.5):
        return False
    return True


def _needs_pick(block: Mapping) -> bool:
    name = bare(block.get("name"))
    return name in _PICK_BLOCKS or name.endswith("_terracotta")


def _read(ex: "Executor", state: "State", cells: Sequence[Cell], *, reason: str) -> dict[Cell, dict]:
    dim = str((state.st or {}).get("dimension") or "overworld")
    return terrain_blocks(
        ex.client, cells, reason=reason, cache=voxel_cache_for(state),
        dimension=dim, force=True,
    )


def inspect_pillar_top(
    ex: "Executor", state: "State", pos: Optional[Sequence[float]] = None, *,
    st: Optional[dict] = None, deep: bool = True,
) -> Optional[PillarTop]:
    """站在孤柱顶时返回观察；`deep=True` 时顺带算出最近的邻格地面和走下柱的方向。

    判定完全按当场方块：脚下那一格可挖，且周围 8 个水平邻格在脚下块那一层到
    再往下 3 层都是空气。阶段一读到 9 格就能排除普通地面，正常站位开销很小。
    """
    st = st if st is not None else (state.st or {})
    pos = pos if pos is not None else st.get("pos")
    if not pos:
        return None
    x, y, z = block_cell(pos)
    feet_cell: Cell = (x, y - 1, z)
    ring1 = [(x + dx, y - 1, z + dz) for dx, dz in _EIGHT]
    first = _read(ex, state, [feet_cell, *ring1], reason="孤柱顶判断读取脚下块与同层八邻")
    feet_block = first.get(feet_cell) or {}
    if not _diggable(feet_block):
        return None
    if any(_name(first, cell) not in AIR for cell in ring1):
        return None

    ring = [(x + dx, y - dy, z + dz) for dx, dz in _EIGHT for dy in range(2, 2 + _AIR_LAYERS - 1)]
    names = dict(first)
    if ring:
        names.update(_read(ex, state, ring, reason="孤柱顶判断读取再往下三层八邻"))
    if any(_name(names, cell) not in AIR for cell in ring):
        return None
    if not deep:
        return PillarTop((x, y, z), feet_block, None, None, (0, 0))

    top_y = y - (2 + _AIR_LAYERS - 1)
    side_scan = [(x + dx, yy, z + dz) for dx, dz in _CARDINAL for yy in range(top_y, top_y - _GROUND_DEPTH, -1)]
    names.update(_read(ex, state, side_scan, reason="孤柱顶判断读取四邻地面"))
    best: Optional[tuple[int, int, int]] = None  # (ground_y, dx, dz)
    for dx, dz in _CARDINAL:
        for yy in range(top_y, top_y - _GROUND_DEPTH, -1):
            name = _name(names, (x + dx, yy, z + dz))
            if name in AIR or name in _GROUND_COVER:
                continue
            if name and name not in _HARMFUL:
                ground_y = yy + 1
                if best is None or ground_y > best[0]:
                    best = (ground_y, dx, dz)
            break
    if best is None:
        return PillarTop((x, y, z), feet_block, None, None, (0, 0))
    ground_y, dx, dz = best
    drop = y - ground_y
    if drop < 0:
        return PillarTop((x, y, z), feet_block, None, None, (0, 0))
    return PillarTop((x, y, z), feet_block, ground_y, drop, (dx, dz))


def is_isolated_pillar_top(
    ex: "Executor", state: "State", pos: Optional[Sequence[float]] = None, *,
    st: Optional[dict] = None,
) -> bool:
    """只做浅判断：够给 `move_to_recover` 拒绝回柱顶，不要求能找到邻格地面。"""
    return inspect_pillar_top(ex, state, pos, st=st, deep=False) is not None


def _held_name(state: "State") -> str:
    held = (state.st or {}).get("held")
    return bare(held.get("name")) if isinstance(held, Mapping) else bare(held)


def _column_below(
    ex: "Executor", state: "State", feet: Cell,
) -> Optional[tuple[Mapping, Optional[int], Optional[int]]]:
    """读脚下那一格和再往下三格：返回 (脚下块, 下一落脚块 y, 挖掉后落几格)。

    下一格是岩浆/水，或 3 格内没有落脚块时返回 None —— 不挖。
    """
    x, y, z = feet
    cells = [(x, y - k, z) for k in range(1, 2 + _SAFE_DROP)]
    blocks = _read(ex, state, cells, reason="孤柱顶下挖前确认下一格不是岩浆/水")
    feet_block = blocks.get((x, y - 1, z)) or {}
    if not _diggable(feet_block):
        return None
    for k in range(2, 2 + _SAFE_DROP):
        cell = (x, y - k, z)
        name = _name(blocks, cell)
        if name in AIR or name in _GROUND_COVER:
            continue
        if name in _HARMFUL:
            return None
        fall = y - (cell[1] + 1)
        return feet_block, cell[1], fall if fall > 0 else None
    return None


def _await_ground(ex: "Executor", state: "State", *, before_y: int) -> Optional[dict]:
    """等角色落到下一格；超过 1 秒还没掉下去就不认这次下挖，避免在悬浮状态继续。"""
    deadline = time.monotonic() + 1.0
    while True:
        st = state.refresh_status(ex.client, max_age_s=0)
        if st.get("alive") is False:
            return None
        pos = st.get("pos")
        if pos and st.get("on_ground") is True and block_cell(pos)[1] < before_y:
            return st
        if time.monotonic() > deadline:
            return None
        time.sleep(0.15)


def _await_landing(ex: "Executor", state: "State", *, ground_y: int) -> Optional[dict]:
    deadline = time.monotonic() + 1.0
    while True:
        st = state.refresh_status(ex.client, max_age_s=0)
        if st.get("alive") is False:
            return None
        pos = st.get("pos")
        if pos and st.get("on_ground") is True and block_cell(pos)[1] <= ground_y:
            return st
        if time.monotonic() > deadline:
            return None
        time.sleep(0.15)


def _walk_off(
    ex: "Executor", state: "State", feet: Cell, ground_y: int, walk_dir: tuple[int, int],
) -> Generator[dict, None, bool]:
    """离地 ≤3 格时直接走下柱；控制接口不可用时退回一次同格短距 move_to。"""
    if walk_dir == (0, 0):
        return False
    dx, dz = walk_dir
    x, _, z = feet
    target = [x + dx + 0.5, float(ground_y), z + dz + 0.5]
    try:
        if nav_control.available(ex):
            yaw = math.atan2(-dx, -dz)
            res = ex.control(forward=True, yaw=yaw, ms=450, stop_on=("death", "hurt"))
            yield rec("control", res, yaw=yaw, reason="pillar_walk_off")
        else:
            res = ex.move_to(pos=target, rng=0.4, timeout=5.0, retries=0)
            yield rec("move_to", res, pos=target, reason="pillar_walk_off")
    except Replan as exc:
        if "抢占" in str(exc):
            raise
        return False
    st = _await_landing(ex, state, ground_y=ground_y)
    if st is None:
        return False
    if st.get("in_water") or st.get("in_lava") or st.get("on_fire"):
        return False
    return True


def _soft_failure(exc: Replan) -> bool:
    return failure(exc)[0] in _SOFT_ACTION_FAILURES


def escape_pillar_top(
    ex: "Executor", state: "State", pos: Optional[Sequence[float]] = None, *,
    st: Optional[dict] = None,
) -> Generator[dict, None, Optional[bool]]:
    """孤柱顶脱困。

    返回 None：当前不是孤柱顶，调用方继续原流程；
    返回 True：已下挖/走下柱并确认落到地面附近；
    返回 False：确认是孤柱顶但无法安全脱困（缺镐、下一格是液体、无邻格地面……）。
    """
    info = inspect_pillar_top(ex, state, pos, st=st, deep=True)
    if info is None or info.ground_y is None or info.drop is None:
        # 没有可确认的邻格地面（悬空柱/标高处无落脚）时不当成可脱困的孤柱顶，
        # 交给调用方原有流程；否则稀疏地形也会把普通站位误判成必须立刻下挖。
        return None
    ground_y, walk_dir = info.ground_y, info.walk_dir
    first = True
    for _ in range(_MAX_DIGS):
        st = state.refresh_status(ex.client, max_age_s=0)
        if st.get("alive") is False or not st.get("pos"):
            return False
        feet = block_cell(st["pos"])
        remaining = feet[1] - ground_y
        if remaining <= 0:
            return True
        if remaining <= _SAFE_DROP and (yield from _walk_off(ex, state, feet, ground_y, walk_dir)):
            return True
        column = _column_below(ex, state, feet)
        if column is None:
            return False
        feet_block, next_support_y, fall = column
        if next_support_y is None or fall is None or fall > _SAFE_DROP:
            return False
        if _needs_pick(feet_block):
            state.refresh_inventory(ex.client)
            pick = best_pickaxe(state)
            if not pick:
                return False
            if _held_name(state) != pick:
                try:
                    res = ex.equip(pick, "hand")
                except Replan as exc:
                    if "抢占" in str(exc) or not _soft_failure(exc):
                        raise
                    return False
                yield rec("equip", res, item=pick, reason="pillar_descent")
        if first:
            card_hit("C-1559", "孤柱顶往下挖自己的柱子")
            first = False
        dig_pos = [feet[0], feet[1] - 1, feet[2]]
        try:
            res = ex.dig(dig_pos, collect=True)
        except Replan as exc:
            if "抢占" in str(exc) or not _soft_failure(exc):
                raise
            return False
        yield rec("dig", res, pos=dig_pos, reason="pillar_descent")
        if _await_ground(ex, state, before_y=feet[1]) is None:
            return False
    return False
