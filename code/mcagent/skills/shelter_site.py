"""出生点避难所地形选址与轻量整平 L2 原语（支持丘陵 1 格高差削平/垫平与清草/花/低矮树叶）。

遵守 AGENTS.md §9 全部约束：
- 纯 L2 原语，禁止 `@register`、禁止继承 `Skill`、禁止导入 `mcagent.loop`；
- 严禁破坏既有营地箱/工作台/熔炉/床，严禁悬空建房，严禁进水/岩浆/保护区。
"""
from __future__ import annotations

import math
from collections.abc import Callable, Collection, Generator, Iterable, Iterator, Mapping, Sequence
from time import monotonic
from typing import Any, Optional

from ..cardhit import card_hit
from ..client import ApiError, Client
from ..runtime import EnvBlocked, Executor, Replan, State
from .camp_plan import is_protected_cell
from .items import AIR, PASSABLE_COVER, PLACEABLE_BLOCKS, bare, is_clear_space, is_safe_solid_floor
from .mining import SOLID_SUPPORT, matches_fluid
from .observations import observe_block
from .shelter_terrain import needs_dry_state, point_block, point_block_or_empty, section_blocks
from .sightline import block_cell
from .voxel_cache import voxel_cache_for
from .world_memo import BED_BLOCKS, memo_for

Cell = tuple[int, int, int]
DoorDirection = tuple[int, int]
_DOOR_DIRECTIONS = ((0, 1), (1, 0), (0, -1), (-1, 0))
_EXIT_SUPPORT = SOLID_SUPPORT | frozenset(PLACEABLE_BLOCKS) | {
    "podzol", "rooted_dirt", "sand", "red_sand", "gravel", "snow_block", "moss_block", "blackstone",
}
_FLUID_OR_BEDROCK: frozenset[str] = frozenset({
    "water", "lava", "flowing_water", "flowing_lava", "bubble_column", "bedrock", "obsidian", "nether_portal",
})
_PROTECTED_CAMP_BLOCKS: frozenset[str] = frozenset({
    "chest", "trapped_chest", "ender_chest", "furnace", "blast_furnace",
    "smoker", "crafting_table", "torch", "wall_torch",
}) | frozenset(BED_BLOCKS)
_EXTRA_FOLIAGE: frozenset[str] = frozenset({
    "short_grass", "tall_grass", "fern", "large_fern", "dead_bush", "vine",
    "snow", "snow_layer", "leaf_litter", "moss_carpet", "azalea", "flowering_azalea",
    "pink_petals", "wildflowers", "bush", "firefly_bush", "sweet_berry_bush",
    "dandelion", "poppy", "blue_orchid", "allium", "azure_bluet",
    "red_tulip", "orange_tulip", "white_tulip", "pink_tulip",
    "oxeye_daisy", "cornflower", "lily_of_the_valley", "sunflower",
    "lilac", "rose_bush", "peony", "brown_mushroom", "red_mushroom", "sugar_cane",
})
_CLEARABLE_COVER: frozenset[str] = AIR | PASSABLE_COVER | _EXTRA_FOLIAGE
_TRIM_TERRAIN: frozenset[str] = frozenset({
    "grass_block", "dirt", "coarse_dirt", "podzol", "rooted_dirt", "mud", "clay",
    "sand", "red_sand", "gravel", "stone", "cobblestone", "cobbled_deepslate",
    "andesite", "diorite", "granite", "tuff", "deepslate", "snow_block", "moss_block",
})
_PAD_BLOCKS: tuple[str, ...] = ("dirt", "cobblestone", "cobbled_deepslate", "stone_bricks", "blackstone")
_RING_RADII = (4, 7, 10, 14, 18, 22, 26, 32)
_RING_DIRS: tuple[tuple[float, float], ...] = (
    (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0),
    (0.707, 0.707), (-0.707, 0.707), (0.707, -0.707), (-0.707, -0.707),
)
_SITE_RADIUS = 2
_MAX_CANDIDATES = 25
_SCAN_SECONDS = 15.0
_MAX_FALLBACK_READS = 180
_MAX_COLD_UNLOADED_CHUNKS = 3
_TERRAIN_RETRY_S = 180.0
_NO_SITE = "选址预算内未找到平坦或可轻量整平的干燥 5×5 避难所地基"
_SEARCH_VOLUME = "营地、当前位置与出生点外缘（最多 25 候选、15 秒选址窗口）"
_CHUNKS_LOADING = "避难所选址期间周围区块尚未加载完成 (not_loaded)"
MAX_PAD_CELLS = 10
MAX_TRIM_CELLS = 10
MAX_TOTAL_EDITS = 14


class _SiteScanLimit(Exception):
    """Stop scanning and keep the best fully evaluated site."""


class ShelterTerrainBlocked(EnvBlocked):
    """A loaded, unfiltered terrain scan found no valid foundation."""

    def __init__(self, origin: Cell):
        super().__init__(_NO_SITE, missing_predicate="shelter_flat_site", searched_volume=_SEARCH_VOLUME,
                         wake_on="cooldown", retry_after_s=_TERRAIN_RETRY_S)
        self.origin = origin


def is_clearable_cover(name: str) -> bool:
    """判断方块是否为空、草/花/积雪或低矮树叶等可安全清理的表层覆盖物。"""
    b = bare(name)
    return not b or b in _CLEARABLE_COVER or b.endswith("_leaves")


def _footprint_columns(radius: int) -> Iterator[tuple[int, int]]:
    yield 0, 0
    if radius == 0:
        return
    # Retain the cheap corner vetoes from the coarse scan, then fill in from the center out.
    for dx in (-radius, radius):
        for dz in (-radius, radius):
            yield dx, dz
    for ring in range(1, radius + 1):
        for dx in range(-ring, ring + 1):
            for dz in range(-ring, ring + 1):
                if max(abs(dx), abs(dz)) == ring and not (abs(dx) == abs(dz) == radius):
                    yield dx, dz


def shelter_block_reader(
    ex: Executor, cells: Iterable[Cell], *, reason: str, force: bool = False, dimension: str | None = None,
    needs_state: Callable[[str], bool] | None = needs_dry_state,
) -> Callable[[Cell], dict]:
    """Read one observation footprint, preserving point-read semantics for section misses."""
    client = ex.client
    if not issubclass(type(client), Client):
        return lambda cell: observe_block(ex, cell, force=force)
    observed = section_blocks(client, cells, dimension=dimension, force=force,
                              needs_state=needs_state, reason=reason)

    def read(cell: Cell) -> dict:
        if cell not in observed:
            observed[cell] = point_block_or_empty(ex, cell, force=force)
        return observed[cell]

    return read


def shelter_stance_cells(cell: Cell) -> tuple[Cell, Cell, Cell]:
    x, y, z = cell
    return (x, y - 1, z), cell, (x, y + 1, z)


def _dry_stance(floor: dict, feet: dict, head: dict) -> bool:
    return (
        bare(floor.get("name")) not in _FLUID_OR_BEDROCK
        and is_safe_solid_floor(floor)
        and is_clear_space(feet)
        and is_clear_space(head)
        and not any(matches_fluid(block) for block in (floor, feet, head))
    )


def confirm_shelter_stance(ex: Executor, cell: Cell) -> bool:
    cells = shelter_stance_cells(cell)
    read = shelter_block_reader(ex, cells, force=True, reason="shelter_arrival_stance")
    return _dry_stance(*(read(p) for p in cells))


def shelter_passage(center: Cell, direction: DoorDirection) -> tuple[Cell, Cell, Cell]:
    """Interior stance, threshold, and exterior stance of a straight Tier 1 exit."""
    x, y, z = center
    dx, dz = direction
    return (x + dx, y, z + dz), (x + 2 * dx, y, z + 2 * dz), (x + 3 * dx, y, z + 3 * dz)


def shelter_exit_cells(center: Cell) -> Iterator[Cell]:
    for direction in _DOOR_DIRECTIONS:
        for stance in shelter_passage(center, direction):
            yield from shelter_stance_cells(stance)


def camp_refuge_apron_footings(state: State, *, dimension: str) -> tuple[Cell, ...]:
    """Keep the exterior treads of a recorded Tier 1 shelter out of excavation plans."""
    if dimension != "overworld" or not (camp := memo_for(state).get_camp(dimension=dimension)):
        return ()
    if camp["shelter_tier"] < 1:
        return ()
    center = block_cell(camp["pos"])
    # The camp memo has no door orientation. Reserve one support cell per possible door.
    return tuple(shelter_stance_cells(shelter_passage(center, direction)[2])[0]
                 for direction in _DOOR_DIRECTIONS)


def _site_coverage(center: Cell, radius: int, *, max_delta: int = 0) -> Iterator[Cell]:
    cx, cy, cz = center
    for dx, dz in _footprint_columns(radius):
        for y in range(cy - max_delta - 2, cy + max_delta + 3):
            yield cx + dx, y, cz + dz
    if radius == _SITE_RADIUS:
        for direction in _DOOR_DIRECTIONS:
            x, _, z = shelter_passage(center, direction)[2]
            for y in range(cy - max_delta - 1, cy + max_delta + 2):
                yield x, y, z


def shelter_exit_cell_is_dry(read: Callable[[Cell], dict], cell: Cell, *, open_door: str = "") -> bool:
    x, y, z = cell
    floor = read((x, y - 1, z))
    if bare(floor.get("name")) not in _EXIT_SUPPORT or matches_fluid(floor):
        return False
    if open_door:
        return shelter_door_open(read, cell, open_door) is True
    for dy in (0, 1):
        block = read((x, y + dy, z))
        if matches_fluid(block) or not is_clear_space(block):
            return False
    return True


def shelter_door_open(read: Callable[[Cell], dict], threshold: Cell, door: str) -> bool | None:
    """None means neither open nor closed has been confirmed for both halves."""
    x, y, z = threshold
    opened = None
    for dy, half in enumerate(("lower", "upper")):
        block = read((x, y + dy, z))
        props = block.get("properties") or {}
        raw = props.get("open")
        if (bare(block.get("name")) != door or props.get("half") != half or matches_fluid(block)
                or raw not in (True, False, "true", "false")):
            return None
        current = raw in (True, "true")
        if opened is not None and opened != current:
            return None
        opened = current
    return opened


def shelter_door_directions(read: Callable[[Cell], dict], center: Cell) -> Iterator[DoorDirection]:
    for direction in _DOOR_DIRECTIONS:
        # During selection the two columns inside the footprint are already observed.
        if all(shelter_exit_cell_is_dry(read, cell) for cell in shelter_passage(center, direction)):
            yield direction


def evaluate_shelter_site(
    ex: Executor, cx: int, cy: int, cz: int, *, radius: int = _SITE_RADIUS,
    _read: Optional[Callable[[Cell], dict]] = None,
) -> Optional[dict[str, Any]]:
    """按列惰性检查干燥且最多 ±1 格轻量整平的地基。"""
    read = _read if _read is not None else shelter_block_reader(
        ex, _site_coverage((cx, cy, cz), radius), reason="shelter_site_footprint",
    )

    pad_cells: list[Cell] = []
    trim_cells: list[Cell] = []
    foliage_cells: list[Cell] = []
    stand_cells: list[Cell] = []

    for dx, dz in _footprint_columns(radius):
        x, z = cx + dx, cz + dz
        floor, feet, head = (x, cy - 1, z), (x, cy, z), (x, cy + 1, z)
        perimeter = max(abs(dx), abs(dz)) == radius
        if is_protected_cell(feet):
            return None

        below = read(floor)
        floor_name = bare(below.get("name"))
        if not floor_name or floor_name in _FLUID_OR_BEDROCK:
            return None
        pad = not is_safe_solid_floor(below)
        if pad:
            if not is_clearable_cover(floor_name):
                return None
            support = read((x, cy - 2, z))
            if bare(support.get("name")) in _FLUID_OR_BEDROCK or not is_safe_solid_floor(support):
                return None
            pad_cells.append(floor)
            if len(pad_cells) > MAX_PAD_CELLS or len(pad_cells) + len(trim_cells) > MAX_TOTAL_EDITS:
                return None
            if floor_name not in AIR:
                foliage_cells.append(floor)

        feet_block = read(feet)
        feet_name = bare(feet_block.get("name"))
        if not feet_name or feet_name in _FLUID_OR_BEDROCK:
            return None
        trim = not pad and feet_name in _TRIM_TERRAIN
        if trim:
            trim_cells.append(feet)
            if len(trim_cells) > MAX_TRIM_CELLS or len(pad_cells) + len(trim_cells) > MAX_TOTAL_EDITS:
                return None
        elif feet_name in _PROTECTED_CAMP_BLOCKS:
            if perimeter or pad:
                return None
        elif not is_clearable_cover(feet_name):
            return None
        elif feet_name not in AIR:
            foliage_cells.append(feet)

        head_block = read(head)
        head_name = bare(head_block.get("name"))
        if not head_name or head_name in _FLUID_OR_BEDROCK:
            return None
        if head_name in _PROTECTED_CAMP_BLOCKS:
            if perimeter or pad or trim:
                return None
        elif not is_clearable_cover(head_name):
            return None
        elif head_name not in AIR:
            foliage_cells.append(head)
        if not pad and not trim and _dry_stance(below, feet_block, head_block):
            stand_cells.append(feet)

    if radius == _SITE_RADIUS and next(shelter_door_directions(read, (cx, cy, cz)), None) is None:
        return None

    # Check the roof only after the ground-level columns pass, retaining its safety vetoes.
    for dx, dz in _footprint_columns(radius):
        name = bare(read((cx + dx, cy + 2, cz + dz)).get("name"))
        if not name or name in _FLUID_OR_BEDROCK:
            return None
        if max(abs(dx), abs(dz)) == radius and name in _PROTECTED_CAMP_BLOCKS:
            return None
    return {
        "center": (cx, cy, cz),
        "pad_cells": pad_cells,
        "trim_cells": trim_cells,
        "foliage_cells": foliage_cells,
        "stand_cells": stand_cells,
        "edit_cost": len(pad_cells) + len(trim_cells),
    }


def _probe_surface_ys(
    read: Callable[[Cell], dict], x: int, y: int, z: int, *, max_delta: int,
) -> Iterator[int]:
    """先试基准高度，再按高差查至多两处地表，沿用地基读过的方块。"""
    floor = read((x, y - 1, z))
    name = bare(floor.get("name"))
    if name and name not in _FLUID_OR_BEDROCK:
        if is_safe_solid_floor(floor) or (
            is_clearable_cover(name) and is_safe_solid_floor(read((x, y - 2, z)))
        ):
            yield y
    hits = 0
    for delta in range(1, max_delta + 1):
        for sy in (y - delta, y + delta):
            if not is_safe_solid_floor(read((x, sy - 1, z))):
                continue
            name = bare(read((x, sy, z)).get("name"))
            if name and (is_clearable_cover(name) or name in _PROTECTED_CAMP_BLOCKS):
                yield sy
                hits += 1
                if hits == 2:
                    return


def select_shelter_center(ex: Executor, state: State, dim: str) -> Cell:
    return select_shelter_site(ex, state, dim)["center"]


def select_shelter_site(
    ex: Executor, state: State, dim: str, *, excluded: Collection[Cell] = (),
) -> dict[str, Any]:
    """有界搜索干燥 5×5 地基，并返回已验证的整平方案。"""
    deadline = monotonic() + _SCAN_SECONDS
    st = state.refresh_status(ex.client, max_age_s=0)
    if st.get("ready") is False or st.get("alive") is False:
        raise Replan("世界未就绪或角色未存活，停止扫描避难所地基")
    cur = block_cell(st.get("pos"))
    memo = memo_for(state)
    camp = memo.get_camp(dimension=dim)
    spawn = memo.get_spawn(dimension=dim)

    priority_pts: list[Cell] = []
    if isinstance(camp, Mapping) and camp.get("pos"):
        priority_pts.append(block_cell(camp["pos"]))
    if cur not in priority_pts:
        priority_pts.append(cur)

    anchor = block_cell(spawn) if spawn is not None else cur
    client = ex.client
    voxels = None if issubclass(type(client), Client) else voxel_cache_for(state)
    remaining_fallback_reads = _MAX_FALLBACK_READS
    prefetched_reads = 0
    observed: dict[Cell, dict] = {}
    unloaded_chunks: set[tuple[int, int]] = set()
    read_succeeded = False
    seen: set[Cell] = set()
    best = None
    best_score = None

    def check_deadline() -> None:
        if monotonic() >= deadline:
            raise _SiteScanLimit

    def prefetch(centers: Iterable[Cell], *, max_delta: int, reason: str) -> dict[Cell, dict]:
        check_deadline()
        return section_blocks(
            client,
            (cell for center in centers for cell in _site_coverage(center, _SITE_RADIUS, max_delta=max_delta)
             if (cell[0] // 16, cell[2] // 16) not in unloaded_chunks),
            dimension=dim, needs_state=needs_dry_state, reason=reason,
        )

    def read(cell: Cell) -> dict:
        nonlocal remaining_fallback_reads, prefetched_reads, read_succeeded
        check_deadline()
        # API §3.4: not_loaded applies to the entire chunk. Do not probe it again this scan.
        chunk = (cell[0] // 16, cell[2] // 16)
        if chunk in unloaded_chunks:
            card_hit("C-419", "跳过本轮已确认未加载区块的重复查块")
            return {}
        if (block := observed.get(cell)) is not None:
            prefetched_reads += 1
            if prefetched_reads == 500:  # The old combined read cap was 499.
                card_hit("C-1246", "使用区块段预取证据继续扫描，超过旧查块上限")
            read_succeeded = True
            return block
        if remaining_fallback_reads == 0:
            raise _SiteScanLimit
        remaining_fallback_reads -= 1
        try:
            if voxels is None:
                block = point_block(client, cell)
            else:
                block = voxels.get_block(client, cell, dimension=dim, require_snapshot=True)
        except ApiError as exc:
            if exc.code != "not_loaded":
                raise
            unloaded_chunks.add(chunk)
            if not read_succeeded and len(unloaded_chunks) >= _MAX_COLD_UNLOADED_CHUNKS:
                card_hit("C-419", "选址未读到已加载方块，连续三个区块未加载，停止扫描")
                raise Replan(_CHUNKS_LOADING) from exc
            return {}
        read_succeeded = True
        return block

    def scan_column(x: int, y: int, z: int, *, max_delta: int, priority: bool = False) -> bool:
        nonlocal best, best_score
        for sy in _probe_surface_ys(read, x, y, z, max_delta=max_delta):
            center = (x, sy, z)
            if center in seen or center in excluded:
                continue
            seen.add(center)
            site = evaluate_shelter_site(ex, *center, _read=read)
            check_deadline()
            if site is not None:
                cost = site["edit_cost"]
                bonus = (20.0 if sy == y else 15.0) if priority else 0.0
                score = (cost, round(math.dist(center, anchor) - bonus, 2), center)
                if best_score is None or score < best_score:
                    best, best_score = site, score
                if cost == 0:
                    return True
            if len(seen) >= _MAX_CANDIDATES:
                raise _SiteScanLimit
        return False

    try:
        for pt in priority_pts:
            if is_protected_cell(pt):
                continue
            observed = prefetch((pt,), max_delta=2, reason="shelter_site_priority")
            if scan_column(*pt, max_delta=2, priority=True):
                return best
        for r in _RING_RADII:
            ring = [
                (anchor[0] + round(r * ux), anchor[1], anchor[2] + round(r * uz))
                for ux, uz in _RING_DIRS
            ]
            ring = [pt for pt in ring if not is_protected_cell(pt)]
            observed = prefetch(ring, max_delta=4, reason="shelter_site_ring")
            if ring and r < 10:
                card_hit("C-1246", "检查 4 或 7 格近场环线的避难所地基")
            for pt in ring:
                if scan_column(*pt, max_delta=4):
                    return best
            if best_score is not None and (
                (r == 14 and best_score[0] <= 2) or (r == 18 and best_score[0] <= 4)
            ):
                break
    except _SiteScanLimit:
        pass

    if best is not None:
        return best
    if unloaded_chunks:
        card_hit("C-419", "选址无可用地基且区块观测不足，改为临时重规划")
        raise Replan(_CHUNKS_LOADING)
    if read_succeeded and not excluded:
        raise ShelterTerrainBlocked(cur)

    raise EnvBlocked(
        _NO_SITE,
        missing_predicate="shelter_flat_site",
        searched_volume=_SEARCH_VOLUME,
        wake_on="chunk_moved",
    )


def _pick_pad_block(state: State) -> Optional[str]:
    return next((b for b in _PAD_BLOCKS if state.count(b) >= 1), None)


def level_shelter_footprint(
    ex: Executor,
    state: State,
    center: Cell,
    *,
    memo: Any,
    dim: str,
    clear_fn: Callable[..., Generator[dict, None, bool]],
    place_fn: Callable[..., Generator[dict, None, bool]],
    site_eval: Optional[Mapping[str, Any]] = None,
    skip_cells: Sequence[Cell] = (),
) -> Generator[dict, None, dict[str, int]]:
    """清除覆盖物、削平凸起并垫平低洼；不触碰上层通过 skip_cells 指定的格子。"""
    ev = site_eval if isinstance(site_eval, Mapping) else evaluate_shelter_site(ex, center[0], center[1], center[2], radius=2)
    if ev is None:
        return {"trimmed": 0, "padded": 0, "cleared": 0}
    skip_set = {tuple(c) for c in skip_cells}
    trimmed, padded, cleared = 0, 0, 0
    for cell in ev.get("foliage_cells") or ():
        if tuple(cell) in skip_set:
            continue
        if (yield from clear_fn(ex, state, cell, skip_names=_PROTECTED_CAMP_BLOCKS)):
            cleared += 1
    for cell in ev.get("trim_cells") or ():
        if tuple(cell) in skip_set:
            continue
        if (yield from clear_fn(ex, state, cell, skip_names=_PROTECTED_CAMP_BLOCKS)):
            trimmed += 1
    for cell in ev.get("pad_cells") or ():
        if tuple(cell) in skip_set:
            continue
        blk = _pick_pad_block(state)
        if blk is None:
            break
        if (yield from place_fn(ex, state, cell, blk, memo=memo, dim=dim)):
            padded += 1
    return {"trimmed": trimmed, "padded": padded, "cleared": cleared}
