"""Bounded local exit for scout suspensions (§3.4, §4.1–4.2)."""
from __future__ import annotations

import math
from collections.abc import Callable, Generator
from dataclasses import dataclass, field
from functools import partial
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import Executor, Replan, State
from . import nav_control
from .base import failure, rec
from .items import (
    AIR, NAV_FAIL_CODES, PASSABLE_COVER, PLACEABLE_BLOCKS, bare, best_pickaxe, pick_placeable, total_placeable,
)
from .mining import CARDINALS, SOLID_SUPPORT, matches_fluid
from .nav import overlaps_player_aabb
from .observations import observe_block, refresh_inventory
from .reach import settle_dry_landing
from .sightline import block_cell, can_reach_block
from .terrain_scan import OCCLUDED, section_block, section_names

_FALLING = frozenset({"sand", "red_sand", "gravel"})
_SOFT = _FALLING | {"dirt", "grass_block", "coarse_dirt", "rooted_dirt", "podzol", "clay", "mud", "snow_block"}
_HARD = {"terracotta", "stone", "andesite", "diorite", "granite", "tuff", "sandstone", "red_sandstone"}
_SNOW_LAYERS = {"snow", "snow_layer"}
_COVER = PASSABLE_COVER | _SNOW_LAYERS | {"cobweb"}
_SUPPORT = SOLID_SUPPORT.union(PLACEABLE_BLOCKS, _SOFT, _HARD, _SNOW_LAYERS, {
    "moss_block", "pale_moss_block", "bedrock", "soul_sand", "dirt_path", "farmland", "honey_block",
})
_AIR = AIR - {"void_air"}
_STOP_ON = ("hurt", "death")
_MOVE_FAILURES = (*NAV_FAIL_CODES, "timeout", "read_timeout")
SCOUT_EXIT_LIMIT = 3
Cell = tuple[int, int, int]
Flow = Generator[dict, None, bool]


@dataclass
class _Attempts:
    failures: int = 0
    headings: set[int] = field(default_factory=set)
    pit_opening_tried: bool = False


_ATTEMPTS: WeakKeyDictionary[State, dict[tuple[tuple[str, int, int], Cell], _Attempts]] = WeakKeyDictionary()


def scout_trapped(state: State, cell: Cell) -> bool:
    sites = _ATTEMPTS.get(state)
    return bool(sites and (site := sites.get((state.world_scope(), cell))) and site.failures >= SCOUT_EXIT_LIMIT)


def scout_pit_recovery_available(state: State, cell: Cell) -> bool:
    site = _ATTEMPTS.get(state, {}).get((state.world_scope(), cell))
    return not (site and site.pit_opening_tried) and bool(best_pickaxe(state) or total_placeable(state))


def _air(block: dict) -> bool:
    return bare(block.get("name")) in _AIR and not matches_fluid(block)


def _floor_name(name: str) -> bool:
    return name in _SUPPORT or name.endswith(("_terracotta", "_log", "_leaves"))


def _solid_floor(block: dict) -> bool:
    name = bare(block.get("name"))
    return (not matches_fluid(block) and _floor_name(name)
            and (name not in _SNOW_LAYERS or (block.get("properties") or {}).get("layers") in (7, 8, "7", "8")))


def _logical_feet_cell(read: Callable[[Cell], dict | None], pos: list[float]) -> Cell:
    """Project feet resting inside the top of a dry support into the air cell above."""
    cell = block_cell(pos)
    x, y, z = cell
    if 0.70 <= pos[1] - y < 1.0 and (block := read(cell)) and _solid_floor(block):
        return x, y + 1, z
    return cell


def _cut_tier(name: str, *, pit: bool, allow_cover: bool) -> int | None:
    if name in _SOFT or allow_cover and (name in _COVER or name.endswith("_leaves")):
        return 1
    if pit and (name in _HARD or name.endswith("_terracotta")):
        return 2
    return None


def _cut_cost(block: dict, *, pit: bool, allow_cover: bool) -> int | None:
    if _air(block):
        return 0
    tier = _cut_tier(bare(block.get("name")), pit=pit, allow_cover=allow_cover)
    hardness = block.get("hardness")
    if (tier is not None and block.get("diggable") is True and not matches_fluid(block)
            and type(hardness) in (int, float) and 0 <= hardness <= (0.6 if tier == 1 else 1.5)):
        return tier
    return None


def _floor_cells(cell: Cell) -> tuple[Cell, Cell]:
    x, y, z = cell
    return cell, (x, y - 1, z)


def _cut_neighbors(cell: Cell) -> tuple[Cell, ...]:
    x, y, z = cell
    return ((x, y + 1, z), *((x + dx, y, z + dz) for dx, dz in CARDINALS))


def _cuts_stencil(cells):
    for cell in cells:
        yield cell
        yield from _cut_neighbors(cell)


def _dry_stance(st: dict) -> bool:
    return bool(st.get("pos") and st.get("on_ground") and st.get("ready") is not False
                and st.get("alive") is not False and not any(st.get(flag) for flag in (
                    "in_water", "submerged", "in_lava", "in_vehicle", "on_fire",
                )))


class _LocalExit:
    def __init__(self, ex: Executor, state: State, st: dict, protected: Callable[[Cell], bool], *, confirmed_pit: bool):
        self.ex, self.state, self.st, self.protected = ex, state, st, protected
        self.raw_start = block_cell(st["pos"])
        self.scope = state.world_scope()
        self.confirmed_pit = confirmed_pit
        self.seen: dict[Cell, dict] = {}
        self.names: dict[Cell, str] | None = None
        self.headings: list[int] = []
        self.start = _logical_feet_cell(self._read_point, st["pos"])

    def prefetch(self, cells=None) -> dict[Cell, str]:
        if self.names is None:
            self.names = section_names(self.ex.client, self.exit_cells() if cells is None else cells,
                                       reason="探路出口批量核验踏步、破障与跳跃跑道",
                                       dimension=self.scope[0], force=True)
        return self.names

    def known_name(self, cell: Cell) -> str:
        return bare(self.seen[cell].get("name")) if cell in self.seen else self.prefetch().get(cell, "")

    def read(self, cell: Cell, *, require_dig: bool = False) -> dict:
        if cell not in self.seen:
            if not require_dig and (block := section_block(self.prefetch(), cell, need_props=True, opaque=False)):
                return block
            return self._read_point(cell)
        return self.seen[cell]

    def _read_point(self, cell: Cell) -> dict:
        if cell not in self.seen:
            self.seen[cell] = observe_block(self.ex, cell, force=True)
        return self.seen[cell]

    def air(self, cell: Cell) -> bool:
        if cell not in self.seen and (name := self.known_name(cell)):
            return name in _AIR
        return _air(self.read(cell))

    def cut_cost(self, cell: Cell, *, pit: bool) -> int | None:
        # A repeated landing can be blocked by either rock or vegetation/snow.
        allow_cover = not pit or self.confirmed_pit
        if cell not in self.seen and (name := self.known_name(cell)):
            if name in _AIR:
                return 0
            if name != OCCLUDED and _cut_tier(name, pit=pit, allow_cover=allow_cover) is None:
                return None
        return _cut_cost(self.read(cell, require_dig=True), pit=pit, allow_cover=allow_cover)

    def dry_floor(self, cell: Cell) -> bool:
        name = self.known_name(cell)
        return not (name and name != OCCLUDED and not _floor_name(name)) and _solid_floor(self.read(cell))

    def floor(self, cell: Cell) -> bool:
        if not self.dry_floor(cell):
            return False
        if bare(self.read(cell)["name"]) not in _FALLING:
            return True
        base = (cell[0], cell[1] - 1, cell[2])
        return self.dry_floor(base) and bare(self.read(base)["name"]) not in _FALLING

    def dry_cut(self, cell: Cell) -> bool:
        roof, *sides = _cut_neighbors(cell)

        def dry(at: Cell, *, overhead: bool = False) -> bool:
            if self.air(at):
                return True
            if overhead:
                name = self.known_name(at)
                if not name or name == OCCLUDED:
                    name = bare(self.read(at).get("name"))
                if name in _FALLING:
                    return False
            return self.dry_floor(at) or self.cut_cost(at, pit=False) == 1

        return dry(roof, overhead=True) and all(map(dry, sides))

    def clear(self, cells: tuple[Cell, ...], *, pit: bool) -> Flow:
        for cell in cells:
            cost = self.cut_cost(cell, pit=pit)
            if cost == 0:
                continue
            if (cost is None or self.protected(cell) or not self.dry_cut(cell)
                    or not can_reach_block(self.ex, self.st, cell, reject_waterlogged=True, cache=self.seen)):
                return False
            if pit and self.confirmed_pit:
                card_hit("C-631", "反复落坑后凿通已核验有承重的邻阶")
            elif pit:
                card_hit("C-378", "凹坑优先凿软壁开阶" if cost == 1 else "无镐硬凿一阶，不收集掉落")
            else:
                card_hit("C-378", "前跳前清除头顶或阶梯上的树叶/软块")
            if not (yield from self.action(
                "dig", partial(self.ex.dig, cell, collect=False, stop_on=_STOP_ON, retries=0),
                pos=cell, reason="scout_pit_tread" if pit else "scout_clear_jump",
                recoverable={"protected_region", "undiggable", "nothing_to_dig", "out_of_reach", "dig_unconfirmed"},
            )):
                return False
            self.st = self.state.refresh_status(self.ex.client, max_age_s=0)
            if not self.same_stance():
                return False
            if not self.air(cell):
                return False
        return True

    def same_stance(self) -> bool:
        return (_dry_stance(self.st) and self.state.world_scope() == self.scope
                and _logical_feet_cell(self._read_point, self.st["pos"]) == self.start
                and not (self.state.safety_intent or self.state.active_escape_intent))

    def landed(self, min_y: int) -> bool:
        self.st = settle_dry_landing(self.ex, self.state)
        if (not _dry_stance(self.st) or self.state.world_scope() != self.scope
                or self.state.safety_intent or self.state.active_escape_intent):
            return False
        pos = self.st["pos"]
        cell = _logical_feet_cell(self._read_point, pos)
        if cell == self.start or cell[1] < min_y:
            return False
        floor = (cell[0], cell[1] - 1, cell[2])
        self.prefetch(_floor_cells(floor))
        raw = block_cell(pos)
        if not self.floor(floor) or scout_trapped(self.state, raw):
            return False
        if cell != raw:
            card_hit("C-932", "以矮承重块上方的逻辑脚格确认脱困落地")
        return True

    def action(self, op: str, perform: Callable[[], dict], *, recoverable, reason: str, **fields) -> Flow:
        self.seen.clear()
        self.names = None
        try:
            result = perform()
        except Replan as err:
            code, _ = failure(err)
            if code not in recoverable or "抢占" in str(err):
                raise
            yield rec(op, reason=reason, error_code=code, **fields)
            return False
        yield rec(op, result, reason=reason, **fields)
        if interrupted := result.get("interrupted_by"):
            raise Replan(f"近场脱困被中断: {interrupted}") from ApiError("interrupted", str(interrupted))
        return True

    def treads(self, headings: list[int], rise: int):
        x, y, z = self.start
        for heading in headings:
            dx, dz = CARDINALS[heading]
            foot = (x + dx, y + rise, z + dz)
            head = (foot[0], foot[1] + 1, foot[2])
            if not (self.protected(foot) or self.protected(head) or scout_trapped(self.state, foot)):
                yield heading, foot, head

    def walk(self, foot: Cell) -> Flow:
        x, y, z = foot
        dest = [x + 0.5, float(y), z + 0.5]
        yield from self.action(
            "move_to", partial(self.ex.move_to, pos=dest, rng=0.4, timeout=5.0, retries=0, stop_on=_STOP_ON),
            pos=dest, recoverable=_MOVE_FAILURES, reason="scout_local_exit",
        )
        return self.landed(y)

    def pit(self, headings: list[int], attempted: set[int]) -> Flow:
        x, y, z = self.start
        overhead = (x, y + 2, z)
        if not self.air(overhead):
            return False
        allow_hard = not self.confirmed_pit or best_pickaxe(self.state) is not None
        candidates = []
        for heading, foot, head in self.treads(headings, rise=1):
            cells = (foot, head)
            costs = tuple(self.cut_cost(cell, pit=True) for cell in cells)
            if None in costs or (not allow_hard and 2 in costs) or not self.floor((foot[0], y, foot[2])):
                continue
            cuts = [cell for cell, cost in zip(cells, costs) if cost]
            if cuts and (not all(self.dry_cut(cell) for cell in cuts) or not can_reach_block(
                self.ex, self.st, cuts[0], reject_waterlogged=True, cache=self.seen,
            )):
                continue
            candidates.append(((max(costs), sum(costs)), heading, cells))
        if not candidates:
            return False
        _, heading, cells = min(candidates, key=lambda option: option[0])
        attempted.add(heading)
        foot = cells[0]
        if not (yield from self.clear(cells, pit=True)):
            return False
        if not self.floor((foot[0], y, foot[2])) or not all(map(self.air, cells)):
            return False
        if (yield from self.walk(foot)):
            return True
        return (self.same_stance() and nav_control.available(self.ex) and self.runout(heading, 3)
                and (yield from self.jump(heading, ms=375)))

    def rise_cells(self, heading: int):
        x, y, z = self.start
        dx, dz = CARDINALS[heading]
        cx, cz = x + dx, z + dz
        foot, head = (cx, y + 1, cz), (cx, y + 2, cz)
        return (*_floor_cells((cx, y, cz)), foot, head, *_cut_neighbors(foot), *_cut_neighbors(head))

    def level_cells(self, heading: int):
        x, y, z = self.start
        dx, dz = CARDINALS[heading]
        cx, cz = x + dx, z + dz
        return (*_floor_cells((cx, y - 1, cz)), *((cx, y + dy, cz) for dy in (0, 1, 2)))

    def exit_cells(self):
        x, y, z = self.start
        yield from _floor_cells((x, y - 1, z))
        for dx, dz in CARDINALS:
            yield from _floor_cells((x + dx, y, z + dz))
        yield from _cuts_stencil(((x, y + 2, z),))
        yield self.start
        yield x, y + 1, z
        for heading in self.headings:
            yield from self.rise_cells(heading)
            yield from self.level_cells(heading)
            dx, dz = CARDINALS[heading]
            yield from ((x + i * dx, y + dy, z + i * dz) for i in range(1, 8) for dy in range(-1, 5))

    def runout(self, heading: int, steps: int) -> bool:
        """A sustained press may auto-jump again. Prove the whole lane or a wall that stops it."""
        x, y, z = self.start
        px, py, pz = self.st["pos"]
        dx, dz = CARDINALS[heading]
        # Status rounds to 0.1; a centered lane keeps the 0.6-wide body inside the sampled column.
        if abs(py - y) > 0.18 or abs((pz - z if dx else px - x) - 0.5) > 0.15 or (self.st.get("speed") or 0) > 0.1:
            return False
        if not all(self.air((x, y + dy, z)) for dy in (0, 1, 2)):
            return False
        for i in range(1, steps + 1):
            cx, cz = x + i * dx, z + i * dz
            floor = (cx, y, cz)
            feet, head = (cx, y + 1, cz), (cx, y + 2, cz)
            if (self.protected(feet) or self.protected(head) or not self.floor(floor)
                    or scout_trapped(self.state, feet)):
                return False
            if i > 1 and all(map(self.dry_floor, (feet, head, (cx, y + 3, cz)))):
                return True
            if not (self.air(feet) and self.air(head)
                    and all(self.air(cell) or self.dry_floor(cell) for cell in ((cx, y + 3, cz), (cx, y + 4, cz)))):
                return False
        return True

    def jump(self, heading: int, *, ms: int) -> Flow:
        dx, dz = CARDINALS[heading]
        if ms == 1200:
            card_hit("C-378", "已核验前方跑道，绕过寻路连续前跳 1.2 秒")
        else:
            card_hit("C-378", "仅短距离跑道已确认，按键登阶")
        keys = dict(forward=True, jump=True, yaw=math.atan2(-dx, -dz), ms=ms, stop_on=_STOP_ON)
        if self.st["pos"][1] != self.start[1]:
            card_hit("C-932", "放宽脚高容差后沿已核验的跑道前跳")
        yield from self.action("control", partial(self.ex.control, **keys), reason="scout_physical_jump",
                               recoverable=(*_MOVE_FAILURES, "unsupported_api"), **keys)
        return self.landed(self.start[1] + 1)

    def slope(self, headings: list[int], attempted: set[int], *, may_walk: bool) -> Flow:
        x, y, z = self.start
        overhead = (x, y + 2, z)
        roof = (x, y + 3, z)
        for heading, foot, head in self.treads(headings, rise=1):
            if (not self.floor((foot[0], y, foot[2])) or not nav_control.available(self.ex)
                    or any(self.cut_cost(cell, pit=False) is None for cell in (overhead, foot, head))
                    or not (self.air(roof) or self.dry_floor(roof))):
                continue
            attempted.add(heading)
            if (yield from self.clear((overhead, foot, head), pit=False)):
                if self.runout(heading, 7):
                    if (yield from self.jump(heading, ms=1200)):
                        return True
                elif self.runout(heading, 3) and (yield from self.jump(heading, ms=375)):
                    return True
            if not self.same_stance():
                return False
            break

        fresh = [h for h in headings if h not in attempted]
        if total_placeable(self.state):
            for heading, pad, foot in self.treads(fresh, rise=0):
                px, _, pz = pad
                head = (px, y + 2, pz)
                if (self.protected(head) or scout_trapped(self.state, foot) or not self.floor((px, y - 1, pz))
                        or not all(map(self.air, (pad, foot, head)))
                        or overlaps_player_aabb(self.st["pos"], pad)
                        or not can_reach_block(self.ex, self.st, (px, y - 1, pz), reject_waterlogged=True, cache=self.seen)):
                    continue
                attempted.add(heading)
                if not (yield from self.clear((overhead,), pit=False)):
                    return False
                if (overlaps_player_aabb(self.st["pos"], pad)
                        or not self.floor((px, y - 1, pz))
                        or not all(map(self.air, (pad, foot, head)))):
                    return False
                item = pick_placeable(self.state)
                card_hit("C-378", "换未尝试方向，在有承重的脚边放一格踏步")
                placed = yield from self.action(
                    "place", partial(self.ex.place, item, pad, stop_on=_STOP_ON), pos=pad, item=item,
                    reason="scout_physical_pad",
                    recoverable={"protected_region", "place_failed", "no_support", "blocked_by_self", "out_of_reach", "missing_item"},
                )
                self.st = self.state.refresh_status(self.ex.client, max_age_s=0)
                if not placed or not self.same_stance():
                    return False
                if not self.floor(pad) or not (self.air(foot) and self.air(head)):
                    return False
                if nav_control.available(self.ex) and self.runout(heading, 3):
                    return (yield from self.jump(heading, ms=375))
                return (yield from self.walk(foot))

        if may_walk:
            for heading, foot, head in self.treads(fresh, rise=0):
                if self.floor((foot[0], y - 1, foot[2])) and self.air(foot) and self.air(head):
                    attempted.add(heading)
                    return (yield from self.walk(foot))
        return False


def scout_local_exit(
    ex: Executor, state: State, *, protected: Callable[[Cell], bool],
    avoid: set[int], may_walk: bool, confirmed_pit: bool = False,
) -> Flow:
    """One bounded exit attempt. Only a verified dry landing outside the origin counts."""
    st = state.refresh_status(ex.client, max_age_s=0)
    if not _dry_stance(st) or state.safety_intent or state.active_escape_intent or state.in_safe_mode:
        return False
    route = _LocalExit(ex, state, st, protected, confirmed_pit=confirmed_pit)
    sites = _ATTEMPTS.setdefault(state, {})
    # Dispatch and its attempt queries still identify the site by the raw status cell.
    key = (route.scope, route.raw_start)
    site = sites.get(key)
    if confirmed_pit:
        if not scout_pit_recovery_available(state, route.raw_start):
            return False
    elif site is not None and site.failures >= SCOUT_EXIT_LIMIT:
        return False
    if site is None:
        sites[key] = site = _Attempts()
    if confirmed_pit:
        site.pit_opening_tried = True
    x, y, z = route.start
    headings = sorted((h for h in range(len(CARDINALS)) if h not in site.headings), key=avoid.__contains__)
    route.headings = headings
    if not route.floor((x, y - 1, z)):
        return False
    if route.start != route.raw_start:
        card_hit("C-932", "将矮承重块内的脚底坐标上移到逻辑脚格")
    refresh_inventory(ex, state)
    if confirmed_pit:
        escaped = yield from route.pit(headings, site.headings)
        if not escaped and route.same_stance():
            alternate = [h for h in headings if h not in site.headings]
            escaped = yield from route.slope(alternate, site.headings, may_walk=may_walk)
        if escaped:
            card_hit("C-631", "近场外迁确认在凹坑外新脚格落地")
            del sites[key]
        return escaped
    enclosed = all(route.floor((x + dx, y, z + dz)) for dx, dz in CARDINALS)
    if enclosed:
        if best_pickaxe(state):
            if route.start == route.raw_start:
                return False  # The regular mining staircase handles equipped full-block exits.
            card_hit("C-932", "持镐从矮承重块起步，保留已核验的近场凹坑出口")
        escaped = yield from route.pit(headings, site.headings)
    else:
        escaped = yield from route.slope(headings, site.headings, may_walk=may_walk)
    if escaped:
        del sites[key]
    elif route.same_stance():
        site.failures += 1
        if site.failures == SCOUT_EXIT_LIMIT:
            card_hit("C-378", "同脚格三次无位移，标记困点供探路避开")
    return escaped
