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

_FALLING = frozenset({"sand", "red_sand", "gravel"})
_SOFT = _FALLING | {"dirt", "grass_block", "coarse_dirt", "rooted_dirt", "podzol", "clay", "mud", "snow_block"}
_HARD = {"terracotta", "stone", "andesite", "diorite", "granite", "tuff", "sandstone", "red_sandstone"}
_COVER = PASSABLE_COVER | {"snow", "snow_layer", "cobweb"}
_SUPPORT = SOLID_SUPPORT.union(PLACEABLE_BLOCKS, _SOFT, _HARD, {"moss_block", "pale_moss_block", "bedrock"})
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


_ATTEMPTS: WeakKeyDictionary[State, dict[tuple[tuple[str, int, int], Cell], _Attempts]] = WeakKeyDictionary()


def scout_trapped(state: State, cell: Cell) -> bool:
    sites = _ATTEMPTS.get(state)
    return bool(sites and (site := sites.get((state.world_scope(), cell))) and site.failures >= SCOUT_EXIT_LIMIT)


def _air(block: dict) -> bool:
    return bare(block.get("name")) in _AIR and not matches_fluid(block)


def _solid_floor(block: dict) -> bool:
    name = bare(block.get("name"))
    return not matches_fluid(block) and (name in _SUPPORT or name.endswith(("_terracotta", "_log", "_leaves")))


def _cut_cost(block: dict, *, pit: bool) -> int | None:
    if _air(block):
        return 0
    name, hardness = bare(block.get("name")), block.get("hardness")
    if (block.get("diggable") is not True or matches_fluid(block)
            or type(hardness) not in (int, float)):
        return None
    if 0 <= hardness <= 0.6 and (name in _SOFT or not pit and (name in _COVER or name.endswith("_leaves"))):
        return 1
    if pit and 0 <= hardness <= 1.5 and (name in _HARD or name.endswith("_terracotta")):
        return 2
    return None


def _dry_stance(st: dict) -> bool:
    return bool(st.get("pos") and st.get("on_ground") and st.get("ready") is not False
                and st.get("alive") is not False and not any(st.get(flag) for flag in (
                    "in_water", "submerged", "in_lava", "in_vehicle", "on_fire",
                )))


class _LocalExit:
    def __init__(self, ex: Executor, state: State, st: dict, protected: Callable[[Cell], bool]):
        self.ex, self.state, self.st, self.protected = ex, state, st, protected
        self.start = block_cell(st["pos"])
        self.scope = state.world_scope()
        self.seen: dict[Cell, dict] = {}

    def read(self, cell: Cell) -> dict:
        if cell not in self.seen:
            self.seen[cell] = observe_block(self.ex, cell, force=True)
        return self.seen[cell]

    def floor(self, cell: Cell) -> bool:
        block = self.read(cell)
        if not _solid_floor(block):
            return False
        if bare(block["name"]) not in _FALLING:
            return True
        base = self.read((cell[0], cell[1] - 1, cell[2]))
        return _solid_floor(base) and bare(base["name"]) not in _FALLING

    def dry_cut(self, cell: Cell) -> bool:
        x, y, z = cell

        def dry(block: dict) -> bool:
            return _air(block) or _solid_floor(block) or _cut_cost(block, pit=False) == 1

        roof = self.read((x, y + 1, z))
        return (bare(roof.get("name")) not in _FALLING and dry(roof)
                and all(dry(self.read((x + dx, y, z + dz))) for dx, dz in CARDINALS))

    def clear(self, cells: tuple[Cell, ...], *, pit: bool) -> Flow:
        for cell in cells:
            block = self.read(cell)
            cost = _cut_cost(block, pit=pit)
            if cost == 0:
                continue
            if (cost is None or self.protected(cell) or not self.dry_cut(cell)
                    or not can_reach_block(self.ex, self.st, cell, reject_waterlogged=True, cache=self.seen)):
                return False
            if pit:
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
            self.seen.clear()
            if not self.same_stance() or not _air(self.read(cell)):
                return False
        return True

    def same_stance(self) -> bool:
        return (_dry_stance(self.st) and self.state.world_scope() == self.scope
                and block_cell(self.st["pos"]) == self.start
                and not (self.state.safety_intent or self.state.active_escape_intent))

    def landed(self, min_y: int) -> bool:
        self.st = settle_dry_landing(self.ex, self.state)
        if (not _dry_stance(self.st) or self.state.world_scope() != self.scope
                or self.state.safety_intent or self.state.active_escape_intent):
            return False
        cell = block_cell(self.st["pos"])
        self.seen.clear()
        return (cell != self.start and cell[1] >= min_y
                and self.floor((cell[0], cell[1] - 1, cell[2])) and not scout_trapped(self.state, cell))

    def action(self, op: str, perform: Callable[[], dict], *, recoverable, reason: str, **fields) -> Flow:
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
        if not _air(self.read((x, y + 2, z))):
            return False
        candidates = []
        for heading, foot, head in self.treads(headings, rise=1):
            cells = (foot, head)
            costs = tuple(_cut_cost(self.read(cell), pit=True) for cell in cells)
            if None in costs or not self.floor((foot[0], y, foot[2])):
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
        if (not (yield from self.clear(cells, pit=True)) or not self.floor((foot[0], y, foot[2]))
                or not all(_air(self.read(cell)) for cell in cells)):
            return False
        if (yield from self.walk(foot)):
            return True
        return (self.same_stance() and nav_control.available(self.ex) and self.runout(heading, 3)
                and (yield from self.jump(heading, ms=375)))

    def runout(self, heading: int, steps: int) -> bool:
        """A sustained press may auto-jump again. Prove the whole lane or a wall that stops it."""
        x, y, z = self.start
        px, py, pz = self.st["pos"]
        dx, dz = CARDINALS[heading]
        # Status rounds to 0.1; a centered lane keeps the 0.6-wide body inside the sampled column.
        if (py != y or abs((pz - z if dx else px - x) - 0.5) > 0.15 or (self.st.get("speed") or 0) > 0.1
                or not all(_air(self.read((x, y + dy, z))) for dy in (0, 1, 2))):
            return False
        for i in range(1, steps + 1):
            cx, cz = x + i * dx, z + i * dz
            floor = (cx, y, cz)
            feet, head = (cx, y + 1, cz), (cx, y + 2, cz)
            if (self.protected(feet) or self.protected(head) or not self.floor(floor)
                    or scout_trapped(self.state, feet)):
                return False
            if i > 1 and all(_solid_floor(self.read(cell)) for cell in (feet, head, (cx, y + 3, cz))):
                return True
            if not (all(_air(self.read(cell)) for cell in (feet, head))
                    and all(_air(block := self.read((cx, y + dy, cz))) or _solid_floor(block) for dy in (3, 4))):
                return False
        return True

    def jump(self, heading: int, *, ms: int) -> Flow:
        dx, dz = CARDINALS[heading]
        if ms == 1200:
            card_hit("C-378", "已核验前方跑道，绕过寻路连续前跳 1.2 秒")
        else:
            card_hit("C-378", "仅短距离跑道已确认，按键登阶")
        keys = dict(forward=True, jump=True, yaw=math.atan2(-dx, -dz), ms=ms, stop_on=_STOP_ON)
        yield from self.action("control", partial(self.ex.control, **keys), reason="scout_physical_jump",
                               recoverable=(*_MOVE_FAILURES, "unsupported_api"), **keys)
        return self.landed(self.start[1] + 1)

    def slope(self, headings: list[int], attempted: set[int], *, may_walk: bool) -> Flow:
        x, y, z = self.start
        overhead = (x, y + 2, z)
        roof = self.read((x, y + 3, z))
        for heading, foot, head in self.treads(headings, rise=1):
            if (not self.floor((foot[0], y, foot[2])) or not nav_control.available(self.ex)
                    or any(_cut_cost(self.read(cell), pit=False) is None for cell in (overhead, foot, head))
                    or not (_air(roof) or _solid_floor(roof))):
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
                        or not all(_air(self.read(cell)) for cell in (pad, foot, head))
                        or overlaps_player_aabb(self.st["pos"], pad)
                        or not can_reach_block(self.ex, self.st, (px, y - 1, pz), reject_waterlogged=True, cache=self.seen)):
                    continue
                attempted.add(heading)
                if (not (yield from self.clear((overhead,), pit=False))
                        or overlaps_player_aabb(self.st["pos"], pad)
                        or not self.floor((px, y - 1, pz))
                        or not all(_air(self.read(cell)) for cell in (pad, foot, head))):
                    return False
                item = pick_placeable(self.state)
                card_hit("C-378", "换未尝试方向，在有承重的脚边放一格踏步")
                placed = yield from self.action(
                    "place", partial(self.ex.place, item, pad, stop_on=_STOP_ON), pos=pad, item=item,
                    reason="scout_physical_pad",
                    recoverable={"protected_region", "place_failed", "no_support", "blocked_by_self", "out_of_reach", "missing_item"},
                )
                self.seen.clear()
                self.st = self.state.refresh_status(self.ex.client, max_age_s=0)
                if (not placed or not self.same_stance() or not self.floor(pad)
                        or not all(_air(self.read(cell)) for cell in (foot, head))):
                    return False
                if nav_control.available(self.ex) and self.runout(heading, 3):
                    return (yield from self.jump(heading, ms=375))
                return (yield from self.walk(foot))

        if may_walk:
            for heading, foot, head in self.treads(fresh, rise=0):
                if self.floor((foot[0], y - 1, foot[2])) and all(_air(self.read(c)) for c in (foot, head)):
                    attempted.add(heading)
                    return (yield from self.walk(foot))
        return False


def scout_local_exit(
    ex: Executor, state: State, *, protected: Callable[[Cell], bool],
    avoid: set[int], may_walk: bool,
) -> Flow:
    """One bounded exit attempt. Only a verified dry landing outside the origin counts."""
    st = state.refresh_status(ex.client, max_age_s=0)
    if not _dry_stance(st) or state.safety_intent or state.active_escape_intent or state.in_safe_mode:
        return False
    route = _LocalExit(ex, state, st, protected)
    sites = _ATTEMPTS.setdefault(state, {})
    key = (route.scope, route.start)
    site = sites.get(key)
    if site is not None and site.failures >= SCOUT_EXIT_LIMIT:
        return False
    if site is None:
        sites[key] = site = _Attempts()
    x, y, z = route.start
    if not route.floor((x, y - 1, z)):
        return False
    refresh_inventory(ex, state)
    headings = sorted((h for h in range(len(CARDINALS)) if h not in site.headings), key=avoid.__contains__)
    enclosed = all(route.floor((x + dx, y, z + dz)) for dx, dz in CARDINALS)
    if enclosed and best_pickaxe(state):
        return False  # The regular mining staircase handles equipped exits.
    if enclosed:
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
