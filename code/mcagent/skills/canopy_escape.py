"""Find and recheck short, supported routes out of surface vegetation."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import Replan
from . import nav_control
from .base import Skill, failure, rec
from .camp_plan import is_protected_cell
from .items import AIR, NAV_FAIL_CODES, PASSABLE_COVER, bare, is_safe_solid_floor
from .mine_return import is_underground_in_mine
from .nav import _UNSAFE_ROOF_BLOCKS
from .reach import settle_dry_landing
from .registry import register
from .shelter_terrain import needs_dry_state, point_block_or_empty, point_blocks, section_blocks, shelter_blocks
from .sightline import Cell, Point3, block_cell, can_reach_block, feet_pos

_DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))
_HANGING = {"vine", "pale_hanging_moss"}
_OPEN = (AIR - {"void_air"}) | (PASSABLE_COVER - _HANGING)
_STOP = ("hurt", "death")
_MAX_DROP = 4
_MAX_HOPS = 6


def safe_max_drop(hp: float) -> int:
    return 3 if hp <= 4.0 else _MAX_DROP


def _canopy(name: str) -> bool:
    return name.endswith("_leaves") or name == "mangrove_roots"


def _name(block: dict) -> str:
    if (block.get("properties") or {}).get("waterlogged") in (True, "true"):
        return ""  # Neither a dry tread nor a safe cut.
    return bare(block.get("name"))


def _solid(name: str) -> bool:
    return is_safe_solid_floor(name) and (nav_control._full(name) or name == "mangrove_roots")


def _wet(st: dict) -> bool:
    return bool(st.get("in_water") or st.get("submerged"))


def _pose_allowed(state, st: dict) -> bool:
    return (state.world_scope()[0] == "overworld" and st.get("alive") is not False
            and st.get("ready") is not False and not st.get("in_lava")
            and not state.has_contact_fire(st) and not st.get("in_vehicle") and not st.get("is_sleeping")
            and not state.in_safe_mode and not state.safety_intent and not state.get_active_escape()
            and state.get_in_wall() is None and not state.is_in_sealed_shelter())


def _drop_column(cell: Cell, depth: int) -> list[Cell]:
    x, y, z = cell
    return [(x, y - d, z) for d in range(1, depth + 1)]


def _first_obstruction(cells: list[Cell], blocks: dict[Cell, dict]) -> tuple[int, str]:
    for d, probe in enumerate(cells, 1):
        if (name := _name(blocks[probe])) not in _OPEN:
            return d, name
    return 0, ""


def _below(ex, cell: Cell, depth: int) -> tuple[int, str]:
    cells = _drop_column(cell, depth)
    blocks = shelter_blocks(ex.client, cells, dimension="overworld", force=True,
                            needs_state=needs_dry_state, reason="canopy_below")
    return _first_obstruction(cells, blocks)


def canopy_candidate(ex, state, st: dict, *, dispatch: bool = False) -> bool:
    if not _pose_allowed(state, st) or _wet(st):
        return False
    try:
        x, y, z = cell = block_cell(st.get("pos"))
    except Replan:
        return False
    grounded = st.get("on_ground") is True
    falling = st.get("on_ground") is False
    column = _drop_column(cell, 10 if falling else 1)
    sides = [(x + dx, z + dz) for dx, dz in _DIRS]
    nearby = [column[0], *((sx, y + dy, sz) for sx, sz in sides for dy in (0, 1))]
    blocks = section_blocks(
        ex.client, (*nearby, *column[1:]), dimension="overworld", force=True,
        needs_state=lambda name: (falling or (grounded and name in _OPEN)) and needs_dry_state(name),
        reason="canopy_candidate",
    )
    blocks.update(point_blocks(ex.client, [p for p in nearby if p not in blocks], force=True))
    floor = bare(blocks[column[0]].get("name"))
    if grounded and _solid(floor) and not _canopy(floor):
        walls = 0
        open_floors = []
        for sx, sz in sides:
            feet, head = blocks[sx, y, sz], blocks[sx, y + 1, sz]
            if any(_canopy(name) or name in _HANGING for name in
                   (bare(feet.get("name")), bare(head.get("name")))):
                walls += 1  # One wall per direction, regardless of its height.
            elif _name(feet) in _OPEN and _name(head) in _OPEN:
                open_floors.append((sx, y - 1, sz))
        if walls < 2 or any(_solid(_name(block)) for block in
                            point_blocks(ex.client, open_floors, force=True).values()):
            if walls:
                card_hit("C-762", "实底站位未被树叶或根系困住，不派发树冠脱困")
            return False
    elif floor not in _HANGING:
        names = (bare(blocks[p].get("name")) for p in nearby)
        if not any(_canopy(name) or (not dispatch and name in _HANGING) for name in names):
            if not falling:
                return False
            blocks.update(point_blocks(ex.client, [p for p in column if p not in blocks], force=True))
            depth, name = _first_obstruction(column, blocks)
            if depth < 2 or not (_solid(name) or name == "water"):
                return False
    return not is_underground_in_mine(ex, state)


@dataclass(frozen=True, slots=True)
class _Hop:
    cell: Cell
    cuts: tuple[Cell, ...]
    floor: str

    @property
    def wet(self) -> bool:
        return self.floor == "water"


def _center(cell: Cell) -> Point3:
    x, y, z = cell
    return x + 0.5, y, z + 0.5


def _escaped(origin: Point3, pos: Point3, floor: str) -> bool:
    return _solid(floor) and ((not _canopy(floor) and pos[1] < origin[1] - 0.5)
                              or math.hypot(pos[0] - origin[0], pos[2] - origin[2]) >= 3)


def _canopy_perch(ex, pos: Point3, rejected: set[Cell], *, target: Cell | None = None) -> _Hop | None:
    x, y, z = here = block_cell(pos)
    # Both ends must be supported; start centered so the diagonal crosses their shared corner.
    if pos[1] != y or abs(pos[0] - x - 0.5) > 0.14 or abs(pos[2] - z - 0.5) > 0.14:
        return None
    candidates = [target] if target is not None else [
        (x + dx, y, z + dz) for dx, dz in (*_DIRS, (1, 1), (1, -1), (-1, 1), (-1, -1))
        if (x + dx, y, z + dz) not in rejected
    ]
    columns = {here, *candidates}
    for tx, _, tz in candidates:
        if tx != x and tz != z:
            columns.update(((tx, y, z), (x, y, tz)))
    blocks = shelter_blocks(ex.client, ((cx, y + dy, cz) for cx, _, cz in columns for dy in (-1, 0, 1)),
                            dimension="overworld", force=True, needs_state=needs_dry_state,
                            reason="canopy_perch")

    def clear(cx, cz):
        return all(_name(blocks[cx, y + dy, cz]) in _OPEN for dy in (0, 1))

    if not _solid(_name(blocks[x, y - 1, z])) or not clear(x, z):
        return None
    for cell in candidates:
        tx, _, tz = cell
        floor = _name(blocks[tx, y - 1, tz])
        if (not (_canopy(floor) or floor.endswith(("_log", "_wood", "_planks")))
                or not _solid(floor) or not clear(tx, tz) or is_protected_cell(cell)):
            continue
        if tx != x and tz != z and any(
            not clear(cx, cz) or is_protected_cell((cx, y, cz))
            or (not _solid(side := _name(blocks[cx, y - 1, cz])) and side not in _OPEN)
            for cx, cz in ((tx, z), (x, tz))
        ):
            continue
        return _Hop(cell, (), floor)
    return None


def _needs_hop_state(name: str) -> bool:
    # Water needs a source level; cuts still require point-observed diggability.
    return name == "water" or _canopy(name) or name in _HANGING or needs_dry_state(name)


def _hops(ex, pos: Point3, origin: Point3, cache: dict[Cell, dict], *,
          swimming: bool, allow_cut: bool, allow_water: bool, target: Cell | None = None,
          max_drop: int = _MAX_DROP, prefetched: bool = False):
    x, y, z = block_cell(pos)
    cols = [(x + dx, z + dz) for dx, dz in _DIRS]
    # Only a centered player can release a single known support without relying on side columns.
    if allow_cut and abs(pos[0] - x - 0.5) <= 0.14 and abs(pos[2] - z - 0.5) <= 0.14:
        cols.append((x, z))
    if target is not None:
        cols = [p for p in cols if p == target[::2]]
    cols = [(tx, tz) for tx, tz in cols if (tx + 0.5 - origin[0]) ** 2 + (tz + 0.5 - origin[2]) ** 2 <= 16]
    low = y if swimming else max(math.ceil(pos[1] - max_drop), math.ceil(origin[1] - 10))
    top = y + 1 + int(swimming)
    missing = [(tx, h, tz) for tx, tz in cols for h in range(low - 1, top + 2) if (tx, h, tz) not in cache]
    # Keep fallback local to the columns actually visited by the search or recheck.
    if missing:
        if prefetched:
            cache.update(point_blocks(ex.client, missing, force=True))
        else:
            cache.update(shelter_blocks(ex.client, missing, dimension="overworld", force=True,
                                        needs_state=_needs_hop_state, reason="canopy_hops"))
    for tx, tz in cols:
        vertical = (tx, tz) == (x, z)
        overlaps = abs(pos[0] - tx - 0.5) < 0.85 and abs(pos[2] - tz - 0.5) < 0.85
        roof = _name(cache[tx, top + 1, tz])
        cuts: list[Cell] = []
        for h in range(top, low - 1, -1):
            cell = (tx, h, tz)
            block = cache[cell]
            name = _name(block)
            floor = _name(cache[tx, h - 1, tz])
            if name not in _OPEN:
                if (allow_water and not vertical and not swimming and h <= y and name == "water"
                        and (block.get("properties") or {}).get("level", 0) in (0, "0")
                        and _solid(floor) and not _canopy(floor)):
                    yield _Hop(cell, tuple(cuts), "water")
                    break
                if (not allow_cut or len(cuts) >= 2 or not (_canopy(name) or name in _HANGING)
                        or block.get("diggable") is False or is_protected_cell(cell)
                        or not roof or roof in _UNSAFE_ROOF_BLOCKS
                        or (vertical and h != y - 1) or (not vertical and overlaps and h < y)):
                    break
                cuts.append(cell)  # Open the head cell first, so the lower cut can be sighted.
            if h <= top - 1 and (not vertical or cuts) and _solid(floor):
                yield _Hop(cell, tuple(cuts), floor)


def _bank_exists(ex, hop: _Hop, origin: Point3, cache: dict[Cell, dict], *, prefetched=False) -> bool:
    return any(_escaped(origin, _center(bank.cell), bank.floor) for bank in _hops(
        ex, _center(hop.cell), origin, cache, swimming=True, allow_cut=False, allow_water=False,
        prefetched=prefetched,
    ))


def _next_hop(ex, st, pos: Point3, origin: Point3, rejected: set[Cell], remaining: int, *,
              arrived=_escaped, allow_water=True) -> _Hop | None:
    ox, _, oz = block_cell(origin)
    y = block_cell(pos)[1]
    # Dry hops never rise. A swimming or bank check can read up to y + 3.
    columns = [(x, z) for x in range(ox - 4, ox + 5) for z in range(oz - 4, oz + 5)
               if (x + 0.5 - origin[0]) ** 2 + (z + 0.5 - origin[2]) ** 2 <= 16]
    cache = section_blocks(
        ex.client, ((x, h, z) for x, z in columns
                    for h in range(min(y, math.ceil(origin[1] - 10)) - 1, y + 4)),
        dimension="overworld", force=True, needs_state=_needs_hop_state, reason="canopy_route_snapshot",
    )
    swimming = _wet(st)
    max_drop = safe_max_drop(st.get("health") or 0)
    if not swimming and max_drop < _MAX_DROP:
        card_hit("C-950", "残血树冠短降路线使用三格上限")
    queue = deque([(pos, None, remaining)])
    seen = {block_cell(pos)}
    water = None
    while queue:
        here, first, left = queue.popleft()
        wet = swimming and first is None
        hops = _hops(ex, here, origin, cache, swimming=wet, max_drop=max_drop,
                     allow_cut=not wet and (first is not None or st.get("on_ground") is True),
                     allow_water=allow_water and not wet and left > 1 and st.get("is_day") is True, prefetched=True)
        for hop in sorted(hops, key=lambda h: (h.cell[1], h.cell[::2] == block_cell(here)[::2], len(h.cuts))):
            if hop.cell in seen or (first is None and hop.cell in rejected):
                continue
            if first is None and hop.cuts and not can_reach_block(
                ex, st, hop.cuts[0], passable=_OPEN, reject_waterlogged=True, cache=cache,
                read_block=lambda p: point_block_or_empty(ex, p),
            ):
                continue
            if hop.wet:
                if water is None and _bank_exists(ex, hop, origin, cache, prefetched=True):
                    water = first or hop
                continue  # Search all dry routes before choosing a shallow-water one.
            if arrived(origin, _center(hop.cell), hop.floor):
                return first or hop
            if left > 1 and not wet:
                seen.add(hop.cell)
                queue.append((_center(hop.cell), first or hop, left - 1))
    return water


def _check_receipt(receipt: dict) -> None:
    if cause := receipt.get("interrupted_by"):
        raise ApiError("interrupted", f"树冠脱困被 {cause} 中断", {"cause": cause})
    if receipt.get("dimension_changed"):
        raise Replan("树冠脱困期间切维")


class CanopyRouteUnavailable(Replan):
    """No safe short route from the observed stance."""


@register
class DescendCanopy(Skill):
    name = "descend_canopy"
    goal = "survive:descend_canopy"
    description = "沿已确认承重的短阶和软叶缺口离开树冠"

    @classmethod
    def blocked(cls, state):
        return "仅由主循环在会话就绪或连续卡停后核实树冠地形时派发"

    def run(self, ex, state, *, landing_floors: frozenset[str] | None = None):
        scope, epoch = state.world_scope(), ex._preempt_epoch

        def check_context(st):
            if (state.world_scope() != scope or ex._preempt_epoch != epoch or not _pose_allowed(state, st)
                    or st.get("submerged") or (_wet(st) and st.get("is_day") is not True)):
                raise Replan("树冠脱困遇险或会话变更")

        st = state.refresh_status(ex.client, max_age_s=0)
        origin = feet_pos(st)
        if landing_floors is None:
            if not canopy_candidate(ex, state, st):
                raise Replan("未确认主世界地表树冠或可落地的悬空站位")
            arrived = _escaped
        else:
            # The mining caller has already ruled out stable support at the start.
            check_context(st)
            if is_underground_in_mine(ex, state):
                raise CanopyRouteUnavailable("已知矿道内不执行地表短降")

            def arrived(start, pos, floor):
                return floor in landing_floors and block_cell(pos) != block_cell(start)
        rejected: dict[Cell, set[Cell]] = {}
        move_failed = False
        tried_perch = False
        for remaining in range(_MAX_HOPS, -1, -1):
            st = settle_dry_landing(ex, state)
            check_context(st)
            pos = feet_pos(st)
            here = block_cell(pos)
            grounded = st.get("on_ground") is True
            if not _wet(st):
                max_drop = safe_max_drop(st.get("health") or 0)
                if not grounded and max_drop < _MAX_DROP:
                    card_hit("C-950", "残血悬空站位按三格复核干燥落点")
                depth, floor = _below(ex, here, 1 if grounded else max_drop + 1)
                if grounded and arrived(origin, pos, floor):
                    card_hit("C-359", "复核实底落地，确认脱离树冠困点")
                    return
                if not grounded and (not _solid(floor) or depth - 1 + pos[1] - here[1] > max_drop):
                    break  # Already falling without a verified short dry landing: don't steer or dig.
            tried = rejected.setdefault(here, set())
            hop = (_next_hop(ex, st, pos, origin, tried, remaining,
                             arrived=arrived, allow_water=landing_floors is None) if remaining else None)
            perch = hop is None
            if perch:
                # Do not change the mining caller's exact landing contract or act while falling/swimming.
                if landing_floors is not None or not grounded or _wet(st):
                    break
                if _canopy(floor):
                    from .brake_remedies import leaf_descent

                    if floor == "mangrove_roots":
                        card_hit("C-950", "红树根无短降路线，改用逐层截叶根")
                    if (yield from leaf_descent(ex, state, is_canopy=_canopy)):
                        return
                    fresh = state.refresh_status(ex.client, max_age_s=0)
                    check_context(fresh)
                    if fresh.get("on_ground") is not True or _wet(fresh):
                        break
                    if feet_pos(fresh) != pos:
                        continue  # The remedy moved before failing; replan from the new stance.
                if not remaining or tried_perch or (hop := _canopy_perch(ex, pos, tried)) is None:
                    break
                tried_perch = True
            tried.add(hop.cell)

            def confirm() -> tuple[dict, _Hop]:
                fresh = state.refresh_status(ex.client, max_age_s=0)
                check_context(fresh)
                if feet_pos(fresh) != pos or _wet(fresh) != _wet(st):
                    raise Replan("树冠短降前站位已变化")
                if perch:
                    current = _canopy_perch(ex, pos, tried, target=hop.cell) if fresh.get("on_ground") is True else None
                    if current is None:
                        raise Replan("树冠侧移前承重或净空已变化")
                    return fresh, current
                cache: dict[Cell, dict] = {}
                current = next((h for h in _hops(
                    ex, pos, origin, cache, swimming=_wet(fresh), allow_cut=fresh.get("on_ground") is True,
                    max_drop=safe_max_drop(fresh.get("health") or 0),
                    allow_water=hop.wet and fresh.get("is_day") is True, target=hop.cell,
                ) if h.cell == hop.cell and h.wet == hop.wet), None)
                if current is None or (hop.wet and not _bank_exists(ex, current, origin, cache)):
                    raise Replan("树冠短降的落脚列或出水岸已变化")
                return fresh, current

            for cut in hop.cuts:
                fresh, current = confirm()
                if cut not in current.cuts:
                    continue
                if current.cuts[0] != cut or not can_reach_block(ex, fresh, cut, passable=_OPEN, reject_waterlogged=True):
                    raise Replan("不能原地安全清理树冠缺口")
                check_context(state.st)
                card_hit("C-359", "清理已核验短降路线上的软叶或根系")
                receipt = ex.dig(list(cut), collect=False, stop_on=_STOP, retries=0)
                yield rec("dig", receipt, pos=cut, reason="canopy_gap")
                _check_receipt(receipt)
            if hop.cell[::2] == here[::2]:
                continue  # One confirmed support cut releases the bounded vertical fall.

            fresh, current = confirm()
            if current.cuts:
                raise Replan("树冠短降缺口尚未清空")
            check_context(state.st)
            dest = _center(hop.cell)
            if _wet(fresh) and hop.cell[1] > here[1] and nav_control.available(ex):
                if (yield from nav_control.control_shore_climb(ex, state, hop.cell)):
                    continue
                break
            try:
                if perch:
                    card_hit("C-950", "无短降路线，侧移到已核验的叶根或木支撑")
                else:
                    card_hit("C-359", "核验落脚列净空及承重后执行相邻短步")
                receipt = ex.move_to(pos=dest, rng=0, timeout=5.0, retries=0, stop_on=_STOP)
            except Replan as err:
                code, extra = failure(err)
                if str(err) != "stalled_early" and (
                    code not in (*NAV_FAIL_CODES, "timeout") or "抢占" in str(err)
                    or extra.get("cause") in ("hurt", "death", "stop", "dimension_changed")
                ):
                    raise
                yield rec("move_to", pos=dest, error_code=code, reason="canopy_landing")
                if move_failed:
                    raise
                move_failed = True  # A failed short move can try one different landing, not loop in place.
            else:
                yield rec("move_to", receipt, pos=dest, reason="canopy_landing")
                _check_receipt(receipt)
        error = Replan if landing_floors is None else CanopyRouteUnavailable
        raise error("没有可确认的树冠脱困短阶或安全落点")
