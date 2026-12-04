"""Reversible dry approaches to an underground death."""
from __future__ import annotations

from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from math import dist, hypot
from typing import TYPE_CHECKING

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import Replan, _move_coordinate, is_mine_night_window
from .base import rec
from .camp_plan import is_protected_cell
from .field import settle_local_status
from .iron_trip import MIN_EXIT_USES
from .items import AIR, PICKAXE_ORDER, SOLID_SUPPORT, bare
from .mine_return import _dry_reentry_cells, _stair_edge, record_mine_trail
from .mine_shaft import _cut_reachable, _dig_and_record
from .mine_shelter import _picks
from .mining import CARDINALS, dry_footing, matches_fluid, prepare_mining_pick, recenter_for_dig, select_conservation_pick
from .mining_terrain import mining_blocks
from .ore_ledger import required_picks_for_ore
from .sightline import Cell, block_cell, feet_pos, foot_center
from .surface_return import remember_underground
from .tunnel_seal import protected_tunnel_seal
from .voxel_cache import get_block_snapshot

if TYPE_CHECKING:
    from ..runtime import Executor, State

_AIR = AIR - {"void_air"}
_WALLS = SOLID_SUPPORT | {"bedrock", "obsidian"}
_DRY = _AIR | _WALLS
_SEAL_BLOCKS = 2
_DESCENT_PICK_USES = MIN_EXIT_USES + 3
_MAX_STEPS = 32
DIRECT_DESCENT_STEPS = 64
_DETOUR_STEPS = 8
_NEAR = 2
_STOP = ("hurt", "death")


def descent_budget_ready(state: State) -> bool:
    """Keep two mine-seal blocks and the normal mine-exit pick reserve after a full tread."""
    return state.count("cobblestone") >= _SEAL_BLOCKS and bool(_picks(state, _DESCENT_PICK_USES))


def _up(cell: Cell, dy: int = 1) -> Cell:
    x, y, z = cell
    return x, y + dy, z


def _dry_name(blocks: Mapping[Cell, dict], cell: Cell) -> str:
    block = blocks.get(cell, {})
    return "" if matches_fluid(block) else bare(block.get("name"))


@dataclass(frozen=True, slots=True)
class _Tread:
    cell: Cell
    cuts: tuple[Cell, ...]
    sides: tuple[Cell, ...]
    roof: tuple[Cell, ...]

    @classmethod
    def toward(cls, origin: Cell, cell: Cell) -> _Tread:
        x, y, z = cell
        height = 3 if y < origin[1] else 2  # Three clear cells under a one-block return jump.
        return cls(
            cell,
            tuple((x, y + i, z) for i in reversed(range(height))),
            tuple((x + dx, y + i, z + dz) for i in range(height) for dx, dz in CARDINALS),
            tuple((x, y + i, z) for i in range(height, 6)),
        )

    def inspect(self, ex: Executor, state: State, protected: set[Cell], lip_y: int) -> tuple[tuple[Cell, str], ...] | None:
        """Prove the full cut and dry return edge, not only the landing's foot block."""
        floor = _up(self.cell, -1)
        blocks = mining_blocks(ex, (*self.cuts, floor, *self.sides, *self.roof), state=state, force=True)
        if (_dry_name(blocks, floor) not in SOLID_SUPPORT
                or any(_dry_name(blocks, cell) not in _DRY for cell in self.sides)):
            return None
        for cell in self.roof:
            name = _dry_name(blocks, cell)
            if name in _WALLS:
                break
            if name not in _AIR:
                return None
        else:
            # An open roof is allowed at the recorded entrance lip, not in the underground approach.
            if self.roof[0][1] < lip_y:
                return None
        seal = protected_tunnel_seal(state)
        pending = []
        for cell in self.cuts:
            name = _dry_name(blocks, cell)
            if name in _AIR:
                continue
            if (name not in SOLID_SUPPORT or cell in protected or is_protected_cell(cell)
                    or (seal is not None and cell in seal.cells) or blocks[cell].get("diggable") is False):
                return None
            pending.append((cell, name))
        return tuple(pending)


def _remaining_steps(cell: Cell, target: Cell) -> int:
    x, y, z = (abs(a - b) for a, b in zip(cell, target))
    return max(x + z, y)


def descent_in_range(start: Cell, target: Cell, *, max_steps: int = _MAX_STEPS) -> bool:
    """Reject targets outside the new-tread cap and two-block dry-stance tolerance."""
    return target[1] <= start[1] + _NEAR and _remaining_steps(start, target) <= max_steps + _NEAR


def _picks_for_step(state: State, pending: Sequence[tuple[Cell, str]]) -> frozenset[str]:
    allowed = _picks(state, MIN_EXIT_USES + len(pending))
    for _, name in pending:
        if required := required_picks_for_ore(name):
            allowed &= required
    return allowed


def excavate_to_corpse(
    ex: Executor, state: State, start: Cell, target: Cell, check: Callable[[dict], None], *,
    prefix: Sequence[Cell] = (), max_steps: int = _MAX_STEPS, allow_night: bool = False,
) -> Generator[dict, None, Cell]:
    """Return the actual dry stance within two blocks of the death, or stop with Replan.

    If starting below the entrance, prefix is the just-followed entry-to-start route,
    including both endpoints. Newly walked treads extend that entrance's live return
    trail without replacing the main shaft or assigning an unwalked route to the death.
    """
    route = list(prefix) if prefix else [start]
    visited = set(route)
    if route[-1] != start or len(visited) != len(route) or not all(_stair_edge(a, b) for a, b in pairwise(route)):
        raise Replan("捡尸下探缺少连续的已走矿梯前缀")
    scope, epoch = state.world_scope(), ex._preempt_epoch
    dimension = scope[0]
    if dimension != "overworld" or not descent_in_range(start, target, max_steps=max_steps):
        raise Replan("死亡点不在主世界矿道的短程下探范围内")
    entry_y = route[0][1]
    waypoints = list(map(foot_center, route))
    protected = {_up(cell, -1) for cell in route}
    noted = False

    def stance(cell: Cell, st: dict | None = None) -> dict:
        if st is None:
            st = state.refresh_status(ex.client, max_age_s=0)
        if (scope != state.world_scope() or epoch != ex._preempt_epoch or st.get("ready") is not True
                or st.get("alive") is not True or st.get("on_ground") is not True
                or any(st.get(flag) for flag in ("in_water", "submerged", "in_lava", "in_vehicle", "on_fire"))
                or block_cell(feet_pos(st)) != cell):
            raise Replan("捡尸下探未确认同一世界内的干燥落脚")
        return st

    def guard(cell: Cell) -> dict:
        st = stance(cell)
        if not allow_night and (is_mine_night_window(st) or st.get("is_day") is False
                                or (st.get("is_day") is not True and not _move_coordinate(st.get("time_of_day")))):
            raise Replan("捡尸下探仅在确认白天且未入黄昏时进行")
        check(st)
        return st

    def confirm_goal(cell: Cell) -> Cell:
        if not dry_footing(ex, cell, SOLID_SUPPORT, allow_cover=cell == route[0]):
            raise Replan("捡尸近处的落脚格不再干燥承重")
        guard(cell)
        return cell

    guard(start)
    state.refresh_inventory(ex.client)
    if not descent_budget_ready(state):
        raise Replan("捡尸下探缺少圆石封口材料或返程镐耐久")
    if not dry_footing(ex, start, SOLID_SUPPORT, allow_cover=start == route[0]):
        raise Replan("捡尸下探起点未确认干燥承重")
    if len(route) > 1 and not _dry_reentry_cells(ex, route[-2], (start,)):
        raise Replan("捡尸下探起点与已走前缀不再干燥连通")

    remaining = min(max_steps, _remaining_steps(start, target) + _DETOUR_STEPS)
    while True:
        origin = route[-1]
        st = guard(origin)
        distance = dist(origin, target)
        if distance == 0 or (distance <= _NEAR and not remaining):
            return confirm_goal(origin)
        if not remaining:
            raise Replan("捡尸下探已用完短程矿道步数")
        x, y, z = origin
        candidates = [(x + dx, ny, z + dz) for dx, dz in CARDINALS
                      for ny in ((y - 1, y) if y > target[1] else (y,))]
        candidates.sort(key=lambda cell: (_remaining_steps(cell, target), dist(cell, target)))
        for cell in candidates:
            if (cell in visited or _remaining_steps(cell, target) > remaining - 1 + _NEAR
                    or (distance <= _NEAR and dist(cell, target) >= distance)):
                continue
            tread = _Tread.toward(origin, cell)
            pending = tread.inspect(ex, state, protected, entry_y)
            if pending is None:
                continue
            if pending:
                allowed = _picks_for_step(state, pending)
                if not allowed:
                    continue
                pick = select_conservation_pick(state, pending[0][1], allowed, minimum=MIN_EXIT_USES + len(pending))
                if pick is None:
                    pick = next(name for name in PICKAXE_ORDER if name in allowed)
                if hypot(st["pos"][0] - (x + 0.5), st["pos"][2] - (z + 0.5)) > 0.35:
                    guard(origin)
                    yield from recenter_for_dig(ex, list(foot_center(origin)))
                    guard(origin)
                picked = frozenset({pick})

                def equip_guard():
                    guard(origin)
                    return _STOP

                yield from prepare_mining_pick(ex, state, allowed=picked, stop_on=equip_guard)
                for cut, name in pending:
                    state.refresh_inventory(ex.client)
                    current = tread.inspect(ex, state, protected, entry_y)
                    if (not current or current[0] != (cut, name) or pick not in _picks_for_step(state, current)
                            or state.count("cobblestone") < _SEAL_BLOCKS):
                        raise Replan("捡尸矿梯围护、开凿顺序或返程余量已变化")
                    if not dry_footing(ex, origin, SOLID_SUPPORT, allow_cover=origin == route[0]):
                        raise Replan("捡尸矿梯开凿前起步格失去干燥支撑")
                    st = guard(origin)
                    block = get_block_snapshot(ex.client, cut, force=True, dimension=dimension)
                    if (bare(block.get("name")) != name or matches_fluid(block) or block.get("diggable") is False
                            or block.get("harvest_tool_ok") is False or not _cut_reachable(ex, st, cut)):
                        raise Replan("捡尸矿梯的待挖岩体、镐具或视线未确认")
                    guard(origin)
                    error = yield from _dig_and_record(ex, state, list(cut), collect=False, dim=dimension,
                                                       tool=pick, guarded_picks=picked)
                    block = get_block_snapshot(ex.client, cut, force=True, dimension=dimension)
                    if error is not None or bare(block.get("name")) not in _AIR or matches_fluid(block):
                        raise Replan("捡尸矿梯未确认切开岩体")
                    if not noted:
                        if not prefix:
                            card_hit("C-1344", "从未记井口的干地开凿回收矿梯（C-1323）")
                        else:
                            card_hit("C-1102", "白天在已知井口相连的干路上开凿捡尸矿梯")
                        noted = True
            if (tread.inspect(ex, state, protected, entry_y) != ()
                    or not _dry_reentry_cells(ex, origin, (cell,))):
                raise Replan("捡尸矿梯下步前未确认干燥双向通行")
            dest = foot_center(cell)
            guard(origin)
            result = ex.move_to(pos=list(dest), rng=0.35, timeout=4.0, retries=0, stop_on=_STOP)
            step = rec("move_to", result, pos=dest, reason="corpse_descent_tread")
            try:
                if result.get("interrupted_by") or result.get("dimension_changed"):
                    raise Replan("捡尸矿梯步进被中断")
                stance(cell, settle_local_status(ex, state))
                if not _dry_reentry_cells(ex, origin, (cell,)):
                    raise Replan("捡尸矿梯落地后未确认干燥退路")
                stance(cell, state.st)
            except (ApiError, Replan):
                yield step
                raise
            route.append(cell)
            waypoints.append(dest)
            visited.add(cell)
            protected.add(_up(cell, -1))
            record_mine_trail(state, waypoints, scope=scope, dry_descent=True, surface_entry=True,
                              extend=cell[1] == entry_y, allow_level=True)
            if cell[1] < entry_y and (origin == start or origin[1] == entry_y):
                remember_underground(state, refuge_entry_y=entry_y)
            if not noted:
                if not prefix:
                    card_hit("C-1344", "从新入口沿实走核验的干燥矿道下探（C-1323）")
                else:
                    card_hit("C-1102", "白天沿实走核验的干燥矿道接近地下死亡点")
                noted = True
            remaining -= 1
            # Expose the receipt only after recording; the caller can preempt while handling it.
            yield step
            break
        else:
            if distance <= _NEAR:
                return confirm_goal(origin)
            raise Replan("死亡点方向未找到有顶板、承重及返程余量的干燥矿梯")
