"""C-1523：台账铁矿近接——近场没有露铁时，沿已验证干路或开封闭短隧去挖记忆里的铁矿。

L2 战术原语，不注册到 REGISTRY：调用方（`smelt_iron` 探矿）提供同层/±1 的台账矿点，
并保留自己的预算/安全钩子。这里只做三件事，按代价从低到高：

1. 先按已验证干路走过去（不挖、不换层）；
2. 走不过去就在同层开 1x2 封闭短隧，最多 `MEMO_IRON_MAX_CUTS` 格；
3. 更深的矿点不在这里下挖——仍交给现有安全阶梯，调用方只把方向指向台账矿点。

目标矿永不作为开凿格或支撑格；遇到流体、自然洞口、断镐或站位变化立即停手。
"""
from __future__ import annotations

import math
from collections.abc import Callable, Collection, Generator, Sequence
from typing import TYPE_CHECKING

from ..cardhit import card_hit
from ..runtime import Replan
from .mine_return import iron_reentry_stance_safe, record_mine_trail, recorded_mine_waypoints
from .mine_shaft import horizontal_step
from .mining import MiningToolUnavailable, MineStepUnsafe, under_feet
from .mining_terrain import mining_name
from .ore_ledger import query_harvestable_memo_ores, walk_dry_ore_route
from .ore_tunnel import SHORT_IRON_ORES, SHORT_ORE_DY, SHORT_ORE_RADIUS
from .sightline import DIG_EYE_REACH, block_cell, block_center, can_reach_block, eye_to_block_dist
from .world_memo import ledger_dimension, memo_for

if TYPE_CHECKING:
    from ..runtime import Executor, State

Cell = tuple[int, int, int]

MEMO_IRON_RANGE = 48.0  # 单次近接愿意走到的最远台账矿点
MEMO_IRON_MAX_CUTS = 30  # 同层封闭短隧的岩格上限
MEMO_IRON_WALK_RADIUS = SHORT_ORE_RADIUS  # 干路也只试近处，远处交给阶梯
_MEMO_IRON_LEVEL_DY = 1  # 只做同层；1 格高差仍可从同层眼距采到
_MEMO_IRON_STALL_STEPS = 3  # 连续偏离目标就停手，不盲挖

_BeforeCut = Callable[[Cell], Generator[dict, None, bool | None]]


def memo_iron_targets(
    state: "State",
    status: Sequence[float] | dict | None = None,
    *,
    excluded: Collection[Sequence[int]] = (),
    radius: float = MEMO_IRON_RANGE,
) -> list[tuple[str, Cell]]:
    """台账中最近的未采铁矿 `[(block_name, cell), ...]`，排除耗尽/保护/冷却与排除点。"""
    origin = status if status is not None else state.st
    dim = ledger_dimension(state, None)
    return query_harvestable_memo_ores(
        state, ("iron_ore",), dimension=dim, max_dist=radius, excluded=excluded, origin=origin,
    )


def nearest_memo_iron(
    state: "State",
    status: Sequence[float] | dict | None = None,
    *,
    excluded: Collection[Sequence[int]] = (),
    radius: float = MEMO_IRON_RANGE,
) -> Cell | None:
    """Prefer a same-layer short tunnel over steering toward a deeper guide."""
    hits = memo_iron_targets(state, status, excluded=excluded, radius=radius)
    if hits:
        local = _same_layer_iron(hits, state, status, max_dy=_MEMO_IRON_LEVEL_DY)
        return next((cell for _, cell in local), hits[0][1])
    return None


def short_memo_iron(
    state: "State",
    status: Sequence[float] | dict | None = None,
    *,
    excluded: Collection[Sequence[int]] = (),
    max_dy: int = SHORT_ORE_DY,
) -> list[tuple[str, Cell]]:
    """台账铁矿中已在短隧射程内的目标。"""
    hits = memo_iron_targets(state, status, excluded=excluded, radius=SHORT_ORE_RADIUS)
    return list(_same_layer_iron(hits, state, status, max_dy=max_dy))


def _same_layer_iron(hits, state, status, *, max_dy):
    origin = status if status is not None else state.st
    pos = origin if isinstance(origin, (list, tuple)) else (origin or {}).get("pos") or state.pos
    y = block_cell(pos)[1]
    for name, cell in hits:
        if (name in SHORT_IRON_ORES and abs(cell[1] - y) <= max_dy
                and math.dist(pos, block_center(cell)) <= SHORT_ORE_RADIUS
                and not under_feet(pos, cell)):
            yield name, cell


def _in_reach(ex: "Executor", st: dict, target: Cell, reach: float) -> bool:
    if under_feet(st.get("pos") or (0.0, 0.0, 0.0), target):
        return False
    return (eye_to_block_dist(st, target) <= reach
            and can_reach_block(ex, st, target, reach=reach, reject_waterlogged=True))


def _preempted(err: BaseException) -> bool:
    message = str(err)
    return "抢占" in message or "interrupted" in message or "void_risk" in message


def _usable(ex: "Executor", state: "State", st: dict, target: Cell) -> str:
    """目标仍是当前镐级能采的铁矿时返回矿名；返回空串表示不能继续近接。"""
    if abs(block_cell(st.get("pos") or state.pos)[1] - target[1]) > _MEMO_IRON_LEVEL_DY:
        return ""
    dim = ledger_dimension(state, None)
    name = mining_name(ex, target, dimension=dim)
    if not name:
        return ""  # 未加载/未观测，不按空值判定矿已消失
    if name not in SHORT_IRON_ORES:
        memo_for(state).mark_depleted(target, dimension=dim, category="iron_ore")
        card_hit("C-1523", "台账铁矿已不在，标记耗尽")
        return ""
    return name


def approach_memo_iron(
    ex: "Executor", state: "State", target: Cell, *, excluded: Collection[Sequence[int]] = (),
    reach: float = DIG_EYE_REACH, before_cut: _BeforeCut | None = None,
    fatal: tuple[type[BaseException], ...] = (), max_cuts: int = MEMO_IRON_MAX_CUTS,
) -> Generator[dict, None, bool]:
    """走到或开同层封闭短隧接近台账铁矿；能采时返回 True（调用方负责挖/收）。"""
    st = state.refresh_status(ex.client, max_age_s=0)
    if (not iron_reentry_stance_safe(st) or state.in_safe_mode or state.world_scope()[0] != "overworld"):
        return False
    name = _usable(ex, state, st, target)
    if not name:
        return False
    if _in_reach(ex, st, target, reach):
        return True
    if (yield from walk_dry_ore_route(ex, state, target, reach=reach, max_radius=MEMO_IRON_WALK_RADIUS)):
        st = state.refresh_status(ex.client, max_age_s=0)
        return _in_reach(ex, st, target, reach)

    cur = block_cell(st.get("pos") or state.pos)
    # 保留已记录矿道的承重柱：短隧只切新岩体。
    protected: set[Cell] = {(x, y - 1, z) for trail in recorded_mine_waypoints(state)
                            for x, y, z in map(block_cell, trail)}
    protected.update(block_cell(c) for c in excluded)
    protected.add(target)
    epoch, scope, waypoints = ex._preempt_epoch, state.world_scope(), [list(st["pos"])]
    cuts = stalled = 0
    try:
        while cuts < max_cuts:
            st = state.refresh_status(ex.client, max_age_s=0)
            if _in_reach(ex, st, target, reach):
                return True
            if not iron_reentry_stance_safe(st) or state.in_safe_mode:
                return False
            dx, dz = target[0] - cur[0], target[2] - cur[2]
            if not (dx or dz):
                return False
            distance = math.hypot(dx, dz)
            sx = 0 if not dx else (1 if dx > 0 else -1)
            sz = 0 if not dz else (1 if dz > 0 else -1)
            axes = ((sx, 0), (0, sz)) if abs(dx) >= abs(dz) else ((0, sz), (sx, 0))
            stepped = False
            for index, (ax, az) in enumerate(axes):
                landing = (cur[0] + ax, cur[1], cur[2] + az)
                if not (ax or az) or landing == target or landing in protected:
                    continue
                try:
                    yield from horizontal_step(
                        ex, state, landing, avoid_caves=True, plug_caves=False,
                        known_air={cur, (cur[0], cur[1] + 1, cur[2])},
                        before_dig=before_cut, protected=protected,
                    )
                except MiningToolUnavailable:
                    raise
                except MineStepUnsafe as err:
                    if getattr(err, "stage", "") == "budget" or index:
                        return False
                    continue
                except Replan as err:
                    if _preempted(err) or (fatal and isinstance(err, fatal)):
                        raise
                    if index:
                        return False
                    continue
                stepped = True
                if not cuts:
                    card_hit("C-1523", f"近场无露铁，按台账在 {int(distance)} 格内开同层封闭短隧")
                break
            if not stepped:
                return False
            cuts += 1
            cur = block_cell(state.st.get("pos") or state.pos)
            waypoints.append(list(state.st.get("pos") or state.pos))
            residual = math.hypot(target[0] - cur[0], target[2] - cur[2])
            stalled = stalled + 1 if residual >= distance - 1e-9 else 0
            if stalled >= _MEMO_IRON_STALL_STEPS:
                return False
            if state.world_scope() != scope or ex._preempt_epoch != epoch:
                raise Replan("台账短隧期间被抢占或世界变化")
        return _in_reach(ex, state.st, target, reach)
    finally:
        if len(waypoints) > 1:
            record_mine_trail(state, waypoints, scope=scope, extend=True, dry_descent=False, allow_level=True)
