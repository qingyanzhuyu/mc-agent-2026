"""A bounded descent through one observed, supported staircase column."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Collection, Generator, Iterator, Mapping, Sequence
from typing import Any

from ..runtime import Executor, Replan, State
from .base import failure, rec
from .items import AIR, PICKAXE_ORDER, STONE_OR_BETTER_PICKS, bare, block_name
from .sightline import DIG_EYE_REACH
from .voxel_cache import client_get_blocks_batch, get_cached_blocks, has_batch_get_blocks, track_local_mutation

WATER_BLOCKS = frozenset({"water", "flowing_water", "bubble_column"})
MINE_FLUIDS = WATER_BLOCKS | {"lava", "flowing_lava"}
CARDINALS = ((1, 0), (-1, 0), (0, 1), (0, -1))
PEEL_SURFACE = frozenset(("grass_block", "dirt", "coarse_dirt", "podzol", "leaf_litter"))
SOLID_SUPPORT = frozenset((
    "stone", "cobblestone", "deepslate", "cobbled_deepslate",
    "dirt", "coarse_dirt", "grass_block", "andesite", "diorite", "granite", "tuff",
    "calcite", "dripstone_block", "clay", "smooth_basalt", "amethyst_block",
    "sandstone", "red_sandstone", "terracotta", "mossy_cobblestone", "stone_bricks",
    "coal_ore", "deepslate_coal_ore", "copper_ore", "deepslate_copper_ore",
    "lapis_ore", "deepslate_lapis_ore", "gold_ore", "deepslate_gold_ore",
    "redstone_ore", "deepslate_redstone_ore",
    "diamond_ore", "deepslate_diamond_ore", "emerald_ore", "deepslate_emerald_ore",
    "iron_ore", "deepslate_iron_ore", "raw_iron_block", "raw_copper_block",
))


class MineStepUnsafe(Replan):
    """The inspected column changed. The caller may observe an alternate route."""

    def __init__(self, stage: str, message: str):
        super().__init__(message)
        self.stage = stage


class MiningToolUnavailable(Replan):
    """The required pick is missing or the dig returned a tool warning (API §4.2)."""


def under_feet(cur: Sequence[float], pos: Sequence[int]) -> bool:
    return (math.floor(cur[0]) == pos[0] and math.floor(cur[2]) == pos[2]
            and pos[1] < cur[1])


def matches_fluid(block: Mapping[str, Any] | None, names: frozenset[str] = MINE_FLUIDS) -> bool:
    if not block:
        return False
    props = block.get("properties")
    return bare(block.get("name")) in names or (
        isinstance(props, Mapping) and props.get("waterlogged") in (True, "true")
    )


def _mine_column(
    ex: Executor, pos: Sequence[int], solid: frozenset[str], *, force: bool = False,
) -> tuple[str, str, str] | None:
    """Return cut names from the snapshot that passed the support and fluid checks."""
    x, y, z = pos
    cells = [(x, y + dy, z) for dy in (-1, 3, 2, 1, 0)]
    cells.extend((x + dx, y + dy, z + dz) for dy in (0, 1, 2) for dx, dz in CARDINALS)
    if has_batch_get_blocks(getattr(ex, "client", None)):
        blocks = get_cached_blocks(ex, cells, force=force)
    else:
        blocks = client_get_blocks_batch(ex.client, cells, use_cache=not force)
    support, roof, head, body, feet = (bare(blocks[cells[i]].get("name")) for i in range(5))
    if support not in solid or any(name not in AIR and name not in solid for name in (roof, head, body, feet)):
        return None
    if any(not block.get("name") or matches_fluid(block) for block in blocks.values()):
        return None
    return head, body, feet


def safe_mine_column(ex: Executor, pos: Sequence[int], *,
                     solid: frozenset[str] = SOLID_SUPPORT) -> bool:
    """Check the support, roof, three cuts and their four horizontal faces."""
    return _mine_column(ex, pos, solid) is not None


def _best_allowed_pick(state: State, allowed: frozenset[str]) -> str | None:
    return next((item for item in PICKAXE_ORDER if item in allowed and state.count(item) > 0), None)


def prepare_mining_pick(ex: Executor, state: State, *,
                        allowed: frozenset[str] = STONE_OR_BETTER_PICKS) -> Iterator[dict]:
    inv = state.refresh_inventory(ex.client)
    pick = _best_allowed_pick(state, allowed)
    if pick is None:
        raise MiningToolUnavailable("挖掘前检查背包缺石镐或更好的镐" if allowed == STONE_OR_BETTER_PICKS
                                    else "挖掘前缺所需等级的镐")
    if bare((inv.get("held", state.st.get("held")) or {}).get("name")) != pick:
        yield rec("equip", ex.equip(pick, "hand"), item=pick)
        inv = state.refresh_inventory(ex.client)
        if not state.count(pick) or (
                "held" in inv and bare((inv.get("held") or {}).get("name")) != pick):
            raise Replan(f"挖掘前装备 {pick} 后手持未确认")


def _dry_footing(ex: Executor, cell: tuple[int, int, int], solid: frozenset[str]) -> bool:
    x, y, z = cell
    floor, head = (x, y - 1, z), (x, y + 1, z)
    blocks = get_cached_blocks(ex, [floor, cell, head], force=True)
    support = blocks.get(floor) or {}
    return (bare(support.get("name")) in solid
            and (support.get("properties") or {}).get("waterlogged") not in (True, "true")
            and all(bare((blocks.get(c) or {}).get("name")) in AIR for c in (cell, head)))


def mine_step(ex: Executor, state: State, pos: Sequence[int], *,
              allowed_picks: frozenset[str] = STONE_OR_BETTER_PICKS,
              solid: frozenset[str] = SOLID_SUPPORT,
              after_dig: Callable[[], Generator[dict, None, Any]] | None = None,
              after_step: Callable[[dict], Any] | None = None,
              plug_caves: bool = True,
              known_air: Collection[Sequence[int]] = (),
              ) -> Generator[dict, None, tuple[list[float] | None, Any]]:
    """Descend one column and pass the confirmed landing status to after_step.

    The per-cut after_dig guard can still stop before descent with (None, evidence).
    Otherwise return the landing waypoint and the optional after_step observation.
    """
    if len(pos) != 3 or any(type(axis) is not int for axis in pos):
        raise Replan("阶梯落点需要三个整数坐标")
    x, y, z = pos
    start = state.refresh_status(ex.client, max_age_s=0)
    cur = start.get("pos") or state.pos
    cx, cy, cz = map(math.floor, cur)
    origin = (cx, cy, cz)
    landing = (x, y, z)
    if start.get("alive") is False:
        raise Replan("探矿阶梯开工前角色未存活")
    if y != cy - 1 or abs(x - cx) + abs(z - cz) != 1:
        raise MineStepUnsafe("stance", "阶梯落点须位于现场站位相邻方向且低一格")
    if not safe_mine_column(ex, pos, solid=solid):
        raise MineStepUnsafe("cut", "探矿阶梯站位或承重/净空变化，停止挖掘以保留支撑")

    corrected = False

    def cell_at(status: dict) -> tuple[int, int, int]:
        px, py, pz = status.get("pos") or state.pos
        return math.floor(px), math.floor(py), math.floor(pz)

    def dry_same_world(status: dict) -> bool:
        return _same_world(start, status) and not (
            status.get("in_water") or status.get("submerged")
            or status.get("in_lava") or status.get("in_vehicle")
        )

    def await_ground(status: dict) -> dict:
        # A range=1 move can return during the last block of the fall (API §4.1).
        for _ in range(5):
            if status.get("on_ground") is not False or not dry_same_world(status):
                break
            time.sleep(0.08)
            status = state.refresh_status(ex.client, max_age_s=0)
        return status

    def grounded_at(status: dict, cell: tuple[int, int, int]) -> bool:
        return dry_same_world(status) and status.get("on_ground") is not False and cell_at(status) == cell

    def restore_stance(status: dict, message: str) -> Iterator[dict]:
        nonlocal corrected
        if not dry_same_world(status) or status.get("on_ground") is False:
            raise Replan(message)
        cell = cell_at(status)
        if cell == origin:
            return
        nx, ny, nz = cell
        px, _, pz = status.get("pos") or state.pos
        previous = (2 * cx - x, cy + 1, 2 * cz - z)
        adjacent = (abs(ny - cy) <= 1 and abs(nx - cx) <= 1 and abs(nz - cz) <= 1
                    and math.hypot(px - (cx + 0.5), pz - (cz + 0.5)) <= 1.5)
        # Never recover from the column being cut: the remaining floor may be a dig target.
        if (corrected or (nx, nz) == (x, z) or not (cell == previous or adjacent)
                or not _dry_footing(ex, cell, solid) or not _dry_footing(ex, origin, solid)):
            raise Replan(message)

        corrected = True
        home = [cx + 0.5, float(cy), cz + 0.5]
        result = ex.move_to(pos=home, rng=0, timeout=4.0, retries=0)
        yield rec("move_to", result, pos=home, reason="stair_realign")
        after = await_ground(state.refresh_status(ex.client, max_age_s=0))
        if (result.get("dimension_changed") or not grounded_at(after, origin)
                or not _dry_footing(ex, origin, solid)):
            raise Replan(message)

    known_air_set: set[tuple[int, int, int]] = {
        (int(c[0]), int(c[1]), int(c[2])) for c in known_air
    } | {(cx, cy, cz), (cx, cy + 1, cz), (cx, cy + 2, cz)}

    for dy in (2, 1, 0):
        target = [x, y + dy, z]
        if block_name(ex, target) in AIR:
            known_air_set.add((x, y + dy, z))
            continue
        yield from prepare_mining_pick(ex, state, allowed=allowed_picks)
        current = state.refresh_status(ex.client, max_age_s=0)
        yield from restore_stance(current, "探矿阶梯站位或承重/净空变化，停止挖掘以保留支撑")
        # Recheck after action yields without trusting a prior route-selection snapshot.
        cut = _mine_column(ex, pos, solid, force=True)
        if cut is None:
            raise MineStepUnsafe("cut", "探矿阶梯站位或承重/净空变化，停止挖掘以保留支撑")
        name = cut[2 - dy]
        if name in AIR:
            known_air_set.add((x, y + dy, z))
            continue
        try:
            # 阶梯开凿非矿石填充块不启用 collect，防止服务端寻路捡圆石把角色提前拉进半挖坑位
            with track_local_mutation(ex, state, target, dimension=str(current.get("dimension") or "overworld")):
                result = ex.dig(target, collect=name.endswith("_ore"))
        except Replan as exc:
            code, _ = failure(exc)
            after_err = state.refresh_status(ex.client, max_age_s=0)
            state.refresh_inventory(ex.client)
            cur_err = after_err.get("pos") or state.pos
            if (code in {"dig_unconfirmed", "out_of_reach", "protected_region"}
                    and tuple(map(math.floor, cur_err)) == (cx, cy, cz)
                    and _same_world(start, after_err)):
                raise MineStepUnsafe("cut", f"探矿阶梯开凿 {target} 返回 {code}，改试其他方向") from exc
            raise
        yield rec("dig", result, pos=target)
        state.refresh_inventory(ex.client)
        if result.get("warning") or _best_allowed_pick(state, allowed_picks) is None:
            raise MiningToolUnavailable("探矿工具告警或已无所需镐，停止开凿")
        if block_name(ex, target) not in AIR:
            after_dig_status = state.refresh_status(ex.client, max_age_s=0)
            if (tuple(map(math.floor, after_dig_status.get("pos") or state.pos)) == (cx, cy, cz)
                    and _same_world(start, after_dig_status)):
                raise MineStepUnsafe("cut", f"探矿阶梯开凿 {target} 后方块未清除，改试其他方向")
            raise Replan("探矿阶梯开凿后站位或方块状态异常，停止下行")
        if plug_caves:
            from .mine_shaft import plug_cave_breach
            if (yield from plug_cave_breach(ex, state, target, known_air=known_air_set, player_cell=(cx, cy, cz))):
                raise MineStepUnsafe("cut", "下挖打穿自然矿道已立即封堵，换向避开")
        known_air_set.add((x, y + dy, z))
        if after_dig is not None:
            observation = yield from after_dig()
            if observation is not None:
                return None, observation

    above_landing = (x, y + 1, z)
    current = state.refresh_status(ex.client, max_age_s=0)
    if cell_at(current) in (landing, above_landing):
        current = await_ground(current)
    already_landed = grounded_at(current, landing)
    if not already_landed:
        yield from restore_stance(current, "探矿阶梯站位变化，停止下行")

    cut = _mine_column(ex, pos, solid, force=True)
    if cut is None or any(name not in AIR for name in cut):
        raise MineStepUnsafe("move", "探矿阶梯承重/净空变化，停止下行")
    dest = [x + 0.5, float(y), z + 0.5]
    if not already_landed:
        from .nav import NavRouteBlocked, move_segmented

        message = "探矿阶梯未确认到达落脚点，停止下行"
        try:
            current = yield from move_segmented(ex, state, dest, rng=1)
        except NavRouteBlocked as err:
            raise Replan(f"{message}: {err}") from err
        current = await_ground(current)
        if not grounded_at(current, landing):
            # Retry only over the landing, not on a success receipt with no movement.
            if (not dry_same_world(current) or cell_at(current) != above_landing
                    or not _dry_footing(ex, landing, solid)):
                raise Replan(message)
            result = ex.move_to(pos=dest, rng=0.35, timeout=4.0, retries=0)
            yield rec("move_to", result, pos=dest, reason="stair_land_realign")
            if result.get("dimension_changed"):
                raise Replan(message)
            current = await_ground(state.refresh_status(ex.client, max_age_s=0))
            if not grounded_at(current, landing):
                raise Replan(message)
    return dest, after_step(current) if after_step is not None else None


def _same_world(start: dict, current: dict) -> bool:
    return current.get("alive") is not False and start.get("dimension") == current.get("dimension")


def _candidate_pos3(entry: Any) -> tuple[float, float, float]:
    raw = entry["pos"] if isinstance(entry, Mapping) else entry
    return (float(raw[0]), float(raw[1]), float(raw[2]))


def sort_ore_candidates(origin: Sequence[float], candidates: Sequence[Any], *, max_dy: int = 8) -> list:
    """按竖直高差分层排序矿点候选：`|dy| <= max_dy` 优先，再按 `(|dy|, 欧氏距离)` 升序。"""
    origin_3d = (float(origin[0]), float(origin[1]), float(origin[2]))

    def _key(entry: Any) -> tuple[int, float, float]:
        pos_3d = _candidate_pos3(entry)
        abs_dy = abs(pos_3d[1] - origin_3d[1])
        tier = 0 if abs_dy <= max_dy else 1
        return (tier, abs_dy, math.dist(origin_3d, pos_3d))

    return sorted(candidates, key=_key)


def reach_ore(
    ex: Executor,
    state: State,
    target_pos: Sequence[int],
    *,
    skill_name: str = "mining",
    reach: float = DIG_EYE_REACH,
    move_rng: int = 3,
    move_timeout: float = 30.0,
    max_clear: int = 2,
    protected_fn=None,
) -> Generator[dict, None, list[int]]:
    """委托 `reach_and_act` 在 `reach` 眼距内抵近矿点并清理视线遮挡（保持干脚）。"""
    from .reach import reach_and_act

    return (yield from reach_and_act(
        ex,
        state,
        target_pos,
        skill_name=skill_name,
        reach=reach,
        move_rng=move_rng,
        move_timeout=move_timeout,
        max_clear=max_clear,
        protected_fn=protected_fn,
        settle_dry=True,
    ))
