"""Bounded copper cuts from the current stance, without routing or chasing drops.

Drops are left for passive pickup at the stance or along the caller's normal route.
"""
from __future__ import annotations

import math
from collections.abc import Collection, Generator, Mapping
from itertools import product
from typing import TYPE_CHECKING

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import Replan
from .base import failure, rec
from .batch_dig import FAST_DIG_REACH
from .camp_plan import is_protected_cell
from .iron_gear import copper_work_safe
from .items import PICKAXE_ORDER, STONE_OR_BETTER_PICKS, bare
from .mining import matches_fluid, under_feet
from .nav import _UNSAFE_ROOF_BLOCKS, overlaps_player_aabb
from .ore_ledger import record_ore_observations
from .sightline import block_cell, block_center, can_reach_block, eye_pos, eye_to_block_dist, feet_pos
from .voxel_cache import Cell, get_cached_blocks, track_local_mutation
from .world_memo import memo_for

if TYPE_CHECKING:
    from ..runtime import Executor, State

COPPER_ORES = ("copper_ore", "deepslate_copper_ore")
COPPER_ORE_FAMILY = (*COPPER_ORES, "raw_copper_block")
COPPER_DIG_BUDGET = 4
_SCAN_LIMIT = 16
# Bound every corner to within four blocks of the feet, even on gateways that
# approach using the corner rather than the eye-to-center distance (API §4.2).
_STATIONARY_CENTER_RADIUS = 4 - math.sqrt(3) / 2
_FACES = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
_DIG_SKIP = frozenset({"dig_unconfirmed", "protected_region", "nothing_to_dig", "out_of_reach", "not_loaded"})


def _remaining_swings(stack: Mapping) -> int:
    wear = stack.get("durability")
    if (isinstance(wear, (list, tuple)) and len(wear) == 2
            and type(wear[0]) is int and type(wear[1]) is int and 0 < wear[0] <= wear[1]):
        return wear[0]
    return 0


def _bag_picks(inv: dict) -> list[Mapping]:
    return [stack for stack in inv.get("items") or ()
            if isinstance(stack, Mapping) and bare(stack.get("name")) in STONE_OR_BETTER_PICKS
            and stack.get("count", 0) > 0]


def _bag_budget(picks: list[Mapping]) -> int:
    # The gateway may auto-select a different harvest pick, even of the same type.
    return min((_remaining_swings(stack) - 1 for stack in picks), default=0)


def _hand_budget(held: object, picks: list[Mapping]) -> int:
    if not isinstance(held, Mapping):
        return 0
    name, slot = bare(held.get("name")), held.get("slot")
    remaining = min((_remaining_swings(stack) for stack in picks
                     if bare(stack.get("name")) == name and (slot is None or stack.get("slot") == slot)), default=0)
    if "durability" in held:
        remaining = min(remaining, _remaining_swings(held))
    return remaining - 1


def _safe_at_stance(state: State, st: dict, *, client=None) -> bool:
    from ..loop.subgoals import effective_armor_points

    return (copper_work_safe(state, st, client=client)
            and (not state.count("iron_pickaxe") or effective_armor_points(state, st) < 6.0))


def _safe_target(ex: Executor, state: State, st: dict, cell: Cell, *, dim: str, force: bool) -> str:
    feet = feet_pos(st)
    x, y, z = cell
    # Protect both the block directly below and support overlapped at a cell edge.
    if (under_feet(feet, cell) or overlaps_player_aabb((feet[0], feet[1] - 0.01, feet[2]), cell)
            or math.dist(feet, block_center(cell)) > _STATIONARY_CENTER_RADIUS
            or eye_to_block_dist(st, cell, sneaking=False) > FAST_DIG_REACH):
        return ""
    neighbors = [cell, *((x + dx, y + dy, z + dz) for dx, dy, dz in _FACES)]
    positions = neighbors
    if force:
        # Refresh the neighborhood and every possible center/face ray together.
        eye_cell = block_cell(eye_pos(st))
        positions = [*neighbors, *product(*(range(min(a, b), max(a, b) + 1) for a, b in zip(eye_cell, cell)))]
    blocks = get_cached_blocks(ex, positions, state=state, dimension=dim, force=force)
    name = bare(blocks.get(cell, {}).get("name"))
    if name not in COPPER_ORES or any(
        not (block := blocks.get(pos)) or not block.get("name") or matches_fluid(block)
        for pos in neighbors
    ) or bare(blocks[(x, y + 1, z)].get("name")) in _UNSAFE_ROOF_BLOCKS:
        return ""
    if not can_reach_block(ex, st, cell, reach=FAST_DIG_REACH, reject_waterlogged=True, cache=blocks):
        return ""
    return name


def collect_bonus_copper(
    ex: Executor, state: State, *, budget: int, excluded: Collection[Cell] = (),
) -> Generator[dict, None, int]:
    """Try a local vein only with at least two safe cuts; return the number of dig attempts."""
    budget = min(budget, COPPER_DIG_BUDGET)
    if budget < 2 or not _safe_at_stance(state, state.snapshot(), client=ex.client):
        return 0
    epoch = ex._preempt_epoch
    scope = state.world_scope()
    dim = scope[0]

    def check_context() -> None:
        if ex._preempt_epoch != epoch or (state.safety_intent or {}).get("severity") == "urgent":
            raise Replan("顺采铜矿期间被安全层抢占")
        if state.world_scope() != scope:
            raise Replan("顺采铜矿期间角色状态或维度变化")

    def current_status() -> dict:
        check_context()
        now = state.refresh_status(ex.client, max_age_s=0)
        check_context()
        return now

    inv = state.refresh_inventory(ex.client)
    picks = _bag_picks(inv)
    budget = min(budget, _bag_budget(picks))
    if budget < 2:
        return 0
    st = current_status()
    if not _safe_at_stance(state, st, client=ex.client):
        return 0
    memo = memo_for(state)
    try:
        found = ex.client.find_blocks(types=list(COPPER_ORES), radius=5, limit=_SCAN_LIMIT) or {}
    except ApiError as exc:
        if exc.code in ("not_loaded", "not_ready"):
            return 0
        raise
    check_context()
    rows = (found.get("blocks") or ())[:_SCAN_LIMIT]
    record_ore_observations(state, rows, dimension=dim, origin=st)

    def available(cell: Cell) -> bool:
        return (cell not in excluded and not is_protected_cell(cell)
                and not memo.is_blocked(cell, dimension=dim, category="copper_ore"))

    candidates: set[Cell] = set()
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        pos = row.get("pos")
        if (bare(row.get("name")) not in COPPER_ORES or not isinstance(pos, (list, tuple))
                or len(pos) != 3 or any(type(axis) is not int for axis in pos)):
            continue
        cell = tuple(pos)
        if cell not in candidates and available(cell) and _safe_target(ex, state, st, cell, dim=dim, force=False):
            candidates.add(cell)
    if len(candidates) < 2:
        return 0

    now = current_status()
    if now.get("pos") != st["pos"] or not _safe_at_stance(state, now, client=ex.client):
        return 0
    equip_hand = None
    # An explicit empty hand wins over a stale inventory or equip receipt.
    if _hand_budget(now.get("held", inv.get("held")), picks) < 2:
        pick = min((bare(stack["name"]) for stack in picks), key=PICKAXE_ORDER.index)
        check_context()
        try:
            result = ex.equip(pick, "hand", stop_on=("hurt", "death"))
        except (ApiError, Replan) as exc:
            code, extra = failure(exc)
            check_context()
            if code != "missing_item" or extra.get("interrupted_by") or extra.get("dimension_changed"):
                raise
            yield rec("equip", item=pick, reason="bonus_copper", error_code=code)
            check_context()
            return 0
        yield rec("equip", result, item=pick, reason="bonus_copper")
        if result.get("interrupted_by") or result.get("dimension_changed"):
            raise Replan("顺采铜矿装备期间中断或切换维度")
        equip_hand = result.get("held", {"name": result.get("equipped")})

    def fresh_target(cell: Cell, now: dict) -> str:
        return _safe_target(ex, state, now, cell, dim=dim, force=True) if available(cell) else ""

    attempts = 0
    ordered = sorted(candidates, key=lambda p: (eye_to_block_dist(st, p), p))
    for i, cell in enumerate(ordered):
        if attempts >= budget:
            break
        now = current_status()
        if now.get("pos") != st["pos"] or not _safe_at_stance(state, now, client=ex.client):
            break
        inv = state.refresh_inventory(ex.client)
        picks = _bag_picks(inv)
        held = now.get("held", inv.get("held", equip_hand))
        swing_budget = min(_bag_budget(picks), _hand_budget(held, picks))
        if swing_budget < (1 if attempts else 2):
            break
        if not (name := fresh_target(cell, now)):
            continue
        if not attempts:
            # After any equip, confirm that the batch still has at least two safe targets.
            if not any(fresh_target(other, now) for other in ordered[i + 1:]):
                break
            # Cap total digs even if the gateway is late reporting wear.
            budget = min(budget, swing_budget)
        check_context()
        pos = list(cell)
        attempts += 1
        try:
            with track_local_mutation(ex, state, cell, dimension=dim):
                card_hit("C-048", "从当前站位尝试挖顺路铜矿，不追掉落")
                result = ex.dig(pos, collect=False, stop_on=("hurt", "death"), retries=0)
        except (ApiError, Replan) as exc:
            code, extra = failure(exc)
            check_context()
            if code not in _DIG_SKIP or extra.get("interrupted_by") or extra.get("dimension_changed"):
                raise
            if code == "protected_region":
                memo.mark_protected(cell, dimension=dim, category="copper_ore")
            yield rec("dig", pos=pos, collect=False, reason="bonus_copper", error_code=code)
            check_context()
            continue
        interrupted = result.get("interrupted_by") or result.get("dimension_changed")
        warned = result.get("warning") or ("tool" in result and bare(result["tool"]) not in STONE_OR_BETTER_PICKS)
        if not interrupted and bare(result.get("dug")) == name:
            memo.mark_depleted(cell, dimension=dim, category="copper_ore")
        yield rec("dig", result, pos=pos, collect=False, reason="bonus_copper")
        if interrupted:
            raise Replan("顺采铜矿期间中断或切换维度")
        check_context()
        if warned:
            break
    return attempts
