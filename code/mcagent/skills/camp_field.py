"""Safety, inventory-pressure receipts and local placement for field storage."""
from __future__ import annotations

from math import dist
from time import monotonic
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan
from .camp_access import camp_chests, withdraw_on_backoff, withdraw_route_allowed
from .camp_plan import (
    INTERACT_EYE_REACH, PLANK_ITEMS, _reserved_item_counts, compute_field_deposit_plan,
    deposit_chest_fused, empty_slot_count, has_chest_or_materials, is_protected_cell, state_snap,
)
from .declutter import PRESSURE_SLOTS
from .field import _observed_block, _standable_cell, place_block
from .items import AIR, bare, is_safe_solid_floor
from .nav import overlaps_player_aabb
from .night_shelter import hostile_clear, is_night_shelter_window, safe_for_night_work
from .recipes import RECIPES, _ingredient_items, craft_recipe
from .sightline import block_cell, can_reach_block, eye_to_block_dist, feet_pos
from .voxel_cache import voxel_cache_for
from .world_memo import is_tree_support, memo_for

FIELD_STASH_MODE = "field_stash"
FIELD_RADIUS = 32.0
_FIELD_STASH_MISS_KEY = "field_stash_site"
_CARDINAL = ((1, 0), (-1, 0), (0, 1), (0, -1))
_DIAGONAL = ((1, 1), (1, -1), (-1, 1), (-1, -1))
_SLOT_FIXTURES = ("crafting_table", "dirt", "cobblestone", "furnace")
_FULL_RECEIPTS = WeakKeyDictionary()


def record_inventory_full(state):
    _FULL_RECEIPTS[state] = state.world_scope(), monotonic() + 30.0, empty_slot_count(state)


def inventory_full_recent(state):
    slots = empty_slot_count(state)
    if receipt := _FULL_RECEIPTS.get(state):
        scope, until, previous = receipt
        if (state.world_scope() != scope or monotonic() >= until
                or (slots is not None and previous is not None and slots > previous)):
            del _FULL_RECEIPTS[state]
        else:
            return True
    return False


def inventory_pressure(state):
    slots = empty_slot_count(state)
    return (slots is not None and slots <= PRESSURE_SLOTS) or inventory_full_recent(state)


def field_work_blocker(state, status):
    from ..loop.context import is_daytime

    if not hostile_clear(status, 10.0):
        return "10 格内有敌对或敌情未确认"
    if not state.is_in_sealed_shelter() and (is_daytime(state) is not True or is_night_shelter_window(status)):
        return "非白天且不在封口避难所"
    if (state.in_safe_mode or state.active_escape_intent or (state.safety_intent or {}).get("severity") == "urgent"
            or status.get("on_ground") is not True or status.get("sleeping")
            or not safe_for_night_work(state, status, clear_dist=10.0, min_hp=0.0)):
        return "站位或状态不宜操作野外箱"
    try:
        feet_pos(status)
    except Replan:
        return "未确认当前位置"
    return ""


def require_field_work(ex, state):
    status = state.refresh_status(ex.client, max_age_s=0)
    if reason := field_work_blocker(state, status):
        raise Replan(reason)
    return status


def field_plank_goal(state, plank, target):
    """With one slot left, a new plank stack must also vacate a wood slot."""
    if empty_slot_count(state) == 1 and not state.count(plank):
        qty = sum(state.count(log) for log in _ingredient_items(RECIPES[plank].ingredients[0][0]))
        if 0 < qty <= 16:
            return max(target, qty * 4)
    return target

def pressure_chests(state, status, *, full=()):
    """Nearby registered candidates; execution verifies the route, lid and actual room."""
    if field_work_blocker(state, status):
        return []
    dim, origin = state.world_scope()[0], feet_pos(status)
    memo = memo_for(state)
    camp = camp_chests(memo.get_camp(dimension=dim) or {})
    candidates = {cell: None for cell in memo.stations("chest", dimension=dim)}
    candidates.update((cell, role) for role, cell in camp.items())
    for row in memo.chest_records(dimension=dim, include_invalid=True):
        if row["invalid_reason"] == "missing_block":
            for half in row["cells"]:
                candidates.pop(tuple(half), None)
        elif len(row["cells"]) == 2:
            a, b = map(tuple, row["cells"])
            farther = b if eye_to_block_dist(status, a) <= eye_to_block_dist(status, b) else a
            candidates.pop(farther, None)
    local_only = state.is_in_sealed_shelter()
    return sorted(
        ((role, cell) for cell, role in candidates.items()
         if dist(origin, (cell[0] + .5, cell[1] + .5, cell[2] + .5)) <= FIELD_RADIUS
         and (not local_only or eye_to_block_dist(status, cell) <= INTERACT_EYE_REACH)
         and cell not in full and not deposit_chest_fused(state, cell)
         and not memo.is_blocked(cell, dimension=dim, category="station")
         and withdraw_route_allowed(state, status, dim, cell, origin)
         and not withdraw_on_backoff(state, dim, cell, origin)),
        key=lambda candidate: eye_to_block_dist(status, candidate[1]),
    )


def field_stash_blocker(state, status=None, *, full=()):
    if not inventory_pressure(state):
        return ""
    status = state_snap(state) if status is None else status
    if reason := field_work_blocker(state, status):
        return reason
    dim, origin = state.world_scope()[0], feet_pos(status)
    foot = block_cell(origin)
    if voxel_cache_for(state).is_unreachable(_FIELD_STASH_MISS_KEY, foot, dimension=dim, stance_cell=foot):
        card_hit("C-1203", "跳过刚确认无野外放箱格的站位")
        return "当前站位附近无安全野外箱落点，暂缓重试"
    return (("缺箱子或 8 份木板等价木料" if not has_chest_or_materials(state) else "")
            or ("附近 32 格有已登记可用箱子" if pressure_chests(state, status, full=full) else "")
            or ("同一地点 10 分钟内已经放过野外箱" if memo_for(state).recent_field_chest(
                origin, dimension=dim, radius=FIELD_RADIUS) else "")
            or ("满包且没有可合并的原木或可放下的单件工位/垫块" if not _can_open_craft_slot(state) else "")
            or ("无可存的未预留富余物资" if not compute_field_deposit_plan(state) else ""))


def _shelter_route(state):
    info = state.get_sealed_shelter() or {}
    if not state.is_in_sealed_shelter():
        return set()
    plan = info.get("exit_plan") or {}
    cells = {tuple(cell) for key in ("exit_cells", "mine_cells", "breach_plugs") for cell in info.get(key, ())}
    cells.update(tuple(cell) for key in ("seal_cells", "treads", "steps") for cell in plan.get(key, ()))
    if entrance := info.get("entrance"):
        cells.add(tuple(entrance))
    return cells


def place_field_fixture(ex, state, item, *, on_confirmed=None):
    """Only place beside the current stance, outside the recorded exit and sole walk lane."""
    status = state.refresh_status(ex.client, max_age_s=0)
    if reason := field_work_blocker(state, status):
        raise Replan(reason)
    origin = feet_pos(status)
    x, y, z = foot = block_cell(origin)
    dim = state.world_scope()[0]
    route = _shelter_route(state)
    directions = [(x + dx, y, z + dz) for dx, dz in (*_DIAGONAL, *_CARDINAL)]
    exits = {cell for cell in directions[len(_DIAGONAL):] if _standable_cell(
        ex, (cell[0] + .5, cell[1], cell[2] + .5))}
    known = memo_for(state).stations("chest", dimension=dim) if item == "chest" else ()
    for cell in directions:
        bx, by, bz = cell
        above, below = (bx, by + 1, bz), (bx, by - 1, bz)
        if (cell in route or above in route or is_protected_cell(cell) or overlaps_player_aabb(origin, cell)
                or (cell in exits and len(exits) == 1)
                or any(cy == by and abs(cx - bx) + abs(cz - bz) <= 1 for cx, cy, cz in known)):
            continue
        floor = _observed_block(ex, below, force=True)
        if (not is_safe_solid_floor(floor) or is_tree_support(bare(floor.get("name")))
                or bare(_observed_block(ex, cell, force=True).get("name")) not in AIR
                or bare(_observed_block(ex, above, force=True).get("name")) not in AIR
                or not can_reach_block(ex, status, cell, reach=INTERACT_EYE_REACH, reject_waterlogged=True)):
            continue

        def check_stance(current):
            if field_work_blocker(state, current) or block_cell(feet_pos(current)) != foot:
                raise Replan("野外箱选址后安全站位已变化")

        yield from place_block(ex, state, item, cell, check_status=check_stance, on_confirmed=on_confirmed)
        return cell
    voxel_cache_for(state).mark_unreachable(
        _FIELD_STASH_MISS_KEY, foot, dimension=dim, stance_cell=foot, ttl_s=90.0,
    )
    card_hit("C-1203", "野外箱及其准备工位无安全邻格，当前站位退避 90 秒")
    raise EnvBlocked(
        "附近无保留出口且有干燥实底的野外箱落点",
        missing_predicate="field_stash_spot", searched_volume="站位周边 8 邻格",
        wake_on="cell_or_inventory_changed",
    )


def _mergeable_planks(state, reserved):
    stacks = state.inventory.get("items") or ()
    for plank in PLANK_ITEMS:
        # §4.8 does not promise to allocate the result into a slot freed by that same craft.
        room = max((64 - stack["count"] for stack in stacks if bare(stack.get("name")) == plank
                    and stack.keys() <= {"name", "slot", "count"}), default=0)
        logs = _ingredient_items(RECIPES[plank].ingredients[0][0])
        qty = sum(state.count(log) for log in logs)
        if 0 < qty * 4 <= room and not any(reserved.get(log) for log in logs):
            yield plank, qty * 4


def _slot_fixtures(state, reserved):
    return (item for item in _SLOT_FIXTURES if state.count(item) == 1 and not reserved.get(item))


def _can_open_craft_slot(state):
    if empty_slot_count(state) != 0 or state.count("chest"):
        return True
    reserved = _reserved_item_counts(state, None)
    return next(_slot_fixtures(state, reserved), None) is not None or next(_mergeable_planks(state, reserved), None) is not None


def open_craft_slot(ex, state):
    if empty_slot_count(state) != 0 or state.count("chest"):
        return
    reserved = _reserved_item_counts(state, None)
    for plank, qty in _mergeable_planks(state, reserved):
        yield from craft_recipe(
            ex, state, plank, goal_qty=state.count(plank) + qty, allow_slot_clear=False,
            check_request=lambda: require_field_work(ex, state),
        )
        if empty_slot_count(state) != 0:
            return
    for item in _slot_fixtures(state, reserved):
        yield from place_field_fixture(ex, state, item)
        state.refresh_inventory(ex.client)
        if empty_slot_count(state) != 0:
            return
    card_hit("C-1134", "满包且没有可合并耗尽的原木栈或可安全放下的单件垫块/工位")
    raise Replan("野外造箱没有可腾出的合成产物槽")
