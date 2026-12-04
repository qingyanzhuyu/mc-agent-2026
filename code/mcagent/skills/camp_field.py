"""Safety, inventory-pressure receipts and local placement for field storage."""
from __future__ import annotations

from itertools import chain, product
from math import dist
from time import monotonic
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan
from .base import failure, rec
from .block_table import BLOCK_TABLE
from .camp_access import camp_chests, home_storage_room, withdraw_on_backoff, withdraw_route_allowed
from .camp_plan import (
    INTERACT_EYE_REACH, PLANK_ITEMS, _reserved_item_counts, compute_field_deposit_plan,
    deposit_chest_fused, empty_slot_count, has_chest_or_materials, is_protected_cell, state_snap,
)
from .declutter import PRESSURE_SLOTS
from .field import _grounded, _observed_block, _standable_cell, _support_cells, place_block
from .fixture_sites import (
    CARDINAL, dry_fixture_floor, extended_fixture_paths, move_to_fixture_stance, raised,
    waterlogged, within_fixture_radius,
)
from .items import OPEN_AIR, PLACEABLE_BLOCKS, SkillTerrain, bare, best_pickaxe
from .nav import overlaps_player_aabb
from .night_shelter import hostile_clear, is_night_shelter_window, safe_for_night_work
from .recipes import RECIPES, _ingredient_items, craft_recipe
from .sightline import block_cell, can_reach_block, eye_to_block_dist, feet_pos, foot_center
from .voxel_cache import voxel_cache_for
from .world_memo import memo_for

FIELD_STASH_MODE = "field_stash"
FIELD_RADIUS = 32.0
_FIELD_STASH_MISS_KEY = "field_stash_site"
_FIELD_STASH_RETRY_S = 120.0
_DIAGONAL = ((1, 1), (1, -1), (-1, 1), (-1, -1))
_SLOT_FIXTURES = ("crafting_table", "dirt", "cobblestone", "furnace")
_FULL_RECEIPTS = WeakKeyDictionary()
_FIXTURE_MISSES = frozenset({"blocked_by_self", "dig_unconfirmed", "no_support", "not_diggable",
                             "occupied", "out_of_reach", "place_failed", "protected_region"})
_RECESS_SOIL = frozenset({"dirt", "coarse_dirt", "grass_block", "podzol", "rooted_dirt"})
_RECESS_ROCK = frozenset({"stone", "deepslate", "andesite", "diorite", "granite", "tuff", "sandstone"})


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


def field_work_blocker(state, status, *, home=None):
    from ..loop.context import is_daytime

    if not hostile_clear(status, 10.0):
        return "10 格内有敌对或敌情未确认"
    if (not state.is_in_sealed_shelter() and not (home and home.contains(status.get("pos")))
            and (is_daytime(state) is not True or is_night_shelter_window(status))):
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


def require_field_work(ex, state, *, home=None):
    status = state.refresh_status(ex.client, max_age_s=0)
    if reason := field_work_blocker(state, status, home=home):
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
    dim = state.world_scope()[0]
    memo = memo_for(state)
    camp_doc = memo.get_camp(dimension=dim) or {}
    camp = camp_chests(camp_doc)
    home = home_storage_room(state, status) if "home_room" in camp_doc else None
    home_cell = home.chest if home is not None and home.chest in camp.values() else None
    if blocked := field_work_blocker(state, status):
        if home_cell is None or field_work_blocker(state, status, home=home):
            return []
    origin = feet_pos(status)
    candidates = {cell: None for cell in memo.stations("chest", dimension=dim)}
    candidates.update((cell, role) for role, cell in camp.items())
    fixed = camp.get("kit") if "home_room" in camp_doc else None
    if fixed is not None and home_cell is None:
        candidates.pop(fixed, None)
    for row in memo.chest_records(dimension=dim, include_invalid=True):
        if row["invalid_reason"] == "missing_block":
            for half in row["cells"]:
                candidates.pop(tuple(half), None)
        elif len(row["cells"]) == 2:
            a, b = map(tuple, row["cells"])
            if fixed in (a, b):
                candidates.pop(b if a == fixed else a, None)
                continue
            farther = b if eye_to_block_dist(status, a) <= eye_to_block_dist(status, b) else a
            candidates.pop(farther, None)
    local_only = state.is_in_sealed_shelter()
    return sorted(
        ((role, cell) for cell, role in candidates.items()
         if (cell == home_cell or dist(origin, (cell[0] + .5, cell[1] + .5, cell[2] + .5)) <= FIELD_RADIUS)
         and (not blocked or cell == home_cell)
         and (not local_only or eye_to_block_dist(status, cell) <= INTERACT_EYE_REACH)
         and cell not in full and not deposit_chest_fused(state, cell)
         and not memo.is_blocked(cell, dimension=dim, category="station")
         and withdraw_route_allowed(state, status, dim, cell, origin)
         and not withdraw_on_backoff(state, dim, cell, origin)),
        key=lambda candidate: (candidate[1] != home_cell, eye_to_block_dist(status, candidate[1])),
    )


def field_stash_blocker(state, status=None, *, full=()):
    from .home_room import active_home

    if not inventory_pressure(state):
        return ""
    status = state_snap(state) if status is None else status
    home = home_storage_room(state, status)
    if reason := field_work_blocker(state, status, home=home):
        return reason
    if home is not None:
        dim = state.world_scope()[0]
        memo = memo_for(state)
        if home.chest in camp_chests(memo.get_camp(dimension=dim) or {}).values():
            return "室内固定箱已登记，不在附近另放野外箱"
        return (("缺箱子或 8 份木板等价木料" if not has_chest_or_materials(state) else "")
                or ("固定箱返程正在退避" if withdraw_on_backoff(state, dim, home.chest, feet_pos(status)) else "")
                or ("满包且不能通过固定工位或合并原木腾出合成槽" if not _can_open_craft_slot(state, home=True) else "")
                or ("无可存的未预留富余物资" if not compute_field_deposit_plan(state) else ""))
    if active_home(state, status) is not None:
        return "在室内据点服务范围内，返家路线暂不安全可用，不放野外箱"
    dim, origin = state.world_scope()[0], feet_pos(status)
    foot = block_cell(origin)
    if voxel_cache_for(state).is_unreachable(_FIELD_STASH_MISS_KEY, foot, dimension=dim, stance_cell=foot):
        card_hit("C-1231", "野外箱落点退避中，跳过重派并允许清包")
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


def field_stash_unavailable(state, status, message="附近无保留出口且有干燥实底的野外箱落点"):
    foot = block_cell(feet_pos(status))
    voxel_cache_for(state).mark_unreachable(
        _FIELD_STASH_MISS_KEY, foot, dimension=state.world_scope()[0], stance_cell=foot,
        ttl_s=_FIELD_STASH_RETRY_S,
    )
    card_hit("C-1231", f"{message}；停派野外箱 120 秒，允许清包")
    return EnvBlocked(message, missing_predicate="field_stash_spot", searched_volume="站位周边 8 格",
                      wake_on="cooldown", retry_after_s=_FIELD_STASH_RETRY_S)


def _field_sites(ex, state, st, item, origin, route, *, expanded=False, repair=False, only=None, pending=None):
    pos = feet_pos(st)
    foot = block_cell(pos)
    x, y, z = foot
    adjacent = [(x + dx, y, z + dz) for dx, dz in (*_DIAGONAL, *CARDINAL)]
    exits = []
    for dx, dz in CARDINAL:
        level = x + dx, y, z + dz
        for dy in (0, -1, 1):
            step = raised(level, dy)
            sweep = raised(foot, 2) if dy > 0 else raised(level, 1) if dy < 0 else None
            if pending and (step in pending or raised(step, 1) in pending or sweep in pending):
                continue
            if (_standable_cell(ex, foot_center(step)) and (sweep is None
                    or bare(_observed_block(ex, sweep, force=True).get("name")) in OPEN_AIR)):
                exits.append((step, sweep))
                break
    if len(exits) == 1:
        step, sweep = exits[0]
        route = route | {step, raised(step, 1), raised(step, -1)}
        if sweep is not None:
            route.add(sweep)
        # Don't plug the only approach farther down its lane, either.
        dx, dz = step[0] - x, step[2] - z
        route.update((x + dx * i, step[1] + dy, z + dz * i)
                     for i in range(2, 5) for dy in (-1, 0, 1, 2))
    if expanded:
        nearby = (p for p in product(range(x - 4, x + 5), (y, y - 1, y + 1), range(z - 4, z + 5))
                  if p not in adjacent)
        candidates = sorted(nearby, key=lambda p: eye_to_block_dist(st, p))
        if repair:
            candidates = chain(adjacent, candidates)
    else:
        candidates = adjacent
    if only is not None:
        candidates = (only,)
    known = memo_for(state).stations("chest", dimension=state.world_scope()[0]) if item == "chest" else ()
    supports = set(_support_cells(pos))
    cells = (p for p in candidates if p not in route and raised(p, 1) not in route
             and (not pending or (p not in pending and raised(p, 1) not in pending))
             and not is_protected_cell(p) and p not in supports
             and not overlaps_player_aabb(pos, p) and within_fixture_radius(origin, p)
             and eye_to_block_dist(st, p) <= INTERACT_EYE_REACH
             and not any(cy == p[1] and abs(cx - p[0]) + abs(cz - p[2]) <= 1 for cx, cy, cz in known))
    cells = tuple(cells)
    terrain = SkillTerrain(ex, (raised(p, dy) for p in cells for dy in (-1, 0, 1)), fresh=True)
    read_block = terrain.block
    if pending:
        def read_block(cell):
            return pending[cell] if cell in pending else terrain.block(cell)

    face_fallback = item != "chest"
    fix = None
    for cell in cells:
        above, below = raised(cell, 1), raised(cell, -1)
        name = terrain.geometry_name(cell)
        if terrain.geometry_name(above) not in OPEN_AIR:
            continue
        if not can_reach_block(ex, st, cell, reach=INTERACT_EYE_REACH, reject_waterlogged=True,
                               face_fallback=face_fallback, read_block=read_block):
            if (not face_fallback and not pending and name in OPEN_AIR
                    and dry_fixture_floor(terrain.block(below))
                    and can_reach_block(ex, st, cell, reach=INTERACT_EYE_REACH, reject_waterlogged=True,
                                        read_block=read_block)):
                card_hit("C-1358", "野外箱落点仅露边，中心视线受阻，跳过该格")
            continue
        floor = dry_fixture_floor(read_block(below))
        if name in OPEN_AIR and floor:
            yield cell, None
        elif repair and fix is None and name in OPEN_AIR and below not in route and not is_protected_cell(below):
            bx, by, bz = below
            anchor = chain((raised(below, -1),), ((bx + dx, by, bz + dz) for dx, dz in CARDINAL))
            if (bare(read_block(below).get("name")) in OPEN_AIR and not overlaps_player_aabb(pos, below)
                    and can_reach_block(ex, st, below, reach=INTERACT_EYE_REACH, reject_waterlogged=True,
                                        read_block=read_block)
                    and any(dry_fixture_floor(read_block(p)) for p in anchor)):
                reserved = _reserved_item_counts(state, None)

                def pad_surplus(p):
                    used = sum(block["name"] == p for block in pending.values()) if pending else 0
                    return state.count(p) - reserved.get(p, 0) - used

                pad = max(PLACEABLE_BLOCKS, key=pad_surplus)
                if pad_surplus(pad) > 0:
                    fix = cell, ("pad", pad, below)
        elif (repair and fix is None and floor
              and (name in _RECESS_SOIL or (name in _RECESS_ROCK and best_pickaxe(state)))):
            bx, by, bz = cell
            # No unknown/fluid faces, waterlogged blocks or edits to a recorded shell.
            faces = (read_block((bx + dx, by, bz + dz)) for dx, dz in CARDINAL)
            if (not waterlogged(terrain.block(cell)) and terrain.block(cell).get("diggable") is not False
                    and all((info := BLOCK_TABLE.get(bare(b.get("name")))) is not None and not info.fluid
                            and not waterlogged(b) for b in faces)):
                fix = cell, ("dig", name, cell)
    if fix is not None:
        yield fix


def _preserves_chest_site(ex, state, status, item, site, origin, route, *, stationary=False):
    """Check chest access from the fixture stance with its planned blocks in place."""
    cell, edit = site
    pending = {cell: {"name": item}}
    if edit and edit[0] == "pad":
        pending[edit[2]] = {"name": edit[1]}
    if (next(_field_sites(ex, state, status, "chest", origin, route, pending=pending), None) is not None
            or ((stationary or not state.is_in_sealed_shelter()) and next(_field_sites(
                ex, state, status, "chest", origin, route, expanded=True, repair=not stationary, pending=pending,
            ), None) is not None)):
        return True
    card_hit("C-1358", f"跳过会占用或遮挡可开箱位的野外设施落点：{item}")
    return False


def _field_fixture_candidate(ex, state, status, item, origin, route):
    """Return the first site, whether it took expansion, and any required approach."""
    def first_site(st, route, **options):
        for site in _field_sites(ex, state, st, item, origin, route, **options):
            if item == "chest" or _preserves_chest_site(ex, state, st, item, site, origin, route):
                return site
        return None

    if (site := first_site(status, route)) is not None:
        return site, False, None
    if state.is_in_sealed_shelter() or item not in ("chest", "crafting_table"):
        return None
    if (site := first_site(status, route, expanded=True, repair=True)) is not None:
        return site, True, None
    for path in extended_fixture_paths(ex, status):
        approach_route = route | {p for step in path for p in (step, raised(step, 1), raised(step, -1))}
        preview = {**status, "pos": foot_center(path[-1]), "sneaking": False}
        site = first_site(preview, approach_route, expanded=True)
        if site is not None:
            return site, True, (path, approach_route)
    return None


def _stationary_field_site(ex, state, status, item, origin, route):
    for expanded in (False, True):
        for site in _field_sites(ex, state, status, item, origin, route, expanded=expanded):
            if item == "chest" or _preserves_chest_site(ex, state, status, item, site, origin, route, stationary=True):
                return site
    return None


def field_stash_site_available(ex, state, status, item="chest", *, local_route=None):
    """Read-only check; placement searches again after crafting or clearing a slot."""
    if local_route is not None:
        route = _shelter_route(state) | local_route
        return _stationary_field_site(ex, state, status, item, feet_pos(status), route) is not None
    return _field_fixture_candidate(
        ex, state, status, item, feet_pos(status), _shelter_route(state),
    ) is not None


def place_field_fixture(ex, state, item, *, on_confirmed=None, local_route=None):
    """Prefer an in-place dry spot, then a single terrain edit or a dry approach."""
    status = require_field_work(ex, state)
    from .home_room import active_home

    if active_home(state, status) is not None:
        raise Replan("在室内据点服务范围内只使用预留工位，不放置野外设施")
    scope, epoch, hp, hurt_at = state.world_scope(), ex._preempt_epoch, state.hp, state.last_hurt_at
    origin = feet_pos(status)
    route = _shelter_route(state)
    if local_route is not None:
        route |= local_route
    foot = block_cell(origin)

    def check_stance(now):
        if (state.world_scope() != scope or ex._preempt_epoch != epoch or state.hp < hp
                or state.last_hurt_at > hurt_at or field_work_blocker(state, now)):
            raise Replan("野外箱选址后安全条件已变化")

    def check_here(now):
        check_stance(now)
        if block_cell(feet_pos(now)) != foot or not _grounded(ex, now, force=True):
            raise Replan("野外箱选址后安全站位已变化")

    def place(site):
        cell, edit = site
        if edit:
            kind, material, target = edit
            now = state.refresh_status(ex.client, max_age_s=0)
            check_here(now)
            # Revalidate the exact edit against current geometry, not the scan that selected it.
            if next(_field_sites(ex, state, now, item, origin, route, repair=True, only=cell), None) != site:
                raise field_stash_unavailable(state, now)
            if kind == "pad":
                yield from place_block(ex, state, material, target, check_status=check_here)
                card_hit("C-1231", "野外箱用一块垫块补齐干燥实底")
            else:
                receipt = ex.dig(list(target), collect=False, retries=0, stop_on=("hurt", "death"))
                yield rec("dig", receipt, pos=list(target), reason="field_fixture_recess")
                if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
                    raise Replan("野外箱开龛中断")
                voxel_cache_for(state).invalidate(target, dimension=scope[0])
                card_hit("C-1231", "野外箱开凿一格凹位")

        def check_landing(now):
            check_here(now)
            if (not dry_fixture_floor(_observed_block(ex, raised(cell, -1), force=True))
                    or bare(_observed_block(ex, raised(cell, 1), force=True).get("name")) not in OPEN_AIR
                    or not can_reach_block(ex, now, cell, reach=INTERACT_EYE_REACH, reject_waterlogged=True,
                                           face_fallback=item != "chest",
                                           read_block=lambda p: _observed_block(ex, p, force=True))):
                raise field_stash_unavailable(state, now)
            if item != "chest" and not _preserves_chest_site(
                ex, state, now, item, (cell, None), origin, route, stationary=local_route is not None,
            ):
                raise field_stash_unavailable(state, now, "放置野外设施后没有可原地开箱的落点")

        yield from place_block(ex, state, item, cell, check_status=check_landing, on_confirmed=on_confirmed)
        return cell

    try:
        if local_route is not None:
            site = _stationary_field_site(ex, state, status, item, origin, route)
            if site is None:
                raise field_stash_unavailable(state, status)
            return (yield from place(site))
        candidate = _field_fixture_candidate(ex, state, status, item, origin, route)
        if candidate is not None:
            site, expanded, approach = candidate
            if approach is None:
                if expanded and site[1] is None:
                    card_hit("C-1231", "八邻格无位置，使用原地视线内的非相邻野外箱落点")
                return (yield from place(site))

            path, approach_route = approach

            def checked():
                now = state.refresh_status(ex.client, max_age_s=0)
                check_stance(now)
                return now

            arrived = yield from move_to_fixture_stance(ex, path, checked)
            status = checked()
            foot = block_cell(feet_pos(status))
            if arrived and next(_field_sites(ex, state, status, item, origin, approach_route,
                                            only=site[0]), None) == site:
                route = approach_route
                card_hit("C-1231", "野外箱扩到八格，走已核验干地后放置")
                return (yield from place(site))
    except Replan as exc:
        code, detail = failure(exc)
        if code not in _FIXTURE_MISSES or detail.get("cause") in ("hurt", "death", "stop") or "抢占" in str(exc):
            raise
        raise field_stash_unavailable(state, state.st) from exc
    raise field_stash_unavailable(state, status)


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


def _slot_fixtures(state, reserved, *, home=False):
    fixtures = ("crafting_table", "furnace") if home else _SLOT_FIXTURES
    return (item for item in fixtures if state.count(item) == 1 and not reserved.get(item))


def _can_open_craft_slot(state, *, home=False):
    if empty_slot_count(state) != 0 or state.count("chest"):
        return True
    reserved = _reserved_item_counts(state, None)
    return (next(_slot_fixtures(state, reserved, home=home), None) is not None
            or next(_mergeable_planks(state, reserved), None) is not None)


def open_craft_slot(ex, state, *, room=None, local_route=None):
    from .home_room import ensure_home_fixture

    if empty_slot_count(state) != 0 or state.count("chest"):
        return
    reserved = _reserved_item_counts(state, None)
    for plank, qty in _mergeable_planks(state, reserved):
        yield from craft_recipe(
            ex, state, plank, goal_qty=state.count(plank) + qty, allow_slot_clear=False,
            check_request=lambda: require_field_work(ex, state, home=room),
        )
        if empty_slot_count(state) != 0:
            return
    for item in _slot_fixtures(state, reserved, home=room is not None or local_route is not None):
        if room is None:
            yield from place_field_fixture(ex, state, item, local_route=local_route)
        else:
            yield from ensure_home_fixture(ex, state, room, item)
        state.refresh_inventory(ex.client)
        if empty_slot_count(state) != 0:
            return
    if local_route is not None:
        from .base import CraftSlotUnavailable

        raise CraftSlotUnavailable("井下无可就地腾出的箱子合成槽")
    card_hit("C-1134", "满包且没有可合并耗尽的原木栈或可安全放下的单件垫块/工位")
    raise Replan("野外造箱没有可腾出的合成产物槽")
