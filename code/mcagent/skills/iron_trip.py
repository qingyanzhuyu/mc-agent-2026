"""Stationary gear and workstations for long iron trips; never consume the return route."""
from __future__ import annotations

import math
import time

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import Replan, _move_coordinate, _move_position, _same_hostile
from .action_cell_backoff import attempt_cell_action, cell_action_blocked
from .base import rec
from .camp_plan import is_protected_cell
from .field import settle_local_status
from .items import AIR, PICKAXE_ORDER, STONE_OR_BETTER_PICKS, bare
from .mine_return import _table_route_columns, has_open_mine_ceiling
from .mining import CARDINALS, SOLID_SUPPORT, _footing, _safe_footing, dry_footing, matches_fluid
from .mining_terrain import MINING_PROBE_MAX_AGE_S, has_mining_view, mining_blocks, section_mining_blocks
from .nav import overlaps_player_aabb
from .ore_ledger import is_ore_block
from .recipes import (
    RECIPES, _ingredient_items, _recipe_variants, craft_recipe, craft_table_cooling,
    craft_window_backoff_reason,
)
from .sightline import STATION_EYE_REACH, block_cell, can_reach_block, eye_to_block_dist
from .voxel_cache import client_get_blocks_batch, track_local_mutation
from .workstations import record_placed_station
from .world_memo import memo_for

MIN_EXIT_USES = 17
SHALLOW_TRIP_DEPTH = 10
SURFACE_RETRY_Y = 56
_TABLE = "crafting_table"
_PICK_USES = {"stone_pickaxe": 131, "iron_pickaxe": 250}
_GEAR_SLOTS = {
    "stone_pickaxe": "hand", "iron_pickaxe": "hand", "iron_boots": "feet", "iron_helmet": "head",
    "shield": None, "bucket": None, "furnace": None,
}
_PLANKS = _ingredient_items("#planks")
_DRY_AIR = AIR - {"void_air"}
_FLOORS = SOLID_SUPPORT | frozenset(_PLANKS) | {"bedrock", "obsidian"}
_STOP_ON = ("hurt", "death")
_FACES = ((0, -1, 0), (0, 1, 0), *((dx, 0, dz) for dx, dz in CARDINALS))
_TRIP_HOSTILE_RADIUS = 8
_TRIP_HOSTILE_Y_GAP = 4
_TRIP_HOSTILE_SCAN_AGE_S = 0.75
_UNSAFE_FOOTING = "未确认干燥井下作业站位，暂挂探铁"
_NEARBY_HOSTILE = "井下作业站位有近敌威胁，暂挂探铁"


def _uses(stack):
    life = (stack or {}).get("durability")
    return life[0] if isinstance(life, (list, tuple)) and life and type(life[0]) is int else 0


def trip_picks(state, *, item=None):
    """Positive observed uses per pick, including the held pick once (API §3.2)."""
    names = STONE_OR_BETTER_PICKS if item is None else (item,)
    return tuple(uses for row in state.inventory.get("items") or ()
                 if isinstance(row, dict) and bare(row.get("name")) in names and (uses := _uses(row)) > 0)


def _trip_hostile_position(st, hostile, state, client):
    pos = hostile.get("pos")
    if _move_position(pos):
        return pos
    if state is None or type(hostile.get("id")) is not int:
        return None
    # §3.1 may expose only the closest hostile's ID and range; §3.5 has its coordinates.
    origin = tuple(st["pos"])
    now = time.monotonic()
    scan = max((s for s in state.recent_entity_observations(after=now - _TRIP_HOSTILE_SCAN_AGE_S)
                if s.origin == origin and s.radius >= hostile["dist"] and (not s.types or "hostile" in s.types)),
               key=lambda s: s.observed_at, default=None)
    if scan is not None:
        for row in scan.rows:
            if _same_hostile(hostile, row) and abs(math.dist(origin, row["pos"]) - hostile["dist"]) <= 0.5:
                return row["pos"]
    observe = getattr(client, "get_entities", None)
    if not callable(observe):
        return None
    scope = state.world_scope()
    try:
        result = observe(radius=_TRIP_HOSTILE_RADIUS, types=["hostile"])
    except ApiError:
        return None  # Keep the distance guard when the vertical gap cannot be confirmed.
    if result.get("ready") is False or state.world_scope() != scope:
        return None
    rows = result.get("entities") or []
    state.record_entity_observation(scope, now, origin, _TRIP_HOSTILE_RADIUS, ("hostile",), rows)
    return next((row["pos"] for row in rows
                 if isinstance(row, dict) and _same_hostile(hostile, row) and _move_position(row.get("pos"))), None)


def _trip_status_blocker(st, state=None, client=None):
    if (not _move_position(st.get("pos")) or st.get("alive") is False or st.get("ready") is False
            or any(st.get(flag) for flag in ("in_water", "submerged", "in_lava", "on_fire", "in_vehicle"))):
        return _UNSAFE_FOOTING
    hostile = st.get("nearest_hostile")
    distance = hostile.get("dist") if isinstance(hostile, dict) else None
    if not _move_coordinate(distance) or distance >= _TRIP_HOSTILE_RADIUS:
        return ""
    if distance >= _TRIP_HOSTILE_Y_GAP:
        pos = _trip_hostile_position(st, hostile, state, client)
        if (_move_position(pos) and abs(pos[1] - st["pos"][1]) >= _TRIP_HOSTILE_Y_GAP
                and (state is None or not state.get_recent_hurt())):
            card_hit("C-556", "近敌与作业站位高差至少四格且近期未受伤，不因距离中断探铁")
            return ""
    return _NEARBY_HOSTILE


def dry_trip_status(st, *, state=None, client=None):
    return not _trip_status_blocker(st, state, client)


def check_trip_worksite(ex, state, *, status=None):
    """Return the confirmed dry landing or the reason it cannot be used."""
    scope = state.world_scope()
    st = status if status is not None else state.refresh_status(ex.client, max_age_s=0)
    if reason := _trip_status_blocker(st, state, ex.client):
        return None, reason
    airborne = st.get("on_ground") is False
    if airborne:
        st = settle_local_status(ex, state)
        if reason := _trip_status_blocker(st, state, ex.client):
            return None, reason
    if (state.world_scope() != scope or (bare(st.get("dimension")) or scope[0]) != scope[0]
            or st.get("on_ground") is not True):
        return None, _UNSAFE_FOOTING
    cell = block_cell(st["pos"])
    footing = _footing(ex, cell, max_age_s=MINING_PROBE_MAX_AGE_S)
    normal_footing = _safe_footing(footing, _FLOORS, allow_cover=True)
    if not normal_footing:
        if not (scope[0] == "overworld" and cell[1] >= SURFACE_RETRY_Y
                and ("snow" in footing or footing[0] == "snow_block")
                and dry_footing(ex, cell, _FLOORS, max_age_s=MINING_PROBE_MAX_AGE_S, surface=True)
                and has_open_mine_ceiling(ex, cell)):
            return None, _UNSAFE_FOOTING
    if state.world_scope() != scope:
        return None, _UNSAFE_FOOTING
    if not normal_footing:
        card_hit("C-741", "长趟探铁在露天雪地确认干燥作业站位")
    if has_mining_view(ex):
        card_hit("C-532", "井下作业站位用限龄快照复核干燥落脚")
    if normal_footing and not _safe_footing(footing, _FLOORS):
        card_hit("C-656", "探铁确认承重干地，放行脚格或头格的无阻地被")
    if airborne:
        card_hit("C-237", "等到实际干燥落地后继续探铁")
    return st, ""


def refresh_worksite(ex, state, *, status=None):
    return check_trip_worksite(ex, state, status=status)[0]


def _station_kind(ex, st, cell, kinds, *, sections=None, force=False):
    if eye_to_block_dist(st, cell) > STATION_EYE_REACH:
        return None
    if sections is not None or has_mining_view(ex):
        block = mining_blocks(ex, (cell,), force=force, max_age_s=MINING_PROBE_MAX_AGE_S,
                              snapshot=sections)[cell]
        if not force:
            card_hit("C-532", "井下工作站用限龄证据复核类型和含水状态")
    else:
        block = client_get_blocks_batch(ex.client, (cell,), use_cache=False)[cell]
    name = bare(block.get("name"))
    if name in kinds and not matches_fluid(block) and can_reach_block(
        ex, st, cell, reach=STATION_EYE_REACH, passable=_DRY_AIR, reject_waterlogged=True,
    ):
        return name
    return None


def _local_station(ex, state, st, kinds, available):
    found = ex.client.find_blocks(types=list(kinds), radius=5, limit=8) or {}
    memo = memo_for(state)
    dim = state.world_scope()[0]
    cells = {block_cell(row["pos"]) for row in found.get("blocks") or () if row.get("pos")}
    for kind in kinds:
        cells.update(memo.stations(kind, dimension=dim))
    use_sections = has_mining_view(ex)
    ranked = sorted((eye_to_block_dist(st, cell), cell) for cell in cells)
    sections = section_mining_blocks(
        ex, (cell for distance, cell in ranked if distance <= STATION_EYE_REACH),
        state=state, dimension=dim, max_age_s=MINING_PROBE_MAX_AGE_S,
    ) if use_sections else None
    for _, cell in ranked:
        if available(cell) and (kind := _station_kind(ex, st, cell, kinds, sections=sections)):
            return cell, kind
    return None


def _site_candidates(ex, state, st, *, protected, carve, only=None, force=False):
    x, y, z = origin = block_cell(st["pos"])
    columns = _table_route_columns(state)
    columns.update((cx, cz) for cx, _, cz in protected)
    candidates = []
    for dx, dz in CARDINALS:
        cell = bx, _, bz = (x + dx, y, z + dz)
        if ((only is not None and cell != only) or (bx, bz) in columns or is_protected_cell(cell)
                or overlaps_player_aabb(st["pos"], cell)):
            continue
        faces = [(bx + a, y + b, bz + c) for a, b, c in _FACES]
        candidates.append((cell, faces))
    # This evidence belongs to one scan. Callers consume it before acting on a candidate.
    evidence = None
    if candidates and has_mining_view(ex):
        cells = dict.fromkeys(p for cell, faces in candidates for p in (cell, *faces))
        evidence = mining_blocks(ex, cells, state=state, force=force, max_age_s=MINING_PROBE_MAX_AGE_S)
        if not force:
            card_hit("C-532", "井下候选台位共用限龄证据复核相邻格和绕行位")
    for cell, faces in candidates:
        bx, _, bz = cell
        cells = (cell, *faces)
        if evidence is not None:
            blocks = {p: evidence[p] for p in cells}
        else:
            blocks = client_get_blocks_batch(ex.client, cells, use_cache=False)
        names = {p: bare(b.get("name")) for p, b in blocks.items()}
        if (not all(names.values()) or any(matches_fluid(b) for b in blocks.values())
                or names[faces[0]] not in _FLOORS):
            continue
        # A backed niche is not a passage. In the open, require a dry bypass.
        backed = all(names[p] in _FLOORS for p in faces if p != origin)
        name = names[cell]
        if name not in _DRY_AIR:
            if (not carve or not backed or name not in SOLID_SUPPORT or is_ore_block(name)
                    or blocks[cell].get("diggable") is False):
                continue
        elif not backed:
            bypass = [(bx + a, y, bz + c) for a in (-1, 0, 1) for c in (-1, 0, 1) if a or c]
            if evidence is not None:
                missing = dict.fromkeys(
                    (px, py + dy, pz) for px, py, pz in bypass for dy in (-1, 0, 1)
                    if (px, py + dy, pz) not in evidence
                )
                if missing:
                    evidence.update(mining_blocks(ex, missing, state=state, force=force,
                                                  max_age_s=MINING_PROBE_MAX_AGE_S))
                if not all(dry_footing(ex, p, _FLOORS, blocks=evidence, force=force,
                                       max_age_s=MINING_PROBE_MAX_AGE_S) for p in bypass):
                    continue
            elif not all(dry_footing(ex, p, _FLOORS) for p in bypass):
                continue
        if can_reach_block(ex, st, cell, reach=STATION_EYE_REACH, reject_waterlogged=True,
                           passable=_DRY_AIR, cache=blocks):
            yield cell, name not in _DRY_AIR


def _pick_budget(state, reserve, new_uses=0):
    after_cut = sum(trip_picks(state)) - 1
    if after_cut < MIN_EXIT_USES:
        return None
    if new_uses:
        # Only a fully payable replacement can borrow one cut from the trip reserve.
        if after_cut + new_uses <= reserve + 1:
            return None
    elif after_cut < reserve:
        return None
    return next((p for p in PICKAXE_ORDER if p in STONE_OR_BETTER_PICKS and trip_picks(state, item=p)), None)


def _check_site(ex, state, scope, stance):
    st = refresh_worksite(ex, state) if state.world_scope() == scope else None
    if state.world_scope() != scope or not st or block_cell(st["pos"]) != stance:
        raise Replan("interrupted: 井下工作站位已变化或有威胁")
    return st


def _receipt(result):
    if result.get("interrupted_by") or result.get("dimension_changed"):
        raise Replan("interrupted: 井下工作站动作被中断")


def _open_site(ex, state, site, *, scope, stance, protected, reserve, ready, new_uses=0, track_cell=False):
    cell, carve = site
    st = _check_site(ex, state, scope, stance)
    if not carve:
        return (cell, False) in _site_candidates(ex, state, st, protected=protected, carve=False, only=cell)
    inv = state.refresh_inventory(ex.client)
    pick = _pick_budget(state, reserve, new_uses)
    if pick is None or not ready():
        return False
    if bare((inv.get("held") or {}).get("name")) != pick:
        result = ex.equip(pick, "hand", stop_on=_STOP_ON)
        yield rec("equip", result, item=pick, slot="hand", reason="iron_trip_station_niche")
        _receipt(result)
        inv = state.refresh_inventory(ex.client)
    held = inv.get("held") or {}
    st = _check_site(ex, state, scope, stance)
    if (bare(held.get("name")) != pick or _uses(held) <= 0 or _pick_budget(state, reserve, new_uses) != pick
            or not ready()
            or (cell, True) not in _site_candidates(ex, state, st, protected=protected, carve=True,
                                                    only=cell, force=True)):
        return False
    before = sum(trip_picks(state))

    def dig():
        with track_local_mutation(ex, state, cell, dimension=scope[0]):
            return ex.dig(list(cell), collect=False, stop_on=_STOP_ON, retries=0)

    result = attempt_cell_action(state, "dig", cell, dig) if track_cell else dig()
    yield rec("dig", result, pos=list(cell), reason="iron_trip_station_niche")
    _receipt(result)
    st = _check_site(ex, state, scope, stance)
    state.refresh_inventory(ex.client)
    uses = sum(trip_picks(state))
    if uses < (MIN_EXIT_USES if new_uses else reserve) or (new_uses and uses + new_uses <= reserve + 1):
        return False
    opened = (cell, False) in _site_candidates(ex, state, st, protected=protected, carve=False,
                                               only=cell, force=True)
    if opened and new_uses and before <= reserve:
        card_hit("C-237", "完整备料时用一刀开台位，补镐净增返程耐久")
    return opened


def _place(ex, state, cell, item, *, scope, stance, protected, track_cell=False):
    st = _check_site(ex, state, scope, stance)
    if (cell, False) not in _site_candidates(ex, state, st, protected=protected, carve=False, only=cell):
        return False

    def place():
        with track_local_mutation(ex, state, cell, kind="place", dimension=scope[0]):
            options = {"retries": 0} if track_cell else {}
            return ex.place(item, pos=list(cell), stop_on=_STOP_ON, **options)

    result = attempt_cell_action(state, "place", cell, place) if track_cell else place()
    yield rec("place", result, pos=list(cell), item=item, reason="iron_trip_worksite")
    _receipt(result)
    if _station_kind(ex, _check_site(ex, state, scope, stance), cell, (item,), force=True) is None:
        return False
    state.refresh_inventory(ex.client)
    record_placed_station(state, item, cell, dimension=scope[0])
    card_hit("C-237", f"就地放置 {item}，保留返程通道")
    return True


def trip_furnace(ex, state, kinds, *, reserve, protected, available):
    """Return (position, kind, newly placed), or None without obstructing an exit."""
    if (st := refresh_worksite(ex, state)) is None:
        return None
    scope, stance = state.world_scope(), block_cell(st["pos"])
    if station := _local_station(ex, state, st, kinds, available):
        return (list(station[0]), station[1], False) if state.world_scope() == scope else None
    state.refresh_inventory(ex.client)
    item = next((kind for kind in kinds if state.count(kind)), None)
    if item is None:
        return None
    carve = _pick_budget(state, reserve) is not None

    def place_available(site):
        cell, needs_cut = site
        if not available(cell):
            return False
        if cell_action_blocked(state, "place", cell) or (needs_cut and cell_action_blocked(state, "dig", cell)):
            card_hit("C-783", "长趟熔炉选址跳过挖放仍退避的格")
            return False
        return True

    sites = filter(place_available, _site_candidates(ex, state, st, protected=protected, carve=carve))
    site = min(sites, key=lambda s: s[1], default=None)
    if site is None:
        return None

    def ready():
        return state.count(item) > 0 and place_available((site[0], False))

    if (yield from _open_site(ex, state, site, scope=scope, stance=stance, protected=protected,
                              reserve=reserve, ready=ready, track_cell=True)) and ready():
        if (yield from _place(ex, state, site[0], item, scope=scope, stance=stance, protected=protected,
                              track_cell=True)):
            return list(site[0]), item, True
    return None


def _can_pay(state, ingredient, qty):
    # The gateway need not mix item names within a tag. Do not rely on it to do so.
    return any(state.count(name) >= qty for name in _ingredient_items(ingredient))


def _wood_bill(state, table_cost, stick_cost):
    if not (table_cost or stick_cost):
        return {}
    stock = {p: state.count(p) for p in _PLANKS}
    output = {p: RECIPES[p].output for p in _PLANKS}
    supply = {p: stock[p] + output[p] * sum(
        state.count(n) for n in _ingredient_items(RECIPES[p].ingredients[0][0])
    ) for p in _PLANKS}
    table_woods = [p for p in _PLANKS if supply[p] >= table_cost] if table_cost else [None]
    stick_woods = [p for p in _PLANKS if supply[p] >= stick_cost] if stick_cost else [None]
    best, cost = None, float("inf")
    for table in table_woods:
        for sticks in stick_woods:
            bill = {table: table_cost} if table else {}
            if sticks:
                bill[sticks] = bill.get(sticks, 0) + stick_cost
            if any(supply[p] < n for p, n in bill.items()):
                continue
            goals = {p: n for p, n in bill.items() if stock[p] < n}
            batches = {p: (n - stock[p] + output[p] - 1) // output[p] for p, n in goals.items()}
            batch_count = sum(batches.values())
            if batch_count >= cost:
                continue
            if table_cost and stick_cost:
                # Any species the backend spends on the table must leave a full stick recipe.
                prepared = {p: stock[p] + batches.get(p, 0) * output[p] for p in _PLANKS}
                if any(not any(amount - (table_cost if p == spent else 0) >= stick_cost
                               for p, amount in prepared.items())
                       for spent, amount in prepared.items() if amount >= table_cost):
                    continue
            best, cost = goals, batch_count
            if not cost:
                return best
    return best


def _gear_bill(state, item, *, make_table):
    sticks = 0
    for ingredient, qty in RECIPES[item].ingredients:
        if ingredient == "stick":
            sticks = qty if state.count("stick") < qty else 0
        elif not _can_pay(state, ingredient, qty):
            return None
    plank_recipe, bamboo_recipe = _recipe_variants("stick", RECIPES["stick"])
    bamboo, bamboo_cost = bamboo_recipe.ingredients[0]
    missing = max(0, sticks - state.count("stick"))
    stick_cost = plank_recipe.ingredients[0][1] if state.count(bamboo) < missing * bamboo_cost else 0
    table_cost = RECIPES[_TABLE].ingredients[0][1] if make_table else 0
    planks = _wood_bill(state, table_cost, stick_cost)
    if planks is None or any(craft_window_backoff_reason(state, target) for target in (
        item, *planks, *((_TABLE,) if make_table else ()), *(("stick",) if sticks else ()),
    )):
        return None
    return planks, sticks


def craft_trip_gear(ex, state, item, *, reserve, protected=()):
    """Verify the whole bill and local table site before spending any wood or pick uses."""
    from .night_shelter import shelter_at_stance

    if item not in _GEAR_SLOTS or (st := refresh_worksite(ex, state)) is None or shelter_at_stance(state, st):
        return False
    scope, stance = state.world_scope(), block_cell(st["pos"])
    state.invalidate_inventory()
    state.refresh_inventory(ex.client)
    new_uses = _PICK_USES.get(item, 0)
    if new_uses and sum(trip_picks(state)) + new_uses <= reserve + 1:
        return False
    if _gear_bill(state, item, make_table=False) is None:
        return False
    local = _local_station(ex, state, st, (_TABLE,), lambda cell: not craft_table_cooling(state, cell))
    table = local[0] if local else None
    make_table = table is None and not state.count(_TABLE)
    site = None

    def current_bill():
        if table is None and ((not make_table and not state.count(_TABLE))
                              or (site is not None and craft_table_cooling(state, site[0]))):
            return None
        return _gear_bill(state, item, make_table=make_table)

    if current_bill() is None:
        return False
    if table is None:
        carve = _pick_budget(state, reserve, new_uses) is not None
        sites = (s for s in _site_candidates(ex, state, st, protected=protected, carve=carve)
                 if not craft_table_cooling(state, s[0]))
        site = min(sites, key=lambda s: s[1], default=None)
        if site is None or not (yield from _open_site(
            ex, state, site, scope=scope, stance=stance, protected=protected, reserve=reserve,
            ready=lambda: current_bill() is not None, new_uses=new_uses,
        )):
            return False
    if (bill := current_bill()) is None:
        return False
    planks, sticks = bill

    def craft_here(target, goal):
        flow = craft_recipe(ex, state, target, goal_qty=goal, table_pos=table, empty_retries=0)
        while True:
            checked = _check_site(ex, state, scope, stance)
            if shelter_at_stance(state, checked):
                raise Replan("井下合成前转入避难所")
            if table is not None:
                if craft_table_cooling(state, table) or _station_kind(ex, checked, table, (_TABLE,)) is None:
                    raise Replan("井下合成前无法触达工作台")
            elif (site[0], False) not in _site_candidates(ex, state, checked, protected=protected,
                                                       carve=False, only=site[0]):
                raise Replan("井下合成前失去已核验的放台位")
            state.refresh_inventory(ex.client)
            if state.count(target) < goal and (
                current_bill() is None or not any(
                    all(_can_pay(state, ing, qty) for ing, qty in recipe.ingredients)
                    for recipe in _recipe_variants(target, RECIPES[target])
                )
            ):
                raise Replan(f"井下合成前无法确认 {target} 的完整备料")
            try:
                action = next(flow)
            except StopIteration:
                return
            yield action
            _receipt(action.get("result") or {})

    for plank, qty in planks.items():
        yield from craft_here(plank, qty)
    if site is not None:
        if make_table:
            yield from craft_here(_TABLE, 1)
            make_table = False
        if current_bill() is None or not (yield from _place(
            ex, state, site[0], _TABLE, scope=scope, stance=stance, protected=protected,
        )):
            return False
        table = site[0]
    if sticks:
        yield from craft_here("stick", sticks)
        card_hit("C-237", "确认工作台及完整井下配方后才制棍")
    before = state.count(item)
    fresh_before = trip_picks(state, item=item).count(new_uses) if new_uses else 0
    yield from craft_here(item, before + 1)
    if state.count(item) <= before or (new_uses and trip_picks(state, item=item).count(new_uses) <= fresh_before):
        raise Replan(f"未确认新 {item} 入包")
    slot = _GEAR_SLOTS[item]
    if slot is not None:
        _check_site(ex, state, scope, stance)
        result = ex.equip(item, slot, stop_on=_STOP_ON)
        yield rec("equip", result, item=item, slot=slot, reason="iron_trip_gear")
        _receipt(result)
        _check_site(ex, state, scope, stance)
        inv = state.refresh_inventory(ex.client)
        equipped = inv.get("held") if new_uses else (inv.get("armor") or {}).get(slot)
        # API §4.10 equips by name; a usable same-name pick may be selected instead of the spare.
        if (bare((equipped or {}).get("name")) != item or (new_uses and (
            _uses(equipped) <= 0 or sum(trip_picks(state)) <= reserve
            or trip_picks(state, item=item).count(new_uses) <= fresh_before
        ))):
            raise Replan(f"未确认 {item} 装备及返程耐久")
        card_hit("C-237", f"井下确认新 {item} 入包并装备对应物品")
    if site is not None:
        from .surface_return import pack_mine_table

        yield from pack_mine_table(ex, state, table)
    return True
