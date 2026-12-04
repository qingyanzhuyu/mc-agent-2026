"""Schedule bounded copper smelting and collect finished batches."""
from __future__ import annotations

import math
from dataclasses import dataclass
from time import monotonic, sleep
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan
from .base import Param, Skill, failure, rec
from .brake_remedies import owns_station, place_own_station, reclaim_own_station, remember_own_station
from .camp_plan import empty_slot_count
from .copper_furnace import (
    COPPER_BATCH, COPPER_LEASE_RADIUS, _MAX_INDEPENDENT_BATCH, _WINDOW_ERRORS, _can_load, _can_work,
    _check_receipt, _copper_deficit, _fresh_stance, _fuel_plan, _inspect, _iron_pending, _load, _load_deficit,
    _outgrown_copper_blocks, _reachable, _recoverable, _require_current_stance, nearby_copper_lease,
)
from .field import _fresh_block, _is_safe_support, _support_cells, place_block
from .furnace_lease import FurnaceLease, collect_leased, lease_book_for
from .iron_gear import _disposable_stack, copper_gear_candidates, copper_work_safe, has_outgrown_copper
from .items import AIR, NAV_FAIL_CODES, STONE_OR_BETTER_PICKS, bare
from .mine_return import _local_crafting_table, _plank_types
from .mining import CARDINALS, matches_fluid
from .nav import overlaps_player_aabb
from .night_shelter import is_night_shelter_window, shelter_at_stance
from .recipes import RECIPES, _ingredient_items, craft_recipe
from .registry import register
from .sightline import DIG_EYE_REACH, STATION_EYE_REACH, Cell, block_cell, can_reach_block, eye_to_block_dist
from .t2_workstations import _find_adjacent_stand
from .windows import window_amount, window_section
from .workstations import reclaim_field_station, record_placed_station
from .world_memo import memo_for

_STATIONS = ("blast_furnace", "furnace")
_PLACE_AIR = AIR - {"void_air"}
_STONE_INGREDIENT, _STONE_COST = RECIPES["furnace"].ingredients[0]
_STONE = _ingredient_items(_STONE_INGREDIENT)
_, _TABLE_PLANK_COST = RECIPES["crafting_table"].ingredients[0]
_PICKUP_RADIUS = 48
_REUSE_RADIUS = 8
_PICKUP_PAUSE = 60
_SHELTER_PICKUP_PAUSE = 600
_PICKUP_ROUTE_PAUSES = (300, 600, 1200, 2400)
_LOAD_PAUSE = 45
_TABLE_MISS_PAUSE = 30
_TABLE_MISS_RADIUS = 16  # Match the worktable search in mine_return.
_TABLE_ROUTE_MISS_RADIUS = 12
_REPEATED_FAILURE_PAUSE = 180
_MIN_BATCH = 3
_SPYGLASS_INGOTS = 2
_DIRECTED_PICKUP_GRACE_S = 5
_DIRECTED_PICKUP_LEAD_S = 25
_DIRECTED_PICKUP_POLL_S = 2
_SPYGLASS_GOALS = frozenset({"prep_spyglass", "spyglass_at_ghast", "spyglass_at_parrot"})
_MOVE_ERRORS = (*NAV_FAIL_CODES, "stalled_early", "timeout", "read_timeout")
_TABLE_ERRORS = (*_MOVE_ERRORS, "need_crafting_table", "out_of_reach", "no_window")
_POST_IRON_GOALS = frozenset({
    "mine_diamond", "shiny_gear", "prep_diamond_pickaxe", "form_obsidian", "enter_the_nether",
})
_pickup_backoffs: WeakKeyDictionary = WeakKeyDictionary()
_shelter_pickup_backoffs: WeakKeyDictionary = WeakKeyDictionary()
_load_backoffs: WeakKeyDictionary = WeakKeyDictionary()


@dataclass(frozen=True)
class _LoadBackoff:
    origin: Cell
    end: Cell
    stock: tuple[int, int]
    until: float
    table_stock: tuple[bool, bool] | None
    first_table_miss: bool

    @property
    def without_table_supplies(self):
        return self.table_stock == (False, False)

    def matches(self, cell):
        if self.without_table_supplies:
            x, _, z = cell
            return any(math.hypot(x - px, z - pz) <= _TABLE_MISS_RADIUS
                       for px, _, pz in (self.origin, self.end))
        if self.table_stock is not None:
            return min(math.dist(cell, self.origin), math.dist(cell, self.end)) < _TABLE_ROUTE_MISS_RADIUS
        return math.dist(cell, self.origin) <= 2 or math.dist(cell, self.end) <= 2

    def stock_still_blocks(self, state, stock):
        if self.table_stock is None:
            return self.stock == stock
        had_table, had_planks = self.table_stock
        return (not _allow_place(stock[0])
                and (had_table or not state.count("crafting_table"))
                and (had_planks or not _has_table_materials(state)))

    def blocks(self, state, cell, stock, now):
        cooling = now < self.until
        if self.without_table_supplies and not self.first_table_miss:
            time_or_site_blocked = cooling or self.matches(cell)
        else:
            time_or_site_blocked = cooling and self.matches(cell)
        if not time_or_site_blocked or not self.stock_still_blocks(state, stock):
            return False
        if self.table_stock is not None:
            distance = min(math.dist(cell, self.origin), math.dist(cell, self.end))
            if self.without_table_supplies and (not cooling or distance >= _TABLE_ROUTE_MISS_RADIUS):
                card_hit("C-683", "缺台缺木板，按 16 格水平范围及连败退避跳过重复寻台")
            elif distance >= 4:
                card_hit("C-685", "移出旧 4 格退避范围后仍跳过铜炉重复寻台")
        return True


class CopperLoadSiteBlocked(EnvBlocked):
    """The copper rule owns its stance/stock wake, not the general planner."""


def _can_store_copper(state):
    return empty_slot_count(state) != 0 or state.count("copper_ingot") > 0


def copper_work_candidates(state, st, *, target_goals=()):
    if target_goals:
        directed_focus = not _SPYGLASS_GOALS.isdisjoint(target_goals) and _POST_IRON_GOALS.isdisjoint(target_goals)
    else:
        yield from copper_gear_candidates(state, st)
        directed_focus = has_outgrown_copper(state)
    if directed_focus and not state.count("spyglass") and _can_store_copper(state):
        lease, _ = _work(state, st, local_pickup_only=True, target_ingots=_SPYGLASS_INGOTS)
        if lease is not None:
            yield COPPER_BATCH, {"local_pickup_only": True, "target_ingots": _SPYGLASS_INGOTS}
            return
    if target_goals:
        if _POST_IRON_GOALS.isdisjoint(target_goals):
            lease, _ = _work(state, st, local_pickup_only=True)
            if lease is not None:
                yield COPPER_BATCH, {"local_pickup_only": True}
                return
        if next(copper_gear_candidates(state, st), None) is not None or any(_work(state, st)):
            card_hit("C-473", f"目标 {', '.join(target_goals)} 推进中，跳过非顺手收铜的铜作业")
        return
    lease, raw = _work(state, st, mark_remote_gate=True)
    if lease is not None or raw:
        yield COPPER_BATCH, {}


def _load_site_stock(state):
    from ..loop.reserve import reserved_item_counts

    reserved = reserved_item_counts(state)
    stone = sum(max(0, state.count(item) - reserved.get(item, 0)) for item in _STONE)
    return _portable_furnaces(state), min(2, stone // _STONE_COST)


def _has_table_materials(state):
    return any(qty >= _TABLE_PLANK_COST for qty in _plank_types(state))


def _portable_furnaces(state):
    return sum(state.count(kind) for kind in _STATIONS)


def _allow_place(portable):
    return portable >= 2


def _remote_pickup_block(st, deficit):
    if is_night_shelter_window(st):
        return "夜间窗口"
    health = st.get("health", 20)
    if type(health) not in (int, float) or not math.isfinite(health):
        return "生命值未知"
    if health <= 8:
        return "生命值不超过 8"
    if not deficit:
        return "铜锭需求已满足"
    return ""


def _shelter_station(shelter, pos):
    return any(tuple(cell) == pos for cell in shelter.get("work_stations", {}).values())


def _shelter_pickup_delays(state, scope, origin, shelter):
    if (entry := _shelter_pickup_backoffs.get(state)) is not None:
        key, delays = entry
        if shelter is not None and key == (scope, origin, shelter.get("entered_at")):
            return delays
        _shelter_pickup_backoffs.pop(state, None)
    return None


def _defer_shelter_pickup(state, scope, lease, origin, shelter):
    if _shelter_station(shelter, lease.pos):
        _defer_pickup(state, scope, lease, origin)
    else:
        delays = _shelter_pickup_delays(state, scope, origin, shelter)
        if delays is None:
            delays = {}
            _shelter_pickup_backoffs[state] = ((scope, origin, shelter.get("entered_at")), delays)
        delays[lease.pos] = monotonic() + _SHELTER_PICKUP_PAUSE
    raise Replan("避难所内铜炉不可原地交互")


def _work(state, st, *, mark_remote_gate=False, local_pickup_only=False, target_ingots=0, client=None):
    shelter = shelter_at_stance(state, st)
    if shelter is None:
        _shelter_pickup_backoffs.pop(state, None)
    if state.inventory_dirty or not copper_work_safe(state, st, client=client):
        return None, 0
    if _outgrown_copper_blocks(state, target_ingots):
        if state.count("raw_copper") or any(
            lease.consumer == COPPER_BATCH for lease in lease_book_for(state).ready_leases(dimension=state.world_scope()[0])
        ):
            card_hit("C-473", "已有铁镐或铁甲，跳过独立铜炉作业")
        return None, 0
    deficit = _copper_deficit(state, target_ingots)
    if target_ingots and (not deficit or (local_pickup_only and not _can_store_copper(state))):
        return None, 0
    scope = state.world_scope()
    dim = scope[0]
    book = lease_book_for(state)
    origin = block_cell(st["pos"])
    now = monotonic()
    delays = _pickup_backoffs.get(state, {})
    shelter_delays = _shelter_pickup_delays(state, scope, origin, shelter)
    denied_remote = ""
    remote = pending = None
    lead_s = _DIRECTED_PICKUP_LEAD_S if target_ingots and not local_pickup_only else 0
    for lease in book.ready_leases(dimension=dim, now=now, lead_s=lead_s):
        if (lease.consumer != COPPER_BATCH or delays.get((scope, lease.pos, None), 0) > now
                or delays.get((scope, lease.pos, origin), 0) > now):
            continue
        if (shelter_delays and shelter_delays.get(lease.pos, 0) > now
                and not _shelter_station(shelter, lease.pos)):
            card_hit("C-587", "同一避难站位跳过已确认不可原地交互的墙外铜炉")
            continue
        distance = eye_to_block_dist(st, lease.pos)
        immature = lease.ready_at > now
        if distance <= STATION_EYE_REACH:
            if not immature:
                return lease, 0  # Unload in place even if raw iron or another iron batch is pending.
            pending = lease
            break  # Due leases were sorted first; prefer a nearby waiting stance over traveling.
        if local_pickup_only or (pending if immature else remote) is not None:
            continue
        if shelter is None and distance <= _PICKUP_RADIUS:
            if not (denied_remote := _remote_pickup_block(st, deficit)):
                if immature:
                    pending = lease
                else:
                    remote = lease
    if local_pickup_only:
        return None, 0
    if _iron_pending(state, dim, st["pos"]):
        return None, 0  # Only moving for copper or loading a new batch competes with iron.
    if remote is not None:
        return remote, 0
    if pending is not None:
        return pending, 0
    if mark_remote_gate and denied_remote:
        card_hit("C-048", f"{denied_remote}，跳过远处到期铜炉")
    if nearby_copper_lease(state, dim, origin):
        return None, 0  # Do not replace a nearby batch in flight or in pickup backoff.
    raw = min(deficit, state.count("raw_copper"), _MAX_INDEPENDENT_BATCH)
    minimum = min(_MIN_BATCH, deficit)
    if not raw or raw < minimum or _fuel_plan(state, raw, {})[0] < minimum:
        return None, 0
    stock = _load_site_stock(state)
    if entries := _load_backoffs.get(state, {}).get(scope):
        blocked = False
        for i in range(len(entries) - 1, -1, -1):
            entry = entries[i]
            if entry.blocks(state, origin, stock, now):
                blocked = True
            elif entry.without_table_supplies and (
                    not entry.first_table_miss or not entry.stock_still_blocks(state, stock)):
                # A woken regional pause must not reappear on re-entering the site.
                del entries[i]
        if blocked:
            return None, 0
    reuse_radius = STATION_EYE_REACH if shelter else _REUSE_RADIUS
    if (shelter or not any(stock)) and not any(
            eye_to_block_dist(st, pos) <= reuse_radius and book.get_lease(pos, dimension=dim) is None
            for kind in _STATIONS for pos in memo_for(state).stations(kind, dimension=dim)):
        return None, 0
    return None, raw


def _placement_cells(ex, st):
    x, y, z = block_cell(st["pos"])
    for dy in (0, 1, -1):
        for dx, dz in CARDINALS:
            px, py, pz = pos = (x + dx, y + dy, z + dz)
            if overlaps_player_aabb(st["pos"], pos):
                continue
            support = _fresh_block(ex, (px, py - 1, pz))
            if not _is_safe_support(bare(support.get("name"))) or matches_fluid(support):
                continue
            if (all(bare((block := _fresh_block(ex, (px, py + offset, pz))).get("name")) in _PLACE_AIR
                    and not matches_fluid(block) for offset in (0, 1)) and _reachable(ex, st, pos)):
                yield pos


def _defer_load(state, st, scope, *, reserve_furnace=False, table_origin=None):
    now = monotonic()
    end = block_cell(st["pos"])
    origin = end if table_origin is None else table_origin
    stock = _load_site_stock(state)
    # Keep first misses after their pause so a later failure can escalate.
    entries = [entry for entry in _load_backoffs.get(state, {}).get(scope, ())
               if entry.without_table_supplies or entry.first_table_miss or entry.until > now]
    table_stock = None
    first_table_miss = False
    without_table_supplies = False
    if table_origin is None:
        until = now + _LOAD_PAUSE
    else:
        table_stock = (bool(state.count("crafting_table")), _has_table_materials(state))
        without_table_supplies = table_stock == (False, False)
        first_table_miss = not any(
            entry.table_stock is not None
            and (entry.matches(origin) or (without_table_supplies and entry.without_table_supplies))
            and entry.stock_still_blocks(state, stock)
            for entry in entries
        )
        if first_table_miss:
            until = now + _TABLE_MISS_PAUSE
            card_hit("C-660", "首次未核实可达工作台，同站位暂停铜炉装料 30 秒")
        else:
            until = now + _REPEATED_FAILURE_PAUSE
            if without_table_supplies:
                card_hit("C-683", "同维度再次缺台缺木板，暂停装炉 180 秒，且须离开失败区域或补齐材料")
            else:
                card_hit("C-473", "同站位连续两次无可达工作台，暂停铜炉装料 180 秒")
    _load_backoffs[state] = {scope: [
        *(entry for entry in entries if not entry.matches(origin)
          and not (without_table_supplies and entry.without_table_supplies)),
        _LoadBackoff(origin, end, stock, until, table_stock, first_table_miss),
    ]}
    if table_origin is not None:
        raise CopperLoadSiteBlocked("铜炉装料没有找到已核实可达的工作台",
                                    missing_predicate="station_ready:crafting_table",
                                    searched_volume="半径 16 格内最多 5 个暴露工作台",
                                    wake_on="cell_or_inventory_changed")
    if reserve_furnace:
        reason = "附近无可用空炉，保留最后一座便携熔炉或造炉石料给炼铁"
    else:
        reason = "附近没有可达空炉或安全放炉位"
    card_hit("C-048", reason)
    raise CopperLoadSiteBlocked(reason, missing_predicate="station_ready:furnace",
                                searched_volume="半径 8 格和相邻三层台阶", wake_on="cell_or_inventory_changed")


def _load_existing(ex, state, st, scope, epoch, source, *, target_ingots):
    dim = scope[0]
    book = lease_book_for(state)
    stations = ex.client.find_blocks(types=list(_STATIONS), radius=_REUSE_RADIUS, limit=8).get("blocks") or ()
    distant = []

    def load(pos, kind):
        if not _can_load(ex, state, state.snapshot(), pos, dim, target_ingots=target_ingots):
            return None
        try:
            view = yield from _inspect(ex, state, pos, kind, dim)
        except Replan as err:
            if not _recoverable(err, _WINDOW_ERRORS):
                raise
            yield rec("window_view", target={"pos": list(pos)}, error_code=failure(err)[0])
            return None
        return (yield from _load(ex, state, pos, kind, view, scope=scope, epoch=epoch, minimum=_MIN_BATCH,
                                 source=source, target_ingots=target_ingots))

    for row in stations:
        pos, kind = row.get("pos"), bare(row.get("name"))
        if not isinstance(pos, (list, tuple)) or len(pos) != 3 or kind not in _STATIONS:
            continue
        if book.get_lease(pos, dimension=dim) is not None:
            continue
        if not _reachable(ex, state.snapshot(), pos):
            distant.append((eye_to_block_dist(st, pos), tuple(pos), kind))
            continue
        if (lease := (yield from load(pos, kind))) is not None or not _copper_deficit(state, target_ingots):
            return lease

    if not distant:
        return None
    deadline = monotonic() + 5
    for _, pos, kind in sorted(distant):
        now = state.snapshot()
        if (shelter_at_stance(state, now) is not None
                or _remote_pickup_block(now, _copper_deficit(state, target_ingots))
                or not _can_work(ex, state, now, dim)):
            return None
        if book.get_lease(pos, dimension=dim) is not None or nearby_copper_lease(state, dim, pos):
            continue
        if not _reachable(ex, now, pos):
            stand = _find_adjacent_stand(
                ex, pos, origin=st["pos"], max_dist=_REUSE_RADIUS,
                stand_filter=lambda feet: _reachable(ex, {"pos": feet, "sneaking": now.get("sneaking")}, pos),
            )
            remaining = deadline - monotonic()
            if stand is None or remaining < 1:
                continue
            dest = [stand[0] + 0.5, stand[1], stand[2] + 0.5]
            try:
                receipt = ex.move_to(pos=dest, rng=0, timeout=remaining, retries=0, stop_on=("hurt", "death"))
            except Replan as err:
                if not _recoverable(err, _MOVE_ERRORS):
                    raise
                yield rec("move_to", pos=dest, reason="copper_reuse", error_code=failure(err)[0])
                _fresh_stance(ex, state, scope, epoch, settle=True)
                continue
            yield rec("move_to", receipt, pos=dest, reason="copper_reuse")
            _check_receipt(receipt)
            now = _fresh_stance(ex, state, scope, epoch, settle=True)
            if shelter_at_stance(state, now) is not None:
                return None
        if (lease := (yield from load(pos, kind))) is not None:
            card_hit("C-602", "短移复用 8 格近场铜炉，未另造炉")
            return lease
    return None


def _reclaim_load_table(ex, state, pos, scope, epoch):
    try:
        now = _fresh_stance(ex, state, scope, epoch)
    except Replan:
        return
    if copper_work_safe(state, now, client=ex.client) and shelter_at_stance(state, now) is None:
        if (yield from reclaim_own_station(ex, state, "crafting_table", pos)):
            card_hit("C-767", "收回合铜炉使用的临时工作台")


def _load_at_stance(ex, state, st, scope, epoch, *, target_ingots):
    dim = scope[0]
    source = "无待炼铁料，独立装炉"
    lease = yield from _load_existing(ex, state, st, scope, epoch, source, target_ingots=target_ingots)
    if lease is not None:
        return lease
    st = _fresh_stance(ex, state, scope, epoch)
    state.refresh_inventory(ex.client)
    if (state.inventory_dirty or _outgrown_copper_blocks(state, target_ingots) or not _can_work(ex, state, st, dim)
            or not _load_deficit(state, source, target_ingots)):
        return None
    if shelter_at_stance(state, st) is not None:
        _defer_load(state, st, scope)
    portable, craftable = _load_site_stock(state)
    if portable + craftable < 2:
        _defer_load(state, st, scope, reserve_furnace=True)

    book = lease_book_for(state)
    reserved_site = False

    def placement_cells(now):
        nonlocal reserved_site
        for cell in _placement_cells(ex, now):
            if nearby_copper_lease(state, dim, cell):
                reserved_site = True
                card_hit("C-602", "安全放炉位附近已有活跃铜炉租约，不再放第二炉")
            elif book.get_lease(cell, dimension=dim) is None:
                yield cell

    crafted_spare = False
    if not _allow_place(portable):
        if next(placement_cells(st), None) is None:
            _defer_load(state, st, scope)
        origin = block_cell(st["pos"])
        temp_table = None

        def on_placed(pos):
            nonlocal temp_table
            temp_table = pos
            remember_own_station(state, "crafting_table", pos)
            card_hit("C-767", "就地放置随身或现合工作台，补造铜炉")

        def check_setup(now):
            _require_current_stance(ex, state, now, scope, epoch)
            if not _can_work(ex, state, now, dim) or shelter_at_stance(state, now) is not None:
                raise Replan("站位已不适合准备铜炉工作台")

        def defer_missing_table():
            now = _fresh_stance(ex, state, scope, epoch)
            if state.inventory_dirty:
                state.refresh_inventory(ex.client)
            _defer_load(state, now, scope, table_origin=origin)

        try:
            try:
                table, _ = yield from _local_crafting_table(
                    ex, state, can_supply=bool(state.count("crafting_table") or _has_table_materials(state)),
                    check_local_setup=check_setup, on_placed=on_placed,
                )
                if table is None and temp_table is None:
                    check_setup(state.snapshot())
                    table = yield from place_own_station(ex, state, "crafting_table")
                if temp_table is None and table is not None and owns_station(state, "crafting_table", table):
                    temp_table = table  # Includes a table from a prior remedy dispatch.
                if table is None:
                    if portable == 1:
                        card_hit("C-602", "未核实可达工作台，不动用铁线最后一座便携炉")
                    defer_missing_table()
                st = _fresh_stance(ex, state, scope, epoch, settle=True)
                state.refresh_inventory(ex.client)
                portable, craftable = _load_site_stock(state)
                if (state.inventory_dirty or _outgrown_copper_blocks(state, target_ingots)
                        or not _can_work(ex, state, st, dim) or shelter_at_stance(state, st) is not None
                        or not _load_deficit(state, source, target_ingots) or portable + craftable < 2):
                    return None
                if not _allow_place(portable):
                    # The temporary table may occupy the only furnace cell until cleanup.
                    if temp_table is None and next(placement_cells(st), None) is None:
                        _defer_load(state, st, scope)
                    yield from craft_recipe(ex, state, "furnace", goal_qty=2 - state.count("blast_furnace"),
                                            table_pos=table)
                    crafted_spare = True
                    card_hit("C-602", "用工作台合成额外熔炉，留够两座后才允许放铜炉")
            except GeneratorExit:
                # Skill.abort() closes the generator; never start another action there.
                temp_table = None
                raise
            finally:
                if temp_table is not None:
                    yield from _reclaim_load_table(ex, state, temp_table, scope, epoch)
        except Replan as err:
            if _recoverable(err, _TABLE_ERRORS):
                defer_missing_table()
            raise
        if entries := _load_backoffs.get(state, {}).get(scope):
            entries[:] = [entry for entry in entries if entry.table_stock is None
                          or not (entry.without_table_supplies or entry.matches(origin))]
    st = _fresh_stance(ex, state, scope, epoch)
    state.refresh_inventory(ex.client)
    if (state.inventory_dirty or _outgrown_copper_blocks(state, target_ingots) or not _can_work(ex, state, st, dim)
            or shelter_at_stance(state, st) is not None or not _load_deficit(state, source, target_ingots)):
        return None
    if not _allow_place(_portable_furnaces(state)):
        _defer_load(state, st, scope, reserve_furnace=True)
    kind = ("furnace" if crafted_spare and state.count("furnace")
            else next(name for name in _STATIONS if state.count(name)))
    origin = st["pos"]
    origin_y = block_cell(origin)[1]
    health, carried = state.hp, state.count(kind)
    last_place_failure = None
    newly_placed = True
    for pos in placement_cells(st):
        if pos[1] != origin_y:
            card_hit("C-048", "铜炉使用有承重和净空的斜梯邻格")
        if last_place_failure is not None:
            card_hit("C-564", "铜炉单格放置被拒，原站位改试未租用的安全邻格")
        try:
            yield from place_block(ex, state, kind, pos)
        except Replan as err:
            if not _recoverable(err, ("place_failed",)):
                raise
            yield rec("place", item=kind, pos=list(pos), error_code="place_failed")
            st = _fresh_stance(ex, state, scope, epoch)
            state.refresh_inventory(ex.client)
            if (st["pos"] != origin or state.hp < health or state.inventory_dirty
                    or _outgrown_copper_blocks(state, target_ingots) or not _can_work(ex, state, st, dim)
                    or shelter_at_stance(state, st) is not None or not _load_deficit(state, source, target_ingots)):
                raise
            # §4.3 / §5: a missed receipt is not proof that the furnace was not placed.
            observed = bare(_fresh_block(ex, pos).get("name"))
            if observed == kind:
                card_hit("C-564", "放炉回执失败但已确认原格有炉，复用该炉")
                record_placed_station(state, kind, pos, dimension=dim)
                newly_placed = state.count(kind) < carried
                break
            if not observed or state.count(kind) != carried or not _allow_place(_portable_furnaces(state)):
                raise
            last_place_failure = err
            continue
        break
    else:
        if last_place_failure is not None:
            raise last_place_failure
        if reserved_site:
            _defer_load(state, st, scope)
        st = _fresh_stance(ex, state, scope, epoch)
        pos = yield from place_own_station(
            ex, state, kind, allow_craft=False,
            available=lambda p: not nearby_copper_lease(state, dim, p) and book.get_lease(p, dimension=dim) is None,
        )
        if pos is None:
            _defer_load(state, st, scope)
    lease = None
    try:
        st = _fresh_stance(ex, state, scope, epoch)
        if _can_load(ex, state, st, pos, dim, target_ingots=target_ingots):
            view = yield from _inspect(ex, state, pos, kind, dim)
            lease = yield from _load(ex, state, pos, kind, view, scope=scope, epoch=epoch,
                                     minimum=_MIN_BATCH, source=source, newly_placed=newly_placed,
                                     target_ingots=target_ingots)
    except Replan:
        if state.world_scope() == scope and ex._preempt_epoch == epoch:
            yield from reclaim_own_station(ex, state, kind, pos)
        raise
    if lease is None and state.world_scope() == scope and ex._preempt_epoch == epoch:
        yield from reclaim_own_station(ex, state, kind, pos)
    return lease


def _defer_pickup(state, scope, lease: FurnaceLease, *origins, route_failure=False):
    now = monotonic()
    delays = {key: until for key, until in _pickup_backoffs.get(state, {}).items() if until > now and key[0] == scope}
    if route_failure:
        lease.approach_failures += 1
        pause = _PICKUP_ROUTE_PAUSES[min(lease.approach_failures, len(_PICKUP_ROUTE_PAUSES)) - 1]
        delays[(scope, lease.pos, None)] = now + pause
        if lease.approach_failures == 1:
            card_hit("C-660", "铜炉首回回收路线失败，整炉退避 300 秒")
        card_hit("C-559", f"铜炉连续 {lease.approach_failures} 次回收路线失败，整炉退避 {pause} 秒")
    else:
        delays.update({(scope, lease.pos, origin): now + _PICKUP_PAUSE for origin in origins})
    _pickup_backoffs[state] = delays


def _reclaim_copper_furnace(ex, state, lease, scope, epoch):
    pos, kind, dim = lease.pos, lease.station_kind, lease.dimension

    def can_salvage(st):
        return (not state.inventory_dirty and state.count("furnace") < 2
                and copper_work_safe(state, st, client=ex.client) and shelter_at_stance(state, st) is None
                and pos not in _support_cells(st["pos"])
                and can_reach_block(ex, st, pos, reach=DIG_EYE_REACH, reject_waterlogged=True))

    st = _fresh_stance(ex, state, scope, epoch)
    state.refresh_inventory(ex.client)
    if not can_salvage(st):
        return
    before = state.count(kind)

    def before_dig():
        st = _fresh_stance(ex, state, scope, epoch)
        state.refresh_inventory(ex.client)
        if not can_salvage(st) or bare(_fresh_block(ex, pos).get("name")) != kind:
            return False
        try:
            view = yield from _inspect(ex, state, pos, kind, dim)
        except Replan as err:
            if not _recoverable(err, _WINDOW_ERRORS):
                raise
            return False
        sections = view.get("sections") or {}
        if ((view.get("info") or {}).get("burning") is not False
                or any(sections.get(slot) != [] for slot in ("input", "fuel", "output"))):
            return False
        st = _fresh_stance(ex, state, scope, epoch)
        state.refresh_inventory(ex.client)
        return can_salvage(st) and bare(_fresh_block(ex, pos).get("name")) == kind

    reclaimed = yield from reclaim_field_station(
        ex, state, kind, pos, dimension=dim, newly_placed=lease.newly_placed, before_dig=before_dig,
        allow_registered_field=True, min_picks=STONE_OR_BETTER_PICKS, exact_remove=True, skip_equip=True, dig_retries=0,
    )
    if reclaimed:
        if not lease.newly_placed:
            card_hit("C-805", "取完铜锭后挖回已登记的空野炉")
        elif state.count(kind) > before:
            card_hit("C-602", "取铜后收回已熄火且三槽清空的便携炉")


def _pickup(ex, state, st, lease, scope, epoch, *, local_pickup_only, target_ingots):
    book = lease_book_for(state)
    origin = block_cell(st["pos"])
    wait_for_target = bool(target_ingots and not local_pickup_only)
    stationary = _reachable(ex, st, lease.pos)
    if not stationary:
        if (shelter := shelter_at_stance(state, st)) is not None:
            _defer_shelter_pickup(state, scope, lease, origin, shelter)
        if local_pickup_only:
            _defer_pickup(state, scope, lease, origin)
            card_hit("C-473", "主目标期间近场铜炉被挡，不为收铜移动")
            raise Replan("近场铜炉不能原地交互，不打断主目标绕路")
        if reason := _remote_pickup_block(st, _copper_deficit(state, target_ingots)):
            _defer_pickup(state, scope, lease, origin)
            raise Replan(f"{reason}，不绕路回收铜炉")
        if not _can_work(ex, state, st, lease.dimension):
            _defer_pickup(state, scope, lease, origin)
            raise Replan("铜炉非原地可达，先处理铁料")
        stand = _find_adjacent_stand(
            ex, lease.pos, origin=st["pos"], max_dist=_PICKUP_RADIUS,
            stand_filter=lambda feet: _reachable(ex, {"pos": feet, "sneaking": st.get("sneaking")}, lease.pos),
        )
        state.invalidate_inventory()
        state.refresh_inventory(ex.client)
        st = _fresh_stance(ex, state, scope, epoch)
        origin = block_cell(st["pos"])
        distance = eye_to_block_dist(st, lease.pos)
        if state.inventory_dirty or book.get_lease(lease.pos, dimension=lease.dimension) is not lease:
            raise Replan("铜炉背包或租约已变化，不开始移动")
        if (shelter := shelter_at_stance(state, st)) is not None:
            _defer_shelter_pickup(state, scope, lease, origin, shelter)
        if reason := _remote_pickup_block(st, _copper_deficit(state, target_ingots)):
            raise Replan(f"{reason}，不去远处回收铜炉")
        if (distance > _PICKUP_RADIUS or _outgrown_copper_blocks(state, target_ingots)
                or not _can_work(ex, state, st, lease.dimension)):
            raise Replan("铜炉超出回收范围或不再适合移动")
        if stand is None:
            _defer_pickup(state, scope, lease, route_failure=True)
            card_hit("C-559", "铜炉周围没有确认视线通畅的安全站位，不盲走到炉边")
            raise Replan("铜炉周围没有视线通畅的安全站位")
        dest = [stand[0] + 0.5, stand[1], stand[2] + 0.5]
        card_hit("C-559", "移动到已确认可交互的铜炉站位中心并复查落地")
        if distance > COPPER_LEASE_RADIUS:
            card_hit("C-048", f"回收旧半径外的到期铜炉（{distance:.1f} 格）")
        try:
            result = ex.move_to(pos=dest, rng=0, timeout=25, retries=0, stop_on=("hurt", "death"))
        except Replan as err:
            if _recoverable(err, _MOVE_ERRORS):
                _fresh_stance(ex, state, scope, epoch)
                _defer_pickup(state, scope, lease, route_failure=True)
            raise
        yield rec("move_to", result, pos=dest, reason="copper_pickup")
        _check_receipt(result)
        st = _fresh_stance(ex, state, scope, epoch, settle=True)
        if not _reachable(ex, st, lease.pos):
            _defer_pickup(state, scope, lease, route_failure=True)
            raise Replan("铜炉移动结束但未进入交互距离")

    def check_pickup():
        now = _fresh_stance(ex, state, scope, epoch)
        state.refresh_inventory(ex.client)
        _require_current_stance(ex, state, now, scope, epoch)
        route_failure = False
        if book.get_lease(lease.pos, dimension=lease.dimension) is not lease:
            reason = "租约已失效或被替换"
        elif state.inventory_dirty:
            reason = "回收前背包状态未确认"
        elif _outgrown_copper_blocks(state, target_ingots):
            reason = "回收取消：已有铁镐或铁甲"
        elif not copper_work_safe(state, now, client=ex.client):
            reason = "回收站位不安全"
        elif not _reachable(ex, now, lease.pos):
            reason = "不再可从当前站位交互"
            route_failure = True
        else:
            return now
        if wait_for_target and not route_failure:
            # A safety or inventory interruption is not a failed furnace route.
            raise Replan(f"铜炉{reason}")
        _defer_pickup(state, scope, lease, route_failure=True)
        card_hit("C-498", f"铜炉{reason}，触发回收退避")
        raise Replan(f"铜炉{reason}")

    try:
        deadline = (
            max(monotonic() + _DIRECTED_PICKUP_LEAD_S, lease.ready_at + _DIRECTED_PICKUP_GRACE_S)
            if wait_for_target else 0
        )
        while True:
            check_pickup()
            view = yield from _inspect(ex, state, lease.pos, lease.station_kind, lease.dimension)
            state.invalidate_inventory()
            st = check_pickup()
            output = window_amount(view, "output", "copper_ingot")
            if not wait_for_target:
                break
            now = monotonic()
            if (output >= _copper_deficit(state, target_ingots) or not window_section(view, "input")
                    or now >= deadline):
                break
            if _iron_pending(state, lease.dimension, st["pos"]):
                raise Replan("铁料待处理，不等铜炉")
            until_ready = lease.ready_at - now if lease.ready_at > now else math.inf
            # Yield between short waits and check the stance and lease again before reopening.
            sleep(min(_DIRECTED_PICKUP_POLL_S, deadline - now, until_ready))
            yield rec("wait_copper", pos=list(lease.pos))
        if output and empty_slot_count(state) == 0 and not state.count("copper_ingot"):
            stack = None if local_pickup_only else _disposable_stack(state)
            if stack is None:
                _defer_pickup(state, scope, lease, origin, block_cell(st["pos"]))
                raise Replan("没有可直接存放铜锭的空位，保留炉内铜锭")
            item, count = stack
            before = state.count(item)
            receipt = ex.drop(item, count, stop_on=("hurt", "death"))
            yield rec("drop", receipt, item=item, count=count, reason="copper_pickup_slot")
            _check_receipt(receipt)
            state.invalidate_inventory()
            st = check_pickup()
            if before - state.count(item) != count or not empty_slot_count(state):
                _defer_pickup(state, scope, lease, origin, block_cell(st["pos"]))
                raise Replan("丢弃后未确认腾出背包空位，保留炉内铜锭")
            card_hit("C-048", f"满包丢弃一格闲置 {item}，腾位取铜锭")
        stationary_iron_pending = bool(output and stationary and _iron_pending(state, lease.dimension, st["pos"]))
        collected = yield from collect_leased(ex, state, lease, view=view, check_safety=check_pickup)
    except Replan as err:
        if _recoverable(err, _WINDOW_ERRORS):
            after = _fresh_stance(ex, state, scope, epoch)
            _defer_pickup(state, scope, lease, origin, block_cell(after["pos"]))
        raise
    # Keep the streak until every pickup recheck has passed, including those before window actions.
    lease.approach_failures = 0
    lease_pending = book.get_lease(lease.pos, dimension=lease.dimension) is lease
    if collected:
        if local_pickup_only:
            card_hit("C-473", "主目标推进中原地领取到期铜锭")
        if stationary_iron_pending and not lease_pending:
            card_hit("C-048", "铁料待处理时原地收铜，已释放炉位")
        card_hit("C-048", f"从异步铜炉领取 {collected} 铜锭")
        if target_ingots:
            card_hit("C-670", f"望远镜定向铜炉已取回 {collected} 铜锭")
    if lease_pending:
        _defer_pickup(state, scope, lease, origin, block_cell(state.pos))
    elif collected and not local_pickup_only:
        if owns_station(state, lease.station_kind, lease.pos):
            if state.world_scope() == scope and ex._preempt_epoch == epoch:
                yield from reclaim_own_station(ex, state, lease.station_kind, lease.pos)
        else:
            yield from _reclaim_copper_furnace(ex, state, lease, scope, epoch)
    return collected


@register
class SmeltCopper(Skill):
    name = COPPER_BATCH
    description = "安全时异步熔炼粗铜或取回铜锭，也可定向补足望远镜用铜，优先让位给铁矿"
    params = {
        "local_pickup_only": Param(bool, "只在原站位领取已到期的铜锭", default=False),
        "target_ingots": Param(int, "铜锭目标：0 为默认铜器需求，2 为望远镜补料",
                               default=0, choices=(0, _SPYGLASS_INGOTS)),
    }
    goal = "acq:copper_ingot"

    @classmethod
    def blocked(cls, state):
        st = state.snapshot()
        if any(_work(state, st)) or any(_work(state, st, target_ingots=_SPYGLASS_INGOTS)):
            return ""
        return "没有安全可装炉的粗铜或附近可取回的铜锭"

    def can_start(self, state):
        lease, raw = _work(state, state.snapshot(), local_pickup_only=self.args["local_pickup_only"],
                           target_ingots=self.args["target_ingots"])
        return bool(lease or raw)

    @classmethod
    def material_plan(cls, args, state):
        if args["local_pickup_only"]:
            return ()
        _, raw = _work(state, state.snapshot(), target_ingots=args.get("target_ingots", 0))
        if not raw:
            return ()
        count, fuel, qty = _fuel_plan(state, raw, {})
        return (("raw_copper", count, "consume"), (fuel, qty, "consume"))

    def run(self, ex, state):
        self._lease = None
        state.invalidate_inventory()
        state.refresh_inventory(ex.client)
        st = state.refresh_status(ex.client, max_age_s=0)
        scope, epoch = state.world_scope(), ex._preempt_epoch
        local_only = self.args["local_pickup_only"]
        target_ingots = self.args["target_ingots"]
        lease, raw = _work(state, st, local_pickup_only=local_only, target_ingots=target_ingots, client=ex.client)
        if lease is not None:
            if target_ingots:
                if local_only:
                    card_hit("C-670", "两锭铜未齐，执行原地领取到期望远镜铜料")
                else:
                    card_hit("C-670", "继续望远镜定向铜炉租约，不另装炉")
        else:
            if not raw:
                raise Replan("没有可安全开始的铜炉任务")
            lease = yield from _load_at_stance(ex, state, st, scope, epoch, target_ingots=target_ingots)
            if lease is None:
                raise Replan("铜炉不再空闲、安全可达，或燃料不足")
            if not target_ingots:
                self._lease = lease
                return
            st = _fresh_stance(ex, state, scope, epoch)
        collected = yield from _pickup(ex, state, st, lease, scope, epoch,
                                       local_pickup_only=local_only, target_ingots=target_ingots)
        if target_ingots and not local_only:
            _fresh_stance(ex, state, scope, epoch)
            state.refresh_inventory(ex.client)
            if not collected or state.inventory_dirty or state.count("copper_ingot") < target_ingots:
                raise Replan("未确认从铜炉取回足量铜锭")

    def verify_done(self, state, before_counts):
        target_ingots = self.args["target_ingots"]
        if target_ingots and not self.args["local_pickup_only"]:
            if (not state.inventory_dirty
                    and state.count("copper_ingot") >= target_ingots
                    and state.count("copper_ingot") > before_counts.get("copper_ingot", 0)):
                return ""
            return "未从铜炉取回足量铜锭"
        if state.count("copper_ingot") > before_counts.get("copper_ingot", 0):
            return ""
        lease = getattr(self, "_lease", None)
        if lease is not None and lease_book_for(state).get_lease(lease.pos, dimension=lease.dimension) is lease:
            return ""
        return "未装炉或取回铜锭"
