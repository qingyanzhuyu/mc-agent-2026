"""Bounded local sand gathering and asynchronous ordinary-furnace glass batches."""
from __future__ import annotations

import math
import time

from ..cardhit import card_hit
from ..client import _is_falling_block
from ..runtime import EnvBlocked, Replan, _dry_grounded, is_night_shelter_window
from .base import Param, Skill, failure, rec
from .camp_plan import is_protected_cell
from .field import _fresh_block, _grounded, _support_cells, scan_blocks
from .furnace_lease import (
    EXTENDED_FUEL_BURNS, best_fuel_for, lease_book_for, queued_fuel_capacity,
)
from .items import OPEN_AIR, PASSABLE_COVER, bare, is_standable_top
from .landmark_nav import landmark_travel_ready, select_landmark_anchor, walk_to_landmark_anchor
from .mining import matches_fluid
from .nav import overlaps_player_aabb
from .nether_site import _approach, _walk
from .recipes import _ingredient_items
from .registry import register
from .sightline import DIG_EYE_REACH, STATION_EYE_REACH, block_cell, can_reach_block, eye_to_block_dist
from .t2_workstations import _find_adjacent_stand
from .voxel_cache import get_cached_blocks, track_local_mutation, voxel_cache_for
from .windows import window_amount, window_section
from .workstations import require_temp_station_clear, temp_station
from .world_memo import memo_for

_SAND = ("sand", "red_sand")
_SAND_RADIUS = 16
_SHORE = "river|ocean|beach"
_SHORE_RADIUS = 24
_FACES = ((0, 1, 0), (0, -1, 0), (1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1))
_STOP = ("hurt", "death")
_GLASS_BATCH = "smelt_glass"
_COUNT = {"count": Param(int, "背包目标数量（仅补缺口）", default=3, min=1, max=16)}
_DIG_MISSES = {"dig_unconfirmed", "out_of_reach", "protected_region", "nothing_to_dig", "not_loaded"}


def sand_stock(state) -> int:
    """Both ordinary and red sand produce one glass per block."""
    return state.count("sand") + state.count("red_sand")


class _AvailableStock:
    def __init__(self, state, reserve_campfire=False):
        from ..loop.reserve import reserved_item_counts

        self.state = state
        self.reserved = reserved_item_counts(state)
        if reserve_campfire and not (state.count("campfire") or state.count("soul_campfire")):
            self.reserved = self.reserved.copy()
            for variants, needed in ((_ingredient_items("#coals"), 1), (_ingredient_items("#logs"), 3),
                                     (("stick",), 3)):
                for item in variants:
                    use = min(needed, self.count(item))
                    if use:
                        self.reserved[item] = self.reserved.get(item, 0) + use
                        needed -= use
                    if not needed:
                        break

    def count(self, item):
        return max(0, self.state.count(item) - self.reserved.get(item, 0))


def _fuel_capacity(stock):
    return max(int(min(64, stock.count(fuel)) * rate)
               for fuel, rate in EXTENDED_FUEL_BURNS.items() if fuel != "lava_bucket")


def glass_fuel_capacity(state, *, reserve_campfire=False):
    return _fuel_capacity(_AvailableStock(state, reserve_campfire))


def _batch_plan(state, target, *, queued=None, reserve_campfire=False):
    if state.inventory_dirty or (missing := target - state.count("glass")) <= 0:
        return None
    stock = _AvailableStock(state, reserve_campfire)
    # A furnace input slot accepts only one variant per batch.
    raw = max(_SAND, key=stock.count)
    count = min(missing, stock.count(raw))
    if not count:
        return None
    if queued is not None:
        return (raw, min(count, queued[1]), None) if queued[1] else None
    count = min(count, _fuel_capacity(stock))
    fuel = best_fuel_for(stock, count, allow_lava_bucket=False)
    return (raw, count, fuel) if fuel else None


def glass_inputs_ready(state, count=3, *, reserve_campfire=False) -> bool:
    """Inventory-only readiness for a positive batch toward the glass target."""
    return _batch_plan(state, count, reserve_campfire=reserve_campfire) is not None


def glass_lease_state(state):
    """Return this skill's current-dimension batch, independent of carried inputs."""
    return next((lease for lease in lease_book_for(state).active_leases(dimension=state.world_scope()[0])
                 if lease.consumer == _GLASS_BATCH and lease.station_kind == "furnace"
                 and lease.expected_output == "glass" and lease.input_item in _SAND), None)


def _ready_stance(st):
    return (st.get("ready") is True and st.get("alive") is not False and bool(st.get("pos"))
            and not st.get("on_fire") and _dry_grounded(st))


def _work_guard(ex, state):
    scope, epoch, hp, hurt_at = state.world_scope(), ex._preempt_epoch, state.hp, state.last_hurt_at

    def check(st=None):
        if st is None:
            st = state.refresh_status(ex.client, max_age_s=0)
        if (scope != state.world_scope() or epoch != ex._preempt_epoch or state.in_safe_mode
                or state.hp < hp or state.last_hurt_at > hurt_at
                or (state.safety_intent or {}).get("severity") == "urgent"
                or not _ready_stance(st) or not _grounded(ex, st, force=True)):
            raise Replan("玻璃备料的安全站位或会话已变化")
        require_temp_station_clear(st)
        return st

    return check


def _check_receipt(receipt):
    if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
        raise Replan("玻璃备料动作中断或切换维度")


def _refresh_bag(ex, state, *, force=False):
    if force:
        state.invalidate_inventory()
    state.refresh_inventory(ex.client)
    if state.inventory_dirty:
        raise Replan("玻璃备料未能确认最新背包")


def _sand_face(ex, st, cell, dim):
    x, y, z = cell
    px, py, pz = st["pos"]
    # Protect the rounded footprint as well as the center column below the player.
    if ((x == math.floor(px) and z == math.floor(pz) and y < py)
            or cell in _support_cells(st["pos"]) or overlaps_player_aabb(st["pos"], cell)
            or not math.floor(py) - 1 <= y <= math.floor(py) + 1
            or eye_to_block_dist(st, cell) > DIG_EYE_REACH):
        return None
    faces = [(x + dx, y + dy, z + dz) for dx, dy, dz in _FACES]
    snapshot = get_cached_blocks(ex, (cell, *faces), dimension=dim, force=True)
    block = snapshot.get(cell, {})
    raw = bare(block.get("name"))
    if raw not in _SAND or block.get("diggable") is False:
        return None
    top, base, *sides = faces
    for pos in (cell, top, base):
        neighbor = snapshot.get(pos, {})
        if bare(neighbor.get("name")) in ("", "unknown", "void_air") or matches_fluid(neighbor):
            return None
    # Water beside the sand need not block a dry dig, but lava can flow into the pickup hole.
    if any(bare(snapshot.get(pos, {}).get("name")) in ("lava", "flowing_lava") for pos in sides):
        return None
    above, floor = (bare(snapshot[pos].get("name")) for pos in (top, base))
    if (_is_falling_block(above)
            or not can_reach_block(ex, st, cell, reach=DIG_EYE_REACH, passable=OPEN_AIR | PASSABLE_COVER,
                                   reject_waterlogged=True, cache=snapshot)):
        return None
    # A pickup may step into the hole. Require a solid floor, including a short sand column
    # backed by solid terrain; unsupported gravity blocks could collapse into a cave.
    for depth in (2, 3):
        if floor not in _SAND:
            break
        support = _fresh_block(ex, (x, y - depth, z))
        if matches_fluid(support):
            return None
        floor = bare(support.get("name"))
    if not is_standable_top(floor):
        return None
    return raw, any(matches_fluid(snapshot.get(pos)) for pos in sides)


def _local_route(ex, st, cell):
    origin = block_cell(st["pos"])
    route = None

    def stand_filter(feet):
        nonlocal route
        if block_cell(feet)[1] == origin[1]:
            route = _approach(ex, origin, block_cell(feet))
        return bool(route)

    _find_adjacent_stand(ex, cell, origin=st["pos"], max_dist=6, stand_filter=stand_filter)
    return route


def _walk_checked(ex, state, route, dim, check):
    for dest in route:
        check()
        yield from _walk(ex, state, (dest,), dim)


def _shore_anchor(state, st):
    if landmark_travel_ready(state, st, night=is_night_shelter_window(st)):
        return select_landmark_anchor(state, st, _SHORE, min_dist=0, max_distance=_SHORE_RADIUS)
    return None


def _scan_sand(ex, state, skill_name):
    scan = scan_blocks(ex, state, _SAND, radius=_SAND_RADIUS, limit=24, skill_name=skill_name, verify=False)
    if not scan["ready"]:
        raise Replan("采沙扫描地形未就绪")
    return {block_cell(row["pos"]) for row in scan["blocks"]}


@register
class GatherSand(Skill):
    name = "gather_sand"
    description = "从附近干地采集暴露的沙子或红沙，补到背包目标数量"
    goal = "acq:sand"
    params = _COUNT

    @classmethod
    def blocked(cls, state):
        st = state.st
        if not _ready_stance(st) or state.inventory_dirty:
            return "没有安全采沙站位"
        dim = state.world_scope()[0]
        if voxel_cache_for(state).observed_positions(
            _SAND, dimension=dim, origin=st["pos"], radius=_SAND_RADIUS, after=0,
        ) or _shore_anchor(state, st):
            return ""
        return "16 格内没有沙面，也没有可短途接近的水岸地标"

    def can_start(self, state):
        return sand_stock(state) < self.args["count"]

    def run(self, ex, state):
        _refresh_bag(ex, state, force=True)
        before = sand_stock(state)
        if before >= self.args["count"]:
            return
        state.refresh_status(ex.client, max_age_s=0)
        check = _work_guard(ex, state)
        check(state.st)
        dim = state.world_scope()[0]
        cells = _scan_sand(ex, state, self.name)
        st = check()
        if not cells and (shore := _shore_anchor(state, st)):
            _, anchor = shore
            card_hit("C-1292", f"近场无沙，短途前往水岸线索 {anchor}")
            yield from walk_to_landmark_anchor(ex, state, st, anchor, label=_SHORE, surface=True, check_status=check)
            cells = _scan_sand(ex, state, self.name)
            st = check()
        memo = memo_for(state)
        moves = 2
        for cell in sorted(cells, key=lambda p: (eye_to_block_dist(st, p), p)):
            if is_protected_cell(cell) or memo.is_blocked(cell, dimension=dim):
                continue
            face = _sand_face(ex, st, cell, dim)
            distance = eye_to_block_dist(st, cell)
            if face is None and moves and distance > DIG_EYE_REACH:
                if route := _local_route(ex, st, cell):
                    yield from _walk_checked(ex, state, route, dim, check)
                elif distance > 8 and (stand := _find_adjacent_stand(ex, cell)) is not None:
                    card_hit("C-1292", f"扩大扫描后从干地接近远沙面 {cell}")
                    yield from walk_to_landmark_anchor(
                        ex, state, st, cell, label=self.name, final_stands=lambda _: [stand],
                        check_status=check, cool_on_failure=False,
                    )
                else:
                    continue
                moves -= 1
                st = check()
                _refresh_bag(ex, state, force=True)
                if sand_stock(state) >= self.args["count"]:
                    break
                face = _sand_face(ex, st, cell, dim)
            if face is None or is_protected_cell(cell) or memo.is_blocked(cell, dimension=dim):
                continue
            raw, beside_water = face
            if beside_water:
                card_hit("C-1292", f"从干地挖掘侧邻水的沙面 {cell}")
            try:
                with track_local_mutation(ex, state, cell, dimension=dim):
                    result = ex.dig(list(cell), collect=True, stop_on=_STOP, retries=0)
            except Replan as exc:
                code, detail = failure(exc)
                if (code not in _DIG_MISSES or detail.get("interrupted_by") or detail.get("dimension_changed")
                        or detail.get("cause") in _STOP or "抢占" in str(exc)):
                    raise
                if code == "protected_region":
                    memo.mark_protected(cell, dimension=dim)
                yield rec("dig", pos=list(cell), item=raw, error_code=code)
                st = check()
                _refresh_bag(ex, state)
                if sand_stock(state) >= self.args["count"]:
                    break
                continue
            yield rec("dig", result, pos=list(cell), item=raw, reason=self.name)
            _check_receipt(result)
            st = check()
            _refresh_bag(ex, state)
            if sand_stock(state) >= self.args["count"]:
                break
        if sand_stock(state) <= before:
            raise EnvBlocked("附近没有安全可采且成功拾取的沙子或红沙", missing_predicate="terrain:sand",
                             searched_volume=f"每次扫描半径 {_SAND_RADIUS} 格、最多 24 个候选", wake_on="chunk_moved")
        card_hit("C-1254", f"近场干地补入 {sand_stock(state) - before} 块玻璃原料")

    def verify_done(self, state, before_counts):
        before = sum(before_counts.get(raw, 0) for raw in _SAND)
        return "" if not state.inventory_dirty and (sand_stock(state) >= self.args["count"]
                                                     or sand_stock(state) > before) else "未确认沙料入包"


def _at_furnace(ex, st, pos):
    return (eye_to_block_dist(st, pos) <= STATION_EYE_REACH
            and bare(_fresh_block(ex, pos).get("name")) == "furnace"
            and can_reach_block(ex, st, pos, reach=STATION_EYE_REACH, passable=OPEN_AIR,
                                reject_waterlogged=True))


def _station_view(ex, pos):
    target = {"pos": list(pos)}
    view = ex.window_view(target, stop_on=_STOP, retries=0)
    yield rec("window_view", view, target=target)
    _check_receipt(view)
    sections = view.get("sections")
    if (bare(view.get("window")) != "furnace" or not isinstance(sections, dict)
            or any(not isinstance(sections.get(slot), list) for slot in ("input", "fuel", "output"))):
        raise Replan("普通熔炉窗口或槽位未确认")
    return view


def _load_glass(ex, state, pos, target_count, dim, check, *, reserve_campfire):
    book = lease_book_for(state)

    def available():
        return book.get_lease(pos, dimension=dim) is None and _at_furnace(ex, check(), pos)

    if not available():
        return None
    view = yield from _station_view(ex, pos)
    _refresh_bag(ex, state)
    if not available() or window_section(view, "input") or window_section(view, "output"):
        return None
    queued = queued_fuel_capacity(view) if window_section(view, "fuel") else None
    if window_section(view, "fuel") and queued is None:
        return None
    plan = _batch_plan(state, target_count, queued=queued, reserve_campfire=reserve_campfire)
    if plan is None:
        return None
    raw, count, fuel = plan
    target = {"pos": list(pos)}
    if fuel:
        item, quantity = fuel
        before_fuel = state.count(item)
        receipt = ex.window_act(target, [{"op": "put", "item": item, "count": quantity, "to": "fuel"}],
                                stop_on=_STOP, retries=0)
        yield rec("window_act", receipt, target=target)
        _check_receipt(receipt)
        _refresh_bag(ex, state)
        if before_fuel - state.count(item) != quantity:
            raise Replan("熔玻璃燃料投放未确认扣除")
        if not available():
            return None
        view = yield from _station_view(ex, pos)
        if window_section(view, "input") or window_section(view, "output"):
            return None
        queued = queued_fuel_capacity(view)
        if queued is None or queued[0] != item:
            return None
    _refresh_bag(ex, state)
    count = min(count, target_count - state.count("glass"), _AvailableStock(state).count(raw), queued[1])
    if count <= 0 or not available():
        return None
    before_raw = state.count(raw)
    scope = state.world_scope()
    result = ex.window_act(target, [{"op": "put", "item": raw, "count": count, "to": "input"}],
                           stop_on=_STOP, retries=0)
    # Commit the lease before yielding: the scheduler can discard this generator after the deposit.
    state.refresh_inventory(ex.client)
    lease = None
    if (not state.inventory_dirty and before_raw - state.count(raw) == count and state.world_scope() == scope
            and book.get_lease(pos, dimension=dim) is None
            and not result.get("dimension_changed") and result.get("interrupted_by") != "death"):
        lease = book.register_lease(pos, dimension=dim, station_kind="furnace", input_item=raw, count=count,
                                    consumer=_GLASS_BATCH, burn_fuel=queued[0])
        memo_for(state).record_station("furnace", pos, dimension=dim)
        card_hit("C-1254", f"空闲普通炉装入 {count} 块 {raw}，异步熔玻璃")
    yield rec("window_act", result, target=target)
    _check_receipt(result)
    if lease is None:
        raise Replan("熔玻璃原料投放未确认扣除")
    return lease


def _collect_glass(ex, state, lease, check):
    book = lease_book_for(state)
    pos, dim = lease.pos, lease.dimension
    st = check()
    if not _at_furnace(ex, st, pos):
        name = bare(_fresh_block(ex, pos).get("name"))
        if name in OPEN_AIR and book.get_lease(pos, dimension=dim) is lease:
            book.complete_lease(pos, dimension=dim)
            raise Replan("已确认玻璃炉不存在")
        if name != "furnace" or not (route := _local_route(ex, st, pos)):
            raise Replan("玻璃炉未在有界干地路线内")
        yield from _walk_checked(ex, state, route, dim, check)

    def owns_furnace():
        return book.get_lease(pos, dimension=dim) is lease and _at_furnace(ex, check(), pos)

    if not owns_furnace():
        raise Replan("玻璃炉租约或工作站已变化")
    view = yield from _station_view(ex, pos)
    if not owns_furnace():
        raise Replan("开窗后玻璃炉租约或工作站已变化")
    sections = view["sections"]
    if sections["input"]:
        if (window_amount(view, "input", lease.input_item) and len(sections["input"]) == 1
                and all(bare(slot.get("name")) == "glass" for slot in sections["output"])):
            lease.ready_at = time.monotonic() + 2
            return 0
    elif len(sections["output"]) == 1 and window_amount(view, "output", "glass") == lease.count:
        _refresh_bag(ex, state)
        if not owns_furnace():
            raise Replan("领取前玻璃炉租约或工作站已变化")
        before = state.count("glass")
        scope = state.world_scope()
        target = {"pos": list(pos)}
        result = ex.window_act(target, [{"op": "take", "from": "output", "item": "glass", "count": lease.count}],
                               stop_on=_STOP, retries=0)
        state.refresh_inventory(ex.client)
        gained = state.count("glass") - before if not state.inventory_dirty else 0
        if (gained >= lease.count and state.world_scope() == scope and book.get_lease(pos, dimension=dim) is lease
                and not result.get("dimension_changed") and result.get("interrupted_by") != "death"):
            book.complete_lease(pos, dimension=dim)
            card_hit("C-1254", f"从自有炉批确认领取 {lease.count} 块玻璃")
        yield rec("window_act", result, target=target)
        _check_receipt(result)
        if gained < lease.count or state.world_scope() != scope:
            raise Replan("玻璃取出未确认入包")
        return gained
    if book.get_lease(pos, dimension=dim) is lease:
        book.complete_lease(pos, dimension=dim)
    raise Replan("玻璃炉槽与自有批次不符，未取用现场物资")


@register
class SmeltGlass(Skill):
    name = _GLASS_BATCH
    description = "用普通熔炉将随身沙子或红沙熔成玻璃，领取已完成的自有炉批"
    goal = "acq:glass"
    params = {**_COUNT, "reserve_campfire": Param(bool, "保留采蜜营火的煤、木棍与原木", default=False, internal=True)}

    @classmethod
    def blocked(cls, state):
        if (lease := glass_lease_state(state)) is not None:
            return "" if lease.ready_at <= time.monotonic() else "玻璃炉批尚未到期"
        return "" if glass_inputs_ready(state) else "缺少背包沙料或燃料"

    def can_start(self, state):
        if (lease := glass_lease_state(state)) is not None:
            return lease.ready_at <= time.monotonic()
        return glass_inputs_ready(state, self.args["count"], reserve_campfire=self.args["reserve_campfire"])

    def run(self, ex, state):
        self._lease = None
        target = self.args["count"]
        reserve = self.args["reserve_campfire"]
        _refresh_bag(ex, state, force=True)
        state.refresh_status(ex.client, max_age_s=0)
        check = _work_guard(ex, state)
        if (lease := glass_lease_state(state)) is not None:
            if lease.ready_at > time.monotonic():
                raise Replan("玻璃炉批尚未到期")
            if not (yield from _collect_glass(ex, state, lease, check)):
                self._lease = lease
            return
        if state.count("glass") >= target:
            return
        if not glass_inputs_ready(state, target, reserve_campfire=reserve):
            raise Replan("缺少未预留的沙料或燃料")
        check(state.st)
        dim = state.world_scope()[0]
        scan = scan_blocks(ex, state, "furnace", radius=6, limit=6, skill_name=self.name, verify=False)
        st = check()
        book = lease_book_for(state)
        known = memo_for(state).stations("furnace", dimension=dim)
        candidates = {block_cell(row["pos"]) for row in scan["blocks"] if row["name"] == "furnace"}
        candidates.update(pos for pos in known if eye_to_block_dist(st, pos) <= STATION_EYE_REACH)
        moved = False
        for pos in sorted(candidates, key=lambda p: (eye_to_block_dist(st, p), p))[:6]:
            if book.get_lease(pos, dimension=dim) is not None:
                continue
            if not _at_furnace(ex, st, pos):
                if moved or bare(_fresh_block(ex, pos).get("name")) != "furnace":
                    continue
                if not (route := _local_route(ex, st, pos)):
                    continue
                moved = True
                yield from _walk_checked(ex, state, route, dim, check)
                st = check()
            self._lease = yield from _load_glass(ex, state, pos, target, dim, check, reserve_campfire=reserve)
            if self._lease is not None or state.count("glass") >= target:
                return
        if _AvailableStock(state).count("furnace"):
            def load(pos):
                return (yield from _load_glass(ex, state, pos, target, dim, check, reserve_campfire=reserve))

            self._lease = yield from temp_station(
                ex, state, check(), "furnace", work=load, reuse=False, excavate=False, check=check,
                available=lambda pos: book.get_lease(pos, dimension=dim) is None,
            )
            if self._lease is not None:
                return
        raise EnvBlocked("近处没有可用普通炉，也未能就地设置随身熔炉", missing_predicate="station_ready:furnace",
                         searched_volume="半径 6 格内的 6 个炉位", wake_on="chunk_moved")

    def verify_done(self, state, before_counts):
        if not state.inventory_dirty and (state.count("glass") >= self.args["count"]
                                          or state.count("glass") > before_counts.get("glass", 0)):
            return ""
        return "" if getattr(self, "_lease", None) is not None and glass_lease_state(state) is self._lease else "未装炉或收玻璃"
