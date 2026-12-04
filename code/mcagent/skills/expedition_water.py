"""C-258: a bounded Overworld boat crossing between observed dry banks."""
from __future__ import annotations

import math
from collections.abc import Callable, Generator, Iterable

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import EnvBlocked, Executor, Replan, State
from .base import failure, rec
from .field import _drop_name
from .items import OPEN_AIR, bare, is_open_air_block
from .lava_safety import lava_buffer_clear
from .nav_control import _full, _sweep, available as control_available
from .observations import observe_block, refresh_inventory
from .recipes import (
    BOAT_PLANKS, RECIPES, _at_table, _craft_needs_empty_slot, _ingredient_items,
    _table_position, check_craft_window_backoff, craft_bag_counts, craft_once,
)
from .sightline import (
    STATION_EYE_REACH, Cell, Point3, block_cell, can_reach_block, eye_pos,
    eye_to_point_dist, feet_pos, foot_center, point3, ray_clear_to_point,
)
from .voxel_cache import get_cached_blocks
from .workstations import record_placed_station

Direction = tuple[int, int]
Status = Callable[[], dict]
Flow = Generator[dict, None, bool]
_STOP_ON = ("hurt", "death")
_WATER_RAY = OPEN_AIR | {"water"}
_MIN_WIDTH, _MAX_WIDTH = 3, 12
_DRIVE_RANGE = 1.5
_BERTH_GAP = .75  # Hull half-width is .6875; dock just waterward of the solid shore.
# Java's boat dismount offset: half the sum of hull diagonal and passenger width.
_EXIT_OFFSET = (1.375 * math.sqrt(2) + .6) / 2
_DRIVE_MISSES = frozenset({"drive_timeout", "stalled_early", "stalled", "path_not_found", "unreachable", "unsupported_api"})
_RECOVERY_MISSES = frozenset({"no_such_entity", "out_of_reach", "blocked_by_wall", "unsupported_api"})


class _GateClosed(Exception):
    """An elective expedition stop, not a hurt/death action interruption."""


def _step(cell: Cell, direction: Direction, n: int = 1, *, dy: int = 0) -> Cell:
    return cell[0] + direction[0] * n, cell[1] + dy, cell[2] + direction[1] * n


def _at_y(cell: Cell, dy: int) -> Cell:
    return cell[0], cell[1] + dy, cell[2]


def _yaw(direction: Direction) -> float:
    return math.atan2(-direction[0], -direction[1])


def _land_block(block: dict) -> bool:
    return (_full(bare(block.get("name")))
            and (block.get("properties") or {}).get("waterlogged") not in (True, "true"))


def _source(block: dict) -> bool:
    return (bare(block.get("name")) == "water"
            and str((block.get("properties") or {}).get("level")) == "0")


def _dry_cells(ex: Executor, state: State, cells: Iterable[Cell], *, avoid_lava: bool = False) -> bool:
    cells = tuple(cells)
    blocks = get_cached_blocks(ex, [_at_y(c, dy) for c in cells for dy in (-1, 0, 1)],
                               state=state, force=True)
    return (all(_land_block(blocks.get(_at_y(c, -1), {})) and is_open_air_block(blocks.get(c, {}))
                and is_open_air_block(blocks.get(_at_y(c, 1), {})) for c in cells)
            and (not avoid_lava or lava_buffer_clear(ex, state, cells)))


def _dry_at(ex: Executor, state: State, st: dict, *banks: Cell, avoid_lava: bool = False) -> bool:
    if st.get("on_ground") is not True or st.get("in_vehicle") or st.get("in_water"):
        return False
    pos = feet_pos(st)
    cell = block_cell(pos)
    return (cell in banks and abs(pos[1] - cell[1]) <= .05
            and _dry_cells(ex, state, ((x, cell[1], z) for x, z in _sweep(pos)), avoid_lava=avoid_lava))


def _clear_rows(ex: Executor, state: State, origin: Cell, direction: Direction, rows: range) -> bool:
    # Three source-water columns across: the 1.375-wide hull must fit even with small steering drift.
    flank = direction[1], -direction[0]
    columns = [_step(_step(origin, direction, i), flank, j) for i in rows for j in (-1, 0, 1)]
    blocks = get_cached_blocks(ex, [_at_y(c, dy) for c in columns for dy in (-1, 0, 1)],
                               state=state, force=True)
    return all(_source(blocks.get(_at_y(c, -1), {})) and is_open_air_block(blocks.get(c, {}))
               and is_open_air_block(blocks.get(_at_y(c, 1), {})) for c in columns)


def water_crossing_width(ex: Executor, state: State, origin: Cell, direction: Direction, *,
                         avoid_lava: bool = False) -> int | None:
    """Read-only proof of a three-column water lane with two dry banks."""
    first = _step(origin, direction, dy=-1)
    if not _source(observe_block(ex, first, force=True)):
        return None
    floors = [_step(origin, direction, n, dy=-1) for n in range(2, _MAX_WIDTH + 2)]
    blocks = get_cached_blocks(ex, floors, state=state, force=True)
    for n, floor in enumerate(floors, 2):
        block = blocks.get(floor, {})
        if _source(block):
            continue
        far = _at_y(floor, 1)
        near_inside = _step(origin, direction, -1)
        if (_land_block(block) and n - 1 >= _MIN_WIDTH
                and _dry_cells(ex, state, (origin, near_inside, far, _step(far, direction)),
                               avoid_lava=avoid_lava)
                and _clear_rows(ex, state, origin, direction, range(1, n))):
            return n - 1
        break
    return None


def _receipt_ok(receipt: dict) -> None:
    if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
        raise Replan("渡水动作已中断，停止远征")


def _ordinary_miss(exc: BaseException, allowed: frozenset[str]) -> str | None:
    code, detail = failure(exc)
    if (code in allowed and "抢占" not in str(exc) and not any(
            detail.get(k) for k in ("cause", "interrupted_by", "dimension_changed"))):
        return code
    return None


def _shore_craft(ex: Executor, state: State, item: str, check: Status, *, table: Cell | None = None) -> Flow:
    inventory = refresh_inventory(ex, state)
    before = state.count(item)
    if _craft_needs_empty_slot(item, inventory):
        return False  # An elective crossing never drops inventory to clear a slot.
    check_craft_window_backoff(state, item)
    check()
    receipt = craft_once(ex, state, item, before, craft_bag_counts(state, inventory), table_pos=table)
    yield rec("craft", receipt, item=item)
    _receipt_ok(receipt)
    check()
    refresh_inventory(ex, state)
    if state.count(item) < before + RECIPES[item].output:
        raise Replan(f"岸边合成后未确认 {item} 入包")
    return True


def _prepare_boat(ex: Executor, state: State, origin: Cell, direction: Direction,
                  check: Status) -> Generator[dict, None, str | None]:
    if not any(state.count(planks) or any(state.count(log) for log in _ingredient_items(
            RECIPES[planks].ingredients[0][0])) for planks in BOAT_PLANKS.values()):
        return None
    st = check()
    try:
        table = block_cell((yield from _table_position(ex, state, local_only=True)))
        place_table = False
    except EnvBlocked:
        pos = feet_pos(st)
        footprint = _sweep(pos)
        flank = direction[1], -direction[0]
        table = next((c for j in (1, -1) if (c := _step(origin, flank, j))[::2] not in footprint
                      and _dry_cells(ex, state, (c,)) and can_reach_block(
                          ex, st, _at_y(c, -1), reach=STATION_EYE_REACH, reject_waterlogged=True)), None)
        place_table = True
    if table is None:
        return None

    make_table = place_table and not state.count("crafting_table")
    needed = 9 if make_table else 5  # Even if the table consumes the matching boat planks.
    plan = None
    for boat, planks in BOAT_PLANKS.items():
        recipe = RECIPES[planks]
        batches = max(0, math.ceil((needed - state.count(planks)) / recipe.output))
        if (plan is None or batches < plan[0]) and sum(
                state.count(log) for log in _ingredient_items(recipe.ingredients[0][0])) >= batches:
            plan = batches, boat, planks
    if plan is None:
        return None
    batches, boat, planks = plan
    for _ in range(batches):
        if not (yield from _shore_craft(ex, state, planks, check)):
            return None
    if make_table and not (yield from _shore_craft(ex, state, "crafting_table", check)):
        return None
    if place_table:
        if not _dry_cells(ex, state, (table,)):
            return None
        st = check()
        if table[::2] in _sweep(feet_pos(st)) or not can_reach_block(
                ex, st, _at_y(table, -1), reach=STATION_EYE_REACH, reject_waterlogged=True):
            return None
        receipt = ex.place("crafting_table", pos=list(table), stop_on=_STOP_ON)
        yield rec("place", receipt, item="crafting_table", pos=table)
        _receipt_ok(receipt)
    check()
    if not _at_table(ex, state, list(table)) or state.count(planks) < 5:
        return None
    record_placed_station(state, "crafting_table", table)
    if place_table:
        card_hit("C-258", "在已验证干岸布置船用工作台")
    if not (yield from _shore_craft(ex, state, boat, check, table=table)):
        return None
    card_hit("C-258", "在干岸合成远征船")
    return boat


def _boats(ex: Executor, boat: str) -> Generator[tuple[int, Point3], None, None]:
    names = [boat, "raft" if boat.endswith("_raft") else "boat"]
    for row in ex.client.get_entities(radius=4, types=names).get("entities") or ():
        if bare(row.get("name")) in names and type(row.get("id")) is int:
            try:
                pos = point3(row.get("pos"))
            except Replan:
                continue
            yield row["id"], pos


def _boat_reachable(ex: Executor, st: dict, pos: Point3, reach: float) -> bool:
    aim = pos[0], pos[1] + .25, pos[2]
    return (eye_to_point_dist(st, aim) <= reach
            and ray_clear_to_point(ex, eye_pos(st), aim, passable=_WATER_RAY, reject_waterlogged=True))


def _exit_footprint(pos: Point3, bank: Cell, heading: Direction) -> set[Cell]:
    ux, uz = heading
    x, z = pos[0] + ux * _EXIT_OFFSET, pos[2] + uz * _EXIT_OFFSET
    if (math.floor(x), math.floor(z)) != bank[::2]:
        return set()
    # Enclose all projected landings at the allowed yaw error of 0.08 radians.
    return {(ix, bank[1], iz) for ix, iz in _sweep((x, bank[1], z), half_width=.42)}


def _at_berth(pos: Point3, bank: Cell, heading: Direction) -> bool:
    bx, y, bz = foot_center(bank)
    offset = _BERTH_GAP + .5
    return (abs(pos[1] - y) <= 1.05
            and math.hypot(pos[0] - bx + heading[0] * offset, pos[2] - bz + heading[1] * offset) <= .18)


def _steer(ex: Executor, check: Status, bank: Cell, heading: Direction) -> Flow:
    if _at_berth(feet_pos(check()), bank, heading):
        return True
    bx, _, bz = foot_center(bank)
    # §4.1 mounted move_to drives straight instead of pathfinding. Place the aim inland
    # so the gateway's 1.5-block minimum mounted range stops the hull on the water side.
    offset = _DRIVE_RANGE - _BERTH_GAP - .5
    target = (bx + heading[0] * offset, bz + heading[1] * offset)
    need_control = False
    try:
        receipt = ex.move_to(x=target[0], z=target[1], rng=_DRIVE_RANGE, timeout=10, retries=0, stop_on=_STOP_ON)
    except (ApiError, Replan) as exc:
        if not (code := _ordinary_miss(exc, _DRIVE_MISSES)):
            raise
        yield rec("move_to", pos=target, error_code=code, reason="expedition_boat")
        need_control = code != "drive_timeout"
    else:
        yield rec("move_to", receipt, pos=target, reason="expedition_boat")
        _receipt_ok(receipt)
        need_control = receipt.get("drove") is not True
    pos = feet_pos(check())
    if _at_berth(pos, bank, heading):
        return True
    if not need_control or not control_available(ex):
        return False
    # Some bridges implement only pathfinding for move_to. Use finite paddling
    # pulses in the already verified water lane, never a walking/swimming fallback.
    ux, uz = heading
    berth = (bx - ux * (_BERTH_GAP + .5), bz - uz * (_BERTH_GAP + .5))
    for _ in range(12):
        dx, dz = berth[0] - pos[0], berth[1] - pos[2]
        forward = dx * ux + dz * uz
        if forward <= .05:
            return False
        ms = max(50, min(400, round(125 * forward)))
        card_hit("C-258", "载具寻路未掌舵，沿已验证水道短按前进")
        try:
            receipt = ex.control(forward=True, yaw=math.atan2(-dx, -dz), ms=ms, stop_on=_STOP_ON)
        except (ApiError, Replan) as exc:
            if not _ordinary_miss(exc, frozenset({"unsupported_api"})):
                raise
            yield rec("control", error_code="unsupported_api", reason="expedition_boat")
            return False
        yield rec("control", receipt, reason="expedition_boat")
        _receipt_ok(receipt)
        pos = feet_pos(check())
        if _at_berth(pos, bank, heading):
            return True
        if forward - ((berth[0] - pos[0]) * ux + (berth[1] - pos[2]) * uz) < .1:
            return False
    return False


def _land(ex: Executor, state: State, check: Status, landed: Status, bank: Cell,
          heading: Direction, *, avoid_lava: bool) -> Flow:
    yaw = _yaw(heading)

    def aligned(st: dict) -> bool:
        angle = st.get("yaw")
        return (isinstance(angle, (int, float)) and math.isfinite(angle)
                and abs(math.remainder(angle - yaw, math.tau)) <= .08)

    st = check()
    if not _at_berth(feet_pos(st), bank, heading):
        return False
    if not aligned(st):
        receipt = ex.look(yaw=yaw)
        yield rec("look", receipt, reason="expedition_boat_exit")
        _receipt_ok(receipt)
        st = check()
    pos = feet_pos(st)
    cells = _exit_footprint(pos, bank, heading)
    if (not cells or not _dry_cells(ex, state, cells | {bank, _step(bank, heading)}, avoid_lava=avoid_lava)
            or not _clear_rows(ex, state, bank, heading, range(-1, 0))):
        return False
    st = check()
    pos = feet_pos(st)
    footprint = _exit_footprint(pos, bank, heading)
    if not aligned(st) or not _at_berth(pos, bank, heading) or not footprint or not footprint <= cells:
        return False
    receipt = ex.dismount(stop_on=_STOP_ON)
    yield rec("dismount", receipt, reason="expedition_boat")
    _receipt_ok(receipt)
    landed()
    return True


def _recover(ex: Executor, state: State, check: Status, bank: Cell, heading: Direction,
             boat: str, entity_id: int, *, avoid_lava: bool) -> Generator[dict, None, None]:
    inventory = refresh_inventory(ex, state)
    if inventory.get("empty_slots") == 0:
        return
    before = state.count(boat)
    pos = next((pos for i, pos in _boats(ex, boat) if i == entity_id), None)
    if pos is None or not _boat_reachable(ex, check(), pos, 3.):
        return
    try:
        # §4.6 station keeping: hit only our boat, never pathfind after it or its drop.
        receipt = ex.attack(entity_id, timeout_ms=2200, max_hits=9, interval_ms=250, chase=False, stop_on=_STOP_ON)
    except (ApiError, Replan) as exc:
        if not (code := _ordinary_miss(exc, _RECOVERY_MISSES)):
            raise
        yield rec("attack", entity_id=entity_id, error_code=code, reason="expedition_boat_recover")
    else:
        yield rec("attack", receipt, entity_id=entity_id, reason="expedition_boat_recover")
        _receipt_ok(receipt)
    st = check()
    refresh_inventory(ex, state)
    if state.count(boat) <= before and control_available(ex):
        drops = ex.client.get_entities(radius=2, types=["item"]).get("entities") or ()
        st = check()
        x, y, z = feet_pos(st)
        ux, uz = heading
        for row in drops:
            if _drop_name(row) != boat or not row.get("pos"):
                continue
            px, py, pz = point3(row["pos"])
            ahead, sideways = (px - x) * ux + (pz - z) * uz, (px - x) * uz - (pz - z) * ux
            if (not .15 <= ahead <= .65 or abs(sideways) > .2 or abs(py - y) > .25
                    or block_cell((px, py, pz)) not in (bank, _step(bank, heading))):
                continue
            cells = _sweep((x, y, z), ux, uz, .7)
            if not _dry_cells(ex, state, ((ix, bank[1], iz) for ix, iz in cells), avoid_lava=avoid_lava):
                continue
            # §4.16: one bounded dry nudge inland; no swim, pursuit or persistent keys.
            latest = check()
            if feet_pos(latest) != (x, y, z):
                return
            receipt = ex.control(forward=True, sneak=True, yaw=_yaw(heading), ms=250, stop_on=_STOP_ON)
            yield rec("control", receipt, reason="expedition_boat_pickup")
            _receipt_ok(receipt)
            check()
            refresh_inventory(ex, state)
            break
    if state.count(boat) > before:
        card_hit("C-258", "靠岸后确认回收自用远征船")


def cross_water(ex: Executor, state: State, direction: Direction, *,
                safe: Callable[[dict], bool] | None = None, avoid_lava: bool = False) -> Flow:
    """Cross only a proven cardinal source-water lane; success requires a fresh dry landing.

    ``safe`` sees fresh outbound/arrival status. A veto afloat allows a verified retreat
    without that gate; exceptions/preemption never trigger an unconditional dismount.
    Expedition opts into a lava buffer on dry approaches; the lava-acquisition caller does not.
    """
    if direction not in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        return False
    initial = state.refresh_status(ex.client, max_age_s=0)
    scope, server = state.world_scope(), initial.get("server")
    if scope[0] != "overworld":
        return False
    if state.night_water_reentry_locked():
        card_hit("C-435", "夜间应急返岸冷却期不启动渡水航段")
        return False

    def observe() -> dict:
        st = state.refresh_status(ex.client, max_age_s=0)
        if (state.world_scope() != scope or st.get("server") != server or st.get("ready") is not True
                or st.get("alive") is False or any(st.get(k) for k in ("submerged", "in_lava", "on_fire"))
                or state.in_safe_mode or st.get("health", 20) <= state.config.hp_crit):
            raise Replan("渡水期间安全状态或世界已变化")
        return st

    def gate(st: dict) -> dict:
        if safe is not None and not safe(st):
            raise _GateClosed
        return st

    def dry(bank: Cell, *, inside: Cell | None = None) -> dict:
        st = observe()
        if not _dry_at(ex, state, st, bank, inside, avoid_lava=avoid_lava):
            raise Replan("未确认角色已在指定干岸稳妥着地")
        return st

    st = observe()
    origin = block_cell(feet_pos(st))
    if (not _dry_at(ex, state, st, origin, avoid_lava=avoid_lava)
            or any(st.get(k) for k in ("jumping", "sneaking", "held_controls"))):
        return False

    def departure() -> dict:
        st = dry(origin)
        if state.night_water_reentry_locked():
            card_hit("C-435", "备船期间触发返岸冷却，留在已确认的干岸")
            raise _GateClosed
        if any(st.get(k) for k in ("jumping", "sneaking", "held_controls")):
            raise _GateClosed
        return gate(st)

    try:
        gate(st)
        width = water_crossing_width(ex, state, origin, direction, avoid_lava=avoid_lava)
        if width is None:
            return False
        launch = _step(origin, direction, 2)
        target = _at_y(launch, -1)
        if not can_reach_block(ex, departure(), target, passable=_WATER_RAY, reject_waterlogged=True):
            return False
        inventory = refresh_inventory(ex, state)
        boat = next((b for b in BOAT_PLANKS if state.count(b)), None)
        if boat is None:
            boat = yield from _prepare_boat(ex, state, origin, direction, departure)
            if boat is None or water_crossing_width(ex, state, origin, direction, avoid_lava=avoid_lava) != width:
                return False
            inventory = refresh_inventory(ex, state)
        old = {i for i, _ in _boats(ex, boat)}
        if (not _clear_rows(ex, state, origin, direction, range(1, 3))
                or not can_reach_block(ex, departure(), target, passable=_WATER_RAY, reject_waterlogged=True)):
            return False
        source = "off-hand" if bare((inventory.get("offhand") or {}).get("name")) == boat else None
        before = state.count(boat)
        receipt = ex.use_item(boat, target={"pos": list(target)}, source=source, stop_on=_STOP_ON)
        yield rec("use_item", receipt, item=boat, pos=target, reason="expedition_boat")
        _receipt_ok(receipt)
        reported = (receipt.get("entity") or {}).get("id")
        if type(reported) is not int:
            refresh_inventory(ex, state)
            if state.count(boat) != before - 1:
                raise Replan("放船回执无实体且未确认消耗一艘自用船")
        deployed = [(i, p) for i, p in _boats(ex, boat) if i not in old
                    and (type(reported) is not int or i == reported)
                    and math.hypot(p[0] - launch[0] - .5, p[2] - launch[2] - .5) <= .3
                    and abs(p[1] - launch[1]) <= .75]
        if len(deployed) != 1 or not _clear_rows(ex, state, origin, direction, range(1, 3)):
            raise Replan("未确认唯一新船的位置及登乘通道仍安全")
        entity_id, pos = deployed[0]
        if type(reported) is not int:
            card_hit("C-258", "从背包消耗和水道新实体确认无实体回执的放船")
        st = departure()
        # §4.4 may pathfind to a distant entity. Stay within the server's 3-block approach range.
        if math.dist(feet_pos(st), pos) > 2.8 or not _boat_reachable(ex, st, pos, 3.25):
            return False
    except _GateClosed:
        return False  # Departure itself verified the original dry stance.

    receipt = ex.interact(entity_id=entity_id, stop_on=_STOP_ON)
    yield rec("interact", receipt, entity_id=entity_id, reason="expedition_boat")
    _receipt_ok(receipt)
    ux, uz = direction
    reverse = -ux, -uz
    far = _step(origin, direction, width + 1)
    ox, y, oz = foot_center(origin)

    def aboard() -> dict:
        st = observe()
        vehicle = st.get("in_vehicle")
        x, fy, z = feet_pos(st)
        along, side = (x - ox) * ux + (z - oz) * uz, (x - ox) * uz - (z - oz) * ux
        if (not isinstance(vehicle, dict) or vehicle.get("id") != entity_id
                or not .95 <= along <= width + .05 or abs(side) > .4 or abs(fy - y) > 1.05
                or st.get("held_controls") or st.get("jumping") or st.get("sneaking")):
            raise Replan("未确认仍乘同一船且位于观测水道，停止渡水")
        return st

    def outbound() -> dict:
        return gate(aboard())

    def far_dry() -> dict:
        st = dry(far, inside=_step(far, direction))
        try:
            return gate(st)
        except _GateClosed as exc:
            raise Replan("已在对岸干地停下，远征安全条件已关闭") from exc

    aboard()
    card_hit("C-258", "确认登乘已观测双岸水道中的自用船")
    veto = False
    try:
        if (_dry_cells(ex, state, (far, _step(far, direction)), avoid_lava=avoid_lava)
                and _clear_rows(ex, state, origin, direction, range(1, width + 1))
                and (yield from _steer(ex, outbound, far, direction))
                and (yield from _land(ex, state, outbound, far_dry, far, direction, avoid_lava=avoid_lava))):
            card_hit("C-258", "渡水后确认对岸干地着陆")
            yield from _recover(ex, state, far_dry, far, direction, boat, entity_id, avoid_lava=avoid_lava)
            far_dry()
            return True
    except _GateClosed:
        veto = True

    def near_dry() -> dict:
        return dry(origin, inside=_step(origin, reverse))

    x, _, z = feet_pos(aboard())
    row = 1 + math.floor((x - ox - .5 * ux) * ux + (z - oz - .5 * uz) * uz)
    if (_dry_cells(ex, state, (origin, _step(origin, reverse)), avoid_lava=avoid_lava)
            and _clear_rows(ex, state, origin, direction, range(1, row + 1))
            and (yield from _steer(ex, aboard, origin, reverse))
            and (yield from _land(ex, state, aboard, near_dry, origin, reverse, avoid_lava=avoid_lava))):
        card_hit("C-258", "未渡至对岸，乘船退回并确认出发岸干地")
        if not veto:
            def recover_near() -> dict:
                return gate(near_dry())

            try:
                yield from _recover(ex, state, recover_near, origin, reverse, boat, entity_id, avoid_lava=avoid_lava)
            except _GateClosed:
                pass
        return False
    raise Replan("无法确认安全靠岸，停止掌舵且不在水中下船")
