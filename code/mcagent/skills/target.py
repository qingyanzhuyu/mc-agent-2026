"""有支撑的远端射位、标靶面心微调与服务端进度确认。"""
from __future__ import annotations

import math
import time
from itertools import pairwise

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import EnvBlocked, Replan
from .base import Skill, failure, rec
from .camp_access import camp_chests, chest_in_opening_reach, observe_chest_geometry, withdraw_safe
from .chest_observation import record_opened_chest, save_chest_view
from .combat_control import world_stamp
from .combat_materials import AMMO, ARROWS, ROCKET, craftable_arrow_ready
from .enchant import _ADJACENT, _craft_plan, _placement_sites, _place_checked, _site_state
from .encounter import _completed, _hp_critical, _retreat_clear, verify_shot_lane
from .field import _cell, _observed_block, _standable_cell, move_local, scan_blocks
from .items import AIR, bare
from .observations import refresh_inventory
from .registry import register
from .side_materials import GatherRedstone
from .sightline import STATION_EYE_REACH, eye_pos, eye_to_block_dist, feet_pos, ray_clear_to_point
from .voxel_cache import voxel_cache_for
from .windows import is_storage_window, take_container_item, window_amount, window_view
from .world_memo import memo_for


_ADVANCEMENT = "minecraft:adventure/bullseye"
_TARGET = "target"
_TARGET_CRAFTS = {_TARGET, "hay_block"}
_WEAPON_CRAFTS = {"bow", "crossbow", "tripwire_hook", "arrow"}
_MIN_RANGE = 31  # 判据为 30，留 1 格给触面位置和读数舍入。
_MAX_RANGE = 38
_MAX_LANE_HEIGHT_DELTA = 6
_SCAN_RADIUS = 40
_LIMIT = 6
_STRIDE = 5
_ENABLE_TRAPDOOR_DROP = False


def _crossbow_has_rockets(state, weapon):
    return weapon == "crossbow" and state.count(ROCKET) > 0


def _shooting_plans(state, *, include_target=False, allow_stick_supply=False):
    arrow = next((name for name in ARROWS if state.count(name)), "arrow")
    rockets = _crossbow_has_rockets(state, "crossbow")
    if state.count("bow"):
        weapons = ("bow",)
    elif not rockets and state.count("crossbow"):
        weapons = ("crossbow",)
    else:
        weapons = ("bow",) if rockets else ("bow", "crossbow")
    for weapon in weapons:
        required = {weapon: 1, arrow: 1}
        craftable = _WEAPON_CRAFTS
        if include_target:
            required[_TARGET] = 1
            craftable = _WEAPON_CRAFTS | _TARGET_CRAFTS
        plan = _craft_plan(state, required, craftable, prepare_wood=True)
        if (allow_stick_supply and weapon == "bow"
                and any(item.endswith("_planks") for item, _ in plan.missing)):
            # The supply planner can fetch the shared stick deficit for a bow and any new arrows.
            # A crossbow still needs the combined stick and tripwire-hook plank budget.
            plan = _craft_plan(state, required, craftable)
        yield weapon, plan


def _shooting_plan(state):
    return next((kit for kit in _shooting_plans(state) if not kit[1].missing), None)


def _target_plan(state):
    # 靶材与弓弩、箭矢的物料独立；只有找不到现成射道时才消耗靶材。
    return _craft_plan(state, {_TARGET: 1}, _TARGET_CRAFTS)


def _stored_targets(state, status, memo):
    """Only consider recorded stock in chests within opening distance."""
    dim = state.world_scope()[0]
    camp = memo.get_camp(dimension=dim)
    if not camp or not withdraw_safe(state, status):
        return
    try:
        feet_pos(status)
    except Replan:
        return
    chests = camp_chests(camp)
    by_role = camp.get("chest_items") or {}
    for role, cell in chests.items():
        if (row := memo.chest_record(cell, dimension=dim)) and not row["valid"]:
            continue
        stock = by_role.get(role)
        if stock is None and len(chests) == 1:
            stock = camp.get("stored_items")
        if stock and stock.get(_TARGET) and eye_to_block_dist(status, cell) <= STATION_EYE_REACH:
            yield cell


def _reusable_target(state, status, memo):
    if next(_stored_targets(state, status, memo), None) is not None:
        return True
    try:
        origin = feet_pos(status)
    except Replan:
        return False
    # 缓存只用于放行；实际射位仍由 _prepare_lane 重新观测。
    return bool(voxel_cache_for(state).observed_positions(
        {_TARGET}, origin=origin, radius=_SCAN_RADIUS, dimension=status.get("dimension") or "overworld", after=0,
    ))


def bullseye_kit_ready(state, status, memo) -> bool:
    return (not state.inventory_dirty and _shooting_plan(state) is not None
            and (state.count(_TARGET) > 0 or not _target_plan(state).missing or _reusable_target(state, status, memo)))


def bullseye_preparation_ready(state, status, memo) -> bool:
    """A held weapon and local inputs cover the shot, possibly after mining redstone."""
    if state.inventory_dirty or not (
        state.count("bow") or (state.count("crossbow") and not _crossbow_has_rockets(state, "crossbow"))
    ):
        return False
    if not any(state.count(arrow) for arrow in ARROWS) and not craftable_arrow_ready(state):
        return False
    missing = _target_plan(state).missing
    return (not missing or _reusable_target(state, status, memo)
            or (len(missing) == 1 and missing[0][0] == "redstone" and not GatherRedstone.blocked(state)))


def _missing_weapon(state):
    if state.count("crossbow") and state.count(ROCKET):
        return "无法确认弓弩和箭矢的唯一扣减，请移除弩的烟花或备弓"
    return "缺可用弓弩和箭矢，或缺制作它们的材料"


def _missing_target(state):
    if not _reusable_target(state, state.snapshot(), memo_for(state)):
        card_hit("C-979", "无靶材且附近无已知标靶，提前拦截靶心技能")
        return "缺标靶或其合成材料（红石和干草块/小麦），附近也没有已知标靶"
    return ""


def _withdraw_target(ex, state):
    memo = memo_for(state)
    scope, epoch = state.world_scope(), ex._preempt_epoch
    for cell in _stored_targets(state, state.st, memo):
        st = _site_state(ex, state)
        if state.world_scope() != scope or not withdraw_safe(state, st):
            raise Replan("取标靶前站位或安全条件已变化")
        if eye_to_block_dist(st, cell) > STATION_EYE_REACH:
            continue
        geometry = observe_chest_geometry(ex, cell)
        if geometry and geometry.body not in ("chest", "trapped_chest", "barrel"):
            memo.remove_station("chest", cell, dimension=scope[0], exact=True)
        if not (geometry and geometry.openable and chest_in_opening_reach(ex, st, cell)):
            continue
        target = {"pos": list(cell)}
        try:
            view = yield from window_view(ex, target, retries=0)
        except Replan as exc:
            if state.world_scope() == scope and ex._preempt_epoch == epoch:
                if (code := failure(exc)[0]) in ("window_timeout", "no_window"):
                    memo.invalidate_chest(cell, dimension=scope[0], reason=code)
            raise
        current = _site_state(ex, state)
        if (state.world_scope() != scope or _cell(current["pos"]) != _cell(st["pos"])
                or not withdraw_safe(state, current)):
            raise Replan("取标靶时站位或安全条件已变化")
        if not is_storage_window(view, geometry.body):
            memo.invalidate_chest(cell, dimension=scope[0], reason="not_storage_window")
            continue
        record_opened_chest(ex, state, cell, view, geometry, scope, epoch)
        if not window_amount(view, "container", _TARGET):
            continue
        taken = yield from take_container_item(ex, state, target, "container", _TARGET, 1, view=view, view_retries=0)
        if state.world_scope() != scope:
            raise Replan("取出标靶时世界已变化")
        save_chest_view(state, scope[0], cell, taken["view"], "withdraw")
        card_hit("C-812", "取出近身已观测营地箱内的标靶")
        return True
    return False


def _face_center(feet, target):
    """选朝向玩家的主轴面，瞄点置于该面内侧 0.01 格。"""
    center = [v + 0.5 for v in target]
    axis = max((0, 2), key=lambda axis: abs(feet[axis] - center[axis]))
    center[axis] = target[axis] + (0.01 if feet[axis] < center[axis] else 0.99)
    return center


def _horizontal(a, b):
    return math.hypot(a[0] - b[0], a[2] - b[2])


def _foot_center(cell):
    return cell[0] + 0.5, cell[1], cell[2] + 0.5


def _retreat(ex, feet, target):
    x, y, z = _cell(feet)
    for dx, dz in _ADJACENT:
        point = _foot_center((x + dx, y, z + dz))
        if _cell(point) != tuple(target) and _retreat_clear(ex, feet, point):
            return point
    return None


def _range_ok(feet, aim):
    eye = eye_pos(feet)
    return _horizontal(eye, aim) >= _MIN_RANGE and math.dist(eye, aim) <= _MAX_RANGE


def _step_clear(ex, start, end):
    # _standable_cell 已允许脚边的 PASSABLE_COVER，仍要求实心支撑。
    if (abs(start[0] - end[0]) + abs(start[2] - end[2]) != 1
            or abs(start[1] - end[1]) > 1 or not _standable_cell(ex, end)):
        return False
    if start[1] == end[1]:
        return True
    # 跨台阶时，低处站位也必须有抬高后的头部净空。
    low = min((start, end), key=lambda p: p[1])
    return bare(_observed_block(ex, (low[0], low[1] + 2, low[2])).get("name")) in AIR


def _waypoints(cells):
    points = []
    anchor = cells[0]
    for prev, cell in pairwise(cells):
        if prev[1] != cell[1]:
            if anchor != prev:
                points.append(_foot_center(prev))
            points.append(_foot_center(cell))
            anchor = cell
        elif abs(anchor[0] - cell[0]) + abs(anchor[2] - cell[2]) == _STRIDE:
            points.append(_foot_center(cell))
            anchor = cell
    if anchor != cells[-1]:
        points.append(_foot_center(cells[-1]))
    return points


def _walk_plan(ex, origin, target):
    """沿干燥单向走廊逐格验证支撑、台阶净空及远端射道。"""
    start = _cell(feet_pos(origin))
    sneaking = origin.get("sneaking") if isinstance(origin, dict) else None
    target = tuple(target)
    for dx, dz in _ADJACENT:
        cells = [start]
        for _ in range(_MIN_RANGE + 3):
            prev = cells[-1]
            x, y, z = prev[0] + dx, prev[1], prev[2] + dz
            cell = next(((x, y + dy, z) for dy in (0, 1, -1)
                         if abs(y + dy - start[1]) <= _MAX_LANE_HEIGHT_DELTA
                         and (x, y + dy, z) != target and _step_clear(ex, prev, (x, y + dy, z))), None)
            if cell is None:
                break
            cells.append(cell)
            feet = _foot_center(cell)
            stance = {"pos": feet, "sneaking": sneaking}
            aim = _face_center(feet, target)
            if (_range_ok(stance, aim) and _retreat(ex, feet, target) is not None
                    and ray_clear_to_point(ex, eye_pos(stance), aim)):
                if any(abs(step[1] - start[1]) > 2 for step in cells):
                    card_hit("C-979", "确认射界与退路后采用高差超过原两格限制的标靶走廊")
                return _waypoints(cells)
    return None


def _prepare_lane(ex, state, *, allow_place):
    status = _site_state(ex, state)
    origin = status["pos"]
    observed = scan_blocks(ex, state, _TARGET, radius=_SCAN_RADIUS, limit=_LIMIT)
    if observed.get("ready") is False:
        raise Replan("世界区块加载尚未就绪（not_ready），暂无法扫描标靶射道")
    for block in observed["blocks"]:
        pos = tuple(block["pos"])
        aim = _face_center(origin, pos)
        if _range_ok(status, aim):
            if (retreat := _retreat(ex, origin, pos)) and verify_shot_lane(
                    ex, state, aim, retreat_pos=retreat, min_horizontal=_MIN_RANGE, max_distance=_MAX_RANGE
            )["status"] == "clear":
                return pos, [], False
        elif _horizontal(origin, aim) < _MIN_RANGE and (route := _walk_plan(ex, status, pos)):
            return pos, route, False
    if allow_place:
        for pos in _placement_sites(ex, state):
            if route := _walk_plan(ex, status, pos):
                return pos, route, True
    raise EnvBlocked("没有可复核的 30 格标靶射位与退路，请换一处有安全跑道的空旷区域",
                     missing_predicate="safe_bullseye_lane",
                     searched_volume="半径 40 格 6 个标靶候选及四向最多 34 格的安全走廊",
                     wake_on="chunk_moved")


def _follow_route(ex, state, route):
    for point in route:
        status = _site_state(ex, state)
        start, end = _cell(status["pos"]), _cell(point)
        if start == end:
            continue
        slope = start[1] != end[1]
        clear = _step_clear(ex, start, end) if slope else _retreat_clear(ex, status["pos"], point)
        if not clear:
            raise Replan("射位走廊与上次观察不一致，暂不继续后撤")
        reached = yield from move_local(ex, state, point, rng=0, max_distance=_STRIDE + 1, require_move=True)
        if _cell(reached["pos"]) != end:
            raise Replan("尚未到指定安全落脚格，请重新确认射位")
        if slope:
            card_hit("C-614", "沿已复核的单格高差走向标靶射位")


def _stop_active_draw(ex, weapon):
    """§3.1、§4.15：只在仍观测到本次武器正在使用时取消。"""
    try:
        using = ex.client.status().get("using_item")
    except ApiError:
        return
    if isinstance(using, dict) and bare(using.get("name")) == weapon:
        ex.stop()


def _shoot_center(ex, state, pos, weapon):
    start = _site_state(ex, state)
    hp, started, scope = state.hp, time.monotonic(), world_stamp(start)
    if _completed(ex, _ADVANCEMENT):
        return

    def check_safety(st):
        if world_stamp(st) != scope or _hp_critical(state, st) or state.hp < hp or state.last_hurt_at > started:
            card_hit("C-614", "标靶射位受伤、残血或世界变化，停止射击")
            raise Replan("标靶射击期间受伤、血量不足或世界变化")
        dist = (st.get("nearest_hostile") or {}).get("dist")
        if type(dist) in (int, float) and dist <= 12:
            card_hit("C-614", "标靶射位发现 12 格内近敌，停止射击")
            raise Replan("标靶射位出现近敌")

    for offset in (0.0, -0.15, 0.15, -0.3):
        st = _site_state(ex, state)
        check_safety(st)
        if bare(_observed_block(ex, pos).get("name")) != _TARGET:
            raise Replan("射位复核时标靶已变化")
        aim = _face_center(st["pos"], pos)
        aim[1] += offset
        retreat = _retreat(ex, st["pos"], pos)
        if not _range_ok(st, aim) or retreat is None:
            raise Replan("当前位置未确认是距离合格的安全射位")
        refresh_inventory(ex, state)
        if not state.count(weapon):
            raise Replan("标靶射位缺少本次使用的弓弩")
        if _crossbow_has_rockets(state, weapon):
            raise Replan("弩同时有烟花，不能确保发射箭矢")
        ammo = {name: state.count(name) for name in AMMO}
        kinds = sum(ammo[name] > 0 for name in ARROWS)
        if not kinds:
            break
        lane = verify_shot_lane(ex, state, aim, retreat_pos=retreat,
                                min_horizontal=_MIN_RANGE, max_distance=_MAX_RANGE)
        if lane["status"] != "clear":
            raise Replan(lane["reason"])
        check_safety(state.st)
        try:
            receipt = ex.shoot(pos=aim, weapon=weapon, charge_ms=1100, stop_on=("hurt", "death"))
            yield rec("shoot", receipt, weapon=weapon, pos=aim)
        finally:
            _stop_active_draw(ex, weapon)
        if receipt.get("fired") is not True:
            raise Replan("标靶射击没有确认发射")
        if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
            raise Replan("标靶射击被中断")
        # 射击回执不保证背包更新已到达；在同一飞行窗口内让两者收敛。
        time.sleep(1.5)
        refresh_inventory(ex, state)
        debit = {name: count - state.count(name) for name, count in ammo.items() if count != state.count(name)}
        spent = sum(debit.get(name, 0) for name in ARROWS)
        if spent not in (0, 1) or debit.get(ROCKET, 0) > 0:
            raise Replan("标靶射击实扣与所声明的单箭物资不一致")
        if kinds > 1:
            card_hit("C-614", "混合箭矢仍可射标靶，按总箭量对账")
        if offset:
            card_hit("C-614", "标靶进度未确认，微调瞄点后补射")
        yield rec("bullseye_shot_evidence", None, horizontal=lane["horizontal_dist"],
                  ammo_spent=debit, aim=receipt.get("aim"))
        if _completed(ex, _ADVANCEMENT):
            yield rec("bullseye_advancement_evidence", None, advancement_confirmed=True)
            return
        if spent != 1:
            raise Replan("标靶进度未确认，且没有观察到单箭实扣")
    raise Replan("标靶射击结束，进度未确认")


@register
class HitBullseye(Skill):
    name = "hit_bullseye"
    description = "复用或放置标靶，在远端射位微调补射并查进度"
    goal = "adventure:bullseye"
    verified = "live"

    @staticmethod
    def assisted_shot_plan(state, memo):
        include_target = not _reusable_target(state, state.st, memo)
        plans = _shooting_plans(state, include_target=include_target, allow_stick_supply=True)
        _, preferred = next(plans)
        if not preferred.missing:
            return preferred
        return next((plan for _, plan in plans if not plan.missing), preferred)

    @classmethod
    def blocked(cls, state):
        if _shooting_plan(state) is None:
            return _missing_weapon(state)
        return _missing_target(state) if _target_plan(state).missing else ""

    @classmethod
    def material_plan(cls, args, state) -> tuple[tuple[str, int, str], ...]:
        kit = _shooting_plan(state)
        if kit is None:
            return ()
        weapon, shooting = kit
        target = _target_plan(state)
        materials = shooting.consumed
        if not target.missing:
            materials += target.consumed
        elif not _reusable_target(state, state.snapshot(), memo_for(state)):
            return ()
        return tuple((item, count, "borrow" if item == weapon else mode) for item, count, mode in materials)

    def run(self, ex, state):
        if _completed(ex, _ADVANCEMENT):
            return
        if _ENABLE_TRAPDOOR_DROP:
            raise Replan("活板门落箭路线待实测，当前仅实现直接射击")
        state.invalidate_inventory()
        state.refresh_inventory(ex.client)
        kit = _shooting_plan(state)
        if kit is None:
            raise Replan(_missing_weapon(state))
        weapon, shooting = kit
        target = _target_plan(state)
        if target.missing:
            if reason := _missing_target(state):
                raise Replan(reason)
            if (yield from _withdraw_target(ex, state)):
                target = _target_plan(state)
        pos, route, place = _prepare_lane(ex, state, allow_place=not target.missing)
        yield from shooting.run(ex, state)
        if (any(item in ("stick", "crossbow") for item, _ in shooting.steps)
                or (state.count("crossbow") and state.count(ROCKET) and ("bow", 1) in shooting.steps)):
            card_hit("C-1227", "按完整靶心配方就地补木、合弩或改用新合的弓")
        if place:
            yield from target.run(ex, state)
            if ("hay_block", 1) in target.steps:
                card_hit("C-1374", "用随身九份小麦合成干草块后制作标靶")
        if shooting.steps or (place and target.steps):
            pos, route, place = _prepare_lane(ex, state, allow_place=bool(state.count(_TARGET)))
        if place:
            yield from _place_checked(ex, state, _TARGET, pos)
        yield from _follow_route(ex, state, route)
        yield from _shoot_center(ex, state, pos, weapon)
