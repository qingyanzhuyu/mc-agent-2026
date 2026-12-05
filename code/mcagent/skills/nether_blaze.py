"""Blaze-specific cover, stationary engagement and loss limit; no entity pursuit."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan
from .base import failure, rec
from .combat_control import check_interrupted, check_preempted, entity_dead
from .combat_eval import _look_at_mob
from .combat_materials import AMMO, ARROWS, carried_sword
from .encounter import _retreat_clear, _set_shield_guard, verify_shot_lane
from .field import _drop_name, _grounded, _observed_block, _standable_cell, collect_drops, move_local, place_block, scan_entities
from .items import AIR, SOLID_SUPPORT, bare, best_axe
from .nether_gold import in_nether, level_lane_clear, wearing_gold_armor
from .nether_site import CARDINAL, SOLID, _center
from .night_shelter import _pick_edible_food
from .recipes import EMERGENCY_HEAL_FOODS
from .sightline import STATION_EYE_REACH, block_cell, can_reach_block, eye_pos, ray_clear_to_point, voxel_line_cells

MIN_BLAZE_HP = 12.0
_STOP = ("hurt", "death")
_COVER_MATERIALS = ("cobblestone", "netherrack")
_WALL = SOLID | SOLID_SUPPORT
_PEEK_PAUSE_S = 0.65
# 刷怪笼同框的第 2~3 只烈焰人只有贴身才必须撤退；4m 外或已被掩体挡住时继续卡位。
_SIBLING_BLAZE_M = 4.0
# 没有侧掩体时的定点射击要求 6m 内没有别的威胁，且任意敌怪贴身 3.5m 一律先撤。
_HOSTILE_CLEAR_M = 6.0
_MELEE_PANIC_M = 3.5
_OPEN_FIRE_ROUNDS = 4


def _aim(target, height=0.5):
    x, y, z = target["pos"]
    return x, y + height, z


def _block_name(ex, cell):
    return bare(_observed_block(ex, cell, force=True).get("name"))


@dataclass(frozen=True, slots=True)
class BlazeCover:
    peek: tuple[int, int, int]
    hide: tuple[int, int, int]
    wall: tuple[tuple[int, int, int], tuple[int, int, int]]

    def screens(self, target):
        x, y, z = _center(self.hide)
        return all(any(c in self.wall for c in voxel_line_cells((x, y + h, z), _aim(target, 1.0)))
                   for h in (0.65, 1.62))


def _cover_site(ex, state, st, target):
    x, y, z = peek = block_cell(st["pos"])
    tx, _, tz = target["pos"]
    facing = sorted(CARDINAL, key=lambda d: d[0] * (x + .5 - tx) + d[1] * (z + .5 - tz))
    materials = tuple(item for item in _COVER_MATERIALS for _ in range(min(2, state.count(item))))
    best = None
    for dx, dz in facing[:2]:
        for side in (1, -1):
            hx, hz = x - side * dz, z + side * dx
            hide = hx, y, hz
            wall = ((hx + dx, y, hz + dz), (hx + dx, y + 1, hz + dz))
            cover = BlazeCover(peek, hide, wall)
            if not cover.screens(target) or not _retreat_clear(ex, st["pos"], _center(hide)):
                continue
            names = tuple(_block_name(ex, cell) for cell in wall)
            if all(name in _WALL for name in names):
                return cover, ()
            missing = tuple(cell for cell, name in zip(wall, names) if name in AIR)
            if (not missing or any(name not in AIR and name not in _WALL for name in names)
                    or _block_name(ex, (wall[0][0], y - 1, wall[0][2])) not in _WALL
                    or any(not can_reach_block(ex, st, cell, reach=STATION_EYE_REACH) for cell in missing)):
                continue
            if len(materials) >= len(missing) and (best is None or len(missing) < len(best[1])):
                best = cover, tuple(zip(missing, materials))
    return best


class BlazeEncounter:
    def __init__(self, ex, state, *, shield_guard, radius):
        self.ex, self.state = ex, state
        self.scope, self.epoch = (state.world_scope(), state.connection_epoch), ex._preempt_epoch
        self.shield_guard = shield_guard
        self.raised = False
        self.radius = radius

    def status(self, st=None, *, recovering=False):
        ex, state = self.ex, self.state
        st = state.refresh_status(ex.client, max_age_s=0) if st is None else st
        check_preempted(ex, state, self.epoch)
        # Residual burning is not contact fire. Keep the normal support proof for the short retreat.
        footing = {**st, "on_fire": False} if recovering and st.get("on_fire") else st
        if ((state.world_scope(), state.connection_epoch) != self.scope or not in_nether(st) or not state.ready
                or st.get("alive") is False or st.get("in_lava") or state.has_contact_fire(st)
                or not _grounded(ex, footing)):
            raise Replan("烈焰人猎杀未确认同一生命的干燥安全站位")
        if not recovering and (state.hp < MIN_BLAZE_HP or st.get("on_fire")):
            raise Replan("烈焰人猎杀血量低于 12 或着火，停止交战")
        return st

    def guard(self, target):
        if self.shield_guard and self.state.count("shield"):
            _look_at_mob(self.ex, target)
            if not self.raised:
                self.raised = _set_shield_guard(self.ex, self.state, True)
                if self.raised:
                    card_hit("C-1362", "面向烈焰人举盾后才接近或布置掩体")

    def lower_shield(self):
        if self.raised:
            _set_shield_guard(self.ex, self.state, False)
            self.raised = False

    def move(self, dest, *, recovering=False, max_distance=2):
        ex, state = self.ex, self.state

        def check_start(st):
            self.status(st, recovering=recovering)
            if not level_lane_clear(ex, st, dest):
                raise Replan("烈焰人卡位的干燥实底路线已失效")

        st = self.status(recovering=recovering)
        if recovering and st.get("on_fire"):
            # move_local normally rejects a burning arrival; here the fire must expire under cover.
            if not _retreat_clear(ex, st["pos"], dest, max_distance=max_distance):
                raise Replan("着火时未确认同层短退路")
            receipt = ex.move_to(pos=dest, rng=0, timeout=2, retries=0, stop_on=("death",))
            yield rec("move_to", receipt, pos=dest)
            check_interrupted(receipt)
            st = self.status(recovering=True)
        else:
            st = yield from move_local(ex, state, dest, rng=0, max_distance=max_distance,
                                       retries=0, stop_on=("death",) if recovering else _STOP, check_start=check_start)
        if block_cell(st["pos"]) != block_cell(dest):
            raise Replan("未到达烈焰人卡位的指定格")
        return self.status(st, recovering=recovering)

    def observe(self, target_id=None, cover=None, *, clear_radius=None):
        ex, state = self.ex, self.state
        scan = scan_entities(ex, state, ("blaze", "hostile"), radius=max(12, self.radius))
        if not scan["ready"]:
            raise Replan("烈焰人实体观测期间世界未就绪")
        st = self.status()
        target = None
        for entity in scan["entities"]:
            if entity_dead(entity):
                continue
            name = bare(entity.get("name"))
            if name == "blaze" and entity["id"] == target_id:
                target = entity
                continue
            dist = math.dist(st["pos"], entity["pos"])
            screened = cover is not None and cover.screens(entity)
            if name == "blaze":
                if dist <= _MELEE_PANIC_M:
                    raise Replan("其他烈焰人已贴身，停止烈焰人卡位")
                if dist <= _SIBLING_BLAZE_M and not screened:
                    raise Replan("近场其他烈焰人贴身，停止烈焰人卡位")
                if clear_radius is not None and dist <= clear_radius:
                    raise Replan("近场其他烈焰人挡住无掩体点射，停止烈焰人卡位")
                if dist <= 8.0:  # 旧逻辑 8m 内一律中止；标记只落在这段被新容忍规则放行的窗口。
                    card_hit("C-1414", "刷怪笼同框的第 2~3 只烈焰人不打断卡位交战")
                continue
            if (entity.get("type") != "hostile" or name in ("enderman", "zombified_piglin")
                    or (name == "piglin" and wearing_gold_armor(state))):
                continue
            if dist <= _MELEE_PANIC_M:
                raise Replan("近战敌怪已贴身，停止烈焰人卡位")
            if dist <= _HOSTILE_CLEAR_M:
                if not screened:
                    raise Replan("近场有其他敌怪，停止烈焰人卡位")
                card_hit("C-1414", "被已核验掩体遮挡的 6m 内敌怪不打断卡位交战")
        return st, target

    def open_fire_retreat(self, st, target):
        """窄桥/没有侧掩体材料时，只有同层退路和到烈焰人的直线都成立才允许原地举盾点射。"""
        ex, state = self.ex, self.state
        x, y, z = block_cell(st["pos"])
        tx, _, tz = target["pos"]
        bx, bz = max(CARDINAL, key=lambda d: d[0] * (x + .5 - tx) + d[1] * (z + .5 - tz))
        retreat = _center((x + bx, y, z + bz))
        if not _retreat_clear(ex, st["pos"], retreat, max_distance=2):
            return None
        lane = verify_shot_lane(ex, state, _aim(target), retreat_pos=retreat,
                                max_distance=min(self.radius, 32))
        return retreat if lane["status"] == "clear" else None

    def open_fire(self, retreat, target_id):
        """没有侧掩体时的定点对射：举盾、露头一箭、立刻重新举盾并复核血量/着火，最多 4 轮。"""
        ex, state = self.ex, self.state
        shot_range = min(self.radius, 32)
        for _ in range(_OPEN_FIRE_ROUNDS):
            _, fresh = self.observe(target_id, clear_radius=_HOSTILE_CLEAR_M)
            if fresh is None:
                return
            weapon = self.weapon()
            if not weapon:
                raise Replan("无掩体点射时已无可用弓弩或弹药")
            if verify_shot_lane(ex, state, _aim(fresh), retreat_pos=retreat,
                                max_distance=shot_range)["status"] != "clear":
                raise Replan("无掩体点射的射界或同层退路已失效")
            self.guard(fresh)
            self.lower_shield()  # 弓弩和盾牌不能共用同一个物品使用动作。
            card_hit("C-1414", "窄桥缺侧掩体时举盾后定点远程点射烈焰人")
            receipt = ex.shoot(entity_id=target_id, weapon=weapon, stop_on=_STOP)
            yield rec("shoot", receipt, entity_id=target_id, weapon=weapon, tactic="blaze_open_fire")
            check_interrupted(receipt)
            if receipt.get("fired") is not True:
                raise Replan("烈焰人无掩体点射未确认发射")
            self.guard(fresh)  # 射击落地立刻重新举盾，再复核血量/着火。
            self.status()
            _, fresh = self.observe(target_id, clear_radius=_HOSTILE_CLEAR_M)
            if fresh is None:
                return
            state.refresh_inventory(ex.client)
            time.sleep(_PEEK_PAUSE_S)
        raise Replan("烈焰人无掩体点射轮次用尽，停止追击")

    def recover(self, cover, target, st):
        ex, state = self.ex, self.state
        if (cover is None or not cover.screens(target)
                or not all(_block_name(ex, c) in _WALL for c in cover.wall)):
            return  # No verified cover; leave recovery to Safety instead of making up a retreat.
        if block_cell(st["pos"]) != cover.hide:
            self.guard(target)
            st = yield from self.move(_center(cover.hide), recovering=True)
        card_hit("C-1362", "残血或着火退入已核验掩体，不再出击")
        state.refresh_inventory(ex.client)
        for item in EMERGENCY_HEAL_FOODS:
            if state.count(item):
                self.lower_shield()
                yield rec("use_item", ex.use_item(item, stop_on=("death",)), item=item)
                return
        # Water cannot douse the player in the Nether. Wait out residual fire from cover.
        for _ in range(20):
            if not st.get("on_fire") or state.hp <= state.config.hp_crit:
                break
            yield rec("wait_for_fire")
            time.sleep(.35)
            st = self.status(recovering=True)
            if block_cell(st["pos"]) != cover.hide or not all(_block_name(ex, c) in _WALL for c in cover.wall):
                break
        if (not st.get("on_fire") and block_cell(st["pos"]) == cover.hide
                and st.get("food", 20) < 20 and (food := _pick_edible_food(state))):
            self.lower_shield()
            yield rec("use_item", ex.use_item(food, stop_on=_STOP), item=food)

    def fight(self, target):
        ex, state = self.ex, self.state
        cover = None
        target_id = target["id"]
        st = self.status()
        try:
            st, fresh = self.observe(target_id)
            if fresh is None:
                return
            target = fresh
            self.guard(target)
            px, py, pz = st["pos"]
            dx, dz = target["pos"][0] - px, target["pos"][2] - pz
            horizontal = math.hypot(dx, dz)
            if horizontal > 10:
                step = min(8, horizontal - 8)
                dest = _center(block_cell((px + step * dx / horizontal, py, pz + step * dz / horizontal)))
                if self.raised and level_lane_clear(ex, st, dest):
                    st = yield from self.move(dest, max_distance=9)
            st, fresh = self.observe(target_id)
            if fresh is None:
                return
            target = fresh
            site = _cover_site(ex, state, st, target)
            if site is None and self.raised and math.dist(st["pos"], target["pos"]) < 2:
                # Adjacent targets can see around a single column's corner. Back off one dry cell.
                x, y, z = block_cell(st["pos"])
                tx, _, tz = target["pos"]
                bx, bz = max(CARDINAL, key=lambda d: d[0] * (x + .5 - tx) + d[1] * (z + .5 - tz))
                dest = _center((x + bx, y, z + bz))
                if _retreat_clear(ex, st["pos"], dest, max_distance=2):
                    card_hit("C-1362", "贴身烈焰人能绕射墙角，举盾先退一格再选掩体")
                    yield from self.move(dest)
                    st, fresh = self.observe(target_id)
                    if fresh is None:
                        return
                    target = fresh
                    site = _cover_site(ex, state, st, target)
            if site is None and self.weapon():
                # 窄桥或没有侧墙材料：按「6m 内无其他敌怪」重新观测一次，能确认射界时改走定点对射。
                st, fresh = self.observe(target_id, clear_radius=_HOSTILE_CLEAR_M)
                if fresh is None:
                    return
                target = fresh
                retreat = self.open_fire_retreat(st, target)
                if retreat is not None:
                    card_hit("C-1414", "窄桥缺侧掩体时举盾定点远程点射兜底，不再直接放弃交战")
                    yield from self.open_fire(retreat, target_id)
                    return
            if site is None:
                raise EnvBlocked("没有可屏蔽烈焰人火球的侧掩体和干燥退路", missing_predicate="blaze_cover",
                                 searched_volume="当前射击格的两侧和前角", wake_on="cell_or_inventory_changed")
            cover, missing = site
            for cell, material in missing:
                def check_placement(status):
                    self.status(status)
                    if block_cell(status["pos"]) != cover.peek or not can_reach_block(ex, status, cell, reach=STATION_EYE_REACH):
                        raise Replan("烈焰人掩体放置站位已变化")

                yield from place_block(ex, state, material, cell, check_status=check_placement)
            if missing:
                card_hit("C-1362", "确认放置烈焰人侧掩体，保留射击格和侧退路")

            shot_range = min(self.radius, 32)
            for _ in range(8):
                st, fresh = self.observe(target_id, cover=cover)
                if fresh is None:
                    return
                target = fresh
                if not cover.screens(target) or not all(_block_name(ex, c) in _WALL for c in cover.wall):
                    raise Replan("烈焰人绕出掩体遮蔽方向或掩体已损坏")
                self.guard(target)
                weapon = self.weapon()
                melee_ready = carried_sword(state) or best_axe(state)
                if block_cell(st["pos"]) == cover.hide:
                    peek_eye = eye_pos({**st, "pos": _center(cover.peek)})
                    aim = _aim(target)
                    can_shoot = (weapon and math.dist(peek_eye, aim) <= shot_range
                                 and ray_clear_to_point(ex, peek_eye, aim))
                    if can_shoot or (melee_ready and self.melee_aim(peek_eye, target)):
                        st = yield from self.move(_center(cover.peek))
                        st, fresh = self.observe(target_id, cover=cover)
                        if fresh is None:
                            return
                        target = fresh
                    else:
                        yield rec("wait_blaze_in_cover")
                        time.sleep(_PEEK_PAUSE_S)
                        continue
                if (block_cell(st["pos"]) != cover.peek or not cover.screens(target)
                        or not _retreat_clear(ex, st["pos"], _center(cover.hide))):
                    raise Replan("烈焰人射击格、遮蔽方向或短退路已不安全")
                if weapon and verify_shot_lane(ex, state, _aim(target), retreat_pos=_center(cover.hide),
                                               max_distance=shot_range)["status"] == "clear":
                    self.status()
                    self.lower_shield()  # Bow/crossbow and shield cannot use the same item-use action.
                    card_hit("C-1362", "从可侧退的掩体缝优先远程射击烈焰人")
                    receipt = ex.shoot(entity_id=target_id, weapon=weapon, stop_on=_STOP)
                    yield rec("shoot", receipt, entity_id=target_id, weapon=weapon)
                    check_interrupted(receipt)
                    if receipt.get("fired") is not True:
                        raise Replan("烈焰人远程射击未确认发射")
                    _, fresh = self.observe(target_id, cover=cover)
                    if fresh is None:
                        return
                    target = fresh
                elif melee_ready and self.melee_aim(eye_pos(st), target):
                    self.status()
                    self.lower_shield()
                    card_hit("C-1362", "烈焰人进入卡位缝的近战眼距，定点出手不追击")
                    receipt = ex.attack(target_id, timeout_ms=800, max_hits=1, chase=False, stop_on=_STOP)
                    yield rec("attack", receipt, entity_id=target_id, tactic="blaze_cover")
                    check_interrupted(receipt)
                    self.status()
                    if receipt.get("killed"):
                        return
                self.status()
                self.guard(target)
                if block_cell(state.st["pos"]) != cover.hide:
                    yield from self.move(_center(cover.hide))
                time.sleep(_PEEK_PAUSE_S)
                state.refresh_inventory(ex.client)
            raise Replan("烈焰人未进入有效射界或卡位交战次数用尽，停止追击")
        except Replan as exc:
            st = self.status(recovering=True)
            if state.hp < MIN_BLAZE_HP or st.get("on_fire"):
                # An interrupted blocking action may raise before emitting its normal receipt.
                yield rec("blaze_disengage", error_code=failure(exc)[0])
                st = self.status(recovering=True)
                yield from self.recover(cover, target, st)
            raise
        finally:
            if ex._preempt_epoch == self.epoch and (state.world_scope(), state.connection_epoch) == self.scope:
                self.lower_shield()

    def weapon(self):
        state = self.state
        if state.count("bow") and any(state.count(item) for item in ARROWS):
            return "bow"
        if state.count("crossbow") and any(state.count(item) for item in AMMO):
            return "crossbow"
        return None

    def melee_aim(self, eye, target):
        return any(math.dist(eye, aim) <= 3 and ray_clear_to_point(self.ex, eye, aim)
                   for aim in (_aim(target), _aim(target, 0.8)))

    def collect(self, *, radius):
        ex, state = self.ex, self.state
        scan = scan_entities(ex, state, "item", radius=radius)
        if not any(_drop_name(item) == "blaze_rod" for item in scan["entities"]):
            return
        st, _ = self.observe()  # No nearby enemies before leaving cover to pick up a drop.
        candidates = [item for item in scan["entities"] if _drop_name(item) == "blaze_rod"
                      and _standable_cell(ex, item["pos"]) and level_lane_clear(ex, st, _center(block_cell(item["pos"])))]
        if candidates:
            def walk(pos):
                yield from self.move(_center(block_cell(pos)), max_distance=radius + 1)

            yield from collect_drops(ex, state, "blaze_rod", radius=radius, observed=candidates, walk_to_drop=walk)
