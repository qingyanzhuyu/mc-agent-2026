"""Place, bind and move our persistent Overworld respawn bed (§4.2–4.4)."""
from __future__ import annotations

import math
from time import monotonic
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan
from .base import Skill, rec
from .bed_site import plan_open_bed_site, prepare_open_bed_site, require_open_bed_site
from .camp_plan import empty_slot_count
from .field import LocalMoveMiss, move_local
from .home_room import HomeWorkUnavailable, active_home, allow_home_work_fallback, check_home_work, pending_home_open
from .home_room_bed import home_bed_ready, use_home_bed
from .items import bare
from .mine_return import ensure_crafting_table_ready
from .nav import NavRouteBlocked, move_segmented
from .night_shelter import safe_for_night_work, shelter_at_stance
from .observations import observe_block
from .recipes import crafting_table_unavailable
from .registry import register
from .sightline import DIG_EYE_REACH, STATION_EYE_REACH, block_cell, can_reach_block, eye_to_block_dist, feet_pos, foot_center
from .surface_return import is_underground
from .survival import _fresh_inventory, _on_ground, _plank_plan, _stand_for
from .survival_camp import (
    _BEDS, _BED_FACING, _BED_SITE_RETRY_S, _bed_craft_blocker, _can_sleep_now, _craft_bed,
    _craft_planks_from_log, _forget_missing_bed, _held_bed, _place_bed, _record_bed_memo, _remembered_bed_cells,
    _village_bed_pair, _village_bed_rows, _wool_bed, bed_planks_available, sleep_skip_deferred,
)
from .voxel_cache import track_local_mutation, voxel_cache_for
from .workstations import temp_station
from .world_memo import memo_for


_WORK_RADIUS = 16
_SITE_RADIUS = 6
_RELOCATE_DISTANCE = 48
_LOCAL_MOVE_LIMIT = 16
_ROUTE_RETRY_S = 300.0
_STOP = ("hurt", "death")
_RELOCATING = WeakKeyDictionary()


def _safe(state, status):
    return (bare(status.get("dimension")) == "overworld" and _on_ground(status)
            and not status.get("dimension_changing") and (state.safety_intent or {}).get("severity") != "urgent"
            and not status.get("is_sleeping") and _can_sleep_now(status) is not None
            and not sleep_skip_deferred(state, status)
            and safe_for_night_work(state, status, clear_dist=12.0) and not _bed_craft_blocker(state, status))


def _work_points(memo):
    camp = memo.get_camp() or {}
    entry = (memo.get_mine_shaft() or {}).get("entry")
    return (entry, camp.get("mine_entry"), camp.get("pos"))


def _route_cooling(state, pos):
    return voxel_cache_for(state).is_unreachable(BindSpawnBed.name, pos)


def _work_point(state, memo, origin):
    pending = _resume_move(state)
    if pending is not None and not _route_cooling(state, pending):
        return pending
    points = [block_cell(pos) for pos in _work_points(memo) if pos is not None and not _route_cooling(state, pos)]
    nearest = min(points, key=lambda cell: math.dist(origin, foot_center(cell)), default=None)
    return nearest if nearest is not None and math.dist(origin, foot_center(nearest)) <= _WORK_RADIUS else None


def _resume_move(state):
    pending = _RELOCATING.get(state)
    return pending[1] if pending is not None and pending[0] == state.world_scope() else None


def _known_sites(memo, work, room):
    villages = _village_bed_rows(memo, include_unreachable=True)
    sites = []
    for pos in _remembered_bed_cells(memo):
        if room is not None and pos in (room.bed_foot, room.bed_head):
            continue
        if math.dist(work, pos) > _SITE_RADIUS:
            continue
        if memo.is_blocked(pos, dimension="overworld", category="station"):
            card_hit("C-995", "绑床派发忽略已阻塞的台账床位")
            continue
        if any(math.dist(pos, row.pos) <= 1 for row in villages):
            card_hit("C-995", "绑床派发忽略仅供借睡的村庄床位")
            continue
        sites.append(pos)
    return sites


def _read_pair(ex, state, memo, work, room):
    scope = state.world_scope()
    for pos in _known_sites(memo, work, room):
        block = observe_block(ex, pos, force=True)
        bed = bare(block.get("name"))
        other = _village_bed_pair(ex, pos, bed, block) if bed in _BEDS else None
        if state.world_scope() != scope:
            raise Replan("复核台账床位期间世界已变化")
        if other is not None:
            foot, head = (other, pos) if (block.get("properties") or {}).get("part") == "head" else (pos, other)
            return bed, foot, head
        if not _forget_missing_bed(memo, pos, bed):
            memo.mark_unreachable(pos, dimension="overworld", category="station",
                                  error_code="spawn_bed_unavailable", cooldown_s=_BED_SITE_RETRY_S)
            card_hit("C-995", "床体或可用性未确认，保留台账并短暂避让")
    return None


def _bed_names(ex, foot, head):
    return tuple(bare(observe_block(ex, cell, force=True).get("name")) for cell in (foot, head))


def _owned_pair(ex, foot, head, bed):
    dx, dz = head[0] - foot[0], head[2] - foot[2]
    for cell, part in ((foot, "foot"), (head, "head")):
        block = observe_block(ex, cell, force=True)
        props = block.get("properties") or {}
        if (bare(block.get("name")) != bed or props.get("part") != part
                or _BED_FACING.get(props.get("facing")) != (dx, dz)
                or props.get("occupied") in (True, "true")):
            return False
    return True


def _check_receipt(receipt):
    if receipt.get("dimension_changed") or receipt.get("interrupted_by") or receipt.get("stop_reason") == "interrupted":
        raise Replan("重生床作业受伤、切维或被抢占")


def _craftable_bed(state):
    bed = _wool_bed(state)
    return bed if bed is not None and bed_planks_available(state) >= 3 else None


@register
class BindSpawnBed(Skill):
    name = "bind_spawn_bed"
    goal = "goal:bind_spawn_bed"
    description = "有床或足够床料时在安全工作点安放并设置重生点"
    cooldown_s = 60.0

    @classmethod
    def blocked(cls, state):
        st = state.snapshot()
        room = active_home(state, st)
        if room is not None and room.contains(st["pos"]):
            if state.inventory_dirty:
                return "先同步背包"
            if reason := cls._home_blocker(state, st, room):
                return reason
            try:
                check_home_work(state, st)
            except HomeWorkUnavailable as exc:
                if pending_home_open(state, room):
                    return str(exc)
                return str(exc) if cls._field_blocker(state, st, room) else ""
            except Replan as exc:
                return str(exc)
            else:
                return ""
        return cls._field_blocker(state, st, room)

    @staticmethod
    def _home_blocker(state, st, room):
        if sleep_skip_deferred(state, st) or _can_sleep_now(st) is not False:
            return "入夜后由睡眠技能绑定室内床"
        if (bound := memo_for(state).get_respawn_bed()) and bound["pos"] == room.bed_head:
            return "已绑定自家室内床"
        return "" if home_bed_ready(state, room) else "室内据点缺床或同色床料"

    @staticmethod
    def _field_blocker(state, st, room):
        if (not _safe(state, st) or state.inventory_dirty or state.is_in_sealed_shelter()
                or shelter_at_stance(state, st) is not None):
            return "需要安全干地的主世界站位和已确认背包"
        try:
            origin = feet_pos(st)
        except Replan:
            return "缺少站位"
        memo = memo_for(state)
        underground = is_underground(state)
        work = block_cell(origin) if underground else _work_point(state, memo, origin)
        old = memo.get_respawn_bed()
        if old is not None:
            if room is not None and old["pos"] == room.bed_head:
                return "保留已绑定的室内据点固定床"
            if underground:
                return "不从已绑定床搬入矿道"
            if work is None or math.dist(work, old["pos"]) <= _RELOCATE_DISTANCE:
                return "工作点仍在已绑定床附近"
        if _held_bed(state) or _craftable_bed(state):
            return ""
        if _known_sites(memo, work or block_cell(origin), room):
            return ""
        if old is not None:
            if _route_cooling(state, old["foot"]):
                return "旧重生床路线暂不可达，保留原绑定"
            if empty_slot_count(state) == 0:
                return "没有空间拾取旧床"
            return ""
        return "缺床或可就地加工的同色床料"

    def run(self, ex, state):
        scope, epoch = state.world_scope(), ex._preempt_epoch
        st = state.refresh_status(ex.client, max_age_s=0)
        _fresh_inventory(ex, state)
        if state.world_scope() != scope or ex._preempt_epoch != epoch:
            raise Replan("重生床作业被抢占或会话已变化")
        room = active_home(state, st)
        home_failure = None
        if room is not None:
            if room.contains(st["pos"]):
                if reason := self._home_blocker(state, st, room):
                    raise Replan(reason)
                try:
                    yield from use_home_bed(ex, state, room, sleep=False)
                except HomeWorkUnavailable as exc:
                    allow_home_work_fallback(ex, state, room, exc)
                    st = state.snapshot()
                    home_failure = exc
                else:
                    return
            else:
                card_hit("C-1337", "不在室内据点，继续核验现场重生床")
        memo = memo_for(state)

        def check(st):
            if (state.world_scope() != scope or ex._preempt_epoch != epoch
                    or state.is_in_sealed_shelter() or shelter_at_stance(state, st) is not None or not _safe(state, st)):
                raise Replan("重生床作业需要同一次生命内的主世界安全站位")

        def status():
            st = state.refresh_status(ex.client, max_age_s=0)
            check(st)
            return st

        def clear(stand):
            return not _route_cooling(state, stand)

        def walk(st, stand, *, anchor=None, rng=0):
            check(st)
            try:
                if math.dist(st["pos"], stand) > _LOCAL_MOVE_LIMIT:
                    card_hit("C-1344", "超过 16 格的重生床路线使用有界分段移动（C-1293）")
                    after = yield from move_segmented(
                        ex, state, stand, rng=0, max_hops=24, deadline=monotonic() + 35, shore_on_wet=False,
                    )
                else:
                    after = yield from move_local(ex, state, stand, rng=rng, max_distance=_LOCAL_MOVE_LIMIT,
                                                  retries=0, check_start=check, stop_on=_STOP)
            except (LocalMoveMiss, NavRouteBlocked):
                if state.world_scope() == scope:
                    cache = voxel_cache_for(state)
                    cache.mark_unreachable(self.name, stand, ttl_s=_ROUTE_RETRY_S)
                    if anchor is not None and block_cell(stand) != anchor:
                        cache.mark_unreachable(self.name, anchor, ttl_s=_ROUTE_RETRY_S)
                    card_hit("C-1286", "重生床作业移动失败，短暂冷却落脚格及关联目标")
                raise
            check(after)
            return after

        def untrack_old_stations(foot, head):
            memo.remove_station("bed", foot, exact=True)
            memo.remove_station("bed", head, exact=True)

        def forget_old(foot, head):
            memo.clear_respawn_bed()
            untrack_old_stations(foot, head)
            _RELOCATING[state] = scope, work, False

        if reason := self._field_blocker(state, st, room):
            if home_failure is not None:
                raise home_failure
            raise Replan(reason)
        work = block_cell(st["pos"])
        underground = is_underground(state)
        if not underground:
            work = _work_point(state, memo, feet_pos(st)) or work
        old = memo.get_respawn_bed()
        moved = bool(_resume_move(state) is not None and _RELOCATING[state][2])
        if math.dist(feet_pos(st), foot_center(work)) > 3.5:
            stand = _stand_for(ex, st, target=foot_center(work), clear=clear,
                               max_distance=math.dist(st["pos"], work) + 3)
            if stand is None:
                raise Replan("工作点旁未确认安全落脚点")
            st = yield from walk(st, stand, anchor=work, rng=0.5)

        def placement(st):
            return plan_open_bed_site(
                ex, state, st, headroom=2,
                accepts=lambda f, h: (max(math.dist(work, f), math.dist(work, h)) <= _SITE_RADIUS
                                      and (room is None or not (room.contains(f) or room.contains(h)))),
            )

        pair = _read_pair(ex, state, memo, work, room)
        replacing = old is not None and bool(pair or _held_bed(state) or _craftable_bed(state))
        if old is not None and not replacing:
            if _route_cooling(state, old["foot"]) or empty_slot_count(state) == 0:
                raise Replan("无可用新床、旧床路线暂不可达或无法拾取旧床")
            # Finish and verify the new site while the original spawn point still works.
            yield from prepare_open_bed_site(ex, state, placement(st), check=check, headroom=2)
            st = status()
            landing = tuple(st["pos"])
            bed, foot, head = old["bed"], old["foot"], old["pos"]
            stand = _stand_for(ex, st, block_pos=foot, clear=clear, max_distance=math.dist(st["pos"], foot) + 3)
            if stand is None:
                raise Replan("旧重生床旁未确认安全落脚点")
            st = yield from walk(st, stand, anchor=foot, rng=0.5)
            names = _bed_names(ex, foot, head)
            if names == (bed, bed):
                if not _owned_pair(ex, foot, head, bed):
                    raise Replan("旧床朝向或占用状态不符，不拆现有床")
                if not can_reach_block(ex, st, foot, reach=DIG_EYE_REACH):
                    raise Replan("旧重生床不可安全触达")
                _fresh_inventory(ex, state)
                if empty_slot_count(state) == 0:
                    raise Replan("没有空间拾取旧重生床")
                before = state.count(bed)
                with track_local_mutation(ex, state, foot, dimension="overworld"):
                    receipt = ex.dig(list(foot), collect=True, stop_on=_STOP, retries=0, allow_respawn_bed=True)
                try:
                    gone = _bed_names(ex, foot, head)
                    if all(gone) and bed not in gone:
                        forget_old(foot, head)
                    _check_receipt(receipt)
                    status()
                    _fresh_inventory(ex, state)
                    if memo.get_respawn_bed() is not None or state.count(bed) != before + 1:
                        raise Replan("拆旧床后未确认两格解除绑定且背包增加一张床")
                    _RELOCATING[state] = scope, work, bed
                    moved = True
                finally:
                    yield rec("dig", receipt, pos=list(foot), reason="relocate_respawn_bed")
            elif all(names):
                forget_old(foot, head)
            else:
                raise Replan("旧重生床两格未加载，保留原记录")
            st = yield from walk(st, landing, anchor=work)
            if not moved:
                pair = _read_pair(ex, state, memo, work, room)

        if pair is None:
            crafted = False
            work_stance = None
            bed = _RELOCATING[state][2] if moved else None
            if not bed:
                bed = _held_bed(state)
            if bed is None:
                if (bed := _craftable_bed(state)) is None:
                    card_hit("C-995", "复核无可用床且床料不足，绑床短暂挂起而不尝试自制")
                    raise EnvBlocked("未找到可用重生床且床料不足，暂缓绑床",
                                     missing_predicate="spawn_bed_or_materials",
                                     searched_volume="工作点附近的台账床位与背包",
                                     wake_on="cooldown", retry_after_s=_BED_SITE_RETRY_S)
                placement(st)
                if replacing:
                    work_stance = tuple(st["pos"])

                def craft_here(table):
                    status()
                    if not _plank_plan(state, 3):
                        yield from _craft_planks_from_log(ex, state)
                        status()
                    yield from _craft_bed(ex, state, bed, table, shelter_only=False, check_request=status)

                if room is not None:
                    card_hit("C-1337", "现场合成重生床不回室内工作台")
                    yield from temp_station(
                        ex, state, st, work=craft_here, check=status, reserve_planks=3, use_home=False,
                    )
                else:
                    table = yield from ensure_crafting_table_ready(ex, state, reserve_planks=3, local_only=True,
                                                                  check_local_setup=check)
                    if table is None:
                        raise crafting_table_unavailable()
                    yield from craft_here(table)
                crafted = state.count(bed) > 0
            st = status()
            if work_stance is not None and math.dist(st["pos"], work_stance) > 0.5:
                st = yield from walk(st, work_stance, anchor=work, rng=0.5)
            site = yield from prepare_open_bed_site(ex, state, placement(st), check=check, headroom=2)
            foot, head = site.pair
            _fresh_inventory(ex, state)
            before = state.count(bed)

            def verify_site(st, _foot, _head):
                check(st)
                require_open_bed_site(ex, state, st, site, headroom=2)

            def confirmed(_pos, _block):
                if _bed_names(ex, foot, head) != (bed, bed):
                    raise Replan("未确认预定床脚和床头同时落地")
                _record_bed_memo(state, foot, bed)
                _fresh_inventory(ex, state)
                if state.count(bed) != before - 1:
                    raise Replan("放床后未确认消耗一张床")
                if crafted:
                    card_hit("C-800", "有床料即合床放在营地或井口")

            yield from _place_bed(ex, state, bed, foot, head, check_site=verify_site, on_confirmed=confirmed)
        else:
            bed, foot, head = pair

        st = status()
        max_distance = 24 if eye_to_block_dist(st, foot) > 4 else 16
        click, other = foot, head
        stand = _stand_for(ex, st, reach=STATION_EYE_REACH, clear=clear, block_pos=click, max_distance=max_distance)
        if stand is None:
            click, other = head, foot
            stand = _stand_for(ex, st, reach=STATION_EYE_REACH, clear=clear, block_pos=click, max_distance=max_distance)
        if stand is None:
            raise Replan("重生床旁未确认安全交互站位")
        if stand != tuple(st["pos"]):
            if math.dist(st["pos"], stand) > _LOCAL_MOVE_LIMIT:
                card_hit("C-944", "走向 16 至 24 格内已核验的重生床交互站位")
            yield from walk(st, stand)
            st = status()
        block = observe_block(ex, click, force=True)
        if (_village_bed_pair(ex, click, bed, block) != other
                or not can_reach_block(ex, st, click, reach=STATION_EYE_REACH)):
            raise Replan("点床前未确认两格床体、承重、净空或视线")
        if click == head:
            card_hit("C-944", "床脚无安全站位，改从核验的站位点床头")
        receipt = ex.interact(pos=list(click), stop_on=_STOP)
        try:
            _check_receipt(receipt)
            after = state.refresh_status(ex.client, max_age_s=0)
            day_click = (_can_sleep_now(st) is False and receipt.get("slept") is False
                         and receipt.get("daytime") is True and receipt.get("interacted") is not False)
            obstructed = receipt.get("obstructed") or any(
                "obstruct" in str(receipt.get(k, "")).lower() for k in ("reason", "code", "message", "error")
            )
            if (state.world_scope() != scope or not after.get("alive") or not after.get("ready")
                    or obstructed or not (day_click or receipt.get("slept") is True)
                    or _bed_names(ex, foot, head) != (bed, bed)):
                raise Replan("点床未确认重生点绑定，检查床位是否受阻")
            memo.set_respawn_bed(head, foot, bed)
            if replacing:
                untrack_old_stations(old["foot"], old["pos"])
                # Re-evaluate the camp bed after removing its old station reference.
                _record_bed_memo(state, foot, bed)
                card_hit("C-1344", "在工作点确认并重绑新床后注销旧床位（C-1293）")
            if underground:
                card_hit("C-1234", "在干燥矿道侧位确认两格重生床并完成绑定")
            elif memo.get_camp() is None and (memo.get_mine_shaft() or {}).get("entry") is None:
                memo.set_camp(work, bed=foot)
            _RELOCATING.pop(state, None)
            if day_click:
                card_hit("C-800", "白天点床绑定重生点")
            if moved:
                card_hit("C-800", "工作点搬远后拆床重放重绑")
        finally:
            yield rec("interact", receipt, pos=list(click), reason="bind_respawn_bed")
