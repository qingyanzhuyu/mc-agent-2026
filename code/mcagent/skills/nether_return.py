"""Return through an observed Nether portal; never navigate to a scaled coordinate."""
from __future__ import annotations

from collections import deque
from math import dist
from time import monotonic, sleep

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import Replan
from . import nav, nether_open
from .base import Skill, rec
from .camp_plan import EDIBLE_FOODS, compute_withdraw_plan, empty_slot_count, restart_kit_for
from .field import scan_blocks
from .interaction import use_item_on
from .items import AIR, STONE_OR_BETTER_PICKS, bare, best_pickaxe, stack_remaining_durability
from .nether_cast import dry_bank_routes
from .nether_debris import retrace_debris_exit
from .nether_portal import _entry_options
from .nether_site import (
    PORTAL, _cell, _center, _dimension, _grounded_status, _hazard, _name, _neighbors, _pos,
    _standable, _standing, _step_head, _walk, portal_igniter,
)
from .observations import observe_block
from .registry import register
from .sightline import eye_to_block_dist
from .survival_food import inventory_food_restore
from .survey import _REQUIRED_DIM, _nether_tunnel_step
from .voxel_cache import voxel_cache_for
from .world_memo import memo_for

_SCAN_RADIUS = 32
_MAX_HOPS = 16
_HOP_STEPS = 10
_POLL_COUNT = 24
_HAZARD_WINDOW_S = 60.0
_STEP_OUT_HOPS = 2
_NETHER_KEYS = ("the_nether", "nether")
_OVERWORLD_STEPS = frozenset({
    "enchant_item", "trade_villager", "cure_zombie_villager", "brew_potion", "enter_the_end",
    "overworld_expedition", "mine_diamond", "gather_wood",
})


def _known_portal(state):
    memo = memo_for(state)
    return any(memo.has_active_portal(dimension=dim) for dim in _NETHER_KEYS)


def overworld_return_needed(goal, state):
    return (
        _dimension(state.st) == "nether"
        and (goal.skill in _OVERWORLD_STEPS or (
            goal.skill == "discover_structure"
            and _REQUIRED_DIM.get(goal.args_dict.get("structure", "stronghold")) == "overworld"
        ))
        and _known_portal(state)
    )


def overworld_resupply_needed(state, st):
    if _dimension(st) != "nether" or state.in_safe_mode or state.inventory_dirty or not _known_portal(state):
        return False
    needs_food = st.get("food", 20) <= 14 and inventory_food_restore(state) == 0
    needs_pick = best_pickaxe(state) not in STONE_OR_BETTER_PICKS
    if not (needs_food or needs_pick):
        return False
    memo = memo_for(state)

    def stocked(dim):
        camp = memo.get_camp(dimension=dim) or {}
        if not (camp.get("chest") or camp.get("chests")):
            return False
        plan = compute_withdraw_plan(state, camp.get("stored_items") or {}, restart_kit=restart_kit_for(camp))
        return any((needs_food and item in EDIBLE_FOODS) or (needs_pick and item in STONE_OR_BETTER_PICKS)
                   for item, _ in plan)

    return stocked("overworld") and not any(stocked(dim) for dim in _NETHER_KEYS)


def _nether_camp(state):
    camp = memo_for(state).get_camp(dimension="the_nether")
    return camp if isinstance(camp, dict) and int(camp.get("shelter_tier", 0) or 0) >= 1 else None


def _in_nether_bunker(state, st) -> bool:
    camp = _nether_camp(state)
    if camp is None:
        return False
    try:
        here, home = _pos(st), _cell(camp.get("pos") or camp.get("chest"))
    except (Replan, TypeError, ValueError):
        return False
    return dist(here, home) <= 8.0


def _pick_life_fraction(state):
    """手持/背包里最好的镐剩余耐久比例；读不到返回 None（不据未知数据触发回门）。"""
    inv = getattr(state, "inventory", None) or {}
    best = None
    for row in inv.get("items") or ():
        if not isinstance(row, dict) or bare(row.get("name")) not in STONE_OR_BETTER_PICKS:
            continue
        life = row.get("durability")
        left = stack_remaining_durability(row)
        if left is None or not isinstance(life, (list, tuple)) or len(life) != 2:
            continue
        maximum = int(life[1] or 0)
        if maximum <= 0:
            continue
        fraction = left / maximum
        best = fraction if best is None else max(best, fraction)
    return best


class NetherBail:
    """下界避险回门触发线：跨拍累计 60 秒内的着火/岩浆次数与进下界时长。"""

    def __init__(self, *, clock=None):
        self._clock = clock or monotonic
        self._entered_at = None
        self._hazard_at: deque[float] = deque(maxlen=16)
        self.reason_now = ""

    def reset(self) -> None:
        self._entered_at = None
        self._hazard_at.clear()
        self.reason_now = ""

    def reason(self, state, st=None) -> str:
        snapshot = st if st is not None else (state.st or {})
        if _dimension(snapshot) != "nether":
            if self._entered_at is not None:
                self.reset()
            return ""
        now = self._clock()
        if self._entered_at is None:
            self._entered_at = now
        if state.has_contact_fire(snapshot) or snapshot.get("on_fire") or snapshot.get("in_lava"):
            if not self._hazard_at or now - self._hazard_at[-1] >= 5.0:
                self._hazard_at.append(now)
        burns = [at for at in self._hazard_at if now - at <= _HAZARD_WINDOW_S]
        hp = float(snapshot.get("health", 20) or 0)
        food = float(snapshot.get("food", 20) or 0)
        reason = ""
        if len(burns) >= 2:
            reason = f"{_HAZARD_WINDOW_S:g} 秒内着火/碰岩浆 {len(burns)} 次"
        elif hp <= nether_open.BAIL_HP and inventory_food_restore(state) == 0:
            reason = f"残血 {hp:g} 且没有回血食物"
        elif food <= nether_open.BAIL_FOOD and inventory_food_restore(state) == 0:
            reason = f"饱食 {food:g} 且没有粮"
        else:
            hostile = snapshot.get("nearest_hostile") or {}
            if isinstance(hostile, dict) and bare(hostile.get("name")).endswith("ghast"):
                try:
                    gdist = float(hostile.get("dist", 99.0))
                except (TypeError, ValueError):
                    gdist = 99.0
                if gdist <= nether_open.GHAST_RANGE and not _in_nether_bunker(state, snapshot):
                    reason = f"{gdist:.0f} 格恶魂且碉堡外无掩体"
        if not reason:
            fraction = _pick_life_fraction(state)
            if fraction is not None and fraction < nether_open.PICK_MIN_FRACTION:
                reason = f"镐耐久只剩 {fraction * 100:.0f}%"
        if not reason and (state.count("blaze_rod") >= nether_open.LOOT_RODS
                           or state.count("ancient_debris") >= 1):
            reason = "身上已有烈焰棒/远古残骸，先回主世界存箱"
        if not reason and (free := empty_slot_count(state)) is not None and free <= nether_open.FREE_SLOTS_MIN:
            reason = f"背包空格 {free} 个，先回主世界存箱"
        if not reason and now - self._entered_at >= nether_open.TRIP_MAX_S:
            reason = f"下界已连续停留 {int(now - self._entered_at)}s（≥20 分钟）"
        self.reason_now = reason
        return reason


def _visible_portal_feet(ex, blocks):
    feet = {}
    checked = set()
    for block in blocks:
        x, y, z = block["pos"]
        for offset in range(3):
            foot = (x, y - offset, z)
            if foot in checked:
                continue
            checked.add(foot)
            if _name(ex, foot) == PORTAL and _standable(ex, foot, through_portal=True):
                feet[foot] = (block.get("properties") or {}).get("axis")
    return feet


def _dry_approach(ex, st, start, target, axis, *, visible, tried):
    # The anchor only suggests a direction. Verify every tread, not just the end of a server A* hop.
    cur, goal = _pos(st), _center(target)
    stands = []
    if visible:
        for x, y, z in _neighbors(target):
            if (axis == "x" and x != target[0]) or (axis == "z" and z != target[2]):
                continue
            stands.extend((x, y + dy, z) for dy in (0, -1, 1))
    if dist(cur, goal) > 6:
        stands.extend(nav._corridor_waypoints(cur, goal, _HOP_STEPS))
    candidates = {
        p for p in stands if p != start and p not in tried
        and abs(p[0] - start[0]) + abs(p[2] - start[2]) <= _HOP_STEPS
        and abs(p[1] - start[1]) <= _HOP_STEPS
    }
    return next(dry_bank_routes(ex, start, candidates, min_y=start[1] - _HOP_STEPS,
                                max_y=start[1] + _HOP_STEPS, max_steps=_HOP_STEPS, reserved=()), None)


def _retrace_trail(ex, state, memo, door):
    """先沿①卡记下的返程路标反走（每段都是走过的安全落脚点），路标断了才交给扫描/寻路。"""
    if door is None:
        return False
    tried = set()
    moved = False
    for _hop in range(_MAX_HOPS):
        st = state.refresh_status(ex.client, max_age_s=0)
        if _dimension(st) != "nether" or not _standing(ex, st, through_portal=True):
            raise Replan("反走回程路标时维度或承重站位已变化")
        cur = _cell(_pos(st))
        nxt = nether_open.trail_step(memo, cur, door)
        if nxt is None:
            break
        approach = _dry_approach(ex, st, cur, nxt, None, visible=True, tried=tried)
        if approach is None:
            tried.add(nxt)
            if len(tried) >= 3:
                break
            continue
        dest, route = approach
        tried.add(dest)
        card_hit("C-1520", "按记下的下界返程路标反走一段")
        yield from _walk(ex, state, route, "nether", allow_steps=True)
        moved = True
        if dist(_cell(_pos(state.st or st)), door) <= _HOP_STEPS:
            break
    return moved


def _relight_portal(ex, state, door):
    """门框被恶魂火球打灭时用打火石补火；没有点火物就明确停下，不硬闯。"""
    if bare(observe_block(ex, list(door), force=True).get("name")) == PORTAL:
        return True
    sill = (door[0], door[1] - 1, door[2])
    if bare(observe_block(ex, list(sill), force=True).get("name")) != "obsidian":
        return False
    igniter = portal_igniter(state)
    if igniter is None:
        nether_open.note_door_verified(memo_for(state), door, lit=False)
        raise Replan("返门时下界门框已熄灭，且身上没有打火石或火焰弹")
    yield from use_item_on(ex, state, list(sill), igniter)
    lit = bare(observe_block(ex, list(door), force=True).get("name")) == PORTAL
    nether_open.note_door_verified(memo_for(state), door, lit=lit)
    if lit:
        card_hit("C-1520", f"返门发现下界门框熄灭，用 {igniter} 补火后重新确认活动门")
    return lit


def _step_out_of_frame(ex, state, portal):
    """回到主世界后先走出门框 2 格，免得站在门里被立刻传回去。"""
    try:
        start = _cell(_pos(state.refresh_status(ex.client, max_age_s=0)))
    except Replan:
        return False
    plan = None
    for first in _neighbors(portal):
        if not _standable(ex, first, through_portal=True):
            continue
        step = (first[0] - portal[0], first[2] - portal[2])
        second = (first[0] + step[0], first[1], first[2] + step[1])
        if _standable(ex, second, through_portal=True):
            plan = (first, second)
            break
        plan = plan or (first,)
    if plan is None:
        return False
    reached = 0
    for dest in plan:
        if start == dest:
            reached += 1
            continue
        try:
            yield from _walk(ex, state, (dest,), "overworld", through_portal=True)
        except Replan:
            return False
        reached += 1
        if reached >= _STEP_OUT_HOPS:
            break
    card_hit("C-1520", "回到主世界后先走出门框 2 格")
    return True


def _approach_portal(ex, state):
    memo = memo_for(state)
    tried_stands = set()
    used_mine_trail = False
    door = nether_open.door_cell(memo, state.st.get("pos"))
    if door is not None:
        yield from _retrace_trail(ex, state, memo, door)
    for hop in range(_MAX_HOPS + 1):
        st = state.refresh_status(ex.client, max_age_s=0)
        if _dimension(st) != "nether" or not _standing(ex, st, through_portal=True):
            raise Replan("未确认下界干燥承重站位，暂停返门")
        cur = _pos(st)
        start = _cell(cur)
        scan = scan_blocks(ex, state, PORTAL, radius=_SCAN_RADIUS, limit=16, verify=False)
        if not scan["ready"] or _dimension(scan) != "nether":
            raise Replan("下界返门扫描期间世界未就绪或维度已变")
        feet = _visible_portal_feet(ex, scan["blocks"])
        anchors = tuple(pos for dim in _NETHER_KEYS for pos in memo.active_portals(dimension=dim))
        anchor = min(anchors, key=lambda cell: eye_to_block_dist(st, cell), default=None)
        if not feet:
            if anchor is not None and dist(cur, _center(anchor)) <= _HOP_STEPS:
                feet = _visible_portal_feet(ex, ({"pos": p} for p in (anchor, *_neighbors(anchor))))
            if not feet and anchor is not None and eye_to_block_dist(st, anchor) <= 4.0:
                if (yield from _relight_portal(ex, state, anchor)):
                    feet = _visible_portal_feet(ex, ({"pos": p} for p in (anchor, *_neighbors(anchor))))
        entry = min((entry for foot, axis in feet.items() for entry in _entry_options(ex, start, foot, axis)),
                    key=lambda entry: len(entry.route), default=None)
        if entry is not None:
            yield from _walk(ex, state, entry.route, "nether", allow_steps=True)
            nether_open.note_door_verified(memo, entry.foot, lit=True)
            return entry.foot
        if not used_mine_trail:
            used_mine_trail = True
            if (yield from retrace_debris_exit(ex, state, tuple(feet) or anchors, radius=_SCAN_RADIUS)):
                continue  # Re-scan from the known mine entrance before approaching the portal.
        if hop == _MAX_HOPS:
            break

        closest = min(feet, key=lambda cell: eye_to_block_dist(st, cell), default=anchor)
        if closest is None:
            break
        approach = _dry_approach(ex, st, start, closest, feet.get(closest),
                                 visible=bool(feet), tried=tried_stands)
        if approach is None:
            # A door can enter scan range while another stretch of wall still blocks it.
            if anchor is not None and (not feet or dist(closest, anchor) <= 2):
                direction = (closest[0] - start[0], closest[2] - start[2])
                if any(direction) and (yield from _nether_tunnel_step(
                    ex, state, start, direction, max_steps=min(3, max(map(abs, direction))),
                )):
                    card_hit("C-1636", "向已知下界返门开凿安全短巷，推进后重扫")
                    continue
            break
        dest, route = approach
        tried_stands.add(dest)
        card_hit("C-609", "返门沿逐格核验的干燥路线接近活动门或记忆锚点")
        yield from _walk(ex, state, route, "nether", allow_steps=True)
    raise Replan("未找到可安全步入的下界活动门或可达的返门航点")


def _await_overworld(ex, state, portal, before, death_epoch):
    for attempt in range(_POLL_COUNT):
        now = state.refresh_status(ex.client, max_age_s=0)
        dim = _dimension(now)
        if dim == "overworld":
            if now.get("ready") is True:
                return
        elif (state.death_epoch != death_epoch or _hazard(now) or now.get("health", 20) < before.get("health", 20)
              or (now.get("ready") is True and (dim != "nether" or _cell(_pos(now)) != portal))):
            raise Replan("返门等待中受伤、离开门格或进入意外维度")
        if attempt + 1 < _POLL_COUNT:
            sleep(0.25)
            yield rec("wait_portal", reason="await_overworld_ready")
    # Vanilla portal cooldown does not expire while the bot remains in the portal.
    if (_dimension(now) == "nether" and _standing(ex, now, through_portal=True)
            and _cell(_pos(now)) == portal):
        if side := next((p for p in _neighbors(portal) if _standable(ex, p)), None):
            yield from _walk(ex, state, (side,), "nether", through_portal=True, allow_steps=True)
    raise Replan("未在预算内确认主世界就绪，暂缓返门")


def _fresh_portal_stance(ex, cell):
    return (bare(observe_block(ex, cell, force=True).get("name")) == PORTAL
            and _standable(ex, cell, through_portal=True, fresh=True))


@register
class ReturnToOverworld(Skill):
    name = "return_to_overworld"
    goal = "route:overworld"
    description = "经已观察的下界活动门返回主世界，停步核验落点"

    @classmethod
    def blocked(cls, state):
        st = state.st
        if _dimension(st) != "nether" or not state.ready or st.get("alive") is False:
            return "须在已就绪的下界才能返门"
        if _known_portal(state):
            return ""
        try:
            origin = _pos(st)
        except Replan:
            return "未确认下界站位"
        if voxel_cache_for(state).observed_positions({PORTAL}, origin=origin, radius=_SCAN_RADIUS,
                                                    dimension=st["dimension"], after=0):
            return ""
        return "尚未观察到活动下界门"

    def run(self, ex, state):
        portal = yield from _approach_portal(ex, state)
        st = state.refresh_status(ex.client, max_age_s=0)
        start = _cell(_pos(st))
        head = _step_head(start, portal)
        if (_dimension(st) != "nether" or not _grounded_status(st)
                or not _standable(ex, start, through_portal=True, fresh=True) or not _fresh_portal_stance(ex, portal)
                or (start != portal and (abs(start[0] - portal[0]) + abs(start[2] - portal[2]) != 1
                                         or abs(start[1] - portal[1]) > 1))
                or (head is not None and bare(observe_block(ex, head, force=True).get("name")) not in AIR | {PORTAL})):
            raise Replan("步入下界门前未确认承重、净空和相邻站位")
        memo = memo_for(state)
        memo.record_active_portal(portal, dimension="the_nether")
        death_epoch = state.death_epoch
        stop_sent = False
        try:
            if start != portal:
                card_hit("C-609", "从已验证的相邻干地步入下界返程门")
                result = ex.move_to(pos=_center(portal), rng=0, retries=0, stop_on=("hurt", "death"))
                yield rec("move_to", result, pos=list(portal), purpose="enter_return_portal")
                if result.get("interrupted_by"):
                    raise Replan("返门进场移动被打断")
            yield from _await_overworld(ex, state, portal, st, death_epoch)
            stop_sent = True
            try:
                ex.stop(raise_on_error=True)
            except ApiError as exc:
                raise Replan("返回主世界后未能确认停止移动") from exc
            yield rec("stop", purpose="overworld_portal_landing")
        finally:
            if not stop_sent and state.ready:
                ex.stop()

        landing = state.refresh_status(ex.client, force_network=True)
        if (_dimension(landing) != "overworld" or landing.get("busy") or state.death_epoch != death_epoch
                or landing.get("health", 20) < st.get("health", 20) or not _grounded_status(landing)):
            raise Replan("已停步，但未确认主世界落点安全")
        cell = _cell(_pos(landing))
        if not _standable(ex, cell, through_portal=True, fresh=True):
            raise Replan("已停步，但未确认主世界落点干燥、承重与净空")
        destination = next((p for p in (cell, *_neighbors(cell)) if _fresh_portal_stance(ex, p)), None)
        if destination is None:
            raise Replan("主世界落点附近未确认活动门，不登记坐标")
        memo.record_active_portal(destination, dimension="overworld")
        nether_open.note_door_verified(memo, destination, lit=True, dimension="overworld")
        card_hit("C-609", "停步核验主世界干燥落脚并登记活动传送门")
        yield from _step_out_of_frame(ex, state, destination)
