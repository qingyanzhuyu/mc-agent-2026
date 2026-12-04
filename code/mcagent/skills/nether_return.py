"""Return through an observed Nether portal; never navigate to a scaled coordinate."""
from __future__ import annotations

from math import dist
from time import sleep

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import Replan
from . import nav
from .base import Skill, rec
from .camp_plan import EDIBLE_FOODS, compute_withdraw_plan, restart_kit_for
from .field import scan_blocks
from .items import AIR, STONE_OR_BETTER_PICKS, bare, best_pickaxe
from .nether_cast import dry_bank_routes
from .nether_debris import retrace_debris_exit
from .nether_portal import _entry_options
from .nether_site import (
    PORTAL, _cell, _center, _dimension, _grounded_status, _hazard, _name, _neighbors, _pos,
    _standable, _standing, _step_head, _walk,
)
from .observations import observe_block
from .registry import register
from .sightline import eye_to_block_dist
from .survival_food import inventory_food_restore
from .survey import _REQUIRED_DIM
from .voxel_cache import voxel_cache_for
from .world_memo import memo_for

_SCAN_RADIUS = 32
_MAX_HOPS = 16
_HOP_STEPS = 10
_POLL_COUNT = 24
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


def _approach_portal(ex, state):
    memo = memo_for(state)
    tried_stands = set()
    used_mine_trail = False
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
        anchor = None
        anchors = ()
        if not feet:
            anchors = tuple(pos for dim in _NETHER_KEYS for pos in memo.active_portals(dimension=dim))
            anchor = min(anchors, key=lambda cell: eye_to_block_dist(st, cell), default=None)
            if anchor is not None and dist(cur, _center(anchor)) <= _HOP_STEPS:
                feet = _visible_portal_feet(ex, ({"pos": p} for p in (anchor, *_neighbors(anchor))))
        entry = min((entry for foot, axis in feet.items() for entry in _entry_options(ex, start, foot, axis)),
                    key=lambda entry: len(entry.route), default=None)
        if entry is not None:
            yield from _walk(ex, state, entry.route, "nether", allow_steps=True)
            return entry.foot
        if not used_mine_trail:
            used_mine_trail = True
            if (yield from retrace_debris_exit(ex, state, tuple(feet) or anchors, radius=_SCAN_RADIUS)):
                continue  # Re-scan from the known mine entrance before approaching the portal.
        if hop == _MAX_HOPS:
            break

        closest = min(feet, key=lambda cell: eye_to_block_dist(st, cell), default=anchor)
        if closest is None or (approach := _dry_approach(
            ex, st, start, closest, feet.get(closest), visible=bool(feet), tried=tried_stands,
        )) is None:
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
        card_hit("C-609", "停步核验主世界干燥落脚并登记活动传送门")
