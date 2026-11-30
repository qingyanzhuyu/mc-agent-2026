"""地表补粮：白天狩猎、烹煮与就地采食。"""
from __future__ import annotations

import math
import time
from typing import Iterator, Optional

from ..client import ApiError
from ..runtime import EnvBlocked, Replan
from .base import Param, Skill, failure, rec
from .field import _drop_name, _fresh_block, _standable_cell, collect_drops, place_block, scan_blocks, scan_entities
from .food_forage import collect_fallen_apples, forage_surface_stride, harvest_shore_kelp
from .furnace import collect_furnace, load_furnace
from .furnace_lease import (
    LOG_TO_PLANK_FUEL, FurnaceLease, best_fuel_for, collect_leased, ensure_plank_fuel,
    lease_book_for, smelt_output_for, smelt_seconds_per_item,
)
from .items import bare
from .night_shelter import is_night_shelter_window, safe_for_night_work, shelter_at_stance
from .recipes import RECIPES, craft_recipe
from .registry import register
from .sightline import (
    DIG_EYE_REACH, ENTITY_EYE_REACH, STATION_EYE_REACH,
    block_cell, can_reach_block, eye_to_block_dist, eye_to_point_dist, feet_pos, point3,
)
from .survival import _approach, _cell, _neighbors, _on_ground, _stand_for
from .voxel_cache import voxel_cache_for
from .windows import put_window_item, take_container_item, window_amount, window_section, window_view
from .workstations import reclaim_field_station
from .world_memo import memo_for

FOOD_RESTORE: dict[str, int] = {
    "cooked_beef": 8, "cooked_porkchop": 8, "cooked_mutton": 6, "cooked_chicken": 6,
    "cooked_salmon": 6, "cooked_cod": 5, "cooked_rabbit": 5, "golden_carrot": 6,
    "bread": 5, "baked_potato": 5, "pumpkin_pie": 8, "apple": 4, "golden_apple": 4,
    "enchanted_golden_apple": 4, "carrot": 3, "beef": 3, "porkchop": 3, "rabbit": 3,
    "mutton": 2, "chicken": 2, "cod": 2, "salmon": 2, "sweet_berries": 2,
    "glow_berries": 2, "melon_slice": 2, "cookie": 2, "potato": 1, "beetroot": 1,
    "dried_kelp": 1, "mushroom_stew": 6, "beetroot_soup": 6, "rabbit_stew": 10,
}
COOKED_FOODS: frozenset[str] = frozenset({
    "cooked_beef", "cooked_porkchop", "cooked_mutton", "cooked_chicken", "cooked_salmon",
    "cooked_cod", "cooked_rabbit", "bread", "baked_potato", "golden_carrot", "pumpkin_pie",
    "golden_apple", "enchanted_golden_apple", "mushroom_stew", "beetroot_soup", "rabbit_stew", "apple",
    "dried_kelp",
})
RAW_MEAT_TO_COOKED: dict[str, str] = {
    "beef": "cooked_beef", "porkchop": "cooked_porkchop", "mutton": "cooked_mutton",
    "chicken": "cooked_chicken", "rabbit": "cooked_rabbit", "cod": "cooked_cod", "salmon": "cooked_salmon",
}
PASSIVE_FOOD_MOBS: tuple[str, ...] = ("cow", "pig", "sheep", "chicken", "rabbit")
_WEAPONS = (
    "netherite_sword", "diamond_sword", "iron_sword", "stone_sword", "wooden_sword",
    "netherite_axe", "diamond_axe", "iron_axe", "stone_axe", "wooden_axe",
)
_WOOLS = tuple(f"{c}_wool" for c in ("white", "orange", "magenta", "light_blue", "yellow", "lime", "pink",
    "gray", "light_gray", "cyan", "purple", "blue", "brown", "green", "red", "black"))
_HUNT_DROPS = frozenset(RAW_MEAT_TO_COOKED) | frozenset(_WOOLS) | {"leather"}
_FOOD_STATIONS = ("smoker", "furnace")
_SKIP_ERRS = frozenset({"not_found", "out_of_reach", "path_not_found", "unreachable", "timeout", "move_timeout", "stalled"})
COOK_POLL_SLEEP_S: float = 1.5
_MAX_MEMO_STATION_DIST: float = 32.0
_MAX_FOOD_LEASE_DIST = 48.0
_MAX_FOOD_LEASE_ELEVATION_DELTA = 18.0
_HUNT_ATTACK_TIMEOUT_MS = 2500
_HUNT_MAX_ROUNDS: int = 4
_HUNT_MAX_HOPS = 2
_HUNT_REACQUIRE_DIST = 3.5
_HUNT_MELEE_RANGE = 3.2  # /attack 的站桩近战距离。
TWO_DAY_FOOD_RESTORE: int = 32
COOK_ONLY_COOLDOWN_KEY = "survival:cook_food"
FOOD_RESERVE_LOW_WATER: int = 14
MAX_HUNT_ANIMALS_PER_RUN: int = 3


def inventory_food_restore(state) -> int:
    return sum(state.count(item) * pts for item, pts in FOOD_RESTORE.items())
def cooked_food_count(state) -> int:
    return sum(state.count(item) for item in COOKED_FOODS)
def cooked_food_restore(state) -> int:
    """背包中已熟/即食食物的总饱食回复量（不含生肉）。"""
    return sum(state.count(item) * FOOD_RESTORE.get(item, 0) for item in COOKED_FOODS)
def raw_meat_count(state) -> int:
    return sum(state.count(item) for item in RAW_MEAT_TO_COOKED)
def _state_dim(st: dict) -> str:
    return bare(st.get("dimension") or "overworld") or "overworld"


def _food_leases(state, *, ready_only: bool) -> Iterator[FurnaceLease]:
    st = state.snapshot()
    dim = _state_dim(st)
    book = lease_book_for(state)
    leases = book.ready_leases(dimension=dim) if ready_only else book.active_leases(dimension=dim)
    if not leases:
        return
    shelter = shelter_at_stance(state, st) if ready_only else None
    stations = shelter.get("work_stations", {}) if shelter is not None else {}
    try:
        feet = point3(st.get("pos"))
    except Replan:
        feet = None
    stance = _cell(feet) if feet is not None else None
    cache = voxel_cache_for(state)
    for lease in leases:
        if shelter is not None:
            if (lease.consumer != "gather_food" or lease.station_kind not in _FOOD_STATIONS
                    or lease.pos != tuple(stations.get(lease.station_kind, ()))):
                continue
        else:
            if lease.expected_output not in COOKED_FOODS and lease.consumer != "gather_food":
                continue
            if ready_only and (feet is None or abs(feet[1] - lease.pos[1]) > _MAX_FOOD_LEASE_ELEVATION_DELTA
                               or eye_to_block_dist(st, lease.pos) > _MAX_FOOD_LEASE_DIST):
                continue
        if not cache.is_unreachable("gather_food", lease.pos, dimension=dim, stance_cell=stance):
            yield lease


def leased_food_restore(state) -> int:
    """当前维度活动熔炉租约中的熟食回复量，不计当前站位已知不可达的炉子。"""
    return sum(lease.count * FOOD_RESTORE.get(lease.expected_output, 6)
               for lease in _food_leases(state, ready_only=False))

def effective_food_restore(state) -> int:
    """有效食物底仓（点）：背包即食 + 生肉按烤熟后折算 + 当前维度熔炉在烤熟食租约。"""
    total = 0
    for item, pts in FOOD_RESTORE.items():
        cnt = state.count(item)
        if cnt <= 0:
            continue
        if item in RAW_MEAT_TO_COOKED:
            total += cnt * FOOD_RESTORE.get(RAW_MEAT_TO_COOKED[item], pts)
        else:
            total += cnt * pts
    return total + leased_food_restore(state)

def has_ready_food_lease(state) -> bool:
    """是否有到时的熟食租约；在避难站位只认已登记的室内烹煮站。"""
    return next(_food_leases(state, ready_only=True), None) is not None

def _has_cooking_fuel(state) -> bool:
    return (
        best_fuel_for(state, 1, allow_lava_bucket=False) is not None
        or any(state.count(lg) >= 1 for lg in LOG_TO_PLANK_FUEL)
    )


def has_cookable_food(state) -> bool:
    """有可取回的熟食，或持有可烹煮的原料和燃料。"""
    return has_ready_food_lease(state) or (
        (raw_meat_count(state) > 0 or state.count("kelp") > 0) and _has_cooking_fuel(state)
    )

def _cooking_input(state) -> str:
    raw_item = max(RAW_MEAT_TO_COOKED, key=state.count)
    return raw_item if state.count(raw_item) else "kelp"


def _refresh_inv(ex, state) -> dict:
    state.invalidate_inventory()
    return state.refresh_inventory(ex.client)


def _collect_visible_drops(ex, state, targets: frozenset[str]):
    scan = scan_entities(ex, state, "item", radius=8)
    if scan.get("ready") is False:
        return
    for name in sorted({n for e in (scan.get("entities") or ()) if (n := _drop_name(e)) in targets}):
        try:
            yield from collect_drops(ex, state, name, count=1, radius=8, max_targets=2)
        except (EnvBlocked, Replan):
            pass


def _try_act(op: str, fn, **fields):
    try:
        res = fn()
    except Replan as exc:
        if (code := failure(exc)[0]) not in _SKIP_ERRS:
            raise
        yield rec(op, **fields, error_code=code)
        return False
    yield rec(op, res, **fields)
    return True


def _move_bounded(ex, *, timeout: float = 20.0, **kwargs):
    try:
        return ex.move_to(**kwargs, timeout=timeout, retries=0)
    except TypeError:
        return ex.move_to(**kwargs)

def _reach_block(ex, state, pos, reach: float):
    st = state.refresh_status(ex.client, max_age_s=0)
    if can_reach_block(ex, st, pos, reach=reach):
        return True
    stand = _stand_for(ex, st, reach=reach, block_pos=pos) if _on_ground(st) else None
    if stand is not None:
        try:
            yield from _approach(ex, state, st, stand, reach=reach, block_pos=pos)
            return True
        except Replan as exc:
            if failure(exc)[0] == "interrupted":
                raise
    if not (yield from _try_act("move_to", lambda: _move_bounded(ex, pos=list(pos), rng=2, timeout=20.0), pos=list(pos))):
        return False
    st = state.refresh_status(ex.client, max_age_s=0)
    return can_reach_block(ex, st, pos, reach=reach) or eye_to_block_dist(st, pos) <= reach + 1.0

def _find_or_place_stations(
    ex, state, memo_kind: str, allowed: tuple[str, ...], skill_name: str, *, newly_placed: Optional[set[tuple[int, int, int]]] = None,
):
    st = state.refresh_status(ex.client, max_age_s=0)
    dim, memo = _state_dim(st), memo_for(state)
    found: dict[tuple[int, int, int], str] = {}
    cache = voxel_cache_for(state)
    stance = block_cell(st["pos"]) if st.get("pos") else None
    for cell in memo.stations(memo_kind, dimension=dim):
        if st.get("pos") and eye_to_block_dist(st, cell) > _MAX_MEMO_STATION_DIST:
            continue
        if cache.is_unreachable(skill_name, cell, dimension=dim, stance_cell=stance):
            continue
        try:
            kind = bare(ex.client.get_block(list(cell)).get("name"))
        except ApiError as exc:
            if exc.code in ("not_loaded", "not_ready"):
                continue
            raise
        if kind in allowed:
            found[tuple(cell)] = kind
        else:
            memo.remove_station(memo_kind, cell, dimension=dim)
    if not found:
        scan = scan_blocks(ex, state, allowed, radius=16, limit=4, skill_name=skill_name)
        if scan.get("ready") is False:
            raise Replan("世界区块加载尚未就绪（not_ready），暂无法扫描工作站")
        for blk in scan.get("blocks") or ():
            if (kind := bare(blk.get("name"))) in allowed and blk.get("pos"):
                cell = _cell(blk["pos"])
                memo.record_station(kind, cell, dimension=dim)
                found[cell] = kind
    if not found and st.get("pos") and (item := next((n for n in allowed if state.count(n) > 0), None)):
        for cand in _neighbors(_cell(st["pos"])):
            if _standable_cell(ex, cand):
                try:
                    yield from place_block(ex, state, item, cand)
                except Replan as exc:
                    code, _ = failure(exc)
                    if code == "interrupted":
                        raise
                    yield rec("place", item=item, pos=list(cand), error_code=code)
                    continue
                memo.record_station(item, cand, dimension=dim)
                found[cand] = item
                if newly_placed is not None:
                    newly_placed.add(tuple(cand))
                break
    st = state.refresh_status(ex.client, max_age_s=0)
    order = {name: idx for idx, name in enumerate(allowed)}
    return sorted(((k, p) for p, k in found.items()), key=lambda r: (order.get(r[0], 9), eye_to_block_dist(st, r[1])))


def _take_output(ex, state, target: dict, win: str, item: str, count: int, view: dict):
    if win == "furnace":
        return (yield from collect_furnace(ex, state, target, item=item, count=count, view=view, inspect_after=True))
    return (yield from take_container_item(ex, state, target, "output", item, count, view=view))


@register
class GatherFood(Skill):
    name = "gather_food"
    description = "白天补粮至两天量(32点)或烹煮食物，足量后勿重复调用"
    params = {
        "target_restore": Param(int, "目标食物总回复量（32点≈两天）", default=TWO_DAY_FOOD_RESTORE, min=4, max=64),
        "cook": Param(bool, "是否尽量烹煮原料", default=True),
        "hunt": Param(bool, "不足时是否外出狩猎或采食（仅烹煮/取炉时设为False）", default=True),
    }
    goal = "survival:gather_food"
    verified = "offline"
    cooldown_s = 15.0

    def __init__(self, **args):
        super().__init__(**args)
        self._before_restore, self._before_effective, self._before_cooked, self._loaded_furnace = 0, 0, 0, False
        self._lease_pickup_failure = ""
        self._lease_unreachable = False

    def _fail_key(self) -> str:
        return self.goal if self.args["hunt"] else COOK_ONLY_COOLDOWN_KEY

    def _current_restore(self, state) -> int:
        return effective_food_restore(state) if self.args["cook"] else inventory_food_restore(state)

    def can_start(self, state) -> bool:
        st = state.snapshot()
        if (shelter := shelter_at_stance(state, st)) is not None:
            return (
                self.args["cook"] and not self.args["hunt"] and not shelter.get("opening")
                and is_night_shelter_window(st) and safe_for_night_work(state, st, clear_dist=5.0)
                and has_cookable_food(state)
            )
        if not self.args["hunt"]:
            return bool(self.args["cook"] and has_cookable_food(state))
        target = self.args["target_restore"]
        if self._current_restore(state) < target:
            return True
        if self.args["cook"] and (
            has_ready_food_lease(state)
            or (has_cookable_food(state) and cooked_food_restore(state) < target)
        ):
            return True
        return False

    @classmethod
    def blocked(cls, state) -> str:
        st = state.snapshot()
        if st.get("ready") is False:
            return "世界正在加载区块和实体（ready=false），请稍候"
        if st.get("alive") is False:
            return "角色尚未存活，等待重生"
        if bare(st.get("dimension") or "overworld") != "overworld":
            return "仅在主世界执行地表补粮"
        has_cookable = has_cookable_food(state)
        if is_night_shelter_window(st) and not has_cookable:
            return "夜晚停止地表狩猎补粮"
        has_weapon = any(state.count(w) > 0 for w in _WEAPONS)
        if not has_weapon and not has_cookable and float(st.get("food", 20)) >= 18 and float(st.get("health", 20)) >= 18:
            return "空手且满状态时先备武器或待饥饿/受伤再补粮"
        return ""

    def _made_progress(self, state) -> bool:
        if self._loaded_furnace or cooked_food_count(state) > self._before_cooked:
            return True
        return (not self.args["cook"] or self.args["hunt"]) and (
            inventory_food_restore(state) > self._before_restore
            or effective_food_restore(state) > self._before_effective
        )

    def _collect_food_leases(self, ex, state, *, local_status=None):
        book = lease_book_for(state)
        for lease in _food_leases(state, ready_only=True):
            pos, dim = list(lease.pos), lease.dimension
            kind = bare(_fresh_block(ex, pos).get("name"))
            if kind and kind != lease.station_kind:
                book.complete_lease(pos, dimension=dim)
                self._lease_pickup_failure = f"熟食熔炉 {lease.pos} 已不存在"
                continue
            if local_status is None:
                reached = yield from _reach_block(ex, state, pos, STATION_EYE_REACH)
                st = state.snapshot() if reached else state.refresh_status(ex.client, max_age_s=0)
            else:
                st = local_status
                reached = can_reach_block(ex, st, pos, reach=STATION_EYE_REACH)
            if _state_dim(st) != dim:
                raise Replan("回炉期间维度已变化")
            if reached:
                target = {"pos": pos}
                try:
                    view = yield from window_view(ex, target)
                except Replan as exc:
                    if failure(exc)[0] != "out_of_reach":
                        raise
                    yield rec("window_view", target=target, error_code="out_of_reach")
                else:
                    if (not window_section(view, "input") and not window_section(view, "output")
                            and not lease.returns_empty_bucket):
                        book.complete_lease(pos, dimension=dim)
                        self._lease_pickup_failure = f"熟食熔炉 {lease.pos} 已空"
                    elif (yield from collect_leased(ex, state, lease, view=view)) > 0:
                        _refresh_inv(ex, state)
                    else:
                        self._lease_pickup_failure = f"熟食熔炉 {lease.pos} 尚无可取成品"
                    continue
            if st.get("pos"):
                voxel_cache_for(state).mark_unreachable(
                    self.name, pos, dimension=dim, stance_cell=block_cell(st["pos"]),
                )
            self._lease_unreachable = True
            self._lease_pickup_failure = f"熟食熔炉 {lease.pos} 无法到达交互距离"

    def _cook_food(self, ex, state):
        if not self.args["cook"]:
            return
        yield from self._collect_food_leases(ex, state)
        raw_item = _cooking_input(state)
        raw_qty = state.count(raw_item)
        if not raw_qty or not _has_cooking_fuel(state):
            return
        cooked_item = smelt_output_for(raw_item, RAW_MEAT_TO_COOKED.get(raw_item))
        dim, book = _state_dim(state.snapshot()), lease_book_for(state)
        newly_placed_furnaces: set[tuple[int, int, int]] = set()
        for _, pos in (yield from _find_or_place_stations(ex, state, "furnace", _FOOD_STATIONS, self.name, newly_placed=newly_placed_furnaces)):
            if book.get_lease(pos, dimension=dim) is not None:
                continue
            if not (yield from _reach_block(ex, state, pos, STATION_EYE_REACH)):
                continue
            target = {"pos": list(pos)}
            view = yield from window_view(ex, target)
            win = bare(view.get("window"))
            if win not in _FOOD_STATIONS:
                continue
            used = False
            if (out := window_amount(view, "output", cooked_item)) > 0:
                view = (yield from _take_output(ex, state, target, win, cooked_item, out, view))["view"]
                _refresh_inv(ex, state)
                used = True
            if any(bare(s.get("name")) != cooked_item for s in window_section(view, "output")):
                continue
            qty = min(raw_qty, state.count(raw_item))
            if not window_section(view, "input") and qty > 0:
                has_loaded_fuel = bool(window_section(view, "fuel"))
                fuel_item, fuel_count = "", 0
                if not has_loaded_fuel:
                    # 尽量先将原木合成木板再作为燃料，避免直烧原木
                    yield from ensure_plank_fuel(ex, state, qty, allow_lava_bucket=False)
                    pair = next(((q, f) for q in range(qty, 0, -1) if (f := best_fuel_for(state, q, allow_lava_bucket=False)) is not None), None)
                    if pair is None:
                        continue
                    qty, (fuel_item, fuel_count) = pair
                if win == "furnace" and not has_loaded_fuel:
                    yield from load_furnace(ex, state, target, raw_item=raw_item, raw_count=qty,
                                            fuel_item=fuel_item, fuel_count=fuel_count, view=view, output_item=cooked_item)
                elif win == "furnace":
                    yield from put_window_item(ex, state, target, raw_item, qty, "input", verify=lambda *_: True)
                else:
                    res = yield from put_window_item(ex, state, target, raw_item, qty, "input", verify=lambda *_: True)
                    if not window_section(res["view"], "fuel"):
                        yield from put_window_item(ex, state, target, fuel_item, fuel_count, "fuel", verify=lambda *_: True)
                self._loaded_furnace = used = True
                lease = book.register_lease(pos, dimension=dim, station_kind=win, input_item=raw_item,
                                            expected_output=cooked_item, count=qty, consumer=self.name)
            elif not used:
                continue
            else:
                lease = None
            sec = smelt_seconds_per_item(win)
            deadline = time.monotonic() + min(22.0, sec * qty + 2.0)
            max_polls = min(10, max(4, int(sec * min(qty, 2) / max(0.5, COOK_POLL_SLEEP_S)) + 2))
            for poll in range(max_polls):
                if poll:
                    time.sleep(COOK_POLL_SLEEP_S)
                view = yield from window_view(ex, target)
                if (out_amt := window_amount(view, "output", cooked_item)) > 0:
                    taken = yield from _take_output(ex, state, target, win, cooked_item, out_amt, view)
                    view = taken["view"]
                    if lease is not None:
                        remaining = max(0, lease.count - taken["count"])
                        book.update_after_pickup(lease, count=remaining, wait_for_bucket=False, batch_done=remaining == 0)
                    _refresh_inv(ex, state)
                if not window_section(view, "input") and window_amount(view, "output", cooked_item) <= 0:
                    book.complete_lease(pos, dimension=dim)
                    break
                if time.monotonic() >= deadline:
                    break
            furnace_emptied = (
                not window_section(view, "input")
                and not window_section(view, "output")
                and not window_section(view, "fuel")
            )
            if tuple(pos) in newly_placed_furnaces and furnace_emptied:
                yield from reclaim_field_station(
                    ex, state, win, pos, dimension=dim, newly_placed=True, furnace_emptied=True,
                )
            return
        if (self.args["hunt"] and is_night_shelter_window(state.refresh_status(ex.client, max_age_s=0))
                and not self._made_progress(state)):
            raise EnvBlocked("附近未找到可用熔炉或烟熏炉以烹煮食物", missing_predicate="station_ready:furnace",
                             searched_volume="半径 16 格熔炉或烟熏炉", wake_on="chunk_moved")

    @staticmethod
    def _observe_prey(ex, eid: int, *, radius: int = 48) -> tuple[Optional[dict], bool]:
        """Re-observe target passive entity; returns `(entity_or_none, near_hostile)`."""
        try:
            entities = ex.client.get_entities(radius=radius).get("entities") or []
        except ApiError as exc:
            if exc.code == "not_ready":
                raise Replan("世界实体加载尚未就绪（not_ready），暂无法复查猎物") from exc
            raise
        target = next((e for e in entities if e.get("id") == eid), None)
        if target is None or target.get("alive") is False:
            return (None, False)
        hp = target.get("health")
        if isinstance(hp, (int, float)) and not isinstance(hp, bool) and hp <= 0:
            return (None, False)
        if not target.get("pos"):
            return (None, False)
        hostiles = [e for e in entities if e.get("type") == "hostile" and e.get("alive") is not False and e.get("pos")]
        try:
            near_hostile = any(math.dist(point3(target["pos"]), point3(h["pos"])) <= 8.0 for h in hostiles)
        except Replan:
            near_hostile = False
        return (target, near_hostile)

    def _hunt_single_animal(self, ex, state, eid: int):
        """追击只走观察到的静态坐标，单只动物共享两跳预算。"""
        inv = _refresh_inv(ex, state)
        if (w := next((x for x in _WEAPONS if state.count(x) > 0), None)) and bare((inv.get("held") or {}).get("name")) != w:
            yield rec("equip", ex.equip(w, "hand"), item=w, slot="hand")
            _refresh_inv(ex, state)
        hops = 0
        ever_hit = False
        for _ in range(_HUNT_MAX_ROUNDS):
            previous_pos = None
            while True:
                fresh, near_hostile = self._observe_prey(ex, eid)
                if fresh is None:
                    return ever_hit
                if near_hostile:
                    return False
                cur_pos = fresh["pos"]
                st = state.refresh_status(ex.client, max_age_s=0)
                if (eye_to_point_dist(st, cur_pos) <= ENTITY_EYE_REACH
                        and math.dist(feet_pos(st), cur_pos) < _HUNT_MELEE_RANGE):
                    break
                if hops >= _HUNT_MAX_HOPS or (
                    previous_pos is not None and math.dist(previous_pos, cur_pos) <= _HUNT_REACQUIRE_DIST
                ):
                    return False
                hops += 1
                previous_pos = cur_pos
                if not (yield from _try_act(
                    "move_to", lambda: ex.move_to(pos=cur_pos, rng=2, timeout=6.0, retries=0), pos=cur_pos,
                )):
                    return False
            state.foraging_passive = True
            atk_res, atk_err = None, None
            try:
                # §4.6：禁用服务端 GoalFollow，避免绕开两跳预算。
                atk_res = ex.attack(eid, timeout_ms=_HUNT_ATTACK_TIMEOUT_MS, chase=False)
            except Replan as exc:
                code = failure(exc)[0]
                if code not in _SKIP_ERRS and code != "no_such_entity":
                    raise
                atk_err = code
            finally:
                state.foraging_passive = False
            if atk_err is not None:
                yield rec("attack", entity_id=eid, error_code=atk_err)
                return atk_err == "no_such_entity" and ever_hit
            yield rec("attack", atk_res, entity_id=eid)
            hits = int(atk_res.get("hits") or 0) if isinstance(atk_res, dict) else 0
            if isinstance(atk_res, dict) and atk_res.get("killed") is True:
                return True
            if hits <= 0:
                return False
            ever_hit = True
        fresh, _ = self._observe_prey(ex, eid)
        return fresh is None

    def _hunt_animals(self, ex, state, target_restore: int, attempted: set[int]):
        try:
            entities = ex.client.get_entities(radius=48).get("entities") or []
        except ApiError as exc:
            if exc.code == "not_ready":
                raise Replan("世界实体加载尚未就绪（not_ready），请稍后再试") from exc
            raise
        hostiles = [e for e in entities if e.get("type") == "hostile" and e.get("alive") is not False and e.get("pos")]
        prey = []
        for ent in entities:
            if (bare(ent.get("name")) not in PASSIVE_FOOD_MOBS or ent.get("alive") is False
                    or ent.get("baby") is True or ent.get("is_baby") is True
                    or type(ent.get("id")) is not int or not ent.get("pos")):
                continue
            try:
                if not any(math.dist(point3(ent["pos"]), point3(h["pos"])) <= 8.0 for h in hostiles):
                    prey.append(ent)
            except Replan:
                continue
        st, need_wool = state.refresh_status(ex.client, max_age_s=0), sum(state.count(w) for w in _WOOLS) < 3
        prey.sort(key=lambda e: (0 if need_wool and bare(e.get("name")) == "sheep" else 1, eye_to_point_dist(st, e["pos"])))
        hunted = 0
        for ent in prey:
            if hunted >= MAX_HUNT_ANIMALS_PER_RUN or self._current_restore(state) >= target_restore:
                break
            eid = ent["id"]
            if eid in attempted:
                continue
            attempted.add(eid)
            killed = yield from self._hunt_single_animal(ex, state, eid)
            if not killed:
                continue
            yield from _collect_visible_drops(ex, state, _HUNT_DROPS)
            _refresh_inv(ex, state)
            hunted += 1
        return hunted

    def _gather_hay_and_berries(self, ex, state, target_restore: int):
        scan = scan_blocks(ex, state, ("hay_block", "sweet_berry_bush"), radius=32, limit=8, skill_name=self.name)
        if scan.get("ready") is False:
            raise Replan("世界区块加载尚未就绪（not_ready），暂无法扫描干草块或浆果丛")
        st = state.refresh_status(ex.client, max_age_s=0)
        for blk in sorted(scan.get("blocks") or (), key=lambda b: eye_to_block_dist(st, b["pos"])):
            if self._current_restore(state) >= target_restore:
                break
            pos, bname = tuple(blk["pos"]), bare(blk.get("name"))
            if bname == "hay_block":
                if not (yield from _reach_block(ex, state, pos, DIG_EYE_REACH)):
                    continue
                yield rec("dig", ex.dig(list(pos), collect=True), pos=list(pos)); _refresh_inv(ex, state)
                yield from _collect_visible_drops(ex, state, frozenset({"hay_block"})); _refresh_inv(ex, state)
                if state.count("hay_block") > 0:
                    if "wheat" in RECIPES:
                        yield from craft_recipe(ex, state, "wheat", goal_qty=state.count("wheat") + 9)
                    else:
                        yield rec("craft", ex.craft("wheat", 1), item="wheat", count=1); _refresh_inv(ex, state)
                if state.count("wheat") >= 3 and self._current_restore(state) < target_restore:
                    table_ok = "bread" in RECIPES
                    placed_table_pos = None
                    if not table_ok:
                        newly_placed_tables: set[tuple[int, int, int]] = set()
                        for _, tpos in (yield from _find_or_place_stations(ex, state, "crafting_table", ("crafting_table",), self.name, newly_placed=newly_placed_tables)):
                            if (yield from _reach_block(ex, state, tpos, STATION_EYE_REACH)):
                                table_ok = True
                                if tuple(tpos) in newly_placed_tables:
                                    placed_table_pos = tuple(tpos)
                                break
                    for _ in range(6):
                        if not table_ok or state.count("wheat") < 3 or self._current_restore(state) >= target_restore:
                            break
                        if "bread" in RECIPES:
                            yield from craft_recipe(ex, state, "bread", goal_qty=state.count("bread") + 1)
                        else:
                            yield rec("craft", ex.craft("bread", 1), item="bread", count=1); _refresh_inv(ex, state)
                    if placed_table_pos is not None:
                        yield from reclaim_field_station(
                            ex, state, "crafting_table", placed_table_pos, dimension=_state_dim(state.snapshot()), newly_placed=True,
                        )
            elif bname == "sweet_berry_bush" and (yield from _reach_block(ex, state, pos, STATION_EYE_REACH)):
                yield rec("interact", ex.interact(pos=list(pos)), pos=list(pos))
                yield from _collect_visible_drops(ex, state, frozenset({"sweet_berries"})); _refresh_inv(ex, state)

    def run(self, ex, state):
        st = state.refresh_status(ex.client, max_age_s=0)
        if st.get("ready") is False or st.get("alive") is False:
            raise Replan("角色未就绪，暂停补粮")
        _refresh_inv(ex, state)
        if not self.args["cook"] or self.args["hunt"]:
            self._before_restore = inventory_food_restore(state)
            self._before_effective = effective_food_restore(state)
        self._before_cooked, self._loaded_furnace = cooked_food_count(state), False
        self._lease_pickup_failure = ""
        self._lease_unreachable = False
        if shelter_at_stance(state, st) is not None:
            if not self.args["cook"] or self.args["hunt"]:
                raise Replan("封口避难所内只允许原地烹煮或取回熟食，不外出补粮")
            from .shelter_work import load_in_shelter, require_shelter_worksite

            st, _ = require_shelter_worksite(ex, state)
            yield from self._collect_food_leases(ex, state, local_status=st)
            if not self._made_progress(state) and state.count(raw_item := _cooking_input(state)) and _has_cooking_fuel(state):
                cooked_item = smelt_output_for(raw_item, RAW_MEAT_TO_COOKED.get(raw_item))
                self._loaded_furnace = yield from load_in_shelter(
                    ex, state, input_item=raw_item, output_item=cooked_item, kinds=_FOOD_STATIONS, consumer=self.name,
                )
        else:
            yield from self._cook_food(ex, state)
        if not self.args["hunt"]:
            if not self._made_progress(state):
                raise EnvBlocked(
                    self._lease_pickup_failure or "未能装炉烹煮食物或取回熟食",
                    missing_predicate="station_ready:furnace",
                    searched_volume="半径 16 格熔炉或烟熏炉、已知工作站与就绪租约",
                    wake_on="cell_or_inventory_changed" if self._lease_unreachable else "chunk_moved",
                )
            return
        st, target_restore = state.refresh_status(ex.client, max_age_s=0), self.args["target_restore"]
        if not is_night_shelter_window(st) and self._current_restore(state) < target_restore:
            attempted: set[int] = set()
            for attempt in range(2):
                hunted = yield from self._hunt_animals(ex, state, target_restore, attempted)
                if hunted and raw_meat_count(state) > 0:
                    yield from self._cook_food(ex, state)
                if self._current_restore(state) < target_restore and hunted == 0:
                    yield from self._gather_hay_and_berries(ex, state, target_restore)
                    if not self._made_progress(state):
                        yield from collect_fallen_apples(ex, state)
                    if (not self._made_progress(state) and self.args["cook"]
                            and not state.count("kelp") and _has_cooking_fuel(state)):
                        yield from harvest_shore_kelp(ex, state)
                        if state.count("kelp") > 0:
                            yield from self._cook_food(ex, state)
                if self._made_progress(state) or self._current_restore(state) >= target_restore:
                    break
                if attempt == 0 and (yield from forage_surface_stride(ex, state)):
                    continue
                raise EnvBlocked("附近未找到可获取的被动动物、干草块、甜浆果、落地苹果或可烹煮海带",
                                 missing_predicate="food_source",
                                 searched_volume="半径 48 格动物、32 格干草/浆果、8 格苹果、5 格海带",
                                 wake_on="chunk_moved")

    def verify_done(self, state, before_counts=None) -> str:
        if (self.args["hunt"] or not self.args["cook"]) and self._current_restore(state) >= self.args["target_restore"]:
            return ""
        return "" if self._made_progress(state) else "补粮结束后食物回复量与熟食均未增加且未装炉"
