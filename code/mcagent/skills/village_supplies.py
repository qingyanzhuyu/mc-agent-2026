"""Bounded trading supplies and checklist for observed Overworld villages."""
from __future__ import annotations

import math
from collections import deque
from time import monotonic

from ..cardhit import card_hit
from ..client import ApiError, RequestDeadlineExceeded, request_deadline
from ..runtime import EnvBlocked, Replan
from .base import failure, rec
from .camp_plan import is_protected_cell, record_protected_cell
from .field import LocalMoveMiss, _grounded, _standable_cell, _support_cells, move_local, scan_blocks, scan_entities
from .items import AIR, PASSABLE_COVER, bare
from .nav import _UNSAFE_ROOF_BLOCKS, overlaps_player_aabb
from .landmark_nav import goto_known_landmark_or_biome
from .night_shelter import is_night_shelter_window, safe_for_night_work
from .observations import observe_block, refresh_inventory
from .recipes import RECIPES, _craft_needs_empty_slot, _ingredient_items, craft_window_backoff_reason
from .sightline import (
    DIG_EYE_REACH, STATION_EYE_REACH, block_center, can_reach_block, eye_to_block_dist, eye_to_point_dist, feet_pos,
)
from .survival import _PLANKS, _above, _cell, _neighbors, _on_ground, _stand_for
from .surface_return import is_underground
from .survival_camp import _can_sleep_now, _is_camp_bed, _village_bed_pair, _village_bed_rows, register_village_beds
from .survival_food import FOOD_RESERVE_LOW_WATER, TWO_DAY_FOOD_RESTORE, inventory_food_restore
from .windows import _receipt_inventory_full, is_storage_window, window_section
from .world_memo import memo_for

VILLAGE_RADIUS = 12
VILLAGE_RUN_DISTANCE = 160
_VISIT_RADIUS = 32
_ITEM_TIME = 60
_STOP = ("hurt", "death")
_CHEST_ITEMS = ("obsidian", "diamond", "iron_ingot", "bread", "book")
_WINDOW_MISSES = {"no_window", "window_timeout", "window_closed", "cannot_interact", "out_of_reach",
                  "protected_region", "missing_item", "inventory_full"}
_HAY_LIMIT = 6
_PASSABLE = AIR | PASSABLE_COVER
_HAZARDOUS_FLUIDS = {"water", "flowing_water", "lava", "flowing_lava", "bubble_column"}
_VILLAGE_MARKERS = ("bell", "hay_block")
_LOGS = {plank: _ingredient_items(RECIPES[plank].ingredients[0][0]) for plank in _PLANKS}
_CRAFT_MISSES = {"missing_ingredients", "need_crafting_table", "no_recipe", "unknown_recipe", "no_window", "inventory_full"}


def safe_village_work(state, status):
    return (bare(status.get("dimension")) == "overworld" and _on_ground(status)
            and safe_for_night_work(state, status, clear_dist=12))


def safe_village_run(state, status):
    return (safe_village_work(state, status) and status.get("is_day") is not False
            and _can_sleep_now(status) is False and not is_night_shelter_window(status)
            and bool(status.get("pos")) and status.get("health") is not None
            and not (state.safety_intent or state.active_escape_intent or state.get_in_wall())
            and status["pos"][1] >= 58 and not state.is_in_sealed_shelter()
            and not is_underground(state))


def village_run_anchor(state, status, memo=None, *, include_blocked=False):
    if bare(status.get("dimension")) != "overworld" or not status.get("pos"):
        return None
    memo = memo_for(state) if memo is None else memo
    return min((cell for cell in memo.landmarks("village")
                if eye_to_block_dist(status, cell) <= VILLAGE_RUN_DISTANCE
                and (include_blocked or not memo.is_blocked(cell, category="landmark"))),
               key=lambda cell: eye_to_block_dist(status, cell), default=None)


def approach_village(ex, state, anchor):
    scope = state.world_scope()

    def check():
        st = state.refresh_status(ex.client, max_age_s=0)
        if state.world_scope() != scope or not safe_village_run(state, st):
            raise Replan("赴村需白天、至少 14 血且站在安全干燥地表")
        return st

    start = check()
    if eye_to_block_dist(start, anchor) <= VILLAGE_RADIUS:
        return
    if not _grounded(ex, start, force=True):
        raise Replan("赴村前未确认脚下干燥承重")
    card_hit("C-988", "安全白天分段赴已知村庄")
    for step in goto_known_landmark_or_biome(ex, state, "village", min_dist=VILLAGE_RADIUS,
                                            max_distance=VILLAGE_RUN_DISTANCE):
        yield step
        if step["result"] and (step["result"].get("interrupted_by") or step["result"].get("dimension_changed")):
            raise Replan("赴村导航被中断")
        check()
    if eye_to_block_dist(check(), anchor) > VILLAGE_RADIUS:
        raise EnvBlocked("未到达已知村庄", missing_predicate="reachable_landmark:village",
                         searched_volume="村庄锚点分段路线", wake_on="chunk_moved")


def nearby_village_landmark(state, status, *, radius=VILLAGE_RADIUS):
    if bare(status.get("dimension")) != "overworld" or not status.get("pos"):
        return None
    cells = memo_for(state).landmarks("village")
    return min((cell for cell in cells if eye_to_block_dist(status, cell) <= radius),
               key=lambda pos: eye_to_block_dist(status, pos), default=None)


def witnessed_village_landmark(ex, state, status):
    """A cached lead alone doesn't authorize taking supplies or marking beds."""
    anchor = nearby_village_landmark(state, status)
    if anchor is None:
        return None
    scope = state.world_scope()
    scan = scan_blocks(ex, state, _VILLAGE_MARKERS, radius=VILLAGE_RADIUS, limit=8, verify=False)
    if not scan["ready"] or state.world_scope() != scope:
        raise Replan("核实村庄地标期间世界已变化或尚未就绪")
    for row in scan["blocks"]:
        if (math.dist(block_center(anchor), block_center(row["pos"])) <= VILLAGE_RADIUS
                and bare(observe_block(ex, row["pos"], force=True).get("name")) == row["name"]):
            return block_center(row["pos"])
    return None


def _known_miss(exc, codes):
    """Never turn safety preemption or an ambiguous action into an optional miss."""
    cause = exc.__cause__
    if (isinstance(cause, ApiError) and str(cause) == str(exc) and cause.code in codes
            and not (cause.extra.get("interrupted_by") or cause.extra.get("dimension_changed"))
            and cause.extra.get("cause") not in ("hurt", "death", "stop")):
        return cause.code
    return None


class VillageSupplies:
    def __init__(self, ex, state, origin, *, checklist=False):
        self.ex, self.state, self.origin = ex, state, origin
        self.scope = state.world_scope()
        self.memo = memo_for(state)
        self.deadline = monotonic() + (_ITEM_TIME if checklist else 45)
        self.checklist = checklist
        self.witnessed = False
        self.radius = _VISIT_RADIUS if checklist else VILLAGE_RADIUS
        self._hay = None
        self._hay_attempts = 0

    def register_beds(self):
        register_village_beds(self.ex, self.state, self.radius, local=self._local)

    def _local(self, pos):
        return math.dist(self.origin, block_center(pos)) <= self.radius

    def contains(self, status):
        return math.dist(self.origin, feet_pos(status)) <= self.radius + DIG_EYE_REACH

    def _check(self, status):
        safe = safe_village_run if self.checklist else safe_village_work
        if self.state.world_scope() != self.scope or not safe(self.state, status):
            raise Replan("村庄补给前未确认安全落脚或世界已变化")
        if not self.contains(status):
            raise Replan("已离开本次村庄补给范围")
        return status

    def _status(self):
        return self._check(self.state.refresh_status(self.ex.client, max_age_s=0))

    def _after(self, receipt):
        if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
            raise Replan("村庄补给动作被中断")
        self._status()
        return refresh_inventory(self.ex, self.state)

    def _cells(self, types, limit):
        types = (types,) if isinstance(types, str) else types
        scan = scan_blocks(self.ex, self.state, types, radius=self.radius, limit=limit, verify=False)
        if not scan["ready"]:
            raise Replan("村庄区块未就绪，暂停补给")
        status = self._check(self.state.snapshot())
        cells = {tuple(row["pos"]) for row in scan["blocks"] if row["name"] in types and self._local(row["pos"])}
        return sorted(cells, key=lambda pos: (eye_to_block_dist(status, pos), pos))

    def _reach(self, pos, reach, *, clear=None):
        if monotonic() >= self.deadline:
            return False
        ex, state, status = self.ex, self.state, self._status()
        max_dist = 16 if self.checklist else VILLAGE_RADIUS
        stand = _stand_for(ex, status, block_pos=pos, reach=reach, clear=clear, max_distance=max_dist)
        if stand is None or math.dist(self.origin, stand) > self.radius + DIG_EYE_REACH or self.expired():
            return False
        if stand != tuple(status["pos"]):
            try:
                yield from move_local(ex, state, stand, rng=0.5, retries=0, max_distance=max_dist,
                                      check_start=self._check, stop_on=_STOP)
            except LocalMoveMiss as exc:
                _, info = failure(exc)
                if info.get("interrupted_by") or info.get("dimension_changed") or info.get("cause") in ("hurt", "death", "stop"):
                    raise
                self._status()
                return False
        status = self._status()
        return (not self.expired() and _grounded(ex, status) and (clear is None or clear(status["pos"]))
                and can_reach_block(ex, status, pos, reach=reach, passable=_PASSABLE, reject_waterlogged=True))

    def expired(self):
        return monotonic() >= self.deadline

    def within_budget(self, flow):
        """Cap requests for one item without leaving the deadline armed across yields."""
        try:
            while True:
                try:
                    with request_deadline(self.deadline, monotonic):
                        step = next(flow)
                except StopIteration as done:
                    return done.value
                except RequestDeadlineExceeded:
                    return None
                yield step
        finally:
            flow.close()

    def scout_merchants(self):
        ex, state = self.ex, self.state

        def scan():
            if self.expired():
                return []
            obs = scan_entities(ex, state, ("villager",), radius=_VISIT_RADIUS)
            if not obs["ready"]:
                raise Replan("村民复扫时世界尚未就绪")
            st = self._check(state.snapshot())
            rows = [ent for ent in obs["entities"] if ent.get("alive") is not False
                    and math.dist(self.origin, ent["pos"]) <= self.radius]
            self.witnessed |= bool(rows)
            return sorted(rows, key=lambda ent: eye_to_point_dist(st, ent["pos"]))

        for cell in self._cells(("bell", "lectern"), 8)[:2]:
            if bare(observe_block(ex, cell, force=True).get("name")) not in ("bell", "lectern"):
                continue
            self.witnessed = True
            if (yield from self._reach(cell, STATION_EYE_REACH)) and (rows := scan()):
                return rows, True
        if rows := scan():
            return rows, False
        # The path is a landmark, not a stand cell: it has a fractional collision height.
        paths = self._cells("dirt_path", 24)
        for _ in range(3):
            st = self._status()
            here = feet_pos(st)
            nearby = [cell for cell in paths if 4 <= math.dist(here, block_center(cell)) <= 12]
            for cell in sorted(nearby, key=lambda cell: -math.dist(here, block_center(cell)))[:3]:
                if self.expired():
                    return [], False
                paths.remove(cell)
                if bare(observe_block(ex, cell, force=True).get("name")) != "dirt_path":
                    continue
                if (yield from self._reach(cell, STATION_EYE_REACH, clear=lambda pos: math.dist(here, pos) >= 4)):
                    self.witnessed = True
                    if rows := scan():
                        return rows, True
                    break
            else:
                break
        return [], False

    def _village_chest(self, pos):
        if is_protected_cell(pos) or self.memo.is_blocked(pos):
            return False
        camp = self.memo.get_camp() or {}
        owned = {tuple(p) for p in (camp.get("chest"), *(camp.get("chests") or {}).values()) if p}
        if pos in owned:
            return False
        block = observe_block(self.ex, pos, force=True)
        return (bare(block.get("name")) == "chest" and
                (not owned.intersection(_neighbors(pos)) or (block.get("properties") or {}).get("type") == "single"))

    def _loot_chests(self):
        ex, state = self.ex, self.state
        reach = STATION_EYE_REACH
        for pos in self._cells("chest", 12)[:6]:
            if self.expired():
                break
            if not self._village_chest(pos) or not (yield from self._reach(pos, reach)):
                continue
            target = {"pos": list(pos)}
            try:
                view = ex.window_view(target, stop_on=_STOP, retries=0)
            except Replan as exc:
                if (code := _known_miss(exc, _WINDOW_MISSES)) is None:
                    raise
                yield rec("window_view", target=target, error_code=code)
                continue
            yield rec("window_view", view, target=target)
            if view.get("interrupted_by") or view.get("dimension_changed"):
                raise Replan("村庄箱子观察被中断")
            if not is_storage_window(view, "chest"):
                continue
            items = {item: 0 for item in _CHEST_ITEMS}
            for row in window_section(view, "container"):
                item, count = bare(row.get("name")), row.get("count")
                if item in items and type(count) is int and count > 0:
                    items[item] += count
            ops = [{"op": "take", "from": "container", "item": item, "count": n} for item, n in items.items() if n]
            if not ops:
                continue
            refresh_inventory(ex, state)
            before = state.count("obsidian")
            st = self._status()
            if (self.expired() or not self._village_chest(pos) or not _grounded(ex, st, force=True)
                    or not can_reach_block(ex, st, pos, reach=reach, reject_waterlogged=True)):
                continue
            try:
                receipt = ex.window_act(target, ops, stop_on=_STOP, retries=0)
            except Replan as exc:
                if (code := _known_miss(exc, _WINDOW_MISSES)) is None:
                    raise
                # A batch can commit a prefix; reconcile inventory without replaying it.
                _, info = failure(exc)
                receipt = {**info, "error_code": code, "inventory_full": code == "inventory_full"}
            yield rec("window_act", receipt, target=target)
            self._after(receipt)
            if state.count("obsidian") > before:
                card_hit("C-988", "村庄箱子拿到黑曜石")
            if _receipt_inventory_full(receipt):
                break

    def _bind_day_bed(self):
        ex, state, memo = self.ex, self.state, self.memo
        self.register_beds()
        if memo.get_respawn_bed() is not None:
            return
        st = self._status()
        rows = sorted((row for row in _village_bed_rows(memo) if self._local(row.pos)),
                      key=lambda row: eye_to_block_dist(st, row.pos))
        for row in rows[:4]:
            if self.expired() or memo.get_respawn_bed() is not None:
                return
            pos, bed = row.pos, row.block
            if not (yield from self._reach(pos, STATION_EYE_REACH)):
                continue
            block = observe_block(ex, pos, force=True)
            other = _village_bed_pair(ex, pos, bed, block)
            if other is None or not self._local(other) or _is_camp_bed(memo, pos) or _is_camp_bed(memo, other):
                continue
            st = self._status()
            if (self.expired() or memo.get_respawn_bed() is not None or _can_sleep_now(st) is not False
                    or not can_reach_block(ex, st, pos, reach=STATION_EYE_REACH, reject_waterlogged=True)):
                return
            try:
                receipt = ex.interact(pos=list(pos), stop_on=_STOP, retries=0)
            except Replan as exc:
                if (code := _known_miss(exc, {"cannot_interact", "out_of_reach", "protected_region"})) is None:
                    raise
                yield rec("interact", pos=list(pos), error_code=code)
                continue
            if (receipt.get("interrupted_by") or receipt.get("dimension_changed") or state.world_scope() != self.scope):
                yield rec("interact", receipt, pos=list(pos), reason="bind_respawn_bed")
                raise Replan("村庄床位绑定被中断")
            obstruction = receipt.get("obstructed") or any(
                "obstruct" in str(receipt.get(k, "")).lower() for k in ("reason", "code", "message", "error")
            )
            if (receipt.get("slept") is False and receipt.get("interacted") is True
                    and receipt.get("daytime") is True and not obstruction):
                head, foot = (pos, other) if (block.get("properties") or {}).get("part") == "head" else (other, pos)
                memo.set_respawn_bed(head, foot, bed)
                card_hit("C-988", "无重生床时白天绑定村床")
            yield rec("interact", receipt, pos=list(pos), reason="bind_respawn_bed")
            return  # At most one successful interaction, even with an unconfirmed receipt.

    def finish_checklist(self):
        self._status()
        for item in (self._loot_chests, self._stock_hay, self._bind_day_bed):
            self.deadline = monotonic() + _ITEM_TIME
            yield from self.within_budget(item())
            self._status()

    def _stock_hay(self):
        self._hay = None  # Rescan from the current position, keeping the same dig-attempt cap.
        while (yield from self._gather_hay()):
            card_hit("C-988", "村庄清单收得干草")

    def _hay_candidates(self):
        if self._hay is None:
            self._hay = deque(self._cells("hay_block", 2 * _HAY_LIMIT))
        return self._hay

    def _safe_hay(self, pos):
        hay = observe_block(self.ex, pos, force=True)
        if (bare(hay.get("name")) != "hay_block" or hay.get("diggable") is False
                or (hay.get("properties") or {}).get("waterlogged") in (True, "true")):
            return False
        for cell, forbidden in ((_above(pos), _UNSAFE_ROOF_BLOCKS), *((s, _HAZARDOUS_FLUIDS) for s in _neighbors(pos))):
            block = observe_block(self.ex, cell, force=True)
            name = bare(block.get("name"))
            if not name or name in forbidden or (block.get("properties") or {}).get("waterlogged") in (True, "true"):
                return False
        return not is_protected_cell(pos) and not self.memo.is_blocked(pos)

    def _gather_hay(self):
        if self._hay_attempts >= _HAY_LIMIT or monotonic() >= self.deadline:
            return False
        ex, state = self.ex, self.state
        inv = refresh_inventory(ex, state)
        if inv.get("empty_slots") == 0 and not any(
            bare(row.get("name")) == "hay_block" and 0 < row.get("count", 0) < 64 for row in inv.get("items") or ()
        ):
            return False
        candidates = self._hay_candidates()
        while candidates:
            pos = candidates.popleft()
            if monotonic() >= self.deadline:
                break
            if not self._safe_hay(pos):
                continue

            def keeps_floor(stance):
                return pos not in _support_cells(stance) and pos[1] <= math.floor(stance[1]) + 1

            if not (yield from self._reach(pos, DIG_EYE_REACH, clear=keeps_floor)):
                continue
            if not self._safe_hay(pos) or not _grounded(ex, self._status(), force=True) or monotonic() >= self.deadline:
                continue
            before = state.count("hay_block")
            self._hay_attempts += 1
            try:
                receipt = ex.dig(list(pos), collect=True, retries=0, stop_on=("hurt", "death"))
            except Replan as exc:
                code = _known_miss(exc, {"protected_region", "nothing_to_dig", "out_of_reach"})
                if code is None:
                    raise
                if code == "protected_region":
                    record_protected_cell(pos, self.memo, "overworld")
                yield rec("dig", pos=list(pos), error_code=code)
                receipt = {}
            else:
                yield rec("dig", receipt, pos=list(pos))
            self._after(receipt)
            if state.count("hay_block") > before:
                card_hit("C-258", "确认采得村庄干草")
                return True
            if self._hay_attempts >= _HAY_LIMIT:
                break
        return False

    def _craft(self, item, output, *, table=None, payment=None):
        if monotonic() >= self.deadline or craft_window_backoff_reason(self.state, item):
            return False
        ex, state = self.ex, self.state
        inv = refresh_inventory(ex, state)
        if _craft_needs_empty_slot(item, inv):
            return False  # Do not discard equipment just to make room for visit supplies.
        before = state.count(item)
        paid_before = state.count(payment[0]) if payment else 0
        status = self._status()
        if not _grounded(ex, status) or (table is not None and not self._at_table(status, table)):
            return False
        try:
            # §4.8, same direct wheat/bread craft contract as GatherFood; verify actual inventory.
            receipt = ex.craft(item, 1, stop_on=("hurt", "death"))
        except Replan as exc:
            if (code := _known_miss(exc, _CRAFT_MISSES)) is None:
                raise
            yield rec("craft", item=item, count=1, error_code=code)
            receipt = {}
        else:
            yield rec("craft", receipt, item=item, count=1)
        self._after(receipt)
        return (state.count(item) >= before + output
                and (payment is None or paid_before - state.count(payment[0]) >= payment[1]))

    def _wheat(self, target, *, keep_hay=0):
        while self.state.count("wheat") < target:
            if self.state.count("hay_block") <= keep_hay and not (yield from self._gather_hay()):
                return False
            if not (yield from self._craft("wheat", 9, payment=("hay_block", 1))):
                return False
            card_hit("C-258", "把干草合成已核实的小麦")
        return True

    def _sticks(self, price):
        state = self.state
        batches = math.ceil(max(0, price - state.count("stick")) / 4)
        capacity = sum((state.count(p) + RECIPES[p].output * sum(state.count(log) for log in logs)) // 2
                       for p, logs in _LOGS.items())
        if batches > capacity:
            return False
        for _ in range(batches):
            if not any(state.count(p) >= 2 for p in _PLANKS):
                plank = next((p for p, logs in _LOGS.items() if any(state.count(log) for log in logs)), None)
                if plank is None or not (yield from self._craft(plank, RECIPES[plank].output)):
                    return False
            if not (yield from self._craft("stick", 1)):
                return False
            card_hit("C-258", "按村民实际报价补合木棍")
            if state.count("stick") >= price:
                return True
        return state.count("stick") >= price

    def prepare_emerald(self, offers):
        self._status()
        refresh_inventory(self.ex, self.state)
        for offer in sorted(offers, key=lambda o: (sum(o.needed.values()), o.index)):
            (item, price), = offer.needed.items()
            if offer.affordable(self.state):
                return
            if item == "stick" and price <= 64 and (yield from self._sticks(price)):
                return
            if item == "wheat" and price <= self.state.count("wheat") + 9 * (
                self.state.count("hay_block") + _HAY_LIMIT - self._hay_attempts
            ) and price <= 64 and (yield from self._wheat(price)):
                return

    def _at_table(self, status, pos):
        return (not self.memo.is_blocked(pos, category="station")
                and bare(observe_block(self.ex, pos, force=True).get("name")) == "crafting_table"
                and can_reach_block(self.ex, status, pos, reach=STATION_EYE_REACH, passable=_PASSABLE,
                                    reject_waterlogged=True))

    def _table(self, rewards):
        ex, state = self.ex, self.state
        for pos in self._cells("crafting_table", 4):
            if (not self.memo.is_blocked(pos, category="station")
                    and (yield from self._reach(pos, STATION_EYE_REACH)) and self._at_table(self._status(), pos)):
                self.memo.record_station("crafting_table", pos)
                return pos
        if "crafting_table" in rewards or monotonic() >= self.deadline:
            return None

        def placeable(st, pos):
            return (self._local(pos) and not is_protected_cell(pos) and not self.memo.is_blocked(pos)
                    and not overlaps_player_aabb(st["pos"], pos) and _standable_cell(ex, pos)
                    and bare(observe_block(ex, pos, force=True).get("name")) in AIR
                    and eye_to_block_dist(st, pos) <= STATION_EYE_REACH)

        status = self._status()
        pos = next((p for p in _neighbors(_cell(status["pos"])) if placeable(status, p)), None)
        if pos is None:
            return None
        if not state.count("crafting_table"):
            if (any(p in rewards for p in _PLANKS) or not any(state.count(p) >= 4 for p in _PLANKS)
                    or not (yield from self._craft("crafting_table", 1))):
                return None
        if monotonic() >= self.deadline or not placeable(self._status(), pos):
            return None
        try:
            receipt = ex.place("crafting_table", pos=list(pos), stop_on=("hurt", "death"))
        except Replan as exc:
            code = _known_miss(exc, {"protected_region", "out_of_reach", "place_failed", "blocked_by_self"})
            if code is None:
                raise
            if code == "protected_region":
                record_protected_cell(pos, self.memo, "overworld")
            yield rec("place", pos=list(pos), item="crafting_table", error_code=code)
            return None
        yield rec("place", receipt, pos=list(pos), item="crafting_table")
        self._after(receipt)
        if not self._at_table(self.state.snapshot(), pos):
            return None
        self.memo.record_station("crafting_table", pos, scope="field")
        card_hit("C-258", "放置并确认村庄补粮工作台")
        return pos

    def stock_bread(self, rewards):
        state = self.state
        if monotonic() >= self.deadline or inventory_food_restore(state) >= FOOD_RESERVE_LOW_WATER:
            return
        keep_wheat = state.count("wheat") if "wheat" in rewards else 0
        keep_hay = state.count("hay_block") if "hay_block" in rewards else 0
        if (state.count("wheat") < keep_wheat + 3 and state.count("hay_block") <= keep_hay
                and (self._hay_attempts >= _HAY_LIMIT or not self._hay_candidates())):
            return
        table = yield from self._table(rewards)
        if table is None:
            return
        for _ in range(6):
            if monotonic() >= self.deadline or inventory_food_restore(state) >= TWO_DAY_FOOD_RESTORE:
                return
            if not (yield from self._wheat(keep_wheat + 3, keep_hay=keep_hay)):
                return
            if not (yield from self._reach(table, STATION_EYE_REACH)):
                return
            if not (yield from self._craft("bread", 1, table=table, payment=("wheat", 3))):
                return
            card_hit("C-258", "确认合成村庄面包补粮")
