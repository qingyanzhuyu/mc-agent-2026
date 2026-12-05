"""One bounded daylight visit to a remembered Overworld village."""
from __future__ import annotations

import math

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan
from .base import failure, rec
from .camp_plan import empty_slot_count, full_without_pickup_stack, is_protected_cell, record_protected_cell
from .combat_control import check_preempted
from .declutter import drop_junk_in_place
from .expedition import (
    VILLAGE_APPROACH_RADIUS, VILLAGE_HANDOFF, VILLAGE_TRAVEL_RADIUS, OverworldExpedition, village_lead,
    village_lead_distance,
)
from .field import _grounded, _has_silk_touch, _slot_item, _support_cells, scan_entities
from .items import bare
from .landmark_nav import LandmarkRouteBlocked, goto_known_landmark_or_biome, walk_to_landmark_anchor
from .nav import NavRouteBlocked
from .night_shelter import is_night_shelter_window
from .observations import observe_block, refresh_inventory
from .reach_check import move_or_fallback
from .sightline import (
    DIG_EYE_REACH, STATION_EYE_REACH, block_center, can_reach_block, eye_to_block_dist, eye_to_point_dist, feet_pos,
)
from .surface_return import is_underground
from .survival import _neighbors
from .survival_camp import (
    BED_DUSK_TICK, _can_sleep_now, _forget_missing_bed, _held_bed, _is_camp_bed, _recorded_bed_target,
    _village_bed_pair, _village_bed_rows, _wool_bed, bed_day_tick, bed_planks_available, plan_wool_dyeing,
)
from .village_supplies import VILLAGE_RADIUS, VillageSupplies, _known_miss, safe_village_work
from .voxel_cache import voxel_cache_for
from .windows import _receipt_inventory_full, is_storage_window, window_section
from .world_memo import memo_for

VILLAGE_RUN_DISTANCE = 160
VILLAGE_RUN_HP_FLOOR = 10
VILLAGE_RUN_BLOCKED = f"赴村需白天、血量高于 {VILLAGE_RUN_HP_FLOOR} 且站在安全干燥地表"
_BED_SOURCE_ROUTE = "village_bed_source"
_BED_SOURCE_RETRY_S = 120.0
_GUIDES = ("bell", "lectern")
_STATIC_VILLAGE = (*_GUIDES, "hay_block")
_RELAY_LIMIT = 64
_STOP = ("hurt", "death")
_CHEST_PRIORITY = ("obsidian", "diamond", "emerald", "book", "flint_and_steel")
_CHEST_ITEMS = (
    *_CHEST_PRIORITY, "iron_ingot", "gold_ingot", "bucket", "saddle", "enchanted_book", "lapis_lazuli",
    *(f"{material}_{kind}" for material in ("diamond", "iron") for kind in
      ("pickaxe", "sword", "helmet", "chestplate", "leggings", "boots", "axe", "shovel")),
    "bread", "apple", "wheat", "carrot", "potato", "cooked_beef",
)
_NEW_CHEST_ITEMS = frozenset(_CHEST_ITEMS) - {"obsidian", "diamond", "iron_ingot", "bread", "book"}
_WINDOW_MISSES = {"no_window", "window_timeout", "window_closed", "cannot_interact", "out_of_reach",
                  "protected_region", "missing_item", "inventory_full"}
_SHELF_MISSES = {"protected_region", "nothing_to_dig", "out_of_reach", "dig_unconfirmed"}


def _chest_counts(view):
    counts = {}
    for row in window_section(view, "container"):
        item, count = bare(row.get("name")), row.get("count")
        if type(count) is int and count > 0:
            counts[item] = counts.get(item, 0) + count
    return counts


def safe_village_run(state, st):
    return (st.get("pos") and st.get("health") is not None and st["pos"][1] >= 58
            and st.get("is_day") is not False and _can_sleep_now(st) is False
            and not is_night_shelter_window(st) and not st.get("is_sleeping")
            and not (state.safety_intent or state.active_escape_intent or state.get_in_wall()
                     or state.is_in_sealed_shelter() or state.has_contact_fire(st))
            and safe_village_work(state, st, min_hp=VILLAGE_RUN_HP_FLOOR)
            and st["health"] > VILLAGE_RUN_HP_FLOOR and not is_underground(state))


def village_run_anchor(state, st, memo=None, *, include_blocked=False, max_distance=VILLAGE_RUN_DISTANCE):
    # The include-blocked lookup is for detecting a cooled anchor already occupied by the bot.
    return village_lead(state, st, memo, max_distance=max_distance,
                        block_category="landmark", include_blocked=include_blocked)


def village_plan_ready(state, st, anchor):
    # Keep a close lead while the planner recovers the surface; departure always checks fresh status.
    return (safe_village_run(state, st)
            or (eye_to_block_dist(st, anchor) <= VILLAGE_HANDOFF and is_underground(state)))


class VillageDeparturePaused(EnvBlocked):
    """The departure gate is temporary; neither the merchant nor the route failed."""

    def __init__(self, st, message=VILLAGE_RUN_BLOCKED):
        # /status can still report night after the shelter window closes.
        needs_daylight = st.get("is_day") is False
        super().__init__(message, missing_predicate="safe_village_departure",
                         searched_volume="当前赴村落脚点和日照",
                         wake_on="day" if needs_daylight else "cooldown",
                         retry_after_s=0.0 if needs_daylight else 15.0)


def village_departure_hold(state):
    st = state.st
    anchor = village_run_anchor(state, st, max_distance=VILLAGE_TRAVEL_RADIUS)
    if anchor is not None and not village_plan_ready(state, st, anchor):
        if eye_to_block_dist(st, anchor) > VILLAGE_RUN_DISTANCE:
            card_hit("C-1517", "已知村庄超出短程赴村半径但可远征，夜间保留定向交易目标")
        else:
            card_hit("C-1214", "保留有已知村庄但暂不能安全出发的定向交易")
        return VillageDeparturePaused(st)
    return None


def village_escort_ready(state, st, memo=None):
    """Keep C-978's supplied short escort; other eligible visits use the land route."""
    distance = village_lead_distance(state, st, memo)
    return (distance is not None and VILLAGE_HANDOFF < distance <= VILLAGE_APPROACH_RADIUS
            and not OverworldExpedition.blocked(state, destination="village"))


def approach_village(ex, state, anchor):
    scope = state.world_scope()

    def check():
        st = state.refresh_status(ex.client, max_age_s=0)
        if state.world_scope() != scope or not safe_village_run(state, st):
            raise Replan(VILLAGE_RUN_BLOCKED)
        return st

    start = check()
    if eye_to_block_dist(start, anchor) <= VILLAGE_RADIUS:
        return
    if not _grounded(ex, start, force=True):
        raise Replan("赴村前未确认脚下干燥承重")
    for step in goto_known_landmark_or_biome(ex, state, "village", min_dist=VILLAGE_RADIUS,
                                            max_distance=VILLAGE_RUN_DISTANCE):
        if step["result"] and not (step["result"].get("interrupted_by") or step["result"].get("dimension_changed")):
            card_hit("C-988", "安全白天分段赴已知村庄")
        yield step
        check()
    if eye_to_block_dist(check(), anchor) > VILLAGE_RADIUS:
        raise EnvBlocked("未到达已知村庄", missing_predicate="reachable_landmark:village",
                         searched_volume="村庄锚点分段路线", wake_on="chunk_moved")


def _safe_village_bed_work(state, status):
    tick = bed_day_tick(status)
    return (status.get("ready") is True and status.get("alive") is True
            and not status.get("held_controls") and (tick is None or tick < BED_DUSK_TICK)
            and safe_village_run(state, status))


def village_bed_source(state, status, *, allow_discovery=True):
    """Use a recorded bed or a known village lead; never infer a bed position."""
    if (state.inventory_dirty or _held_bed(state) or empty_slot_count(state) == 0
            or not _safe_village_bed_work(state, status)):
        return None
    memo = memo_for(state)
    if memo.get_respawn_bed() is not None or _recorded_bed_target(status, memo) is not None:
        return None
    if bed_planks_available(state) >= 3 and (_wool_bed(state) or plan_wool_dyeing(state)):
        return None
    cache = voxel_cache_for(state)

    def available(cell):
        return (eye_to_block_dist(status, cell) <= VILLAGE_RUN_DISTANCE
                and not cache.is_unreachable(_BED_SOURCE_ROUTE, cell, dimension="overworld"))

    for row in _village_bed_rows(memo, origin=feet_pos(status)):
        if available(row.pos) and not _is_camp_bed(memo, row.pos) and not is_protected_cell(row.pos):
            return row.pos
    if not allow_discovery:
        return None
    return min((cell for cell in memo.landmarks("village", dimension="overworld")
                if available(cell) and not memo.is_blocked(cell, category="landmark")),
               key=lambda cell: eye_to_block_dist(status, cell), default=None)


def _collect_registered_bed(visit, check):
    ex, state, memo = visit.ex, visit.state, visit.memo

    def local_rows():
        return [row for row in _village_bed_rows(memo, origin=feet_pos(check())) if visit._local(row.pos)]

    rows = local_rows()
    if not rows:
        if not any(bare(observe_block(ex, pos, force=True).get("name")) in _STATIC_VILLAGE
                   for pos in visit._cells(_STATIC_VILLAGE, 8)):
            scan = scan_entities(ex, state, "villager", radius=visit.radius)
            if not scan["ready"] or not any(row.get("alive") is not False for row in scan["entities"]):
                return False
        check()
        visit.register_beds()
        rows = local_rows()
    for row in rows[:4]:
        pos, bed = row.pos, row.block
        if _is_camp_bed(memo, pos) or is_protected_cell(pos):
            continue
        block = observe_block(ex, pos, force=True)
        if _forget_missing_bed(memo, pos, bare(block.get("name"))):
            continue
        if not (yield from visit._reach(pos, DIG_EYE_REACH)):
            continue
        st = check()
        if visit.expired() or not can_reach_block(ex, st, pos, reach=DIG_EYE_REACH, reject_waterlogged=True):
            return False
        block = observe_block(ex, pos, force=True)
        other = _village_bed_pair(ex, pos, bed, block)
        if (other is None or not visit._local(other)
                or any(_is_camp_bed(memo, p) or is_protected_cell(p) for p in (pos, other))):
            continue
        refresh_inventory(ex, state)
        if _held_bed(state) or empty_slot_count(state) == 0:
            return False
        before = state.count(bed)
        check()
        try:
            receipt = ex.dig(list(pos), collect=True, retries=0, stop_on=_STOP)
        except Replan as exc:
            if (code := _known_miss(exc, _SHELF_MISSES)) is None:
                raise
            if code == "protected_region":
                record_protected_cell(pos, memo, "overworld")
            yield rec("dig", pos=list(pos), error_code=code)
            return False
        yield rec("dig", receipt, pos=list(pos))
        visit._after(receipt)
        check()
        for cell in (pos, other):
            _forget_missing_bed(memo, cell, bare(observe_block(ex, cell, force=True).get("name")))
        return state.count(bed) > before
    return False


def collect_village_bed(ex, state, status):
    scope, epoch, memo = state.world_scope(), ex._preempt_epoch, memo_for(state)
    anchor = village_bed_source(state, status)
    if anchor is None:
        raise Replan("现场未确认可安全赴村取床")

    def validate(st):
        check_preempted(ex, state, epoch)
        if state.world_scope() != scope or memo.get_respawn_bed() is not None or not _safe_village_bed_work(state, st):
            raise Replan("村床路线需保持同一世界内的安全白天，且未绑定其他重生床")

    def check():
        st = state.refresh_status(ex.client, max_age_s=0)
        validate(st)
        return st

    st = check()
    if eye_to_block_dist(st, anchor) > VILLAGE_RADIUS:
        try:
            yield from walk_to_landmark_anchor(ex, state, st, anchor, label=_BED_SOURCE_ROUTE,
                                               surface=True, before_leg=check, check_status=validate,
                                               cool_on_failure=False)
        except (LandmarkRouteBlocked, NavRouteBlocked):
            pass  # Recheck whether the move nevertheless reached a valid stance.
        st = check()
    if eye_to_block_dist(st, anchor) <= VILLAGE_RADIUS:
        visit = VillageRun(ex, state, feet_pos(st))
        if (yield from visit.within_budget(_collect_registered_bed(visit, check))):
            card_hit("C-1343", "原 C-1298：白天赴已知村庄，核实实收未绑定村床")
            return
    voxel_cache_for(state).mark_unreachable(_BED_SOURCE_ROUTE, anchor, dimension="overworld",
                                           ttl_s=_BED_SOURCE_RETRY_S)
    raise EnvBlocked("仍未确认安全可取的村床", missing_predicate="village_bed_source",
                     searched_volume="已知村庄锚点和周围已复核的床位", wake_on="cooldown",
                     retry_after_s=_BED_SOURCE_RETRY_S)


class VillageRun(VillageSupplies):
    work_safe = staticmethod(safe_village_run)
    radius, max_step, item_budget = 32, 16, 60
    witnessed = False

    def scout_merchants(self):
        ex, state = self.ex, self.state

        def scan():
            obs = scan_entities(ex, state, "villager", radius=self.radius)
            if not obs["ready"]:
                raise Replan("村民复扫时世界尚未就绪")
            st = self._check(state.snapshot())
            rows = [ent for ent in obs["entities"] if ent.get("alive") is not False
                    and math.dist(self.origin, ent["pos"]) <= self.radius]
            self.witnessed |= bool(rows)
            return sorted(rows, key=lambda ent: eye_to_point_dist(st, ent["pos"]))

        for cell in self._cells(_GUIDES, 8)[:2]:
            if bare(observe_block(ex, cell, force=True).get("name")) not in _GUIDES:
                continue
            self.witnessed = True
            if (yield from self._reach(cell, STATION_EYE_REACH)) and (rows := scan()):
                return rows, True
        if rows := scan():
            return rows, False
        # Walk beside observed path blocks; the path itself has a fractional support height.
        paths = self._cells("dirt_path", 24)
        for _ in range(3):
            here = feet_pos(self._status())

            def distance(cell):
                return math.dist(here, block_center(cell))

            nearby = [cell for cell in paths if 4 <= distance(cell) <= 12]
            if nearby:
                candidates = sorted(nearby, key=distance, reverse=True)
                max_step = None
            else:
                candidates = sorted((cell for cell in paths if 12 < distance(cell) <= self.radius), key=distance)
                max_step = self.radius
            for cell in candidates[:3]:
                paths.remove(cell)
                if bare(observe_block(ex, cell, force=True).get("name")) != "dirt_path":
                    continue
                if (yield from self._reach(cell, STATION_EYE_REACH, max_step=max_step,
                                           clear=lambda pos: math.dist(here, pos) >= 4)):
                    if max_step is not None:
                        card_hit("C-1095", "沿 12 格外村路走到安全站位，复扫村民")
                    if rows := scan():
                        return rows, True
                    break
            else:
                break
        return [], False

    def _camp_chests(self):
        camp = self.memo.get_camp() or {}
        return {tuple(p) for p in (camp.get("chest"), *(camp.get("chests") or {}).values()) if p}

    def _village_chest(self, pos):
        if is_protected_cell(pos) or self.memo.is_blocked(pos):
            return False
        owned = self._camp_chests()
        if pos in owned:
            return False
        block = observe_block(self.ex, pos, force=True)
        return (bare(block.get("name")) == "chest" and
                (not owned.intersection(_neighbors(pos)) or (block.get("properties") or {}).get("type") == "single"))

    def _can_open_chest(self, pos):
        if self.expired() or not self._village_chest(pos):
            return False
        st = self._status()
        return (_grounded(self.ex, st, force=True)
                and can_reach_block(self.ex, st, pos, reach=STATION_EYE_REACH, reject_waterlogged=True))

    def _view_chest(self, pos, target):
        if not self._can_open_chest(pos):
            return None
        try:
            view = self.ex.window_view(target, stop_on=_STOP, retries=0)
        except Replan as exc:
            if (code := _known_miss(exc, _WINDOW_MISSES)) is None:
                raise
            yield rec("window_view", target=target, error_code=code)
            return None
        yield rec("window_view", view, target=target)
        if view.get("interrupted_by") or view.get("dimension_changed"):
            raise Replan("村庄箱子观察被中断")
        return view if is_storage_window(view, "chest") else None

    def _take_chest(self, pos, target, view):
        counts = _chest_counts(view)
        ops = [{"op": "take", "from": "container", "item": item, "count": counts[item]}
               for item in _CHEST_ITEMS if item in counts]
        if not ops or not self._can_open_chest(pos):
            return {}
        ex, state = self.ex, self.state
        refresh_inventory(ex, state)
        before = {op["item"]: state.count(op["item"]) for op in ops}
        try:
            receipt = ex.window_act(target, ops, stop_on=_STOP, retries=0)
        except Replan as exc:
            if (code := _known_miss(exc, _WINDOW_MISSES)) is None:
                raise
            # §4.9: a batch can commit a prefix. Reconcile, never replay it.
            _, info = failure(exc)
            receipt = {**info, "error_code": code, "inventory_full": code == "inventory_full"}
        yield rec("window_act", receipt, target=target)
        self._after(receipt)
        if "obsidian" in before and state.count("obsidian") > before["obsidian"]:
            card_hit("C-988", "村庄箱子拿到黑曜石")
        gained = [item for item, qty in before.items() if item in _NEW_CHEST_ITEMS and state.count(item) > qty]
        if gained:
            card_hit("C-1122", f"村箱实收扩充清单物资：{', '.join(gained)}")
        return receipt

    def _loot_chests(self, opened):
        ex, state = self.ex, self.state
        # A memo pin or a dirt path alone is not evidence for taking supplies here.
        if not self.witnessed:
            self.witnessed = any(bare(observe_block(ex, pos, force=True).get("name")) == "hay_block"
                                 for pos in self._cells("hay_block", 4))
            if not self.witnessed:
                return False
        found = False
        for pos in self._cells("chest", 12)[:6]:
            if not self._village_chest(pos):
                continue
            found = True
            if pos in opened or not (yield from self._reach(pos, STATION_EYE_REACH, retry_stands=2)):
                continue
            opened.add(pos)
            target = {"pos": list(pos)}
            view = yield from self._view_chest(pos, target)
            if view is None:
                continue
            receipt = yield from self._take_chest(pos, target, view)
            if self._cleared_chest_space or self.expired() or not _receipt_inventory_full(receipt):
                continue
            remaining = receipt.get("window")
            if not isinstance(remaining, dict) or not is_storage_window(remaining, "chest"):
                remaining = yield from self._view_chest(pos, target)
            remaining_counts = _chest_counts(remaining) if remaining else {}
            if not any(item in remaining_counts for item in _CHEST_PRIORITY):
                continue
            self._cleared_chest_space = True
            card_hit("C-1122", "满包但村箱仍有关键物资，尝试腾一格")
            yield from drop_junk_in_place(ex, state, target_slots=1, aggressive=True, stop_on=_STOP)
            if empty_slot_count(state) and (view := (yield from self._view_chest(pos, target))) is not None:
                yield from self._take_chest(pos, target, view)
        return found

    def _collect_bookshelves(self):
        ex, state = self.ex, self.state

        def can_collect():
            inv = refresh_inventory(ex, state)
            return (state.count("book") < 4 and not _has_silk_touch(_slot_item(inv, "hand"))
                    and not full_without_pickup_stack(state, ("book",)))

        if not can_collect():
            return
        attempts = 0
        for pos in self._cells("bookshelf", 32)[:4]:
            if not self._safe_supply_block(pos, "bookshelf"):
                continue

            def keeps_floor(stance):
                return pos not in _support_cells(stance) and pos[1] <= math.floor(stance[1]) + 1

            if not (yield from self._reach(pos, DIG_EYE_REACH, clear=keeps_floor)):
                continue
            if not can_collect():
                return
            st = self._status()
            if (not keeps_floor(st["pos"]) or not _grounded(ex, st, force=True)
                    or not can_reach_block(ex, st, pos, reach=DIG_EYE_REACH, reject_waterlogged=True)
                    or not self._safe_supply_block(pos, "bookshelf") or self.expired()):
                continue
            before = state.count("book")
            attempts += 1
            # §4.2: keep the confirmed non-Silk Touch hand, rather than auto-selecting a tool.
            try:
                receipt = ex.dig(list(pos), tool="hand", collect=True, retries=0, stop_on=_STOP)
            except Replan as exc:
                if (code := _known_miss(exc, _SHELF_MISSES)) is None:
                    raise
                if code == "protected_region":
                    record_protected_cell(pos, self.memo, "overworld")
                yield rec("dig", pos=list(pos), error_code=code)
                receipt = {}
            else:
                yield rec("dig", receipt, pos=list(pos))
            self._after(receipt)
            if state.count("book") > before:
                card_hit("C-1122", "村庄书架采收后确认书本入包")
            if attempts >= 2 or state.count("book") >= 4:
                return

    def _stock_hay(self):
        self._hay = None  # Rescan from the current stance without resetting the shared dig cap.
        found = bool(self._hay_candidates())
        while (yield from self._gather_hay()):
            card_hit("C-988", "村庄清单收得干草")
        return found

    def _check_relay(self, st):
        if self.state.world_scope() != self.scope or not self.work_safe(self.state, st):
            raise Replan("村心接力需保持同一世界内的安全白天落脚")
        return st

    def _relay_supplies(self, missing):
        st = self._status()
        here = feet_pos(st)
        owned = self._camp_chests()
        pins = [(pos, block) for pos, block in self.memo.landmarks_with_block("village")
                if block in _STATIC_VILLAGE]
        pins.extend((pos, "chest") for pos in self.memo.stations("chest")
                    if pos not in owned and not owned.intersection(_neighbors(pos)))
        choice = min(((block not in missing, block not in _GUIDES, distance, pos)
                      for pos, block in pins
                      if VILLAGE_RADIUS < (distance := math.dist(here, block_center(pos))) <= _RELAY_LIMIT
                      and not is_protected_cell(pos) and not self.memo.is_blocked(pos)), default=None)
        if choice is None or self.expired() or not _grounded(self.ex, st, force=True):
            return False
        target = choice[-1]
        center = block_center(target)

        def reached(status):
            # move_or_fallback checks this after each dry hop, before starting the next one.
            return math.dist(feet_pos(self._check_relay(status)), center) <= VILLAGE_RADIUS

        card_hit("C-1099", "村庄近场清单缺物，向记忆中的静态村心接力")
        receipt = yield from move_or_fallback(
            self.ex, self.state, target, purpose="village_supplies_relay", rng=VILLAGE_RADIUS,
            allow_edits=False, shore_on_wet=False, deadline=self.deadline, reached=reached,
        )
        st = self.state.refresh_status(self.ex.client, max_age_s=0)
        if not receipt.get("ok") or not reached(st) or not _grounded(self.ex, st, force=True) or self.expired():
            return False
        # Only confirmed arrival shifts the 32-block observation and work boundary.
        self.origin = feet_pos(st)
        return True

    def _stock_and_relay(self, has_chest, opened):
        has_hay = self.witnessed and (yield from self._stock_hay())
        missing = {block for block, found in (("chest", has_chest), ("hay_block", has_hay)) if found is False}
        if not missing or not (yield from self._relay_supplies(missing)):
            return
        if not self.witnessed:
            self.witnessed = any(bare(observe_block(self.ex, pos, force=True).get("name")) in _STATIC_VILLAGE
                                 for pos in self._cells(_STATIC_VILLAGE, 8))
        if self.witnessed:
            yield from self._loot_chests(opened)
            yield from self._stock_hay()

    def _bind_day_bed(self):
        ex, memo = self.ex, self.memo
        self.register_beds()
        if memo.get_respawn_bed() is not None:
            return
        rows = _village_bed_rows(memo, origin=feet_pos(self._status()))
        for row in [row for row in rows if self._local(row.pos)][:4]:
            pos, bed = row.pos, row.block
            if not (yield from self._reach(pos, STATION_EYE_REACH)):
                continue
            block = observe_block(ex, pos, force=True)
            other = _village_bed_pair(ex, pos, bed, block)
            part = (block.get("properties") or {}).get("part")
            if (other is None or part not in ("head", "foot") or not self._local(other)
                    or _is_camp_bed(memo, pos) or _is_camp_bed(memo, other)
                    or any(is_protected_cell(p) for p in (pos, other))):
                continue
            st = self._status()
            tick = bed_day_tick(st)
            # Leave the existing dusk margin for status/request latency before hitting the bed.
            if memo.get_respawn_bed() is not None or tick is None or tick >= BED_DUSK_TICK or self.expired():
                return
            if not can_reach_block(ex, st, pos, reach=STATION_EYE_REACH, reject_waterlogged=True):
                continue
            try:
                receipt = ex.interact(pos=list(pos), stop_on=_STOP, retries=0)
            except Replan as exc:
                if (code := _known_miss(exc, {"cannot_interact", "out_of_reach", "protected_region"})) is None:
                    raise
                yield rec("interact", pos=list(pos), error_code=code, reason="bind_respawn_bed")
                return
            interrupted = (receipt.get("interrupted_by") or receipt.get("dimension_changed")
                           or self.state.world_scope() != self.scope)
            if (not interrupted and receipt.get("slept") is False and receipt.get("interacted") is True
                    and receipt.get("daytime") is True and not receipt.get("obstructed")):
                head, foot = (pos, other) if part == "head" else (other, pos)
                memo.set_respawn_bed(head, foot, bed)
                card_hit("C-988", "无重生床时白天绑定村床")
            yield rec("interact", receipt, pos=list(pos), reason="bind_respawn_bed")
            if interrupted:
                raise Replan("村庄床位绑定被中断")
            return  # At most one acknowledged click, even if it didn't bind.

    def finish_checklist(self):
        self._status()
        self._reset_budget()
        opened = set()
        self._cleared_chest_space = False  # One attempt across both local and relayed chest scans.
        has_chest = yield from self.within_budget(self._loot_chests(opened))
        self._status()
        self._reset_budget()
        # The move and both rescans use the existing hay phase, not another time allowance.
        yield from self.within_budget(self._stock_and_relay(has_chest, opened))
        st = self._check_relay(self.state.refresh_status(self.ex.client, max_age_s=0))
        if not self.witnessed or not self.contains(st):
            return False
        self._reset_budget()
        yield from self.within_budget(self._collect_bookshelves())
        self._reset_budget()
        yield from self.within_budget(self._bind_day_bed())
        self._status()
        return True
