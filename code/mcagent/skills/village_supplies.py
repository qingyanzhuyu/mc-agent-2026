"""Bounded supplies during a witnessed Overworld village visit (C-258)."""
from __future__ import annotations

import math
import os
from collections import deque
from time import monotonic

from ..cardhit import card_hit
from ..client import ApiError, RequestDeadlineExceeded, request_deadline
from ..runtime import Replan
from .base import failure, rec
from .camp_plan import is_protected_cell, record_protected_cell
from .field import (
    LocalMoveMiss, _grounded, _standable_cell, _support_cells, approach_move_limit, move_local, scan_blocks,
)
from .items import AIR, PASSABLE_COVER, bare
from .nav import _UNSAFE_ROOF_BLOCKS, overlaps_player_aabb
from .night_shelter import safe_for_night_work
from .observations import observe_block, refresh_inventory
from .recipes import RECIPES, _craft_needs_empty_slot, _ingredient_items, craft_window_backoff_reason
from .sightline import DIG_EYE_REACH, STATION_EYE_REACH, block_center, can_reach_block, eye_to_block_dist, feet_pos
from .survival import _PLANKS, _above, _cell, _neighbors, _on_ground, _stand_for
from .survival_camp import register_village_beds
from .survival_food import FOOD_RESERVE_LOW_WATER, TWO_DAY_FOOD_RESTORE, inventory_food_restore
from .world_memo import memo_for

VILLAGE_RADIUS = 12
_HAY_LIMIT = 6
_PASSABLE = AIR | PASSABLE_COVER
_HAZARDOUS_FLUIDS = {"water", "flowing_water", "lava", "flowing_lava", "bubble_column"}
_LOGS = {plank: _ingredient_items(RECIPES[plank].ingredients[0][0]) for plank in _PLANKS}
_CRAFT_MISSES = {"missing_ingredients", "need_crafting_table", "no_recipe", "unknown_recipe", "no_window", "inventory_full"}


def safe_village_work(state, status):
    return (bare(status.get("dimension")) == "overworld" and _on_ground(status)
            and safe_for_night_work(state, status, clear_dist=12))


def _known_miss(exc, codes):
    """Never turn safety preemption or an ambiguous action into an optional miss."""
    cause = exc.__cause__
    if (isinstance(cause, ApiError) and str(cause) == str(exc) and cause.code in codes
            and not (cause.extra.get("interrupted_by") or cause.extra.get("dimension_changed"))
            and cause.extra.get("cause") not in ("hurt", "death", "stop")):
        return cause.code
    return None


class VillageSupplies:
    work_safe = staticmethod(safe_village_work)
    radius = max_step = VILLAGE_RADIUS
    item_budget = 45

    def __init__(self, ex, state, origin):
        self.ex, self.state, self.origin = ex, state, origin
        self.scope = state.world_scope()
        self.memo = memo_for(state)
        self._reset_budget()
        self._hay = None
        self._hay_attempts = 0

    def register_beds(self):
        register_village_beds(self.ex, self.state, self.radius, local=self._local)

    def _local(self, pos):
        return math.dist(self.origin, block_center(pos)) <= self.radius

    def contains(self, status):
        return math.dist(self.origin, feet_pos(status)) <= self.radius + DIG_EYE_REACH

    def _check(self, status):
        if self.state.world_scope() != self.scope or not self.work_safe(self.state, status):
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

    def _reset_budget(self):
        self.deadline = monotonic() + self.item_budget

    def expired(self):
        return monotonic() >= self.deadline

    def within_budget(self, flow):
        """Apply the request budget without holding it over an action yield."""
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
                if self.expired():
                    receipt = step["result"] or step.get("error") or {}
                    if (receipt.get("interrupted_by") or receipt.get("dimension_changed")
                            or receipt.get("cause") in ("hurt", "death", "stop")):
                        raise Replan("村庄补给动作被中断")
        finally:
            flow.close()

    def _reach(self, pos, reach, *, clear=None, max_step=None):
        if self.expired():
            return False
        ex, state, status = self.ex, self.state, self._status()
        step_limit = self.max_step if max_step is None else max_step
        stand = _stand_for(ex, status, block_pos=pos, reach=reach, clear=clear, max_distance=step_limit)
        if stand is None or math.dist(self.origin, stand) > self.radius + DIG_EYE_REACH or self.expired():
            return False
        if stand != tuple(status["pos"]):
            move_limit = int(approach_move_limit(step_limit, reach=DIG_EYE_REACH))

            def check_start(start):
                self._check(start)
                if os.getenv("MCAGENT_CARD_HITS") and step_limit < math.dist(feet_pos(start), stand) <= move_limit:
                    card_hit("C-939", "共用裕度放行原半径外的村庄补给站位")

            try:
                yield from move_local(ex, state, stand, rng=0.5, retries=0, max_distance=move_limit,
                                      check_start=check_start, stop_on=("hurt", "death"))
            except LocalMoveMiss as exc:
                _, info = failure(exc)
                if info.get("interrupted_by") or info.get("dimension_changed") or info.get("cause") in ("hurt", "death", "stop"):
                    raise
                self._status()
                return False
        status = self._status()
        return (not self.expired() and _grounded(ex, status) and (clear is None or clear(status["pos"]))
                and can_reach_block(ex, status, pos, reach=reach, passable=_PASSABLE, reject_waterlogged=True))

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
