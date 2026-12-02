"""Shared site evidence for 3×3 starter recipes that cannot pay for a workbench."""
from __future__ import annotations

from itertools import chain
import time
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..client import ApiError, FATAL
from ..runtime import EnvBlocked, State
from ..skills.items import NAV_FAIL_CODES, bare
from ..skills.night_shelter import hostile_clear, shelter_at_stance
from ..skills.observations import observe_block
from ..skills.recipes import craft_table_cooling
from ..skills.sightline import STATION_EYE_REACH, block_cell, can_reach_block, eye_to_block_dist
from ..skills.world_memo import memo_for


_PROBE_INTERVAL_S = 5.0
_APPROACH_ERRORS = (*NAV_FAIL_CODES, "timeout")


class GearTableBlocked(EnvBlocked):
    def __init__(self, state: State, status: dict, item: str) -> None:
        super().__init__(
            f"合成 {item} 木板不足：目标配方可付，但没有可用工作台，需补木或找到可达台",
            missing_predicate="reachable_gear_table", searched_volume="本地站位可用的工作台及备料背包",
            wake_on="pit_exit_or_inventory_changed",
        )
        from .starter_skills import _table_world

        self.scope = _table_world(state, status)
        self.item = item
        self.origin = tuple(status["pos"])
        self.last_probe_cell = block_cell(self.origin)
        self.probe_after = time.monotonic() + _PROBE_INTERVAL_S

    def applies(self, state: State, status: dict) -> bool:
        from .starter_skills import _is_valid_pos3, _table_world, same_scout_recovery_area

        pos = status.get("pos")
        return self.scope == _table_world(state, status) and (
            not _is_valid_pos3(pos) or same_scout_recovery_area(pos, self.origin)
        )


_waits: WeakKeyDictionary[State, GearTableBlocked] = WeakKeyDictionary()


def suspend_gear_table(state: State, status: dict, item: str) -> GearTableBlocked:
    wait = _waits[state] = GearTableBlocked(state, status, item)
    card_hit("C-212", f"{item} 配方可付但没有可达台且造不起台，按站位挂起")
    return wait


def gear_table_block(state: State, item: str) -> GearTableBlocked | None:
    from .starter_skills import can_afford_gear

    if item == "stick" or (wait := _waits.get(state)) is None or not wait.applies(state, state.st):
        return None
    # Extra stone or a plank gain that still cannot pay for this recipe must not wake it.
    if not state.inventory_dirty and can_afford_gear(state, item, assume_no_table=True):
        return None
    return wait


def observe_gear_table_wait(ex, state: State) -> None:
    """Use a bounded, read-only near-field probe, not a new navigation attempt."""
    if (wait := _waits.get(state)) is None:
        return
    from .starter_skills import _craft_tables_at, _dry_craft_stance, _is_protected, _table_world

    status = state.snapshot()
    if _table_world(state, status) != wait.scope:
        _waits.pop(state, None)
        return
    left_area = not wait.applies(state, status)
    if left_area:
        _waits.pop(state, None)
    if not _dry_craft_stance(state, status) or not hostile_clear(status, 10.0) or state.safety_intent:
        return
    cell = block_cell(status["pos"])
    now = time.monotonic()
    if cell == wait.last_probe_cell and now < wait.probe_after:
        return
    wait.last_probe_cell, wait.probe_after = cell, now + _PROBE_INTERVAL_S
    dim = wait.scope[0][0]
    memo = memo_for(state)
    shelter = shelter_at_stance(state, status)
    cooled = _craft_tables_at(state, wait.scope, cell)
    try:
        if shelter is not None:
            # The sealed-worksite observer owns discovery inside the enclosure.
            if shelter.get("craft_worksite_blocked"):
                return
            table = shelter.get("work_stations", {}).get("crafting_table")
            candidates = (table,) if table is not None else ()
        else:
            found = ex.client.find_blocks(types=["crafting_table"], radius=5, limit=5)
            candidates = chain((b["pos"] for b in found.get("blocks") or ()),
                               memo.stations("crafting_table", dimension=dim))
        seen = set()
        for pos in candidates:
            pos = block_cell(pos)
            if pos in seen:
                continue
            seen.add(pos)
            if (eye_to_block_dist(status, pos) > STATION_EYE_REACH or _is_protected(pos) or pos in cooled
                    or craft_table_cooling(state, pos)
                    or memo.is_blocked(pos, dimension=dim, category="station", unreachable_cooldown_s=0)):
                continue
            if memo.is_blocked(pos, dimension=dim, category="station") and not any(
                memo.is_blocked(pos, dimension=dim, category="station", error_code=code)
                for code in _APPROACH_ERRORS
            ):
                continue
            if (bare(observe_block(ex, pos, force=True).get("name")) != "crafting_table"
                    or not can_reach_block(ex, status, pos, reach=STATION_EYE_REACH, reject_waterlogged=True)):
                continue
            if _table_world(state, state.st) != wait.scope or block_cell(state.pos) != cell:
                return
            # Direct reach from this stance supersedes a failed approach, not a craft-window backoff.
            memo.mark_reachable(pos, dimension=dim, category="station", block="crafting_table")
            memo.record_station("crafting_table", pos, dimension=dim)
            if not left_area:
                _waits.pop(state, None)
                card_hit("C-212", "无须重走旧路线，近场实际可触及的工作台唤醒合成")
            return
    except ApiError as exc:
        if exc.kind == FATAL:
            raise
        # An unavailable observation is not evidence of a usable table.
