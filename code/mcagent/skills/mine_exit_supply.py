"""Verify and use a local mine-exit worksite without sealing the entrance."""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import Replan
from . import mine_exit_steps as steps, mine_return
from .base import failure, rec
from .camp_plan import is_protected_cell
from .items import AIR
from .mining import CARDINALS, prepare_mining_pick
from .mining_terrain import has_mining_view, mining_names, section_mining_blocks
from .nav import overlaps_player_aabb
from .ore_ledger import required_picks_for_ore
from .recipes import craft_recipe, craft_window_backoff_reason
from .sightline import DIG_EYE_REACH, STATION_EYE_REACH, Cell, can_reach_block
from .world_memo import memo_for


@dataclass(frozen=True, slots=True)
class PickJob:
    table: Cell
    site: str

    @property
    def place(self):
        return self.site != "existing"


def _reach(ex, st, cell, blocks, *, reach=STATION_EYE_REACH):
    return can_reach_block(ex, st, cell, reach=reach, reject_waterlogged=True, cache=blocks)


def _reachable(ex, st, table, blocks):
    block = blocks.get(table) or {}
    return steps.name(block) == "crafting_table" and steps.dry(block) and _reach(ex, st, table, blocks)


class Supply:
    def __init__(self, ex, state, st, hard, reserved, failed, *, entries, approaches, for_bypass=False):
        self.ex, self.state, self.st, self.reserved, self.failed = ex, state, st, reserved, failed
        self.hard = hard
        self.for_bypass = for_bypass
        self.entries, self.approaches = entries, approaches
        self.tables = None
        self.blocks = {}
        self.checked = {}
        self.complete = True
        self.item, self.costs, self.can_place = None, (), False
        if self.covered() or state.inventory.get("empty_slots") == 0:
            return
        ore = min((n for n in self.hard if required_picks_for_ore(n)),
                  key=lambda n: len(required_picks_for_ore(n)), default="")
        self.item, self.costs, self.can_place, _ = mine_return._exit_recipe(state, ore, allow_iron=for_bypass)
        # Wood is only a fallback; don't craft another one just because it can't cover a full bypass.
        if for_bypass and self.item == "wooden_pickaxe" and any(
            item == "wooden_pickaxe" and (left is None or left > steps.PICK_RESERVE)
            for item, left in steps.pick_stock(state)
        ):
            self.item, self.can_place = None, False
        if self.item and craft_window_backoff_reason(state, self.item):
            self.item = None
        elif for_bypass and self.item in ("iron_pickaxe", "wooden_pickaxe"):
            card_hit("C-920", f"石料不足，核验{self.item}补造工位")

    def covered(self):
        stock = steps.pick_stock(self.state)
        if self.for_bypass:
            return steps.has_bypass_pick_budget(stock)
        return steps.has_exit_pick(stock, self.hard)

    def read(self, cells, *, snapshot=None):
        blocks = steps.read(self.ex, cells, snapshot=snapshot)
        self.complete &= steps.complete(cells, blocks)
        return blocks

    def _worksite_cells(self, st, origin, job):
        p = job.table
        if (p[0], p[2]) in self.entries or is_protected_cell(p) or overlaps_player_aabb(st["pos"], p):
            return ()
        if job.site == "side":
            return () if (p[0], p[2]) in self.reserved else (p, steps.above(p, -1), steps.above(p, 1))
        if job.site == "behind":
            behind = self.approaches.get(origin)
            if behind is None or p not in (behind, steps.above(behind, 1)):
                return ()
            return tuple(dict.fromkeys((*steps.faces(p), *steps.stance_cells(behind))))
        if (p[0], p[2]) in self.reserved or memo_for(self.state).is_blocked(p):
            return ()
        approach = origin[0], p[1], origin[2]
        return (p, *(c for c in steps.faces(p)[1:] if c != approach))

    def _worksite(self, st, origin, job, *, after_cut=False, harvest=False, cells=None, snapshot=None):
        if cells is None:
            cells = self._worksite_cells(st, origin, job)
        if not cells:
            return False
        p = job.table
        blocks = self.read(cells, snapshot=snapshot)
        if job.site == "side":
            supports = all(steps.floor(blocks[c]) for c in cells[1:])
        elif job.site == "behind":
            faces = steps.faces(p)
            supports = (steps.footing(self.approaches[origin], blocks) and all(steps.dry(blocks[c]) for c in faces)
                        and any(steps.floor(blocks[c]) for c in faces[1:]))
        else:
            supports = all(steps.dry(blocks[c]) and steps.name(blocks[c]) in mine_return._TABLE_RECESS_BACKING
                           for c in cells[1:])
        if not supports or not steps.dry(blocks[p]):
            return False
        if job.site == "recess" and not after_cut:
            block = blocks[p]
            if (steps.name(block) not in mine_return._TABLE_RECESS_ROCK or block.get("diggable") is False
                    or not _reach(self.ex, st, p, blocks, reach=DIG_EYE_REACH)):
                return False
            allowed = steps.capable_picks(steps.pick_stock(self.state), (steps.name(block),), reserve=1)
            if harvest and allowed and not steps.harvestable(self.ex, p, block, recheck=True):
                return False
            return allowed
        return steps.name(blocks[p]) in AIR and _reach(self.ex, st, p, blocks)

    def _niche(self, st, origin):
        x, y, z = origin
        sides = tuple((x + dx, y + 1, z + dz) for dx, dz in CARDINALS)
        behind = self.approaches.get(origin)
        temporary = ()
        if (behind is not None and abs(behind[1] - y) <= 1
                and abs(behind[0] - x) + abs(behind[2] - z) == 1):
            temporary = (steps.above(behind, 1), behind)
        for site, cells in (("side", sides), ("behind", temporary),
                            ("recess", (*sides, *(steps.above(p, -1) for p in sides)))):
            jobs = (PickJob(p, site) for p in cells)
            probes = [(job, None) for job in jobs if (origin, job) not in self.failed]
            snapshot = None
            if probes and has_mining_view(self.ex):
                probes = [(job, probe) for job, _ in probes if (probe := self._worksite_cells(st, origin, job))]
                snapshot = section_mining_blocks(self.ex, (p for _, probe in probes for p in probe), force=True)
            for job, probe in probes:
                if self._worksite(st, origin, job, cells=probe, snapshot=snapshot):
                    return job
        return None

    def at(self, cell, *, actual=False, existing_only=False):
        if cell in self.checked and not actual:
            return self.checked[cell]
        if not self.item:
            return None
        if self.tables is None:
            candidates = set(memo_for(self.state).stations("crafting_table"))
            if callable(getattr(self.ex.client, "find_blocks", None)):
                candidates.update(tuple(p) for p in mine_return._nearby_exit_tables(self.ex))
            self.tables = tuple(sorted(p for p in candidates if all(abs(a - b) <= 16 for a, b in zip(p, cell))))
            self.blocks = self.read(self.tables)
        st = self.st if actual else {**self.st, "pos": steps.center(cell)}
        for table in self.tables:
            job = PickJob(table, "existing")
            if (cell, job) not in self.failed and _reachable(self.ex, st, table, self.blocks):
                self.checked[cell] = job
                return job
        job = self._niche(st, cell) if self.can_place and not existing_only else None
        self.checked[cell] = job
        return job


def recover_table(guard, table, temporary):
    ex, state = guard.ex, guard.state
    st, _ = guard.landing()
    blocks = steps.read(ex, (table,))
    if not steps.complete((table,), blocks):
        raise Replan("未读到井下临时工作台") from ApiError("not_loaded", "missing table snapshot")
    if steps.name(blocks[table]) != "crafting_table":
        temporary.discard(table)
        return True
    if not _reachable(ex, st, table, blocks):
        return False
    if not (yield from guard.flow(steps.action("dig", lambda: ex.dig(
            list(table), collect=True, stop_on=steps.exit_stop_on(state)), table, reason="recover_mine_exit_table"))):
        return False
    table_name = mining_names(ex, (table,), force=True)[table]
    if not table_name or table_name == "crafting_table":
        return False
    temporary.discard(table)
    state.refresh_inventory(ex.client)
    card_hit("C-105", "返表补镐后拆回临时工作台")
    return True


def craft_pick(guard, cell, job, station, temporary):
    ex, state, item = guard.ex, guard.state, station.item
    before = state.count(item)
    if job.place and not state.count("crafting_table"):
        yield from guard.flow(mine_return._make_matching_planks(ex, state, 4))
        yield from guard.flow(craft_recipe(ex, state, "crafting_table"))
    if state.count("stick") < 2:
        if station.costs and station.costs[0] == 2:
            yield from guard.flow(mine_return._make_matching_planks(ex, state, 2))
        yield from guard.flow(craft_recipe(ex, state, "stick", goal_qty=2))
    if item == "wooden_pickaxe":
        yield from guard.flow(mine_return._make_matching_planks(ex, state, 3))

    try:
        if job.place:
            st, actual = guard.landing()
            if actual != cell or not (worksite := station._worksite(st, cell, job)):
                raise Replan("井下放台位已变化")
            if job.site == "recess":
                yield from guard.flow(prepare_mining_pick(
                    ex, state, allowed=worksite, stop_on=lambda: steps.exit_stop_on(state)))
                st, actual = guard.landing()
                if actual != cell or not station._worksite(st, cell, job, harvest=True):
                    raise Replan("井下壁龛开凿条件已变化")
                card_hit("C-105", "余镐足够时开一格干岩壁龛")
                if not (yield from guard.flow(steps.action("dig", lambda: ex.dig(
                        list(job.table), collect=False, stop_on=steps.exit_stop_on(state)), job.table,
                        reason="mine_exit_recess"))):
                    raise Replan("井下壁龛未确认")
                st, actual = guard.landing()
                if actual != cell or not station._worksite(st, cell, job, after_cut=True):
                    raise Replan("壁龛开凿后未核验干燥台位")
            if job.site == "behind":
                card_hit("C-105", "窄矿道借用已走过的身后格临时摆台")
            temporary.add(job.table)  # An interrupted receipt can still leave a table.
            if not (yield from guard.flow(steps.action("place", lambda: ex.place(
                    "crafting_table", pos=list(job.table), stop_on=steps.exit_stop_on(state)), job.table,
                    reason="mine_exit_worksite"))):
                raise Replan("井下工作台未确认放置")
        st, actual = guard.landing()
        if actual != cell or not _reachable(ex, st, job.table, steps.read(ex, (job.table,))):
            raise Replan("到台后未核验可达工位")
        with closing(guard.flow(craft_recipe(
                ex, state, item, goal_qty=before + 1, table_pos=job.table, empty_retries=1))) as flow:
            for record in flow:
                if record.get("retry") == 1:
                    card_hit("C-105", "空合成与扣料复核后仅补发一次补镐")
                yield record
    except (ApiError, Replan) as err:
        if job.table in temporary and not mine_return._is_preemption(err) and failure(err)[0] not in (
            "not_connected", "not_ready", "network", "not_loaded", "read_timeout",
        ):
            yield from recover_table(guard, job.table, temporary)
        raise
    if job.table in temporary and not (yield from recover_table(guard, job.table, temporary)):
        raise Replan("补镐后临时工作台未确认拆回")
    if state.count(item) <= before or not any(name == item for name, _ in steps.pick_stock(state)):
        raise Replan("井下补镐未确认入包")
    yield rec("mine_pick_restored", item=item, pos=list(cell))
