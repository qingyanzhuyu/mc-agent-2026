"""Long-range dry access to remembered Overworld lava, shared by bucket and casting work."""
from __future__ import annotations

from math import dist, hypot
from time import monotonic
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan
from .base import failure
from .camp_plan import empty_slot_count
from .field import LocalMoveMiss, move_local
from .items import (
    AIR, NAV_FAIL_CODES, SOLID_SUPPORT, STONE_OR_BETTER_PICKS, bare, stack_remaining_durability, total_placeable,
)
from .landmark_nav import SURFACE_LAVA_MIN_Y
from .lava_mine_route import (
    cut_lava_bank_step, dry_lava_retreat, lava_cut_plan, seal_tunnel_flow, walk_recorded_lava_route,
)
from .lava_roof import covered_source_roof, open_covered_source
from .lava_tunnel import lava_underground
from .mine_exit_steps import supported_gravity_floor
from .mine_return import is_underground_in_mine, record_mine_trail, recorded_mine_waypoints
from .mine_shaft import (
    horizontal_step, navigate_to_shaft, plug_descent_fluids, saved_shaft_route, shaft_waypoints,
)
from .mine_shelter import _picks
from .mining import (
    CARDINALS, CONSERVATION_PICKS, STAIR_GRAVITY_BLOCKS, MineStepUnsafe, _STONE_RECIPE_MATERIALS,
    _mine_column_cells, dry_footing, matches_fluid, mine_step, safe_mine_column, try_craft_spare_stone_pick,
)
from .mining_terrain import mining_block, mining_blocks
from .nav import NavRouteBlocked
from .night_shelter import is_night_shelter_window, mine_side_trip_seals, safe_for_night_work, shelter_at_stance
from .reach_check import _protected
from .recipes import _ingredient_items
from .sightline import DIG_EYE_REACH, block_cell, can_reach_block
from .voxel_cache import get_block_snapshot
from .world_memo import PUMPKIN_BLOCKS, is_lava_bucket_source, memo_for

_CATEGORY = "lava_expedition"
_COOLDOWN = 600.0
_RADIUS = 128
_MAX_SECONDS = 175.0
_DETOUR_STEPS = 8
# C-1529: a remembered source 30 blocks deep cannot be reached on the flat budget.
_BUDGET_STEP_S = 60.0
_BUDGET_STEP_BLOCKS = 16
# C-1426: a full-hunger 12.7 HP bot was refused a recorded mine route to lava, so the
# obsidian supply reported "sources exhausted" with a reachable pool on the ledger.
# 10 HP matches the regular work floor and still leaves two hits before critical.
_MIN_HP = 10
_MIN_FOOD = 6
_SEAL_RESERVE = 2
_REFIT_BLOCK_COST = 9  # Three stone, up to four planks for the table and two for sticks.
_MAX_TUNNEL_PLUGS = 16
_DRY_AIR = AIR - {"void_air"}
_ROUTE_FAILURES = frozenset(NAV_FAIL_CODES) | {"protected_region", "dig_unconfirmed", "out_of_reach"}
_RECENT_MISSES = WeakKeyDictionary()
# C-1529: the source this bot was already cutting toward when the trip budget ran out.
_RESUME: WeakKeyDictionary = WeakKeyDictionary()
_STONE_PICK_USES = 131  # Vanilla stone pickaxe max_damage, matching skills.items.
_CUTS_PER_STEP = 3  # A covered stair or 1x2 tunnel clears up to three blocks per tread.
_REPAIR_RESERVE = 24  # Upper bound of the per-trail repair allowance in _retreat_budget.
_PLANK_ITEMS = _ingredient_items("#planks")
_LOG_ITEMS = _ingredient_items("#logs")


class _RouteMiss(Replan):
    pass


def expedition_cooling(memo, source):
    return memo.is_blocked(source, category=_CATEGORY, error_code="deep_lava_cooldown",
                           unreachable_cooldown_s=_COOLDOWN)


def _memo_sources(memo, here, *, pools=()):
    covered = {source for pool in pools if pool.sky is False for source in pool.sources
               if source[1] >= SURFACE_LAVA_MIN_Y}
    seen = set()
    # C-1529: a fresh pool read is a confirmed source even without a resource entry; the
    # diamond-layer scan registers many cells only in the lava ledger.
    for pool in pools:
        for pos in pool.sources:
            if pos[1] >= SURFACE_LAVA_MIN_Y and pool.sky is not False:
                continue  # Open surface lava keeps its landmark route, not a mine expedition.
            if (pos not in seen and -64 <= pos[1]
                    and hypot(here[0] - pos[0], here[2] - pos[2]) <= _RADIUS
                    and not expedition_cooling(memo, pos)):
                seen.add(pos)
                yield pos, False
    for category in ("lava_source", "lava"):
        max_y = SURFACE_LAVA_MIN_Y - 1 if category == "lava_source" else 0
        for entry in memo.query(category):
            pos = entry.pos
            if (entry.block == "lava" and pos not in seen and -64 <= pos[1]
                    and (pos[1] <= max_y or (category == "lava_source" and pos in covered))
                    and hypot(here[0] - pos[0], here[2] - pos[2]) <= _RADIUS
                    and not expedition_cooling(memo, pos)):
                seen.add(pos)
                yield pos, category != "lava_source"


def has_memo_lava_expedition(state, status):
    if bare(status.get("dimension")) != "overworld" or not _picks(state, 1):
        return False
    memo = memo_for(state)
    return next(_memo_sources(memo, block_cell(status["pos"]), pools=memo.lava_pools()), None) is not None


def _saved_route(state, memo):
    shaft = memo.get_mine_shaft()
    return saved_shaft_route(shaft) or (shaft_waypoints(state, shaft, target_y=-64) if shaft else [])


def _leads(state, status, excluded, *, bucket, only_source=None):
    here = block_cell(status["pos"])
    memo = memo_for(state)
    route = _saved_route(state, memo)
    tails = [block_cell(trail[-1]) for trail in recorded_mine_waypoints(state) if trail]
    pools = memo.lava_pools(origin=status)
    leads = {}
    for pos, tentative in _memo_sources(memo, here, pools=pools if bucket else ()):
        if ((only_source is None or pos == only_source) and pos not in excluded
                and (not bucket or not memo.lava_cooling(pos))):
            leads.setdefault(pos, tentative)
    if not leads:
        return [], route
    # Keep the existing route cost for legacy leads within each verified tier.
    priority = {p: rank for pool in pools
                if (rank := {"good": 0, "confirmed": 1}.get(pool.status)) is not None
                for p in pool.sources}
    starts = [here, *tails, *route]
    ordered = sorted(leads, key=lambda p: (priority.get(p, 2), leads[p], min(dist(t, p) for t in starts),
                                           dist(here, p), p))
    resume = _RESUME.get(state)
    if resume in ordered:
        ordered.remove(resume)
        ordered.insert(0, resume)
        card_hit("C-1529", f"续挖上一趟保留通路的岩浆 {resume}，不换目标也不从地面重来")
    return ordered, route


def _underground(ex, state):
    return lava_underground(state, ex) or is_underground_in_mine(ex, state)


def _night(status):
    return status.get("is_day") is False or is_night_shelter_window(status)


def can_depart_for_memo_lava(ex, state, st):
    return not _night(st) or _underground(ex, state)


def _ready(state, st, ex):
    ready = (bare(st.get("dimension")) == "overworld" and st.get("pos") and st.get("ready") is True
             and st.get("on_ground") is True and st.get("food", 0) >= _MIN_FOOD and st.get("health", 0) >= _MIN_HP
             and st.get("alive") is not False
             and not any(st.get(flag) for flag in ("in_water", "submerged", "in_lava", "on_fire", "in_vehicle"))
             and not state.safety_intent and safe_for_night_work(state, st, clear_dist=8.0, min_hp=_MIN_HP,
                                                                client=ex.client))
    if ready and st.get("health", 0) < 14:
        card_hit("C-1426", "血量 10~13 吃饱且无近敌，仍放行已登记岩浆远征补门框黑曜石")
    return ready


def _pause(reason, *, delay=2.0):
    return EnvBlocked(reason, missing_predicate="deep_lava_route", searched_volume="128 格内的地下岩浆台账",
                      wake_on="cooldown", retry_after_s=delay)


def _miss(memo, source, reason):
    recent = _RECENT_MISSES.setdefault(memo, {})
    now = monotonic()
    times = [t for t in recent.get(source, ()) if now - t < _COOLDOWN]
    times.append(now)
    cooled = len(times) >= 3
    if cooled:
        recent.pop(source, None)
        card_hit("C-1218", f"岩浆路线 {source} 在 600 秒内三次失败，冷却并换源")
    else:
        recent[source] = times
    if len(times) == 1:
        memo.forget_seen(_CATEGORY, source)
    memo.mark_unreachable(source, category=_CATEGORY, block="lava",
                          error_code="deep_lava_cooldown" if cooled else "deep_lava_route_miss")
    card_hit("C-1140", f"放弃岩浆 {source}（{len(times)}/3）：{reason}" + ("；冷却 600 秒" if cooled else ""))
    return cooled


def _steps(here, source, dy, *, bypass=False, compact=False):
    x, y, z = here

    def rank(p):
        # A lateral cut must rank ahead of backtracking when the direct edge is blocked.
        distance = hypot(p[0] - source[0], p[2] - source[2]) if bypass else _gap(p, source)
        # For a covered source directly below, prefer circling in a Manhattan
        # tie. A straight outward cut leaves its own treads blocking the way back.
        radial = (p[0] - source[0]) ** 2 + (p[2] - source[2]) ** 2 if compact else 0
        return (max(0, 3 - distance) if dy < 0 else 0, distance, radial)

    return sorted(((x + dx, y + dy, z + dz) for dx, dz in CARDINALS), key=rank)


def _gap(a, b):
    return abs(a[0] - b[0]) + abs(a[2] - b[2])


def _boxed_by_fluid_or_void(ex, here):
    sides = [((x, y - 1, z), (x, y, z), (x, y + 1, z)) for x, y, z in _steps(here, here, 0)]
    snap = mining_blocks(ex, (cell for side in sides for cell in side), force=True)

    def hazardous(cell):
        block = snap.get(cell) or {}
        return matches_fluid(block) or bare(block.get("name")) == "void_air"

    return all(any(map(hazardous, side)) for side in sides)


def _return_prefix(state, here, saved):
    """Include previously walked branch treads in the repair allowance on resume."""
    if here in saved:
        return ()
    prefix = ()
    for path in recorded_mine_waypoints(state):
        cells = list(map(block_cell, path))
        if here not in cells:
            continue
        end = cells.index(here)
        start = next((i for i in range(end - 1, -1, -1) if cells[i] in saved), 0) if saved else 0
        if end - start > len(prefix):
            prefix = cells[start:end]
    return prefix


def _pick_uses(state, names):
    """Remaining uses of named picks, excluding the offhand mirror."""
    inv = state.inventory
    offhand = (inv.get("offhand") or {}).get("slot")
    total = 0
    for row in inv.get("items") or ():
        if (not isinstance(row, dict) or bare(row.get("name")) not in names
                or (offhand is not None and row.get("slot") == offhand)):
            continue
        total += max(0, stack_remaining_durability(row) or 0)
    return total


def _refit_capacity(state):
    """Stone picks craftable in place from stone, sticks and planks/logs, table included once."""
    by_stone = sum(state.count(item) for item in _STONE_RECIPE_MATERIALS) // 3
    if by_stone <= 0:
        return 0
    planks = (sum(state.count(item) for item in _PLANK_ITEMS)
              + 4 * sum(state.count(item) for item in _LOG_ITEMS))
    if not state.count("crafting_table"):
        planks -= 4  # The first refit also makes the table, which the craft reclaims.
    if planks < 0:
        return 0
    by_wood = (state.count("stick") + (planks // 2) * 4) // 2
    capacity = min(by_stone, by_wood)
    if (slots := empty_slot_count(state)) is not None:
        capacity = min(capacity, slots)
    return max(0, capacity)


def _route_cut_estimate(start, source, saved=()):
    """Plain-block cuts to reach the bank; a recorded descent is walked, not cut."""
    if saved and abs(start[1] - source[1]) > 2:
        near = min(saved, key=lambda p: (_gap(p, source) + abs(p[1] - source[1]), abs(p[1] - source[1])))
        steps = _gap(near, source) + abs(near[1] - source[1])
    else:
        steps = _gap(start, source) + abs(start[1] - source[1])
    return _CUTS_PER_STEP * steps


class _Expedition:
    def __init__(self, ex, state, status, *, bucket=False):
        self.ex, self.state = ex, state
        self.bucket = bucket
        self.excavated = False
        self.reserve_iron = False
        self.refits_left = _refit_capacity(state) if bucket else 0
        self.refits_done = 0
        self._iron_reserve_hit = False
        self.scope, self.epoch = state.world_scope(), ex._preempt_epoch
        self.hp = status["health"]
        self.underground = _underground(ex, state)
        self.deadline = monotonic() + _MAX_SECONDS
        self.seals = set(mine_side_trip_seals(state, status))
        self.exit_uses = (shelter_at_stance(state, status) or {}).get("exit_pick_uses", 0)
        self.plugs_left = _MAX_TUNNEL_PLUGS
        self.roof_cuts: set[tuple[int, int, int]] = set()

    def check(self, st, here=None):
        if (self.state.world_scope() != self.scope or self.ex._preempt_epoch != self.epoch
                or not _ready(self.state, st, self.ex) or st["health"] < self.hp
                or (here is not None and block_cell(st["pos"]) != here)):
            raise Replan("地下岩浆远征站位、安全状态或维度变化")
        if _night(st) and not self.underground:
            self.underground = _underground(self.ex, self.state)
            if not self.underground:
                raise _pause("天黑后不从地面出发去地下岩浆", delay=30.0)
        if monotonic() >= self.deadline:
            raise _pause("地下岩浆远征达到本趟预算，保留已走通路供续挖")

    def prepare_budget(self, start, source, saved=()):
        """Decide the long-trip pick budget before the first cut, not after 100 wasted blocks."""
        state = self.state
        self.reserve_iron = False
        if not self.bucket:
            self.refits_left = 0
            return
        state.invalidate_inventory()
        state.refresh_inventory(self.ex.client)
        self.refits_left = _refit_capacity(state)
        cuts = _route_cut_estimate(start, source, saved)
        if cuts <= _STONE_PICK_USES:
            return
        need = cuts + _REPAIR_RESERVE
        cheap = _pick_uses(state, CONSERVATION_PICKS)
        shortfall = max(0, need - cheap)
        refits = 0 if shortfall == 0 else -(-shortfall // _STONE_PICK_USES)
        refit_blocks = _REFIT_BLOCK_COST + 3 * (refits - 1) if refits else 0
        stock = total_placeable(state)
        if ((cheap or refits) and refits <= self.refits_left
                and stock >= _SEAL_RESERVE + refit_blocks):
            if self._has_exit_pick_backup():
                if state.count("iron_pickaxe"):
                    card_hit("C-1628", "高阶镐覆盖出口与修路耐久，长距装桶远征不扣留铁镐")
            else:
                self.reserve_iron = True
                card_hit("C-1547", f"长距装桶远征预计开凿 {cuts} 次：铁镐保留，石镐 {cheap} 次+就地补 {refits} 把")
            return
        if _pick_uses(state, {"iron_pickaxe"}) >= need + self.exit_uses:
            return  # The only iron pick still covers the whole trip and the shelter exit.
        card_hit("C-1547", f"长距装桶远征出发前拦下：预计开凿 {cuts} 次，石镐 {cheap} 次+可补 {self.refits_left} 把")
        raise _pause(f"地下岩浆远征出发前预算不足：预计开凿 {cuts} 次，石镐最多 {cheap} 次"
                     f"（可就地补 {self.refits_left} 把），保留唯一铁镐", delay=60.0)

    def _has_exit_pick_backup(self):
        return (_pick_uses(self.state, ("diamond_pickaxe", "netherite_pickaxe"))
                >= self.exit_uses + _REPAIR_RESERVE)

    def _retreat_budget(self, trail_len, cuts, *, allow_refit=False):
        # A verified tread can be walked again; only reserve wear for repairs and the shelter exit.
        repair = min(_REPAIR_RESERVE, max(4, trail_len // 4))
        reserve_iron = self.reserve_iron and not self._has_exit_pick_backup()
        inv = self.state.inventory
        offhand = (inv.get("offhand") or {}).get("slot")
        allowed = set()
        total = best = reserved_iron = 0
        for row in inv.get("items") or ():
            if (not isinstance(row, dict) or (name := bare(row.get("name"))) not in STONE_OR_BETTER_PICKS
                    or (offhand is not None and row.get("slot") == offhand)):
                continue
            if (left := stack_remaining_durability(row) or 0) <= 0:
                continue
            if reserve_iron and name == "iron_pickaxe":
                reserved_iron += left
                if not self._iron_reserve_hit:
                    self._iron_reserve_hit = True
                    card_hit("C-1547", f"长距装桶远征把铁镐剩余 {left} 次耐久移出普通开凿预算")
                continue
            if self.reserve_iron and not reserve_iron and name == "iron_pickaxe" and name not in allowed:
                card_hit("C-1628", "复核高阶镐足够返程，铁镐纳入巷道开凿预算")
            allowed.add(name)
            total += left
            best = max(best, left)
        need = cuts + repair + (0 if reserve_iron else self.exit_uses)
        if reserve_iron:
            need += max(0, self.exit_uses - reserved_iron)
        stock = total_placeable(self.state)
        if total < need or stock < _SEAL_RESERVE:
            if (allow_refit and stock >= _SEAL_RESERVE + _REFIT_BLOCK_COST
                    and empty_slot_count(self.state) != 0):
                return frozenset()
            raise _pause("地下岩浆远征保留封口材料和出口镐耐久", delay=30.0)
        if cuts and best < self.exit_uses + 2 * trail_len + cuts:
            card_hit("C-1244", "单镐不够旧预留，合计耐久足够本步开凿与有界返程")
        return frozenset(allowed)

    def _budget_for_step(self, here, trail_len, cuts):
        state, ex = self.state, self.ex
        refit = self.bucket and cuts > 0 and self.refits_left > 0
        allowed = self._retreat_budget(trail_len, cuts, allow_refit=refit)
        if allowed:
            return allowed
        self.check(state.refresh_status(ex.client, max_age_s=0), here)
        # Replenish while a stone pick still has spare uses; stock and slots were checked above.
        made = yield from try_craft_spare_stone_pick(ex, state, replace_worn=True)
        self.check(state.refresh_status(ex.client, max_age_s=0), here)
        state.refresh_inventory(ex.client)
        allowed = self._retreat_budget(trail_len, cuts)
        if made:
            self.refits_left = max(0, self.refits_left - 1)
            self.refits_done += 1
            card_hit("C-1339", "装桶远征就地补石镐，重新确认开凿和返程耐久")
            if self.refits_done > 1:
                card_hit("C-1547", f"长距装桶远征第 {self.refits_done} 次就地补石镐，铁镐仍保留")
        else:
            self.refits_left = 0
        return allowed

    def _work_bank(self, status, here, source, trail):
        ex = self.ex
        gap = _gap(here, source)
        if not 1 <= gap <= 3 or not 0 <= here[1] - source[1] <= 2:
            return False
        reach = DIG_EYE_REACH if self.bucket else 3.75
        if (not dry_footing(ex, here, SOLID_SUPPORT)
                or not can_reach_block(ex, status, source, reach=reach, passable=_DRY_AIR, reject_waterlogged=True,
                                       read_block=lambda p: mining_block(ex, p, force=True))):
            return False
        block = get_block_snapshot(ex.client, source, force=True)
        name = bare(block.get("name"))
        if name in ("", "unknown", "occluded"):
            return False
        if name != "lava" or not is_lava_bucket_source(name, block.get("properties")):
            raise _RouteMiss("近场复查未确认记忆源格仍是静止岩浆")
        allowed_sources = (source,)
        if len(trail) > 1:
            retreat = dry_lava_retreat(ex, here, trail[-2], allowed_sources=allowed_sources)
        else:
            retreat = any(dry_lava_retreat(ex, here, p, allowed_sources=allowed_sources)
                          for dy in (0, 1, -1) for p in _steps(here, source, dy) if _gap(p, source) > 1)
        if retreat and gap > 1:
            card_hit("C-1244", "两到三格外已确认眼距、视线和干燥退路，不再凿近")
        return retreat

    def _open_roof(self, status, here, source, trail):
        """C-1556: a covered source is invisible, not unreachable; cut its cover once."""
        ex, state = self.ex, self.state
        if not self.bucket or source in self.roof_cuts:
            return False
        if not 1 <= here[1] - source[1] <= 2 or not dry_footing(ex, here, SOLID_SUPPORT):
            return False
        if len(trail) < 2 or not dry_lava_retreat(ex, here, trail[-2], allowed_sources=(source,)):
            return False
        if covered_source_roof(ex, status, source) is None:
            return False
        allowed = yield from self._budget_for_step(here, len(trail), 1)
        if not (yield from open_covered_source(
            ex, state, status, source,
            allowed_picks=allowed,
            protected=lambda cell: _protected(state, cell) or cell in self.seals,
        )):
            return False
        self.roof_cuts.add(source)
        card_hit("C-1556", f"岩浆源 {source} 在脚下一格且被整块岩体封顶，从干地侧挖开盖板再装桶")
        return True

    def _try_step(self, here, step, source, *, protected, trail_len, surface):
        ex, state = self.ex, self.state
        y = step[1]
        allowed_sources = (source,)
        if y < here[1]:
            cuts = [(step[0], y + dy, step[2]) for dy in range(3)]
            if any(protected(p) for p in cuts):
                return False
            if not safe_mine_column(ex, step, force=True, surface=surface):
                state.refresh_inventory(ex.client)
                if total_placeable(state) <= _SEAL_RESERVE:
                    return False
                keep = {p for p in _mine_column_cells(step) if protected(p)}
                yield from plug_descent_fluids(
                    ex, state, here, step, protected=keep, max_blocks=1, allow_scoop=False,
                    guard=lambda st, _: self.check(st, here) is None,
                )
                if not safe_mine_column(ex, step, force=True, surface=surface):
                    return False
            cuts = [p for p in cuts if bare(mining_block(ex, p).get("name")) not in _DRY_AIR]
        else:
            plan = lava_cut_plan(ex, here, step, allowed_sources=allowed_sources)
            if plan is None:
                return False
            cuts, flows = plan
            if any(protected(p) for p in (*cuts, *flows)):
                return False
            if flows:
                state.refresh_inventory(ex.client)
                yield from self._budget_for_step(here, trail_len, len(cuts))
                if len(flows) > min(self.plugs_left, total_placeable(state) - _SEAL_RESERVE):
                    return False
                for cell in flows:
                    self.plugs_left -= 1  # An unconfirmed placement may still consume a block.
                    if not (yield from seal_tunnel_flow(ex, state, here, cell, self.check)):
                        return False
                    self.seals.add(cell)
                plan = lava_cut_plan(ex, here, step, allowed_sources=allowed_sources)
                if plan is None or plan[1] or any(protected(p) for p in plan[0]):
                    return False
                cuts = plan[0]
        state.refresh_inventory(ex.client)
        allowed = yield from self._budget_for_step(here, trail_len, len(cuts))

        def before_action(st, cut):
            self.check(st, here)
            if cut is not None and (cut not in cuts or protected(cut)):
                raise MineStepUnsafe("cut", "开凿目标变化或会破坏回程支撑")
            self._retreat_budget(trail_len, int(cut is not None))
            if y == here[1] and cut is None and not dry_lava_retreat(ex, step, here, allowed_sources=allowed_sources):
                raise MineStepUnsafe("cut", "横巷移步前未确认可逆的干燥退路")

        def before_dig(_):
            yield from ()
            return total_placeable(state) >= _SEAL_RESERVE

        if y > here[1]:
            if not (yield from cut_lava_bank_step(
                ex, state, here, step, cuts, allowed, before_action, self.check, allowed_sources=allowed_sources,
            )):
                return False
        elif y < here[1]:
            yield from mine_step(ex, state, step, allowed_picks=allowed, before_action=before_action,
                                 before_dig=before_dig, collect_ores=(), plug_caves=False,
                                 strict=True, explicit_pick=True, surface=surface)
        else:
            yield from horizontal_step(ex, state, step, allowed_picks=allowed, before_action=before_action,
                                       before_dig=before_dig, avoid_caves=False, plug_caves=False,
                                       allowed_fluids=allowed_sources)
            if cuts:
                card_hit("C-1220", f"挖通并走入朝岩浆 {source} 的一格 1×2 横巷")
        if cuts and self.bucket and not self.excavated:
            self.excavated = True
            card_hit("C-1304", f"沿安全阶梯或横巷开凿，从 {here} 走到干燥落点 {step} 去装桶")
        return True

    def _leave_surface_entry(self, here, source):
        """Dry footing that is safe to stand on may not be a valid mining tread."""
        ex, state = self.ex, self.state
        x, y, z = here
        floor = (x, y - 1, z)
        block = mining_block(ex, floor, force=True)
        name = bare(block.get("name"))
        gravity = name in STAIR_GRAVITY_BLOCKS
        pumpkin = name in PUMPKIN_BLOCKS
        if not gravity and not pumpkin:
            return here

        def check_start(st):
            self.check(st, here)
            if (not dry_footing(ex, here, frozenset({name}), surface=True, force=True)
                    or (gravity and not supported_gravity_floor(
                        lambda cells: mining_blocks(ex, cells, force=True),
                        floor, mining_block(ex, floor, force=True)))):
                raise Replan("岩浆远征离开非矿梯起点前未确认承重与净空")

        # A pumpkin on top of the terrain typically needs a one-block step down.
        grades = (0, -1) if pumpkin else (0,)
        for stand in (cell for dy in grades for cell in _steps(here, source, dy)):
            sx, sy, sz = stand
            if not dry_footing(ex, stand, SOLID_SUPPORT, surface=True, force=True):
                continue
            if sy < y and bare(mining_block(ex, (sx, y + 1, sz), force=True).get("name")) not in _DRY_AIR:
                continue
            try:
                arrived = yield from move_local(
                    ex, state, (sx + 0.5, sy, sz + 0.5), rng=0, max_distance=2, retries=0,
                    stop_on=("hurt", "death"), check_start=check_start, allow_surface_snow=True,
                )
            except LocalMoveMiss:
                break  # Don't chain moves from an unverified landing.
            self.check(arrived, stand)
            if dry_footing(ex, stand, SOLID_SUPPORT, surface=True, force=True):
                if pumpkin:
                    card_hit("C-1398", "从南瓜顶转到已复核的干燥实地，再开始岩浆远征")
                else:
                    card_hit("C-1333", "岩浆远征从干燥沙砾岸短移到实底后再开挖")
                return stand
            break
        if pumpkin:
            card_hit("C-1398", "南瓜顶无可用起步地，暂停远征而不冷却岩浆源")
        raise EnvBlocked("岩浆远征附近未确认可开挖的干燥实底，先离开当前落脚点",
                         missing_predicate="lava_dry_shore", searched_volume="起点四个相邻方向",
                         wake_on="chunk_moved")

    def route(self, start, source, saved, *, bypass=None, from_rendezvous=False):
        ex, state = self.ex, self.state
        target_y = source[1] + 1
        here = start
        remaining = hypot(source[0] - start[0], source[2] - start[2])
        extra = _BUDGET_STEP_S * int(remaining // _BUDGET_STEP_BLOCKS)
        if extra:
            # C-1529: keep the base budget and add one minute per 16 blocks still to cut.
            self.deadline = max(self.deadline, monotonic() + _MAX_SECONDS + extra)
            card_hit("C-1529", f"地下岩浆还有 {remaining:.0f} 格，本趟预算按剩余距离放宽 {extra:.0f} 秒")
        compact = self.bucket and source[1] >= SURFACE_LAVA_MIN_Y
        if saved and bypass is None and not from_rendezvous and abs(here[1] - source[1]) > 2:
            endpoint = min(saved, key=lambda p: (abs(p[1] - target_y), dist(p, source)))
            entry = saved[0]
            if (abs(here[1] - target_y) > abs(endpoint[1] - target_y)
                    and hypot(entry[0] - here[0], entry[2] - here[2]) <= _RADIUS):
                if ((here in saved and saved.index(here) <= saved.index(endpoint))
                        or (not self.underground and not _night(state.st))):
                    card_hit("C-1140", f"沿登记矿井 {entry} 下到 Y={endpoint[1]}")
                    try:
                        yield from navigate_to_shaft(ex, state, target_y=endpoint[1], max_dist=_RADIUS,
                                                     travel_guard=self.check)
                    except NavRouteBlocked:
                        pass  # Fall back to a fresh staircase from the last confirmed dry tread.
                elif self.underground:
                    yield from walk_recorded_lava_route(ex, state, source, approach_y=target_y,
                                                        check_status=self.check)
                here = block_cell(state.st["pos"])
                if here != start:
                    self.underground = self.underground or here in saved[1:] or _underground(ex, state)
        if not self.underground:
            here = yield from self._leave_surface_entry(here, source)
        # Aim above the lava. At source height, keep cutting flat until a dry
        # bank is reachable or the upper sill is close enough to climb.
        layer = target_y if here[1] > source[1] + 2 else max(here[1], target_y)
        trail = [here]
        visited = {here}
        prefix = _return_prefix(state, here, set(saved))
        visited.update(prefix)
        supports = {(here[0], here[1] - 1, here[2])}
        supports.update((x, y - 1, z) for x, y, z in saved)
        if bypass is not None:
            supports.update((x, y - 1, z) for x, y, z in bypass.retreat)
        supports.update((x, y - 1, z) for x, y, z in prefix)
        surface = not self.underground
        best_gap, detour_steps = abs(here[0] - source[0]) + abs(here[2] - source[2]), 0
        if here[1] > layer:
            card_hit("C-1140", f"从 {here} 安全新挖下阶到 Y={layer}")
        try:
            while True:
                here = trail[-1]
                y = here[1]
                status = state.refresh_status(ex.client, max_age_s=0)
                self.check(status, here)
                if self._work_bank(status, here, source, trail):
                    card_hit("C-1140", f"抵达可工作干燥站位 {here}，重新确认岩浆源 {source}")
                    return
                if (yield from self._open_roof(status, here, source, trail)):
                    status = state.refresh_status(ex.client, max_age_s=0)
                    self.check(status, here)
                    if self._work_bank(status, here, source, trail):
                        card_hit("C-1556", f"挖开有顶岩浆源 {source} 的盖板后，{here} 成为可装桶岸位")
                        return
                descending = y > layer
                rising = y < source[1] or (y == source[1] and _gap(here, source) <= 4)
                grades = (-1, 0) if descending else (1, 0) if rising else (0,)

                def protected(p):
                    return p in supports or p in self.seals or p == source or _protected(state, p)

                landing = None
                for dy in grades:
                    for step in _steps(here, source, dy, bypass=bypass is not None, compact=compact):
                        if step in visited or step[::2] == source[::2]:
                            continue
                        if bypass is not None and here in bypass.edge and step in bypass.edge:
                            continue
                        try:
                            if not (yield from self._try_step(
                                here, step, source, protected=protected, trail_len=len(prefix) + len(trail),
                                surface=surface and len(trail) <= 3,
                            )):
                                continue
                        except MineStepUnsafe as err:
                            if err.stage != "cut" or block_cell(state.st["pos"]) != here:
                                raise
                            continue
                        landing = step
                        break
                    if landing is not None:
                        break
                if landing is None:
                    reason = ("周围没有可逆、干燥的开凿落点" if _boxed_by_fluid_or_void(ex, here)
                              else "通路未通过承重、流体、净空或回程复核")
                    raise _RouteMiss(f"{here} {reason}")
                status = state.refresh_status(ex.client, max_age_s=0)
                self.check(status, landing)
                trail.append(landing)
                visited.add(landing)
                supports.add((landing[0], landing[1] - 1, landing[2]))
                gap = _gap(landing, source)
                if landing[1] != y:
                    self.underground = self.underground or not surface or _underground(ex, state)
                    best_gap, detour_steps = gap, 0
                elif gap < best_gap:
                    best_gap, detour_steps = gap, 0
                else:
                    detour_steps += 1
                    if detour_steps > _DETOUR_STEPS:
                        raise _RouteMiss(f"{landing} 附近绕行未能继续接近岩浆")
                if len(trail) >= 384:
                    raise _RouteMiss("地下岩浆通路达到最大安全长度")
        finally:
            record_mine_trail(state, trail, scope=self.scope, extend=True, dry_descent=True, surface_entry=surface,
                              saved_route=saved, allow_level=True, allow_rise=True)


def _try_route(trip, source, saved, *, bypass=None, from_rendezvous=False):
    state = trip.state
    start = block_cell(state.st["pos"])
    memo = memo_for(state)
    try:
        yield from trip.route(start, source, saved, bypass=bypass, from_rendezvous=from_rendezvous)
    except Replan as err:
        code, detail = failure(err)
        if (not isinstance(err, (_RouteMiss, MineStepUnsafe, NavRouteBlocked)) and code not in _ROUTE_FAILURES
                or detail.get("interrupted_by") or detail.get("dimension_changed")):
            raise
        trip.check(state.st)
        if trip.bucket:
            memo.cool_lava_source(source, cooldown_s=_COOLDOWN)
            card_hit("C-1304", f"装桶路线 {source} 不通，仅冷却该源格并换线索：{err}")
            return False
        # A quarantined tread is a source-specific route miss, not a failed pool worksite.
        if bypass is None:
            memo.record_lava_failure(source)
        if _miss(memo, source, str(err)):
            return False
        raise _pause(f"记忆岩浆 {source} 暂不可达，将重试：{err}") from err
    memo.forget_seen(_CATEGORY, source)
    if recent := _RECENT_MISSES.get(memo):
        recent.pop(source, None)
    return True


def try_opportunistic_route(ex, state, source):
    """C-1529: one bounded enclosed tunnel from the current stance to a remembered source.

    Reuses the expedition's cut plan (it allows the target lava block in the final
    shell), records the walked tunnel for the next trip, and never starts a surface
    landmark walk. A budget or route miss is a soft False for the calling mining loop.
    """
    st = state.refresh_status(ex.client, max_age_s=0)
    if not _ready(state, st, ex):
        return None
    trip = _Expedition(ex, state, st, bucket=True)
    saved = _saved_route(state, memo_for(state))
    try:
        if not (yield from _try_route(trip, source, saved)):
            return None
    except EnvBlocked as err:
        if err.missing_predicate != "deep_lava_route":
            raise
        _RESUME[state] = source
        card_hit("C-1529", f"顺路岩浆巷道在 {source} 前停下，保留已走通路供下一趟续挖")
        return None
    return state.refresh_status(ex.client, max_age_s=0)


def bypass_memo_lava_edge(ex, state, source, stall):
    """Start the safe cut at the verified landing, without entering the shaft again."""
    st = state.st
    if not _ready(state, st, ex):
        raise Replan("岩浆矿道旁路未确认安全状态")
    trip = _Expedition(ex, state, st)
    return (yield from _try_route(trip, source, _saved_route(state, memo_for(state)), bypass=stall))


def visit_memo_lava(ex, state, work, *, excluded=(), bucket=False, only_source=None):
    """Reach a verified bank; bucket work cools a missed source without waiting to try its neighbor."""
    # An exact source from a surface rendezvous already has a nearby departure.
    st = state.refresh_status(ex.client, max_age_s=0)
    if not _ready(state, st, ex) or not _picks(state, 1):
        return False
    leads, saved = _leads(state, st, excluded, bucket=bucket, only_source=only_source)
    if not leads:
        return False
    trip = _Expedition(ex, state, st, bucket=bucket)
    if _night(st) and not trip.underground:
        return False
    cooled = False
    deferred = None
    for source in leads[:3]:
        st = state.refresh_status(ex.client, max_age_s=0)
        trip.check(st)
        start = block_cell(st["pos"])
        distance = hypot(start[0] - source[0], start[2] - source[2])
        if source in excluded or distance > _RADIUS:
            continue
        if source[1] > 0:
            card_hit("C-1273", "对已观测的零层以上地下岩浆走干燥远征路线")
        card_hit("C-1140", f"选择记忆岩浆 {source}，水平距 {distance:.1f} 格，Y={source[1]}")
        if bucket and source[1] >= SURFACE_LAVA_MIN_Y:
            card_hit("C-1364", "高海拔有顶源格转地下干燥阶梯，保留装桶安全复核")
        try:
            trip.prepare_budget(start, source, saved)
        except EnvBlocked as err:
            deferred = deferred or err
            card_hit("C-1547", f"装桶远征出发前跳过 {source}：开凿预算不足，保留唯一铁镐")
            continue
        try:
            routed = yield from _try_route(trip, source, saved, from_rendezvous=only_source is not None)
        except EnvBlocked as err:
            if err.missing_predicate == "deep_lava_route":
                _RESUME[state] = source
                card_hit("C-1529", f"本趟在 {source} 前用完预算，下一趟从保留巷道续挖")
            raise
        if not routed:
            cooled = True
            continue
        if (yield from work(source)):
            _RESUME.pop(state, None)
            return True
        card_hit("C-1140", f"已到 {source}，现有装桶/浇铸安全检查未产出")
        if bucket:
            trip.check(state.refresh_status(ex.client, max_age_s=0))
            memo_for(state).cool_lava_source(source, cooldown_s=_COOLDOWN)
            card_hit("C-1304", "已到岸但无法安全取浆，仅冷却所试源格")
            cooled = True
    if deferred is not None and not cooled:
        raise deferred
    if cooled and only_source is not None:
        raise _pause("有顶岩浆通路未确认，稍后继续其他台账线索")
    if cooled and any(p not in excluded for p in leads[3:]):
        raise _pause("本趟已复核三处地下岩浆，稍后继续其他台账线索")
    if cooled:
        raise _pause("当前地下岩浆备选已耗尽，等待源格冷却", delay=_COOLDOWN)
    return False
