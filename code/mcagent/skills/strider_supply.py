"""Material checks and local equipment preparation for the strider boost skill."""
from __future__ import annotations

from collections.abc import Callable, Generator, Mapping

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Executor, Replan, State
from .base import failure, rec
from .field import place_block, scan_blocks
from .items import AIR, NAV_FAIL_CODES, SkillTerrain, bare, is_safe_solid_floor, standing_cells
from .mine_return import _make_matching_planks, _plank_types
from .mining import CARDINALS
from .observations import refresh_inventory
from .reach import _is_preemption
from .recipes import RECIPES, _table_position, craft_recipe, crafting_table_unavailable
from .sightline import (
    DIG_EYE_REACH, STATION_EYE_REACH, Cell, block_cell, can_reach_block, eye_to_block_dist, feet_pos,
)
from .workstations import reclaim_field_station
from .world_memo import memo_for

_FUNGUS = "warped_fungus"
_STEERING_ROD = "warped_fungus_on_a_stick"
_ROD_INPUTS = dict(RECIPES["fishing_rod"].ingredients)
_ROD_STICKS, _ROD_STRING = _ROD_INPUTS["stick"], _ROD_INPUTS["string"]


def in_strider(state: State) -> bool:
    vehicle = state.st.get("in_vehicle")
    name = vehicle.get("name") or vehicle.get("type") if isinstance(vehicle, Mapping) else vehicle
    return bare(name).lower() == "strider"


def strider_saddle_supplied(state: State) -> bool:
    return bool(state.count("saddle")) or all(state.count(item) >= qty for item, qty in RECIPES["saddle"].ingredients)


def strider_rod_supplied(state: State) -> bool:
    if state.count(_STEERING_ROD) or state.count("fishing_rod"):
        return True
    if state.count("string") < _ROD_STRING:
        return False
    short = _ROD_STICKS - state.count("stick")
    return short <= 0 or state.count("bamboo") >= 2 * short or max(_plank_types(state)) >= 2


def _needs_saddle(state: State, dim: str) -> bool:
    return not (state.count("saddle") or in_strider(state)
                or memo_for(state).has_landmark("saddled_strider", dimension=dim))


def supply_blocker(state: State, dim: str) -> str:
    if not strider_rod_supplied(state):
        return "缺少诡异菌钓竿或用于制作钓竿的木棍与线"
    if not (state.count(_STEERING_ROD) or state.count(_FUNGUS) or dim == "the_nether"):
        return "缺少诡异菌，需携带诡异菌或在下界采收"
    if not strider_saddle_supplied(state) and _needs_saddle(state, dim):
        return "缺少鞍或合成鞍所需的三块皮革和一枚铁锭，且未骑乘或记录已上鞍炽足兽"
    return ""


def _dry_supply_stance(ex: Executor, st: dict) -> None:
    x, y, z = block_cell(feet_pos(st))
    if (st.get("on_ground") is not True or any(st.get(k) for k in (
        "in_water", "in_lava", "submerged", "on_fire", "in_vehicle",
    )) or not _dry_floor(SkillTerrain(ex, ((x, y - 1, z),), fresh=True), (x, y, z))):
        raise Replan("炽足兽备料前未确认干燥承重站位")


def _dry_floor(terrain: SkillTerrain, pos: Cell) -> bool:
    x, y, z = pos
    return is_safe_solid_floor(terrain.name((x, y - 1, z)))


def _dry_fungus_site(ex: Executor, pos: Cell) -> bool:
    x, y, z = pos
    terrain = SkillTerrain(ex, standing_cells((pos,)), fresh=True)
    return _dry_floor(terrain, pos) and terrain.is_clear((x, y + 1, z)) and terrain.name(pos) == _FUNGUS


def _harvest_fungus(ex: Executor, state: State, check):
    _dry_supply_stance(ex, check())
    scan = scan_blocks(ex, state, _FUNGUS, radius=32, limit=16, verify=False)
    if not scan["ready"]:
        raise Replan("世界加载尚未就绪，暂停搜索诡异菌")
    st = check(state.st)
    cells = sorted((block_cell(b["pos"]) for b in scan["blocks"] if b["name"] == _FUNGUS),
                   key=lambda pos: eye_to_block_dist(st, pos))
    approaches = 0
    for pos in cells:
        if not _dry_fungus_site(ex, pos):
            continue
        if not can_reach_block(ex, st, pos, reach=DIG_EYE_REACH, reject_waterlogged=True):
            if approaches == 2:
                continue
            x, y, z = pos
            sides = tuple((x + dx, y, z + dz) for dx, dz in CARDINALS)
            terrain = SkillTerrain(ex, standing_cells(sides), fresh=True)
            for cell in sorted(sides, key=lambda c: eye_to_block_dist(st, c)):
                dest = [cell[0] + 0.5, cell[1], cell[2] + 0.5]
                if (_dry_floor(terrain, cell) and terrain.is_clear(cell)
                        and terrain.is_clear((cell[0], cell[1] + 1, cell[2]))
                        and can_reach_block(ex, dest, pos, reach=DIG_EYE_REACH, reject_waterlogged=True)):
                    break
            else:
                continue
            approaches += 1
            try:
                receipt = ex.move_to(pos=dest, rng=0.5, timeout=8, retries=0, stop_on=("hurt", "death"))
            except Replan as exc:
                code, detail = failure(exc)
                if (_is_preemption(exc) or code not in (*NAV_FAIL_CODES, "timeout")
                        or detail.get("interrupted_by") or detail.get("dimension_changed")):
                    raise
                yield rec("move_to", pos=dest, error_code=code)
                st = check()
                _dry_supply_stance(ex, st)
                continue
            yield rec("move_to", receipt, pos=dest)
            if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
                raise Replan("接近诡异菌时中断或切换维度")
            st = check()
            _dry_supply_stance(ex, st)
            if (not can_reach_block(ex, st, pos, reach=DIG_EYE_REACH, reject_waterlogged=True)
                    or not _dry_fungus_site(ex, pos)):
                continue
        receipt = ex.dig(list(pos), collect=True, stop_on=("hurt", "death"))
        yield rec("dig", receipt, pos=list(pos))
        if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
            raise Replan("采诡异菌时中断或切换维度")
        _dry_supply_stance(ex, check())
        refresh_inventory(ex, state)
        if not state.count(_FUNGUS):
            raise Replan("挖掘后背包未确认收到诡异菌")
        card_hit("C-651", "安全采收诡异菌并确认入包")
        return
    raise EnvBlocked("附近未发现可安全采收的诡异菌", missing_predicate="reachable_blocks:warped_fungus",
                     searched_volume="半径 32 格内最多 16 个暴露候选", wake_on="chunk_moved")


def _strider_table(ex: Executor, state: State, check):
    st = check()
    _dry_supply_stance(ex, st)
    try:
        return (yield from _table_position(ex, state, local_only=True)), False
    except EnvBlocked:
        pass
    x, y, z = block_cell(feet_pos(st))
    sites = tuple((x + dx, y, z + dz) for dx, dz in CARDINALS)
    terrain = SkillTerrain(ex, standing_cells(sites), fresh=True)
    site = next((cell for cell in sites if _dry_floor(terrain, cell) and terrain.name(cell) in AIR
                 and can_reach_block(ex, st, (cell[0], y - 1, cell[2]), reach=STATION_EYE_REACH,
                                     reject_waterlogged=True)), None)
    if site is None:
        raise crafting_table_unavailable()
    if not state.count("crafting_table"):
        if max(_plank_types(state)) < 4:
            raise crafting_table_unavailable()
        yield from _make_matching_planks(ex, state, 4, allow_slot_clear=False)
        yield from craft_recipe(ex, state, "crafting_table", allow_slot_clear=False, check_request=check)
    yield from place_block(ex, state, "crafting_table", site, check_status=lambda st: _dry_supply_stance(ex, check(st)))
    card_hit("C-651", "放置便携工作台制作炽足兽装备")
    return site, True


def prepare_strider_gear(
    ex: Executor, state: State, dim: str, *, dismount: Callable[[Executor, State], Generator[dict, None, None]],
) -> Generator[dict, None, None]:
    # A landmark can admit the skill without materials, but cannot replace a spare saddle.
    needs_saddle = not (state.count("saddle") or in_strider(state)) and strider_saddle_supplied(state)
    if needs_saddle and not _needs_saddle(state, dim):
        card_hit("C-651", "有鞍材料时不让旧炽足兽地标跳过备鞍")
    needs_steering = not state.count(_STEERING_ROD)
    if not needs_saddle and not needs_steering:
        return
    needs_rod = needs_steering and not state.count("fishing_rod")
    needs_fungus = needs_steering and not state.count(_FUNGUS)
    scope, epoch, hp, hurt_at = state.world_scope(), ex._preempt_epoch, state.hp, state.last_hurt_at

    def check(st=None):
        st = st if st is not None else state.refresh_status(ex.client, max_age_s=0)
        if (state.world_scope() != scope or ex._preempt_epoch != epoch
                or state.hp < hp or state.last_hurt_at > hurt_at
                or (state.safety_intent or {}).get("severity") == "urgent"
                or not state.ready or st.get("alive") is False or st.get("on_fire") or st.get("in_lava")):
            raise Replan("炽足兽备料期间受伤或安全状态变化")
        return st

    if (needs_rod or needs_fungus) and in_strider(state):
        st = check()
        memo_for(state).record_landmark("saddled_strider", block_cell(feet_pos(st)), dimension=dim)
        yield from dismount(ex, state)
        card_hit("C-651", "从已上鞍炽足兽安全下骑补齐钓竿材料")
    if needs_fungus:
        yield from _harvest_fungus(ex, state, check)
    if needs_rod and (short := _ROD_STICKS - state.count("stick")) > 0:
        _dry_supply_stance(ex, check())
        if state.count("bamboo") < 2 * short:
            yield from _make_matching_planks(ex, state, 2, allow_slot_clear=False)
        yield from craft_recipe(ex, state, "stick", goal_qty=_ROD_STICKS, allow_slot_clear=False, check_request=check)

    table, portable = None, False
    if needs_saddle or needs_rod:
        table, portable = yield from _strider_table(ex, state, check)
    if needs_saddle:
        yield from craft_recipe(ex, state, "saddle", table_pos=table, allow_slot_clear=False, check_request=check)
        card_hit("C-651", "用皮革和铁锭自合鞍")
    if needs_rod:
        yield from craft_recipe(ex, state, "fishing_rod", table_pos=table, allow_slot_clear=False, check_request=check)
        card_hit("C-651", "用木棍和线自合钓竿")
    if needs_steering:
        yield from craft_recipe(ex, state, _STEERING_ROD, allow_slot_clear=False, check_request=check)
        card_hit("C-651", "在背包合成诡异菌钓竿")
    if portable:
        _dry_supply_stance(ex, check())
        yield from reclaim_field_station(ex, state, "crafting_table", table, dimension=dim,
                                         newly_placed=True, portable_table=True)
    check()
