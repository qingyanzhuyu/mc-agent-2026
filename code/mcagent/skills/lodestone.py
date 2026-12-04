"""给现场磁石绑定普通指南针，分别复核绑定与进度。"""
from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan
from .base import Skill, failure, rec
from .camp_access import withdraw_requests
from .enchant import (
    _approach_block, _craft_plan, _inventory_rows, _nearby_blocks, _place_checked, _placement_sites,
    _require_placement_sites, _site_state,
)
from .encounter import _completed, _verify_advancement
from .field import equip_item
from .furnace import collect_furnace, inspect_furnace, load_furnace
from .furnace_lease import (
    EXTENDED_FUEL_BURNS, LOG_TO_PLANK_FUEL, best_fuel_for, has_active_furnace_lease, smelt_seconds_per_item,
)
from .interaction import use_item_on
from .items import bare
from .mine_return import _PLANK_INPUTS, ensure_crafting_table_ready
from .recipes import RECIPES, _ingredient_items, craft_recipe, craft_table_cooling, crafting_table_unavailable
from .registry import register
from .sightline import eye_to_block_dist
from .windows import (
    apply_window_ops, is_storage_window, take_container_item, window_amount, window_section, window_view,
)
from .world_memo import memo_for
from .workstations import reclaim_field_station


_ADVANCEMENT = "minecraft:adventure/use_lodestone"
_CONTAINERS = ("chest", "trapped_chest", "barrel")
_COMPASS = "compass"
_STONE = "lodestone"
_STONECUTTER = "stonecutter"
_CHISELED = "chiseled_stone_bricks"
_CHISELED_NEEDED = 8
_STONECUTTER_INPUTS = ("stone_bricks", "stone")
_CRAFTABLE = {_COMPASS, _STONE, _CHISELED, "stone_brick_slab", "stone_bricks"}
_FURNACE_COBBLE = 8
_FUEL_PLANKS = tuple(dict.fromkeys(LOG_TO_PLANK_FUEL.values()))
_TABLE = "crafting_table"


def _nearby_stations(state, item, status, memo):
    dim = state.world_scope()[0]
    try:
        for pos in memo.stations(item, dimension=dim):
            if (eye_to_block_dist(status, pos) <= 8
                    and not memo.is_blocked(pos, dimension=dim, category="station")
                    and (item != _TABLE or not craft_table_cooling(state, pos))):
                yield pos
    except Replan:
        return


def _known_nearby(state, item):
    return next(_nearby_stations(state, item, state.st, memo_for(state)), None) is not None


def _table_wood(state):
    """Reserve the matching plank stock that the local table builder would use."""
    for plank in _PLANK_INPUTS:
        if state.count(plank) >= 4:
            return {plank: 4}
    for plank, inputs in _PLANK_INPUTS.items():
        present = state.count(plank)
        batches = math.ceil((4 - present) / RECIPES[plank].output)
        wood = {plank: present} if present else {}
        for item in inputs:
            if take := min(batches, state.count(item)):
                wood[item] = take
                batches -= take
            if not batches:
                return wood
    return None


@dataclass(frozen=True)
class _AfterTable:
    state: object
    wood: dict[str, int]

    def count(self, item):
        stock = self.state.count(item)
        # The server can choose any eligible plank stack for the table.
        if stock >= 4 and item in _PLANK_INPUTS:
            return stock - 4
        return stock - self.wood.get(item, 0)


def _table_ingredients(state, craft_compass, placed, *, nearby_table):
    if (not craft_compass and (placed or state.count(_STONE))) or nearby_table:
        return (), None
    if not state.count(_TABLE) and (wood := _table_wood(state)) is not None:
        return tuple((item, n, "consume") for item, n in wood.items()), wood
    return ((_TABLE, 1, "borrow"),), None


def _remaining_iron_for_lodestone(state) -> int:
    if state.count(_COMPASS) >= 1:
        return state.count("iron_ingot")
    return max(0, state.count("iron_ingot") - 4)


def _can_use_stonecutter_materials(state, needed: int = _CHISELED_NEEDED) -> bool:
    if state.count(_STONE) != 0:
        return False
    deficit = max(0, needed - state.count(_CHISELED))
    if deficit <= 0:
        return False
    if state.count("stone") + state.count("stone_bricks") < deficit:
        return False
    return _remaining_iron_for_lodestone(state) >= 1


def _stonecutter_option_index(view: dict, target_item: str = _CHISELED) -> int | None:
    if not isinstance(view, dict):
        return None
    options = view.get("options")
    if not isinstance(options, list):
        info = view.get("info")
        options = info.get("options") if isinstance(info, dict) else None
    if not isinstance(options, list):
        return None
    target_bare = bare(target_item)
    for row in options:
        if not isinstance(row, dict):
            continue
        if row.get("available") is False or row.get("enabled") is False:
            continue
        idx = row.get("index")
        if type(idx) is not int or idx < 0:
            continue
        for key in ("output", "result", "item", "name"):
            val = row.get(key)
            cand = val.get("name") if isinstance(val, dict) else val
            if isinstance(cand, str) and bare(cand) == target_bare:
                return idx
    return None


def _record_stonecutter_station(state, pos, dimension) -> None:
    if pos is None:
        return
    try:
        memo_for(state).record_station(_STONECUTTER, pos, dimension=dimension or "overworld")
    except Exception:
        pass


def _stonecutter_ops(mat: str, qty: int, option: int, input_sec: str, output_sec: str) -> list[dict]:
    return [
        {"op": "put", "item": mat, "count": qty, "to": input_sec},
        {"op": "select", "option": option, "times": qty},
        {"op": "take", "from": output_sec, "item": _CHISELED, "count": qty},
    ]


def cut_chiseled_bricks_at_stonecutter(ex, state, needed: int = _CHISELED_NEEDED, *, candidates=None, niche=None):
    """使用附近或背包中的切石机，将石砖/石头 1:1 切成雕纹石砖以节省石材。"""
    deficit = max(0, needed - state.count(_CHISELED))
    if deficit <= 0:
        return True
    if state.count("stone") + state.count("stone_bricks") < deficit:
        return False

    if candidates is None:
        candidates = _nearby_blocks(ex, state, (_STONECUTTER,))
    newly_placed = False
    if candidates:
        sc_pos = yield from _approach_block(ex, state, candidates[0])
    elif state.count(_STONECUTTER) >= 1:
        if niche is not None:
            sites, _ = yield from _require_placement_sites(ex, state, preferred=niche)
        else:
            sites = _placement_sites(ex, state)
            if not sites:
                return False
        sc_pos = yield from _place_checked(ex, state, _STONECUTTER, sites[0])
        newly_placed = True
    else:
        return False

    status = _site_state(ex, state)
    _record_stonecutter_station(state, sc_pos, status.get("dimension"))

    target = {"pos": sc_pos}
    view = yield from window_view(ex, target)
    if bare(view.get("window")) not in ("stonecutter", "stone_cutter"):
        raise Replan(f"期望打开切石机窗口，实际得到 {view.get('window')!r}")
    sections = view.get("sections") or {}
    input_sec = "input" if "input" in sections else "ingredient"
    output_sec = "output" if "output" in sections else "result"
    if not isinstance(sections.get(input_sec), list) or not isinstance(sections.get(output_sec), list):
        raise Replan("切石机窗口缺少预期的输入/输出分区")
    if window_section(view, input_sec):
        raise Replan("切石机输入槽已有物品，请先核对并清空")

    for mat in _STONECUTTER_INPUTS:
        state.refresh_inventory(ex.client)
        still_need = max(0, needed - state.count(_CHISELED))
        take_qty = min(still_need, state.count(mat))
        if take_qty <= 0:
            continue
        opt_idx = _stonecutter_option_index(view, _CHISELED)
        option = opt_idx if opt_idx is not None else 0
        before = state.count(_CHISELED)
        ops = _stonecutter_ops(mat, take_qty, option, input_sec, output_sec)
        try:
            receipt = yield from apply_window_ops(ex, state, target, ops)
        except Replan as exc:
            code, extra = failure(exc)
            err_window = extra.get("window")
            if code == "option_unavailable" and opt_idx is None and isinstance(err_window, dict):
                retry_idx = _stonecutter_option_index(err_window, _CHISELED)
                state.refresh_inventory(ex.client)
                if retry_idx is not None and retry_idx != option and state.count(mat) >= take_qty:
                    if "done" not in extra or "failed_op" not in extra:
                        yield rec("window_act", target=target, error_code=code, error=extra)
                    retry_ops = _stonecutter_ops(mat, take_qty, retry_idx, input_sec, output_sec)
                    receipt = yield from apply_window_ops(ex, state, target, retry_ops)
                else:
                    raise
            else:
                raise

        state.refresh_inventory(ex.client)
        if state.count(_CHISELED) < before + take_qty:
            end_window = receipt.get("window") if isinstance(receipt, dict) else None
            end_view = (
                end_window
                if isinstance(end_window, dict) and isinstance(end_window.get("sections"), dict)
                else None
            )
            if end_view is not None:
                missing_qty = before + take_qty - state.count(_CHISELED)
                avail_out = window_amount(end_view, output_sec, _CHISELED)
                if avail_out > 0:
                    yield from take_container_item(
                        ex, state, target, output_sec, _CHISELED, min(missing_qty, avail_out), view=end_view
                    )
                    state.refresh_inventory(ex.client)
        if state.count(_CHISELED) < before + take_qty:
            raise Replan(f"切石机切割 {mat} 后背包未确认获得 {take_qty} 个 {_CHISELED}")
        if isinstance(receipt, dict) and isinstance(receipt.get("window"), dict):
            view = receipt["window"]

    yield from reclaim_field_station(ex, state, _STONECUTTER, sc_pos, newly_placed=newly_placed)
    return state.count(_CHISELED) >= needed


@dataclass(frozen=True)
class _StoneFuel:
    item: str
    count: int
    materials: tuple[tuple[str, int], ...]


def _can_split_logs(state):
    return sum(state.count(log) for log in LOG_TO_PLANK_FUEL) >= 2


def _stone_fuel(state, count, *, split_logs):
    if owned := best_fuel_for(state, count, allow_lava_bucket=False, allow_logs=False):
        return _StoneFuel(*owned, (owned,))

    best = None
    if split_logs:
        for plank in _FUEL_PLANKS:
            needed = math.ceil(count / EXTENDED_FUEL_BURNS[plank])
            present = state.count(plank)
            recipe = RECIPES[plank]
            batches = math.ceil((needed - present) / recipe.output)
            if best is not None and batches >= best[0]:
                continue
            inputs = [(plank, present)] if present else []
            remaining = batches
            for log in _ingredient_items(recipe.ingredients[0][0]):
                if take := min(remaining, state.count(log)):
                    inputs.append((log, take))
                    remaining -= take
                if not remaining:
                    best = (batches, _StoneFuel(plank, needed, tuple(inputs)))
                    break
    if best is not None:
        return best[1]
    if owned := best_fuel_for(state, count, allow_lava_bucket=False):
        return _StoneFuel(*owned, (owned,))
    return None


def _can_make_furnace(state, count):
    return state.count("cobblestone") >= count + _FURNACE_COBBLE


def _stone_supply(state, fallback, *, nearby_cutter=False, after_table=None, split_logs=None):
    """Return (cobblestone to fire, fuel, cutter route, craft cutter), or no feasible route."""
    if not fallback.missing:
        return None
    if _remaining_iron_for_lodestone(state) < 1 or state.count(_STONE):
        return None
    deficit = max(0, _CHISELED_NEEDED - state.count(_CHISELED))
    if not deficit:
        return None
    cut_short = max(0, deficit - state.count("stone") - state.count("stone_bricks"))
    have_cutter = nearby_cutter or state.count(_STONECUTTER) > 0
    plain_short = dict(fallback.missing).get("stone")
    options = []
    if have_cutter:
        options.append((cut_short, True, False))
    elif _remaining_iron_for_lodestone(state) >= 2:
        cut_and_cutter = max(0, 3 - state.count("stone"),
                             3 + deficit - state.count("stone") - state.count("stone_bricks"))
        if plain_short is None or cut_and_cutter < plain_short:
            options.append((cut_and_cutter, True, True))
    if plain_short is not None and len(fallback.missing) == 1:
        options.append((plain_short, False, False))
    for count, cut, make_cutter in options:
        if count == 0:
            return count, None, cut, make_cutter
        if state.count("cobblestone") >= count:
            # Qualify against starting logs, but size the burn from wood left after making the table.
            if split_logs is None:
                split_logs = _can_split_logs(state)
            fuel = _stone_fuel(after_table or state, count, split_logs=split_logs)
            if fuel is not None:
                return count, fuel, cut, make_cutter
    return None


def _fire_stone(ex, state, count, fuel, *, table_pos, niche=None):
    for candidate in _nearby_blocks(ex, state, ("furnace",)):
        if has_active_furnace_lease(state, candidate[0]):
            continue
        pos = yield from _approach_block(ex, state, candidate)
        target = {"pos": pos}
        view = yield from inspect_furnace(ex, target)
        sections = view["sections"]
        if all(sections.get(slot) == [] for slot in ("input", "fuel", "output")):
            newly_placed = False
            break
    else:
        if not state.count("furnace") and not _can_make_furnace(state, count):
            raise EnvBlocked("8 格内无空闲普通熔炉，且无可就地放置的随身熔炉",
                             missing_predicate="station_ready:furnace", searched_volume="半径 8 格",
                             wake_on="chunk_moved")
        sites, preferred = yield from _require_placement_sites(ex, state, preferred=niche)
        if not state.count("furnace"):
            yield from craft_recipe(ex, state, "furnace", table_pos=table_pos)
            card_hit("C-909", "未找到空炉，预留烧石圆石后就地合成临时熔炉")
            sites, _ = yield from _require_placement_sites(ex, state, preferred=preferred)
        pos = yield from _place_checked(ex, state, "furnace", sites[0])
        newly_placed = True
        target = {"pos": pos}
        view = yield from inspect_furnace(ex, target)

    card_hit("C-622", "使用普通熔炉将圆石烧成磁石所需石头")
    yield from load_furnace(ex, state, target, raw_item="cobblestone", raw_count=count,
                           fuel_item=fuel.item, fuel_count=fuel.count, view=view, output_item="stone")
    expected_at = time.monotonic() + count * smelt_seconds_per_item("furnace")
    deadline = expected_at + 20
    output = 0
    while (remaining := deadline - time.monotonic()) > 0:
        time.sleep(min(5, remaining))
        _site_state(ex, state)
        # Consecutive window_view records let the auditor see real furnace progress.
        view = yield from inspect_furnace(ex, target)
        produced = window_amount(view, "output", "stone")
        if output == 0 and produced > 0 and time.monotonic() < expected_at:
            card_hit("C-954", "未到熔炉预计完成时间，轮询已看到石头产出")
        output = produced
        if output >= count:
            taken = yield from collect_furnace(ex, state, target, item="stone", count=count,
                                               view=view, require_empty=True)
            emptied = not (window_section(taken["view"], "input") or window_section(taken["view"], "fuel"))
            yield from reclaim_field_station(ex, state, "furnace", pos,
                                             newly_placed=newly_placed, furnace_emptied=emptied)
            return
    raise Replan(f"熔炉未在观测窗口内烧成 {count} 块石头")


def _matching_binding(row, pos=None, dimension=None):
    """§3.2 没有约定磁石组件字段。缺少可复核目标时保持未确认。"""
    name = bare(row.get("name"))
    if name == "lodestone_compass":
        # 某些 DTO 直接给出不同的物品名。用净增证明本次变体产生，不推测其中的目标。
        return True
    if name != _COMPASS:
        return False
    components = row.get("components") or {}
    tracker = row.get("lodestone_tracker")
    if tracker is None and isinstance(components, dict):
        tracker = components.get("minecraft:lodestone_tracker")
    target = tracker.get("target") if isinstance(tracker, dict) else None
    if not isinstance(target, dict) or not isinstance(target.get("dimension"), str):
        return False
    point = target.get("pos")
    if not isinstance(point, (list, tuple)) or len(point) != 3 or not all(type(n) is int for n in point):
        return False
    return pos is None or (list(point) == list(pos) and bare(target["dimension"]) == bare(dimension))


def _bound_count(inventory, pos=None, dimension=None):
    count, seen = 0, set()
    for row in _inventory_rows(inventory):
        if not _matching_binding(row, pos, dimension):
            continue
        slot = row.get("slot")
        if type(slot) is int:
            if slot in seen:
                continue
            seen.add(slot)
        count += row.get("count", 1)
    return count


def _inputs_ready(state, status, memo, stock):
    craft_compass = not stock.count(_COMPASS)
    if craft_compass:
        if any(stock.count(item) < qty for item, qty in RECIPES[_COMPASS].ingredients):
            return False
    elif stock.count(_STONE):
        return True
    placed = next(_nearby_stations(state, _STONE, status, memo), None) is not None
    table, wood = _table_ingredients(
        stock, craft_compass, placed, nearby_table=next(_nearby_stations(state, _TABLE, status, memo), None) is not None,
    )
    if table and wood is None and not stock.count(_TABLE):
        return False
    if placed or stock.count(_STONE):
        return True
    fallback = _craft_plan(stock, {_COMPASS: 1, _STONE: 1}, _CRAFTABLE)
    if not fallback.missing:
        return True
    supply = _stone_supply(
        stock, fallback, nearby_cutter=next(_nearby_stations(state, _STONECUTTER, status, memo), None) is not None,
        after_table=_AfterTable(stock, wood) if wood else None,
    )
    if supply is None:
        return False
    count, _, _, _ = supply
    if not count or stock.count("furnace") or _can_make_furnace(stock, count):
        return True
    # The general station family includes blast furnaces and smokers; neither can smelt stone.
    dim = state.world_scope()[0]
    return any(
        not has_active_furnace_lease(state, pos)
        and pos not in memo.stations("blast_furnace", dimension=dim)
        and pos not in memo.stations("smoker", dimension=dim)
        for pos in _nearby_stations(state, "furnace", status, memo)
    )


def lodestone_inputs_ready(state, status, memo) -> bool:
    """Whether the confirmed bag and nearby stations cover the binding recipe."""
    return not state.inventory_dirty and (
        bool(_bound_count(state.inventory)) or _inputs_ready(state, status, memo, state)
    )


@dataclass(frozen=True)
class _WithSupply:
    state: object
    items: set[str]

    def count(self, item):
        return self.state.count(item) + (item in self.items)


def lodestone_missing_only_redstone(state, status, memo) -> bool:
    return (not state.inventory_dirty and not state.count(_COMPASS) and not state.count("redstone")
            and _inputs_ready(state, status, memo, _WithSupply(state, {"redstone"})))


def lodestone_chest_supply(state, status, memo) -> str | None:
    """Return the first known item to withdraw if it completes a feasible recipe."""
    if state.inventory_dirty or not memo.has_chest_stock(dimension=state.world_scope()[0]):
        return None
    items = set()
    first = None
    for item, _, _, _ in withdraw_requests(state, {_COMPASS: 1, _STONE: 1}):
        if item in items:
            continue
        if _inputs_ready(state, status, memo, _WithSupply(state, {item})):
            return item
        first = first or item
        items.add(item)
        if len(items) == 2:
            return first if _inputs_ready(state, status, memo, _WithSupply(state, items)) else None
    return None


def _find_stone(ex, state):
    """复用已静态验证可达的放置物；否则查有现场证据的近处容器。"""
    blocks = _nearby_blocks(ex, state, (_STONE,))
    if blocks:
        return (yield from _approach_block(ex, state, blocks[0]))
    if state.count(_STONE):
        return None
    for candidate in _nearby_blocks(ex, state, _CONTAINERS):
        pos = yield from _approach_block(ex, state, candidate)
        target = {"pos": pos}
        try:
            view = yield from window_view(ex, target)
        except Replan as exc:
            code, _ = failure(exc)
            if code in {"out_of_reach", "path_not_found", "cannot_interact", "not_loaded", "no_window", "stalled"}:
                yield rec("window_view", target=target, error_code=code)
                continue
            raise
        if (is_storage_window(view, candidate[1])
                and window_amount(view, "container", _STONE) >= 1):
            yield from take_container_item(ex, state, target, "container", _STONE, 1, view=view)
            break
    return None


def _attune(ex, state, pos):
    status = _site_state(ex, state)
    dimension = status["dimension"]
    yield from equip_item(ex, state, _COMPASS)
    yield from _approach_block(ex, state, (pos, _STONE, None))

    before_bound = _bound_count(state.inventory, pos, dimension)
    evidence = yield from use_item_on(ex, state, pos, _COMPASS, verify=None)
    after = evidence["after"]
    if (bare(after["block"].get("name")) == _STONE
            and after["status"].get("dimension") == dimension
            and _bound_count(after["inventory"], pos, dimension) > before_bound):
        yield rec("lodestone_binding_evidence", None, variant_confirmed=True)
        return
    # §3.2 不保证磁石组件；§3.7 可独立确认绑定获得的进度。
    confirmed = yield from _verify_advancement(ex, _ADVANCEMENT, 3)
    card_hit("C-954", "指南针未暴露本次绑定，已用磁石进度确认成功")
    yield rec("lodestone_advancement_evidence", None, advancement_confirmed=confirmed)


def _ready_table(ex, state, niche, *, existing_only=False):
    def on_placed(_pos):
        if not held_table:
            card_hit("C-1014", "以随身木料制备磁石所需工作台")
        card_hit("C-1014", "在可保留退路的近场放置随身工作台")

    held_table = state.count(_TABLE) > 0
    return (yield from ensure_crafting_table_ready(
        ex, state, local_only=True, placement_pos=niche, existing_only=existing_only, on_placed=on_placed,
    ))


@register
class AttuneLodestone(Skill):
    name = "attune_lodestone"
    description = "复用、取出或制备磁石，以手持普通指南针绑定并确认进度"
    goal = "adventure:use_lodestone"
    verified = "live"

    @classmethod
    def blocked(cls, state):
        if _bound_count(state.inventory):
            return ""
        compass = _craft_plan(state, {_COMPASS: 1}, _CRAFTABLE)
        if compass.missing:
            return "缺普通指南针，或缺制作它的 4 铁锭与 1 红石粉"
        placed = _known_nearby(state, _STONE)
        table, wood = _table_ingredients(state, bool(compass.steps), placed, nearby_table=_known_nearby(state, _TABLE))
        if table and wood is None and not state.count(_TABLE):
            card_hit("C-1014", "无近场工作台且木料不足，暂缓派发")
            return "缺可用工作台，或缺造台所需的 4 同种木板或 1 原木"
        if wood and not placed:
            nearby_cutter = _known_nearby(state, _STONECUTTER)
            plan = _craft_plan(state, {_COMPASS: 1, _STONE: 1}, _CRAFTABLE)
            if (_stone_supply(state, plan, nearby_cutter=nearby_cutter) is not None
                    and _stone_supply(state, plan, nearby_cutter=nearby_cutter,
                                      after_table=_AfterTable(state, wood)) is None):
                card_hit("C-1014", "扣除造台木料后烧石燃料不足，暂缓派发")
                return "造台后烧石燃料不足"
        return ""

    @classmethod
    def materials_ready(cls, state):
        return lodestone_inputs_ready(state, state.st, memo_for(state))

    @classmethod
    def material_plan(cls, args, state) -> tuple[tuple[str, int, str], ...]:
        if _bound_count(state.inventory):
            return ()
        compass = _craft_plan(state, {_COMPASS: 1}, _CRAFTABLE)
        if compass.missing:
            return ()
        placed = _known_nearby(state, _STONE)
        table, wood = _table_ingredients(state, bool(compass.steps), placed, nearby_table=_known_nearby(state, _TABLE))
        if placed:
            return (*compass.consumed, *table)
        fallback = _craft_plan(state, {_COMPASS: 1, _STONE: 1}, _CRAFTABLE)
        if not fallback.missing:
            return (*fallback.consumed, *table)
        nearby_cutter = _known_nearby(state, _STONECUTTER)
        supply = _stone_supply(state, fallback, nearby_cutter=nearby_cutter,
                               after_table=_AfterTable(state, wood) if wood else None)
        if supply is not None:
            count, fuel, cut, make_cutter = supply
            cobble_cost = count
            if count and not state.count("furnace") and _can_make_furnace(state, count):
                # Budget for a portable furnace if the local search doesn't find an empty one.
                cobble_cost += _FURNACE_COBBLE
            if not cut:
                return (*fallback.consumed, *table, ("cobblestone", cobble_cost, "consume"),
                        *((item, qty, "consume") for item, qty in fuel.materials))
            counts: Counter[str] = Counter()
            modes: dict[str, str] = {}
            for item, qty, mode in (*compass.consumed, *table):
                counts[item] += qty
                modes[item] = mode
            counts["iron_ingot"] += 1 + make_cutter
            modes["iron_ingot"] = "consume"
            existing_chiseled = state.count(_CHISELED)
            if existing_chiseled > 0:
                counts[_CHISELED] += existing_chiseled
                modes[_CHISELED] = "consume"
            deficit = max(0, _CHISELED_NEEDED - existing_chiseled)
            for mat in _STONECUTTER_INPUTS:
                take = min(deficit, state.count(mat))
                if take > 0:
                    counts[mat] += take
                    modes[mat] = "consume"
                    deficit -= take
            if make_cutter:
                counts["stone"] += min(3, state.count("stone") - counts["stone"])
                modes["stone"] = "consume"
            if count:
                counts["cobblestone"] += cobble_cost
                modes["cobblestone"] = "consume"
                for item, qty in fuel.materials:
                    counts[item] += qty
                    modes[item] = "consume"
            plan = [(item, count, modes[item]) for item, count in counts.items() if count > 0]
            if not make_cutter and not nearby_cutter:
                plan.append((_STONECUTTER, 1, "borrow"))
            return tuple(plan)
        card_hit("C-1180", "无已知磁石且无法补齐石料，物资计划保留配方缺额")
        return (*fallback.consumed, *table, *((item, qty, "consume") for item, qty in fallback.missing))

    def run(self, ex, state):
        if _completed(ex, _ADVANCEMENT):
            return
        state.invalidate_inventory()
        inventory = state.refresh_inventory(ex.client)
        if _bound_count(inventory):
            yield rec("lodestone_binding_evidence", None, variant_confirmed=True, advancement_confirmed=False)
            return
        if _craft_plan(state, {_COMPASS: 1}, _CRAFTABLE).missing:
            raise Replan("缺普通指南针，或缺制作它的 4 铁锭与 1 红石粉")
        pos = yield from _find_stone(ex, state)
        niche = None
        if pos is None and _can_use_stonecutter_materials(state):
            try:
                _, niche = yield from _require_placement_sites(ex, state)
            except EnvBlocked:
                card_hit("C-1014", "开始制备前无承重放置格及退路，挂起至换区块")
                raise
            yield from cut_chiseled_bricks_at_stonecutter(ex, state, needed=_CHISELED_NEEDED, niche=niche)
        requirements = {_COMPASS: 1}
        if pos is None:
            requirements[_STONE] = 1
        table_pos = None
        if pos is None and (fallback := _craft_plan(state, requirements, _CRAFTABLE)).missing:
            candidates = ()
            if not state.count(_STONECUTTER) and _remaining_iron_for_lodestone(state) >= 1 and state.count("cobblestone"):
                candidates = _nearby_blocks(ex, state, (_STONECUTTER,))
            split_logs = _can_split_logs(state)
            if _stone_supply(state, fallback, nearby_cutter=bool(candidates), split_logs=split_logs) is not None:
                try:
                    _, niche = yield from _require_placement_sites(ex, state, preferred=niche)
                except EnvBlocked:
                    card_hit("C-1043", "制备磁石前无安全放置格，挂起至换区块")
                    raise
                wood = _table_wood(state) if not state.count(_TABLE) else None
                existing_only = wood is not None and _stone_supply(
                    state, fallback, nearby_cutter=bool(candidates), after_table=_AfterTable(state, wood),
                    split_logs=split_logs,
                ) is None
                table_pos = yield from _ready_table(ex, state, niche, existing_only=existing_only)
                if table_pos is None and not existing_only:
                    raise crafting_table_unavailable(supplies_can_wake=True)
                # Replan the fuel against the actual inventory after local table setup.
                supply = None if table_pos is None else _stone_supply(
                    state, fallback, nearby_cutter=bool(candidates), split_logs=split_logs,
                )
                if supply is None:
                    if table_pos is None:
                        card_hit("C-1014", "扣除造台木料后烧石燃料不足，未消耗木料造台")
                    else:
                        card_hit("C-1014", "工作台就绪后复核剩余燃料不足")
                    raise EnvBlocked("没有可兼顾工作台与烧石燃料的备料方案",
                                     missing_predicate="station_ready:lodestone",
                                     searched_volume="扣除工作台耗材后的背包燃料",
                                     wake_on="cell_or_inventory_changed")
                count, fuel, cut, make_cutter = supply
                if count:
                    if state.count(fuel.item) < fuel.count:
                        last_log_after_table = not _can_split_logs(state)
                        yield from craft_recipe(ex, state, fuel.item, goal_qty=fuel.count)
                        card_hit("C-909", "用造台后剩下的唯一原木拆木板烧石" if last_log_after_table
                                 else "将原木拆成足量木板烧石")
                    yield from _fire_stone(ex, state, count, fuel, table_pos=table_pos, niche=niche)
                if make_cutter:
                    card_hit("C-1228", "按切石机配方启用六铁路线")
                    card_hit("C-622", "制作切石机走省石材的 1:1 路线")
                    yield from craft_recipe(ex, state, _STONECUTTER, table_pos=table_pos)
                if cut:
                    yield from cut_chiseled_bricks_at_stonecutter(ex, state, candidates=candidates, niche=niche)
        prepare = _craft_plan(state, requirements, _CRAFTABLE)
        if pos is None and prepare.missing:
            missing = "、".join(f"{name} ×{count}" for name, count in prepare.missing)
            raise EnvBlocked(f"8 格内没有可达磁石或容器且自制条件不足（{missing}）",
                             missing_predicate="station_ready:lodestone",
                             searched_volume="半径 8 格 5 个磁石和 5 个容器候选及四邻落点", wake_on="chunk_moved")
        if pos is None and prepare.steps:
            _, niche = yield from _require_placement_sites(ex, state, preferred=niche)
        if prepare.steps:
            if table_pos is None:
                table_pos = yield from _ready_table(ex, state, niche)
                if table_pos is None:
                    raise crafting_table_unavailable(supplies_can_wake=True)
            else:
                card_hit("C-1180", "制备磁石材料后，后续合成复用已核实工作台")
            for item, qty in prepare.steps:
                yield from craft_recipe(ex, state, item, goal_qty=qty, table_pos=table_pos)
        # 合成工作台可能改变站位，先重扫，再选新落点。
        if pos is not None and prepare.steps:
            reused = _nearby_blocks(ex, state, (_STONE,))
            if not reused:
                raise Replan("指南针已制备，需重新找到可达磁石")
            pos = yield from _approach_block(ex, state, reused[0])
        if pos is None:
            try:
                sites, _ = yield from _require_placement_sites(ex, state, preferred=niche)
            except EnvBlocked:
                card_hit("C-1043", "制备后复查无安全放置格，挂起至换区块")
                raise
            pos = yield from _place_checked(ex, state, _STONE, sites[0])
        memo_for(state).record_station(_STONE, pos, dimension=state.world_scope()[0])
        yield from _attune(ex, state, pos)
