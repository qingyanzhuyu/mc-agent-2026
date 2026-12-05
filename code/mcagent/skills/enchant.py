"""一次附魔及 P6 共用的近场工作站、材料计划。"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from time import monotonic, sleep

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan
from .base import Skill, failure, rec
from .batch_dig import FAST_DIG_REACH
from .camp_plan import full_without_pickup_stack, is_protected_cell
from .combat_control import check_interrupted, check_preempted, dry_combat_stance, entity_dead, hostile_near
from .combat_materials import _wood_prep, carried_sword
from .encounter import _completed, _retreat_clear
from .field import (
    LocalMoveMiss, _cell, _drop_landing, _grounded, _observed_block, _standable_cell, collect_drops,
    equip_item, move_local, place_block, scan_blocks, scan_entities,
)
from .food_forage import _dig_forage
from .items import AIR, PASSABLE_COVER, STONE_OR_BETTER_PICKS, bare, best_axe
from .landmark_nav import LandmarkRouteBlocked, goto_known_landmark_or_biome, walk_to_landmark_anchor
from .mine_return import _table_route_columns, is_underground_in_mine
from .nav import NavRouteBlocked, overlaps_player_aabb
from .night_shelter import _bury_full, _can_dig_cell, _dry_shore_route, safe_for_night_work, shelter_at_stance
from .recipes import RECIPES, craft_recipe
from .registry import register
from .sightline import (
    ENTITY_EYE_REACH, STATION_EYE_REACH, block_center, can_reach_block, eye_pos, point3, ray_clear_to_point,
)
from .voxel_cache import track_local_mutation
from .windows import (
    _receipt_inventory_full, apply_window_ops, take_container_item, window_amount, window_section, window_view,
)
from .world_memo import memo_for
from .workstations import find_known_station, reclaim_field_station, record_placed_station


_ADVANCEMENT = "minecraft:story/enchant_item"
_STATION = "enchanting_table"
_ADJACENT = ((1, 0), (-1, 0), (0, 1), (0, -1))
_NEAR_RADIUS = 8
_NEAR_LIMIT = 5
_KNOWN_TABLE_RADIUS = 16.0
_REACH = STATION_EYE_REACH
_CANE_RADIUS = 48
_COW_RADIUS = 32
_COW_SCAN_RADIUS = _COW_RADIUS + 8  # Check for hostiles at both ends of the approach.
_BOOK_CLUE_RADIUS = 48.0  # Observed shelves are one bounded local detour, never a survey.
_BOOK_LANDMARK_RADIUS = 96.0  # Matches the village/trial_chambers walk in acquire_books_without_sugarcane.
_COW_SIGHTING_S = 15.0
_COW_SCAN_TYPES = ("cow", "hostile")
_COW_OBSERVATION_TYPES = frozenset({"cow", "animal", "passive"})
_STOP_ON_HARM = ("hurt", "death")
_COW_ATTACK_MISSES = frozenset({"not_found", "no_such_entity", "out_of_reach", "blocked_by_wall"})
_BOOK_LANDMARKS = ("village", "trial_chambers")
_ENCHANTABLE = frozenset({"bow", "crossbow", "fishing_rod", "trident", "mace"})
_GEAR_SUFFIXES = ("_sword", "_pickaxe", "_axe", "_shovel", "_hoe", "_helmet", "_chestplate", "_leggings", "_boots")
_CURSES = frozenset({"binding_curse", "vanishing_curse"})
_AXES = ("netherite_axe", "diamond_axe", "iron_axe", "copper_axe", "stone_axe", "wooden_axe", "golden_axe")
_BOOKSHELF_SKIP_CODES = frozenset({
    "dig_unconfirmed", "out_of_reach", "protected_region", "path_not_found", "unreachable", "move_timeout", "stalled",
})


@dataclass(frozen=True)
class _CraftPlan:
    steps: tuple[tuple[str, int], ...]
    consumed: tuple[tuple[str, int, str], ...]
    missing: tuple[tuple[str, int], ...]

    def run(self, ex, state):
        if self.missing:
            details = "、".join(f"{item} ×{count}" for item, count in self.missing)
            raise Replan(f"请补齐本次配方缺少的材料：{details}")
        for item, quantity in self.steps:
            yield from craft_recipe(ex, state, item, goal_qty=quantity)


def _craft_plan(state, product_counts, craftable, *, prepare_wood=False):
    """基于 P0 配方扣减已有中间件；可选合并木棍与 #planks 的备料预算。"""
    consumed, missing, produced = Counter(), Counter(), Counter()
    steps = []

    def reserve(item, quantity):
        if prepare_wood and item in ("stick", "#planks"):
            consumed[item] += quantity
            return
        from_recipe = min(quantity, produced[item])
        produced[item] -= from_recipe
        quantity -= from_recipe
        on_hand = min(quantity, max(0, state.count(item) - consumed[item]))
        consumed[item] += on_hand
        short = quantity - on_hand
        if short == 0:
            return
        if item not in craftable:
            missing[item] += short
            return
        recipe = RECIPES[item]
        batches = math.ceil(short / recipe.output)
        for ingredient, units in recipe.ingredients:
            reserve(ingredient, units * batches)
        steps.append((item, on_hand + from_recipe + short))
        produced[item] += recipe.output * batches - short

    for item, quantity in product_counts.items():
        reserve(item, quantity)
    if prepare_wood and ("#planks" in consumed or consumed.get("stick", 0) > state.count("stick")):
        steps[:0] = _wood_prep(state, consumed)
        for item, count in consumed.items():
            if (short := count - state.count(item)) > 0:
                missing[item] += short
    return _CraftPlan(tuple(steps), tuple((item, count, "consume") for item, count in consumed.items() if count),
                      tuple(missing.items()))


def _site_state(ex, state):
    status = state.refresh_status(ex.client, max_age_s=0)
    if status.get("ready") is False:
        raise Replan("世界区块和实体加载尚未就绪（not_ready），请等 ready=true 后再试")
    if status.get("jumping") is True or not status.get("dimension") or not _grounded(ex, status):
        raise Replan("当前维度或干燥静止落脚没有确认，请先回到安全站位")
    return status


def _face_reachable(ex, source, pos):
    return can_reach_block(ex, source, pos, reach=_REACH, face_fallback=False)


def _nearby_blocks(ex, state, names):
    """§3.3–3.4 / §4.1：选择当前或有已观察平坦短路的位置。"""
    status = _site_state(ex, state)
    here = _cell(status["pos"])
    candidates = scan_blocks(ex, state, names, radius=_NEAR_RADIUS, limit=_NEAR_LIMIT)
    if candidates.get("ready") is False:
        raise Replan("世界区块加载尚未就绪（not_ready），暂无法扫描近场工作站")
    direct, nearby = [], []
    for block in candidates["blocks"]:
        pos = tuple(block["pos"])
        if _face_reachable(ex, status, pos):
            direct.append((pos, block["name"], None))
            continue
        for dx, dz in _ADJACENT:
            stand = (pos[0] + dx, here[1], pos[2] + dz)
            feet = (stand[0] + 0.5, stand[1], stand[2] + 0.5)
            candidate_source = {"pos": feet, "sneaking": status.get("sneaking")}
            if _face_reachable(ex, candidate_source, pos) and _retreat_clear(ex, status["pos"], feet):
                nearby.append((pos, block["name"], feet))
                break
    return direct + nearby


def _approach_block(ex, state, candidate):
    pos, name, stand = candidate
    if stand is not None:
        yield from move_local(ex, state, stand, max_distance=6)
    status = _site_state(ex, state)
    if bare(_observed_block(ex, pos).get("name")) != name or not _face_reachable(ex, status, pos):
        raise Replan(f"到场后未复核到可触达的 {name}，请换一处安全站位")
    return list(pos)


def _placement_sites(ex, state):
    sites = _adjacent_stands(ex, _site_state(ex, state))
    return sites if len(sites) >= 2 else []


def _adjacent_stands(ex, status):
    x, y, z = _cell(status["pos"])
    return [(x + dx, y, z + dz) for dx, dz in _ADJACENT if _standable_cell(ex, (x + dx, y, z + dz))]


def _carve_placement_niche(ex, state, status):
    """Carve one backed side column, without moving or touching a mine/shelter exit."""
    shelter = shelter_at_stance(state, status)
    if shelter is not None:
        if not shelter.get("cap") or not state.is_in_sealed_shelter():
            return None
    elif not is_underground_in_mine(ex, state):
        return None
    if (status.get("is_sleeping") or state.safety_intent
            or not safe_for_night_work(state, status, clear_dist=8.0, client=ex.client)):
        return None

    x, y, z = origin = _cell(status["pos"])
    dim, *_ = scope = state.world_scope()
    epoch = ex._preempt_epoch
    reserved = _table_route_columns(state)
    if shelter:
        cap = _cell(shelter["cap"])
        reserved.add((cap[0], cap[2]))
        reserved.update((bx, bz) for bx, _, bz in (shelter.get("exit_plan") or {}).get("seal_cells", ()))
    state.refresh_inventory(ex.client)
    has_pick = any(state.count(pick) for pick in STONE_OR_BETTER_PICKS)

    for dx, dz in _ADJACENT:
        bx, bz = x + dx, z + dz
        feet, head = (bx, y, bz), (bx, y + 1, bz)
        cells = (head, feet)
        if (bx, bz) in reserved or any(is_protected_cell(cell) for cell in cells):
            continue
        # Only the face toward the current corridor may open. Keep floor, roof and
        # the three outer faces of each new air cell intact.
        backing = ((bx, y - 1, bz), (bx, y + 2, bz), *(
            (bx + ox, h, bz + oz) for h in (y, y + 1) for ox, oz in _ADJACENT if (ox, oz) != (-dx, -dz)
        ))
        blocks = {cell: _observed_block(ex, cell, force=True) for cell in cells + backing}
        if not all(_bury_full(blocks[cell]) and _can_dig_cell(blocks[cell], has_pick=has_pick)[0] for cell in cells):
            continue
        if not all(_bury_full(blocks[cell]) for cell in backing):
            continue

        for index, cell in enumerate(cells):
            now = _site_state(ex, state)
            if (state.world_scope() != scope or ex._preempt_epoch != epoch or _cell(now["pos"]) != origin
                    or now.get("is_sleeping") or state.safety_intent
                    or not safe_for_night_work(state, now, clear_dist=8.0, client=ex.client)):
                raise Replan("工作位横扩期间站位或安全状态变化")
            if index:
                blocks = {p: _observed_block(ex, p, force=True) for p in cells + backing}
                if (bare(blocks[head].get("name")) not in AIR - {"void_air"}
                        or not _bury_full(blocks[feet]) or not _can_dig_cell(blocks[feet], has_pick=has_pick)[0]
                        or not all(_bury_full(blocks[p]) for p in backing)):
                    return None
            if (overlaps_player_aabb(now["pos"], cell)
                    or not can_reach_block(ex, now, cell, reject_waterlogged=True, cache=blocks)):
                if index:
                    return None
                break
            if index == 0:
                card_hit("C-993", "无双站位时原地横扩一格两高的封闭工作位")
            try:
                with track_local_mutation(ex, state, cell, dimension=dim):
                    dug = ex.dig(list(cell), collect=False, stop_on=("hurt", "death"), retries=0)
            except Replan as exc:
                code, detail = failure(exc)
                if (code not in {"protected_region", "dig_unconfirmed", "nothing_to_dig", "out_of_reach", "undiggable"}
                        or detail.get("interrupted_by") or detail.get("dimension_changed") or "抢占" in str(exc)):
                    raise
                yield rec("dig", pos=list(cell), reason="station_niche", error_code=code)
                return None
            yield rec("dig", dug, pos=list(cell), reason="station_niche")
            if dug.get("interrupted_by") or dug.get("dimension_changed") or ex._preempt_epoch != epoch:
                raise Replan("工作位横扩被安全抢占或切维中断")
        else:
            now = _site_state(ex, state)
            if state.world_scope() != scope or _cell(now["pos"]) != origin:
                raise Replan("工作位横扩后原站位已变化")
            return feet
    return None


def _require_placement_sites(ex, state, *, preferred=None):
    status = _site_state(ex, state)
    sites = _adjacent_stands(ex, status)
    if len(sites) == 1:
        # With zero stands, one new column cannot leave both a worksite and a retreat.
        preferred = yield from _carve_placement_niche(ex, state, status)
        if preferred is not None:
            sites = _placement_sites(ex, state)
    if len(sites) < 2:
        card_hit("C-993", "缺少双站位的工作站挂起至换区块")
        raise EnvBlocked("工作站需要两个相邻承重站位以保留退路",
                         missing_predicate="placement_sites:2", searched_volume="脚层水平四邻及一格侧壁",
                         wake_on="chunk_moved")
    if preferred in sites:
        # Place in the new dead end, not in the one previously open tread.
        sites.remove(preferred)
        sites.insert(0, preferred)
    else:
        preferred = None
    return sites, preferred


def _place_checked(ex, state, item, pos):
    state.invalidate_inventory()
    state.refresh_inventory(ex.client)
    before = state.count(item)
    yield from place_block(ex, state, item, pos)
    state.refresh_inventory(ex.client)
    if state.count(item) != before - 1:
        raise Replan(f"放置 {item} 后，背包未确认扣除一件")
    return (yield from _approach_block(ex, state, (pos, item, None)))


def _norm_ench_name(raw_name: object) -> str:
    return bare(str(raw_name or "").strip().lower())


def _entry_enchantment_names(entry) -> list[str]:
    if not isinstance(entry, dict):
        return []
    components = entry.get("components")
    stored_comp = components.get("minecraft:stored_enchantments") if isinstance(components, dict) else None
    sources = (entry.get("enchantments"), entry.get("stored_enchantments"), stored_comp)
    names: list[str] = []
    for raw in sources:
        if isinstance(raw, dict):
            level_map = raw.get("levels") if isinstance(raw.get("levels"), dict) else raw
            for key, lvl in level_map.items():
                if type(lvl) is int and lvl > 0:
                    name = _norm_ench_name(key)
                    if name:
                        names.append(name)
        elif isinstance(raw, (list, tuple)):
            for ench in raw:
                if not isinstance(ench, dict):
                    continue
                lvl = ench.get("level", ench.get("lvl"))
                name = _norm_ench_name(ench.get("name") or ench.get("id"))
                if name and type(lvl) is int and lvl > 0:
                    names.append(name)
    return names


def _has_curse(entry) -> bool:
    return any(name in _CURSES for name in _entry_enchantment_names(entry))


def _has_silk_touch(entry) -> bool:
    return "silk_touch" in _entry_enchantment_names(entry)


def _is_enchanted(entry):
    return bool(_entry_enchantment_names(entry))


def _inventory_rows(inventory):
    armor = inventory.get("armor") or {}
    return [row for row in (*(inventory.get("items") or ()), inventory.get("held"),
                            inventory.get("offhand"), *armor.values()) if isinstance(row, dict)]


def _disenchantable_book(inventory) -> dict | None:
    for row in inventory.get("items") or ():
        if isinstance(row, dict) and bare(row.get("name")) == "enchanted_book" and not _has_curse(row):
            return row
    return None


def _non_silk_axe(inventory) -> str | None:
    rows = [row for row in (inventory.get("items") or ()) if isinstance(row, dict)]
    for axe in _AXES:
        if any(bare(row.get("name")) == axe and not _has_silk_touch(row) for row in rows):
            return axe
    return None


def _non_book_enchanted_in_bag(inventory) -> bool:
    return any(bare(row.get("name")) != "enchanted_book" and _is_enchanted(row)
               for row in _inventory_rows(inventory))


def _enchantable(inventory):
    for row in inventory.get("items") or ():
        name = bare(row.get("name"))
        if (name in _ENCHANTABLE or name.endswith(_GEAR_SUFFIXES)) and not _is_enchanted(row):
            return name
    return "book" if any(bare(row.get("name")) == "book" for row in inventory.get("items") or ()) else None


def _enchanted_in_bag(inventory, item=None):
    return any((item is None or bare(row.get("name")) == item) and _is_enchanted(row)
               for row in _inventory_rows(inventory))


def _option(view, xp_level, max_lapis):
    """§4.9：附魔台 options 含 index、level_required、lapis_cost、available（兼容旧字段 level_cost/enabled）。"""
    top_options = view.get("options")
    options = top_options if isinstance(top_options, list) else (view.get("info") or {}).get("options") or []
    eligible = []
    for row in options:
        if not isinstance(row, dict):
            continue
        if row.get("available") is False or row.get("enabled") is False:
            continue
        index = row.get("index")
        required = row.get("level_required")
        if required is None:
            required = row.get("level_cost")
        cost = row.get("lapis_cost")
        if not all(type(n) is int for n in (index, required, cost)):
            continue
        if 0 <= index < 3 and 1 <= cost <= min(3, max_lapis) and cost <= required <= xp_level:
            eligible.append((cost, required, index))
    return min(eligible, default=None)


def _enchant_sections(view):
    sections = view.get("sections") or {}
    if bare(view.get("window")) not in ("enchantment", "enchanting_table", "enchanting") or any(
            not isinstance(sections.get(name), list) for name in ("item", "lapis")):
        raise Replan("附魔窗口缺少可核实的 item/lapis 分区，需核对 §4.9 enchantment 快照")


def _enchanted_slot(view, item):
    for section in ("item", "output"):
        if any(bare(row.get("name")) == item and _is_enchanted(row) for row in window_section(view, section)):
            return section
    return None


def _enchant_batch(item, lapis_count, option_index):
    return [
        {"op": "put", "item": item, "count": 1, "to": "item"},
        {"op": "put", "item": "lapis_lazuli", "count": lapis_count, "to": "lapis"},
        {"op": "select", "option": option_index},
        {"op": "take", "from": "item"},
    ]


def _enchant_once(ex, state, pos, item):
    target = {"pos": pos}
    initial = yield from window_view(ex, target)
    _enchant_sections(initial)
    if any(window_section(initial, section) for section in ("item", "lapis", "output")):
        raise Replan("现场附魔窗口已有物品，请先核对并收回原有物品")

    xp_level = state.refresh_status(ex.client, max_age_s=0).get("xp_level", 0)
    inventory = state.refresh_inventory(ex.client)
    if state.count(item) < 1:
        raise Replan(f"附魔前背包缺少待附魔物品 {item}")
    budget = min(3, xp_level, state.count("lapis_lazuli"))
    if budget < 1:
        raise Replan("附魔前经验或青金石已不足")
    if item == "book" and state.count("book") > 1 and inventory.get("empty_slots") == 0:
        raise Replan("背包已满（inventory_full 风险），多本普通书附魔产出附魔书需至少 1 个空位")

    # §4.9：界面不跨调用保持打开，附魔选项在放入物品后才生成，put/select/take 须写在同一次 act 里。
    quoted = _option(initial, xp_level, budget)
    cost, _, index = quoted if quoted is not None else (1, 1, 0)
    result_item = "enchanted_book" if item == "book" else item
    before_lapis = state.count("lapis_lazuli")

    try:
        receipt = yield from apply_window_ops(ex, state, target, _enchant_batch(item, cost, index))
    except Replan as exc:
        code, extra = failure(exc)
        if code == "inventory_full":
            state.refresh_inventory(ex.client)
            raise Replan("附魔后取回物品时背包已满（inventory_full），请先腾出空位") from exc
        err_window = extra.get("window")
        if code == "option_unavailable" and quoted is None and isinstance(err_window, dict):
            xp_level = state.refresh_status(ex.client, max_age_s=0).get("xp_level", 0)
            state.refresh_inventory(ex.client)
            budget = min(3, xp_level, state.count("lapis_lazuli"))
            retry = _option(err_window, xp_level, budget)
            if retry is not None and retry[2] != index and state.count(item) >= 1:
                cost, _, index = retry
                before_lapis = state.count("lapis_lazuli")
                try:
                    receipt = yield from apply_window_ops(ex, state, target, _enchant_batch(item, cost, index))
                except Replan as retry_exc:
                    if failure(retry_exc)[0] == "inventory_full":
                        state.refresh_inventory(ex.client)
                        raise Replan("附魔后取回物品时背包已满（inventory_full），请先腾出空位") from retry_exc
                    raise
            else:
                raise Replan("附魔台无满足当前经验等级与青金石预算的可用选项（option_unavailable）") from exc
        else:
            raise

    after_inv = state.refresh_inventory(ex.client)
    if _receipt_inventory_full(receipt) and not _enchanted_in_bag(after_inv, result_item):
        raise Replan("附魔后取回物品时背包已满（inventory_full），请先腾出空位")
    if not _enchanted_in_bag(after_inv, result_item):
        end_window = receipt.get("window")
        view = end_window if isinstance(end_window, dict) and isinstance(end_window.get("sections"), dict) else None
        if view is not None and (section := _enchanted_slot(view, result_item)):
            yield from take_container_item(ex, state, target, section, result_item, 1, view=view)
            after_inv = state.refresh_inventory(ex.client)
    if before_lapis - state.count("lapis_lazuli") < cost or not _enchanted_in_bag(after_inv, result_item):
        raise Replan("附魔 select/take 后，背包未确认青金石扣除或实际附魔字段")
    yield rec("enchantment_evidence", None, item=result_item, option=index, quoted_lapis=cost,
              advancement_confirmed=_completed(ex, _ADVANCEMENT))


def mine_bookshelf_for_books(ex, state, needed=1):
    """无甘蔗补书路径 A：就近采挖已观察书架（避开 silk_touch 精准采集工具）。"""
    state.refresh_inventory(ex.client)
    if needed <= 0 or state.count("book") >= needed:
        return 0
    candidates = _nearby_blocks(ex, state, ("bookshelf",))
    if not candidates:
        return 0
    gained_total = 0
    for candidate in candidates:
        if state.count("book") >= needed:
            break
        try:
            pos = yield from _approach_block(ex, state, candidate)
            inventory = state.refresh_inventory(ex.client)
            held = inventory.get("held") or {}
            held_name = bare(held.get("name"))
            axe = _non_silk_axe(inventory)
            if axe is not None and (held_name != axe or _has_silk_touch(held)):
                yield from equip_item(ex, state, axe)
                inventory = state.refresh_inventory(ex.client)
                held = inventory.get("held") or {}
            if _has_silk_touch(held):
                non_silk = next(
                    (bare(row.get("name")) for row in (inventory.get("items") or ())
                     if isinstance(row, dict) and bare(row.get("name")) and not _has_silk_touch(row)
                     and bare(row.get("name")) != bare(held.get("name"))),
                    None,
                )
                if non_silk is not None:
                    yield from equip_item(ex, state, non_silk)
                    inventory = state.refresh_inventory(ex.client)
                    held = inventory.get("held") or {}
                if _has_silk_touch(held):
                    yield rec("bookshelf_skip", pos=list(candidate[0]), error_code="silk_touch_held")
                    return gained_total
            status = _site_state(ex, state)
            if not _face_reachable(ex, status, tuple(pos)):
                yield rec("bookshelf_skip", pos=list(candidate[0]), error_code="out_of_reach")
                continue
            if bare(_observed_block(ex, pos).get("name")) != "bookshelf":
                yield rec("bookshelf_skip", pos=list(candidate[0]), error_code="block_changed")
                continue
            before = state.count("book")
            result = ex.dig(pos, collect=True)
            yield rec("dig", result, pos=pos)
            memo_for(state).mark_depleted(pos, dimension=state.world_scope()[0], category="bookshelf")
            state.refresh_inventory(ex.client)
            delta = state.count("book") - before
            if delta > 0:
                gained_total += delta
                if state.count("book") >= needed:
                    break
        except Replan as exc:
            code, _ = failure(exc)
            if code in _BOOKSHELF_SKIP_CODES:
                state.refresh_status(ex.client, max_age_s=0)
                state.refresh_inventory(ex.client)
                yield rec("bookshelf_skip", pos=list(candidate[0]), error_code=code)
                continue
            raise
    return gained_total


def disenchant_book_at_grindstone(ex, state, needed=1):
    """无甘蔗补书路径 B：在砂轮祛除无诅咒闲置附魔书以换取普通书。"""
    inventory = state.refresh_inventory(ex.client)
    if needed <= 0 or state.count("book") >= needed or _disenchantable_book(inventory) is None:
        return 0
    candidates = _nearby_blocks(ex, state, ("grindstone",))
    if not candidates:
        return 0
    pos = yield from _approach_block(ex, state, candidates[0])
    target = {"pos": pos}
    view = yield from window_view(ex, target)
    sections = view.get("sections") or {}
    input_sec = "input" if "input" in sections else ("top" if "top" in sections else ("inputs" if "inputs" in sections else None))
    output_sec = "output" if "output" in sections else ("result" if "result" in sections else None)
    if (bare(view.get("window")) != "grindstone"
            or input_sec is None or output_sec is None
            or not isinstance(sections.get(input_sec), list)
            or not isinstance(sections.get(output_sec), list)):
        raise Replan("砂轮窗口缺少可核实的输入/输出分区，需核对 grindstone 快照")
    if any(window_section(view, sec) for sec in ("input", "inputs", "top", "bottom", "output", "result")):
        raise Replan("现场砂轮窗口已有物品，请先核对并收回原有物品")
    gained = 0
    while state.count("book") < needed and _disenchantable_book(state.refresh_inventory(ex.client)) is not None:
        before = state.count("book")
        receipt = yield from apply_window_ops(
            ex,
            state,
            target,
            [
                {"op": "put", "item": "enchanted_book", "count": 1, "to": input_sec},
                {"op": "take", "from": output_sec, "item": "book", "count": 1},
            ],
        )
        state.refresh_inventory(ex.client)
        delta = state.count("book") - before
        if delta <= 0:
            end_window = receipt.get("window")
            end_view = end_window if isinstance(end_window, dict) and isinstance(end_window.get("sections"), dict) else None
            if end_view is not None and window_amount(end_view, output_sec, "book") >= 1:
                yield from take_container_item(ex, state, target, output_sec, "book", 1, view=end_view)
                state.refresh_inventory(ex.client)
                delta = state.count("book") - before
            if delta <= 0:
                raise Replan("砂轮祛魔后背包未确认获得普通书")
        gained += delta
    return gained


def _cane_reachable(ex, status, pos):
    return can_reach_block(ex, status, pos, reach=FAST_DIG_REACH, reject_waterlogged=True)


def _move_on_dry_shore(ex, state, status, dest, *, max_distance, require_move=False):
    origin, target = _cell(status["pos"]), _cell(dest)
    if math.dist(status["pos"], dest) > max_distance:
        return False
    if not _dry_shore_route(ex, state, origin, target, status["dimension"]):
        return False
    try:
        yield from move_local(
            ex, state, dest, rng=0, max_distance=max_distance, retries=0, stop_on=("hurt", "death"),
            require_move=require_move,
        )
    except LocalMoveMiss:
        return False
    return True


def _approach_cane(ex, state, status, pos):
    if _cane_reachable(ex, status, pos):
        return True
    y = _cell(status["pos"])[1]
    x, _, z = pos
    for dy in (0, -1, 1):
        for dx, dz in _ADJACENT:
            stand = (x + dx, y + dy, z + dz)
            feet = (stand[0] + 0.5, stand[1], stand[2] + 0.5)
            if not _standable_cell(ex, stand) or not _cane_reachable(ex, {"pos": feet}, pos):
                continue
            if (yield from _move_on_dry_shore(ex, state, status, feet, max_distance=_CANE_RADIUS + 2)):
                return _cane_reachable(ex, _site_state(ex, state), pos)
            # A missed approach may have moved the player; recheck before any next candidate.
            status = _site_state(ex, state)
    return False


def _collect_dry_book_drops(ex, state, item, short, *, radius):
    def walk_to_drop(drop):
        st = _site_state(ex, state)
        dest = drop if _standable_cell(ex, drop) else _drop_landing(ex, drop, names=None, dimension=st["dimension"])
        if dest is not None:
            yield from _move_on_dry_shore(ex, state, st, dest, max_distance=radius, require_move=True)

    drops = scan_entities(ex, state, "item", radius=radius)
    if not drops["ready"]:
        raise Replan(f"世界实体加载尚未就绪（not_ready），暂无法拾取 {item}")
    yield from collect_drops(
        ex, state, item, count=short, radius=radius, max_targets=3, observed=drops["entities"], walk_to_drop=walk_to_drop,
    )


def _harvest_sugar_cane_for_book(ex, state, needed_cane=3, *, anchors=()):
    """Cut observed upper stalks first and collect only along confirmed dry ground."""
    if state.count("sugar_cane") >= needed_cane:
        return
    scan = scan_blocks(ex, state, ("sugar_cane",), radius=_CANE_RADIUS, limit=12, verify=False)
    if not scan["ready"]:
        raise Replan("世界区块加载尚未就绪（not_ready），暂无法扫描甘蔗")
    if anchors and not scan["blocks"]:
        # A fresh, empty scan invalidates the in-range anchors, not unseen shores.
        memo_for(state).forget_landmarks(("sugar_cane",), set(anchors), dimension=scan["dimension"])
    for block in sorted(scan["blocks"], key=lambda row: -row["pos"][1]):
        short = needed_cane - state.count("sugar_cane")
        if short <= 0:
            return
        pos = tuple(block["pos"])
        if not (yield from _approach_cane(ex, state, _site_state(ex, state), pos)):
            continue
        if bare(_observed_block(ex, pos, force=True).get("name")) != "sugar_cane":
            continue
        card_hit("C-897", "从已确认的干岸采甘蔗补书，不让挖掘追拾掉落物")
        if anchors:
            card_hit("C-1021", "从台账中已观察的干岸补齐附魔用甘蔗")
        if not (yield from _dig_forage(ex, list(pos), collect=False)):
            continue
        # Wait out the pickup delay without letting /dig pathfind to a wet drop.
        sleep(0.5)
        state.invalidate_inventory()
        state.refresh_inventory(ex.client)
        short = needed_cane - state.count("sugar_cane")
        if short <= 0:
            return
        yield from _collect_dry_book_drops(ex, state, "sugar_cane", short, radius=4)


def _approach_ledger_block(ex, state, cell, name):
    """Walk once to a persisted shelf/grindstone anchor, then let the near scan re-verify it."""
    status = _site_state(ex, state)
    for dy in (0, -1, 1):
        for dx, dz in _ADJACENT:
            stand = (cell[0] + dx, cell[1] + dy, cell[2] + dz)
            if not _standable_cell(ex, stand):
                continue
            feet = (stand[0] + 0.5, float(stand[1]), stand[2] + 0.5)
            if (math.dist(status["pos"], feet) > int(_BOOK_CLUE_RADIUS) + 2
                    or not can_reach_block(ex, {"pos": feet, "sneaking": status.get("sneaking")}, cell, reach=_REACH)):
                continue
            try:
                yield from move_local(ex, state, feet, rng=0, max_distance=int(_BOOK_CLUE_RADIUS) + 2,
                                      retries=0, stop_on=_STOP_ON_HARM)
            except LocalMoveMiss:
                status = _site_state(ex, state)
                continue
            status = _site_state(ex, state)
            if (bare(_observed_block(ex, cell).get("name")) == name
                    and _face_reachable(ex, status, cell)):
                card_hit("C-1310", f"走到台账 {name} 旁补附魔用书")
                return True
    return False


def acquire_books_without_sugarcane(ex, state, needed=1, memo_nav=True):
    """先试近场现成书，再补齐造纸材料，最后到地标复扫书架。"""
    state.refresh_inventory(ex.client)
    if needed <= 0 or state.count("book") >= needed:
        return 0
    gained = yield from mine_bookshelf_for_books(ex, state, needed=needed)
    if state.count("book") < needed and _disenchantable_book(state.inventory) is not None:
        gained += yield from disenchant_book_at_grindstone(ex, state, needed=needed)
        if state.count("book") < needed:
            grindstone = find_known_station(None, state, "grindstone", max_dist=_BOOK_CLUE_RADIUS, verify=False)
            if grindstone is not None and (yield from _approach_ledger_block(ex, state, grindstone, "grindstone")):
                gained += yield from disenchant_book_at_grindstone(ex, state, needed=needed)
    missing = needed - state.count("book")
    if missing <= 0:
        return gained
    for cell in _ledger_shelf_cells(state, state.pos)[:3]:
        if state.count("book") >= needed:
            break
        if not (yield from _approach_ledger_block(ex, state, cell, "bookshelf")):
            continue
        gained += yield from mine_bookshelf_for_books(ex, state, needed=needed)
    missing = needed - state.count("book")
    if missing <= 0:
        return gained

    leather = state.count("leather")
    paper = state.count("paper")
    cane_needed = 3 * ((3 * min(missing, leather) - paper + 2) // 3)
    if leather and cane_needed > state.count("sugar_cane"):
        yield from _harvest_sugar_cane_for_book(ex, state, needed_cane=cane_needed)

    # Already collected farm inputs are crafted by the caller's existing recipe plan.
    craftable_books = min(leather, paper // 3 + state.count("sugar_cane") // 3)
    if memo_nav and craftable_books < missing:
        try:
            arrived = yield from goto_known_landmark_or_biome(
                ex, state, _BOOK_LANDMARKS, max_distance=96.0, allow_excavate=False,
            )
        except (LandmarkRouteBlocked, NavRouteBlocked):
            return gained
        except EnvBlocked as exc:
            if exc.missing_predicate.startswith("buried_access:"):
                return gained
            raise
        if arrived:
            card_hit("C-897", "已到达村庄或试炼密室地标，复扫近场书架补书")
            gained += yield from mine_bookshelf_for_books(ex, state, needed=needed)
    return gained


def _enchant_input(state):
    item = _enchantable(state.inventory)
    if item is not None:
        return item
    if state.count("leather") >= 1 and (state.count("paper") >= 3 or state.count("sugar_cane") >= 3):
        return "book"
    return None


def _enchant_crafts(state, item, *, make_station=True):
    requirements = {_STATION: 1} if make_station else {}
    if item == "book":
        requirements["book"] = 1
    return _craft_plan(state, requirements, {_STATION, "book", "paper"})


def _can_supply_table(state):
    return state.count(_STATION) >= 1 or (state.count("diamond") >= 2 and state.count("obsidian") >= 4)


def known_enchanting_table(state) -> bool:
    return find_known_station(None, state, _STATION, max_dist=_KNOWN_TABLE_RADIUS, verify=False) is not None


def enchant_book_material_needs(state) -> tuple[int, int]:
    """Missing leather and cane, after accounting for the existing enchant recipe and stock."""
    if _enchanted_in_bag(state.inventory):
        return 0, 0
    plan = _enchant_crafts(state, _enchant_input(state) or "book", make_station=not known_enchanting_table(state))
    missing = dict(plan.missing)
    return missing.get("leather", 0), missing.get("sugar_cane", 0)


def _cow_position(row, origin):
    if (type(row.get("id")) is not int or bare(row.get("name") or row.get("type")) != "cow"
            or entity_dead(row) or row.get("baby") is True or row.get("is_baby") is True):
        return None
    try:
        pos = point3(row.get("pos"))
    except Replan:
        return None
    if abs(pos[1] - origin[1]) <= 2 and math.dist(origin, pos) <= _COW_RADIUS:
        return pos
    return None


def _seen_cows(state, origin):
    scope = state.world_scope()
    scans = state.recent_entity_observations(after=monotonic() - _COW_SIGHTING_S)
    covered = []
    seen = set()
    candidates = []

    def add(rows):
        for row in rows:
            eid = row["id"]
            if eid not in seen and (pos := _cow_position(row, origin)) is not None and not any(
                math.dist(pos, scan.origin) <= scan.radius for scan in covered
            ):
                candidates.append((math.dist(origin, pos), eid))
            seen.add(eid)

    for scan in scans:
        add(scan.rows)
        if not scan.types or scan.types & _COW_OBSERVATION_TYPES:
            covered.append(scan)
    add(memo_for(state).recent_objective_entities(scope, max_age_s=_COW_SIGHTING_S))
    return tuple(eid for _, eid in sorted(candidates))


def _remembered_cows_nearby(state, origin) -> bool:
    """A persisted cow/flock anchor is a re-scan clue, never a blind chase target."""
    dim = state.world_scope()[0]
    return any(
        abs(cell[1] - origin[1]) <= 2 and math.dist(origin, block_center(cell)) <= _COW_RADIUS
        for cell in memo_for(state).entity_landmark_positions(("cow", "cow_flock"), dimension=dim)
    )


def _seen_cane(state, origin):
    dim = state.world_scope()[0]
    memo = memo_for(state)
    cells = set(memo.landmarks("sugar_cane", dimension=dim))
    cells.update(entry.pos for entry in memo.query("sugar_cane", dimension=dim, origin=origin))
    return tuple(cell for cell in cells if math.dist(origin, block_center(cell)) <= _CANE_RADIUS)


def _ledger_shelf_cells(state, origin) -> list[tuple[int, int, int]]:
    dim = state.world_scope()[0]
    if dim != "overworld" or not origin:
        return []
    return [entry.pos for entry in memo_for(state).query("bookshelf", dimension=dim, origin=origin)
            if math.dist(origin, block_center(entry.pos)) <= _BOOK_CLUE_RADIUS]


def _book_sources(state, origin) -> tuple[str, ...]:
    """Reusable book leads that need no extraneous leather/cane farm."""
    if not origin or state.world_scope()[0] != "overworld" or state.count("book") >= 1:
        return ()
    sources = []
    if _ledger_shelf_cells(state, origin):
        sources.append("bookshelf")
    if (_disenchantable_book(state.inventory) is not None
            and find_known_station(None, state, "grindstone", max_dist=_BOOK_CLUE_RADIUS, verify=False) is not None):
        sources.append("grindstone")
    memo = memo_for(state)
    if any(math.dist(origin, block_center(cell)) <= _BOOK_LANDMARK_RADIUS
           for kind in _BOOK_LANDMARKS for cell in memo.landmarks(kind, dimension="overworld")):
        sources.append("landmark")
    return tuple(sources)


def enchant_book_material_evidence(state) -> tuple[str, ...]:
    """Local sightings for missing book ingredients; planner may rank but not act on them."""
    st = state.snapshot()
    if not st.get("pos") or state.world_scope()[0] != "overworld":
        return ()
    leather, cane = enchant_book_material_needs(state)
    origin = st["pos"]
    return tuple(item for item, available in (
        ("leather", leather and not full_without_pickup_stack(state, ("leather",))
         and (_seen_cows(state, origin) or _remembered_cows_nearby(state, origin))),
        ("sugar_cane", cane and not full_without_pickup_stack(state, ("sugar_cane",)) and _seen_cane(state, origin)),
        ("book", bool(_book_sources(state, origin))),
    ) if available)


def _harvest_cow_leather(ex, state, candidates, needed):
    scope, epoch = state.world_scope(), ex._preempt_epoch
    origin = state.pos
    for eid in candidates[:3]:
        hit = False
        for _ in range(4):
            scan = scan_entities(ex, state, _COW_SCAN_TYPES, radius=_COW_SCAN_RADIUS)
            st = _site_state(ex, state)
            check_preempted(ex, state, epoch)
            if not scan["ready"] or state.world_scope() != scope or not dry_combat_stance(st) or hostile_near(st):
                raise Replan("收集附魔材料时世界、站位或近敌状态已变化")
            target = next((row for row in scan["entities"] if row["id"] == eid), None)
            if target is None or (pos := _cow_position(target, origin)) is None:
                break
            if hostile_near(st, scan["entities"], st["pos"], pos):
                break
            eye = eye_pos(st)
            aim = (pos[0], pos[1] + 0.8, pos[2])
            if (math.dist(st["pos"], pos) > 3 or math.dist(eye, aim) > ENTITY_EYE_REACH
                    or not ray_clear_to_point(ex, eye, aim, passable=AIR | PASSABLE_COVER, reject_waterlogged=True)):
                if not (yield from _move_on_dry_shore(ex, state, st, pos, max_distance=_COW_RADIUS)):
                    break
                continue
            if ((weapon := carried_sword(state) or best_axe(state))
                    and bare((state.inventory.get("held") or {}).get("name")) != weapon):
                yield from equip_item(ex, state, weapon)
                continue  # Equipping yielded; the cow must still be in reach on the next step.
            card_hit("C-1021", "复核已观察成年牛的干地近接，从原地攻击补附魔用皮革")
            try:
                result = ex.attack(eid, timeout_ms=4500, max_hits=5, chase=False, stop_on=_STOP_ON_HARM)
            except Replan as exc:
                code, extra = failure(exc)
                if code not in _COW_ATTACK_MISSES or extra.get("interrupted_by") or "抢占" in str(exc):
                    raise
                yield rec("attack", entity_id=eid, error_code=code)
                break
            yield rec("attack", result, entity_id=eid)
            check_interrupted(result)
            killed = result.get("killed") is True
            hit |= killed or (result.get("hits") or 0) > 0
            if killed or not result.get("hits"):
                break
        state.invalidate_inventory()
        state.refresh_inventory(ex.client)
        if hit and (short := needed - state.count("leather")) > 0:
            yield from _collect_dry_book_drops(ex, state, "leather", short, radius=6)
        if state.count("leather") >= needed:
            return


@register
class GatherEnchantBookMaterial(Skill):
    name = "gather_enchant_book_material"
    description = "只从附近已观察的成年牛或干岸甘蔗收集缺少的附魔用书材料"
    goal = "acq:enchant_book_material"

    @classmethod
    def blocked(cls, state):
        st = state.snapshot()
        if (state.world_scope()[0] != "overworld" or not st.get("pos") or st.get("ready") is False
                or st.get("alive") is False or st.get("on_ground") is not True
                or not dry_combat_stance(st) or hostile_near(st)):
            return "需要主世界安全干燥的落地站位"
        if not any(enchant_book_material_needs(state)):
            return "附魔用书不缺皮革或甘蔗"
        if not enchant_book_material_evidence(state):
            return "没有附近可收集的已观察成年牛、甘蔗、书架或村庄/试炼密室"
        return ""

    def run(self, ex, state):
        state.invalidate_inventory()
        state.refresh_inventory(ex.client)
        _site_state(ex, state)
        if reason := self.blocked(state):
            raise Replan(reason)
        stock = state.count("leather"), state.count("sugar_cane"), state.count("book")
        leather, _ = enchant_book_material_needs(state)
        if leather and not full_without_pickup_stack(state, ("leather",)):
            cows = _seen_cows(state, state.pos)
            if not cows and _remembered_cows_nearby(state, state.pos):
                scan = scan_entities(ex, state, "cow", radius=_COW_SCAN_RADIUS)
                if not scan["ready"]:
                    raise Replan("复核已知牛群时世界尚未就绪")
                cows = _seen_cows(state, state.pos)
            if cows:
                yield from _harvest_cow_leather(ex, state, cows, stock[0] + leather)
        _, cane = enchant_book_material_needs(state)
        if cane and not full_without_pickup_stack(state, ("sugar_cane",)):
            anchors = _seen_cane(state, state.pos)
            if anchors:
                yield from _harvest_sugar_cane_for_book(
                    ex, state, needed_cane=state.count("sugar_cane") + cane, anchors=anchors,
                )
        if state.count("book") < 1 and any(enchant_book_material_needs(state)) and _book_sources(state, state.pos):
            card_hit("C-1310", "缺书时改走书架、砂轮或村庄/试炼密室取书")
            yield from acquire_books_without_sugarcane(ex, state, needed=1)
            state.refresh_inventory(ex.client)
        if (state.count("leather"), state.count("sugar_cane"), state.count("book")) == stock:
            raise EnvBlocked("已观察的牛、甘蔗或书架未能安全收集入包",
                             missing_predicate="enchant_book_material:reachable",
                             searched_volume="32 格内成年牛、48 格内干岸甘蔗及书架、96 格内村庄/试炼密室",
                             wake_on="chunk_moved")


@register
class EnchantItem(Skill):
    name = "enchant_item"
    description = "复用或制作附魔台，选择可支付的附魔并在背包复核结果"
    goal = "story:enchant_item"
    verified = "live"

    @classmethod
    def blocked(cls, state):
        if _enchanted_in_bag(state.inventory):
            return ""
        if _enchant_input(state) is None and not (_can_supply_table(state) or known_enchanting_table(state)):
            return "缺少未附魔的书或装备"
        if state.count("lapis_lazuli") < 1:
            return "缺少青金石"
        if (state.snapshot().get("xp_level") or 0) < 1:
            return "缺少附魔经验等级"
        return ""

    @classmethod
    def material_plan(cls, args, state) -> tuple[tuple[str, int, str], ...]:
        if _enchanted_in_bag(state.inventory) or cls.blocked(state):
            return ()
        item = _enchant_input(state) or "book"
        lapis = min(3, state.count("lapis_lazuli"), state.snapshot()["xp_level"])
        consumables = (("lapis_lazuli", lapis, "consume"),)
        if item != "book":
            consumables += ((item, 1, "borrow"),)
        # Reserve stock already held, not the books or cane this run must find in the field.
        make_station = _can_supply_table(state) and not known_enchanting_table(state)
        return consumables + _enchant_crafts(state, item, make_station=make_station).consumed

    def run(self, ex, state):
        if _completed(ex, _ADVANCEMENT):
            return
        state.invalidate_inventory()
        inventory = state.refresh_inventory(ex.client)
        if _non_book_enchanted_in_bag(inventory):
            yield rec("enchantment_evidence", None, held_product=True, advancement_confirmed=False)
            return
        if _enchanted_in_bag(inventory):
            can_disenchant_for_book = (
                _disenchantable_book(inventory) is not None
                and state.count("lapis_lazuli") >= 1
                and (state.snapshot().get("xp_level") or 0) >= 1
                and state.count("book") == 0
                and (_can_supply_table(state) or known_enchanting_table(state))
            )
            if not can_disenchant_for_book:
                yield rec("enchantment_evidence", None, held_product=True, advancement_confirmed=False)
                return
        _site_state(ex, state)
        if reason := self.blocked(state):
            raise Replan(reason)
        item = _enchant_input(state)
        if item is None:
            if (_disenchantable_book(inventory) is not None
                    and state.count("lapis_lazuli") >= 1
                    and (state.snapshot().get("xp_level") or 0) >= 1):
                yield from disenchant_book_at_grindstone(ex, state, needed=1)
                inventory = state.refresh_inventory(ex.client)
                item = _enchantable(inventory)
            if item is None and _enchanted_in_bag(inventory):
                yield rec("enchantment_evidence", None, held_product=True, advancement_confirmed=False)
                return
            item = item or "book"  # A bookshelf can supply both the recipe and the enchantment input.
        newly_placed_table = False
        candidates = _nearby_blocks(ex, state, (_STATION,))
        pos = None
        if candidates:
            pos = yield from _approach_block(ex, state, candidates[0])
            record_placed_station(state, _STATION, pos)
        elif (known_pos := find_known_station(ex, state, _STATION, max_dist=_KNOWN_TABLE_RADIUS)) is not None:
            status = _site_state(ex, state)
            if _face_reachable(ex, status, known_pos):
                pos = yield from _approach_block(ex, state, (known_pos, _STATION, None))
            else:
                for dy in (0, -1, 1):
                    for dx, dz in _ADJACENT:
                        stand = (known_pos[0] + dx, known_pos[1] + dy, known_pos[2] + dz)
                        if not _standable_cell(ex, stand):
                            continue
                        feet = (stand[0] + 0.5, float(stand[1]), stand[2] + 0.5)
                        if _face_reachable(ex, {"pos": feet, "sneaking": status.get("sneaking")}, known_pos):
                            yield from move_local(ex, state, feet, max_distance=20)
                            cur_st = _site_state(ex, state)
                            if bare(_observed_block(ex, known_pos).get("name")) == _STATION and _face_reachable(ex, cur_st, known_pos):
                                pos = list(known_pos)
                            break
                    if pos is not None:
                        break
        stand, preferred = None, None
        craft = _enchant_crafts(state, item, make_station=pos is None)
        # Farm materials already in the bag take precedence over field book sources.
        books_needed = int(pos is None and not state.count(_STATION)) + int(item == "book")
        if craft.missing and state.count("book") < books_needed and (pos is not None or _can_supply_table(state)):
            stand = state.pos if pos is not None else None
            yield from acquire_books_without_sugarcane(ex, state, needed=books_needed)
            inventory = state.refresh_inventory(ex.client)
            item = _enchantable(inventory) or item
            craft = _enchant_crafts(state, item, make_station=pos is None)
            if pos is not None and not craft.missing:
                card_hit("C-1195", "复用已放置附魔台，补书后只重算待附魔物品")
        if pos is None:
            if craft.missing:
                raise EnvBlocked("8 格内未确认可达附魔台，需安全落点和足够配方材料",
                                 missing_predicate="station_ready:enchanting_table",
                                 searched_volume="半径 8 格 5 个附魔台候选及四邻落点", wake_on="chunk_moved")
            _, preferred = yield from _require_placement_sites(ex, state)
        if craft.steps or craft.missing:
            if not craft.missing and any(product == "book" for product, _ in craft.steps):
                card_hit("C-623", "用背包纸或甘蔗和皮革合成附魔用书")
            if pos is not None and stand is None:
                stand = state.pos
            yield from craft.run(ex, state)
        if stand is not None:
            status = _site_state(ex, state)
            if not _face_reachable(ex, status, pos):
                if math.dist(status["pos"], stand) <= 20:
                    yield from move_local(ex, state, stand, max_distance=20)
                else:
                    yield from walk_to_landmark_anchor(ex, state, status, _cell(stand), label=_STATION, rng=0)
            pos = yield from _approach_block(ex, state, (pos, _STATION, None))
        if pos is None:
            # 合成可能走向工作台，放置候选须重新观察。
            sites, _ = yield from _require_placement_sites(ex, state, preferred=preferred)
            pos = yield from _place_checked(ex, state, _STATION, sites[0])
            newly_placed_table = True
        yield from _enchant_once(ex, state, pos, item)
        yield from reclaim_field_station(ex, state, _STATION, pos, newly_placed=newly_placed_table)
